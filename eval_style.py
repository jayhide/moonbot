#!/usr/bin/env python3
"""Measure how much a model's replies look like the user's real replies.

Two steps:

  generate  Write one model reply for every held-out conversation (needs a GPU).
  score     Compare generated replies with the real ones (CPU only).

An interrupted `generate` continues where it stopped when rerun with the same settings.

`score` trains two kinds of classifier:

  Detector   Real vs generated, retrained for each model. AUC 0.5 means it cannot
             tell them apart (good); 1.0 means the replies are easy to spot (bad).
             "surface" sees only length, punctuation, emoji and similar counts;
             "text" sees character and word patterns.
  Yardstick  The user vs their friends, trained once on real messages only. Generated
             replies should have the same spread of scores as real ones.

Neither checks whether a reply makes sense in its conversation.

Generated files contain private messages and stay in output/ (gitignored). `score`
prints and saves aggregate numbers only, never message text.

Usage:
  poetry run python3 eval_style.py generate output/<run>/model/adapter --label my-run
  poetry run python3 eval_style.py generate output/<run>/model/adapter --label my-run-t1 \\
      --temperature 1.0 --top-p 1.0 --min-p 0.05 --repetition-penalty 1.0
  poetry run python3 eval_style.py generate output/<run>/model/adapter --label untuned --no-adapter
  poetry run python3 eval_style.py score
"""

import argparse
import contextlib
import io
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from dateutil.parser import isoparse

from pipeline import config
from pipeline.context import is_valid_message_type
from pipeline.formatting import contains_url, get_author_id, is_bot

UNSEEN_DIR = "exports/unseen_exports"
EVAL_DIR = Path("output/style_eval")
SESSION_GAP_SECONDS = 3600  # A longer silence in a channel starts a new conversation
MIN_CONVERSATIONS = 20  # Fewer than this gives meaningless scores
SEED = 42

EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")
CUSTOM_EMOJI = re.compile(r"<?a?:\w+:(?:\d+>)?")
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


# ── Loading real messages ────────────────────────────────────

def load_exports_quietly(exports_dir: str) -> list[dict]:
    """Load exports without printing file names, which include server names."""
    from extract_training_data import load_exports

    with contextlib.redirect_stdout(io.StringIO()):
        messages = load_exports(exports_dir)
    if not messages:
        raise SystemExit(f"No messages found in {exports_dir}")
    return messages


def assign_conversations(messages: list[dict], gap_seconds: int = SESSION_GAP_SECONDS) -> dict[str, str]:
    """Map message ID → conversation ID, splitting each channel at long silences."""
    by_channel: dict[str, list[dict]] = {}
    for msg in messages:
        by_channel.setdefault(msg["_channel_id"], []).append(msg)

    result = {}
    for channel_id, channel_messages in by_channel.items():
        timed = sorted(
            ((isoparse(m["timestamp"]), m["id"])
             for m in channel_messages),
        )
        session, previous = 0, None
        for when, msg_id in timed:
            if previous and (when - previous).total_seconds() > gap_seconds:
                session += 1
            previous = when
            result[msg_id] = f"{channel_id}:{session}"
    return result


def plain_messages(messages: list[dict]) -> list[dict]:
    """Keep text messages from people, using the same filters as training replies."""
    return [
        m for m in messages
        if is_valid_message_type(m) and not is_bot(m)
        and m.get("content", "").strip() and not contains_url(m["content"])
    ]


# ── Generation ───────────────────────────────────────────────

def build_eval_samples(messages: list[dict], model_config) -> list[dict]:
    """Extract held-out samples, grouping bursts if the model was trained that way."""
    from convert_to_training_format import group_consecutive_samples
    from extract_training_data import extract_samples

    samples, _ = extract_samples(
        messages,
        user_id=config.require_user_id(),
        context_window=config.CONTEXT_WINDOW,
        exclude_bots=config.EXCLUDE_BOTS,
        filter_urls=config.FILTER_URLS,
    )
    samples = [s.to_dict() for s in samples]
    if model_config.burst_window_seconds is not None:
        samples = group_consecutive_samples(
            samples, config.USER_ID,
            model_config.burst_window_seconds, model_config.burst_separator,
        )
    return sorted(samples, key=lambda s: (s["response"]["timestamp"], s["id"]))


def finished_ids(partial: Path, meta: dict) -> set[str]:
    """IDs already written by an interrupted run with the same settings.

    Drops a half-written last line. Returns nothing if the settings differ, so the
    run starts over.
    """
    if not partial.exists():
        return set()
    rows = []
    for line in partial.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    if not rows or rows[0].get("meta") != meta:
        return set()
    partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {r["id"] for r in rows[1:]}


def run_generate(args) -> None:
    import torch

    from inference import generate_response, load_model
    from pipeline.sample import ConversationSample, truncate_and_prepare

    out_path = args.dir / f"{args.label}.jsonl"
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists; pass --overwrite or another --label")

    if not (args.adapter / "adapter_config.json").exists():
        raise SystemExit(f"No adapter found at {args.adapter}")

    messages = load_exports_quietly(args.unseen_dir)
    conversations = assign_conversations(messages)

    model, tokenizer, model_config = load_model(args.adapter)
    overrides = {
        k: getattr(args, k)
        for k in ("temperature", "top_p", "min_p", "repetition_penalty")
        if getattr(args, k) is not None
    }
    model_config = replace(model_config, **overrides)
    model.eval()

    samples = build_eval_samples(messages, model_config)
    if args.limit:
        samples = samples[:args.limit]
    separator = model_config.burst_separator if model_config.burst_window_seconds is not None else None

    meta = {
        "label": args.label,
        "adapter": None if args.no_adapter else str(args.adapter),
        "temperature": model_config.temperature,
        "top_p": model_config.top_p,
        "min_p": model_config.min_p,
        "repetition_penalty": model_config.repetition_penalty,
        "burst_separator": separator,
        "seed": args.seed,
    }
    print(f"Generating {len(samples)} replies: {json.dumps(meta)}", flush=True)

    args.dir.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(".partial")
    done = finished_ids(partial, meta)
    if done:
        print(f"Resuming: {len(done)} replies already written", flush=True)
    # Offset the seed so a resumed run doesn't replay the same random draws
    torch.manual_seed(args.seed + len(done))
    start, skipped = time.time(), 0
    adapter_context = model.disable_adapter() if args.no_adapter else contextlib.nullcontext()
    with adapter_context, open(partial, "a" if done else "w", encoding="utf-8") as f:
        if not done:
            f.write(json.dumps({"meta": meta}) + "\n")
        for i, raw in enumerate(samples, 1):
            if raw["id"] in done:
                continue
            real = raw["response"]["content"]
            sample = ConversationSample.from_dict({**raw, "response": None})
            prepared, _, over_limit = truncate_and_prepare(
                sample, model_config, tokenizer, model_config.max_seq_length, config.USER_ID
            )
            if over_limit:
                skipped += 1
                continue
            reply = generate_response(model, tokenizer, prepared, model_config=model_config).response
            f.write(json.dumps({
                "id": raw["id"],
                "conversation": conversations[raw["id"]],
                "real": real,
                "generated": reply,
            }, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(samples)} ({(time.time() - start) / i:.1f}s each)", flush=True)
    partial.rename(out_path)
    print(f"Saved {out_path} ({skipped} skipped: prompt too long, {time.time() - start:.0f}s)")


# ── Features ─────────────────────────────────────────────────

def surface_features(text: str) -> dict[str, float]:
    """Countable habits that can be reported without revealing any message."""
    words = WORD.findall(text)
    letters = [c for c in text if c.isalpha()]
    return {
        "log_chars": float(np.log1p(len(text))),
        "log_words": float(np.log1p(len(words))),
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "lines": float(text.count("\n") + 1),
        "uppercase_share": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        "starts_uppercase": float(text[:1].isupper()),
        "ends_with_period": float(text.endswith(".") and not text.endswith("..")),
        "ends_with_punctuation": float(text.endswith((".", "!", "?"))),
        "question_marks": float(text.count("?")),
        "exclamation_marks": float(text.count("!")),
        "commas": float(text.count(",")),
        "apostrophes": float(text.count("'") + text.count("\u2019")),
        "ellipses": float(text.count("...") + text.count("\u2026")),
        "unicode_emoji": float(len(EMOJI.findall(text))),
        "custom_emoji": float(len(CUSTOM_EMOJI.findall(text))),
        "mentions": float(text.count("@")),
        "stretched_letters": float(len(re.findall(r"([^\W\d_])\1{2,}", text))),
    }


FEATURE_NAMES = list(surface_features("x"))


def surface_matrix(texts) -> np.ndarray:
    return np.array([list(surface_features(t).values()) for t in texts])


def make_classifier(kind: str):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    if kind == "surface":
        features = make_pipeline(FunctionTransformer(surface_matrix), StandardScaler())
    else:
        features = make_union(
            TfidfVectorizer(analyzer="char", ngram_range=(1, 4), lowercase=False,
                            min_df=3, sublinear_tf=True, max_features=200_000),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True,
                            token_pattern=r"\S+", min_df=3, sublinear_tf=True, max_features=100_000),
        )
    return make_pipeline(features, LogisticRegression(max_iter=2000, class_weight="balanced"))


# ── Scoring ──────────────────────────────────────────────────

def grouped_auc(texts, labels, groups, kind: str, folds: int = 5, n_boot: int = 500) -> dict:
    """Cross-validated AUC, keeping each conversation in one fold.

    The 95% interval resamples whole conversations, since messages in the same
    conversation are not independent. It doesn't include the luck of training the
    classifier, so also compare against noise_range() before trusting small gaps.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    texts = np.array(texts, dtype=object)
    labels, groups = np.array(labels), np.array(groups)
    scores = np.zeros(len(texts))
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(texts, labels, groups):
        model = make_classifier(kind).fit(texts[train_idx], labels[train_idx])
        # Rank within the fold: scores from separately trained models aren't comparable
        fold_scores = model.decision_function(texts[test_idx])
        scores[test_idx] = fold_scores.argsort().argsort() / len(test_idx)

    rows_by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(n_boot):
        rows = np.concatenate([rows_by_group[i] for i in rng.integers(len(rows_by_group), size=len(rows_by_group))])
        if len(np.unique(labels[rows])) == 2:
            boot.append(roc_auc_score(labels[rows], scores[rows]))
    auc = float(roc_auc_score(labels, scores))
    if not boot:
        return {"auc": auc}
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"auc": auc, "low": float(low), "high": float(high)}


def detect(real: list[str], generated: list[str], conversations: list[str]) -> dict:
    """Run both detectors on paired real and generated replies."""
    texts = real + generated
    labels = [0] * len(real) + [1] * len(generated)
    groups = conversations * 2
    return {kind: grouped_auc(texts, labels, groups, kind) for kind in ("surface", "text")}


def giveaways(real: list[str], generated: list[str], top: int = 5) -> list[dict]:
    """The habits that differ most, in standard deviations of the real replies."""
    a, b = surface_matrix(real), surface_matrix(generated)
    spread = np.sqrt((a.var(axis=0) + b.var(axis=0)) / 2)
    diff = np.divide(b.mean(axis=0) - a.mean(axis=0), spread, out=np.zeros_like(spread), where=spread > 0)
    order = np.argsort(-np.abs(diff))[:top]
    return [
        {"feature": FEATURE_NAMES[i], "effect": float(diff[i]),
         "real_mean": float(a[:, i].mean()), "generated_mean": float(b[:, i].mean())}
        for i in order
    ]


def habits(texts: list[str]) -> dict:
    """Plain averages for the habits that most often give a model away."""
    words = np.array([len(t.split()) for t in texts])
    counts: dict[str, int] = {}
    for t in texts:
        counts[t.lower()] = counts.get(t.lower(), 0) + 1
    return {
        "mean_words": float(words.mean()),
        "median_words": float(np.median(words)),
        "short_share": float((words <= 3).mean()),
        "repeated_share": sum(c for c in counts.values() if c > 1) / len(texts),
        "period_share": float(np.mean([surface_features(t)["ends_with_period"] for t in texts])),
        "capital_share": float(np.mean([t[:1].isupper() for t in texts])),
    }


def print_habits(name: str, h: dict, width: int) -> None:
    print(
        f"{name:<{width}}{h['mean_words']:<12.1f}{h['median_words']:<14.0f}{h['short_share']:<12.0%}"
        f"{h['repeated_share']:<10.0%}{h['period_share']:<17.0%}{h['capital_share']:.0%}"
    )


def train_yardstick(messages: list[dict], user_id: str):
    """Train user-vs-friends on real messages, with equal numbers from each side."""
    usable = plain_messages(messages)
    mine = [m["content"].strip() for m in usable if get_author_id(m) == user_id]
    friends = [m["content"].strip() for m in usable if get_author_id(m) != user_id]
    size = min(len(mine), len(friends))
    rng = np.random.default_rng(SEED)
    texts = [mine[i] for i in rng.permutation(len(mine))[:size]]
    texts += [friends[i] for i in rng.permutation(len(friends))[:size]]
    return make_classifier("text").fit(np.array(texts, dtype=object), np.array([1] * size + [0] * size))


def split_messages(texts: list[str], separator: str | None) -> list[str]:
    """Break burst replies into single messages, which is what the yardstick was trained on."""
    if not separator:
        return texts
    return [part.strip() for t in texts for part in t.split(separator) if part.strip()]


def yardstick_scores(yardstick, real: list[str], generated: list[str], separator: str | None) -> dict:
    from scipy.stats import ks_2samp

    real_scores, gen_scores = (
        yardstick.decision_function(np.array(split_messages(t, separator), dtype=object))
        for t in (real, generated)
    )
    return {
        "real_median": float(np.median(real_scores)),
        "generated_median": float(np.median(gen_scores)),
        "spread_gap": float(ks_2samp(real_scores, gen_scores).statistic),
    }


def load_generated(path: Path) -> tuple[dict, list[dict], int]:
    """Read a generation file, dropping pairs where the model wrote a link.

    Real replies with links were filtered out, so links would be an unfair clue.
    """
    with open(path, encoding="utf-8") as f:
        meta = json.loads(next(f))["meta"]
        rows = [json.loads(line) for line in f]
    kept = [r for r in rows if not contains_url(r["generated"])]
    for row in kept:
        row["real"], row["generated"] = row["real"].strip(), row["generated"].strip()
    return meta, kept, len(rows) - len(kept)


def unify_separator(texts: list[str], separator: str | None) -> list[str]:
    return [t.replace(separator, "\n") for t in texts] if separator else texts


def run_controls(unseen: list[dict], conversations: dict[str, str], yardstick, user_id: str,
                 noise_repeats: int = 40) -> dict:
    """Known cases. If these look wrong, don't trust the model scores."""
    from sklearn.metrics import roc_auc_score

    usable = plain_messages(unseen)
    mine = [m for m in usable if get_author_id(m) == user_id]
    friends = [m for m in usable if get_author_id(m) != user_id]
    rng = np.random.default_rng(SEED)

    def detector_control(rows, labels):
        texts = [m["content"].strip() for m in rows]
        groups = [conversations[m["id"]] for m in rows]
        return {k: grouped_auc(texts, labels, groups, k) for k in ("surface", "text")}

    sampled = [friends[i] for i in rng.permutation(len(friends))[:len(mine)]]
    both = mine + friends
    yard = yardstick.decision_function(np.array([m["content"].strip() for m in both], dtype=object))
    return {
        "real_vs_real": {
            k: noise_range([m["content"].strip() for m in mine],
                           [conversations[m["id"]] for m in mine], k, noise_repeats)
            for k in ("surface", "text")
        },
        "real_vs_friends": detector_control(mine + sampled, [0] * len(mine) + [1] * len(sampled)),
        "yardstick_auc": float(roc_auc_score([1] * len(mine) + [0] * len(friends), yard)),
    }


def noise_range(texts: list[str], groups: list[str], kind: str, repeats: int) -> dict:
    """Score the user's replies against each other, with random labels, many times.

    Shows how far AUC drifts from 0.5 by luck alone at this sample size.
    """
    rng = np.random.default_rng(SEED)
    half = np.arange(len(texts)) % 2
    aucs = [
        grouped_auc(texts, rng.permutation(half), groups, kind, n_boot=0)["auc"]
        for _ in range(repeats)
    ]
    low, high = np.percentile(aucs, [2.5, 97.5])
    return {"auc": float(np.mean(aucs)), "low": float(low), "high": float(high)}


def format_auc(result: dict) -> str:
    return f"{result['auc']:.2f} ({result['low']:.2f}-{result['high']:.2f})"


def run_score(args) -> None:
    files = args.files or sorted(p for p in args.dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"No generated replies in {args.dir}; run `generate` first")

    user_id = config.require_user_id()
    print("Loading real messages...", flush=True)
    past = load_exports_quietly(args.exports_dir)
    unseen = load_exports_quietly(args.unseen_dir)
    overlap = {m["id"] for m in past} & {m["id"] for m in unseen}
    if overlap:
        raise SystemExit(f"{len(overlap)} held-out messages are also in {args.exports_dir}; the test would be unfair")

    print("Training the user-vs-friends yardstick...", flush=True)
    yardstick = train_yardstick(past, user_id)

    print("Running controls...", flush=True)
    controls = run_controls(unseen, assign_conversations(unseen), yardstick, user_id)
    print("\n=== Controls ===")
    print(f"{'Case':<34}{'Surface AUC':<20}{'Text AUC':<20}Expected")
    for key, name, expected in (
        ("real_vs_real", "Your replies vs your replies", "about 0.5"),
        ("real_vs_friends", "Your replies vs friends'", "above 0.5"),
    ):
        c = controls[key]
        print(f"{name:<34}{format_auc(c['surface']):<20}{format_auc(c['text']):<20}{expected}")
    print(f"Yardstick recognizes you on held-out messages: AUC {controls['yardstick_auc']:.2f}")
    for kind, c in controls["real_vs_real"].items():
        if abs(c["auc"] - 0.5) > 0.03:
            print(f"WARNING: real-vs-real {kind} AUC should average 0.5. Don't trust these results.")
    print("The real-vs-real range is the noise level: model differences smaller than it mean little.")

    results = []
    for path in files:
        meta, rows, dropped = load_generated(path)
        if len({r["conversation"] for r in rows}) < MIN_CONVERSATIONS:
            print(f"Skipping {path.name}: needs at least {MIN_CONVERSATIONS} conversations")
            continue
        separator = meta["burst_separator"]
        real, generated = [r["real"] for r in rows], [r["generated"] for r in rows]
        real_text, gen_text = unify_separator(real, separator), unify_separator(generated, separator)
        results.append({
            **meta,
            "pairs": len(rows),
            "dropped_links": dropped,
            "empty_replies": sum(not g for g in generated),
            "detector": detect(real_text, gen_text, [r["conversation"] for r in rows]),
            "yardstick": yardstick_scores(yardstick, real, generated, separator),
            "giveaways": giveaways(real_text, gen_text),
            "habits": {"real": habits(real_text), "generated": habits(gen_text)},
        })
    if not results:
        raise SystemExit("No file had enough conversations to score")
    results.sort(key=lambda r: r["detector"]["text"]["auc"])

    print("\n=== Models (closest to 0.5 is best) ===")
    width = max(12, *(len(r["label"]) for r in results)) + 2
    print(f"{'Model':<{width}}{'Pairs':<7}{'Surface AUC':<20}{'Text AUC':<20}{'Yardstick gap':<15}Yardstick median (real → generated)")
    for r in results:
        y = r["yardstick"]
        print(
            f"{r['label']:<{width}}{r['pairs']:<7}{format_auc(r['detector']['surface']):<20}"
            f"{format_auc(r['detector']['text']):<20}{y['spread_gap']:<15.2f}"
            f"{y['real_median']:+.2f} → {y['generated_median']:+.2f}"
        )
    print("\n=== Habits (the real row is the target) ===")
    print(f"{'Replies':<{width}}{'Mean words':<12}{'Median words':<14}{'<=3 words':<12}"
          f"{'Repeated':<10}{'Ends with period':<17}Starts with capital")
    shown = set()
    for r in results:
        real = r["habits"]["real"]
        key = (r["pairs"], round(real["mean_words"], 3))
        if key not in shown:  # Burst models and dropped pairs give a slightly different real set
            shown.add(key)
            print_habits(f"Real ({r['pairs']})", real, width)
        print_habits(r["label"], r["habits"]["generated"], width)

    print("\n=== Biggest giveaways (difference in standard deviations) ===")
    for r in results:
        print(f"{r['label']}: " + ", ".join(f"{g['feature']} {g['effect']:+.2f}" for g in r["giveaways"]))
        if r["empty_replies"] or r["dropped_links"]:
            print(f"  {r['empty_replies']} empty replies, {r['dropped_links']} pairs dropped for links")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"controls": controls, "models": results}, indent=2))
    print(f"\nSaved {args.out}")


def main():
    parser = argparse.ArgumentParser(description="Measure how closely model replies match the user's")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate replies for held-out conversations")
    gen.add_argument("adapter", type=Path, help="Path to the LoRA adapter directory")
    gen.add_argument("--label", required=True, help="Name for this model and its settings")
    gen.add_argument("--no-adapter", action="store_true", help="Use the untuned base model (control)")
    gen.add_argument("--temperature", type=float)
    gen.add_argument("--top-p", type=float)
    gen.add_argument("--min-p", type=float)
    gen.add_argument("--repetition-penalty", type=float)
    gen.add_argument("--limit", type=int, help="Only use the first N held-out samples")
    gen.add_argument("--seed", type=int, default=SEED)
    gen.add_argument("--overwrite", action="store_true")
    gen.set_defaults(func=run_generate)

    score = sub.add_parser("score", help="Compare generated replies with real ones")
    score.add_argument("files", type=Path, nargs="*", help="Generated files (default: all in --dir)")
    score.add_argument("--exports-dir", default=config.EXPORTS_DIR)
    score.add_argument("--out", type=Path, default=EVAL_DIR / "results.json")
    score.set_defaults(func=run_score)

    for p in (gen, score):
        p.add_argument("--unseen-dir", default=UNSEEN_DIR, help="Exports the model never trained on")
        p.add_argument("--dir", type=Path, default=EVAL_DIR, help="Where generated replies are kept")

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
