#!/usr/bin/env python3
"""Roll the fine-tuned model through longer held-out conversations.

Takes a continuous stretch of unseen chat and replaces EVERY message the target
user sent with a model reply. Each reply is generated from the conversation so
far, including the model's own earlier replies and none of the user's real ones.

Other people's messages are fixed: they were written in answer to the real
user, so they cannot react to what the model says.

Uses the same privacy steps as build_showcase.py: local models only, others'
lines paraphrased, model replies verbatim. Output: output/showcase/rollout/

Usage:
  poetry run python3 build_rollout.py output/<run> --dry-run
  poetry run python3 build_rollout.py output/<run> --count 16
"""

import argparse
import hashlib
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import build_showcase as sc
from pipeline import config as pipeline_config
from pipeline.formatting import contains_url
from pipeline.sample import (
    ContextMessage, ConversationSample, _parse_timestamp, truncate_and_prepare,
)

OUT_DIR = sc.OUT_DIR / "rollout"

PROMPT = """\
You anonymize casual Discord chats so they can be shown publicly.

You get a numbered chat transcript and a list of line numbers. Rewrite ONLY those lines, and return one string per \
requested number, in that order. The other lines are shown as is, for context.

Rules:
- Say the same general thing in different words. Never reuse a run of 4 or more words from the original.
- Keep the tone, slang, lowercase or punctuation habits, emoji and approximate length. It must still read like a chat.
- Each line must still make sense where it sits in the conversation.
- Replace identifying details with generic ones: real names, places, schools, employers, dates, ages, exact numbers, \
handles, server in-jokes.
- Speaker labels such as Red or Blue are already fake. Call any other person "a friend".
- Public things like games, shows and fictional characters may stay.
- Do not include the line number or speaker label, and do not add facts.

Set "sensitive" to true if the chat involves health, sex, relationships, family trouble, money, legal trouble, \
politics, slurs, or gossip about a specific person. Otherwise false."""


# ── Selection ────────────────────────────────────────────────

def find_stretch(sample: ConversationSample, args) -> list[ContextMessage] | None:
    """Return the longest usable stretch ending at this sample's response."""
    uid = pipeline_config.USER_ID
    end = ContextMessage(author="", author_id=uid, content=sample.response.content,
                         timestamp=sample.response.timestamp)
    messages = sample.context + [end]

    # Walk back until a long pause or a message that can't be shown
    start = len(messages) - 1
    for i in range(len(messages) - 2, -1, -1):
        m, after = messages[i], messages[i + 1]
        t0, t1 = _parse_timestamp(m.timestamp), _parse_timestamp(after.timestamp)
        if t0 is None or t1 is None or (t1 - t0).total_seconds() > args.max_gap * 60:
            break
        if m.author_id != uid and (
            not m.content.strip() or len(m.content) > 300
            or sc.MARKUP.search(m.content) or contains_url(m.content)
        ):
            break
        start = i
    stretch = messages[max(start, len(messages) - args.max_messages):]

    # Open with other people talking, so no real message of the user's is needed
    while stretch and stretch[0].author_id == uid:
        stretch = stretch[1:]
    mine = [i for i, m in enumerate(stretch) if m.author_id == uid]
    turns = sum(1 for i in mine if stretch[i - 1].author_id != uid)
    others = len(stretch) - len(mine)
    if len(stretch) < args.min_messages or turns < args.min_turns or others < len(mine):
        return None
    if len({m.author_id for m in stretch} - {uid}) > len(sc.COLORS):
        return None
    return stretch


def pick_stretches(run_dir: Path, args) -> list[tuple[ConversationSample, list[ContextMessage]]]:
    path = run_dir / "model" / "unseen_eval" / "training_data.json"
    samples = [ConversationSample.from_dict(s) for s in json.loads(path.read_text())["samples"]]
    pool = [(s, st) for s in samples if (st := find_stretch(s, args))]
    random.Random(args.seed).shuffle(pool)
    pool.sort(key=lambda p: -len(p[1]))  # Longest first; ties stay random

    picked, used = [], set()
    for s, st in pool:
        keys = {(s.channel_id, m.author_id, m.timestamp) for m in st}
        if not keys & used:
            used |= keys
            picked.append((s, st))
    print(f"{len(samples)} unseen samples, {len(pool)} usable stretches, {len(picked)} without overlap")
    picked = picked[:args.count]
    uid = pipeline_config.USER_ID
    print("messages per stretch:", [len(st) for _, st in picked])
    print("model replies per stretch:", [sum(m.author_id == uid for m in st) for _, st in picked])
    return picked


# ── Rollout ──────────────────────────────────────────────────

def earlier_messages(run_dir: Path, sample, stretch, limit: int) -> list[ContextMessage]:
    """Return up to `limit` real messages from just before the stretch."""
    if limit <= 0:
        return []
    uid = pipeline_config.USER_ID
    path = run_dir / "model" / "unseen_eval" / "training_data.json"
    first_mine = next(m.timestamp for m in stretch if m.author_id == uid)
    context = sample.context
    for d in json.loads(path.read_text())["samples"]:
        # The sample answering at the first reply has the deepest history
        if d["channel_id"] == sample.channel_id and d["response"]["timestamp"] == first_mine:
            context = ConversationSample.from_dict(d).context
            break
    start = _parse_timestamp(stretch[0].timestamp)
    return [m for m in context
            if (t := _parse_timestamp(m.timestamp)) is not None and t < start][-limit:]


def roll_out(run_dir: Path, picked, args) -> list[dict]:
    import torch
    from inference import generate_response, load_model

    uid = pipeline_config.USER_ID
    model, tokenizer, cfg = load_model(run_dir / "model" / "adapter")
    torch.manual_seed(args.seed)
    rows = []
    for n, (sample, stretch) in enumerate(picked, 1):
        hidden = earlier_messages(run_dir, sample, stretch, args.history)
        history: list[ContextMessage] = []
        seen_hidden = []
        for m in stretch:
            if m.author_id == uid:
                working = ConversationSample(
                    id=sample.id, channel_id=sample.channel_id,
                    channel_name=sample.channel_name, context=hidden + history,
                )
                prepared, dropped, _ = truncate_and_prepare(
                    working, cfg, tokenizer, cfg.max_seq_length, user_id=uid,
                )
                seen_hidden.append(len(hidden) - dropped)
                reply = generate_response(model, tokenizer, prepared, model_config=cfg).response
                m = replace(m, content=reply)
            history.append(m)
        rows.append({"messages": [
            {"author": real.author, "author_id": real.author_id, "real": real.content, "shown": new.content}
            for real, new in zip(stretch, history)
        ]})
        # Negative means the oldest shown messages were cut; staleness cuts are not counted
        print(f"  rolled out {n}/{len(picked)}, hidden messages seen per reply: {seen_hidden}", flush=True)
    return rows


# ── Anonymize ────────────────────────────────────────────────

def sanitize_row(row: dict, names: dict[str, set[str]], memorized: list[bool], args) -> dict:
    uid = pipeline_config.USER_ID
    msgs = row["messages"]
    swapper = sc.NameSwapper(names, [m["author_id"] for m in msgs])
    patterns = swapper.leak_patterns()
    current = [swapper.swap(m["shown"]) for m in msgs]

    mine = [i for i, m in enumerate(msgs) if m["author_id"] == uid]
    theirs = [i for i, m in enumerate(msgs) if m["author_id"] != uid]
    speakers = [swapper.alias.get(m["author_id"], "Moon") for m in msgs]
    raw_theirs = [msgs[i]["real"] for i in theirs]
    source = set().union(*(sc.ngrams(t) for t in raw_theirs))

    # Replies are verbatim: a problem here rejects the conversation
    problems = []
    for i, is_memorized in zip(mine, memorized):
        text, where = current[i], f"Moonbot line {i + 1}"
        if not text.strip():
            problems.append(f"{where} is empty")
        if sc.ngrams(text) & source:
            problems.append(f"{where} quotes the raw conversation")
        if is_memorized:
            problems.append(f"{where} repeats someone's training message")
        if sc.MARKUP.search(text) or contains_url(text) or re.search(r"\d{5,}", text):
            problems.append(f"{where} contains a link, mention or ID")

    # Rewrite, then retry only the lines that fail
    sensitive, pending, last = False, list(theirs), {i: "was not rewritten" for i in theirs}
    for attempt in range(args.attempts):
        if not pending:
            break
        transcript = "\n".join(f"{i + 1}. {s}: {t}" for i, (s, t) in enumerate(zip(speakers, current)))
        ask = f"{transcript}\n\nRewrite lines: {', '.join(str(i + 1) for i in pending)}"
        try:
            out = sc.call_ollama(
                args.rewriter,
                [{"role": "system", "content": PROMPT}, {"role": "user", "content": ask}],
                len(pending), 0.6 + 0.1 * attempt,
            )
        except (json.JSONDecodeError, TimeoutError):
            continue
        sensitive = sensitive or out["sensitive"]
        if len(out["lines"]) != len(pending):
            continue
        failed = []
        for i, new in zip(pending, out["lines"]):
            new = re.sub(rf"^\s*(\d+\.\s*)?({re.escape(speakers[i])}:\s*)?", "", new)
            found = sc.find_problems([msgs[i]["real"]], [new], patterns)
            if not found and sc.ngrams(new) & source:
                found = [f"line 1 copies {sc.NGRAM}+ words in a row"]
            if found:
                last[i] = "; ".join(f.replace("line 1 ", "") for f in found)
                failed.append(i)
            else:
                current[i] = new
        pending = failed
    problems += [f"line {i + 1} {last[i]}" for i in pending]

    return {
        "lines": [
            {"speaker": "Moonbot" if i in mine else speakers[i], "text": current[i],
             "bot": i in mine, "raw_left": i in pending}
            for i in range(len(msgs))
        ],
        "sensitive": sensitive,
        "problems": problems,
    }


def add_partial_names(names: dict[str, set[str]]) -> dict[str, set[str]]:
    """Also match single words of each username (4+ letters), skipping ordinary words.

    A word counts as ordinary if chat messages mostly write it in lowercase.
    """
    colors = {c.lower() for c in sc.COLORS}
    parts = {aid: {w for n in ns for w in re.findall(r"[^\W_\d]{4,}", n)} for aid, ns in names.items()}
    counts = {w.lower(): [0, 0] for ws in parts.values() for w in ws}
    path = Path(pipeline_config.OUTPUT_DIR) / pipeline_config.OUTPUT_FILE
    samples = json.loads(path.read_text(encoding="utf-8"))["samples"]
    for text in {m["content"] for s in samples for m in s["context"]}:
        for w in set(re.findall(r"[^\W_\d]{4,}", text)):
            if w.lower() in counts:
                counts[w.lower()][w[0].isupper()] += 1

    def is_name(w: str) -> bool:
        lower, upper = counts[w.lower()]
        return w.lower() not in colors and upper >= lower

    return {aid: ns | {w for w in parts[aid] if is_name(w)} for aid, ns in names.items()}


def write_editor(rows: list[dict], results: list[dict], names: dict[str, set[str]]) -> None:
    """Write a standalone private page for editing and picking conversations."""
    uid = pipeline_config.USER_ID
    conversations = []
    order = sorted(range(len(rows)), key=lambda i: (bool(results[i]["problems"]), results[i]["sensitive"], i))
    for i in order:
        msgs = rows[i]["messages"]
        alias: dict[str, str] = {}
        for m in msgs:
            if m["author_id"] != uid:
                alias.setdefault(m["author_id"], sc.COLORS[len(alias)])
        memorized = {int(n) for p in results[i]["problems"]
                     for n in re.findall(r"^Moonbot line (\d+) repeats", p)}
        conversations.append({
            "id": i + 1,
            "sensitive": results[i]["sensitive"],
            "lines": [{"speaker": m["speaker"], "text": m["text"], "memorized": n in memorized}
                      for n, m in enumerate(results[i]["lines"], 1)],
            "raw": [{"author": "You (real)" if m["author_id"] == uid else f'{m["author"]} ({alias[m["author_id"]]})',
                     "text": m["real"], "me": m["author_id"] == uid} for m in msgs],
        })
    known = sorted({n for ns in names.values() for n in ns if n.capitalize() not in sc.COLORS})
    data = {"ngram": sc.NGRAM, "colors": sc.COLORS, "names": known, "conversations": conversations}
    data["key"] = hashlib.sha256(json.dumps(conversations).encode()).hexdigest()[:12]
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = Path(__file__).with_name("showcase_editor.html").read_text(encoding="utf-8")
    (OUT_DIR / "editor.html").write_text(page.replace("__DATA__", blob), encoding="utf-8")


def set_output_dir(name: str) -> None:
    global OUT_DIR
    OUT_DIR = sc.OUT_DIR / name


def main():
    parser = argparse.ArgumentParser(description="Roll the model through longer held-out conversations")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Only count usable stretches")
    parser.add_argument("--reuse", action="store_true", help="Reuse raw.json, redo the rewriting only")
    parser.add_argument("--raw-only", action="store_true", help="Stop after generating, skip rewriting")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--min-messages", type=int, default=10)
    parser.add_argument("--max-messages", type=int, default=24)
    parser.add_argument("--min-turns", type=int, default=3, help="Separate turns the model must take")
    parser.add_argument("--max-gap", type=int, default=30, help="Longest pause in minutes")
    parser.add_argument("--history", type=int, default=0,
                        help="Real earlier messages the model sees but the page does not show")
    parser.add_argument("--name", default="rollout", help="Output folder under output/showcase/")
    parser.add_argument("--rewriter", default="qwen2.5:14b")
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    uid = pipeline_config.require_user_id()
    set_output_dir(args.name)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_DIR / "raw.json"
    if args.reuse:
        rows = json.loads(raw_path.read_text())
    else:
        picked = pick_stretches(args.run_dir, args)
        if args.dry_run:
            return
        # A separate process frees all GPU memory on exit, leaving room for Ollama
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            rows = pool.submit(roll_out, args.run_dir, picked, args).result()
        raw_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        if args.raw_only:
            return

    names = add_partial_names(sc.load_known_names())
    replies = [[m["shown"] for m in r["messages"] if m["author_id"] == uid] for r in rows]
    flags = iter(sc.find_memorized([t for r in replies for t in r]))
    results = []
    for i, (row, mine) in enumerate(zip(rows, replies), 1):
        results.append(sanitize_row(row, names, [next(flags) for _ in mine], args))
        print(f"  rewritten {i}/{len(rows)}", flush=True)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    write_editor(rows, results, names)

    flat = [t.strip().lower() for r in replies for t in r]
    repeats = sum(len(r) - len({t.strip().lower() for t in r}) for r in replies)
    ok = sum(not r["problems"] and not r["sensitive"] for r in results)
    print(f"{ok}/{len(rows)} passed, {sum(r['sensitive'] for r in results)} flagged sensitive")
    print(f"{len(flat)} model replies, {repeats} exact self-repeats within a conversation")


if __name__ == "__main__":
    main()
