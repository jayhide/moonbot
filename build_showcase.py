#!/usr/bin/env python3
"""Build anonymized showcase conversations from held-out samples.

Everything runs locally. Raw messages go only to the fine-tuned model and to a
local Ollama model that paraphrases them. Only counts are printed, never text.
The fine-tuned model's replies are kept verbatim, except that known usernames
become colors; replies that repeat someone else's message are rejected.

Stages (each can be run alone with --stage):
  generate  pick short unseen samples, run the fine-tuned model -> raw.json
  sanitize  paraphrase context lines, swap usernames for colors     -> candidates.json
                                                                 -> review.html

All output lands in output/showcase/ (gitignored). The automated checks catch
copied phrases and known usernames. They cannot recognize every real name or
in-joke, so a human must read review.html before anything is published.

Usage:
  poetry run python3 build_showcase.py output/<run> --count 24
"""

import argparse
import json
import random
import re
import urllib.request
from dataclasses import replace
from html import escape
from pathlib import Path

from pipeline import config as pipeline_config
from pipeline.formatting import contains_url
from pipeline.sample import ConversationSample, truncate_and_prepare

OUT_DIR = Path(pipeline_config.OUTPUT_DIR) / "showcase"
OLLAMA_URL = "http://localhost:11434/api/chat"
COLORS = ["Red", "Blue", "Green", "Orange", "Purple", "Yellow", "Teal", "Pink"]
MARKUP = re.compile(r"\[(image|video|file|link|sticker)\]|<[@#:a]|```")
MENTION = re.compile(r"(?<!\w)@(?!everyone\b|here\b)(\w[\w.]*)")
NGRAM = 6  # A shared run of this many words counts as verbatim
MEMORIZED_NGRAM = 8  # Same, for model replies against all training messages

REWRITE_PROMPT = """\
You anonymize casual Discord chats so they can be shown publicly.

You get JSON with "lines" to rewrite and the "next_reply" that follows them. Rewrite EVERY entry in "lines" and return the same number of lines in the same order. Do not rewrite or return "next_reply"; it will be shown as is, so it must still make sense after your rewritten lines.

Rules:
- Say the same general thing in different words. Never reuse a run of 4 or more words from the original.
- Keep the tone, slang, lowercase or punctuation habits, emoji and approximate length. It must still read like a chat, not a summary.
- Each line must still make sense as a reply to the lines before it.
- Replace identifying details with generic ones: real names, places, schools, employers, dates, ages, exact numbers, handles, server in-jokes.
- Speaker labels such as Red or Blue are already fake. Keep them if they appear in the text. Call any other person "a friend".
- Public things like games, shows and fictional characters may stay.
- Do not add a speaker label to the text, and do not add facts.

Set "sensitive" to true if the chat involves health, sex, relationships, family trouble, money, legal trouble, \
politics, slurs, or gossip about a specific person. Otherwise false."""


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def ngrams(text: str, n: int = NGRAM) -> set[tuple]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


# ── Stage 1: select and generate ─────────────────────────────

def is_showable(sample: ConversationSample, n_context: int) -> bool:
    """Short, text-only, non-reply exchange that ends on someone else's message."""
    if sample.reply_context is not None or len(sample.context) < n_context:
        return False
    ctx = sample.context[-n_context:]
    for m in ctx:
        if not m.content.strip() or len(m.content) > 200:
            return False
        if MARKUP.search(m.content) or contains_url(m.content):
            return False
    last = ctx[-1]
    return (
        last.author_id != pipeline_config.USER_ID
        and len(words(last.content)) >= 3
        and len({m.author_id for m in ctx}) >= 2
    )


def generate(run_dir: Path, args) -> None:
    import torch
    from inference import generate_response, load_model

    data_path = run_dir / "model" / "unseen_eval" / "training_data.json"
    samples = [
        ConversationSample.from_dict(s)
        for s in json.loads(data_path.read_text())["samples"]
    ]
    pool = [s for s in samples if is_showable(s, args.context)]
    random.Random(args.seed).shuffle(pool)

    # Avoid near-duplicates: no two picks may share a context message
    picked, used = [], set()
    for s in pool:
        keys = {(m.author_id, m.timestamp) for m in s.context[-args.context:]}
        if keys & used:
            continue
        used |= keys
        picked.append(s)
        if len(picked) == args.count:
            break
    print(f"{len(samples)} unseen, {len(pool)} showable, {len(picked)} picked")

    model, tokenizer, model_config = load_model(run_dir / "model" / "adapter")
    torch.manual_seed(args.seed)

    rows = []
    for i, s in enumerate(picked, 1):
        # The model sees exactly the messages the showcase displays
        ctx = s.context[-args.context:]
        short = replace(s, context=ctx, response=None)
        prepared, dropped, _ = truncate_and_prepare(
            short, replace(model_config, staleness_cutoff_minutes=0), tokenizer,
            model_config.max_seq_length, user_id=pipeline_config.USER_ID,
        )
        if dropped:
            raise RuntimeError("Short sample was truncated unexpectedly")
        result = generate_response(model, tokenizer, prepared, model_config=model_config)
        rows.append({
            "context": [
                {"author": m.author, "author_id": m.author_id, "content": m.content}
                for m in ctx
            ],
            "model_response": result.response,
            "real_response": s.response.content,
        })
        print(f"  generated {i}/{len(picked)}", flush=True)
    (OUT_DIR / "raw.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


# ── Stage 2: paraphrase and check ────────────────────────────

def load_known_names() -> dict[str, set[str]]:
    """Map author ID -> every username/nickname seen in the raw exports."""
    names: dict[str, set[str]] = {}
    for path in Path(pipeline_config.EXPORTS_DIR).rglob("*.json"):
        try:
            messages = json.loads(path.read_text(encoding="utf-8")).get("messages", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        for m in messages:
            a = m.get("author", {})
            found = {a.get("name"), a.get("nickname")} - {None, ""}
            names.setdefault(a.get("id", ""), set()).update(n for n in found if len(n) >= 3)
    names.pop(pipeline_config.USER_ID, None)
    return names


def name_pattern(name: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)


class NameSwapper:
    """Replace known usernames and @mentions with one fake color per person."""

    def __init__(self, names: dict[str, set[str]], speaker_ids: list[str]):
        self.alias: dict[str, str] = {}
        for aid in speaker_ids:  # People in the chat get the first colors
            if aid != pipeline_config.USER_ID:
                self.label(aid)
        self.known = sorted(
            ((name_pattern(n), n, aid) for aid, ns in names.items() for n in ns),
            key=lambda t: -len(t[1]),
        )

    def label(self, person: str) -> str:
        if person not in self.alias:
            used = len(self.alias)
            self.alias[person] = COLORS[used] if used < len(COLORS) else "a friend"
        return self.alias[person]

    def swap(self, text: str) -> str:
        for pattern, _, aid in self.known:
            if pattern.search(text):
                text = pattern.sub(self.label(aid), text)

        def mention(m: re.Match) -> str:
            word = m.group(1)
            if word in COLORS or word in ("Moon", "a"):
                return word
            return self.label("@" + word.lower())  # Unknown handle: give it its own color

        return MENTION.sub(mention, text)

    def leak_patterns(self) -> list[re.Pattern]:
        """Patterns for names that must not survive (names that are colors can't be checked)."""
        return [p for p, n, _ in self.known if n.capitalize() not in COLORS]


def call_ollama(model: str, messages: list[dict], n_lines: int, temperature: float) -> dict:
    schema = {
        "type": "object",
        "properties": {
            "sensitive": {"type": "boolean"},
            "lines": {
                "type": "array", "items": {"type": "string"},
                "minItems": n_lines, "maxItems": n_lines,
            },
        },
        "required": ["sensitive", "lines"],
    }
    body = json.dumps({
        "model": model, "messages": messages, "stream": False, "format": schema,
        "options": {"temperature": temperature, "num_ctx": 4096, "num_predict": 1024},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(json.loads(resp.read())["message"]["content"])


def find_problems(originals: list[str], rewritten: list[str], patterns: list[re.Pattern]) -> list[str]:
    """Return human-readable problems that never quote the raw text."""
    if len(rewritten) != len(originals):
        return [f"expected {len(originals)} lines, got {len(rewritten)}"]
    source = set().union(*(ngrams(o) for o in originals))
    problems = []
    for i, (old, new) in enumerate(zip(originals, rewritten), 1):
        if not new.strip():
            problems.append(f"line {i} is empty")
        if ngrams(new) & source:
            problems.append(f"line {i} copies {NGRAM}+ words in a row")
        elif len(words(old)) >= 3 and words(old) == words(new):
            problems.append(f"line {i} is unchanged")
        if any(p.search(new) for p in patterns):
            problems.append(f"line {i} contains a real username")
        if MARKUP.search(new) or MENTION.search(new) or contains_url(new) or re.search(r"\d{5,}", new):
            problems.append(f"line {i} contains a link, mention or ID")
    return problems


def find_memorized(replies: list[str]) -> list[bool]:
    """Flag replies sharing a long word run with another person's training message."""
    wanted = [ngrams(t, MEMORIZED_NGRAM) for t in replies]
    everything = set().union(*wanted)
    hits: set[tuple] = set()
    path = Path(pipeline_config.OUTPUT_DIR) / pipeline_config.OUTPUT_FILE
    seen = set()
    for s in json.loads(path.read_text(encoding="utf-8"))["samples"]:
        for m in s["context"] + (s.get("reply_context") or []):
            if m["author_id"] != pipeline_config.USER_ID and m["content"] not in seen:
                seen.add(m["content"])
                hits |= ngrams(m["content"], MEMORIZED_NGRAM) & everything
    return [bool(w & hits) for w in wanted]


def sanitize_row(row: dict, names: dict[str, set[str]], args, memorized: bool = False) -> dict:
    # Swap names before the rewriter sees them
    swapper = NameSwapper(names, [m["author_id"] for m in row["context"]])
    patterns = swapper.leak_patterns()
    speakers = [swapper.alias.get(m["author_id"], "Moon") for m in row["context"]]
    originals = [m["content"] for m in row["context"]]
    masked = [swapper.swap(t) for t in originals]
    reply = swapper.swap(row["model_response"])

    # The reply is shown verbatim, so problems here reject it rather than rewrite it
    reply_problems = []
    if not reply.strip():
        reply_problems.append("reply is empty")
    if ngrams(reply) & set().union(*(ngrams(o) for o in originals)):
        reply_problems.append("reply quotes the raw conversation")
    if memorized:
        reply_problems.append("reply repeats someone's training message")
    if MARKUP.search(reply) or contains_url(reply) or re.search(r"\d{5,}", reply):
        reply_problems.append("reply contains a link, mention or ID")

    payload = json.dumps(
        {
            "lines": [{"speaker": s, "text": t} for s, t in zip(speakers, masked)],
            "next_reply": {"speaker": "Moon", "text": reply},
        },
        ensure_ascii=False,
    )
    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": payload},
    ]
    sensitive, lines, problems = False, [], ["not attempted"]
    for attempt in range(args.attempts):
        try:
            out = call_ollama(args.rewriter, messages, len(originals), 0.6 + 0.1 * attempt)
        except (json.JSONDecodeError, TimeoutError):  # Runaway output hit the cap
            lines, problems = [], ["rewriter returned no usable output"]
            continue
        lines = out["lines"]
        sensitive = sensitive or out["sensitive"]
        problems = find_problems(originals, lines, patterns)
        if not problems:
            break
        messages = messages[:2] + [
            {"role": "assistant", "content": json.dumps(out, ensure_ascii=False)},
            {"role": "user", "content": "Fix these and return all lines again: " + "; ".join(problems)},
        ]

    return {
        "messages": [{"speaker": s, "text": t} for s, t in zip(speakers, lines)],
        "moonbot": reply,
        "sensitive": sensitive,
        "problems": problems + reply_problems,
    }


REVIEW_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Showcase review (private)</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { color-scheme: light dark; --line: light-dark(#d5d8de, #3a3e46); --dim: light-dark(#5c6370, #a0a7b4);
  --card: light-dark(#fff, #23262c); --bot: light-dark(#eceafd, #35315a); }
body { font: 16px/1.5 system-ui, sans-serif; max-width: 1100px; margin: 0 auto; padding: 24px;
  background: light-dark(#f5f6f8, #191b1f); color: light-dark(#1d2026, #e8eaee); }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 0; } h3 { font-size: 14px; margin: 0 0 8px; color: var(--dim); }
.bar { position: sticky; top: 0; z-index: 1; display: flex; gap: 16px; align-items: center; padding: 12px 0;
  background: light-dark(#f5f6f8, #191b1f); border-bottom: 1px solid var(--line); margin-bottom: 20px; }
button { font: inherit; padding: 6px 14px; cursor: pointer; }
section { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 16px; margin-bottom: 16px; }
header { display: flex; gap: 16px; align-items: baseline; flex-wrap: wrap; margin-bottom: 12px; }
header label { margin-left: auto; cursor: pointer; } .why { color: light-dark(#a4301f, #ff9d8c); }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; } .cols > div { min-width: 0; }
@media (max-width: 720px) { .cols { grid-template-columns: 1fr; } }
p { margin: 0 0 6px; padding: 2px 6px; overflow-wrap: anywhere; white-space: pre-wrap; } p.bot { background: var(--bot); border-radius: 4px; }
.raw { color: var(--dim); } [contenteditable]:hover { outline: 1px dashed var(--dim); }
</style></head><body>
<h1>Showcase review</h1>
<p>Private: the right-hand column has raw messages. Tick the ones to keep. Click any rewritten line to edit it. Moonbot replies are the model's exact output, with usernames swapped for colors.
Look for real names, in-jokes and stories a friend would recognize.</p>
<div class="bar"><button id="save">Download picks</button><span id="count">0 picked</span></div>
__CARDS__
<script>
const picks = () => [...document.querySelectorAll("section")].filter(s => s.querySelector("input").checked);
const count = () => document.getElementById("count").textContent = picks().length + " picked";
document.addEventListener("change", count); count();
document.getElementById("save").onclick = () => {
  const data = picks().map(s => ({ id: +s.dataset.id,
    messages: [...s.querySelectorAll(".new p:not(.bot)")].map(p => ({
      speaker: p.dataset.speaker, text: p.querySelector("span").innerText.trim() })),
    moonbot: s.querySelector(".new .bot span").innerText.trim() }));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  a.download = "showcase_picks.json"; a.click();
};
</script></body></html>
"""


def write_review(rows: list[dict], results: list[dict]) -> None:
    """Write a standalone local page showing each rewrite beside its original."""
    def line(speaker, text, cls="", edit=False):
        attr = ' contenteditable="plaintext-only"' if edit else ""
        return (f'<p class="{cls}" data-speaker="{escape(speaker)}"><b>{escape(speaker)}:</b> '
                f"<span{attr}>{escape(text)}</span></p>")

    cards = []
    order = sorted(range(len(rows)), key=lambda i: (bool(results[i]["problems"]), results[i]["sensitive"], i))
    for i in order:
        row, res = rows[i], results[i]
        why = res["problems"] + (["flagged sensitive"] if res["sensitive"] else [])
        new = [line(m["speaker"], m["text"], edit=True) for m in res["messages"]]
        new.append(line("Moonbot", res["moonbot"], "bot"))
        raw = [line(m["author"], m["content"]) for m in row["context"]]
        raw.append(line("Moonbot", row["model_response"], "bot"))
        raw.append(line("What you really said", row["real_response"]))
        status = f'<span class="why">Rejected: {escape("; ".join(why))}</span>' if why else "<span>Passed checks</span>"
        cards.append(
            f'<section data-id="{i + 1}"><header><h2>Conversation {i + 1}</h2>{status}'
            f'<label><input type="checkbox" autocomplete="off"> Keep</label></header><div class="cols">'
            f'<div class="new"><h3>Rewritten</h3>{"".join(new)}</div>'
            f'<div class="raw"><h3>Raw (private)</h3>{"".join(raw)}</div></div></section>'
        )
    (OUT_DIR / "review.html").write_text(REVIEW_PAGE.replace("__CARDS__", "\n".join(cards)), encoding="utf-8")


def sanitize(args) -> None:
    rows = json.loads((OUT_DIR / "raw.json").read_text())
    names = load_known_names()
    print(f"Loaded names for {len(names)} other users")
    memorized = find_memorized([row["model_response"] for row in rows])
    results = []
    for i, row in enumerate(rows, 1):
        results.append(sanitize_row(row, names, args, memorized[i - 1]))
        print(f"  rewritten {i}/{len(rows)}", flush=True)

    write_review(rows, results)
    passed = [
        {"id": i, "messages": r["messages"], "moonbot": r["moonbot"]}
        for i, r in enumerate(results, 1)
        if not r["problems"] and not r["sensitive"]
    ]
    (OUT_DIR / "candidates.json").write_text(json.dumps(passed, indent=2, ensure_ascii=False))
    print(
        f"{len(passed)}/{len(rows)} passed, "
        f"{sum(r['sensitive'] for r in results)} flagged sensitive, "
        f"{sum(bool(r['problems']) for r in results)} failed checks"
    )


def main():
    parser = argparse.ArgumentParser(description="Build anonymized showcase conversations")
    parser.add_argument("run_dir", type=Path, help="e.g. output/<run-name>")
    parser.add_argument("--stage", choices=["generate", "sanitize", "all"], default="all")
    parser.add_argument("--count", type=int, default=24, help="Conversations to generate")
    parser.add_argument("--context", type=int, default=5, help="Context messages per conversation")
    parser.add_argument("--rewriter", default="qwen2.5:14b", help="Local Ollama model")
    parser.add_argument("--attempts", type=int, default=4, help="Rewrite attempts per conversation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pipeline_config.require_user_id()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("generate", "all"):
        generate(args.run_dir, args)
    if args.stage in ("sanitize", "all"):
        if args.stage == "all":
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        sanitize(args)


if __name__ == "__main__":
    main()
