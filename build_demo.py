#!/usr/bin/env python3
"""Build the standalone showcase page from reviewed conversations.

Reads output/showcase/picks.json and writes output/showcase/demo.html. Both are
gitignored: the conversations are derived from private Discord messages. An
optional "title" on a conversation becomes its channel name.

Usage: poetry run python3 build_demo.py
"""

import argparse
import json
from pathlib import Path

SHOWCASE_DIR = Path("output/showcase")


def build(picks: list[dict]) -> str:
    chats = []
    for c in picks:
        chat = {"messages": [
            {"speaker": m["speaker"], "text": m["text"]}
            for m in c["messages"] if m["text"].strip()
        ]}
        if c.get("title"):
            chat["title"] = c["title"]
        chats.append(chat)
    blob = json.dumps(chats, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("showcase_demo.html").read_text(encoding="utf-8")
    return template.replace("__DATA__", blob)


def main():
    parser = argparse.ArgumentParser(description="Build the standalone showcase page")
    parser.add_argument("--picks", type=Path, default=SHOWCASE_DIR / "picks.json")
    parser.add_argument("--out", type=Path, default=SHOWCASE_DIR / "demo.html")
    args = parser.parse_args()
    picks = json.loads(args.picks.read_text(encoding="utf-8"))
    for n, c in enumerate(picks, 1):
        for i, m in enumerate(c["messages"], 1):
            if m.get("edited"):
                # The page says Moonbot's words are the model's own
                print(f"Warning: chat {n} message {i}: Moonbot's text was edited by hand")
    args.out.write_text(build(picks), encoding="utf-8")
    print(f"{len(picks)} conversations -> {args.out}")


if __name__ == "__main__":
    main()
