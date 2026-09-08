#!/usr/bin/env python3
"""Preview training samples for quality checking."""

import argparse
import json
import random
from pathlib import Path


def load_samples(path: Path) -> list[dict]:
    """Load samples from JSONL file."""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def format_sample(sample: dict, index: int, total: int) -> str:
    """Format a sample for display."""
    lines = [f"\n{'='*60}"]
    lines.append(f"Sample {index + 1} of {total}")
    lines.append("=" * 60)

    conversations = sample.get("conversations", [])

    for turn in conversations:
        role = turn.get("from", turn.get("role", "unknown"))
        content = turn.get("value", turn.get("content", ""))

        # Color-code roles
        if role in ("human", "user"):
            lines.append(f"\n[CONTEXT]")
            lines.append("-" * 40)
            lines.append(content)
        elif role in ("gpt", "assistant"):
            lines.append(f"\n[RESPONSE]")
            lines.append("-" * 40)
            lines.append(content)
        elif role == "system":
            lines.append(f"\n[SYSTEM] {content}")

    return "\n".join(lines)


def interactive_browse(samples: list[dict]):
    """Browse samples interactively."""
    index = 0
    total = len(samples)

    print(f"\nLoaded {total} samples. Commands:")
    print("  Enter/n = next, p = previous, r = random")
    print("  g <num> = go to sample, q = quit")

    while True:
        print(format_sample(samples[index], index, total))

        try:
            cmd = input("\n> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if cmd in ("", "n", "next"):
            index = (index + 1) % total
        elif cmd in ("p", "prev", "previous"):
            index = (index - 1) % total
        elif cmd in ("r", "random"):
            index = random.randint(0, total - 1)
        elif cmd.startswith("g "):
            try:
                new_index = int(cmd[2:]) - 1
                if 0 <= new_index < total:
                    index = new_index
                else:
                    print(f"Invalid index. Must be 1-{total}")
            except ValueError:
                print("Usage: g <number>")
        elif cmd in ("q", "quit", "exit"):
            print("Goodbye!")
            break
        else:
            print("Unknown command. Try: n, p, r, g <num>, q")


def show_random_samples(samples: list[dict], count: int):
    """Show random samples without interaction."""
    total = len(samples)
    indices = random.sample(range(total), min(count, total))

    for i, idx in enumerate(indices):
        print(format_sample(samples[idx], idx, total))
        if i < len(indices) - 1:
            print("\n")


def show_statistics(samples: list[dict]):
    """Show statistics about the samples."""
    total = len(samples)

    # Analyze response lengths
    response_lengths = []
    context_lengths = []

    for sample in samples:
        conversations = sample.get("conversations", [])
        for turn in conversations:
            role = turn.get("from", turn.get("role", ""))
            content = turn.get("value", turn.get("content", ""))

            if role in ("gpt", "assistant"):
                response_lengths.append(len(content))
            elif role in ("human", "user"):
                context_lengths.append(len(content))

    print(f"\n{'='*60}")
    print("Training Data Statistics")
    print("=" * 60)
    print(f"Total samples: {total}")

    if response_lengths:
        print(f"\nResponse lengths (chars):")
        print(f"  Min: {min(response_lengths)}")
        print(f"  Max: {max(response_lengths)}")
        print(f"  Avg: {sum(response_lengths) / len(response_lengths):.1f}")
        print(f"  Median: {sorted(response_lengths)[len(response_lengths)//2]}")

        # Length distribution
        brackets = [(0, 10), (10, 50), (50, 100), (100, 200), (200, 500), (500, float('inf'))]
        print(f"\nResponse length distribution:")
        for low, high in brackets:
            count = sum(1 for l in response_lengths if low <= l < high)
            pct = count / len(response_lengths) * 100
            label = f"{low}-{high}" if high != float('inf') else f"{low}+"
            bar = "█" * int(pct / 2)
            print(f"  {label:>8}: {bar} {count} ({pct:.1f}%)")

    if context_lengths:
        print(f"\nContext lengths (chars):")
        print(f"  Min: {min(context_lengths)}")
        print(f"  Max: {max(context_lengths)}")
        print(f"  Avg: {sum(context_lengths) / len(context_lengths):.1f}")


def main():
    parser = argparse.ArgumentParser(description="Preview training samples")
    parser.add_argument(
        "file",
        type=Path,
        nargs="?",
        default=Path("output/train.jsonl"),
        help="Training data JSONL file (default: output/train.jsonl)"
    )
    parser.add_argument(
        "-n", "--count",
        type=int,
        default=None,
        help="Show N random samples and exit (no interaction)"
    )
    parser.add_argument(
        "-s", "--stats",
        action="store_true",
        help="Show statistics only"
    )
    parser.add_argument(
        "--short",
        type=int,
        default=None,
        help="Show samples with responses shorter than N chars"
    )
    parser.add_argument(
        "--long",
        type=int,
        default=None,
        help="Show samples with responses longer than N chars"
    )

    args = parser.parse_args()

    if not args.file.exists():
        print(f"Error: File not found: {args.file}")
        print("Run convert_to_training_format.py first to create training data.")
        return 1

    samples = load_samples(args.file)
    print(f"Loaded {len(samples)} samples from {args.file}")

    # Filter by length if requested
    if args.short or args.long:
        filtered = []
        for sample in samples:
            conversations = sample.get("conversations", [])
            for turn in conversations:
                role = turn.get("from", turn.get("role", ""))
                content = turn.get("value", turn.get("content", ""))
                if role in ("gpt", "assistant"):
                    if args.short and len(content) < args.short:
                        filtered.append(sample)
                    elif args.long and len(content) > args.long:
                        filtered.append(sample)
        samples = filtered
        print(f"Filtered to {len(samples)} samples")

    if not samples:
        print("No samples to show.")
        return 0

    if args.stats:
        show_statistics(samples)
    elif args.count:
        show_random_samples(samples, args.count)
    else:
        interactive_browse(samples)

    return 0


if __name__ == "__main__":
    exit(main())
