#!/usr/bin/env python3
"""Convert Discord training data to ShareGPT format for fine-tuning."""

import json
import argparse
from collections import Counter
from pathlib import Path
from typing import Optional

from pipeline.model_config import (
    ModelConfig,
    load_config,
    load_judgements,
    save_config,
    CONFIG_FILENAME,
)
from pipeline.sample import (
    ConversationSample,
    truncate_and_prepare,
)


def group_consecutive_samples(
    samples: list[dict],
    user_id: str,
    window_seconds: int,
    separator: str = "\n",
) -> list[dict]:
    """Group consecutive target-user messages into single samples.

    Detects "bursts" where the target user sends multiple messages in a row
    within the time window, and merges them into one sample with joined response.

    Args:
        samples: Raw sample dicts from training_data.json
        user_id: Target user's Discord ID
        window_seconds: Max seconds between consecutive messages to group
        separator: String to join grouped message contents

    Returns:
        New list of sample dicts with bursts merged
    """
    from datetime import datetime

    # Group samples by channel, preserving order
    by_channel: dict[str, list[dict]] = {}
    for s in samples:
        ch = s.get("channel_id", "unknown")
        by_channel.setdefault(ch, []).append(s)

    # Sort each channel by response timestamp
    for ch_samples in by_channel.values():
        ch_samples.sort(key=lambda s: s.get("response", {}).get("timestamp", ""))

    result = []

    for ch_samples in by_channel.values():
        i = 0
        while i < len(ch_samples):
            current = ch_samples[i]
            burst = [current]

            # Look ahead for consecutive messages from the target user
            j = i + 1
            while j < len(ch_samples):
                prev_resp = burst[-1].get("response", {})
                next_sample = ch_samples[j]
                next_ctx = next_sample.get("context", [])

                # Check: last context message must be from the target user
                # (i.e., the previous response IS the context for this message)
                if not next_ctx or next_ctx[-1].get("author_id") != user_id:
                    break

                # Check time gap
                prev_ts = prev_resp.get("timestamp", "")
                next_ts = next_sample.get("response", {}).get("timestamp", "")
                if not prev_ts or not next_ts:
                    break

                try:
                    t1 = datetime.fromisoformat(prev_ts.replace("Z", "+00:00").replace("+00:00+00:00", "+00:00"))
                    t2 = datetime.fromisoformat(next_ts.replace("Z", "+00:00").replace("+00:00+00:00", "+00:00"))
                    gap = (t2 - t1).total_seconds()
                except (ValueError, TypeError):
                    break

                if gap > window_seconds:
                    break

                burst.append(next_sample)
                j += 1

            if len(burst) == 1:
                result.append(current)
            else:
                # Merge burst: keep first sample's context/reply_context,
                # join non-empty response contents, use last timestamp
                parts = []
                for b in burst:
                    content = b.get("response", {}).get("content", "")
                    if content and content.strip():
                        parts.append(content)

                if not parts:
                    # All empty — skip entire burst
                    i = j
                    continue

                merged = dict(current)
                merged["response"] = dict(current.get("response", {}))
                merged["response"]["content"] = separator.join(parts)
                merged["response"]["timestamp"] = burst[-1].get("response", {}).get("timestamp", "")
                result.append(merged)

            i = j

    # Re-sort by response timestamp across all channels
    result.sort(key=lambda s: s.get("response", {}).get("timestamp", ""))

    return result


def build_name_map(input_path: Path, target_user_id: str) -> dict[str, str]:
    """Build a user ID → display name mapping from training data.

    Scans all context and reply_context messages, picks the most frequent
    display name per user ID. Excludes the target user (already handled
    by ModelConfig.display_name).

    Args:
        input_path: Path to training_data.json
        target_user_id: Target user's Discord ID (excluded from map)

    Returns:
        Dict mapping user_id → most frequent display name
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Count name occurrences per user ID
    name_counts: dict[str, Counter] = {}

    for sample in data.get("samples", []):
        for msg in sample.get("context", []):
            uid = msg.get("author_id", "")
            name = msg.get("author", "")
            if uid and name and uid != target_user_id:
                if uid not in name_counts:
                    name_counts[uid] = Counter()
                name_counts[uid][name] += 1

        for msg in sample.get("reply_context", []) or []:
            uid = msg.get("author_id", "")
            name = msg.get("author", "")
            if uid and name and uid != target_user_id:
                if uid not in name_counts:
                    name_counts[uid] = Counter()
                name_counts[uid][name] += 1

    # Pick most frequent name per user
    return {uid: counter.most_common(1)[0][0] for uid, counter in name_counts.items()}


def convert_training_data(
    input_path: Path,
    output_path: Path,
    tokenizer,
    max_seq_length: int,
    format_type: str = "sharegpt",
    model_config: Optional[ModelConfig] = None,
    min_response_length: int = 0,
    judgements: Optional[dict] = None,
    min_score: int = 3,
) -> dict:
    """Convert training data to fine-tuning format.

    Args:
        input_path: Path to training_data.json
        output_path: Path for output JSONL file
        tokenizer: HuggingFace tokenizer for token-aware truncation
        max_seq_length: Max token count for truncation
        format_type: "sharegpt" or "chatml"
        model_config: Model configuration (for system prompt, context size, etc.)
        min_response_length: Skip samples with shorter responses
        judgements: Optional dict mapping sample ID → {"score": N, "reasoning": "..."}
        min_score: Minimum judge score to keep (samples with score 0 are always kept)

    Returns:
        Statistics dict
    """
    if model_config is None:
        model_config = ModelConfig()

    print(f"Loading training data from {input_path}...")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_samples = data["samples"]
    user_id = data.get("user_id")
    print(f"Found {len(raw_samples)} samples")

    # Group consecutive target-user messages into bursts
    if model_config.burst_window_seconds is not None and user_id:
        pre_count = len(raw_samples)
        raw_samples = group_consecutive_samples(
            raw_samples, user_id,
            model_config.burst_window_seconds,
            model_config.burst_separator,
        )
        grouped = pre_count - len(raw_samples)
        bursts = sum(1 for _ in raw_samples if model_config.burst_separator in (_.get("response", {}).get("content", "") or ""))
        print(f"Burst grouping ({model_config.burst_window_seconds}s window): {pre_count} → {len(raw_samples)} samples ({grouped} merged, {bursts} multi-message)")

    print(f"Context messages per sample: {model_config.context_messages}")
    print(f"Token-aware truncation enabled (max_seq_length={max_seq_length})")

    if judgements:
        print(f"Judgement filtering enabled: min_score={min_score} ({len(judgements)} scored samples)")

    stats = {
        "total_input": len(raw_samples),
        "converted": 0,
        "skipped_short": 0,
        "skipped_empty": 0,
        "skipped_low_score": 0,
        "truncated_samples": 0,
        "total_messages_dropped": 0,
        "still_over_limit": 0,
    }

    converted = []

    for raw in raw_samples:
        sample = ConversationSample.from_dict(raw)

        # Skip empty responses
        if sample.response is None or not sample.response.content or not sample.response.content.strip():
            stats["skipped_empty"] += 1
            continue

        # Skip short responses
        if len(sample.response.content) < min_response_length:
            stats["skipped_short"] += 1
            continue

        # Skip low-scoring samples (score 0 = unparseable, always kept)
        if judgements and sample.id in judgements:
            score = judgements[sample.id].get("score", 0)
            if score != 0 and score < min_score:
                stats["skipped_low_score"] += 1
                continue

        # Token-aware truncation
        prepared, dropped, still_over = truncate_and_prepare(
            sample, model_config, tokenizer, max_seq_length, user_id
        )
        if dropped > 0:
            stats["truncated_samples"] += 1
            stats["total_messages_dropped"] += dropped
        if still_over:
            stats["still_over_limit"] += 1
            continue

        # Serialize based on format
        if format_type == "sharegpt":
            converted.append(prepared.to_sharegpt())
        else:
            converted.append(prepared.to_chatml())

        stats["converted"] += 1

    # Write JSONL
    print(f"Writing {len(converted)} samples to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        for item in converted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return stats


def run_conversion_pipeline(
    output_path: Path,
    model_config: ModelConfig,
    input_path: Path = Path("output/training_data.json"),
) -> dict:
    """Run the full conversion pipeline.

    Args:
        output_path: Path for output JSONL file
        model_config: Model configuration (controls format, context size, model_name, etc.)
        input_path: Path to training_data.json

    Returns:
        Statistics dict from convert_training_data()
    """
    judgements = load_judgements(model_config.judgements_path)

    # Validate input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build name map from training data
    with open(input_path, "r", encoding="utf-8") as f:
        td = json.load(f)
    user_id_from_data = td.get("user_id", "")
    name_map = build_name_map(input_path, user_id_from_data)
    model_config.name_map = name_map
    print(f"Built name map: {len(name_map)} users")

    # Save config alongside training data
    config_path = output_path.parent / CONFIG_FILENAME
    save_config(model_config, config_path)
    print(f"Saved model config to {config_path}")
    if model_config.use_system_prompt:
        print(f"  Prompt template: {model_config.system_prompt}...")
    else:
        print("  Prompt template: disabled (raw conversation only)")

    # Load tokenizer for token-aware truncation
    from pipeline.model_config import get_hf_model_id, load_tokenizer

    hf_model_name = get_hf_model_id(model_config.model_name)
    print(f"\nLoading tokenizer from {hf_model_name}...")
    tokenizer = load_tokenizer(model_config.model_name)
    max_seq_length = model_config.max_seq_length

    # Convert
    stats = convert_training_data(
        input_path=input_path,
        output_path=output_path,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        format_type=model_config.format_type,
        model_config=model_config,
        min_response_length=model_config.min_response_length,
        judgements=judgements,
        min_score=model_config.min_score,
    )

    return stats


def print_conversion_stats(stats: dict):
    """Print conversion and truncation statistics."""
    print("\n=== Conversion Statistics ===")
    print(f"Total input samples:  {stats['total_input']}")
    print(f"Successfully converted: {stats['converted']}")
    print(f"Skipped (empty):      {stats['skipped_empty']}")
    print(f"Skipped (too short):  {stats['skipped_short']}")
    if stats.get("skipped_low_score", 0):
        print(f"Skipped (low score):  {stats['skipped_low_score']}")

    print(f"\n=== Truncation Statistics ===")
    truncated = stats.get("truncated_samples", 0)
    converted = stats.get("converted", 0)
    pct = (truncated / converted * 100) if converted else 0
    print(f"Samples truncated:       {truncated} / {converted} ({pct:.1f}%)")
    dropped = stats.get("total_messages_dropped", 0)
    avg = (dropped / truncated) if truncated else 0
    print(f"Context messages dropped: {dropped} (avg {avg:.1f} per truncated sample)")
    over = stats.get("still_over_limit", 0)
    if over:
        print(f"Samples still over limit: {over} (response too long)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Discord training data to fine-tuning format"
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to model_config.json"
    )
    args = parser.parse_args()

    if not args.config.exists():
        print(f"Error: Config file not found: {args.config}")
        return 1

    print(f"Loading config from {args.config}...")
    model_config = load_config(args.config)

    try:
        stats = run_conversion_pipeline(
            output_path=Path("output/train.jsonl"),
            model_config=model_config,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1

    print_conversion_stats(stats)
    print(f"\nOutput: output/train.jsonl")

    return 0


if __name__ == "__main__":
    exit(main())
