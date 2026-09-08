#!/usr/bin/env python3
"""Extract training data from Discord message exports.

Creates training samples with context messages followed by the target user's response.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from dateutil.parser import isoparse

from pipeline import config
from pipeline.context import (
    collect_context,
    collect_reply_anchored_context,
    get_reply_target_id,
    is_low_quality_context_window,
    is_valid_message_type,
)
from pipeline.formatting import (
    get_author_id,
    contains_url,
)
from pipeline.sample import ConversationSample, Response


def load_exports(exports_dir: str) -> list[dict]:
    """Load all JSON export files from the exports directory."""
    exports_path = Path(exports_dir)
    all_messages = []

    if not exports_path.exists():
        print(f"Error: Exports directory '{exports_dir}' does not exist.")
        print("Please create it and add your Discord JSON exports.")
        return []

    json_files = list(exports_path.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in '{exports_dir}'.")
        return []

    loaded_count = 0
    for json_file in json_files:
        print(f"Loading {json_file.name}...")
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"  WARNING: Skipping corrupted file: {e}")
            continue

        channel_id = data.get("channel", {}).get("id", "unknown")
        channel_name = data.get("channel", {}).get("name", "unknown")

        for msg in data.get("messages", []):
            msg["_channel_id"] = channel_id
            msg["_channel_name"] = channel_name
            all_messages.append(msg)

        loaded_count += 1

    print(f"Loaded {len(all_messages)} total messages from {loaded_count} files.")
    return all_messages


def get_message_id(message: dict) -> str:
    """Get the message ID."""
    return message.get("id", "")


def format_response(message: dict) -> Response:
    """Format the user's response message."""
    reply_to_id = get_reply_target_id(message)
    return Response(
        content=message.get("content", ""),
        timestamp=message.get("timestamp", ""),
        is_reply=reply_to_id is not None,
        reply_to_id=reply_to_id,
    )


def extract_samples(
    messages: list[dict],
    user_id: str,
    context_window: int = 5,
    exclude_bots: bool = True,
    filter_urls: bool = False,
    max_response_time: float | None = None,
) -> tuple[list[ConversationSample], dict]:
    """Extract training samples from messages.

    For each message from the target user, creates a sample with:
    - Up to `context_window` preceding messages (excluding bots if configured)
    - The replied-to message if it's a reply and not already in context
    - The user's response

    Returns:
        Tuple of (samples list, statistics dict)
    """
    # Group messages by channel and sort chronologically
    channels: dict[str, list[dict]] = {}
    channel_names: dict[str, str] = {}
    for msg in messages:
        channel_id = msg.get("_channel_id", "unknown")
        if channel_id not in channels:
            channels[channel_id] = []
            channel_names[channel_id] = msg.get("_channel_name", "unknown")
        channels[channel_id].append(msg)

    # Sort each channel's messages by timestamp
    for channel_id in channels:
        channels[channel_id].sort(key=lambda m: m.get("timestamp", ""))

    # Build a lookup table for all messages by ID (for reply handling)
    message_lookup: dict[str, dict] = {get_message_id(m): m for m in messages}

    samples = []
    seen_ids = set()

    # Statistics
    stats = {
        "skipped_empty": 0,
        "skipped_non_default": 0,
        "skipped_duplicate": 0,
        "skipped_urls": 0,
        "skipped_response_time": 0,
        "skipped_low_quality_context": 0,
    }

    for channel_id, channel_messages in channels.items():
        channel_index = {get_message_id(m): idx for idx, m in enumerate(channel_messages)}

        for i, msg in enumerate(channel_messages):
            # Only process messages from the target user
            if get_author_id(msg) != user_id:
                continue

            msg_id = get_message_id(msg)

            # Skip duplicates
            if msg_id in seen_ids:
                stats["skipped_duplicate"] += 1
                continue
            seen_ids.add(msg_id)

            # Skip non-default message types (system messages, etc.)
            if not is_valid_message_type(msg):
                stats["skipped_non_default"] += 1
                continue

            # Skip empty messages (image-only posts)
            if not msg.get("content", "").strip():
                stats["skipped_empty"] += 1
                continue

            # Skip messages containing URLs (if filter enabled)
            if filter_urls and contains_url(msg.get("content", "")):
                stats["skipped_urls"] += 1
                continue

            # Collect context messages
            context = collect_context(
                channel_messages,
                end_idx=i,
                window=context_window,
                exclude_bots=exclude_bots,
                current_msg=msg,
                message_lookup=message_lookup,
            )

            # Collect reply-anchored context for reply messages
            reply_context = None
            reply_to_id = get_reply_target_id(msg)
            if reply_to_id is not None:
                reply_target_idx = channel_index.get(reply_to_id)
                if reply_target_idx is not None:
                    reply_context = collect_reply_anchored_context(
                        channel_messages, reply_target_idx, context_window, exclude_bots
                    )

            # Filter by response time if configured
            if max_response_time is not None and context:
                try:
                    last_ctx_time = isoparse(context[-1].timestamp)
                    response_time = isoparse(msg.get("timestamp", ""))
                    delta_minutes = (response_time - last_ctx_time).total_seconds() / 60
                    if delta_minutes > max_response_time:
                        stats["skipped_response_time"] += 1
                        continue
                except (ValueError, TypeError):
                    pass

            # Filter out samples where >70% of context is low quality
            if is_low_quality_context_window(context):
                stats["skipped_low_quality_context"] += 1
                continue

            sample = ConversationSample(
                id=msg_id,
                channel_id=channel_id,
                channel_name=channel_names[channel_id],
                context=context,
                response=format_response(msg),
                reply_context=reply_context,
            )
            samples.append(sample)

    return samples, stats


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Extract training data from Discord exports")
    parser.add_argument(
        "--max-response-time",
        type=float,
        default=None,
        help="Max minutes between last context message and response (default: no limit)",
    )
    args = parser.parse_args()

    print("Discord Training Data Extractor")
    print("=" * 40)
    print(f"Target user ID: {config.USER_ID}")
    print(f"Context window: {config.CONTEXT_WINDOW} messages")
    print(f"Exclude bots: {config.EXCLUDE_BOTS}")
    print(f"Filter URLs: {config.FILTER_URLS}")
    print(f"Max response time: {f'{args.max_response_time} min' if args.max_response_time else 'disabled'}")
    print()

    # Load exports
    messages = load_exports(config.EXPORTS_DIR)
    if not messages:
        return

    # Extract samples
    print("\nExtracting training samples...")
    samples, stats = extract_samples(
        messages,
        user_id=config.USER_ID,
        context_window=config.CONTEXT_WINDOW,
        exclude_bots=config.EXCLUDE_BOTS,
        filter_urls=config.FILTER_URLS,
        max_response_time=args.max_response_time,
    )

    print(f"Extracted {len(samples)} training samples.")
    if stats["skipped_empty"]:
        print(f"  Skipped {stats['skipped_empty']} empty/image-only messages")
    if stats["skipped_non_default"]:
        print(f"  Skipped {stats['skipped_non_default']} non-default message types")
    if stats["skipped_duplicate"]:
        print(f"  Skipped {stats['skipped_duplicate']} duplicates")
    if stats["skipped_urls"]:
        print(f"  Skipped {stats['skipped_urls']} messages with URLs")
    if stats["skipped_response_time"]:
        print(f"  Skipped {stats['skipped_response_time']} slow responses (>{args.max_response_time} min)")
    if stats["skipped_low_quality_context"]:
        print(f"  Skipped {stats['skipped_low_quality_context']} low-quality contexts")

    # Create output directory
    output_dir = Path(config.OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)

    # Build output data
    output_data = {
        "user_id": config.USER_ID,
        "extraction_date": datetime.now().strftime("%Y-%m-%d"),
        "total_samples": len(samples),
        "samples": [s.to_dict() for s in samples],
    }

    # Write output
    output_path = output_dir / config.OUTPUT_FILE
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\nOutput written to: {output_path}")

    # Print summary statistics
    if samples:
        contexts_with_reply = sum(1 for s in samples if s.response.is_reply)
        contexts_with_reply_context = sum(1 for s in samples if s.reply_context is not None)
        avg_context_len = sum(len(s.context) for s in samples) / len(samples)

        print("\nStatistics:")
        print(f"  Total samples: {len(samples)}")
        print(f"  Samples that are replies: {contexts_with_reply}")
        print(f"  Samples with reply_context: {contexts_with_reply_context}")
        print(f"  Average context length: {avg_context_len:.1f} messages")


if __name__ == "__main__":
    main()
