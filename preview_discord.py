#!/usr/bin/env python3
"""Preview model responses on Discord conversations without posting.

Reads Discord export JSON files and generates what the fine-tuned model
would respond to recent conversations, displaying the context and
suggested response for review.
"""

import argparse
import json
import random
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from pipeline import config
from pipeline.context import (
    collect_context,
    collect_reply_anchored_context,
    get_reply_target_id,
    is_low_quality_context_window,
    is_valid_message_type,
)
from pipeline.model_config import ModelConfig, load_config, load_tokenizer, CONFIG_FILENAME
from pipeline.formatting import (
    get_author_id,
    is_bot,
)
from pipeline.sample import ConversationSample, truncate_and_prepare


# Small caps to ASCII mapping
SMALL_CAPS_MAP = str.maketrans({
    '\u1d00': 'a', '\u0299': 'b', '\u1d04': 'c', '\u1d05': 'd', '\u1d07': 'e', '\u0493': 'f', '\u0262': 'g',
    '\u029c': 'h', '\u026a': 'i', '\u1d0a': 'j', '\u1d0b': 'k', '\u029f': 'l', '\u1d0d': 'm', '\u0274': 'n',
    '\u1d0f': 'o', '\u1d18': 'p', '\u01eb': 'q', '\u0280': 'r', 's': 's', '\u1d1b': 't', '\u1d1c': 'u',
    '\u1d20': 'v', '\u1d21': 'w', 'x': 'x', '\u028f': 'y', '\u1d22': 'z',
})


def normalize_for_search(text: str) -> str:
    """Normalize text for search comparison (handle small caps, etc.)."""
    # First apply NFKC normalization
    text = unicodedata.normalize("NFKC", text)
    # Then translate small caps
    text = text.translate(SMALL_CAPS_MAP)
    return text.lower()


def load_discord_export(path: Path) -> tuple[list[dict], dict]:
    """Load Discord export JSON file(s).

    Args:
        path: Path to a JSON file or directory containing JSON files

    Returns:
        Tuple of (list of messages, channel info dict)
    """
    all_messages = []
    channel_info = {}

    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = list(path.glob("*.json"))
    else:
        print(f"Error: Path '{path}' does not exist")
        return [], {}

    for json_file in files:
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Warning: Skipping corrupted file {json_file.name}: {e}")
            continue

        channel_id = data.get("channel", {}).get("id", "unknown")
        channel_name = data.get("channel", {}).get("name", "unknown")

        if channel_id not in channel_info:
            channel_info[channel_id] = channel_name

        for msg in data.get("messages", []):
            msg["_channel_id"] = channel_id
            msg["_channel_name"] = channel_name
            all_messages.append(msg)

    # Sort by timestamp
    all_messages.sort(key=lambda m: m.get("timestamp", ""))

    return all_messages, channel_info


def format_timestamp(timestamp_str: str) -> str:
    """Format ISO timestamp for display."""
    try:
        dt = datetime.fromisoformat(timestamp_str.replace("+00:00", "Z").replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except (ValueError, AttributeError):
        return timestamp_str[:16] if timestamp_str else "unknown"


def display_suggestion(
    response: str,
    channel: str,
    timestamp: str,
    index: int,
    total: int,
    prompt: str = None,
):
    """Pretty-print the context and generated response."""
    header = f"#{channel} | {format_timestamp(timestamp)}"

    print()
    print("=" * 68)
    print(f"[{index}/{total}] {header}")
    print("=" * 68)
    print()
    if prompt:
        print("[PROMPT]")
        for line in prompt.splitlines():
            print(f"    {line}")
        print()
    print(">>> MODEL SUGGESTS:")
    # Show multi-post bursts as separate lines
    if "\n" in response:
        for part in response.split("\n"):
            print(f'    "{part}"')
    else:
        print(f'    "{response}"')
    print()


def display_comparison(
    responses: dict,
    channel: str,
    timestamp: str,
    index: int,
    total: int,
):
    """Pretty-print context with responses from multiple models.

    Args:
        responses: Dict mapping model_name -> InferenceResult (with .prompt and .response)
        channel: Channel name
        timestamp: Message timestamp
        index: Current sample number
        total: Total samples
    """
    header = f"#{channel} | {format_timestamp(timestamp)}"

    print()
    print("=" * 68)
    print(f"[{index}/{total}] {header}")
    print("=" * 68)

    for model_name, result in responses.items():
        print()
        print(f">>> {model_name}:")
        print("    [PROMPT]")
        for line in result.prompt.splitlines():
            print(f"    {line}")
        print()
        print("    [RESPONSE]")
        if "\n" in result.response:
            for part in result.response.split("\n"):
                print(f'    "{part}"')
        else:
            print(f'    "{result.response}"')
    print()


def find_suggestion_points(
    messages: list[dict],
    user_id: str,
    limit: int = 10,
    channel_filter: str | None = None,
    exclude_bots: bool = True,
    random_sample: bool = False,
) -> list[ConversationSample]:
    """Find conversation points where we can generate a response.

    Collects context using config.CONTEXT_WINDOW (the extraction reservoir).
    Per-model trimming is handled downstream by truncate_and_prepare().

    Args:
        messages: All messages sorted by timestamp
        user_id: Your Discord user ID (to identify your messages)
        limit: Maximum number of suggestion points to return
        channel_filter: Optional channel name to filter by
        exclude_bots: Whether to exclude bot messages from context
        random_sample: If True, randomly sample from all valid points

    Returns:
        List of ConversationSample objects (response=None, inference-only)
    """
    # Build message lookup for reply handling
    message_lookup = {msg.get("id", ""): msg for msg in messages}

    # First pass: collect all valid indices
    valid_indices = []

    for i in range(config.CONTEXT_WINDOW, len(messages)):
        msg = messages[i]

        # Filter by channel if specified
        if channel_filter:
            channel_name = msg.get("_channel_name", "")
            normalized = normalize_for_search(channel_name)
            if channel_filter.lower() not in normalized:
                continue

        # Skip if last message is from a bot (not interesting to respond to)
        if is_bot(msg):
            continue

        # Skip non-default message types
        if not is_valid_message_type(msg):
            continue

        # Check if context is meaningful (using filtered context)
        ctx = collect_context(
            messages,
            end_idx=i + 1,
            window=config.CONTEXT_WINDOW,
            exclude_bots=exclude_bots,
        )
        if not ctx or is_low_quality_context_window(ctx):
            continue

        valid_indices.append(i)

    if not valid_indices:
        return []

    # Select indices based on mode
    if random_sample:
        selected = random.sample(valid_indices, min(limit, len(valid_indices)))
        selected.sort()  # Keep chronological order
    else:
        # Take most recent
        selected = valid_indices[-limit:]

    # Build message index for reply_context lookup
    msg_index = {msg.get("id", ""): idx for idx, msg in enumerate(messages)}

    # Build ConversationSample objects for selected indices
    points = []
    for i in selected:
        msg = messages[i]
        context_msgs = collect_context(
            messages,
            end_idx=i + 1,
            window=config.CONTEXT_WINDOW,
            exclude_bots=exclude_bots,
            current_msg=msg,
            message_lookup=message_lookup,
        )

        if not context_msgs:
            continue

        # Collect reply-anchored context for reply messages
        reply_context = None
        reply_to_id = get_reply_target_id(msg)
        if reply_to_id is not None:
            reply_target_idx = msg_index.get(reply_to_id)
            if reply_target_idx is not None:
                reply_context = collect_reply_anchored_context(
                    messages, reply_target_idx, config.CONTEXT_WINDOW, exclude_bots
                )

        sample = ConversationSample(
            id=msg.get("id", ""),
            channel_id=msg.get("_channel_id", "unknown"),
            channel_name=msg.get("_channel_name", "unknown"),
            context=context_msgs,
            response=None,  # Inference-only: no response
            reply_context=reply_context,
        )
        points.append(sample)

    return points


def load_queue_models(queue_path: Path, output_dir: Path) -> list[tuple[str, Path]]:
    """Parse queue file and return list of (name, adapter_path) tuples.

    Args:
        queue_path: Path to queue JSON file
        output_dir: Base output directory containing run folders

    Returns:
        List of (run_name, adapter_path) tuples
    """
    with open(queue_path, "r", encoding="utf-8") as f:
        queue_data = json.load(f)

    models = []
    for run in queue_data.get("runs", []):
        name = run.get("name")
        if not name:
            continue

        adapter_path = output_dir / name / "model" / "adapter"
        models.append((name, adapter_path))

    return models


def validate_queue_models(models: list[tuple[str, Path]]) -> tuple[list[tuple[str, Path]], list[str]]:
    """Validate that all adapter paths exist.

    Args:
        models: List of (name, adapter_path) tuples

    Returns:
        Tuple of (valid_models, missing_names)
    """
    valid = []
    missing = []

    for name, path in models:
        if path.exists():
            valid.append((name, path))
        else:
            missing.append(name)

    return valid, missing


def run_comparison(
    models: list[tuple[str, Path]],
    points: list[ConversationSample],
    args,
    user_id: str = None,
) -> dict[str, list]:
    """Generate responses from multiple models for the same conversation points.

    Args:
        models: List of (name, adapter_path) tuples
        points: ConversationSample objects to generate for
        args: Command line arguments
        user_id: Target user's Discord ID (for per-model name substitution)

    Returns:
        Dict mapping model_name -> list of InferenceResult (one per point)
    """
    from inference import load_model, generate_response, unload_model

    all_results = {}

    for model_idx, (model_name, adapter_path) in enumerate(models, 1):
        print(f"\n[{model_idx}/{len(models)}] Loading model: {model_name}")
        print(f"    Adapter: {adapter_path}")

        model, tokenizer, model_config = load_model(adapter_path, args.base_model)

        results = []
        for i, sample in enumerate(points, 1):
            prepared, _, _ = truncate_and_prepare(
                sample, model_config, tokenizer, model_config.max_seq_length, user_id
            )
            result = generate_response(
                model,
                tokenizer,
                prepared,
                max_new_tokens=args.max_tokens if args.max_tokens else None,
                temperature=args.temperature if args.temperature else None,
            )
            results.append(result)

            if len(points) > 5 and i % 5 == 0:
                print(f"    Generated {i}/{len(points)} responses")

        all_results[model_name] = results

        # Unload model to free GPU memory
        print(f"    Unloading model...")
        unload_model(model, tokenizer)

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Preview model responses on Discord conversations"
    )

    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("exports"),
        help="Discord export JSON file or directory containing exports (default: exports/)"
    )
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=10,
        help="Maximum number of suggestions to generate (default: 10)"
    )
    parser.add_argument(
        "--channel", "-c",
        type=str,
        default=None,
        help="Filter to channel name (partial match)"
    )
    parser.add_argument(
        "--adapter", "-a",
        type=Path,
        default=Path("output/model/adapter"),
        help="Path to LoRA adapter (default: output/model/adapter)"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Override base model name"
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=None,
        help="Sampling temperature (default: from config)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate (default: from config)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show contexts without generating responses (no model loading)"
    )
    parser.add_argument(
        "--random", "-r",
        action="store_true",
        help="Randomly sample conversations instead of taking most recent"
    )
    parser.add_argument(
        "--list-channels",
        action="store_true",
        help="List available channels and exit"
    )

    # Queue/comparison mode arguments
    parser.add_argument(
        "--queue", "-q",
        type=Path,
        default=None,
        help="Training queue JSON file for comparing multiple models"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Base output directory containing model runs (default: output/)"
    )

    args = parser.parse_args()

    # Load Discord export(s)
    print(f"Loading Discord export from {args.path}...")
    messages, channel_info = load_discord_export(args.path)

    if not messages:
        print("No messages found.")
        return 1

    print(f"Loaded {len(messages)} messages from {len(channel_info)} channel(s)")

    # List channels mode
    if args.list_channels:
        print("\nAvailable channels:")
        for channel_id, channel_name in sorted(channel_info.items(), key=lambda x: x[1]):
            normalized = normalize_for_search(channel_name)
            print(f"  {channel_name} ({normalized})")
        return 0

    # Queue comparison mode
    if args.queue:
        if not args.queue.exists():
            print(f"\nError: Queue file not found at {args.queue}")
            return 1

        # Load queue and validate models
        models = load_queue_models(args.queue, args.output_dir)
        if not models:
            print(f"\nError: No runs found in queue file {args.queue}")
            return 1

        print(f"\nFound {len(models)} model(s) in queue:")
        for name, path in models:
            print(f"  - {name}: {path}")

        valid_models, missing = validate_queue_models(models)

        if missing:
            print(f"\nWarning: {len(missing)} model(s) not found:")
            for name in missing:
                print(f"  - {name}")

        if not valid_models:
            print("\nError: No trained models found. Run train_queue.py first.")
            return 1

        # Load all queue model configs upfront
        model_configs = {}
        for name, adapter_path in valid_models:
            cfg_path = adapter_path / CONFIG_FILENAME
            model_configs[name] = load_config(cfg_path)

        # Find points as ConversationSamples
        mode = "random" if args.random else "recent"
        print(f"\nFinding {mode} conversation points...")
        points = find_suggestion_points(
            messages,
            user_id=config.USER_ID,
            limit=args.limit,
            channel_filter=args.channel,
            exclude_bots=config.EXCLUDE_BOTS,
            random_sample=args.random,
        )

        if not points:
            print("No suitable conversation points found.")
            return 1

        print(f"Found {len(points)} conversation points")

        if args.dry_run:
            print("\n[DRY RUN - showing contexts only]\n")

            # Load tokenizers for each model (cached, no GPU required)
            dry_run_tokenizers = {}
            for name, _ in valid_models:
                cfg = model_configs[name]
                if cfg.model_name not in dry_run_tokenizers:
                    dry_run_tokenizers[cfg.model_name] = load_tokenizer(cfg.model_name)

            for i, sample in enumerate(points, 1):
                results = {}
                for name, _ in valid_models:
                    cfg = model_configs[name]
                    tok = dry_run_tokenizers[cfg.model_name]
                    prepared, _, _ = truncate_and_prepare(
                        sample, cfg, tok, cfg.max_seq_length, config.USER_ID
                    )
                    results[name] = SimpleNamespace(response="[dry run]", prompt=prepared.prompt)
                display_comparison(
                    results,
                    sample.channel_name,
                    sample.context[-1].timestamp if sample.context else "",
                    i,
                    len(points),
                )
            return 0

        # Run comparison across all models
        print(f"\nComparing {len(valid_models)} model(s) on {len(points)} sample(s)...")
        all_results = run_comparison(valid_models, points, args, user_id=config.USER_ID)

        # Display results
        print("\n" + "=" * 68)
        print("COMPARISON RESULTS")
        print("=" * 68)

        for i, sample in enumerate(points):
            results = {name: all_results[name][i] for name in all_results}
            display_comparison(
                results,
                sample.channel_name,
                sample.context[-1].timestamp if sample.context else "",
                i + 1,
                len(points),
            )

        return 0

    # Single model mode
    # Load model config for context window and display name
    adapter_config_path = args.adapter / CONFIG_FILENAME
    if adapter_config_path.exists():
        model_cfg = load_config(adapter_config_path)
    else:
        model_cfg = ModelConfig()

    # Find suggestion points
    mode = "random" if args.random else "recent"
    print(f"\nFinding {mode} conversation points...")
    points = find_suggestion_points(
        messages,
        user_id=config.USER_ID,
        limit=args.limit,
        channel_filter=args.channel,
        exclude_bots=config.EXCLUDE_BOTS,
        random_sample=args.random,
    )

    if not points:
        print("No suitable conversation points found.")
        return 1

    print(f"Found {len(points)} conversation points")
    if args.dry_run:
        print("\n[DRY RUN - showing contexts only]\n")
        dry_run_tokenizer = load_tokenizer(model_cfg.model_name)
        for i, sample in enumerate(points, 1):
            prepared, _, _ = truncate_and_prepare(
                sample, model_cfg, dry_run_tokenizer, model_cfg.max_seq_length, config.USER_ID
            )
            display_suggestion(
                "[dry run - no model loaded]",
                sample.channel_name,
                sample.context[-1].timestamp if sample.context else "",
                i,
                len(points),
                prompt=prepared.prompt,
            )
        return 0

    # Load model
    if not args.adapter.exists():
        print(f"\nError: Adapter not found at {args.adapter}")
        print("Run train.py first to create the adapter, or use --dry-run to preview contexts.")
        return 1

    # Import inference module
    print("\nLoading model...")
    from inference import load_model, generate_response

    model, tokenizer, model_config = load_model(args.adapter, args.base_model)

    # Generate responses
    print(f"\nGenerating {len(points)} responses...\n")

    for i, sample in enumerate(points, 1):
        prepared, _, _ = truncate_and_prepare(
            sample, model_config, tokenizer, model_config.max_seq_length, config.USER_ID
        )
        result = generate_response(
            model,
            tokenizer,
            prepared,
            max_new_tokens=args.max_tokens if args.max_tokens else None,
            temperature=args.temperature if args.temperature else None,
        )

        display_suggestion(
            result.response,
            sample.channel_name,
            sample.context[-1].timestamp if sample.context else "",
            i,
            len(points),
            prompt=result.prompt,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
