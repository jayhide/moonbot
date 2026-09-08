#!/usr/bin/env python3
"""Extract features for reply prediction from Discord exports.

Walks through messages chronologically per channel, labeling each non-user,
non-bot message as positive (user replied within time window) or negative.
Produces scalar features + sentence embeddings for XGBoost training.
"""

import argparse
import bisect
import json
import math
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import config
from pipeline.context import is_valid_message_type
from extract_training_data import load_exports
from pipeline.formatting import (
    contains_url,
    format_message_content,
    get_author_id,
    is_bot,
)
from reply_prediction.reply_config import (
    CONFIG_FILENAME,
    ReplyConfig,
    load_config,
    save_config,
)

# Text-based name mention pattern (two-tier to avoid false positives from "moon" the celestial body)
_NAME_PATTERN = re.compile(
    r'\bMoon\b'                                  # case-sensitive capitalized
    r'|(?i:^moon(?=[,:\s!?]|$))'                 # case-insensitive at message start
    r'|(?i:\b(?:hey|hi|yo|sup|ok|okay|thanks|thx|ty|gn|gm|wb|bruh)\s+moon\b)'  # address patterns
)


def parse_timestamp(ts: str) -> datetime:
    """Parse a Discord timestamp string to datetime."""
    # Discord exports use ISO format, sometimes with timezone
    ts = ts.replace("+00:00", "Z")
    if ts.endswith("Z"):
        ts = ts[:-1]
    # Normalize fractional seconds to 6 digits (Python 3.10 compat)
    if "." in ts:
        base, frac = ts.split(".")
        ts = f"{base}.{frac.ljust(6, '0')[:6]}"
    return datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)


def is_qualifying_response(msg: dict) -> bool:
    """Check if a user message qualifies as a positive label.

    Reuses the same filters from extract_training_data.py:
    - Must be Default or Reply type
    - Must have non-empty text content
    - Must not contain URLs (matching config.FILTER_URLS behavior)
    """
    if not is_valid_message_type(msg):
        return False
    content = msg.get("content", "").strip()
    if not content:
        return False
    if contains_url(content):
        return False
    return True


def extract_features_from_exports(
    messages: list[dict],
    user_id: str,
    cfg: ReplyConfig | None = None,
    embedding_batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Extract features and labels from Discord messages.

    Returns:
        Tuple of (feature_matrix, labels, feature_names, encoders_dict)
        where encoders_dict has keys "channel" and "author" (LabelEncoder instances).
    """
    if cfg is None:
        cfg = ReplyConfig()

    reply_window = cfg.reply_window
    context_window = cfg.context_window
    embedding_model = cfg.embedding_model
    embedding_dim = cfg.embedding_dim
    time_cap = cfg.time_cap

    # Group by channel and sort chronologically
    channels: dict[str, list[dict]] = defaultdict(list)
    for msg in messages:
        channel_id = msg.get("_channel_id", "unknown")
        channels[channel_id].append(msg)

    for channel_id in channels:
        channels[channel_id].sort(key=lambda m: m.get("timestamp", ""))

    # Find channels where user has posted (skip pure-noise channels)
    user_channels = set()
    for channel_id, channel_msgs in channels.items():
        for msg in channel_msgs:
            if get_author_id(msg) == user_id:
                user_channels.add(channel_id)
                break

    print(f"Found {len(user_channels)} channels where user has posted "
          f"(out of {len(channels)} total)")

    # Collect all channel_ids and author_ids for label encoding
    all_channel_ids = []
    all_author_ids = []
    for channel_id in user_channels:
        for msg in channels[channel_id]:
            if get_author_id(msg) != user_id and not is_bot(msg):
                all_channel_ids.append(channel_id)
                all_author_ids.append(get_author_id(msg))

    channel_encoder = LabelEncoder()
    author_encoder = LabelEncoder()
    channel_encoder.fit(sorted(set(all_channel_ids)) + ["__unseen__"])
    author_encoder.fit(sorted(set(all_author_ids)) + ["__unseen__"])

    # Pre-pass: collect all user message timestamps globally (sorted) for bisect
    all_user_timestamps: list[float] = []
    for ch_id in user_channels:
        for msg in channels[ch_id]:
            if get_author_id(msg) == user_id:
                all_user_timestamps.append(parse_timestamp(msg["timestamp"]).timestamp())
    all_user_timestamps.sort()

    # First pass: collect samples (scalar features + texts for embedding)
    samples = []
    texts_for_embedding = []  # (trigger_text, context_texts) pairs

    total_positive = 0
    total_negative = 0
    channel_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"pos": 0, "neg": 0})

    for channel_id in sorted(user_channels):
        channel_msgs = channels[channel_id]

        # Build index of user qualifying response times for this channel
        user_response_times = []
        for msg in channel_msgs:
            if get_author_id(msg) == user_id and is_qualifying_response(msg):
                user_response_times.append(parse_timestamp(msg["timestamp"]))

        # Track user's last message time in this channel (for time_based)
        local_user_last_channel: datetime | None = None
        # Track messages since user's last post in this channel (for message_count)
        msgs_since_user_last: int = cfg.msgs_since_cap

        for i, msg in enumerate(channel_msgs):
            author_id = get_author_id(msg)

            # Update user timestamps and counters
            if author_id == user_id:
                msg_time = parse_timestamp(msg["timestamp"])
                local_user_last_channel = msg_time
                msgs_since_user_last = 0
                continue

            # Skip bot messages
            if is_bot(msg):
                continue

            # Skip non-default message types
            if not is_valid_message_type(msg):
                continue

            msg_time = parse_timestamp(msg["timestamp"])

            # Label: did user respond within the window?
            label = 0
            for rt in user_response_times:
                delta = (rt - msg_time).total_seconds()
                if 0 < delta <= reply_window:
                    label = 1
                    break
                if delta > reply_window:
                    break  # user_response_times are sorted

            # --- Scalar features ---
            content = format_message_content(msg)
            raw_content = msg.get("content", "")

            # Time features
            hour = msg_time.hour
            day_of_week = msg_time.weekday()

            # Channel and author (encoded)
            channel_enc = channel_encoder.transform([channel_id])[0]
            author_enc = author_encoder.transform([author_id])[0]

            # Message features
            msg_length = len(raw_content)
            has_attachments = int(bool(msg.get("attachments") or msg.get("embeds")
                                      or msg.get("stickers")))

            # User mentioned
            user_mentioned = 0
            for mention in msg.get("mentions", []):
                if mention.get("id") == user_id:
                    user_mentioned = 1
                    break

            # Name mentioned in text (without @ping)
            name_mentioned = int(bool(_NAME_PATTERN.search(raw_content)))

            # Is reply to user
            is_reply_to_user = 0
            ref = msg.get("reference")
            if ref and ref.get("messageId"):
                # Look up the referenced message
                ref_id = ref["messageId"]
                # Search backwards in channel for the referenced message
                for prev_msg in channel_msgs[:i]:
                    if prev_msg.get("id") == ref_id:
                        if get_author_id(prev_msg) == user_id:
                            is_reply_to_user = 1
                        break

            # Activity features (positions 9-10) — strategy-dependent
            if cfg.activity_features == "time_based":
                # Time since user's last message in this channel
                if local_user_last_channel:
                    delta = (msg_time - local_user_last_channel).total_seconds()
                    activity_feat_1 = math.log1p(min(max(delta, 0), time_cap))
                else:
                    activity_feat_1 = math.log1p(time_cap)

                # Time since user's last message globally (bisect)
                msg_ts = msg_time.timestamp()
                idx = bisect.bisect_left(all_user_timestamps, msg_ts)
                if idx > 0:
                    delta = msg_ts - all_user_timestamps[idx - 1]
                    activity_feat_2 = math.log1p(min(max(delta, 0), time_cap))
                else:
                    activity_feat_2 = math.log1p(time_cap)

            elif cfg.activity_features == "message_count":
                # Messages since user's last post in this channel
                activity_feat_1 = min(msgs_since_user_last, cfg.msgs_since_cap)

                # User recently active globally (binary)
                msg_ts = msg_time.timestamp()
                idx = bisect.bisect_left(all_user_timestamps, msg_ts)
                if idx > 0:
                    delta = msg_ts - all_user_timestamps[idx - 1]
                    activity_feat_2 = 1 if delta <= cfg.recent_active_window else 0
                else:
                    activity_feat_2 = 0

            else:  # "none"
                activity_feat_1 = 0
                activity_feat_2 = 0

            # Context features
            context_msgs = []
            count = 0
            context_authors = set()
            for j in range(i - 1, -1, -1):
                if count >= context_window:
                    break
                prev = channel_msgs[j]
                if not is_valid_message_type(prev):
                    continue
                if is_bot(prev):
                    continue
                context_msgs.insert(0, prev)
                context_authors.add(get_author_id(prev))
                count += 1

            context_msg_count = len(context_msgs)
            unique_authors = len(context_authors)

            scalar = [
                hour, day_of_week, channel_enc, author_enc,
                msg_length, has_attachments, user_mentioned, name_mentioned,
                is_reply_to_user,
                activity_feat_1, activity_feat_2,
                context_msg_count, unique_authors,
            ]

            samples.append((scalar, label))

            # Increment message counter for message_count strategy
            msgs_since_user_last = min(msgs_since_user_last + 1, cfg.msgs_since_cap)

            # Collect texts for batch embedding later
            trigger_text = raw_content if raw_content.strip() else "[empty]"
            ctx_texts = [
                c.get("content", "").strip() or "[empty]"
                for c in context_msgs
            ]
            texts_for_embedding.append((trigger_text, ctx_texts))

            if label == 1:
                total_positive += 1
                channel_stats[channel_id]["pos"] += 1
            else:
                total_negative += 1
                channel_stats[channel_id]["neg"] += 1

    print(f"\nTotal samples: {len(samples)}")
    print(f"  Positive (user replied): {total_positive} "
          f"({100 * total_positive / max(len(samples), 1):.1f}%)")
    print(f"  Negative (no reply): {total_negative} "
          f"({100 * total_negative / max(len(samples), 1):.1f}%)")

    # Print per-channel stats (top 10 by sample count)
    print("\nTop channels by sample count:")
    sorted_channels = sorted(channel_stats.items(),
                             key=lambda x: x[1]["pos"] + x[1]["neg"],
                             reverse=True)
    for ch_id, counts in sorted_channels[:10]:
        total = counts["pos"] + counts["neg"]
        ch_name = "unknown"
        for m in channels.get(ch_id, []):
            ch_name = m.get("_channel_name", "unknown")
            break
        print(f"  {ch_name}: {total} samples "
              f"({counts['pos']} pos, {counts['neg']} neg, "
              f"{100 * counts['pos'] / max(total, 1):.0f}% positive)")

    if not samples:
        print("No samples found!")
        encoders = {"channel": channel_encoder, "author": author_encoder}
        return np.array([]), np.array([]), [], encoders

    # Batch compute embeddings
    print(f"\nComputing embeddings with {embedding_model}...")
    model = SentenceTransformer(embedding_model)

    # Collect all unique texts to embed (deduplicate for efficiency)
    all_texts = set()
    for trigger, ctx_list in texts_for_embedding:
        all_texts.add(trigger)
        for t in ctx_list:
            all_texts.add(t)

    all_texts_list = list(all_texts)
    print(f"  Embedding {len(all_texts_list)} unique texts...")
    all_embeddings = model.encode(
        all_texts_list,
        batch_size=embedding_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    text_to_embedding = dict(zip(all_texts_list, all_embeddings))

    # Build feature matrix — activity feature names depend on strategy
    if cfg.activity_features == "time_based":
        activity_names = ["time_since_channel", "time_since_global"]
    elif cfg.activity_features == "message_count":
        activity_names = ["msgs_since_channel", "user_recently_active"]
    else:  # "none"
        activity_names = ["activity_unused_1", "activity_unused_2"]

    feature_names = [
        "hour", "day_of_week", "channel_id", "author_id",
        "msg_length", "has_attachments", "user_mentioned", "name_mentioned",
        "is_reply_to_user",
        *activity_names,
        "context_msg_count", "unique_authors_in_context",
    ]
    # Add embedding feature names
    for i in range(embedding_dim):
        feature_names.append(f"trigger_emb_{i}")
    for i in range(embedding_dim):
        feature_names.append(f"context_emb_{i}")

    num_scalar = 13
    total_features = num_scalar + embedding_dim * 2

    features = np.zeros((len(samples), total_features), dtype=np.float32)
    labels = np.zeros(len(samples), dtype=np.int32)

    for idx, ((scalar, label), (trigger_text, ctx_texts)) in enumerate(
        zip(samples, texts_for_embedding)
    ):
        # Scalar features
        features[idx, :num_scalar] = scalar
        labels[idx] = label

        # Trigger embedding
        features[idx, num_scalar:num_scalar + embedding_dim] = text_to_embedding[trigger_text]

        # Context mean embedding
        if ctx_texts:
            ctx_embs = np.stack([text_to_embedding[t] for t in ctx_texts])
            features[idx, num_scalar + embedding_dim:] = ctx_embs.mean(axis=0)
        # else: already zeros

    encoders = {"channel": channel_encoder, "author": author_encoder}
    return features, labels, feature_names, encoders


def main():
    parser = argparse.ArgumentParser(description="Extract reply prediction features")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to reply_config.json")
    parser.add_argument("--reply-window", type=int, default=None,
                        help="Time window in seconds to look for user replies (overrides config)")
    parser.add_argument("--context-window", type=int, default=None,
                        help="Number of context messages (overrides config)")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Embedding batch size (default: 256)")
    args = parser.parse_args()

    # Load config (from file or defaults)
    if args.config:
        cfg = load_config(Path(args.config))
        print(f"Loaded config from {args.config}")
    else:
        cfg = ReplyConfig()

    # Apply CLI overrides
    if args.reply_window is not None:
        cfg.reply_window = args.reply_window
    if args.context_window is not None:
        cfg.context_window = args.context_window

    print("Reply Prediction Feature Extraction")
    print("=" * 40)
    print(f"User ID: {config.USER_ID}")
    print(f"Reply window: {cfg.reply_window}s ({cfg.reply_window // 60}min)")
    print(f"Context window: {cfg.context_window} messages")
    print(f"Embedding model: {cfg.embedding_model}")
    print()

    # Load exports
    messages = load_exports(config.EXPORTS_DIR)
    if not messages:
        return

    # Extract features
    features, labels, feature_names, encoders = extract_features_from_exports(
        messages,
        user_id=config.USER_ID,
        cfg=cfg,
        embedding_batch_size=args.batch_size,
    )

    if features.size == 0:
        print("No features extracted!")
        return

    # Save outputs
    output_dir = Path(__file__).parent / "features"
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / "features.npy", features)
    np.save(output_dir / "labels.npy", labels)

    with open(output_dir / "feature_names.json", "w") as f:
        json.dump(feature_names, f, indent=2)

    metadata = {
        "total_samples": int(len(labels)),
        "positive_samples": int(labels.sum()),
        "negative_samples": int(len(labels) - labels.sum()),
        "positive_ratio": float(labels.mean()),
        "num_features": int(features.shape[1]),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Save config alongside features
    save_config(cfg, output_dir / CONFIG_FILENAME)

    # Save label encoders for inference
    import pickle

    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)

    with open(models_dir / "label_encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)

    print(f"\nSaved features to {output_dir}/")
    print(f"  features.npy: {features.shape}")
    print(f"  labels.npy: {labels.shape}")
    print(f"  feature_names.json: {len(feature_names)} features")
    print(f"  metadata.json")
    print(f"  {CONFIG_FILENAME}")
    print(f"Saved label encoders to {models_dir}/label_encoders.pkl")


if __name__ == "__main__":
    main()
