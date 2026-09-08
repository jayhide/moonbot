#!/usr/bin/env python3
"""Shared context collection logic for Discord messages.

This module centralizes the algorithm for assembling conversation context
(walking backwards through messages, filtering by type/bot status, handling
reply targets). Used by both training data extraction and inference preview
to ensure consistency.

formatting.py handles message *formatting* (text representation).
context.py handles message *collection* (which messages to include).
"""

from .formatting import (
    format_message_content,
    get_author_id,
    get_author_name,
    is_bot,
    is_low_quality_context,
)
from .sample import ContextMessage


# Valid Discord message types for context and responses
VALID_MESSAGE_TYPES = ("Default", "Reply")

# If more than this fraction of context messages are low quality, skip the sample
LOW_QUALITY_THRESHOLD = 0.7


def is_valid_message_type(message: dict) -> bool:
    """Check if a message has a valid type (Default or Reply)."""
    return message.get("type") in VALID_MESSAGE_TYPES


def get_reply_target_id(message: dict) -> str | None:
    """Get the ID of the message being replied to, if any."""
    ref = message.get("reference")
    if ref:
        return ref.get("messageId")
    return None


def build_context_message(message: dict, is_reply_target: bool = False) -> ContextMessage | None:
    """Build a ContextMessage from a raw Discord message.

    Returns None if the message has no content after formatting.
    """
    content = format_message_content(message)
    if not content:
        return None
    return ContextMessage(
        author=get_author_name(message),
        author_id=get_author_id(message),
        content=content,
        timestamp=message.get("timestamp", ""),
        is_reply_target=is_reply_target,
    )


def collect_context(
    messages: list[dict],
    end_idx: int,
    window: int,
    exclude_bots: bool = True,
    current_msg: dict | None = None,
    message_lookup: dict | None = None,
) -> list[ContextMessage]:
    """Collect context messages by walking backwards from end_idx.

    This is the core context assembly algorithm shared by training extraction
    and inference preview. It:
    1. Walks backwards from end_idx, collecting up to `window` messages
    2. Skips invalid message types and bot messages (if configured)
    3. Skips messages with no content after formatting
    4. If current_msg is a reply, includes the reply target at the front
       (if not already in context and not a bot when excluding bots)

    Args:
        messages: List of messages in chronological order (single channel)
        end_idx: Index to start walking backwards from (exclusive)
        window: Maximum number of context messages to collect
        exclude_bots: Whether to skip bot messages
        current_msg: The message we're building context for (for reply handling)
        message_lookup: Dict mapping message IDs to messages (for reply target lookup)

    Returns:
        List of ContextMessage objects in chronological order
    """
    context = []
    context_ids = set()
    count = 0

    for i in range(end_idx - 1, -1, -1):
        if count >= window:
            break

        msg = messages[i]

        if not is_valid_message_type(msg):
            continue

        if exclude_bots and is_bot(msg):
            continue

        ctx_msg = build_context_message(msg)
        if ctx_msg is None:
            continue

        context.insert(0, ctx_msg)
        context_ids.add(msg.get("id", ""))
        count += 1

    # Handle reply target - include if not already in context
    if current_msg and message_lookup:
        reply_to_id = get_reply_target_id(current_msg)
        if reply_to_id and reply_to_id not in context_ids:
            replied_msg = message_lookup.get(reply_to_id)
            if replied_msg:
                if not (exclude_bots and is_bot(replied_msg)):
                    reply_ctx = build_context_message(replied_msg, is_reply_target=True)
                    if reply_ctx is not None:
                        context.insert(0, reply_ctx)

    return context


def collect_reply_anchored_context(
    messages: list[dict],
    reply_target_idx: int,
    window: int,
    exclude_bots: bool = True,
) -> list[ContextMessage]:
    """Collect context anchored around the reply target message.

    Returns up to `window` messages ending with (and including) the reply target.
    The reply target sits at its natural chronological position as the last message.
    No is_reply_target marker is set — the target is simply the last context message.

    Args:
        messages: List of messages in chronological order (single channel)
        reply_target_idx: Index of the reply target in the messages list
        window: Maximum number of context messages to collect
        exclude_bots: Whether to skip bot messages

    Returns:
        List of ContextMessage objects in chronological order
    """
    return collect_context(
        messages,
        end_idx=reply_target_idx + 1,
        window=window,
        exclude_bots=exclude_bots,
    )


def is_low_quality_context_window(context: list[ContextMessage]) -> bool:
    """Check if a context window has too many low-quality messages.

    Returns True if more than LOW_QUALITY_THRESHOLD (70%) of context
    messages are low quality (media-only, URL-only, etc.).

    Operates on already-filtered ContextMessage objects (post bot/type filtering).
    """
    if not context:
        return False

    low_quality_count = sum(
        1 for ctx in context if is_low_quality_context(ctx.content)
    )
    return low_quality_count / len(context) > LOW_QUALITY_THRESHOLD
