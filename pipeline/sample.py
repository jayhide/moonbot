#!/usr/bin/env python3
"""Two-form data representation for training and inference.

ConversationSample: model-agnostic data point with full context window.
PreparedSample: model-specific data point, formatted and ready for use.

The bridge function truncate_and_prepare() converts between them using a ModelConfig.
_prepare_sample() is internal — called by truncate_and_prepare, not for direct use.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional

from .formatting import format_context_messages, format_prompt
from .model_config import ModelConfig


@dataclass
class ContextMessage:
    author: str
    author_id: str
    content: str          # Already has attachment indicators from formatting.py
    timestamp: str
    is_reply_target: bool = False


@dataclass
class Response:
    content: str
    timestamp: str
    is_reply: bool = False
    reply_to_id: str | None = None


@dataclass
class ConversationSample:
    """Model-agnostic data point. Full context window, no model formatting.

    response is Optional -- None for inference-only samples where
    preview_discord.py builds context but no response exists yet.
    """
    id: str
    channel_id: str
    channel_name: str
    context: list[ContextMessage]
    response: Response | None = None
    reply_context: list[ContextMessage] | None = None

    def to_dict(self) -> dict:
        """Serialize to the existing training_data.json format."""
        ctx = [
            {
                "author": m.author,
                "author_id": m.author_id,
                "content": m.content,
                "timestamp": m.timestamp,
                "is_reply_target": m.is_reply_target,
            }
            for m in self.context
        ]
        d = {
            "id": self.id,
            "channel_id": self.channel_id,
            "channel_name": self.channel_name,
            "context": ctx,
        }
        if self.response is not None:
            d["response"] = {
                "content": self.response.content,
                "timestamp": self.response.timestamp,
                "is_reply": self.response.is_reply,
                "reply_to_id": self.response.reply_to_id,
            }
        if self.reply_context is not None:
            d["reply_context"] = [
                {
                    "author": m.author,
                    "author_id": m.author_id,
                    "content": m.content,
                    "timestamp": m.timestamp,
                    "is_reply_target": m.is_reply_target,
                }
                for m in self.reply_context
            ]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "ConversationSample":
        """Deserialize from training_data.json format."""
        context = [
            ContextMessage(
                author=m["author"],
                author_id=m["author_id"],
                content=m["content"],
                timestamp=m["timestamp"],
                is_reply_target=m.get("is_reply_target", False),
            )
            for m in data.get("context", [])
        ]
        resp_data = data.get("response")
        response = None
        if resp_data is not None:
            response = Response(
                content=resp_data["content"],
                timestamp=resp_data["timestamp"],
                is_reply=resp_data.get("is_reply", False),
                reply_to_id=resp_data.get("reply_to_id"),
            )
        reply_context = None
        reply_context_data = data.get("reply_context")
        if reply_context_data is not None:
            reply_context = [
                ContextMessage(
                    author=m["author"],
                    author_id=m["author_id"],
                    content=m["content"],
                    timestamp=m["timestamp"],
                    is_reply_target=m.get("is_reply_target", False),
                )
                for m in reply_context_data
            ]
        return cls(
            id=data["id"],
            channel_id=data["channel_id"],
            channel_name=data["channel_name"],
            context=context,
            response=response,
            reply_context=reply_context,
        )


@dataclass
class PreparedSample:
    """Model-specific data point. Formatted and ready for training/inference.

    response is Optional -- None for inference (model generates it).
    Present for training (used by to_sharegpt/to_chatml).
    """
    prompt: str                       # Full rendered prompt (system instruction + context + cue)
    response: str | None = None       # None for inference, populated for training
    channel_name: str = ""

    def to_sharegpt(self) -> dict:
        """Serialize to ShareGPT format for training.

        Returns {"conversations": [{"from":"human",...}, {"from":"gpt",...}]}
        """
        assert self.response is not None, "Cannot serialize to ShareGPT without response"
        return {
            "conversations": [
                {"from": "human", "value": self.prompt},
                {"from": "gpt", "value": self.response},
            ]
        }

    def to_chatml(self) -> dict:
        """Serialize to ChatML format for training.

        Returns {"messages": [{"role":"user",...}, {"role":"assistant",...}]}
        """
        assert self.response is not None, "Cannot serialize to ChatML without response"
        return {
            "messages": [
                {"role": "user", "content": self.prompt},
                {"role": "assistant", "content": self.response},
            ]
        }

    def to_messages(self) -> list[dict]:
        """Convert to chat messages for tokenization.

        Returns [{"role":"user",...}] for inference, or
        [{"role":"user",...}, {"role":"assistant",...}] for training token counting.
        Includes assistant turn only if response is set.
        """
        messages = [{"role": "user", "content": self.prompt}]
        if self.response is not None:
            messages.append({"role": "assistant", "content": self.response})
        return messages


def _prepare_sample(
    sample: ConversationSample,
    model_config: ModelConfig,
    user_id: str = None,
) -> PreparedSample:
    """Convert model-agnostic sample to model-specific form (internal).

    Called by truncate_and_prepare(). Not for direct use by scripts.

    Steps:
    1. Trim context to model_config.context_messages
    2. Format context lines (with user_id -> display_name substitution)
    3. Apply prompt template via model_config.render_prompt()
    """
    # Select context source based on reply_context_mode
    if model_config.reply_context_mode == "reply_anchored" and sample.reply_context is not None:
        source_context = sample.reply_context
    else:
        source_context = sample.context

    # Trim context to configured window
    if model_config.context_strategy == "max_fit":
        trimmed = list(source_context)
    else:
        trimmed = source_context[-model_config.context_messages:]

    # Format context lines
    context_text = format_context_messages(
        trimmed,
        user_id=user_id,
        display_name=model_config.display_name,
        name_map=model_config.name_map,
    )
    if not context_text:
        context_text = "[conversation start]"

    # Render full prompt
    prompt = format_prompt(context_text, model_config, sample.channel_name)

    # Extract response content if present
    response_content = None
    if sample.response is not None:
        response_content = sample.response.content

    return PreparedSample(
        prompt=prompt,
        response=response_content,
        channel_name=sample.channel_name,
    )


def _parse_timestamp(ts: str) -> datetime | None:
    """Parse an ISO 8601 timestamp string to a datetime. Returns None on failure."""
    try:
        # Handle Discord's +00:00 and Z suffixes
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def _filter_stale_context(
    context: list[ContextMessage],
    cutoff_minutes: int,
) -> list[ContextMessage]:
    """Drop context messages older than cutoff_minutes before the last context message.

    Always keeps the last message (reference point). Messages with unparseable
    timestamps are kept (fail-open).
    """
    if cutoff_minutes <= 0 or len(context) < 2:
        return context

    ref_time = _parse_timestamp(context[-1].timestamp)
    if ref_time is None:
        return context

    cutoff_seconds = cutoff_minutes * 60
    result = []
    for msg in context:
        msg_time = _parse_timestamp(msg.timestamp)
        if msg_time is None or (ref_time - msg_time).total_seconds() <= cutoff_seconds:
            result.append(msg)

    # Always keep at least the last message
    if not result:
        result = [context[-1]]

    return result


def count_prepared_tokens(prepared: PreparedSample, tokenizer) -> int:
    """Count tokens for a prepared sample using tokenizer.apply_chat_template."""
    messages = prepared.to_messages()
    tokens = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    return len(tokens)


def truncate_and_prepare(
    sample: ConversationSample,
    model_config: ModelConfig,
    tokenizer,
    max_seq_length: int,
    user_id: str = None,
) -> tuple[PreparedSample, int, bool]:
    """Iteratively drop oldest context messages until sample fits token limit.

    For inference samples (response is None), the effective token limit is
    reduced by model_config.inference_headroom to reserve space for generation.
    Training samples (response present) use the full max_seq_length.

    Preserves reply-target messages as long as possible (same logic as current).

    Returns (prepared_sample, messages_dropped, still_over_limit).
    """
    # For inference (no response), reserve headroom for generation
    effective_limit = max_seq_length
    if sample.response is None:
        effective_limit = max_seq_length - model_config.inference_headroom

    # Select context source based on reply_context_mode
    if model_config.reply_context_mode == "reply_anchored" and sample.reply_context is not None:
        source_context = sample.reply_context
    else:
        source_context = sample.context

    # Start with full trimmed context
    if model_config.context_strategy == "max_fit":
        context = list(source_context)
    else:
        context = list(source_context[-model_config.context_messages:])

    # Filter out stale context messages (too far from most recent context message)
    if model_config.staleness_cutoff_minutes > 0:
        context = _filter_stale_context(context, model_config.staleness_cutoff_minutes)

    dropped = 0

    # Build a working sample with trimmed context
    working = ConversationSample(
        id=sample.id,
        channel_id=sample.channel_id,
        channel_name=sample.channel_name,
        context=context,
        response=sample.response,
    )

    prepared = _prepare_sample(working, model_config, user_id)
    token_count = count_prepared_tokens(prepared, tokenizer)

    if token_count <= effective_limit:
        return prepared, 0, False

    # First pass: drop oldest non-reply-target messages
    while context and token_count > effective_limit:
        drop_idx = None
        for i, msg in enumerate(context):
            if not msg.is_reply_target:
                drop_idx = i
                break

        if drop_idx is None:
            break  # Only reply targets left

        context.pop(drop_idx)
        dropped += 1
        working.context = context
        prepared = _prepare_sample(working, model_config, user_id)
        token_count = count_prepared_tokens(prepared, tokenizer)

    # Second pass: drop reply-target messages if still over limit
    while context and token_count > effective_limit:
        context.pop(0)
        dropped += 1
        working.context = context
        prepared = _prepare_sample(working, model_config, user_id)
        token_count = count_prepared_tokens(prepared, tokenizer)

    still_over = token_count > effective_limit
    return prepared, dropped, still_over
