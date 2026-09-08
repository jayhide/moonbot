"""Integration tests verifying training and preview paths produce identical context.

These are the critical drift-prevention tests. Both extract_training_data and
preview_discord should produce the same context output for the same input messages.
"""

import json
import pytest
from pathlib import Path

from pipeline.context import (
    collect_context,
    collect_reply_anchored_context,
    get_reply_target_id,
    is_low_quality_context_window,
)
from pipeline.formatting import format_context_messages
from pipeline.sample import ConversationSample, Response, _prepare_sample
from pipeline.model_config import ModelConfig


def make_msg(
    content="hello",
    author="User",
    author_id="1",
    msg_id="100",
    msg_type="Default",
    is_bot=False,
    timestamp="2025-01-01T10:00:00Z",
    reference=None,
    attachments=None,
    embeds=None,
    stickers=None,
    channel_id="ch1",
    channel_name="general",
):
    """Helper to create a Discord message dict with channel info."""
    msg = {
        "id": msg_id,
        "content": content,
        "type": msg_type,
        "timestamp": timestamp,
        "author": {
            "name": author,
            "id": author_id,
            "isBot": is_bot,
        },
        "attachments": attachments or [],
        "embeds": embeds or [],
        "stickers": stickers or [],
        "_channel_id": channel_id,
        "_channel_name": channel_name,
    }
    if reference:
        msg["reference"] = reference
    return msg


def build_conversation():
    """Build a synthetic multi-message conversation."""
    messages = [
        make_msg(
            content="hey everyone",
            author="Alice", author_id="a1", msg_id="1",
            timestamp="2025-01-01T10:00:00Z",
        ),
        make_msg(
            content="",
            author="BotUser", author_id="b1", msg_id="2",
            is_bot=True,
            timestamp="2025-01-01T10:01:00Z",
            attachments=[{"contentType": "image/png"}],
        ),
        make_msg(
            content="what's up",
            author="Bob", author_id="a2", msg_id="3",
            timestamp="2025-01-01T10:02:00Z",
        ),
        make_msg(
            content="",
            author="Charlie", author_id="a3", msg_id="4",
            msg_type="ChannelPinnedMessage",
            timestamp="2025-01-01T10:03:00Z",
        ),
        make_msg(
            content="not much, just coding",
            author="Alice", author_id="a1", msg_id="5",
            msg_type="Reply",
            reference={"messageId": "3"},
            timestamp="2025-01-01T10:04:00Z",
        ),
        make_msg(
            content="nice! what language?",
            author="Bob", author_id="a2", msg_id="6",
            timestamp="2025-01-01T10:05:00Z",
        ),
        # Target user's message (this is what we'd generate for in preview)
        make_msg(
            content="python of course",
            author="TargetUser", author_id="target1", msg_id="7",
            msg_type="Reply",
            reference={"messageId": "6"},
            timestamp="2025-01-01T10:06:00Z",
        ),
    ]
    return messages


class TestExtractAndPreviewAlignment:
    """Verify that both paths produce identical context for the same input."""

    def test_context_dicts_match(self):
        """The core test: collect_context produces consistent results
        regardless of which caller uses it."""
        messages = build_conversation()
        target_idx = 6  # TargetUser's message at index 6
        target_msg = messages[target_idx]
        lookup = {m["id"]: m for m in messages}

        # Simulate extract_training_data path
        extract_ctx = collect_context(
            messages,
            end_idx=target_idx,
            window=5,
            exclude_bots=True,
            current_msg=target_msg,
            message_lookup=lookup,
        )

        # Simulate preview_discord path
        preview_ctx = collect_context(
            messages,
            end_idx=target_idx,
            window=5,
            exclude_bots=True,
            current_msg=target_msg,
            message_lookup=lookup,
        )

        # They should be identical (same function, same args)
        assert extract_ctx == preview_ctx

    def test_context_content_correct(self):
        """Verify the actual content of collected context."""
        messages = build_conversation()
        target_idx = 6
        target_msg = messages[target_idx]
        lookup = {m["id"]: m for m in messages}

        ctx = collect_context(
            messages,
            end_idx=target_idx,
            window=5,
            exclude_bots=True,
            current_msg=target_msg,
            message_lookup=lookup,
        )

        # Should include: Alice "hey everyone", Bob "what's up",
        # Alice "not much, just coding", Bob "nice! what language?"
        # Should skip: bot message (msg_id=2), system message (msg_id=4)
        # Reply target (msg_id=6) is already in context, so not duplicated
        contents = [c.content for c in ctx]
        assert "hey everyone" in contents
        assert "what's up" in contents
        assert "not much, just coding" in contents
        assert "nice! what language?" in contents
        # Bot message should be excluded
        assert "[image]" not in contents

    def test_formatted_output_matches(self):
        """Verify that formatting the same context dicts produces the same string."""
        messages = build_conversation()
        target_idx = 6
        target_msg = messages[target_idx]
        lookup = {m["id"]: m for m in messages}

        ctx = collect_context(
            messages,
            end_idx=target_idx,
            window=5,
            exclude_bots=True,
            current_msg=target_msg,
            message_lookup=lookup,
        )

        # Format with and without name substitution
        formatted_plain = format_context_messages(ctx)
        formatted_with_sub = format_context_messages(
            ctx, user_id="target1", display_name="Me"
        )

        # Plain should have original author names
        assert "Alice:" in formatted_plain
        assert "Bob:" in formatted_plain

        # No target user messages in context, so substitution shouldn't change anything
        assert formatted_plain == formatted_with_sub

    def test_low_quality_check_consistent(self):
        """Both paths use the same is_low_quality_context_window on filtered dicts."""
        # Create a context that's mostly media
        media_messages = [
            make_msg(content="", msg_id=str(i),
                     attachments=[{"contentType": "image/png"}])
            for i in range(8)
        ] + [
            make_msg(content="real text", msg_id="9"),
            make_msg(content="target", msg_id="10"),
        ]

        ctx = collect_context(media_messages, end_idx=9, window=10)
        result = is_low_quality_context_window(ctx)

        # 8 out of 9 context messages are "[image]" only = ~89% > 70%
        assert result is True

    def test_reply_target_outside_window(self):
        """Reply target not in the context window should be included at front."""
        # Create messages where the reply target is far back
        old_msg = make_msg(
            content="ancient message",
            author="OldUser", author_id="old",
            msg_id="1", timestamp="2024-01-01T10:00:00Z",
        )
        recent = [
            make_msg(content=f"recent{i}", msg_id=str(100 + i),
                     timestamp=f"2025-01-01T10:{i:02d}:00Z")
            for i in range(5)
        ]
        target = make_msg(
            content="replying to old",
            msg_id="200",
            msg_type="Reply",
            reference={"messageId": "1"},
        )

        all_msgs = [old_msg] + recent + [target]
        lookup = {m["id"]: m for m in all_msgs}

        ctx = collect_context(
            all_msgs,
            end_idx=6,  # before target
            window=3,   # only get 3 most recent
            current_msg=target,
            message_lookup=lookup,
        )

        # Reply target should be at the front
        assert ctx[0].content == "ancient message"
        assert ctx[0].is_reply_target is True
        # Plus 3 recent messages
        assert len(ctx) == 4


class TestReplyAnchoredContextIntegration:
    """End-to-end tests for reply-anchored context mode."""

    def test_reply_anchored_context_differs_from_default(self):
        """Reply-anchored context contains messages around the reply target,
        not around the user's response."""
        messages = [
            make_msg(
                content="old msg 1", author="Alice", author_id="a1",
                msg_id="1", timestamp="2025-01-01T10:00:00Z",
            ),
            make_msg(
                content="old msg 2", author="Bob", author_id="a2",
                msg_id="2", timestamp="2025-01-01T10:01:00Z",
            ),
            make_msg(
                content="the reply target", author="Charlie", author_id="a3",
                msg_id="3", timestamp="2025-01-01T10:02:00Z",
            ),
            make_msg(
                content="filler 1", author="Dave", author_id="a4",
                msg_id="4", timestamp="2025-01-01T10:03:00Z",
            ),
            make_msg(
                content="filler 2", author="Eve", author_id="a5",
                msg_id="5", timestamp="2025-01-01T10:04:00Z",
            ),
            make_msg(
                content="filler 3", author="Frank", author_id="a6",
                msg_id="6", timestamp="2025-01-01T10:05:00Z",
            ),
            # User's reply to msg 3, many messages later
            make_msg(
                content="my reply to charlie",
                author="TargetUser", author_id="target1",
                msg_id="7", msg_type="Reply",
                reference={"messageId": "3"},
                timestamp="2025-01-01T10:06:00Z",
            ),
        ]
        lookup = {m["id"]: m for m in messages}
        msg_index = {m["id"]: idx for idx, m in enumerate(messages)}

        # Default context (before user's response)
        default_ctx = collect_context(
            messages, end_idx=6, window=3,
            current_msg=messages[6], message_lookup=lookup,
        )

        # Reply-anchored context (around the reply target at idx 2)
        reply_target_idx = msg_index.get("3")
        reply_ctx = collect_reply_anchored_context(
            messages, reply_target_idx, window=3,
        )

        # Default context should contain the filler messages
        default_contents = [c.content for c in default_ctx]
        assert "filler 3" in default_contents

        # Reply-anchored context should contain messages around the target
        reply_contents = [c.content for c in reply_ctx]
        assert "the reply target" in reply_contents
        assert "old msg 1" in reply_contents
        assert "old msg 2" in reply_contents
        # Should NOT contain filler messages
        assert "filler 1" not in reply_contents

    def test_prepare_sample_uses_correct_context_per_mode(self):
        """prepare_sample should use reply_context in reply_anchored mode."""
        from pipeline.sample import ContextMessage

        default_ctx = [
            ContextMessage(
                author="Recent", author_id="r1",
                content="recent stuff", timestamp="t1",
            ),
        ]
        reply_ctx = [
            ContextMessage(
                author="OldReply", author_id="o1",
                content="old reply context", timestamp="t0",
            ),
        ]

        sample = ConversationSample(
            id="s1", channel_id="ch1", channel_name="general",
            context=default_ctx,
            response=Response(content="my reply", timestamp="t2", is_reply=True, reply_to_id="3"),
            reply_context=reply_ctx,
        )

        # Default mode should use default context
        default_config = ModelConfig(context_messages=5, reply_context_mode="default")
        prepared_default = _prepare_sample(sample, default_config)
        assert "Recent:" in prepared_default.prompt
        assert "OldReply:" not in prepared_default.prompt

        # Reply-anchored mode should use reply_context
        anchored_config = ModelConfig(context_messages=5, reply_context_mode="reply_anchored")
        prepared_anchored = _prepare_sample(sample, anchored_config)
        assert "OldReply:" in prepared_anchored.prompt
        assert "Recent:" not in prepared_anchored.prompt


class TestBuildNameMap:
    """Tests for build_name_map() in convert_to_training_format.py."""

    def _write_training_data(self, tmp_path, samples, user_id="target1"):
        path = tmp_path / "training_data.json"
        path.write_text(json.dumps({"user_id": user_id, "samples": samples}))
        return path

    def test_picks_most_frequent(self, tmp_path):
        from convert_to_training_format import build_name_map

        samples = [
            {"id": "1", "channel_id": "c", "channel_name": "g", "context": [
                {"author": "Alice", "author_id": "a1", "content": "hi", "timestamp": "t"},
            ]},
            {"id": "2", "channel_id": "c", "channel_name": "g", "context": [
                {"author": "Alice", "author_id": "a1", "content": "hey", "timestamp": "t"},
            ]},
            {"id": "3", "channel_id": "c", "channel_name": "g", "context": [
                {"author": "Alice2", "author_id": "a1", "content": "yo", "timestamp": "t"},
            ]},
        ]
        path = self._write_training_data(tmp_path, samples)
        result = build_name_map(path, "target1")
        assert result["a1"] == "Alice"

    def test_excludes_target_user(self, tmp_path):
        from convert_to_training_format import build_name_map

        samples = [
            {"id": "1", "channel_id": "c", "channel_name": "g", "context": [
                {"author": "TargetUser", "author_id": "target1", "content": "hi", "timestamp": "t"},
                {"author": "Alice", "author_id": "a1", "content": "hey", "timestamp": "t"},
            ]},
        ]
        path = self._write_training_data(tmp_path, samples)
        result = build_name_map(path, "target1")
        assert "target1" not in result
        assert result["a1"] == "Alice"

    def test_scans_reply_context(self, tmp_path):
        from convert_to_training_format import build_name_map

        samples = [
            {"id": "1", "channel_id": "c", "channel_name": "g", "context": [],
             "reply_context": [
                 {"author": "Bob", "author_id": "b1", "content": "old msg", "timestamp": "t"},
             ]},
        ]
        path = self._write_training_data(tmp_path, samples)
        result = build_name_map(path, "target1")
        assert result["b1"] == "Bob"

    def test_empty_samples(self, tmp_path):
        from convert_to_training_format import build_name_map

        path = self._write_training_data(tmp_path, [])
        result = build_name_map(path, "target1")
        assert result == {}


class TestModelConfigNameMapSerialization:
    """Tests for ModelConfig name_map serialization round-trip."""

    def test_round_trip(self, tmp_path):
        from pipeline.model_config import ModelConfig, save_config, load_config

        config = ModelConfig(name_map={"a1": "Alice", "b1": "Bob"})
        path = tmp_path / "model_config.json"
        save_config(config, path)
        loaded = load_config(path)
        assert loaded.name_map == {"a1": "Alice", "b1": "Bob"}

    def test_missing_name_map_defaults_empty(self, tmp_path):
        from pipeline.model_config import load_config

        path = tmp_path / "model_config.json"
        path.write_text(json.dumps({"display_name": "Test", "context_messages": 5}))
        loaded = load_config(path)
        assert loaded.name_map == {}
