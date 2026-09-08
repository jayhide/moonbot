"""Tests for context.py - shared context collection logic."""

import pytest

from pipeline.context import (
    VALID_MESSAGE_TYPES,
    LOW_QUALITY_THRESHOLD,
    is_valid_message_type,
    get_reply_target_id,
    build_context_message,
    collect_context,
    collect_reply_anchored_context,
    is_low_quality_context_window,
)
from pipeline.sample import ContextMessage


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
):
    """Helper to create a Discord message dict."""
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
    }
    if reference:
        msg["reference"] = reference
    return msg


class TestIsValidMessageType:
    def test_default_is_valid(self):
        assert is_valid_message_type(make_msg(msg_type="Default"))

    def test_reply_is_valid(self):
        assert is_valid_message_type(make_msg(msg_type="Reply"))

    def test_system_is_invalid(self):
        assert not is_valid_message_type(make_msg(msg_type="ChannelPinnedMessage"))

    def test_missing_type_is_invalid(self):
        assert not is_valid_message_type({"content": "hello"})

    def test_none_type_is_invalid(self):
        assert not is_valid_message_type(make_msg(msg_type=None))


class TestGetReplyTargetId:
    def test_no_reference(self):
        assert get_reply_target_id(make_msg()) is None

    def test_with_reference(self):
        msg = make_msg(reference={"messageId": "42"})
        assert get_reply_target_id(msg) == "42"

    def test_empty_reference(self):
        msg = make_msg(reference={})
        assert get_reply_target_id(msg) is None


class TestBuildContextMessage:
    def test_basic_message(self):
        msg = make_msg(content="hi there", author="Alice", author_id="5")
        result = build_context_message(msg)
        assert result.author == "Alice"
        assert result.author_id == "5"
        assert result.content == "hi there"
        assert result.timestamp == "2025-01-01T10:00:00Z"
        assert result.is_reply_target is False

    def test_reply_target_flag(self):
        msg = make_msg(content="original")
        result = build_context_message(msg, is_reply_target=True)
        assert result.is_reply_target is True

    def test_empty_content_returns_none(self):
        msg = make_msg(content="")
        assert build_context_message(msg) is None

    def test_attachment_included_in_content(self):
        msg = make_msg(
            content="look at this",
            attachments=[{"contentType": "image/png"}],
        )
        result = build_context_message(msg)
        assert "[image]" in result.content


class TestCollectContext:
    def test_basic_backwards_walk(self):
        messages = [
            make_msg(content="msg1", msg_id="1", author="A", author_id="a"),
            make_msg(content="msg2", msg_id="2", author="B", author_id="b"),
            make_msg(content="msg3", msg_id="3", author="C", author_id="c"),
            make_msg(content="target", msg_id="4", author="D", author_id="d"),
        ]
        ctx = collect_context(messages, end_idx=3, window=5)
        assert len(ctx) == 3
        assert ctx[0].content == "msg1"
        assert ctx[1].content == "msg2"
        assert ctx[2].content == "msg3"

    def test_window_limits_context(self):
        messages = [
            make_msg(content=f"msg{i}", msg_id=str(i)) for i in range(10)
        ]
        ctx = collect_context(messages, end_idx=9, window=3)
        assert len(ctx) == 3
        # Should be the 3 messages right before index 9
        assert ctx[0].content == "msg6"
        assert ctx[1].content == "msg7"
        assert ctx[2].content == "msg8"

    def test_skips_bots_when_exclude_bots(self):
        messages = [
            make_msg(content="human", msg_id="1", is_bot=False),
            make_msg(content="bot msg", msg_id="2", is_bot=True),
            make_msg(content="human2", msg_id="3", is_bot=False),
            make_msg(content="target", msg_id="4"),
        ]
        ctx = collect_context(messages, end_idx=3, window=5, exclude_bots=True)
        assert len(ctx) == 2
        assert ctx[0].content == "human"
        assert ctx[1].content == "human2"

    def test_includes_bots_when_not_excluded(self):
        messages = [
            make_msg(content="human", msg_id="1", is_bot=False),
            make_msg(content="bot msg", msg_id="2", is_bot=True),
            make_msg(content="target", msg_id="3"),
        ]
        ctx = collect_context(messages, end_idx=2, window=5, exclude_bots=False)
        assert len(ctx) == 2
        contents = [c.content for c in ctx]
        assert "bot msg" in contents

    def test_skips_invalid_message_types(self):
        messages = [
            make_msg(content="normal", msg_id="1", msg_type="Default"),
            make_msg(content="pinned", msg_id="2", msg_type="ChannelPinnedMessage"),
            make_msg(content="reply", msg_id="3", msg_type="Reply"),
            make_msg(content="target", msg_id="4"),
        ]
        ctx = collect_context(messages, end_idx=3, window=5)
        assert len(ctx) == 2
        assert ctx[0].content == "normal"
        assert ctx[1].content == "reply"

    def test_skips_empty_content(self):
        messages = [
            make_msg(content="has text", msg_id="1"),
            make_msg(content="", msg_id="2"),
            make_msg(content="also text", msg_id="3"),
            make_msg(content="target", msg_id="4"),
        ]
        ctx = collect_context(messages, end_idx=3, window=5)
        assert len(ctx) == 2
        assert ctx[0].content == "has text"
        assert ctx[1].content == "also text"

    def test_empty_context_at_start(self):
        messages = [make_msg(content="first", msg_id="1")]
        ctx = collect_context(messages, end_idx=0, window=5)
        assert ctx == []

    def test_reply_target_included(self):
        reply_target = make_msg(content="original", msg_id="50", author="Alice", author_id="a")
        messages = [
            make_msg(content="msg1", msg_id="1"),
            make_msg(content="msg2", msg_id="2"),
            make_msg(content="target", msg_id="3"),
        ]
        current_msg = make_msg(
            content="my reply",
            msg_id="3",
            reference={"messageId": "50"},
        )
        lookup = {"50": reply_target, "1": messages[0], "2": messages[1]}

        ctx = collect_context(
            messages,
            end_idx=2,
            window=5,
            current_msg=current_msg,
            message_lookup=lookup,
        )
        # Reply target should be first, marked as reply target
        assert ctx[0].is_reply_target is True
        assert ctx[0].content == "original"
        # Regular context follows
        assert ctx[1].content == "msg1"
        assert ctx[1].is_reply_target is False

    def test_reply_target_not_duplicated(self):
        """If reply target is already in context, don't add it again."""
        messages = [
            make_msg(content="original", msg_id="50", author="Alice", author_id="a"),
            make_msg(content="msg2", msg_id="2"),
            make_msg(content="target", msg_id="3"),
        ]
        current_msg = make_msg(
            content="my reply",
            msg_id="3",
            reference={"messageId": "50"},
        )
        lookup = {m.get("id", ""): m for m in messages}

        ctx = collect_context(
            messages,
            end_idx=2,
            window=5,
            current_msg=current_msg,
            message_lookup=lookup,
        )
        # Should have 2 entries, not 3 (reply target already in context)
        assert len(ctx) == 2
        # The original should NOT be marked as reply target since it was
        # collected normally
        assert ctx[0].is_reply_target is False

    def test_reply_target_bot_excluded(self):
        """If reply target is from a bot and we're excluding bots, skip it."""
        reply_target = make_msg(content="bot original", msg_id="50", is_bot=True)
        messages = [
            make_msg(content="msg1", msg_id="1"),
            make_msg(content="target", msg_id="2"),
        ]
        current_msg = make_msg(reference={"messageId": "50"})
        lookup = {"50": reply_target}

        ctx = collect_context(
            messages,
            end_idx=1,
            window=5,
            exclude_bots=True,
            current_msg=current_msg,
            message_lookup=lookup,
        )
        # Only regular context, no bot reply target
        assert len(ctx) == 1
        assert ctx[0].content == "msg1"


class TestIsLowQualityContextWindow:
    def _cm(self, content):
        """Helper to create a ContextMessage with only content filled in."""
        return ContextMessage(author="", author_id="", content=content, timestamp="")

    def test_empty_context_not_low_quality(self):
        assert not is_low_quality_context_window([])

    def test_all_good_messages(self):
        ctx = [
            self._cm("hello there"),
            self._cm("how are you?"),
            self._cm("doing great!"),
        ]
        assert not is_low_quality_context_window(ctx)

    def test_all_media_only(self):
        ctx = [
            self._cm("[image]"),
            self._cm("[video]"),
            self._cm("[sticker]"),
        ]
        assert is_low_quality_context_window(ctx)

    def test_exactly_at_threshold(self):
        # 7 out of 10 = 70% exactly, should NOT be low quality (> 0.7 required)
        ctx = [self._cm("[image]")] * 7 + [self._cm("real text here")] * 3
        assert not is_low_quality_context_window(ctx)

    def test_above_threshold(self):
        # 8 out of 10 = 80%, should be low quality
        ctx = [self._cm("[image]")] * 8 + [self._cm("real text here")] * 2
        assert is_low_quality_context_window(ctx)

    def test_constants(self):
        assert VALID_MESSAGE_TYPES == ("Default", "Reply")
        assert LOW_QUALITY_THRESHOLD == 0.7


class TestCollectReplyAnchoredContext:
    def test_reply_target_is_last_message(self):
        """Reply target should be the last message in the returned context."""
        messages = [
            make_msg(content="msg1", msg_id="1", author="A", author_id="a"),
            make_msg(content="msg2", msg_id="2", author="B", author_id="b"),
            make_msg(content="reply_target", msg_id="3", author="C", author_id="c"),
            make_msg(content="after_target", msg_id="4", author="D", author_id="d"),
        ]
        ctx = collect_reply_anchored_context(messages, reply_target_idx=2, window=5)
        assert len(ctx) == 3
        assert ctx[-1].content == "reply_target"
        assert ctx[0].content == "msg1"
        assert ctx[1].content == "msg2"

    def test_window_limits(self):
        """Window should limit how many messages are collected."""
        messages = [
            make_msg(content=f"msg{i}", msg_id=str(i)) for i in range(10)
        ]
        ctx = collect_reply_anchored_context(messages, reply_target_idx=8, window=3)
        assert len(ctx) == 3
        assert ctx[-1].content == "msg8"
        assert ctx[0].content == "msg6"

    def test_bots_excluded(self):
        """Bot messages should be excluded when exclude_bots=True."""
        messages = [
            make_msg(content="human1", msg_id="1", is_bot=False),
            make_msg(content="bot_msg", msg_id="2", is_bot=True),
            make_msg(content="human2", msg_id="3", is_bot=False),
            make_msg(content="target", msg_id="4", is_bot=False),
        ]
        ctx = collect_reply_anchored_context(messages, reply_target_idx=3, window=5)
        assert len(ctx) == 3
        contents = [c.content for c in ctx]
        assert "bot_msg" not in contents
        assert "target" in contents

    def test_target_at_index_zero(self):
        """Reply target at the start of the channel yields just that message."""
        messages = [
            make_msg(content="first_msg", msg_id="1"),
            make_msg(content="second", msg_id="2"),
        ]
        ctx = collect_reply_anchored_context(messages, reply_target_idx=0, window=5)
        assert len(ctx) == 1
        assert ctx[0].content == "first_msg"

    def test_no_is_reply_target_marker(self):
        """Messages in reply-anchored context should not have is_reply_target set."""
        messages = [
            make_msg(content="msg1", msg_id="1"),
            make_msg(content="target", msg_id="2"),
        ]
        ctx = collect_reply_anchored_context(messages, reply_target_idx=1, window=5)
        for msg in ctx:
            assert msg.is_reply_target is False
