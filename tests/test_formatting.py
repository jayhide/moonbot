"""Tests for formatting.py - shared message formatting logic."""

import pytest

from pipeline.formatting import (
    format_context_line,
    format_message_content,
    is_low_quality_context,
    get_author_name,
    get_author_id,
    is_bot,
    get_attachment_indicators,
    format_context_messages,
)
from pipeline.sample import ContextMessage


def make_msg(
    content="hello",
    author="User",
    author_id="1",
    nickname=None,
    is_bot_flag=False,
    attachments=None,
    embeds=None,
    stickers=None,
):
    """Helper to create a Discord message dict."""
    author_dict = {"name": author, "id": author_id, "isBot": is_bot_flag}
    if nickname:
        author_dict["nickname"] = nickname
    return {
        "content": content,
        "author": author_dict,
        "attachments": attachments or [],
        "embeds": embeds or [],
        "stickers": stickers or [],
    }


class TestFormatContextLine:
    def test_basic(self):
        assert format_context_line("Alice", "hello") == "Alice: hello"

    def test_reply_target(self):
        result = format_context_line("Alice", "hello", is_reply_target=True)
        assert result == "[replying to] Alice: hello"

    def test_not_reply_target(self):
        result = format_context_line("Alice", "hello", is_reply_target=False)
        assert result == "Alice: hello"


class TestIsLowQualityContext:
    def test_normal_text(self):
        assert not is_low_quality_context("hey what's up")

    def test_empty(self):
        assert is_low_quality_context("")

    def test_whitespace_only(self):
        assert is_low_quality_context("   ")

    def test_image_only(self):
        assert is_low_quality_context("[image]")

    def test_multiple_media(self):
        assert is_low_quality_context("[image] [video]")

    def test_url_only(self):
        assert is_low_quality_context("https://example.com")

    def test_text_with_image(self):
        assert not is_low_quality_context("check this out [image]")

    def test_short_text_after_stripping(self):
        # Less than 5 chars meaningful text
        assert is_low_quality_context("ok https://example.com")

    def test_enough_text_after_stripping(self):
        assert not is_low_quality_context("hello world https://example.com")


class TestFormatMessageContent:
    def test_text_only(self):
        msg = make_msg(content="hello")
        assert format_message_content(msg) == "hello"

    def test_text_with_image(self):
        msg = make_msg(content="look", attachments=[{"contentType": "image/png"}])
        assert format_message_content(msg) == "look [image]"

    def test_image_only(self):
        msg = make_msg(content="", attachments=[{"contentType": "image/jpeg"}])
        assert format_message_content(msg) == "[image]"

    def test_embed(self):
        msg = make_msg(content="", embeds=[{"type": "rich"}])
        assert format_message_content(msg) == "[link]"

    def test_sticker(self):
        msg = make_msg(content="", stickers=[{"name": "cool"}])
        assert format_message_content(msg) == "[sticker]"


class TestGetAuthorName:
    def test_uses_nickname_when_available(self):
        msg = make_msg(author="user123", nickname="Cool Name")
        assert get_author_name(msg) == "Cool Name"

    def test_falls_back_to_name(self):
        msg = make_msg(author="user123")
        assert get_author_name(msg) == "user123"

    def test_missing_author(self):
        assert get_author_name({}) == "Unknown"


class TestGetAuthorId:
    def test_basic(self):
        msg = make_msg(author_id="12345")
        assert get_author_id(msg) == "12345"

    def test_missing(self):
        assert get_author_id({}) == ""


class TestIsBot:
    def test_bot(self):
        msg = make_msg(is_bot_flag=True)
        assert is_bot(msg)

    def test_not_bot(self):
        msg = make_msg(is_bot_flag=False)
        assert not is_bot(msg)


class TestFormatContextMessages:
    def test_basic(self):
        ctx = [
            ContextMessage(author="Alice", author_id="1", content="hi", timestamp=""),
            ContextMessage(author="Bob", author_id="2", content="hello", timestamp=""),
        ]
        result = format_context_messages(ctx)
        assert result == "Alice: hi\nBob: hello"

    def test_with_reply_target(self):
        ctx = [
            ContextMessage(author="Alice", author_id="1", content="original", timestamp="", is_reply_target=True),
            ContextMessage(author="Bob", author_id="2", content="hello", timestamp=""),
        ]
        result = format_context_messages(ctx)
        assert result == "[replying to] Alice: original\nBob: hello"

    def test_user_id_substitution(self):
        ctx = [
            ContextMessage(author="OldName", author_id="42", content="hi", timestamp=""),
            ContextMessage(author="Other", author_id="99", content="hey", timestamp=""),
        ]
        result = format_context_messages(ctx, user_id="42", display_name="NewName")
        assert "NewName: hi" in result
        assert "Other: hey" in result

    def test_empty_context(self):
        assert format_context_messages([]) == ""


class TestFormatContextMessagesNameMap:
    def test_name_map_substitutes_known_user(self):
        ctx = [
            ContextMessage(author="OldAlice", author_id="1", content="hi", timestamp=""),
        ]
        result = format_context_messages(ctx, name_map={"1": "Alice"})
        assert result == "Alice: hi"

    def test_name_map_ignores_unknown_user(self):
        ctx = [
            ContextMessage(author="Bob", author_id="99", content="hey", timestamp=""),
        ]
        result = format_context_messages(ctx, name_map={"1": "Alice"})
        assert result == "Bob: hey"

    def test_name_map_target_user_takes_priority(self):
        ctx = [
            ContextMessage(author="OldName", author_id="42", content="hi", timestamp=""),
        ]
        result = format_context_messages(
            ctx, user_id="42", display_name="TargetName",
            name_map={"42": "MappedName"},
        )
        assert "TargetName: hi" in result
        assert "MappedName" not in result

    def test_name_map_empty_dict(self):
        ctx = [
            ContextMessage(author="Alice", author_id="1", content="hi", timestamp=""),
        ]
        result = format_context_messages(ctx, name_map={})
        assert result == "Alice: hi"

    def test_name_map_none(self):
        ctx = [
            ContextMessage(author="Alice", author_id="1", content="hi", timestamp=""),
        ]
        result = format_context_messages(ctx, name_map=None)
        assert result == "Alice: hi"
