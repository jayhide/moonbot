"""Tests for sample.py - two-form data representation."""

import pytest

from pipeline.sample import (
    ContextMessage,
    Response,
    ConversationSample,
    PreparedSample,
    _prepare_sample,
    truncate_and_prepare,
)
from pipeline.model_config import ModelConfig


def make_context(n, prefix="msg"):
    """Helper to create n ContextMessage objects."""
    return [
        ContextMessage(
            author=f"User{i}",
            author_id=str(i),
            content=f"{prefix}{i}",
            timestamp=f"2025-01-01T10:{i:02d}:00Z",
        )
        for i in range(n)
    ]


def make_sample(n_context=3, with_response=True):
    """Helper to create a ConversationSample."""
    context = make_context(n_context)
    response = None
    if with_response:
        response = Response(
            content="my response",
            timestamp="2025-01-01T10:30:00Z",
            is_reply=True,
            reply_to_id="42",
        )
    return ConversationSample(
        id="sample1",
        channel_id="ch1",
        channel_name="general",
        context=context,
        response=response,
    )


class TestContextMessage:
    def test_construction(self):
        cm = ContextMessage(
            author="Alice",
            author_id="1",
            content="hello",
            timestamp="2025-01-01T10:00:00Z",
        )
        assert cm.author == "Alice"
        assert cm.author_id == "1"
        assert cm.content == "hello"
        assert cm.timestamp == "2025-01-01T10:00:00Z"

    def test_default_is_reply_target(self):
        cm = ContextMessage(author="A", author_id="1", content="hi", timestamp="t")
        assert cm.is_reply_target is False

    def test_explicit_is_reply_target(self):
        cm = ContextMessage(
            author="A", author_id="1", content="hi", timestamp="t",
            is_reply_target=True,
        )
        assert cm.is_reply_target is True


class TestResponse:
    def test_construction(self):
        r = Response(
            content="hello",
            timestamp="2025-01-01T10:00:00Z",
            is_reply=True,
            reply_to_id="42",
        )
        assert r.content == "hello"
        assert r.timestamp == "2025-01-01T10:00:00Z"
        assert r.is_reply is True
        assert r.reply_to_id == "42"

    def test_defaults(self):
        r = Response(content="hi", timestamp="t")
        assert r.is_reply is False
        assert r.reply_to_id is None


class TestConversationSampleSerialization:
    def test_to_dict(self):
        sample = make_sample(n_context=2)
        d = sample.to_dict()

        assert d["id"] == "sample1"
        assert d["channel_id"] == "ch1"
        assert d["channel_name"] == "general"
        assert len(d["context"]) == 2
        assert d["context"][0]["author"] == "User0"
        assert d["context"][0]["content"] == "msg0"
        assert d["context"][0]["is_reply_target"] is False
        assert d["response"]["content"] == "my response"
        assert d["response"]["is_reply"] is True
        assert d["response"]["reply_to_id"] == "42"

    def test_round_trip(self):
        sample = make_sample(n_context=3)
        restored = ConversationSample.from_dict(sample.to_dict())

        assert restored.id == sample.id
        assert restored.channel_id == sample.channel_id
        assert restored.channel_name == sample.channel_name
        assert len(restored.context) == len(sample.context)
        for orig, rest in zip(sample.context, restored.context):
            assert rest.author == orig.author
            assert rest.author_id == orig.author_id
            assert rest.content == orig.content
            assert rest.timestamp == orig.timestamp
            assert rest.is_reply_target == orig.is_reply_target
        assert restored.response.content == sample.response.content
        assert restored.response.is_reply == sample.response.is_reply
        assert restored.response.reply_to_id == sample.response.reply_to_id

    def test_inference_sample_to_dict_omits_response(self):
        sample = make_sample(with_response=False)
        d = sample.to_dict()
        assert "response" not in d

    def test_from_dict_missing_response(self):
        d = {
            "id": "x",
            "channel_id": "ch",
            "channel_name": "gen",
            "context": [],
        }
        sample = ConversationSample.from_dict(d)
        assert sample.response is None

    def test_reply_context_round_trip(self):
        """reply_context should survive serialization and deserialization."""
        reply_ctx = [
            ContextMessage(
                author="Alice",
                author_id="a1",
                content="original message",
                timestamp="2025-01-01T09:00:00Z",
            ),
            ContextMessage(
                author="Bob",
                author_id="b1",
                content="followup",
                timestamp="2025-01-01T09:01:00Z",
            ),
        ]
        sample = make_sample(n_context=2)
        sample.reply_context = reply_ctx

        d = sample.to_dict()
        assert "reply_context" in d
        assert len(d["reply_context"]) == 2

        restored = ConversationSample.from_dict(d)
        assert restored.reply_context is not None
        assert len(restored.reply_context) == 2
        assert restored.reply_context[0].author == "Alice"
        assert restored.reply_context[0].content == "original message"
        assert restored.reply_context[1].author == "Bob"

    def test_reply_context_none_omitted_from_dict(self):
        """reply_context=None should not appear in serialized dict."""
        sample = make_sample(n_context=2)
        assert sample.reply_context is None
        d = sample.to_dict()
        assert "reply_context" not in d

    def test_from_dict_missing_reply_context_defaults_none(self):
        """Old data without reply_context should deserialize as None."""
        d = {
            "id": "x",
            "channel_id": "ch",
            "channel_name": "gen",
            "context": [],
        }
        sample = ConversationSample.from_dict(d)
        assert sample.reply_context is None


class TestPreparedSample:
    def test_to_sharegpt(self):
        ps = PreparedSample(prompt="the prompt", response="the response")
        result = ps.to_sharegpt()
        assert result == {
            "conversations": [
                {"from": "human", "value": "the prompt"},
                {"from": "gpt", "value": "the response"},
            ]
        }

    def test_to_chatml(self):
        ps = PreparedSample(prompt="the prompt", response="the response")
        result = ps.to_chatml()
        assert result == {
            "messages": [
                {"role": "user", "content": "the prompt"},
                {"role": "assistant", "content": "the response"},
            ]
        }

    def test_to_messages_with_response(self):
        ps = PreparedSample(prompt="p", response="r")
        msgs = ps.to_messages()
        assert len(msgs) == 2
        assert msgs[0] == {"role": "user", "content": "p"}
        assert msgs[1] == {"role": "assistant", "content": "r"}

    def test_to_messages_without_response(self):
        ps = PreparedSample(prompt="p", response=None)
        msgs = ps.to_messages()
        assert len(msgs) == 1
        assert msgs[0] == {"role": "user", "content": "p"}

    def test_to_sharegpt_raises_without_response(self):
        ps = PreparedSample(prompt="p", response=None)
        with pytest.raises(AssertionError):
            ps.to_sharegpt()

    def test_to_chatml_raises_without_response(self):
        ps = PreparedSample(prompt="p", response=None)
        with pytest.raises(AssertionError):
            ps.to_chatml()


class TestPrepareSample:
    def test_trims_context(self):
        """10 context messages + config with context_messages=3 → only last 3 used."""
        sample = make_sample(n_context=10)
        config = ModelConfig(context_messages=3)
        prepared = _prepare_sample(sample, config)

        # The prompt should contain the last 3 context authors (User7, User8, User9)
        assert "User7:" in prepared.prompt
        assert "User8:" in prepared.prompt
        assert "User9:" in prepared.prompt
        # Earlier messages should not appear
        assert "User0:" not in prepared.prompt
        assert "User5:" not in prepared.prompt

    def test_user_id_substitution(self):
        """user_id matching an author_id gets replaced with display_name."""
        context = [
            ContextMessage(
                author="OriginalName",
                author_id="target_id",
                content="hello there",
                timestamp="t",
            ),
        ]
        sample = ConversationSample(
            id="s1", channel_id="ch", channel_name="gen",
            context=context,
            response=Response(content="reply", timestamp="t"),
        )
        config = ModelConfig(context_messages=5, display_name="DisplayName")
        prepared = _prepare_sample(sample, config, user_id="target_id")

        assert "DisplayName: hello there" in prepared.prompt
        assert "OriginalName" not in prepared.prompt

    def test_empty_context_produces_conversation_start(self):
        sample = ConversationSample(
            id="s1", channel_id="ch", channel_name="gen",
            context=[],
            response=Response(content="reply", timestamp="t"),
        )
        config = ModelConfig(context_messages=5)
        prepared = _prepare_sample(sample, config)

        assert "[conversation start]" in prepared.prompt

    def test_response_carried_through(self):
        sample = make_sample()
        config = ModelConfig(context_messages=5)
        prepared = _prepare_sample(sample, config)

        assert prepared.response == "my response"

    def test_inference_sample_response_none(self):
        sample = make_sample(with_response=False)
        config = ModelConfig(context_messages=5)
        prepared = _prepare_sample(sample, config)

        assert prepared.response is None

    def test_reply_anchored_mode_uses_reply_context(self):
        """When mode is reply_anchored and reply_context exists, use it."""
        reply_ctx = [
            ContextMessage(
                author="ReplyCtxUser",
                author_id="rc1",
                content="reply context msg",
                timestamp="2025-01-01T09:00:00Z",
            ),
        ]
        sample = make_sample(n_context=3)
        sample.reply_context = reply_ctx

        config = ModelConfig(
            context_messages=5,
            reply_context_mode="reply_anchored",
        )
        prepared = _prepare_sample(sample, config)

        assert "ReplyCtxUser:" in prepared.prompt
        assert "reply context msg" in prepared.prompt
        # Default context authors should NOT appear
        assert "User0:" not in prepared.prompt

    def test_default_mode_ignores_reply_context(self):
        """When mode is default, use standard context even if reply_context exists."""
        reply_ctx = [
            ContextMessage(
                author="ReplyCtxUser",
                author_id="rc1",
                content="reply context msg",
                timestamp="2025-01-01T09:00:00Z",
            ),
        ]
        sample = make_sample(n_context=3)
        sample.reply_context = reply_ctx

        config = ModelConfig(
            context_messages=5,
            reply_context_mode="default",
        )
        prepared = _prepare_sample(sample, config)

        assert "User0:" in prepared.prompt
        assert "ReplyCtxUser:" not in prepared.prompt

    def test_reply_anchored_falls_back_when_no_reply_context(self):
        """When mode is reply_anchored but reply_context is None, use default context."""
        sample = make_sample(n_context=3)
        assert sample.reply_context is None

        config = ModelConfig(
            context_messages=5,
            reply_context_mode="reply_anchored",
        )
        prepared = _prepare_sample(sample, config)

        # Should use default context
        assert "User0:" in prepared.prompt

    def test_name_map_substitution(self):
        """name_map in ModelConfig causes non-target user names to be replaced."""
        context = [
            ContextMessage(
                author="OldAlice", author_id="a1",
                content="hello", timestamp="t",
            ),
        ]
        sample = ConversationSample(
            id="s1", channel_id="ch", channel_name="gen",
            context=context,
            response=Response(content="reply", timestamp="t"),
        )
        config = ModelConfig(
            context_messages=5,
            name_map={"a1": "Alice"},
        )
        prepared = _prepare_sample(sample, config)

        assert "Alice: hello" in prepared.prompt
        assert "OldAlice" not in prepared.prompt

    def test_name_map_with_user_id_both(self):
        """Target user uses display_name, mapped user uses name_map, unmapped keeps original."""
        context = [
            ContextMessage(
                author="OldTarget", author_id="target1",
                content="my msg", timestamp="t",
            ),
            ContextMessage(
                author="OldAlice", author_id="a1",
                content="alice msg", timestamp="t",
            ),
            ContextMessage(
                author="Unknown", author_id="u1",
                content="unknown msg", timestamp="t",
            ),
        ]
        sample = ConversationSample(
            id="s1", channel_id="ch", channel_name="gen",
            context=context,
            response=Response(content="reply", timestamp="t"),
        )
        config = ModelConfig(
            context_messages=5,
            display_name="TargetName",
            name_map={"a1": "Alice"},
        )
        prepared = _prepare_sample(sample, config, user_id="target1")

        assert "TargetName: my msg" in prepared.prompt
        assert "Alice: alice msg" in prepared.prompt
        assert "Unknown: unknown msg" in prepared.prompt
        assert "OldTarget" not in prepared.prompt
        assert "OldAlice" not in prepared.prompt


class TestTruncateAndPrepareInferenceHeadroom:
    """Test that truncate_and_prepare applies inference_headroom when response is None."""

    @staticmethod
    def _mock_tokenizer(tokens_per_message=100):
        """Create a mock tokenizer that returns a fixed token count per message."""
        class MockTokenizer:
            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                # Return a list of fake tokens — length based on message count
                total = sum(tokens_per_message for _ in messages)
                return list(range(total))
        return MockTokenizer()

    def test_headroom_applied_for_inference(self):
        """With inference_headroom set and response=None, effective limit is reduced."""
        # 3 context messages, each ~100 tokens → ~300 total for user msg
        sample = make_sample(n_context=3, with_response=False)
        config = ModelConfig(context_messages=3, inference_headroom=200)

        # tokenizer returns 100 tokens per message (just 1 user message = 100 tokens)
        tokenizer = self._mock_tokenizer(tokens_per_message=100)

        # max_seq_length=512, headroom=200 → effective limit=312
        # Mock returns 100 tokens (just the user message), fits in 312
        prepared, dropped, still_over = truncate_and_prepare(
            sample, config, tokenizer, 512
        )
        assert prepared is not None
        assert still_over is False

    def test_headroom_not_applied_for_training(self):
        """With response present, full max_seq_length is used (no headroom reduction)."""
        sample = make_sample(n_context=3, with_response=True)
        config = ModelConfig(context_messages=3, inference_headroom=200)

        tokenizer = self._mock_tokenizer(tokens_per_message=100)

        # With response, 2 messages × 100 = 200 tokens, fits in 512
        prepared, dropped, still_over = truncate_and_prepare(
            sample, config, tokenizer, 512
        )
        assert prepared is not None
        assert still_over is False

    def test_headroom_zero_is_noop(self):
        """inference_headroom=0 means no reduction for inference."""
        sample = make_sample(n_context=3, with_response=False)
        config = ModelConfig(context_messages=3, inference_headroom=0)

        tokenizer = self._mock_tokenizer(tokens_per_message=100)

        prepared, dropped, still_over = truncate_and_prepare(
            sample, config, tokenizer, 512
        )
        assert prepared is not None
        assert still_over is False

    def test_headroom_forces_context_drop(self):
        """Large headroom should force context messages to be dropped."""
        sample = make_sample(n_context=5, with_response=False)
        # Each message = 400 tokens, effective limit = 512 - 400 = 112
        # 1 user message = 400 tokens, won't fit in 112 even with 0 context
        config = ModelConfig(context_messages=5, inference_headroom=400)

        tokenizer = self._mock_tokenizer(tokens_per_message=400)

        prepared, dropped, still_over = truncate_and_prepare(
            sample, config, tokenizer, 512
        )
        # All context dropped, still over limit
        assert dropped == 5
        assert still_over is True
