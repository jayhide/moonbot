"""Tests for eval_style.py. All messages are synthetic."""

import json

import numpy as np
import pytest
import torch

from eval_style import (
    assign_conversations,
    detect,
    finished_ids,
    giveaways,
    grouped_auc,
    habits,
    load_generated,
    noise_range,
    plain_messages,
    split_messages,
)
from inference import generate_response
from pipeline.model_config import ModelConfig
from pipeline.sample import PreparedSample

WORDS = "apple river stone cloud maple tiger piano lemon rocket garden window silver".split()


def msg(id, ts, channel="c1", content="hello", **extra):
    return {"id": id, "timestamp": ts, "_channel_id": channel, "content": content,
            "type": "Default", "author": {"id": "1", "name": "Alice"}, **extra}


def sentences(n, seed):
    rng = np.random.default_rng(seed)
    return [" ".join(rng.choice(WORDS, size=rng.integers(3, 9))) for _ in range(n)]


def test_conversations_split_on_silence_and_channel():
    groups = assign_conversations([
        msg("a", "2025-01-01T10:00:00Z"),
        msg("b", "2025-01-01T10:30:00Z"),
        msg("c", "2025-01-01T13:00:00Z"),
        msg("d", "2025-01-01T10:01:00Z", channel="c2"),
    ])
    assert groups["a"] == groups["b"]
    assert len({groups["a"], groups["c"], groups["d"]}) == 3


def test_plain_messages_drops_bots_links_and_empty():
    kept = plain_messages([
        msg("ok", "t"),
        msg("link", "t", content="see https://example.com"),
        msg("empty", "t", content="  "),
        msg("bot", "t", author={"id": "2", "name": "Bot", "isBot": True}),
        msg("join", "t", type="GuildMemberJoin"),
    ])
    assert [m["id"] for m in kept] == ["ok"]


@pytest.mark.parametrize("kind", ["surface", "text"])
def test_same_source_averages_half(kind):
    result = noise_range(sentences(300, 1), [str(i // 4) for i in range(300)], kind, repeats=12)
    assert result["auc"] == pytest.approx(0.5, abs=0.05)
    assert result["low"] < 0.5 < result["high"]


def test_conversations_accept_short_fractional_seconds():
    """Discord trims trailing zeros, which datetime.fromisoformat rejects on Python 3.10."""
    groups = assign_conversations([msg("a", "2025-01-01T10:00:00.61+00:00")])
    assert set(groups) == {"a"}


def test_detector_catches_obvious_habit():
    generated = [s.capitalize() + "." for s in sentences(200, 2)]
    result = detect(sentences(200, 1), generated, [str(i // 4) for i in range(200)])
    assert result["surface"]["auc"] > 0.95
    assert result["text"]["auc"] > 0.95


def test_giveaways_names_the_habit():
    real = sentences(100, 1)
    top = giveaways(real, [s + "!" * (1 + i % 2) for i, s in enumerate(real)], top=2)
    assert "exclamation_marks" in {g["feature"] for g in top}
    assert all(g["effect"] > 0 for g in top)


def test_conversations_never_span_folds():
    """Text that only identifies a conversation must not help the detector."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 5)
    group_labels = rng.permutation(np.arange(60) % 2)
    texts = [f"topic{g}x topic{g}x" for g in groups]
    result = grouped_auc(texts, group_labels[groups], groups, "text")
    assert result["auc"] < 0.75


def test_split_messages():
    assert split_messages(["a[next]b", "c[next]"], "[next]") == ["a", "b", "c"]
    assert split_messages(["a\nb"], None) == ["a\nb"]


def test_load_generated_drops_links_and_strips(tmp_path):
    path = tmp_path / "x.jsonl"
    rows = [
        {"meta": {"label": "x"}},
        {"id": "1", "conversation": "c", "real": " hi ", "generated": "yo "},
        {"id": "2", "conversation": "c", "real": "hi", "generated": "https://example.com"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    meta, kept, dropped = load_generated(path)
    assert meta["label"] == "x" and dropped == 1
    assert (kept[0]["real"], kept[0]["generated"]) == ("hi", "yo")


@pytest.mark.parametrize("min_p, expected", [(0.0, None), (0.05, 0.05)])
def test_generate_response_adds_no_second_bos(min_p, expected):
    """The chat template includes BOS, so tokenizing must not add another."""
    calls = {}

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, **kwargs):
            return "<s>" + messages[0]["content"]

        def __call__(self, text, **kwargs):
            calls["tokenize"] = kwargs
            return Batch(input_ids=torch.tensor([[1, 5]]))

        def decode(self, ids, **kwargs):
            return "prompt" + " reply" * (len(ids) - 2)

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return torch.tensor([[1, 5, 6]])

    result = generate_response(
        Model(), Tokenizer(), PreparedSample(prompt="hi"), model_config=ModelConfig(min_p=min_p)
    )
    assert result.response == "reply"
    assert calls["tokenize"]["add_special_tokens"] is False
    assert calls["generate"]["min_p"] == expected


def test_finished_ids_resumes_only_matching_settings(tmp_path):
    partial = tmp_path / "x.partial"
    meta = {"label": "x", "temperature": 1.0}
    row = {"id": "1", "conversation": "c", "real": "hi", "generated": "yo"}
    partial.write_text(json.dumps({"meta": meta}) + "\n" + json.dumps(row) + '\n{"id": "2", "conv')

    assert finished_ids(partial, {**meta, "temperature": 0.7}) == set()
    assert finished_ids(partial, meta) == {"1"}
    assert len(partial.read_text().splitlines()) == 2  # half-written row removed
    assert finished_ids(tmp_path / "missing.partial", meta) == set()


def test_habits():
    h = habits(["ok", "ok", "This is a longer reply.", "one two three four"])
    assert h["mean_words"] == pytest.approx(2.75)
    assert h["short_share"] == 0.5
    assert h["repeated_share"] == 0.5
    assert h["period_share"] == 0.25
    assert h["capital_share"] == 0.25
