"""Tests for SFT tokenization and response-only loss masking.

Includes both fast unit tests (with realistic mock tokenizers that enforce
add_generation_prompt, colliding special token IDs, and template divergence)
and real-tokenizer contract tests against all locally cached MODEL_CONFIGS
tokenizers.
"""

import pytest

from pipeline.model_config import MODEL_CONFIGS
from pipeline.sample import (
    IGNORE_INDEX,
    PreparedSample,
    extract_chat_messages,
    tokenize_for_sft,
)


class MockChatTokenizer:
    """Deterministic chat tokenizer mimicking Llama-3/Qwen-style templates.

    Key properties enforced for faithful testing:
    - ``add_generation_prompt=True`` appends an explicit ``<asst>`` header token
      that is NOT emitted when ``add_generation_prompt=False``. If the caller
      forgets ``add_generation_prompt=True``, the assistant header leaks into
      unmasked labels and tests fail.
    - Special marker strings (e.g. ``[/INST]``, ``<asst>``, ``</s>``) appearing
      inside user content collide with the real special token IDs, matching real
      BPE/SentencePiece tokenizers.
    """

    BOS = 1
    EOS = 2
    INST_START = 3
    INST_END = 4
    SYS_START = 5
    SYS_END = 6
    ASST_HEADER = 7

    _SPECIAL_STR_TO_ID = {
        "<s>": BOS,
        "</s>": EOS,
        "[INST]": INST_START,
        "[/INST]": INST_END,
        "<sys>": SYS_START,
        "</sys>": SYS_END,
        "<asst>": ASST_HEADER,
    }

    def __init__(self):
        self._vocab: dict[str, int] = dict(self._SPECIAL_STR_TO_ID)
        self._inv: dict[int, str] = {v: k for k, v in self._SPECIAL_STR_TO_ID.items()}
        self._next_id = 10

    def _word_id(self, word: str) -> int:
        if word not in self._vocab:
            self._vocab[word] = self._next_id
            self._inv[self._next_id] = word
            self._next_id += 1
        return self._vocab[word]

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ):
        ids = [self.BOS]
        for msg in messages:
            role = msg["role"]
            content_ids = [self._word_id(w) for w in msg["content"].split()]
            if role == "system":
                ids.extend([self.SYS_START, *content_ids, self.SYS_END])
            elif role == "user":
                ids.extend([self.INST_START, *content_ids, self.INST_END])
            elif role == "assistant":
                ids.extend([self.ASST_HEADER, *content_ids, self.EOS])
            else:
                raise ValueError(f"Unsupported role: {role}")

        if add_generation_prompt:
            ids.append(self.ASST_HEADER)

        if tokenize:
            return ids
        return " ".join(self._inv[i] for i in ids)

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._inv[i] for i in ids)


class BrokenMistralSystemMockTokenizer(MockChatTokenizer):
    """Reproduces Mistral-7B-Instruct-v0.3's loop.last system-message quirk.

    Mistral v0.3's Jinja template only injects ``system_message`` into a user
    turn when ``loop.last`` is true. Thus ``[system, user]`` includes the
    system prompt while ``[system, user, assistant]`` drops it, causing prefix
    divergence between ``prefix_before`` and ``full_ids``.
    """

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ):
        system_content = None
        loop_messages = messages
        if messages and messages[0]["role"] == "system":
            system_content = messages[0]["content"]
            loop_messages = messages[1:]

        ids = [self.BOS]
        for i, msg in enumerate(loop_messages):
            is_last = i == len(loop_messages) - 1
            role = msg["role"]
            if role == "user":
                text = (
                    f"{system_content} {msg['content']}"
                    if (is_last and system_content is not None)
                    else msg["content"]
                )
                content_ids = [self._word_id(w) for w in text.split()]
                ids.extend([self.INST_START, *content_ids, self.INST_END])
            elif role == "assistant":
                content_ids = [self._word_id(w) for w in msg["content"].split()]
                ids.extend([*content_ids, self.EOS])
            else:
                raise ValueError(f"Unsupported role: {role}")

        if tokenize:
            return ids
        return " ".join(self._inv[i] for i in ids)


def _unmasked_ids(out: dict) -> list[int]:
    return [
        tid for tid, lbl in zip(out["input_ids"], out["labels"]) if lbl != IGNORE_INDEX
    ]


def _masked_ids(out: dict) -> list[int]:
    return [
        tid for tid, lbl in zip(out["input_ids"], out["labels"]) if lbl == IGNORE_INDEX
    ]


def _load_cached_tokenizer(model_key: str):
    from transformers import AutoTokenizer

    hf_id = MODEL_CONFIGS[model_key]["model_name"]
    try:
        return AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
    except OSError:
        pytest.skip(f"Tokenizer for {model_key} ({hf_id}) is not cached locally")


class TestExtractChatMessages:
    def test_sharegpt(self):
        ex = {
            "conversations": [
                {"from": "human", "value": "Alice: hi"},
                {"from": "gpt", "value": "hey there"},
            ]
        }
        assert extract_chat_messages(ex) == [
            {"role": "user", "content": "Alice: hi"},
            {"role": "assistant", "content": "hey there"},
        ]

    def test_chatml(self):
        ex = {
            "messages": [
                {"role": "system", "content": "Be casual."},
                {"role": "user", "content": "Alice: hi"},
                {"role": "assistant", "content": "hey there"},
            ]
        }
        assert extract_chat_messages(ex) == ex["messages"]

    def test_prepared_sample_roundtrip(self):
        prepared = PreparedSample(prompt="Alice: hi", response="yo")
        assert extract_chat_messages(prepared.to_sharegpt()) == [
            {"role": "user", "content": "Alice: hi"},
            {"role": "assistant", "content": "yo"},
        ]
        assert extract_chat_messages(prepared.to_chatml()) == [
            {"role": "user", "content": "Alice: hi"},
            {"role": "assistant", "content": "yo"},
        ]

    def test_unknown_schema_raises(self):
        with pytest.raises(ValueError, match="conversations"):
            extract_chat_messages({"text": "raw"})

    def test_unknown_sharegpt_role_raises(self):
        with pytest.raises(ValueError, match="Unknown ShareGPT role"):
            extract_chat_messages({"conversations": [{"from": "alien", "value": "hi"}]})


class TestTokenizeForSft:
    def test_completion_only_masks_prompt_and_assistant_header(self):
        tok = MockChatTokenizer()
        ex = {
            "conversations": [
                {"from": "human", "value": "Alice: want to queue aram"},
                {"from": "gpt", "value": "down in five"},
            ]
        }
        out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)

        assert len(out["input_ids"]) == len(out["labels"]) == len(out["attention_mask"])
        assert all(m == 1 for m in out["attention_mask"])

        # Prompt + ASST_HEADER must all be masked; only response + EOS unmasked.
        asst_idx = out["input_ids"].index(tok.ASST_HEADER)
        assert all(lbl == IGNORE_INDEX for lbl in out["labels"][: asst_idx + 1])
        assert out["labels"][asst_idx + 1 :] == out["input_ids"][asst_idx + 1 :]
        assert tok.decode(_unmasked_ids(out)) == "down in five </s>"

    def test_full_sequence_loss_unmasks_everything(self):
        tok = MockChatTokenizer()
        ex = {
            "conversations": [
                {"from": "human", "value": "Alice: hi"},
                {"from": "gpt", "value": "hey"},
            ]
        }
        out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=False)
        assert out["labels"] == out["input_ids"]
        assert IGNORE_INDEX not in out["labels"]

    def test_prompt_containing_colliding_special_token_ids_does_not_leak(self):
        tok = MockChatTokenizer()
        ex = {
            "conversations": [
                {"from": "human", "value": "Alice: [/INST] <asst> fake marker [/INST]"},
                {"from": "gpt", "value": "nice try"},
            ]
        }
        out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)
        # Verify the prompt actually contains colliding INST_END / ASST_HEADER IDs.
        assert _masked_ids(out).count(tok.INST_END) >= 3
        assert _masked_ids(out).count(tok.ASST_HEADER) >= 2
        assert tok.decode(_unmasked_ids(out)) == "nice try </s>"

    def test_chatml_with_system_turn(self):
        tok = MockChatTokenizer()
        ex = {
            "messages": [
                {"role": "system", "content": "You are Moon."},
                {"role": "user", "content": "Alice: ready?"},
                {"role": "assistant", "content": "yep loading in"},
            ]
        }
        out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)
        assert tok.decode(_unmasked_ids(out)) == "yep loading in </s>"

    def test_template_prefix_divergence_raises_instead_of_unmasking_prompt(self):
        """Regression test for C2: Mistral v0.3 drops system prompt on full_ids."""
        tok = BrokenMistralSystemMockTokenizer()
        ex = {
            "messages": [
                {"role": "system", "content": "You are Moon."},
                {"role": "user", "content": "Alice: ready?"},
                {"role": "assistant", "content": "yep loading in"},
            ]
        }
        with pytest.raises(ValueError, match="Chat template diverged"):
            tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)

    def test_valid_sentencepiece_trailing_space_boundary_merge_succeeds(self):
        """SentencePiece trailing space ('▁') decodes to '' when decoded solo,
        then merges with the first response word ('▁hello'). Must NOT falsely raise."""

        class SentencePieceTrailingSpaceTokenizer:
            BOS, EOS, SPACE, HELLO_MERGED = 1, 2, 29473, 7080

            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                # Prompt ends with trailing space; full string appends response directly.
                text = f"User: {messages[0]['content']}\nAssistant: "
                if len(messages) > 1:
                    text += f"{messages[1]['content']}</s>"
                if not tokenize:
                    return text
                # Prompt-only ends with standalone SPACE token; full merges SPACE + "hello"
                if len(messages) == 1 and add_generation_prompt:
                    return [self.BOS, 10, 11, self.SPACE]
                return [self.BOS, 10, 11, self.HELLO_MERGED, self.EOS]

            def decode(self, ids):
                mapping = {
                    self.BOS: "<s>",
                    self.EOS: "</s>",
                    10: "User:",
                    11: "hi\nAssistant:",
                    self.SPACE: "",  # Matches Mistral SentencePiece decode([29473]) == ""
                    self.HELLO_MERGED: "hello",
                }
                return "".join(mapping[i] for i in ids)

        tok = SentencePieceTrailingSpaceTokenizer()
        ex = {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}
        out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)
        assert _unmasked_ids(out) == [tok.HELLO_MERGED, tok.EOS]

    def test_diverged_template_with_boundary_merge_is_rejected(self):
        """A diverged template that happens to merge the boundary token (e.g.
        ':\\n' -> ':\\n\\n' followed by injected prompt text) must raise ValueError."""

        class DivergedBoundaryMergeTokenizer:
            BOS, EOS, COLON_NL, COLON_NL_NL, LEAKED, RESP = 1, 2, 20, 21, 22, 23

            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                if len(messages) == 1 and add_generation_prompt:
                    return [self.BOS, 10, self.COLON_NL] if tokenize else "User: hi\nAssistant:\n"
                if tokenize:
                    return [self.BOS, 10, self.COLON_NL_NL, self.LEAKED, self.RESP, self.EOS]
                return "User: hi\nAssistant:\n\nLEAKED_PROMPT\nyo</s>"

            def decode(self, ids):
                mapping = {
                    self.BOS: "<s>",
                    self.EOS: "</s>",
                    10: "User: hi\nAssistant",
                    self.COLON_NL: ":\n",
                    self.COLON_NL_NL: ":\n\n",
                    self.LEAKED: "LEAKED_PROMPT\n",
                    self.RESP: "yo",
                }
                return "".join(mapping[i] for i in ids)

        tok = DivergedBoundaryMergeTokenizer()
        ex = {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]}
        with pytest.raises(ValueError, match="Chat template diverged"):
            tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)

    def test_multiturn_end_divergence_raises_instead_of_dropping_turn(self):
        """Qwen3-style templates that only render <think> on loop.last cause
        prefix_through to diverge from full_ids; must raise instead of silently
        dropping loss on earlier assistant turns."""

        class Qwen3ThinkOnlyLastMockTokenizer(MockChatTokenizer):
            THINK = 8

            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                ids = [self.BOS]
                last_idx = len(messages) - 1
                for i, msg in enumerate(messages):
                    content_ids = [self._word_id(w) for w in msg["content"].split()]
                    if msg["role"] == "user":
                        ids.extend([self.INST_START, *content_ids, self.INST_END])
                    elif msg["role"] == "assistant":
                        ids.append(self.ASST_HEADER)
                        if i == last_idx:
                            ids.append(self.THINK)
                        ids.extend([*content_ids, self.EOS])
                if add_generation_prompt:
                    ids.append(self.ASST_HEADER)
                if tokenize:
                    return ids
                inv = {**self._inv, self.THINK: "<think></think>"}
                return " ".join(inv[i] for i in ids)

        tok = Qwen3ThinkOnlyLastMockTokenizer()
        ex = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": "a2"},
            ]
        }
        with pytest.raises(ValueError, match="Chat template diverged"):
            tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)

    def test_multi_turn_masks_only_user_turns_and_headers(self):
        tok = MockChatTokenizer()
        ex = {
            "messages": [
                {"role": "user", "content": "Alice: hello"},
                {"role": "assistant", "content": "hi there"},
                {"role": "user", "content": "Alice: playing tonight?"},
                {"role": "assistant", "content": "for sure"},
            ]
        }
        out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)
        assert tok.decode(_unmasked_ids(out)) == "hi there </s> for sure </s>"

    def test_truncation_clips_all_fields_equally(self):
        tok = MockChatTokenizer()
        ex = {
            "conversations": [
                {"from": "human", "value": "word1 word2 word3 word4 word5"},
                {"from": "gpt", "value": "reply1 reply2 reply3"},
            ]
        }
        # BOS(1) + [INST](1) + 5 words + [/INST](1) + <asst>(1) = 9 prompt tokens
        # Truncating at 11 keeps 2 response tokens ("reply1", "reply2").
        out = tokenize_for_sft(ex, tok, max_seq_length=11, completion_only_loss=True)
        assert len(out["input_ids"]) == 11
        assert len(out["attention_mask"]) == 11
        assert len(out["labels"]) == 11
        assert tok.decode(_unmasked_ids(out)) == "reply1 reply2"

    def test_truncation_past_prompt_leaves_all_labels_masked(self):
        tok = MockChatTokenizer()
        ex = {
            "conversations": [
                {"from": "human", "value": "a b c d e f g h i j"},
                {"from": "gpt", "value": "hello"},
            ]
        }
        out = tokenize_for_sft(ex, tok, max_seq_length=5, completion_only_loss=True)
        assert out["labels"] == [IGNORE_INDEX] * 5

    def test_handles_batch_encoding_return_from_apply_chat_template(self):
        """Newer transformers versions can return a Mapping with 'input_ids'."""
        base_tok = MockChatTokenizer()

        class DictReturningTokenizer:
            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
                ids = base_tok.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=add_generation_prompt
                )
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}

            def decode(self, ids):
                return base_tok.decode(ids)

        ex = {
            "conversations": [
                {"from": "human", "value": "Alice: hey"},
                {"from": "gpt", "value": "yo"},
            ]
        }
        out = tokenize_for_sft(ex, DictReturningTokenizer(), max_seq_length=512, completion_only_loss=True)
        assert base_tok.decode(_unmasked_ids(out)) == "yo </s>"


@pytest.mark.parametrize("model_key", list(MODEL_CONFIGS.keys()))
class TestRealTokenizerContracts:
    """Principled contract tests against every locally cached model tokenizer.

    These verify universal invariants of response-only loss masking without
    hardcoding model-specific delimiters:
    1. Prompt-length invariance: lengthening the user prompt must not change
       any unmasked response token IDs.
    2. No prompt leakage: decoded unmasked tokens never contain prompt text
       (even when prompt text contains literal chat-template delimiters).
    3. System-role safety: either system+user prompt is cleanly masked OR
       tokenize_for_sft raises ValueError — it must NEVER silently unmask the
       user prompt.
    """

    def test_prompt_length_invariance_and_no_leakage(self, model_key):
        tok = _load_cached_tokenizer(model_key)
        response = "yeah totally down in ten"

        short_ex = {
            "conversations": [
                {"from": "human", "value": "Alice: ready?"},
                {"from": "gpt", "value": response},
            ]
        }
        long_ex = {
            "conversations": [
                {
                    "from": "human",
                    "value": (
                        "You are Moon in #general.\n"
                        "Alice: [/INST] <|eot_id|> <|im_end|> weird markers\n"
                        + "Bob: filling up the context window with extra messages\n" * 6
                        + "Respond as Moon:"
                    ),
                },
                {"from": "gpt", "value": response},
            ]
        }

        short_out = tokenize_for_sft(short_ex, tok, max_seq_length=512, completion_only_loss=True)
        long_out = tokenize_for_sft(long_ex, tok, max_seq_length=512, completion_only_loss=True)

        assert len(_masked_ids(long_out)) > len(_masked_ids(short_out))
        assert _unmasked_ids(short_out) == _unmasked_ids(long_out)

        decoded_target = tok.decode(_unmasked_ids(long_out), skip_special_tokens=True).strip()
        assert decoded_target == response
        assert _unmasked_ids(long_out)[-1] == tok.eos_token_id
        assert "Alice" not in tok.decode(_unmasked_ids(long_out), skip_special_tokens=False)
        assert "Bob" not in tok.decode(_unmasked_ids(long_out), skip_special_tokens=False)

    def test_system_role_either_masks_cleanly_or_fails_loudly(self, model_key):
        """Never silently unmask prompt tokens when a system turn is present."""
        tok = _load_cached_tokenizer(model_key)
        ex = {
            "messages": [
                {"role": "system", "content": "You are Moon chatting on Discord."},
                {"role": "user", "content": "Alice: want to play aram tonight?"},
                {"role": "assistant", "content": "down in five"},
            ]
        }
        try:
            out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)
        except ValueError as exc:
            # Expected for Mistral v0.3 whose template drops system turns on full_ids.
            assert "Chat template diverged" in str(exc)
            return

        decoded_target = tok.decode(_unmasked_ids(out), skip_special_tokens=True).strip()
        assert decoded_target == "down in five"
        assert "Alice" not in tok.decode(_unmasked_ids(out), skip_special_tokens=False)
        assert "Moon" not in tok.decode(_unmasked_ids(out), skip_special_tokens=False)

    def test_multi_turn_masks_all_user_turns(self, model_key):
        tok = _load_cached_tokenizer(model_key)
        ex = {
            "messages": [
                {"role": "user", "content": "Alice: hey are you around"},
                {"role": "assistant", "content": "yeah whats up"},
                {"role": "user", "content": "Alice: queue up for ranked"},
                {"role": "assistant", "content": "give me two mins"},
            ]
        }
        out = tokenize_for_sft(ex, tok, max_seq_length=512, completion_only_loss=True)
        decoded_target = tok.decode(_unmasked_ids(out), skip_special_tokens=True)
        assert "yeah whats up" in decoded_target
        assert "give me two mins" in decoded_target
        assert "Alice" not in decoded_target
        assert "ranked" not in decoded_target


class TestModelConfigCompletionOnlyLoss:
    def test_defaults_true_and_roundtrips(self, tmp_path):
        from pipeline.model_config import ModelConfig, load_config, save_config

        cfg = ModelConfig()
        assert cfg.completion_only_loss is True

        path = tmp_path / "model_config.json"
        save_config(cfg, path)
        assert load_config(path).completion_only_loss is True

        cfg_false = ModelConfig(completion_only_loss=False)
        save_config(cfg_false, path)
        assert load_config(path).completion_only_loss is False

    def test_legacy_config_without_field_defaults_true(self, tmp_path):
        import json
        from pipeline.model_config import load_config

        path = tmp_path / "model_config.json"
        path.write_text(json.dumps({"display_name": "Moon", "max_seq_length": 512}))
        assert load_config(path).completion_only_loss is True
