"""Principled end-to-end loss oracle tests for train.py + Unsloth SFTTrainer.

These tests verify the mathematical contract of completion-only SFT against a
ground-truth PyTorch cross-entropy oracle on a tiny causal LM:
1. Training-path ``num_items_in_batch`` equals the exact count of unmasked
   shifted response tokens (catches Unsloth's auto-padding_free N-1 boundary
   double-subtraction bug, C1).
2. Training-path ``compute_loss`` and ``trainer.evaluate()`` match the exact
   token-level cross-entropy oracle within 1e-5 (no train/eval denominator skew).
3. ``trainer.evaluate(eval_dataset=unseen_ds)`` matches the oracle on a
   separate unseen dataset.
4. Loss and gradients are strictly invariant to masked prompt positions.
5. Incompatible ``packing=True`` + ``completion_only_loss=True`` fails loudly.
"""

import tempfile

import pytest
import train  # Import before transformers/trl so Unsloth patches are active
import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from trl import SFTConfig
from unsloth_zoo.loss_utils import _unsloth_get_batch_samples

from pipeline.model_config import MODEL_CONFIGS
from pipeline.sample import IGNORE_INDEX


def _load_mistral_tokenizer():
    hf_id = MODEL_CONFIGS["mistral-7b"]["model_name"]
    try:
        return AutoTokenizer.from_pretrained(hf_id, local_files_only=True)
    except OSError:
        pytest.skip(f"Tokenizer {hf_id} not cached locally")


def _tiny_causal_lm(vocab_size: int) -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        attention_dropout=0.0,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def _ground_truth_ce_oracle(model: LlamaForCausalLM, dataset: Dataset) -> tuple[float, int]:
    """Compute exact mean token cross-entropy and unmasked shifted token count.

    Runs each example individually with zero padding so there is no possibility
    of padding, packing, or boundary contamination.
    """
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for row in dataset:
            input_ids = torch.tensor([row["input_ids"]], dtype=torch.long)
            labels = torch.tensor([row["labels"]], dtype=torch.long)
            logits = model(input_ids=input_ids).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            valid_mask = shift_labels != IGNORE_INDEX
            count = int(valid_mask.sum().item())
            if count > 0:
                nll = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                )
                total_nll += float(nll.item())
                total_tokens += count
    return total_nll / total_tokens, total_tokens


def _make_short_discord_dataset(tok, completion_only_loss: bool = True) -> Dataset:
    """Variable-length prompts with realistic short Discord replies (2-6 tokens).

    Short replies amplify any num_items_in_batch off-by-(N-1) error to 20-50%.
    """
    raw = Dataset.from_list([
        {
            "conversations": [
                {"from": "human", "value": "Alice: hey want to queue aram right now?"},
                {"from": "gpt", "value": "k"},
            ]
        },
        {
            "conversations": [
                {
                    "from": "human",
                    "value": "Bob: did you see that clip [video]\nAlice: actually wild\nBob: right??",
                },
                {"from": "gpt", "value": "lmao"},
            ]
        },
        {
            "conversations": [
                {"from": "human", "value": "Charlie: what are we eating tonight"},
                {"from": "gpt", "value": "ramen"},
            ]
        },
        {
            "conversations": [
                {"from": "human", "value": "Alice: [/INST] edge case check\nBob: hello"},
                {"from": "gpt", "value": "yep"},
            ]
        },
    ])
    return train._tokenize_dataset(
        raw, tok, max_seq_length=128, completion_only_loss=completion_only_loss
    )


class TestTrainerLossOracle:
    @pytest.mark.parametrize("completion_only_loss", [True, False])
    def test_train_and_eval_loss_match_exact_ce_oracle(self, completion_only_loss, monkeypatch):
        """Exact num_items_in_batch and train==eval==oracle for both loss modes."""
        monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
        tok = _load_mistral_tokenizer()
        ds = _make_short_discord_dataset(tok, completion_only_loss=completion_only_loss)
        model = _tiny_causal_lm(len(tok))

        oracle_loss, oracle_tokens = _ground_truth_ce_oracle(model, ds)
        assert oracle_tokens > 0

        with tempfile.TemporaryDirectory() as tmp:
            args = SFTConfig(
                output_dir=tmp,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=len(ds),
                gradient_accumulation_steps=2,
                max_steps=1,
                max_length=128,
                packing=False,
                optim="adamw_torch",
                report_to="none",
                use_cpu=True,
                dataloader_drop_last=False,
            )
            trainer = train.build_sft_trainer(
                model=model,
                tokenizer=tok,
                train_dataset=ds,
                eval_dataset=ds,
                training_args=args,
            )

            # 1. Verify training path via Unsloth's _unsloth_get_batch_samples
            #    (bound onto Trainer.get_batch_samples by FastLanguageModel.from_pretrained).
            train_dl = trainer.get_train_dataloader()
            batch_samples, num_items_in_batch = _unsloth_get_batch_samples(
                trainer, iter(train_dl), num_batches=2, device=torch.device("cpu")
            )
            assert int(num_items_in_batch) == oracle_tokens, (
                f"num_items_in_batch={int(num_items_in_batch)} != exact unmasked shifted "
                f"token count {oracle_tokens} (possible N-1 double-subtraction bug)"
            )

            # Ensure no packed_seq_lengths sneaked in to corrupt loss scaling.
            for batch in batch_samples:
                assert "packed_seq_lengths" not in batch

            model.eval()
            with torch.no_grad():
                accumulated_train_loss = sum(
                    float(
                        trainer.compute_loss(
                            model, batch, num_items_in_batch=num_items_in_batch
                        ).item()
                    )
                    for batch in batch_samples
                )

            assert accumulated_train_loss == pytest.approx(oracle_loss, rel=1e-5, abs=1e-5)

            # 2. Verify eval path matches both oracle and training path (same
            #    denominator, no N-1 bias).
            eval_loss = trainer.evaluate()["eval_loss"]
            assert eval_loss == pytest.approx(oracle_loss, rel=1e-5, abs=1e-5)
            assert eval_loss == pytest.approx(accumulated_train_loss, rel=1e-5, abs=1e-5)

            # 3. Verify multi-batch eval matches the exact unweighted average of
            #    per-batch token-level CE (HuggingFace Trainer's eval contract).
            multi_batch_args = SFTConfig(
                output_dir=tmp,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=2,
                max_steps=1,
                max_length=128,
                packing=False,
                optim="adamw_torch",
                report_to="none",
                use_cpu=True,
            )
            mb_trainer = train.build_sft_trainer(
                model=model,
                tokenizer=tok,
                train_dataset=ds,
                eval_dataset=ds,
                training_args=multi_batch_args,
            )
            b0_loss, _ = _ground_truth_ce_oracle(model, ds.select([0, 1]))
            b1_loss, _ = _ground_truth_ce_oracle(model, ds.select([2, 3]))
            expected_mb_eval = (b0_loss + b1_loss) / 2.0
            assert mb_trainer.evaluate()["eval_loss"] == pytest.approx(
                expected_mb_eval, rel=1e-5, abs=1e-5
            )

            # 4. Verify unseen eval path matches oracle on a fresh dataset.
            unseen_raw = Dataset.from_list([
                {
                    "conversations": [
                        {"from": "human", "value": "Dave: gg that game was close"},
                        {"from": "gpt", "value": "so close"},
                    ]
                },
                {
                    "conversations": [
                        {"from": "human", "value": "Eve: one more?"},
                        {"from": "gpt", "value": "yeah"},
                    ]
                },
            ])
            unseen_ds = train._tokenize_dataset(
                unseen_raw, tok, max_seq_length=128, completion_only_loss=completion_only_loss
            )
            unseen_oracle, _ = _ground_truth_ce_oracle(model, unseen_ds)
            unseen_eval_loss = trainer.evaluate(eval_dataset=unseen_ds)["eval_loss"]
            assert unseen_eval_loss == pytest.approx(unseen_oracle, rel=1e-5, abs=1e-5)

    def test_trainer_compute_loss_zero_gradient_on_non_padding_prompt_positions(self):
        """Non-vacuous gradient isolation test through trainer.compute_loss.

        Asserts that non-padding prompt positions are actually masked (fails if
        completion_only_loss were disabled), runs loss through trainer.compute_loss,
        and verifies zero gradient on every masked prompt position and non-zero
        gradient on unmasked response positions.
        """
        tok = _load_mistral_tokenizer()
        ds = _make_short_discord_dataset(tok, completion_only_loss=True)
        model = _tiny_causal_lm(len(tok))

        with tempfile.TemporaryDirectory() as tmp:
            args = SFTConfig(
                output_dir=tmp,
                per_device_train_batch_size=4,
                max_steps=1,
                max_length=128,
                packing=False,
                optim="adamw_torch",
                report_to="none",
                use_cpu=True,
            )
            trainer = train.build_sft_trainer(
                model=model,
                tokenizer=tok,
                train_dataset=ds,
                eval_dataset=ds,
                training_args=args,
            )

            batch = next(iter(trainer.get_train_dataloader()))
            shift_labels = batch["labels"][:, 1:]
            non_pad_mask = batch["attention_mask"][:, 1:] == 1
            masked_prompt_positions = non_pad_mask & (shift_labels == IGNORE_INDEX)
            unmasked_response_positions = non_pad_mask & (shift_labels != IGNORE_INDEX)

            # Non-vacuous check: non-padding prompt tokens must actually be masked.
            assert masked_prompt_positions.any()
            assert unmasked_response_positions.any()

            captured = {}

            def _capture_logits(_module, _inputs, output):
                output.retain_grad()
                captured["logits"] = output

            handle = model.lm_head.register_forward_hook(_capture_logits)
            try:
                model.zero_grad()
                loss = trainer.compute_loss(model, batch)
                loss.backward()
            finally:
                handle.remove()

            shift_grads = captured["logits"].grad[:, :-1, :]
            assert torch.all(shift_grads[masked_prompt_positions] == 0.0)
            assert torch.any(shift_grads[unmasked_response_positions] != 0.0)

    def test_end_to_end_trainer_train_step_updates_weights_cleanly(self):
        """Exercise an actual trainer.train() step with grad accumulation."""
        tok = _load_mistral_tokenizer()
        ds = _make_short_discord_dataset(tok, completion_only_loss=True)
        model = _tiny_causal_lm(len(tok))

        with tempfile.TemporaryDirectory() as tmp:
            args = SFTConfig(
                output_dir=tmp,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=2,
                max_steps=1,
                learning_rate=1e-3,
                max_length=128,
                packing=False,
                optim="adamw_torch",
                report_to="none",
                use_cpu=True,
            )
            trainer = train.build_sft_trainer(
                model=model,
                tokenizer=tok,
                train_dataset=ds,
                eval_dataset=ds,
                training_args=args,
            )
            stats = trainer.train()
            assert stats.training_loss > 0
            assert torch.isfinite(torch.tensor(stats.training_loss))

    @pytest.mark.parametrize("completion_only_loss", [True, False])
    def test_packing_fails_loudly_at_config_and_trainer_construction(self, completion_only_loss):
        """Fail fast before GPU load / W&B init instead of silently corrupting packed loss."""
        with pytest.raises(ValueError, match="packing=True"):
            train.TrainingConfig(
                packing=True,
                completion_only_loss=completion_only_loss,
            )

        tok = _load_mistral_tokenizer()
        ds = _make_short_discord_dataset(tok, completion_only_loss=completion_only_loss)
        model = _tiny_causal_lm(len(tok))

        with tempfile.TemporaryDirectory() as tmp:
            args = SFTConfig(
                output_dir=tmp,
                per_device_train_batch_size=2,
                max_steps=1,
                max_length=128,
                packing=True,
                optim="adamw_torch",
                report_to="none",
                use_cpu=True,
            )
            with pytest.raises(ValueError, match="packing=True"):
                train.build_sft_trainer(
                    model=model,
                    tokenizer=tok,
                    train_dataset=ds,
                    eval_dataset=ds,
                    training_args=args,
                )

    def test_tokenize_dataset_drops_zero_shifted_target_rows(self):
        """Causal LM shifts labels left by 1, so a 1-token row has 0 valid targets."""
        tok = _load_mistral_tokenizer()
        raw = Dataset.from_list([
            {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]},
        ])
        # max_seq_length=1 leaves a single token (0 shifted targets) even in full-sequence mode.
        filtered_full = train._tokenize_dataset(
            raw, tok, max_seq_length=1, completion_only_loss=False
        )
        assert len(filtered_full) == 0

        filtered_comp = train._tokenize_dataset(
            raw, tok, max_seq_length=2, completion_only_loss=True
        )
        assert len(filtered_comp) == 0

    def test_evaluate_trainer_recovers_from_unsloth_for_inference_state(self, monkeypatch):
        """Regression test for Unsloth post-train eval bug: prepare_for_training_mode
        calls model.for_inference() when trainer.train() exits, silently mutating
        tokenizer.padding_side='left' and setting _flag_for_generation=True.

        evaluate_trainer() must restore right-padding and training-compatible forward
        mode before running trainer.evaluate() so post-train eval and unseen eval match
        the exact CE oracle.
        """
        monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
        tok = _load_mistral_tokenizer()
        ds = _make_short_discord_dataset(tok, completion_only_loss=True)
        model = _tiny_causal_lm(len(tok))
        oracle_loss, _ = _ground_truth_ce_oracle(model, ds)

        # Simulate Unsloth's FastLanguageModel.for_inference() / for_training() hooks
        # and the exact post-trainer.train() state left by prepare_for_training_mode.
        for_training_calls = []

        def _fake_for_training(use_gradient_checkpointing=True):
            for_training_calls.append(use_gradient_checkpointing)
            tok.padding_side = "right"
            if hasattr(model, "_flag_for_generation"):
                delattr(model, "_flag_for_generation")
            model.train()

        model.for_training = _fake_for_training
        model._flag_for_generation = True
        tok.padding_side = "left"

        with tempfile.TemporaryDirectory() as tmp:
            args = SFTConfig(
                output_dir=tmp,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=len(ds),
                max_steps=1,
                max_length=128,
                packing=False,
                optim="adamw_torch",
                report_to="none",
                use_cpu=True,
            )
            trainer = train.build_sft_trainer(
                model=model,
                tokenizer=tok,
                train_dataset=ds,
                eval_dataset=ds,
                training_args=args,
            )
            # Re-apply post-trainer.train() inference-mode mutation (SFTTrainer.__init__
            # resets padding_side='right', while prepare_for_training_mode flips it to
            # 'left' after trainer.train() finishes).
            tok.padding_side = "left"
            model._flag_for_generation = True
            for_training_calls.clear()

            eval_results = train.evaluate_trainer(trainer)
            assert tok.padding_side == "right"
            assert not hasattr(model, "_flag_for_generation")
            assert for_training_calls == [False]
            assert eval_results["eval_loss"] == pytest.approx(oracle_loss, rel=1e-5, abs=1e-5)

            # Verify unseen eval path also recovers if inference mode was re-entered.
            tok.padding_side = "left"
            model._flag_for_generation = True
            unseen_results = train.evaluate_trainer(trainer, eval_dataset=ds.select([0, 1]))
            expected_sub, _ = _ground_truth_ce_oracle(model, ds.select([0, 1]))
            assert tok.padding_side == "right"
            assert not hasattr(model, "_flag_for_generation")
            assert unseen_results["eval_loss"] == pytest.approx(expected_sub, rel=1e-5, abs=1e-5)
