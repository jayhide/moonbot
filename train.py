#!/usr/bin/env python3
"""Fine-tune Mistral 7B using Unsloth QLoRA on Discord training data."""

import unsloth  # noqa: F401  # Must be imported before transformers
import argparse
import gc
import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import torch
from transformers import TrainerCallback

from pipeline.model_config import CONFIG_FILENAME, MODEL_CONFIGS, load_config, save_config
from pipeline.sample import IGNORE_INDEX, extract_chat_messages, tokenize_for_sft


@dataclass
class TrainingConfig:
    """Configuration for a training run."""
    model: str = "mistral-7b"
    data: Path = field(default_factory=lambda: Path("output/train.jsonl"))
    output_dir: Path = field(default_factory=lambda: Path("output/model"))
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    epochs: int = 2
    batch_size: int = 4
    grad_accum: int = 4
    lr: float = 2e-4
    warmup_ratio: float = 0.03
    packing: bool = False
    # Model config overrides — None means use model_config.json defaults
    completion_only_loss: Optional[bool] = None
    early_stopping_patience: Optional[int] = None
    eval_split: Optional[float] = None
    eval_steps: Optional[int] = None
    merge: bool = False
    export_gguf: bool = False
    gguf_quant: str = "q4_k_m"
    # WARNING: Training data contains private Discord messages and must NEVER leave
    # this local environment. W&B only logs metrics/hyperparams, not training data.
    # Do not enable W&B dataset artifact logging or any feature that uploads data.
    wandb: bool = False
    wandb_project: str = "moonbot"
    show_sample: bool = True
    resume_checkpoint: Optional[Path] = None
    unseen_eval_dir: Optional[str] = None  # Path to unseen exports dir

    def __post_init__(self):
        if self.packing:
            raise ValueError(
                "packing=True is currently disabled under Unsloth 2026.1 + TRL 0.24 "
                "(Unsloth's packed token counter double-subtracts sequence boundaries "
                "already masked by TRL, skewing loss/gradients, and unseen eval lacks "
                "packed sequence metadata). Use packing=False."
            )


@dataclass
class TrainingResult:
    """Result of a training run."""
    success: bool
    final_loss: Optional[float] = None
    training_samples: int = 0
    base_model: str = ""
    model_type: str = ""
    adapter_path: Optional[Path] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    stopped_early: bool = False
    epochs_completed: Optional[float] = None
    tail_loss: Optional[float] = None
    eval_loss: Optional[float] = None
    eval_samples: int = 0
    perplexity: Optional[float] = None
    best_eval_loss: Optional[float] = None
    overfitting_gap: Optional[float] = None
    duration_seconds: Optional[float] = None
    peak_gpu_memory_gb: Optional[float] = None
    unseen_eval_loss: Optional[float] = None
    unseen_perplexity: Optional[float] = None
    unseen_eval_samples: int = 0
    error: Optional[str] = None


class GPUMonitorCallback(TrainerCallback):
    """TrainerCallback that logs GPU memory usage at each logging step."""

    def __init__(self):
        self.peak_gpu_memory_gb: Optional[float] = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not torch.cuda.is_available():
            return
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        pct = allocated / total * 100
        print(f"  [GPU] {allocated:.1f} / {total:.1f} GB allocated ({pct:.0f}%) | {reserved:.1f} GB reserved")

    def on_train_end(self, args, state, control, **kwargs):
        if not torch.cuda.is_available():
            return
        peak_alloc = torch.cuda.max_memory_allocated(0) / 1e9
        peak_reserved = torch.cuda.max_memory_reserved(0) / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        pct = peak_alloc / total * 100
        self.peak_gpu_memory_gb = round(peak_alloc, 2)
        print(f"\n  [GPU Peak] {peak_alloc:.1f} / {total:.1f} GB allocated ({pct:.0f}%) | {peak_reserved:.1f} GB reserved")


def format_sharegpt_to_prompt(example: dict, tokenizer) -> str:
    """Convert ShareGPT or ChatML format to model's chat template string.

    The JSONL only has human/gpt (or user/assistant) turns — the system instruction
    is already embedded in the user message by format_prompt().
    """
    messages = extract_chat_messages(example)

    # Apply chat template
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )


def _tokenize_dataset(dataset, tokenizer, max_seq_length: int, completion_only_loss: bool = True):
    """Tokenize a raw ShareGPT/ChatML HF dataset with optional response-only label masking.

    Filters out any rows whose labels are entirely IGNORE_INDEX (-100) after
    truncation to prevent NaN cross-entropy loss.
    """
    def tokenize_fn(example):
        return tokenize_for_sft(
            example,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            completion_only_loss=completion_only_loss,
        )

    tokenized = dataset.map(tokenize_fn, remove_columns=dataset.column_names)

    # Causal LM cross-entropy shifts labels left by 1 (labels[..., 1:]), so
    # drop any row with zero valid shifted target tokens to prevent NaN loss.
    pre_count = len(tokenized)
    tokenized = tokenized.filter(
        lambda ex: len(ex["labels"]) > 1
        and any(lbl != IGNORE_INDEX for lbl in ex["labels"][1:])
    )
    dropped = pre_count - len(tokenized)
    if dropped > 0:
        print(f"  Warning: Dropped {dropped} sample(s) with zero valid target tokens")

    return tokenized


def _print_loss_mask_stats(dataset, completion_only_loss: bool) -> None:
    """Print summary of masked vs. unmasked tokens in a tokenized dataset."""
    if len(dataset) == 0:
        return
    total_tokens = 0
    unmasked_tokens = 0
    for row in dataset:
        labels = row["labels"]
        total_tokens += len(labels)
        unmasked_tokens += sum(1 for lbl in labels if lbl != IGNORE_INDEX)
    avg_total = total_tokens / len(dataset)
    avg_unmasked = unmasked_tokens / len(dataset)
    pct = (unmasked_tokens / total_tokens * 100) if total_tokens else 0.0
    mode = "completion-only" if completion_only_loss else "full-sequence"
    print(
        f"Loss mode: {mode} "
        f"(avg {avg_unmasked:.1f} / {avg_total:.1f} tokens trained per sample, {pct:.1f}%)"
    )


def _print_tokenized_sample(sample: dict, tokenizer) -> None:
    """Display masked prompt vs. unmasked target response for a tokenized sample."""
    input_ids = sample["input_ids"]
    labels = sample["labels"]
    masked_ids = [tid for tid, lbl in zip(input_ids, labels) if lbl == IGNORE_INDEX]
    unmasked_ids = [tid for tid, lbl in zip(input_ids, labels) if lbl != IGNORE_INDEX]
    target_label = "trained response tokens" if masked_ids else "trained tokens"
    print(
        f"\nSample training example "
        f"({len(masked_ids)} masked prompt tokens, {len(unmasked_ids)} {target_label}):"
    )
    print("-" * 50)
    if masked_ids:
        print("[MASKED PROMPT (loss ignored)]")
        print(tokenizer.decode(masked_ids, skip_special_tokens=False))
        print("-" * 50)
    print("[TRAINED TARGET (loss computed)]")
    print(tokenizer.decode(unmasked_ids, skip_special_tokens=False))
    print("-" * 50)


def load_training_data(data_path: Path, tokenizer, model_config, completion_only_loss: bool = True):
    """Load, tokenize, and split training data.

    Always holds out a validation set based on model_config.eval_split.
    When completion_only_loss is True, prompt tokens are masked with -100 so
    both training and evaluation loss reflect response tokens only.

    Returns:
        (train_dataset, eval_dataset)
    """
    from datasets import load_dataset

    print(f"Loading training data from {data_path}...")

    # Load JSONL dataset
    dataset = load_dataset("json", data_files=str(data_path), split="train")
    print(f"Loaded {len(dataset)} samples")

    dataset = _tokenize_dataset(
        dataset,
        tokenizer=tokenizer,
        max_seq_length=model_config.max_seq_length,
        completion_only_loss=completion_only_loss,
    )
    if len(dataset) == 0:
        raise ValueError("No valid training samples remained after tokenization and filtering.")
    _print_loss_mask_stats(dataset, completion_only_loss)

    # Always hold out a validation set
    split = dataset.train_test_split(test_size=model_config.eval_split, seed=42)
    dataset, eval_dataset = split["train"], split["test"]
    print(f"Split: {len(dataset)} train, {len(eval_dataset)} eval")

    return dataset, eval_dataset


def find_latest_checkpoint(checkpoints_dir: Path) -> Optional[Path]:
    """Return the checkpoint with the highest step number, or None."""
    if not checkpoints_dir.exists():
        return None
    candidates = [
        d for d in checkpoints_dir.iterdir()
        if d.is_dir() and d.name.startswith("checkpoint-")
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda d: int(d.name.split("-")[-1]))
    return candidates[-1]


def run_unseen_eval(
    unseen_dir: str,
    model_config,
    tokenizer,
    trainer,
    output_dir: Path,
    completion_only_loss: bool = True,
) -> dict:
    """Run evaluation on unseen Discord exports using the already-trained model.

    Extracts samples from unseen exports, converts them using the same model config,
    and evaluates with the trainer. No model reload needed.

    Returns:
        Dict with unseen_eval_loss, unseen_perplexity, unseen_eval_samples.
    """
    from datasets import load_dataset

    from extract_training_data import load_exports, extract_samples
    from convert_to_training_format import convert_training_data, build_name_map
    from pipeline import config as pipeline_config

    unseen_eval_dir = output_dir / "unseen_eval"
    unseen_eval_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract samples from unseen exports
    print(f"  Loading unseen exports from {unseen_dir}...")
    messages = load_exports(unseen_dir)
    if not messages:
        print("  Warning: No messages found in unseen exports")
        return {"unseen_eval_loss": None, "unseen_perplexity": None, "unseen_eval_samples": 0}

    samples, stats = extract_samples(
        messages,
        user_id=pipeline_config.USER_ID,
        context_window=pipeline_config.CONTEXT_WINDOW,
        exclude_bots=pipeline_config.EXCLUDE_BOTS,
        filter_urls=pipeline_config.FILTER_URLS,
    )
    print(f"  Extracted {len(samples)} unseen samples")

    if not samples:
        print("  Warning: No samples extracted from unseen exports")
        return {"unseen_eval_loss": None, "unseen_perplexity": None, "unseen_eval_samples": 0}

    # Step 2: Write temp training_data.json
    unseen_data_path = unseen_eval_dir / "training_data.json"
    output_data = {
        "user_id": pipeline_config.USER_ID,
        "extraction_date": datetime.now().strftime("%Y-%m-%d"),
        "total_samples": len(samples),
        "samples": [s.to_dict() for s in samples],
    }
    with open(unseen_data_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False)

    # Step 3: Convert using same model config
    unseen_jsonl_path = unseen_eval_dir / "unseen_eval.jsonl"

    # Build name map from unseen data
    from dataclasses import replace
    name_map = build_name_map(unseen_data_path, pipeline_config.USER_ID)
    # Merge with existing name map (training names take precedence for consistency)
    merged_names = dict(name_map)
    merged_names.update(model_config.name_map or {})
    eval_model_config = replace(model_config, name_map=merged_names)

    convert_stats = convert_training_data(
        input_path=unseen_data_path,
        output_path=unseen_jsonl_path,
        tokenizer=tokenizer,
        max_seq_length=model_config.max_seq_length,
        format_type=model_config.format_type,
        model_config=eval_model_config,
        min_response_length=model_config.min_response_length,
    )
    print(f"  Converted {convert_stats['converted']} unseen samples for eval")

    if convert_stats["converted"] == 0:
        print("  Warning: No samples survived conversion")
        return {"unseen_eval_loss": None, "unseen_perplexity": None, "unseen_eval_samples": 0}

    # Step 4: Load as HF dataset and tokenize with matching loss masking
    dataset = load_dataset("json", data_files=str(unseen_jsonl_path), split="train")
    unseen_dataset = _tokenize_dataset(
        dataset,
        tokenizer=tokenizer,
        max_seq_length=model_config.max_seq_length,
        completion_only_loss=completion_only_loss,
    )
    if len(unseen_dataset) == 0:
        print("  Warning: No unseen samples remained after tokenization/filtering")
        return {"unseen_eval_loss": None, "unseen_perplexity": None, "unseen_eval_samples": 0}

    # Step 5: Evaluate
    eval_results = evaluate_trainer(trainer, eval_dataset=unseen_dataset)
    unseen_loss = eval_results.get("eval_loss")
    unseen_ppl = math.exp(unseen_loss) if unseen_loss is not None else None

    return {
        "unseen_eval_loss": unseen_loss,
        "unseen_perplexity": unseen_ppl,
        "unseen_eval_samples": len(unseen_dataset),
    }


def build_sft_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    training_args,
    callbacks=None,
):
    """Construct SFTTrainer with exact, loss-masking-safe collation.

    Always passes DataCollatorForSeq2Seq explicitly (for both completion-only
    and full-sequence modes) to disable Unsloth's auto-padding_free wrapper.
    Under Unsloth 2026.1 + TRL 0.24, TRL already masks sequence-start boundaries
    (position_ids == 0) to -100 while Unsloth's _unsloth_get_batch_samples
    unconditionally subtracts (N - 1) whenever packed_seq_lengths is present,
    double-subtracting boundaries and inflating loss/gradients in both modes.
    """
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTTrainer

    if getattr(training_args, "packing", False):
        raise ValueError(
            "packing=True is currently disabled under Unsloth 2026.1 + TRL 0.24 "
            "(Unsloth's packed token counter double-subtracts sequence boundaries "
            "already masked by TRL, skewing loss/gradients). Use packing=False."
        )

    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        label_pad_token_id=IGNORE_INDEX,
        padding=True,
    )

    return SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        args=training_args,
        callbacks=callbacks,
    )


def evaluate_trainer(trainer, eval_dataset=None) -> dict:
    """Run trainer.evaluate() safely after Unsloth's post-train for_inference() switch.

    Unsloth's prepare_for_training_mode wrapper calls model.for_inference() when
    trainer.train() returns, which mutates tokenizer.padding_side = "left" and sets
    _flag_for_generation = True. Evaluating with DataCollatorForSeq2Seq under
    left-padding + generation mode corrupts post-train eval_loss / unseen_eval_loss:
    on a real Mistral 7B checkpoint it reported 3.061 where mid-training eval (and
    this function) give 2.700. See eval_checkpoint.py to reproduce.
    """
    model = getattr(trainer, "model", None)
    if model is not None and hasattr(model, "for_training"):
        model.for_training(use_gradient_checkpointing=False)

    for tok in (
        getattr(trainer, "processing_class", None),
        getattr(getattr(trainer, "data_collator", None), "tokenizer", None),
    ):
        if tok is not None and hasattr(tok, "padding_side"):
            tok.padding_side = "right"

    return trainer.evaluate(eval_dataset=eval_dataset)


def run_training(config: TrainingConfig) -> TrainingResult:
    """Run a full training pipeline.

    Args:
        config: Training configuration.

    Returns:
        TrainingResult with success status, loss, and metadata.
    """
    # Import heavy dependencies here so the module is safely importable
    from unsloth import FastLanguageModel
    from trl import SFTConfig

    model = None
    tokenizer = None
    trainer = None
    try:
        # Validate paths
        if not config.data.exists():
            return TrainingResult(
                success=False,
                error=f"Training data not found: {config.data}",
            )

        config.output_dir.mkdir(parents=True, exist_ok=True)

        # Early validation: ensure config is serializable (catches missing imports)
        config_dict = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in asdict(config).items()
        }

        # Get model config
        model_cfg = MODEL_CONFIGS[config.model]

        source_config_path = config.data.parent / CONFIG_FILENAME
        model_config = load_config(source_config_path)

        # Apply CLI/queue overrides to model config so they're saved with the model
        has_overrides = False
        if config.completion_only_loss is not None:
            model_config.completion_only_loss = config.completion_only_loss
            has_overrides = True
        if config.early_stopping_patience is not None:
            model_config.early_stopping_patience = config.early_stopping_patience
            has_overrides = True
        if config.eval_split is not None:
            model_config.eval_split = config.eval_split
            has_overrides = True
        if config.eval_steps is not None:
            model_config.eval_steps = config.eval_steps
            has_overrides = True

        # Ensure completion_only_loss is explicitly persisted in model_config.json
        # even when training from a pre-existing config file that lacked the key.
        needs_persist = has_overrides
        if not needs_persist and source_config_path.exists():
            with open(source_config_path, "r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
            if "completion_only_loss" not in raw_cfg:
                needs_persist = True

        if needs_persist:
            save_config(model_config, source_config_path)

        completion_only_loss = model_config.completion_only_loss
        config_dict["completion_only_loss"] = completion_only_loss
        max_seq_length = model_config.max_seq_length

        print(f"\n=== Loading Model: {model_cfg['model_name']} ===")
        print(f"Max sequence length: {max_seq_length}")

        # Load model with Unsloth
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_cfg["model_name"],
            max_seq_length=max_seq_length,
            dtype=None,  # Auto-detect
            load_in_4bit=True,
        )

        # Configure LoRA
        print(f"\n=== Configuring LoRA ===")
        print(f"Rank: {config.lora_r}, Alpha: {config.lora_alpha}, Dropout: {config.lora_dropout}")

        model = FastLanguageModel.get_peft_model(
            model,
            r=config.lora_r,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )

        # Load training data
        print(f"\n=== Loading Training Data ===")
        dataset, eval_dataset = load_training_data(
            config.data,
            tokenizer,
            model_config,
            completion_only_loss=completion_only_loss,
        )

        # Print sample
        if config.show_sample and len(dataset) > 0:
            _print_tokenized_sample(dataset[0], tokenizer)

        # Configure training arguments
        print(f"\n=== Training Configuration ===")
        print(f"Epochs: {config.epochs}")
        print(f"Batch size: {config.batch_size} x {config.grad_accum} = {config.batch_size * config.grad_accum} effective")
        print(f"Learning rate: {config.lr}")
        print(f"Packing: {config.packing}")
        print(f"Completion-only loss: {completion_only_loss}")

        # Eval schedule — always evaluate; early stopping is optional
        eval_steps = model_config.eval_steps
        if eval_steps is None:
            total_steps = len(dataset) // (config.batch_size * config.grad_accum) * config.epochs
            eval_steps = max(1, total_steps // (5 * config.epochs))

        eval_kwargs = dict(
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=eval_steps,
            load_best_model_at_end=model_config.early_stopping_patience > 0,
            metric_for_best_model="eval_loss",
        )

        if model_config.early_stopping_patience > 0:
            print(f"Early stopping: patience={model_config.early_stopping_patience}, eval every {eval_steps} steps")
        else:
            print(f"Eval every {eval_steps} steps (early stopping disabled)")

        training_args = SFTConfig(
            output_dir=str(config.output_dir / "checkpoints"),
            num_train_epochs=config.epochs,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.grad_accum,
            learning_rate=config.lr,
            warmup_ratio=config.warmup_ratio,
            logging_steps=10,
            save_total_limit=2,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            report_to="wandb" if config.wandb else "none",
            run_name=f"moonbot-{config.model}" if config.wandb else None,
            max_length=max_seq_length,
            packing=config.packing,
            dataset_text_field="text",
            **eval_kwargs,
        )

        # Initialize W&B if enabled.
        # IMPORTANT: Only metrics and hyperparams are logged here. NEVER log
        # training data, dataset artifacts, or sample text to W&B or any
        # external service — the data contains private Discord messages.
        if config.wandb:
            import wandb
            wandb.init(
                project=config.wandb_project,
                name=f"moonbot-{config.model}",
                config={
                    "model": config.model,
                    "lora_r": config.lora_r,
                    "lora_alpha": config.lora_alpha,
                    "epochs": config.epochs,
                    "batch_size": config.batch_size * config.grad_accum,
                    "learning_rate": config.lr,
                    "completion_only_loss": completion_only_loss,
                    "packing": config.packing,
                }
            )

        # Create trainer
        gpu_monitor = GPUMonitorCallback()
        callbacks = [gpu_monitor]
        if model_config.early_stopping_patience > 0:
            from transformers import EarlyStoppingCallback
            callbacks.append(EarlyStoppingCallback(
                early_stopping_patience=model_config.early_stopping_patience,
            ))

        trainer = build_sft_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            eval_dataset=eval_dataset,
            training_args=training_args,
            callbacks=callbacks,
        )

        # Train
        print(f"\n=== Starting Training ===")
        print(f"Total samples: {len(dataset)}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        allocated_vram = torch.cuda.memory_allocated(0) / 1e9
        print(f"VRAM: {total_vram:.1f} GB total | {allocated_vram:.1f} GB allocated after model load")

        if config.resume_checkpoint:
            print(f"Resuming from checkpoint: {config.resume_checkpoint}")

        started_at = datetime.now(timezone.utc)
        resume_arg = str(config.resume_checkpoint) if config.resume_checkpoint else None
        trainer_stats = trainer.train(resume_from_checkpoint=resume_arg)
        ended_at = datetime.now(timezone.utc)

        elapsed = ended_at - started_at
        duration_seconds = elapsed.total_seconds()
        epochs_completed = trainer.state.epoch
        stopped_early = epochs_completed < config.epochs

        # Extract loss from log_history (correct even after checkpoint resume)
        log_entries = [e for e in trainer.state.log_history if "loss" in e]
        tail_n = min(5, len(log_entries))
        tail_losses = [e["loss"] for e in log_entries[-tail_n:]]
        tail_loss = sum(tail_losses) / len(tail_losses) if tail_losses else None
        avg_loss = sum(e["loss"] for e in log_entries) / len(log_entries) if log_entries else trainer_stats.training_loss

        # Save adapter before the final evals so a crash there cannot lose it
        adapter_path = config.output_dir / "adapter"
        print(f"\nSaving LoRA adapter to {adapter_path}...")
        model.save_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(adapter_path))

        # Copy model config from training data directory to adapter directory
        source_config = config.data.parent / CONFIG_FILENAME
        if source_config.exists():
            dest_config = adapter_path / CONFIG_FILENAME
            shutil.copy2(source_config, dest_config)
            print(f"Copied model config to {dest_config}")
        else:
            print(f"Warning: No {CONFIG_FILENAME} found in {config.data.parent}")

        # Evaluate on held-out validation set (restores right-padding after Unsloth's
        # post-train for_inference() switch so eval matches mid-training eval)
        eval_results = evaluate_trainer(trainer)
        eval_loss = eval_results.get("eval_loss")
        eval_samples_count = len(eval_dataset)

        # Derived metrics
        perplexity = math.exp(eval_loss) if eval_loss is not None else None
        best_eval_loss = getattr(trainer.state, "best_metric", None)
        overfitting_gap = (eval_loss - tail_loss) if (eval_loss is not None and tail_loss is not None) else None
        peak_gpu_memory_gb = gpu_monitor.peak_gpu_memory_gb

        print(f"\n=== Training Complete ({elapsed}) ===")
        print(f"Average loss: {avg_loss:.4f}")
        if tail_loss is not None:
            print(f"Tail loss (last {tail_n} steps): {tail_loss:.4f}")
        if eval_loss is not None:
            print(f"Eval loss: {eval_loss:.4f} ({eval_samples_count} samples)")
            print(f"Perplexity: {perplexity:.2f}")
        if best_eval_loss is not None and best_eval_loss != eval_loss:
            print(f"Best eval loss: {best_eval_loss:.4f}")
        if overfitting_gap is not None:
            print(f"Overfitting gap: {overfitting_gap:+.4f}")
        if stopped_early:
            print(f"Stopped early at epoch {epochs_completed:.1f} (of {config.epochs})")

        # Unseen eval (if configured)
        unseen_eval_loss = None
        unseen_perplexity_val = None
        unseen_eval_samples = 0
        if config.unseen_eval_dir:
            print(f"\n=== Unseen Eval ({config.unseen_eval_dir}) ===")
            unseen_results = run_unseen_eval(
                config.unseen_eval_dir,
                model_config,
                tokenizer,
                trainer,
                config.output_dir,
                completion_only_loss=completion_only_loss,
            )
            unseen_eval_loss = unseen_results["unseen_eval_loss"]
            unseen_perplexity_val = unseen_results["unseen_perplexity"]
            unseen_eval_samples = unseen_results["unseen_eval_samples"]
            if unseen_eval_loss is not None:
                print(f"Unseen eval loss: {unseen_eval_loss:.4f} ({unseen_eval_samples} samples)")
                print(f"Unseen perplexity: {unseen_perplexity_val:.2f}")

        # Merge weights if requested
        if config.merge:
            print(f"\n=== Merging LoRA Weights ===")
            merged_path = config.output_dir / "merged"

            model.save_pretrained_merged(
                str(merged_path),
                tokenizer,
                save_method="merged_16bit",
            )
            print(f"Merged model saved to {merged_path}")

        # Export to GGUF if requested
        if config.export_gguf:
            print(f"\n=== Exporting to GGUF ===")
            gguf_path = config.output_dir / "gguf"

            model.save_pretrained_gguf(
                str(gguf_path),
                tokenizer,
                quantization_method=config.gguf_quant,
            )
            print(f"GGUF model saved to {gguf_path}")
            print(f"Quantization: {config.gguf_quant}")

        # Save training info
        info = {
            "base_model": model_cfg["model_name"],
            "training_samples": len(dataset),
            "eval_samples": eval_samples_count,
            "avg_loss": avg_loss,
            "tail_loss": tail_loss,
            "final_loss": avg_loss,
            "eval_loss": eval_loss,
            "perplexity": perplexity,
            "best_eval_loss": best_eval_loss,
            "overfitting_gap": overfitting_gap,
            "stopped_early": stopped_early,
            "epochs_completed": epochs_completed,
            "duration_seconds": duration_seconds,
            "peak_gpu_memory_gb": peak_gpu_memory_gb,
            "unseen_eval_loss": unseen_eval_loss,
            "unseen_perplexity": unseen_perplexity_val,
            "unseen_eval_samples": unseen_eval_samples,
            "started_at": started_at.isoformat(),
            "ended_at": ended_at.isoformat(),
            "training_config": config_dict,
        }

        with open(config.output_dir / "training_info.json", "w") as f:
            json.dump(info, f, indent=2)

        print(f"\n=== Done ===")
        print(f"Adapter saved to: {adapter_path}")
        if config.merge:
            print(f"Merged model: {merged_path}")
        if config.export_gguf:
            print(f"GGUF model: {gguf_path}")

        return TrainingResult(
            success=True,
            final_loss=avg_loss,
            training_samples=len(dataset),
            base_model=model_cfg["model_name"],
            model_type=config.model,
            adapter_path=adapter_path,
            started_at=started_at.isoformat(),
            ended_at=ended_at.isoformat(),
            stopped_early=stopped_early,
            epochs_completed=epochs_completed,
            tail_loss=tail_loss,
            eval_loss=eval_loss,
            eval_samples=eval_samples_count,
            perplexity=perplexity,
            best_eval_loss=best_eval_loss,
            overfitting_gap=overfitting_gap,
            duration_seconds=duration_seconds,
            peak_gpu_memory_gb=peak_gpu_memory_gb,
            unseen_eval_loss=unseen_eval_loss,
            unseen_perplexity=unseen_perplexity_val,
            unseen_eval_samples=unseen_eval_samples,
        )

    except Exception as e:
        return TrainingResult(
            success=False,
            error=str(e),
        )
    finally:
        # Release GPU allocations between sequential runs in train_queue.py
        del trainer, model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LLM with Unsloth QLoRA")

    # Model selection
    parser.add_argument(
        "--model", "-m",
        choices=list(MODEL_CONFIGS.keys()),
        default="mistral-7b",
        help="Base model to fine-tune"
    )

    # Data paths
    parser.add_argument(
        "--data", "-d",
        type=Path,
        default=Path("output/train.jsonl"),
        help="Training data JSONL file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("output/model"),
        help="Output directory for model and checkpoints"
    )

    # LoRA configuration
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")

    # Training configuration
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--warmup-ratio", type=float, default=0.03, help="Warmup ratio")
    parser.add_argument("--packing", action="store_true", help="Enable sequence packing (currently disabled under Unsloth 2026.1 + TRL 0.24)")
    parser.add_argument(
        "--completion-only-loss",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compute loss strictly on assistant responses (default: from model config)",
    )

    # Early stopping (defaults come from model config; CLI overrides)
    parser.add_argument("--early-stopping-patience", type=int, default=None,
                        help="Stop after N eval checks with no improvement (0 = disabled, default: from model config)")
    parser.add_argument("--eval-split", type=float, default=None,
                        help="Fraction of data held out for evaluation (default: from model config)")
    parser.add_argument("--eval-steps", type=int, default=None,
                        help="Evaluate every N steps (default: auto ~5 per epoch)")

    # Output options
    parser.add_argument("--merge", action="store_true", help="Merge LoRA weights after training")
    parser.add_argument("--export-gguf", action="store_true", help="Export to GGUF format")
    parser.add_argument("--gguf-quant", default="q4_k_m", help="GGUF quantization type")

    # Logging
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", default="moonbot", help="W&B project name")

    # Unseen eval
    parser.add_argument("--unseen-eval-dir", type=str, default=None,
                        help="Directory with unseen Discord exports for held-out eval")

    # Checkpoint resumption
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest checkpoint in the output directory")
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None,
                        help="Resume from a specific checkpoint directory")

    args = parser.parse_args()

    # Resolve checkpoint for resume
    resume_checkpoint: Optional[Path] = None
    if args.resume_from_checkpoint:
        resume_checkpoint = args.resume_from_checkpoint
        if not resume_checkpoint.exists():
            print(f"Error: Checkpoint not found: {resume_checkpoint}")
            return 1
    elif args.resume:
        checkpoints_dir = args.output_dir / "checkpoints"
        resume_checkpoint = find_latest_checkpoint(checkpoints_dir)
        if resume_checkpoint is None:
            print(f"Warning: --resume specified but no checkpoints found in {checkpoints_dir}. Starting fresh.")
        else:
            print(f"Auto-detected checkpoint: {resume_checkpoint}")

    config = TrainingConfig(
        model=args.model,
        data=args.data,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        packing=args.packing,
        completion_only_loss=args.completion_only_loss,
        early_stopping_patience=args.early_stopping_patience,
        eval_split=args.eval_split,
        eval_steps=args.eval_steps,
        merge=args.merge,
        export_gguf=args.export_gguf,
        gguf_quant=args.gguf_quant,
        wandb=args.wandb,
        wandb_project=args.wandb_project,
        resume_checkpoint=resume_checkpoint,
        unseen_eval_dir=args.unseen_eval_dir,
    )

    result = run_training(config)

    if not result.success:
        print(f"Error: {result.error}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
