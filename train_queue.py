#!/usr/bin/env python3
"""Run multiple training configurations as a batch queue."""

import argparse
import io
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from convert_to_training_format import run_conversion_pipeline, print_conversion_stats, build_name_map
from pipeline.model_config import ModelConfig, load_config, load_tokenizer
from pipeline.sample import ConversationSample, truncate_and_prepare
from train import TrainingConfig, TrainingResult, run_training as run_train, find_latest_checkpoint


class TeeStream:
    """Write to both a terminal stream and a log file."""

    def __init__(self, terminal: io.TextIOBase, log_file: io.TextIOBase):
        self.terminal = terminal
        self.log_file = log_file

    def write(self, data: str) -> int:
        self.terminal.write(data)
        self.log_file.write(data)
        self.log_file.flush()
        return len(data)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def fileno(self):
        return self.terminal.fileno()

    def isatty(self):
        return self.terminal.isatty()


@dataclass
class RunResult:
    """Result of a single training run."""
    name: str
    status: str  # "success", "failed", "skipped"
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_seconds: Optional[float] = None
    final_loss: Optional[float] = None
    tail_loss: Optional[float] = None
    eval_loss: Optional[float] = None
    perplexity: Optional[float] = None
    best_eval_loss: Optional[float] = None
    overfitting_gap: Optional[float] = None
    epochs_completed: Optional[float] = None
    peak_gpu_memory_gb: Optional[float] = None
    unseen_eval_loss: Optional[float] = None
    unseen_perplexity: Optional[float] = None
    unseen_eval_samples: int = 0
    error: Optional[str] = None
    training_result: Optional[TrainingResult] = None
    config: dict = field(default_factory=dict)


def load_queue(queue_path: Path) -> dict:
    """Load and validate queue file."""
    with open(queue_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "runs" not in data:
        raise ValueError("Queue file must contain 'runs' array")

    for i, run in enumerate(data["runs"]):
        if "name" not in run:
            raise ValueError(f"Run {i} missing required 'name' field")

    return data


def get_run_config(run: dict, defaults: dict) -> dict:
    """Merge run config with defaults."""
    config = defaults.copy()
    config.update(run)
    return config


def run_training(config: dict, output_dir: Path, dry_run: bool = False,
                 resume_checkpoint: Optional[Path] = None) -> TrainingResult:
    """Run training for a single queue entry."""
    # Map queue config keys to TrainingConfig fields so __post_init__ validates all overrides
    field_keys = [
        "model", "lora_r", "lora_alpha", "lora_dropout",
        "epochs", "batch_size", "grad_accum", "lr", "warmup_ratio",
        "packing", "completion_only_loss",
        "early_stopping_patience", "eval_split", "eval_steps",
        "merge", "export_gguf", "gguf_quant",
        "wandb", "wandb_project",  # W&B logs metrics only — never training data
        "unseen_eval_dir",
    ]
    overrides = {key: config[key] for key in field_keys if key in config}
    training_config = TrainingConfig(
        data=output_dir / "train.jsonl",
        output_dir=output_dir / "model",
        show_sample=False,
        resume_checkpoint=resume_checkpoint,
        **overrides,
    )

    col_str = (
        f", completion_only_loss={training_config.completion_only_loss}"
        if training_config.completion_only_loss is not None
        else ""
    )
    print(f"  Config: model={training_config.model}, epochs={training_config.epochs}, "
          f"lora_r={training_config.lora_r}, lora_alpha={training_config.lora_alpha}, "
          f"packing={training_config.packing}{col_str}")

    if dry_run:
        return TrainingResult(success=True)

    return run_train(training_config)


def is_run_completed(output_dir: Path) -> bool:
    """Check if a run has already been completed."""
    training_info = output_dir / "model" / "training_info.json"
    return training_info.exists()


def is_conversion_completed(output_dir: Path) -> bool:
    """Check if data conversion has already been completed for a run."""
    return (output_dir / "train.jsonl").exists()


def print_sample_comparison(
    sample: ConversationSample,
    run_configs: list[tuple[str, ModelConfig]],
    user_id: str,
) -> None:
    """Print the first training sample prepared with each run's config for comparison.

    Prepares the sample on-the-fly using each config's settings, so the comparison
    always reflects current config values (context_messages, max_seq_length, etc.).

    Args:
        sample: Raw ConversationSample to prepare with each config
        run_configs: List of (run_name, ModelConfig) pairs
        user_id: Target user's Discord ID (for name substitution)
    """
    print(f"\n{'='*60}")
    print("Sample Comparison (first sample from each run)")
    print(f"{'='*60}")

    for name, model_config in run_configs:
        tokenizer = load_tokenizer(model_config.model_name)
        prepared, dropped, still_over = truncate_and_prepare(
            sample, model_config, tokenizer, model_config.max_seq_length, user_id
        )

        if still_over:
            print(f"\n>>> {name}: (sample exceeds token limit)")
            continue

        conversations = prepared.to_sharegpt()["conversations"]

        print(f"\n>>> {name}:")
        print("-" * 40)
        for turn in conversations:
            role = turn["from"]
            value = turn["value"]
            if role == "human":
                for line in value.split("\n"):
                    print(f"  [CONTEXT] {line}")
            elif role == "gpt":
                print(f"  [RESPONSE] {value}")
        print("-" * 40)


def run_queue(
    queue_path: Path,
    output_base: Path,
    dry_run: bool = False,
    resume: bool = False,
    continue_on_error: bool = True,
) -> list[RunResult]:
    """Execute all runs in the queue.

    Args:
        queue_path: Path to queue JSON file
        output_base: Base directory for run outputs
        dry_run: If True, only print what would run
        resume: If True, skip already-completed runs
        continue_on_error: If True, continue to next run on failure

    Returns:
        List of RunResult for each run
    """
    queue = load_queue(queue_path)
    defaults = queue.get("defaults", {})
    runs = queue["runs"]

    print(f"\n{'='*60}")
    print(f"Training Queue: {len(runs)} runs")
    print(f"Output base: {output_base}")
    print(f"{'='*60}")

    results = []
    # Tracks runs that need training: (name, config, output_dir, resume_checkpoint)
    converted_runs: list[tuple[str, dict, Path, Optional[Path]]] = []
    # Tracks all (name, ModelConfig) pairs for sample comparison
    all_model_configs: list[tuple[str, ModelConfig]] = []

    # ── Phase 1: Data Conversion ──────────────────────────────
    print(f"\n{'='*60}")
    print("Phase 1: Data Conversion")
    print(f"{'='*60}")

    for i, run in enumerate(runs, 1):
        name = run["name"]
        config = get_run_config(run, defaults)
        output_dir = output_base / name

        print(f"\n[{i}/{len(runs)}] {name}")
        print("-" * 40)

        # Load model config for this run (always, for sample comparison)
        config_path = config.get("config")
        if config_path:
            model_config = load_config(Path(config_path))
        else:
            model_config = ModelConfig()

        # Override model from queue config if specified
        model_key = config.get("model")
        if model_key:
            model_config.model_name = model_key

        all_model_configs.append((name, model_config))

        # Check if already fully completed (for resume)
        if resume and is_run_completed(output_dir):
            print(f"  Skipping (already completed)")
            results.append(RunResult(
                name=name,
                status="skipped",
                config=config,
            ))
            continue

        if dry_run:
            print(f"  Would convert with config: {config_path or 'defaults'}")
            converted_runs.append((name, config, output_dir, None))
            continue

        # Skip conversion if train.jsonl already exists (resume between phases)
        if resume and is_conversion_completed(output_dir):
            print(f"  Conversion already done, skipping")
            checkpoint = find_latest_checkpoint(output_dir / "model" / "checkpoints")
            if checkpoint:
                print(f"  Found checkpoint: {checkpoint.name}")
            converted_runs.append((name, config, output_dir, checkpoint))
            continue

        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            stats = run_conversion_pipeline(
                output_path=output_dir / "train.jsonl",
                model_config=model_config,
            )
            print_conversion_stats(stats)
            converted_runs.append((name, config, output_dir, None))
        except Exception as e:
            print(f"\n  Conversion failed: {e}")
            results.append(RunResult(
                name=name,
                status="failed",
                error=f"Conversion failed: {e}",
                end_time=datetime.now().isoformat(),
                config=config,
            ))
            if not continue_on_error:
                print(f"\n  Stopping queue due to error (use --continue-on-error to override)")
                return results

    # ── Phase 2: Sample Comparison ────────────────────────────
    input_path = Path("output/training_data.json")
    if input_path.exists() and all_model_configs:
        with open(input_path, "r", encoding="utf-8") as f:
            td = json.load(f)
        user_id = td.get("user_id", "")
        raw_samples = td.get("samples", [])
        if raw_samples:
            sample = ConversationSample.from_dict(raw_samples[100])
            name_map = build_name_map(input_path, user_id)
            for _, cfg in all_model_configs:
                cfg.name_map = name_map

            # Print raw sample before formatted comparison
            print(f"\n{'='*60}")
            print("Raw ConversationSample")
            print(f"{'='*60}")
            print(f"  id: {sample.id}")
            print(f"  channel: #{sample.channel_name} ({sample.channel_id})")
            print(f"  context ({len(sample.context)} messages):")
            for msg in sample.context:
                reply_marker = " [reply target]" if msg.is_reply_target else ""
                print(f"    {msg.author}: {msg.content}{reply_marker}")
            if sample.reply_context is not None:
                print(f"  reply_context ({len(sample.reply_context)} messages):")
                for msg in sample.reply_context:
                    reply_marker = " [reply target]" if msg.is_reply_target else ""
                    print(f"    {msg.author}: {msg.content}{reply_marker}")
            if sample.response:
                reply_str = f" (reply to {sample.response.reply_to_id})" if sample.response.is_reply else ""
                print(f"  response{reply_str}: {sample.response.content}")

            print_sample_comparison(sample, all_model_configs, user_id)

    # ── Phase 3: Training ─────────────────────────────────────
    print(f"\n{'='*60}")
    print("Phase 3: Training")
    print(f"{'='*60}")

    for i, (name, config, output_dir, resume_ckpt) in enumerate(converted_runs, 1):
        print(f"\n[{i}/{len(converted_runs)}] {name}")
        print("-" * 40)
        if resume_ckpt:
            print(f"  Resuming from checkpoint: {resume_ckpt.name}")

        start_time = datetime.now()
        result = RunResult(
            name=name,
            status="running",
            start_time=start_time.isoformat(),
            config=config,
        )

        try:
            training_result = run_training(config, output_dir, dry_run,
                                           resume_checkpoint=resume_ckpt)

            end_time = datetime.now()
            result.end_time = end_time.isoformat()
            result.duration_seconds = (end_time - start_time).total_seconds()
            result.training_result = training_result
            result.final_loss = training_result.final_loss
            result.tail_loss = training_result.tail_loss
            result.eval_loss = training_result.eval_loss
            result.perplexity = training_result.perplexity
            result.best_eval_loss = training_result.best_eval_loss
            result.overfitting_gap = training_result.overfitting_gap
            result.epochs_completed = training_result.epochs_completed
            result.peak_gpu_memory_gb = training_result.peak_gpu_memory_gb
            result.unseen_eval_loss = training_result.unseen_eval_loss
            result.unseen_perplexity = training_result.unseen_perplexity
            result.unseen_eval_samples = training_result.unseen_eval_samples

            if training_result.success:
                result.status = "success"
                print(f"\n  Completed in {result.duration_seconds:.1f}s")
                if training_result.final_loss:
                    print(f"  Final loss: {training_result.final_loss:.4f}")
            else:
                result.status = "failed"
                result.error = training_result.error or "Training failed"
                if not continue_on_error:
                    results.append(result)
                    print(f"\n  Stopping queue due to error")
                    return results

        except Exception as e:
            result.status = "failed"
            result.error = str(e)
            result.end_time = datetime.now().isoformat()
            print(f"\n  Error: {e}")
            if not continue_on_error:
                results.append(result)
                return results

        results.append(result)

    return results


def save_results(results: list[RunResult], output_path: Path) -> None:
    """Save queue results to JSON file."""
    data = {
        "completed_at": datetime.now().isoformat(),
        "total_runs": len(results),
        "successful": sum(1 for r in results if r.status == "success"),
        "failed": sum(1 for r in results if r.status == "failed"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "runs": [
            {
                "name": r.name,
                "status": r.status,
                "start_time": r.start_time,
                "end_time": r.end_time,
                "duration_seconds": r.duration_seconds,
                "avg_loss": r.final_loss,
                "tail_loss": r.tail_loss,
                "final_loss": r.final_loss,
                "eval_loss": r.eval_loss,
                "perplexity": r.perplexity,
                "best_eval_loss": r.best_eval_loss,
                "overfitting_gap": r.overfitting_gap,
                "epochs_completed": r.epochs_completed,
                "peak_gpu_memory_gb": r.peak_gpu_memory_gb,
                "training_samples": r.training_result.training_samples if r.training_result else None,
                "eval_samples": r.training_result.eval_samples if r.training_result else None,
                "base_model": r.training_result.base_model if r.training_result else None,
                "unseen_eval_loss": r.unseen_eval_loss,
                "unseen_perplexity": r.unseen_perplexity,
                "unseen_eval_samples": r.unseen_eval_samples,
                "error": r.error,
            }
            for r in results
        ],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def print_summary(results: list[RunResult]) -> None:
    """Print summary of queue results."""
    print(f"\n{'='*60}")
    print("Queue Summary")
    print(f"{'='*60}\n")

    successful = [r for r in results if r.status == "success"]
    failed = [r for r in results if r.status == "failed"]
    skipped = [r for r in results if r.status == "skipped"]

    print(f"Total: {len(results)} runs")
    print(f"  Successful: {len(successful)}")
    print(f"  Failed: {len(failed)}")
    print(f"  Skipped: {len(skipped)}")

    if successful:
        print(f"\nSuccessful runs:")
        for r in successful:
            loss_str = f", avg={r.final_loss:.4f}" if r.final_loss else ""
            tail_str = f", tail={r.tail_loss:.4f}" if r.tail_loss else ""
            eval_str = f", eval={r.eval_loss:.4f}" if r.eval_loss else ""
            ppl_str = f", ppl={r.perplexity:.2f}" if r.perplexity else ""
            unseen_str = f", unseen={r.unseen_eval_loss:.4f}" if r.unseen_eval_loss is not None else ""
            unseen_ppl_str = f", unseen_ppl={r.unseen_perplexity:.2f}" if r.unseen_perplexity is not None else ""
            duration_str = f" ({r.duration_seconds:.0f}s)" if r.duration_seconds else ""
            print(f"  - {r.name}{duration_str}{loss_str}{tail_str}{eval_str}{ppl_str}{unseen_str}{unseen_ppl_str}")

    if failed:
        print(f"\nFailed runs:")
        for r in failed:
            print(f"  - {r.name}: {r.error}")

    # Calculate total time
    total_time = sum(r.duration_seconds or 0 for r in results)
    if total_time > 0:
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        print(f"\nTotal training time: {hours}h {minutes}m")


def main():
    parser = argparse.ArgumentParser(
        description="Run multiple training configurations as a batch queue"
    )
    parser.add_argument(
        "queue",
        type=Path,
        help="Path to queue JSON file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("output"),
        help="Base output directory (default: output/)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip runs that have already completed"
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        default=True,
        help="Continue to next run if one fails (default: True)"
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop queue if a run fails"
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("output/train_queue.log"),
        help="Log file path (default: output/train_queue.log, use --no-log to disable)"
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable log file output"
    )

    args = parser.parse_args()

    if not args.queue.exists():
        print(f"Error: Queue file not found: {args.queue}")
        return 1

    # Set up tee logging (on by default)
    log_fh = None
    if not args.no_log:
        log_fh = open(args.log_file, "a", encoding="utf-8")
        log_fh.write(f"\n{'='*60}\n")
        log_fh.write(f"Log started: {datetime.now().isoformat()}\n")
        log_fh.write(f"Queue: {args.queue}\n")
        log_fh.write(f"{'='*60}\n")
        sys.stdout = TeeStream(sys.__stdout__, log_fh)
        sys.stderr = TeeStream(sys.__stderr__, log_fh)

    continue_on_error = args.continue_on_error and not args.stop_on_error

    # Run the queue
    results = run_queue(
        queue_path=args.queue,
        output_base=args.output_dir,
        dry_run=args.dry_run,
        resume=args.resume,
        continue_on_error=continue_on_error,
    )

    # Save results
    if not args.dry_run:
        results_path = args.output_dir / "queue_results.json"
        save_results(results, results_path)
        print(f"\nResults saved to: {results_path}")

    # Print summary
    print_summary(results)

    # Clean up tee logging
    if log_fh:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        log_fh.close()
        print(f"Log written to: {args.log_file}")

    # Return non-zero if any runs failed
    failed = sum(1 for r in results if r.status == "failed")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    exit(main())
