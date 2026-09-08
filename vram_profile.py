#!/usr/bin/env python3
"""Profile VRAM usage for QLoRA fine-tuning across model/batch/sequence combinations.

Iterates through a grid of (model, seq_length, batch_size) combinations,
runs a few training steps with synthetic data, catches OOMs, and produces
a summary table of what fits in VRAM.
"""

import unsloth  # noqa: F401  # Must be imported before transformers
import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset

from pipeline.model_config import MODEL_CONFIGS

# Additional models for profiling only (not added to pipeline config)
PROFILE_MODELS = {
    "mistral-nemo-12b": {"model_name": "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit"},
    "qwen2.5-14b":      {"model_name": "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"},
    "qwen2.5-7b":       {"model_name": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"},
    "gemma-2-9b":       {"model_name": "unsloth/gemma-2-9b-it-bnb-4bit"},
}

ALL_MODELS = {**MODEL_CONFIGS, **PROFILE_MODELS}


def get_gpu_info():
    """Get GPU device info."""
    if not torch.cuda.is_available():
        return {"name": "N/A", "total_gb": 0}
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "total_gb": round(props.total_memory / 1e9, 2),
    }


def create_dummy_dataset(tokenizer, seq_length, num_samples):
    """Generate random token ID sequences, decode to text."""
    vocab_size = tokenizer.vocab_size
    texts = []
    for _ in range(num_samples):
        token_ids = [random.randint(100, vocab_size - 1) for _ in range(seq_length)]
        texts.append(tokenizer.decode(token_ids, skip_special_tokens=True))
    return Dataset.from_dict({"text": texts})


def unload_model(model, tokenizer):
    """Unload model and free GPU memory."""
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_profile_step(model, tokenizer, batch_size, seq_length, num_steps, lora_r, lora_alpha):
    """Run a single profiling step for a given batch size.

    Assumes model is already loaded with LoRA applied.

    Returns:
        dict with status, peak_allocated_gb, peak_reserved_gb, duration_s
    """
    from trl import SFTTrainer, SFTConfig

    num_samples = max(batch_size * num_steps * 2, 64)
    dataset = create_dummy_dataset(tokenizer, seq_length, num_samples)

    torch.cuda.reset_peak_memory_stats()

    training_args = SFTConfig(
        output_dir="/tmp/vram_profile",
        max_steps=num_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1,
        save_strategy="no",
        report_to="none",
        logging_steps=num_steps + 1,  # suppress logging
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        max_length=seq_length,
        packing=False,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    start = time.time()
    trainer.train()
    duration = time.time() - start

    peak_alloc = torch.cuda.max_memory_allocated(0) / 1e9
    peak_reserved = torch.cuda.max_memory_reserved(0) / 1e9

    # Clean up trainer
    del trainer
    del dataset
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "status": "ok",
        "peak_allocated_gb": round(peak_alloc, 2),
        "peak_reserved_gb": round(peak_reserved, 2),
        "duration_s": round(duration, 1),
    }


def load_model_with_lora(model_name_key, seq_length, lora_r, lora_alpha):
    """Load a model with LoRA applied, ready for training.

    Returns:
        (model, tokenizer)
    """
    from unsloth import FastLanguageModel

    model_cfg = ALL_MODELS[model_name_key]
    hf_name = model_cfg["model_name"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=hf_name,
        max_seq_length=seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    return model, tokenizer


def print_results_table(results, gpu_info):
    """Print a formatted results table."""
    total_gb = gpu_info["total_gb"]

    print(f"\n{'=' * 78}")
    print(f"VRAM Profile Results — {gpu_info['name']} ({total_gb} GB)")
    print(f"{'=' * 78}")
    print(f"{'Model':<20} {'SeqLen':>6}  {'Batch':>5}  {'Status':>7}  {'Peak(GB)':>8}  {'%VRAM':>6}  {'Time':>6}")
    print(f"{'─' * 20} {'─' * 6}  {'─' * 5}  {'─' * 7}  {'─' * 8}  {'─' * 6}  {'─' * 6}")

    for r in results:
        peak = r.get("peak_allocated_gb", 0)
        pct = f"{peak / total_gb * 100:.0f}%" if total_gb > 0 and r["status"] == "ok" else ""
        time_str = f"{r['duration_s']:.0f}s" if r["status"] == "ok" else ""
        peak_str = f"{peak:.1f}" if r["status"] == "ok" else ""
        status_map = {"oom": "OOM", "load_err": "LOADERR"}
        status_str = status_map.get(r["status"], r["status"])

        print(f"{r['model']:<20} {r['seq_length']:>6}  {r['batch_size']:>5}  {status_str:>7}  {peak_str:>8}  {pct:>6}  {time_str:>6}")

    print()


def save_results_json(results, gpu_info, config, output_path):
    """Save results to JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "gpu": gpu_info,
        "config": config,
        "results": results,
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Profile VRAM usage for QLoRA fine-tuning combinations"
    )

    # Grid parameters
    parser.add_argument(
        "--models", nargs="+",
        default=["llama-3b", "mistral-7b", "llama-8b"],
        help="Model short names to test (default: llama-3b mistral-7b llama-8b)"
    )
    parser.add_argument(
        "--batch-sizes", nargs="+", type=int,
        default=[1, 2, 4, 8],
        help="Batch sizes to test (default: 1 2 4 8)"
    )
    parser.add_argument(
        "--seq-lengths", nargs="+", type=int,
        default=[512, 1024, 2048],
        help="Sequence lengths to test (default: 512 1024 2048)"
    )

    # Fixed parameters
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (default: 16)")
    parser.add_argument("--steps", type=int, default=5, help="Training steps per test (default: 5)")
    parser.add_argument("--output", type=str, default=None, help="Save JSON results to this path")
    parser.add_argument("--dry-run", action="store_true", help="Print planned grid without running")

    args = parser.parse_args()

    # Sort for smart skipping
    models = args.models
    batch_sizes = sorted(args.batch_sizes)
    seq_lengths = sorted(args.seq_lengths)

    # Validate model names
    for m in models:
        if m not in ALL_MODELS:
            print(f"Error: Unknown model '{m}'. Available: {', '.join(sorted(ALL_MODELS.keys()))}")
            return 1

    total_combos = len(models) * len(seq_lengths) * len(batch_sizes)
    gpu_info = get_gpu_info()

    print(f"VRAM Profiling")
    print(f"GPU: {gpu_info['name']} ({gpu_info['total_gb']} GB)")
    print(f"Models: {', '.join(models)}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Sequence lengths: {seq_lengths}")
    print(f"LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
    print(f"Steps per test: {args.steps}")
    print(f"Total combinations: {total_combos}")

    if args.dry_run:
        print(f"\n--- Dry Run: Planned Grid ---")
        i = 0
        for model in models:
            hf_name = ALL_MODELS[model]["model_name"]
            for seq_len in seq_lengths:
                for bs in batch_sizes:
                    i += 1
                    print(f"  {i:3d}. {model:<20} seq={seq_len:<6} batch={bs}")
            print()
        print(f"Total: {total_combos} combinations")
        return 0

    # Run the grid
    results = []
    combo_num = 0

    for model in models:
        hf_name = ALL_MODELS[model]["model_name"]
        skip_seq_lengths_from = None  # seq length that failed (OOM or load error)

        for seq_len in seq_lengths:
            # Smart skip: if a smaller seq_length failed (OOM or load error), skip this and larger
            if skip_seq_lengths_from is not None and seq_len >= skip_seq_lengths_from:
                for bs in batch_sizes:
                    combo_num += 1
                    results.append({
                        "model": model,
                        "hf_name": hf_name,
                        "seq_length": seq_len,
                        "batch_size": bs,
                        "status": "skipped",
                        "reason": f"failed at seq_length={skip_seq_lengths_from}",
                    })
                    print(f"  [{combo_num}/{total_combos}] {model} seq={seq_len} batch={bs} — skipped (failed at seq={skip_seq_lengths_from})")
                continue

            # Load model for this (model, seq_length) pair
            print(f"\n--- Loading {model} (seq_length={seq_len}) ---")
            try:
                current_model, tokenizer = load_model_with_lora(
                    model, seq_len, args.lora_r, args.lora_alpha
                )
            except Exception as e:
                print(f"  Failed to load model: {e}")
                for bs in batch_sizes:
                    combo_num += 1
                    results.append({
                        "model": model,
                        "hf_name": hf_name,
                        "seq_length": seq_len,
                        "batch_size": bs,
                        "status": "load_err",
                        "reason": str(e),
                    })
                skip_seq_lengths_from = seq_len
                continue

            # Warmup: trigger lazy init / kernel compilation
            print(f"  Warmup step...", end=" ", flush=True)
            try:
                run_profile_step(current_model, tokenizer, batch_sizes[0], seq_len, 1, args.lora_r, args.lora_alpha)
                print("done")
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower() and isinstance(e, RuntimeError):
                    raise  # re-raise non-OOM RuntimeErrors
                print("OOM during warmup")
                for bs in batch_sizes:
                    combo_num += 1
                    results.append({
                        "model": model,
                        "hf_name": hf_name,
                        "seq_length": seq_len,
                        "batch_size": bs,
                        "status": "oom",
                    })
                skip_seq_lengths_from = seq_len
                try:
                    unload_model(current_model, tokenizer)
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()
                continue

            torch.cuda.reset_peak_memory_stats()

            skip_batch_from = None  # batch size that OOMed

            for bs in batch_sizes:
                combo_num += 1

                # Smart skip: if a smaller batch size OOMed, skip larger ones
                if skip_batch_from is not None and bs >= skip_batch_from:
                    results.append({
                        "model": model,
                        "hf_name": hf_name,
                        "seq_length": seq_len,
                        "batch_size": bs,
                        "status": "skipped",
                        "reason": f"batch={skip_batch_from} OOM",
                    })
                    print(f"  [{combo_num}/{total_combos}] {model} seq={seq_len} batch={bs} — skipped (batch={skip_batch_from} OOM)")
                    continue

                print(f"  [{combo_num}/{total_combos}] {model} seq={seq_len} batch={bs} ...", end=" ", flush=True)

                try:
                    result = run_profile_step(
                        current_model, tokenizer, bs, seq_len,
                        args.steps, args.lora_r, args.lora_alpha,
                    )
                    result.update({
                        "model": model,
                        "hf_name": hf_name,
                        "seq_length": seq_len,
                        "batch_size": bs,
                    })
                    results.append(result)

                    pct = result["peak_allocated_gb"] / gpu_info["total_gb"] * 100 if gpu_info["total_gb"] > 0 else 0
                    print(f"ok — {result['peak_allocated_gb']:.1f} GB ({pct:.0f}%) in {result['duration_s']:.0f}s")

                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    if "out of memory" not in str(e).lower() and isinstance(e, RuntimeError):
                        raise  # re-raise non-OOM RuntimeErrors

                    print(f"OOM")
                    results.append({
                        "model": model,
                        "hf_name": hf_name,
                        "seq_length": seq_len,
                        "batch_size": bs,
                        "status": "oom",
                    })

                    skip_batch_from = bs
                    if bs == batch_sizes[0]:  # smallest batch size OOMed
                        skip_seq_lengths_from = seq_len

                    # OOM recovery: must unload entire model
                    try:
                        unload_model(current_model, tokenizer)
                    except Exception:
                        pass
                    gc.collect()
                    torch.cuda.empty_cache()

                    # Need to reload for remaining batch sizes? No — we skip them.
                    # But we need to break out of the batch loop since model is unloaded.
                    break

            else:
                # No OOM — clean up model before next seq_length
                unload_model(current_model, tokenizer)
                continue

            # We broke out of batch loop (OOM) — model already unloaded
            # Fill remaining batch sizes as skipped (already handled by skip_batch_from
            # on next iteration, but we broke out, so handle manually)
            remaining_batches = [b for b in batch_sizes if b > bs]
            for remaining_bs in remaining_batches:
                combo_num += 1
                results.append({
                    "model": model,
                    "hf_name": hf_name,
                    "seq_length": seq_len,
                    "batch_size": remaining_bs,
                    "status": "skipped",
                    "reason": f"batch={skip_batch_from} OOM",
                })
                print(f"  [{combo_num}/{total_combos}] {model} seq={seq_len} batch={remaining_bs} — skipped (batch={skip_batch_from} OOM)")

    # Print summary
    print_results_table(results, gpu_info)

    # Save JSON if requested
    if args.output:
        config = {
            "models": models,
            "batch_sizes": batch_sizes,
            "seq_lengths": seq_lengths,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "steps": args.steps,
        }
        save_results_json(results, gpu_info, config, args.output)

    # Summary stats
    ok_count = sum(1 for r in results if r["status"] == "ok")
    oom_count = sum(1 for r in results if r["status"] == "oom")
    skipped_count = sum(1 for r in results if r["status"] == "skipped")
    load_err_count = sum(1 for r in results if r["status"] == "load_err")
    parts = [f"{ok_count} ok", f"{oom_count} OOM", f"{skipped_count} skipped"]
    if load_err_count:
        parts.append(f"{load_err_count} load errors")
    print(f"Summary: {', '.join(parts)} out of {len(results)} total")

    return 0


if __name__ == "__main__":
    exit(main())
