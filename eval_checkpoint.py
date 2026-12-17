#!/usr/bin/env python3
"""Re-evaluate a saved LoRA checkpoint on its run's held-out split, without training.

Rebuilds the model the way train.py does (base model + fresh LoRA + checkpoint
weights, as load_best_model_at_end does), then computes eval_loss in one or more modes:

  nocast  evaluate_trainer() with the bf16_full_eval cast off (matches mid-training eval)
  fixed   evaluate_trainer() exactly as train.py runs it
  legacy  plain trainer.evaluate() in Unsloth's post-train inference mode (the old bug)

Modes always run in that order because the bf16 cast permanently changes the LoRA
weights in memory. Only metrics are printed or saved, never sample text.

Usage:
  poetry run python3 eval_checkpoint.py output/<run> --checkpoint checkpoint-1360 \
      --modes nocast fixed legacy --out output/eval_checks/<name>.json
"""

import train  # Must come first: imports unsloth before transformers
import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from pipeline.model_config import CONFIG_FILENAME, load_config

MODES = ("nocast", "fixed", "legacy")


def load_checkpoint_model(checkpoint: Path, max_seq_length: int):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    cfg = json.loads((checkpoint / "adapter_config.json").read_text())
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model_name_or_path"],
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["r"],
        target_modules=cfg["target_modules"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias=cfg["bias"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    state = load_file(str(checkpoint / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, state)
    missing = [k for k in result.missing_keys if "lora_" in k]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch: {len(missing)} missing, "
            f"{len(result.unexpected_keys)} unexpected LoRA keys"
        )
    lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]
    if not lora_b or not all(p.detach().abs().sum() > 0 for p in lora_b):
        raise RuntimeError("LoRA B weights are zero: checkpoint was not applied")
    return model, tokenizer


def model_state(model, tokenizer) -> dict:
    return {
        "padding_side": tokenizer.padding_side,
        "generation_flag": any(
            "_flag_for_generation" in vars(m) for m in model.modules()
        ),
        "lora_dtypes": sorted(
            {str(p.dtype) for n, p in model.named_parameters() if "lora_" in n}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Re-evaluate a saved checkpoint")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", required=True, help="e.g. checkpoint-1360")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["fixed"])
    parser.add_argument("--limit", type=int, help="Only use the first N eval samples")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from trl import SFTConfig

    checkpoint = args.run_dir / "model" / "checkpoints" / args.checkpoint
    model_config = load_config(args.run_dir / CONFIG_FILENAME)
    info = json.loads((args.run_dir / "model" / "training_info.json").read_text())

    model, tokenizer = load_checkpoint_model(checkpoint, model_config.max_seq_length)
    train_ds, eval_ds = train.load_training_data(
        args.run_dir / "train.jsonl",
        tokenizer,
        model_config,
        completion_only_loss=model_config.completion_only_loss,
    )
    sizes = (len(train_ds), len(eval_ds))
    expected = (info["training_samples"], info["eval_samples"])
    if sizes != expected:
        raise RuntimeError(f"Split mismatch: rebuilt {sizes}, original {expected}")
    if args.limit:
        eval_ds = eval_ds.select(range(min(args.limit, len(eval_ds))))

    state = json.loads((checkpoint / "trainer_state.json").read_text())
    mid_training = next(
        (e["eval_loss"] for e in state["log_history"]
         if e.get("step") == state["global_step"] and "eval_loss" in e),
        None,
    )
    report = {
        "run": args.run_dir.name,
        "checkpoint": args.checkpoint,
        "eval_samples": len(eval_ds),
        "recorded_mid_training_eval_loss": mid_training,
        "recorded_final_eval_loss": info["eval_loss"],
        "modes": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    bf16 = torch.cuda.is_bf16_supported()
    with tempfile.TemporaryDirectory() as tmp:
        trainer = train.build_sft_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds.select(range(8)),
            eval_dataset=eval_ds,
            training_args=SFTConfig(
                output_dir=tmp,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=4,
                bf16=bf16,
                fp16=not bf16,
                max_length=model_config.max_seq_length,
                packing=False,
                report_to="none",
                seed=42,
            ),
        )
        full_eval = (trainer.args.bf16_full_eval, trainer.args.fp16_full_eval)

        for mode in (m for m in MODES if m in args.modes):
            print(f"\n=== Mode: {mode} ===", flush=True)
            if mode == "nocast":
                trainer.args.bf16_full_eval = trainer.args.fp16_full_eval = False
            else:
                trainer.args.bf16_full_eval, trainer.args.fp16_full_eval = full_eval

            start = time.time()
            if mode == "legacy":
                trainer.model.for_inference()
                tokenizer.padding_side = "left"
                metrics = trainer.evaluate()
            else:
                metrics = train.evaluate_trainer(trainer)
            report["modes"][mode] = {
                "eval_loss": metrics["eval_loss"],
                "seconds": round(time.time() - start, 1),
                "bf16_full_eval": trainer.args.bf16_full_eval,
                **model_state(trainer.model, tokenizer),
            }
            print(json.dumps(report["modes"][mode]), flush=True)
            args.out.write_text(json.dumps(report, indent=2))

    print("\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
