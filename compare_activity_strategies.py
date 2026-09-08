#!/usr/bin/env python3
"""Compare reply prediction models across activity feature strategies.

Runs extract_features + train for each strategy config, saves results,
and prints a comparison table at the end.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

CONFIGS = [
    ("message_count", "reply_prediction/configs/activity_msgcount.json"),
    ("time_based", "reply_prediction/configs/activity_time.json"),
    ("none", "reply_prediction/configs/activity_none.json"),
]

FEATURES_DIR = Path("reply_prediction/features")
MODELS_DIR = Path("reply_prediction/models")
RESULTS_DIR = Path("output/activity_comparison")


def run_step(label: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}\n")
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        print(f"FAILED: {label}")
        sys.exit(1)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for name, config_path in CONFIGS:
        run_dir = RESULTS_DIR / name
        run_dir.mkdir(parents=True, exist_ok=True)

        # Extract features
        run_step(
            f"[{name}] Extracting features",
            [sys.executable, "-m", "reply_prediction.extract_features",
             "--config", config_path],
        )

        # Train model
        run_step(
            f"[{name}] Training model",
            [sys.executable, "-m", "reply_prediction.train",
             "--config", config_path],
        )

        # Copy results
        for src in [
            MODELS_DIR / "train_metadata.json",
            MODELS_DIR / "reply_config.json",
            FEATURES_DIR / "feature_names.json",
            FEATURES_DIR / "metadata.json",
        ]:
            if src.exists():
                shutil.copy2(src, run_dir / src.name)

        # Load metrics
        meta_path = run_dir / "train_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                all_results[name] = json.load(f)

        print(f"\n[{name}] Results saved to {run_dir}/")

    # Print comparison table
    print("\n\n" + "=" * 70)
    print("  COMPARISON: Activity Feature Strategies")
    print("=" * 70)

    metrics = ["accuracy", "precision", "recall", "f1", "auc_pr",
               "best_iteration", "n_estimators_used"]
    header = f"{'Metric':<22}" + "".join(f"{name:>16}" for name in all_results)
    print(f"\n{header}")
    print("-" * len(header))

    for metric in metrics:
        row = f"{metric:<22}"
        for name in all_results:
            val = all_results[name].get(metric, "N/A")
            if isinstance(val, float):
                row += f"{val:>16.4f}"
            else:
                row += f"{val:>16}"
        print(row)

    # Highlight best AUC-PR
    if all_results:
        best = max(all_results, key=lambda n: all_results[n].get("auc_pr", 0))
        print(f"\nBest AUC-PR: {best} ({all_results[best]['auc_pr']:.4f})")

    # Save comparison
    with open(RESULTS_DIR / "comparison.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull comparison saved to {RESULTS_DIR / 'comparison.json'}")


if __name__ == "__main__":
    main()
