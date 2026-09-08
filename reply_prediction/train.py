#!/usr/bin/env python3
"""Train XGBoost reply prediction model.

Loads features/labels from extract_features.py output, trains an XGBClassifier
with early stopping, and prints evaluation metrics + feature importances.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from reply_prediction.reply_config import (
    CONFIG_FILENAME,
    ReplyConfig,
    load_config,
    save_config,
)


def main():
    parser = argparse.ArgumentParser(description="Train reply prediction model")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to reply_config.json (default: features/reply_config.json)")
    parser.add_argument("--test-size", type=float, default=None,
                        help="Test split ratio (overrides config)")
    parser.add_argument("--max-depth", type=int, default=None,
                        help="XGBoost max depth (overrides config)")
    parser.add_argument("--n-estimators", type=int, default=None,
                        help="Number of boosting rounds (overrides config)")
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Learning rate (overrides config)")
    parser.add_argument("--early-stopping", type=int, default=None,
                        help="Early stopping rounds (overrides config)")
    args = parser.parse_args()

    features_dir = Path(__file__).parent / "features"
    models_dir = Path(__file__).parent / "models"

    # Load config: explicit path > features dir > defaults
    if args.config:
        cfg = load_config(Path(args.config))
        print(f"Loaded config from {args.config}")
    else:
        cfg = load_config(features_dir / CONFIG_FILENAME)
        if (features_dir / CONFIG_FILENAME).exists():
            print(f"Loaded config from {features_dir / CONFIG_FILENAME}")

    # Apply CLI overrides
    if args.test_size is not None:
        cfg.test_size = args.test_size
    if args.max_depth is not None:
        cfg.max_depth = args.max_depth
    if args.n_estimators is not None:
        cfg.n_estimators = args.n_estimators
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.early_stopping is not None:
        cfg.early_stopping = args.early_stopping

    # Load data
    print("Loading features...")
    features = np.load(features_dir / "features.npy")
    labels = np.load(features_dir / "labels.npy")

    with open(features_dir / "feature_names.json") as f:
        feature_names = json.load(f)

    with open(features_dir / "metadata.json") as f:
        metadata = json.load(f)

    print(f"  Samples: {len(labels)}")
    print(f"  Features: {features.shape[1]}")
    print(f"  Positive ratio: {metadata['positive_ratio']:.1%}")
    print()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels,
        test_size=cfg.test_size,
        stratify=labels,
        random_state=42,
    )
    print(f"Train: {len(y_train)} ({y_train.sum()} positive, "
          f"{len(y_train) - y_train.sum()} negative)")
    print(f"Test:  {len(y_test)} ({y_test.sum()} positive, "
          f"{len(y_test) - y_test.sum()} negative)")
    print()

    # Class imbalance weight
    neg_count = int((labels == 0).sum())
    pos_count = int((labels == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)
    print(f"scale_pos_weight: {scale_pos_weight:.2f}")

    # Train
    print("\nTraining XGBoost...")
    model = XGBClassifier(
        max_depth=cfg.max_depth,
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=cfg.early_stopping,
        random_state=42,
        verbosity=1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=True,
    )

    best_iteration = model.best_iteration
    print(f"\nBest iteration: {best_iteration}")

    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)

    print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1:        {f1_score(y_test, y_pred):.4f}")
    print(f"AUC-PR:    {average_precision_score(y_test, y_proba):.4f}")

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  TN={cm[0][0]:>6}  FP={cm[0][1]:>6}")
    print(f"  FN={cm[1][0]:>6}  TP={cm[1][1]:>6}")

    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["no_reply", "reply"]))

    # Feature importances (top 20)
    print("Top 20 Feature Importances:")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    for rank, idx in enumerate(indices[:20], 1):
        name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        print(f"  {rank:>2}. {name:<35} {importances[idx]:.4f}")

    # Save model
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "xgb_model.json"
    model.save_model(str(model_path))
    print(f"\nModel saved to {model_path}")

    # Save training metadata (computed results only — params are in reply_config.json)
    train_meta = {
        "best_iteration": int(best_iteration),
        "n_estimators_used": int(model.best_iteration + 1),
        "scale_pos_weight": scale_pos_weight,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "auc_pr": float(average_precision_score(y_test, y_proba)),
    }
    with open(models_dir / "train_metadata.json", "w") as f:
        json.dump(train_meta, f, indent=2)
    print(f"Training metadata saved to {models_dir / 'train_metadata.json'}")

    # Save config alongside model
    save_config(cfg, models_dir / CONFIG_FILENAME)
    print(f"Config saved to {models_dir / CONFIG_FILENAME}")


if __name__ == "__main__":
    main()
