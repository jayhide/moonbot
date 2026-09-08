#!/usr/bin/env bash
# Train three reply prediction models with different activity feature strategies.
# Each model is saved to reply_prediction/models/<strategy>/.

set -euo pipefail

STRATEGIES=("none" "msgcount" "time")
CONFIGS=("reply_prediction/configs/activity_none.json" "reply_prediction/configs/activity_msgcount.json" "reply_prediction/configs/activity_time.json")

for i in "${!STRATEGIES[@]}"; do
    strategy="${STRATEGIES[$i]}"
    config="${CONFIGS[$i]}"
    dest="reply_prediction/models/${strategy}"

    echo ""
    echo "========================================"
    echo "  Strategy: ${strategy}"
    echo "  Config:   ${config}"
    echo "  Output:   ${dest}"
    echo "========================================"
    echo ""

    # Extract features (overwrites reply_prediction/features/)
    poetry run python3 -m reply_prediction.extract_features --config "$config"

    # Train model (overwrites reply_prediction/models/)
    poetry run python3 -m reply_prediction.train

    # Copy trained model to strategy-specific directory
    rm -rf "$dest"
    mkdir -p "$dest"
    cp reply_prediction/models/xgb_model.json reply_prediction/models/label_encoders.pkl reply_prediction/models/train_metadata.json reply_prediction/models/reply_config.json "$dest/"

    echo ""
    echo ">>> Saved ${strategy} model to ${dest}"
    echo ""
done

echo ""
echo "========================================"
echo "  All three models trained!"
echo "========================================"
echo ""
echo "Model directories:"
for strategy in "${STRATEGIES[@]}"; do
    echo "  reply_prediction/models/${strategy}/"
done
