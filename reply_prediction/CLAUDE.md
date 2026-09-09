# Reply Prediction Module

Lightweight binary classifier that predicts whether the user would reply to a given Discord message. Gates when to invoke the expensive fine-tuned LLM.

## Data Privacy

This repo is public. Discord exports and everything derived from them (features,
labels, logs, model outputs) contain messages and identifiers belonging to other
people in the server. None of that may ever be committed or pushed. See the
"Data Privacy" section of the root `CLAUDE.md` for the full rules.

## Architecture

XGBoost on hand-crafted scalar features + sentence embeddings (`all-MiniLM-L6-v2`).

```
reply_prediction/
├── reply_config.py        # ReplyConfig dataclass, load/save (like model_config.py)
├── extract_features.py    # Parse Discord exports → feature matrix + labels
├── train.py               # Train XGBoost, evaluate, save model
├── predict.py             # Load model + embedding model, score new messages
├── configs/               # ReplyConfig presets for experiments
│   ├── activity_msgcount.json  # message_count activity strategy
│   ├── activity_none.json      # no activity features (ablation)
│   └── activity_time.json      # time_based activity strategy
├── features/              # Extracted features (gitignored)
│   ├── features.npy       # Feature matrix (N × 781)
│   ├── labels.npy         # Label vector
│   ├── feature_names.json # Column names
│   ├── metadata.json      # Extraction stats
│   └── reply_config.json  # Config used during extraction
└── models/                # Saved models (gitignored)
    ├── xgb_model.json     # Trained XGBoost model (default/working model)
    ├── label_encoders.pkl # LabelEncoders for channel_id/author_id
    ├── train_metadata.json# Training metrics (computed results only)
    ├── reply_config.json  # Config used during training (loaded by predict.py)
    ├── none/              # Strategy-specific model (no activity features)
    ├── msgcount/          # Strategy-specific model (message_count)
    └── time/              # Strategy-specific model (time_based)
```

## Shared Code (DO NOT duplicate)

Imports from the parent project — do not reimplement:
- `extract_training_data.load_exports()` — loads Discord JSON exports, tags with `_channel_id`/`_channel_name`
- `formatting.get_author_id()`, `is_bot()`, `format_message_content()`, `contains_url()` — message parsing
- `config.USER_ID`, `config.EXPORTS_DIR`, `config.CONTEXT_WINDOW` — shared config

## Labeling Strategy

For each non-user, non-bot message at time T in a channel:
- **Label = 1** if the user posted a qualifying response in that channel within 10 minutes (configurable)
- **Label = 0** otherwise

**Qualifying responses** match the same filters as `extract_training_data.py`: Default/Reply type, non-empty text, no URLs. Channels where the user has never posted are skipped entirely.

Multiple messages before a user response all get labeled positive — this captures "the conversation drew the user in."

## Features (781 total)

### Scalar features (13)

| Feature | Type | Description |
|---------|------|-------------|
| `hour` | int 0-23 | Hour of day |
| `day_of_week` | int 0-6 | Day of week |
| `channel_id` | categorical | Label-encoded channel ID |
| `author_id` | categorical | Label-encoded message author ID |
| `msg_length` | int | Character length of message content |
| `has_attachments` | bool | Whether message has attachments/embeds/stickers |
| `user_mentioned` | bool | Whether the user is @mentioned |
| `name_mentioned` | bool | Whether the user's name is mentioned in text (without @ping) |
| `is_reply_to_user` | bool | Whether this is a Discord reply to the user |
| *activity feature 1* | varies | See Activity Feature Strategies below |
| *activity feature 2* | varies | See Activity Feature Strategies below |
| `context_msg_count` | int | Number of messages in the context window |
| `unique_authors_in_context` | int | Distinct authors in recent context |

### Activity Feature Strategies

Features at positions 9-10 are configurable via `activity_features` in `reply_config.json`. The model is retrained per-config, so the XGBoost model always matches its paired config.

| Strategy | Feature 9 | Feature 10 | Config params |
|----------|-----------|------------|---------------|
| `"message_count"` (default) | `msgs_since_channel` — messages since user's last post (int, capped at `msgs_since_cap`) | `user_recently_active` — binary 0/1 if user posted within `recent_active_window` seconds | `msgs_since_cap` (20), `recent_active_window` (1800) |
| `"time_based"` | `time_since_channel` — log1p(seconds) since user's last channel post (capped at `time_cap`) | `time_since_global` — log1p(seconds) since user's last post anywhere (capped at `time_cap`) | `time_cap` (604800) |
| `"none"` | 0 | 0 | — |

**Why `message_count` is the default**: The `time_based` features are confounded with user availability — the 10-minute reply window means positive samples overwhelmingly have the user recently active. The model learns "user is at their computer" rather than "this message is worth replying to." Message counts preserve the signal of "how much has happened since you were here" without directly encoding availability. The `none` strategy is for ablation to measure how much activity features matter at all.

Global timestamps for both strategies use a pre-sorted list with bisect lookup, giving accurate cross-channel timing regardless of channel processing order.

### Embedding features (768)

- **Trigger embedding** (384d): the message being evaluated
- **Context mean embedding** (384d): mean of last 5 context messages (zero vector if none)

Embeddings use `all-MiniLM-L6-v2` via `sentence-transformers`.

## Usage

### Step 1: Extract features
```bash
python -m reply_prediction.extract_features
# Options:
#   --config path/to/reply_config.json  Load config from file
#   --reply-window 600      Time window in seconds (overrides config)
#   --context-window 5      Context messages (overrides config)
#   --batch-size 256        Embedding batch size
```

### Step 2: Train model
```bash
python -m reply_prediction.train
# Options:
#   --config path/to/reply_config.json  Load config (default: features/reply_config.json)
#   --test-size 0.2         Test split ratio (overrides config)
#   --max-depth 6           XGBoost max depth (overrides config)
#   --n-estimators 200      Boosting rounds (overrides config)
#   --learning-rate 0.1     Learning rate (overrides config)
#   --early-stopping 20     Early stopping rounds (overrides config)
```

### Step 3: Use in code
```python
from reply_prediction.predict import ReplyPredictor

predictor = ReplyPredictor("reply_prediction/models")
prob = predictor.predict(
    message=msg_dict,                    # Discord message dict (export format)
    context=context_list,                # Preceding messages
    channel_id="123456",
    user_last_channel_time=dt,           # For time_based strategy
    user_last_global_time=dt,            # For time_based strategy
    msgs_since_user_last_channel=5,      # For message_count strategy
    user_recently_active_global=1,       # For message_count strategy
)
```

The predictor reads `activity_features` from its saved config and uses whichever params its strategy requires. All params have safe defaults so callers don't need to know the strategy.

## Config Lifecycle

Parameters (embedding model, time cap, reply window, context window, training hyperparams) are managed by `ReplyConfig` in `reply_config.py`, following the same pattern as the parent project's `model_config.py`.

```
reply_config.json ──→ extract_features.py ──→ features/reply_config.json
   (user file           (uses extraction         │
    or defaults)          params, saves)          ▼
                                              train.py ──→ models/reply_config.json
                                              (loads from      │
                                               features/,      ▼
                                               saves with   predict.py
                                               training     (loads from
                                               params)       models/)
```

If `models/reply_config.json` doesn't exist, `predict.py` uses defaults that match the original hardcoded values.

## Training Details

- **Classifier**: `XGBClassifier` with `scale_pos_weight` for class imbalance
- **Eval metric**: `aucpr` (area under precision-recall curve — better than AUC-ROC for imbalanced data)
- **Early stopping** on held-out validation set
- **Unseen categories**: mapped to `__unseen__` encoding at inference time

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Time window | 10 min default | Captures conversational replies without too many false positives |
| Label encoding | Sorted + `__unseen__` | Deterministic encoding, graceful handling of new channels/authors |
| Activity features | `message_count` default | Time-based features confound user availability with message quality; message counts decouple these |
| Activity strategies | 3 options | `message_count` (default), `time_based` (original), `none` (ablation) — compare via separate configs |
| Global timestamps | Bisect pre-pass | Pre-sort all user timestamps, bisect per sample — accurate cross-channel timing |
| Embedding dedup | Yes | Batch-embed unique texts only, map back — much faster on large exports |
| Context embedding | Mean pooling | Simple, effective; matches CONTEXT_WINDOW=5 from config |
