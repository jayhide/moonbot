# Moonbot - Discord Training Data Extractor

## Project Goal

Extract training data from Discord message exports to fine-tune an LLM to imitate the user's writing style. Each training sample contains context messages followed by the user's response.

## Architecture

```
moonbot/
├── extract_training_data.py       # Main extraction script
├── convert_to_training_format.py  # Convert to ShareGPT/ChatML format
├── train.py                       # Unsloth QLoRA fine-tuning script
├── train_queue.py                 # Batch training queue runner
├── eval_checkpoint.py             # Re-evaluate a saved checkpoint without training
├── eval_style.py                  # Compare generated replies with the user's real style
├── ROADMAP.md                     # Known weak points, planned improvements, results log
├── inference.py                   # Test fine-tuned model
├── preview_discord.py             # Preview model on real Discord exports
├── webapp/                        # React + FastAPI dashboard
│   ├── api/server.py              # FastAPI backend (GET /api/models)
│   ├── src/                       # React + TypeScript frontend
│   ├── vite.config.ts             # Vite config with /api proxy
│   └── package.json               # Node dependencies
├── pipeline/                      # Core data-processing library modules
│   ├── __init__.py
│   ├── config.py                  # Configuration (user ID, paths, settings)
│   ├── model_config.py            # Model config for training/inference consistency
│   ├── formatting.py              # Shared formatting utilities
│   ├── context.py                 # Shared context collection logic
│   └── sample.py                  # Two-form data model
├── pyproject.toml                 # Poetry dependencies
├── .gitignore                     # Ignores exports/, output/, tokens
├── README.md                      # User-facing documentation
├── CLAUDE.md                      # This file - project context for Claude
├── configs/                       # Model config presets for experiments
├── example_queue.json             # Example batch training queue
├── exports/                       # Discord JSON exports (gitignored)
└── output/
    ├── training_data.json         # Extracted training samples
    ├── train.jsonl                # ShareGPT format for fine-tuning
    ├── model_config.json          # Model config (copied to adapter dir)
    ├── queue_results.json         # Results from batch training queue
    └── model/                     # Fine-tuned model output (single runs)
        ├── adapter/               # LoRA adapter weights + model_config.json
        ├── merged/                # Merged model (optional)
        └── gguf/                  # GGUF export (optional)
    └── <run-name>/                # Output from batch queue runs
        ├── train.jsonl            # Training data for this run
        ├── model_config.json      # Config used for this run
        └── model/                 # Model output
```

## Training Data Format

Each sample represents one user message with its conversational context:

```json
{
  "id": "message_id",
  "channel_id": "channel_id",
  "channel_name": "general",
  "context": [
    {
      "author": "OtherUser",
      "author_id": "123",
      "content": "Message text [image]",
      "timestamp": "2025-01-15T10:30:00Z",
      "is_reply_target": false
    }
  ],
  "response": {
    "content": "User's response",
    "timestamp": "2025-01-15T10:31:00Z",
    "is_reply": true,
    "reply_to_id": "original_message_id"
  }
}
```

## Pipeline Package

The `pipeline/` package contains all shared data preparation and formatting library code. **See `pipeline/CLAUDE.md` for full API details** on data classes (`ConversationSample`, `PreparedSample`), bridge functions (`truncate_and_prepare`), formatting, context assembly, and model configuration.

The critical invariant: formatting and context assembly logic is shared between training and inference to prevent drift. Do not duplicate logic from these modules.

## Config-Driven Pipeline

The model config JSON is the **single source of truth** for all training and inference behavior. The lifecycle:

1. Create or edit a config preset in `configs/` (e.g. `configs/reply_anchored_max_fit.json`)
2. Pass it to `convert_to_training_format.py` → writes `output/train.jsonl` + `output/model_config.json`
3. `train.py` reads `output/model_config.json` for training settings → copies it to `output/model/adapter/model_config.json`
4. `inference.py` and `preview_discord.py` load `model_config.json` from the adapter directory

All settings — system prompt, context strategy, sequence length, generation params, format, etc. — flow from this single config file. Never hardcode settings in individual scripts. To add a new setting, add it to `ModelConfig` in `pipeline/model_config.py` with a default value, then reference it from the config JSON.

## Running the Extraction

`extract_training_data.py` is the first pipeline stage. It loads all Discord JSON exports, groups messages by channel, and scans for messages from the target user. For each one, it collects preceding context messages (up to `config.CONTEXT_WINDOW`), plus reply-anchored context for replies. Messages are filtered out if they're empty, non-default type, duplicates, contain URLs (if enabled), exceed the max response time gap, or have >70% low-quality context. Output is written to `output/training_data.json` as `ConversationSample` objects.

```bash
poetry run python3 extract_training_data.py
# Options:
#   --max-response-time MINUTES   Filter out slow responses
```

Output shows:
- Files loaded
- Samples extracted
- Skipped messages (empty, wrong type, duplicates, URLs, slow responses, low-quality context)
- Statistics (total samples, replies, avg context length)

## Fine-Tuning Pipeline

### Hardware Requirements
- **GPU**: NVIDIA RTX 5070 Ti (16GB VRAM) or similar
- **Method**: QLoRA (4-bit quantization + LoRA adapters)
- **Base Model**: Mistral 7B Instruct v0.3 (or Llama 3.1 8B)

### Step 1: Convert Training Data
```bash
poetry run python3 convert_to_training_format.py configs/with_sysprompt.json
```

The config file (`model_config.json`) controls format, context size, model name, and all conversion settings. The `model_name` field determines which tokenizer to load for token-aware truncation.

The conversion pipeline: loads raw samples from `output/training_data.json`, optionally groups consecutive target-user messages into bursts (when `burst_window_seconds` is set), filters out empty/short/low-scoring responses, applies token-aware truncation (dropping context messages to fit `max_seq_length`), builds a user ID → display name map, serializes to ShareGPT or ChatML format, and writes `output/train.jsonl`. A `model_config.json` is saved alongside the output for training/inference consistency. Optional train/val split is supported.

### Step 2: Train Model (Single Run)
```bash
poetry run python3 train.py
# Options:
#   --model mistral-7b|llama-8b|llama-3b
#   --epochs 2                  Training epochs
#   --batch-size 4              Per-device batch size
#   --merge                     Merge LoRA after training
#   --export-gguf               Export to GGUF format
#   --wandb                     Enable W&B logging
```

### Step 3 (Alt): Batch Training Queue
For running multiple experiments unattended:
```bash
# Dry run - preview what would run
poetry run python3 train_queue.py example_queue.json --dry-run

# Run the queue
poetry run python3 train_queue.py example_queue.json

# Resume interrupted queue (skips completed runs)
poetry run python3 train_queue.py example_queue.json --resume
```

Queue file format (`example_queue.json`):
```json
{
  "defaults": {
    "model": "mistral-7b",
    "epochs": 2
  },
  "runs": [
    {
      "name": "mistral-with-sysprompt",
      "config": "configs/with_sysprompt.json"
    },
    {
      "name": "llama-8b-higher-lora",
      "model": "llama-8b",
      "config": "configs/no_sysprompt.json",
      "lora_r": 32,
      "lora_alpha": 32,
      "epochs": 3
    }
  ]
}
```

Each run gets its own output directory (`output/<run-name>/`) with training data, config, and model. Results are saved to `output/queue_results.json`.

### Re-evaluating a Checkpoint
`eval_checkpoint.py` recomputes held-out `eval_loss` for a saved checkpoint without retraining. It rebuilds the run's original eval split and prints metrics only, never sample text.
```bash
poetry run python3 eval_checkpoint.py output/<run-name> --checkpoint checkpoint-1360 \
    --out output/eval_checks/<name>.json
```
Any eval that runs after `trainer.train()` must go through `train.evaluate_trainer()`, not `trainer.evaluate()`: Unsloth leaves the model in left-padded inference mode, which inflates the loss.

### Measuring Style (`eval_style.py`)
Use this, not `eval_loss`, to compare how much models sound like the user.
```bash
# 1. Write one reply per held-out conversation (GPU, ~2s each)
poetry run python3 eval_style.py generate output/<run>/model/adapter --label <name> \
    [--temperature 1.0 --top-p 1.0 --min-p 0.05 --repetition-penalty 1.0] [--no-adapter]
# 2. Score every file in output/style_eval/ (CPU)
poetry run python3 eval_style.py score
```
`score` reports a real-vs-generated detector (AUC near 0.5 is best) and a user-vs-friends
yardstick (a small gap from real replies is best), after running known-case controls. Model
differences smaller than the real-vs-real range are noise. It doesn't check whether replies
make sense. Generated files contain private messages and stay in `output/`; `score` prints
aggregates only.

`score` also prints a habits table (reply length, very short replies, repeats, period endings,
capitals) next to the user's real figures. Read it alongside the AUCs: two settings can score
the same while failing in opposite ways. `generate` resumes an interrupted run when rerun with
the same settings, and `--seed` repeats a run to check that a difference isn't luck (seeds move
an AUC by about 0.02).

Sampling findings so far (details in `ROADMAP.md`): temperature 1.0 beats 0.7 on every seed, so
the bot's adapter config uses it. Keep `repetition_penalty` at 1.1: lowering it restores reply
length but adds sentence-final periods, which the detectors catch. `min_p` has no measurable
effect. Preset configs in `configs/` still default to temperature 0.7.

### Step 4: Preview on Real Conversations
```bash
# Preview model responses on Discord exports
poetry run python3 preview_discord.py exports/ --limit 10

# Dry run - see contexts without loading model
poetry run python3 preview_discord.py exports/ --dry-run --limit 10

# Compare multiple models from a training queue (side-by-side output)
poetry run python3 preview_discord.py exports/ --queue example_queue.json --limit 5
```

The preview script finds recent conversation points in Discord exports, filters out low-quality contexts (>70% media-only messages), and generates what the model would respond. Generation parameters default to values from `model_config.json` in the adapter directory.

**Comparison mode** (`--queue`): Loads each model from the queue sequentially, generates responses for the same conversation samples, then displays side-by-side results. Each model uses its own `model_config.json` from training. Models are unloaded between runs to manage GPU memory.

## Web Dashboard

Visual dashboard for browsing trained model runs and their configurations.

### Running the Dashboard
Two terminals needed:
```bash
# Terminal 1: FastAPI backend (from project root)
poetry run uvicorn webapp.api.server:app --reload --port 8000

# Terminal 2: Vite dev server
cd webapp && npm run dev
```
Open `http://localhost:5173` to view the dashboard.

### Architecture
- **Backend**: `webapp/api/server.py` — FastAPI, single `GET /api/models` endpoint. Imports `pipeline.model_config.load_config()` to resolve config defaults.
- **Frontend**: React + TypeScript + Tailwind CSS, built with Vite. `/api` requests are proxied to FastAPI during development.
- **Dependencies**: FastAPI/uvicorn in `[tool.poetry.group.web.dependencies]`, Node deps in `webapp/package.json`.

# Development Best Practices

## Dependencies & Running Commands
- **Poetry** manages all Python dependencies (`pyproject.toml`). Always use `poetry run` to execute Python scripts (e.g., `poetry run python3 train.py`, `poetry run python3 extract_training_data.py`). Dependencies are installed in the Poetry virtualenv, not globally.

## Claude Code Agent Usage
- Use model: "sonnet" for ALL spawned subagents (research, search, exploration). Only the main conversation uses opus.
- Use model: "haiku" for trivial lookups (single file search, simple questions).
- Reserve opus (main context) for synthesis, architectural decisions, and writing code.

## Data Privacy
- **This repo is public. Nothing belonging to other people in the Discord server may
  ever be pushed.** The exports contain messages written by friends who have not
  consented to publication. Their messages, usernames, display names, user IDs,
  avatars, attachments, and anything derived from them (training samples, logs,
  model outputs, evaluation transcripts, screenshots) must never appear in a
  tracked file, commit, PR, issue, or commit message. This applies even to short
  quotes used as examples — write synthetic ones instead.
- **Never commit personal identifiers.** Discord user IDs and tokens come from
  `.env` (`MOONBOT_USER_ID`, `MOONBOT_DISCORD_TOKEN`); see `.env.example`. Do not
  hardcode a real user ID, server/guild ID, or channel name in tracked files —
  tests use synthetic values. The repo owner's own display name and aliases (e.g.
  in `configs/*.json`) are the one permitted exception; no one else's are.
- **Training/experiment logs contain verbatim Discord messages.** `*.log`, `output/`,
  `outputs/`, and `exports/` are gitignored. Check `git status` before `git add -A`,
  and never bypass `.gitignore` with `git add -f` for those paths.
- **Training data contains private Discord messages and must NEVER leave the local environment.** Do not upload training data, model outputs, or dataset artifacts to any cloud service (W&B, HuggingFace Hub, etc.).
- W&B integration (`--wandb`) is permitted for logging **metrics and hyperparameters only**. Never enable dataset artifact logging or any feature that transmits training samples.
- Do not push fine-tuned models to public registries — they may memorize and reproduce private messages from other people.
- **When in doubt, do not commit.** If a file might contain other people's messages or identifiers, leave it untracked and ask.

## Documentation
- Keep CLAUDE.md files up-to-date with any major changes made to the codebase logic.
