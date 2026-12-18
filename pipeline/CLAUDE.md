# Pipeline Package — Internal Reference

Core data-processing library for Discord training data extraction. All modules here are imported by the top-level scripts; none are entry points themselves.

## Shared Formatting (`formatting.py`)

**All message formatting logic lives here** and is imported by both training (`extract_training_data.py`, `convert_to_training_format.py`) and inference (`preview_discord.py`) code.

This ensures consistency between what the model learns and what it sees at inference time. Key shared functions:
- `format_context_line(author, content, is_reply_target)` - formats "Author: content" with optional `[replying to]` prefix
- `format_message_content(message)` - combines text content with attachment indicators
- `is_low_quality_context(content)` - detects media-only or URL-only messages
- `contains_url(content)` - checks if content contains any URLs or hyperlinks
- `get_author_name(message)`, `get_author_id(message)`, `get_attachment_indicators(message)`, `is_bot(message)` - message parsing utilities
- `format_context_messages(context, user_id, display_name, name_map)` - formats a list of `ContextMessage` objects into newline-joined prompt lines. When `user_id`/`display_name` are provided, substitutes the target user's name. When `name_map` (dict of user ID → display name) is provided, substitutes other users' names for consistency between training and inference.
- `format_prompt(context_text, model_config, channel_name=None)` - assembles the full structured user prompt by delegating to `model_config.render_prompt()`. Takes pre-formatted context lines, not raw message objects.

**Do not duplicate this logic.** If you need to change how messages are formatted, update `formatting.py` so both training and inference stay aligned.

## Shared Context Assembly (`context.py`)

**All context collection logic lives here** and is imported by both training (`extract_training_data.py`) and inference (`preview_discord.py`) code.

This ensures the algorithm for selecting which messages appear in context is identical between training and inference. Key shared functions:
- `collect_context(messages, end_idx, window, ...)` - walks backwards through messages, filters by type/bot status, handles reply targets. Reply target (if found via `message_lookup`) is prepended and **does not count** toward the `window` limit.
- `collect_reply_anchored_context(messages, reply_target_idx, window, exclude_bots)` - collects context anchored around a reply target message (target is last message in returned context, no `is_reply_target` marker)
- `build_context_message(message, is_reply_target)` - builds a `ContextMessage` from a raw Discord message dict
- `is_valid_message_type(msg)` - checks for Default/Reply types
- `get_reply_target_id(msg)` - extracts reply reference ID
- `is_low_quality_context_window(context)` - checks if >70% of `ContextMessage` objects are low quality

Key constants:
- `VALID_MESSAGE_TYPES = ("Default", "Reply")`
- `LOW_QUALITY_THRESHOLD = 0.7`

**Do not duplicate this logic.** If you need to change how context is collected, update `context.py` so both training and inference stay aligned.

## Two-Form Data Model (`sample.py`)

**All data classes and the bridge between extraction and model formatting live here.**

The pipeline uses two representations for each data point:

1. **`ConversationSample`** — model-agnostic. Holds the raw extracted data: `ContextMessage` objects, a `Response`, channel info. This is what `extract_training_data.py` produces and what gets serialized to `training_data.json`. Can round-trip via `to_dict()` / `from_dict()`.

2. **`PreparedSample`** — model-specific. Holds the fully rendered `prompt` string and optional `response` string, ready for tokenization. Produced by `truncate_and_prepare()`. Serializes to training formats via `to_sharegpt()` / `to_chatml()`. Also provides `to_messages()` which returns chat-format dicts (`[{"role":"user",...}]` for inference, with assistant turn appended for training) — used by `count_prepared_tokens()` for tokenization.

Key data classes:
- `ContextMessage(author, author_id, content, timestamp, is_reply_target=False)` — single context message, shared by `context.py` and `formatting.py`
- `Response(content, timestamp, is_reply=False, reply_to_id=None)` — the target user's response
- `ConversationSample(id, channel_id, channel_name, context, response=None, reply_context=None)` — `response` is `None` for inference-only samples. `reply_context` is populated at extraction time for reply messages where the target is found in the same channel; used when `ModelConfig.reply_context_mode == "reply_anchored"`
- `PreparedSample(prompt, response=None, channel_name="")` — `response` is `None` for inference

Bridge functions:
- `truncate_and_prepare(sample, model_config, tokenizer, max_seq_length, user_id=None) -> tuple[PreparedSample, int, bool]` — the **single entry point** for both training and inference. Iteratively drops context messages until the tokenized sample fits within the token limit. For inference samples (`response is None`), the effective limit is `max_seq_length - model_config.inference_headroom`, reserving space for generation. Training samples use the full `max_seq_length`. Returns `(prepared_sample, messages_dropped, still_over_limit)`.
- `count_prepared_tokens(prepared, tokenizer) -> int` — counts tokens for a `PreparedSample` using `tokenizer.apply_chat_template()`.
- `extract_chat_messages(example) -> list[dict]` — normalizes a ShareGPT (`conversations`) or ChatML (`messages`) record into `[{"role": ..., "content": ...}]` messages.
- `tokenize_for_sft(example, tokenizer, max_seq_length, completion_only_loss=True) -> dict` — tokenizes a ShareGPT/ChatML example via `tokenizer.apply_chat_template(tokenize=True)` and returns `{"input_ids", "attention_mask", "labels"}`. When `completion_only_loss=True`, non-assistant tokens are masked with `IGNORE_INDEX` (`-100`) so cross-entropy loss is computed strictly on assistant response tokens (including EOS).
- `_prepare_sample(sample, model_config, user_id=None)` — **internal**. Trims context to `model_config.context_messages`, formats via `formatting.py`, renders prompt via `model_config.render_prompt()`. Called by `truncate_and_prepare`; not for direct use by scripts. When context is empty after trimming, uses `"[conversation start]"` as fallback text.

### Staleness Filtering

`truncate_and_prepare` applies staleness filtering via `_filter_stale_context(context, cutoff_minutes)` before token truncation. Context messages older than `staleness_cutoff_minutes` before the last context message are dropped. **Fail-open policy**: messages with unparseable timestamps are kept. The last message is always preserved as the reference point.

### Context Strategy

Controlled by `ModelConfig.context_strategy`:
- `"fixed"` (default) — trims context to `context_messages` count, then token-truncates to fit `max_seq_length`
- `"max_fit"` — skips count trim entirely, lets token truncation determine how many messages fit

**Do not duplicate this logic.** `ContextMessage` is the shared type between `context.py`, `formatting.py`, and `sample.py`. If you need a new field on context messages, add it to `ContextMessage`.

## Model Configuration (`model_config.py`)

Settings like system prompts and generation parameters are managed here to ensure consistency between training and inference.

Key functions:
- `save_config(config, path)` — serializes a `ModelConfig` to JSON
- `load_config(path) -> ModelConfig` — deserializes from JSON, returns default config if file missing, ignores unknown fields
- `load_judgements(judgements_path) -> dict | None` — loads judgement scores from a JSON file (returns `scores` dict); returns `None` if path is `None` or file missing
- `get_hf_model_id(model_name)` — resolves a short name to its HuggingFace ID
- `load_tokenizer(model_name)` — loads a tokenizer by short name (cached via `@lru_cache`, no GPU required)

Key constants:
- `CONFIG_FILENAME = "model_config.json"` — standard config filename
- `DEFAULT_SYSTEM_PROMPT` — prompt template with `{name}`, `{conversation}`, and `{channel}` placeholders
- `MODEL_CONFIGS` — maps short model names (`"mistral-7b"`, `"llama-8b"`, `"llama-3b"`) to HuggingFace model IDs. Moved here from `train.py` to avoid importing `unsloth` at module level.

### Config File: `model_config.json`
```json
{
  "use_system_prompt": true,
  "system_prompt": "You are {name} in a Discord conversation. ...",
  "display_name": "User",
  "context_messages": 5,
  "reply_context_mode": "default",
  "context_strategy": "fixed",
  "format_type": "sharegpt",
  "min_response_length": 0,
  "judgements_path": null,
  "min_score": 3,
  "model_name": "mistral-7b",
  "max_seq_length": 512,
  "completion_only_loss": true,
  "inference_headroom": 0,
  "staleness_cutoff_minutes": 0,
  "temperature": 0.7,
  "max_tokens": 256,
  "top_p": 0.9,
  "repetition_penalty": 1.1,
  "min_p": 0.0,
  "burst_window_seconds": null,
  "burst_separator": "\n",
  "early_stopping_patience": 3,
  "eval_split": 0.1,
  "eval_steps": null,
  "name_map": {}
}
```

### Consecutive Post Grouping (Burst Mode)

The target user frequently breaks thoughts across multiple consecutive Discord messages. Burst mode groups these into single training samples so the model learns to produce complete thoughts.

Controlled by two config fields:
- `burst_window_seconds` — max seconds between consecutive messages to merge. `null` (default) = disabled. `120` = recommended (captures ~89% of consecutive gaps).
- `burst_separator` — string inserted between grouped messages (default `"\n"`).

Grouping happens at **conversion time** in `convert_to_training_format.py` (via `group_consecutive_samples()`), not at extraction time. This keeps `training_data.json` granular and allows experimenting with different windows/separators without re-extracting.

A message is considered consecutive if:
1. The last context message is from the target user (i.e., the previous message in the channel was theirs)
2. The time gap from the previous response is ≤ `burst_window_seconds`

Merged samples keep the first sample's context/reply_context, join non-empty response contents with the separator, and use the last message's timestamp. Empty messages within a burst are skipped.

At inference time, the model naturally generates the separator in its output. Display functions in `inference.py` and `preview_discord.py` split on newlines for readability.

### Judgement Filtering

When `judgements_path` is set, `convert_to_training_format.py` loads a judgements JSON file and filters training samples by score. Samples scoring below `min_score` are excluded. **Score 0 is a sentinel** — it means "unjudged" and the sample is always kept regardless of `min_score`.

### Inference Headroom
`inference_headroom` controls how many tokens to reserve for generation when truncating inference prompts:
- `0` — prompt can use the full `max_seq_length` (baseline, default)
- `256` — reserves 256 tokens for generation, prompt budget = `max_seq_length - 256`
- Applied automatically by `truncate_and_prepare()` when `sample.response is None`

### Prompt Rendering
`ModelConfig.render_prompt(conversation, channel_name=None)` replaces `{name}` → `display_name`, `{conversation}` → context text, `{channel}` → `channel_name`. If `channel_name` is not provided, `{channel}` is **left as a literal** in the output. When `use_system_prompt` is `False`, returns just the raw conversation text (ablation mode).

### Config Lifecycle
1. **Created**: By `convert_to_training_format.py` → saves to `output/model_config.json`
2. **Copied**: By `train.py` → copies to `output/model/adapter/model_config.json`
3. **Loaded**: By `inference.py` and `preview_discord.py` from the adapter directory

### Customizing Config
To use custom settings, create a `model_config.json` file and pass it to conversion:
```bash
python3 convert_to_training_format.py my_config.json
```

Or edit `output/model_config.json` before training.

## Configuration (`config.py`)

Project-level settings:
- `USER_ID` — Discord user ID to extract training data for. Read from the
  `MOONBOT_USER_ID` environment variable (or `.env`); never hardcoded, so the
  repo stays free of personal identifiers. The raw exports and every artifact
  built from them contain other people's messages and must never be committed
  (see the root `CLAUDE.md` "Data Privacy" section). Use `require_user_id()` to fail
  loudly when it is unset.
- `load_dotenv()` — loads `.env` into `os.environ`; called at import time here
  and reused by `bot/config.py` for token loading.
- `EXPORTS_DIR`, `OUTPUT_DIR` — directory paths
- `OUTPUT_FILE` — training data output filename (`"training_data.json"`)
- `CONTEXT_WINDOW` — extraction reservoir size (50 messages); the actual number used for training is controlled by `ModelConfig.context_messages`
- `EXCLUDE_BOTS` — whether to filter bot messages from context
- `FILTER_URLS` — whether to filter out responses containing URLs/hyperlinks
