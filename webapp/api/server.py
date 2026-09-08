"""FastAPI backend for the Moonbot dashboard.

Scans the output/ directory for trained model runs and serves their
configuration and training metadata as JSON.  Also provides endpoints for
fetching random training samples and running inference comparisons via SSE.
"""

import asyncio
import json
import logging
import random
import sys
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

try:
    import orjson

    def _json_load(f):
        return orjson.loads(f.read())
except ImportError:
    def _json_load(f):
        return json.load(f)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("moonbot.api")

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Add project root to path so we can import pipeline
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.model_config import load_config
from pipeline.sample import ConversationSample, truncate_and_prepare
from pipeline import config as pipeline_config
from extract_training_data import load_exports, extract_samples


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_training_data()
    yield
    # Cleanup: unload cached model on shutdown
    try:
        import inference as inf
        if inf._model_cache is not None:
            inf._model_cache.unload()
    except Exception:
        pass


app = FastAPI(title="Moonbot Dashboard API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Lock to prevent concurrent inference (single GPU)
_inference_lock = asyncio.Lock()

# Auto-unload model after this many seconds of inactivity
MODEL_IDLE_TIMEOUT_SECONDS = 300  # 5 minutes

_last_inference_time: float = 0
_idle_timer_task: asyncio.Task | None = None


async def _idle_unload_callback():
    """Background task: unload model after idle timeout."""
    global _idle_timer_task
    try:
        await asyncio.sleep(MODEL_IDLE_TIMEOUT_SECONDS)
        async with _inference_lock:
            if time.time() - _last_inference_time >= MODEL_IDLE_TIMEOUT_SECONDS:
                import inference as inf
                cache = inf.get_model_cache()
                if cache.is_loaded():
                    logger.info("Auto-unloading model after %ds idle", MODEL_IDLE_TIMEOUT_SECONDS)
                    cache.unload()
    except asyncio.CancelledError:
        pass
    finally:
        _idle_timer_task = None


def _reset_idle_timer():
    """Update last inference time and (re)start the idle unload timer."""
    global _last_inference_time, _idle_timer_task
    _last_inference_time = time.time()
    if _idle_timer_task is not None:
        _idle_timer_task.cancel()
    _idle_timer_task = asyncio.create_task(_idle_unload_callback())


OUTPUT_DIR = PROJECT_ROOT / "output"


def load_training_info(run_dir: Path) -> dict | None:
    """Load and normalize training_info.json from either format."""
    info_path = run_dir / "model" / "training_info.json"
    if not info_path.exists():
        return None

    with open(info_path) as f:
        raw = json.load(f)

    # Normalize: newer format nests details inside "training_config"
    tc = raw.get("training_config", {})

    return {
        "base_model": raw.get("base_model"),
        "training_samples": raw.get("training_samples"),
        "eval_samples": raw.get("eval_samples"),
        "final_loss": raw.get("final_loss"),
        "tail_loss": raw.get("tail_loss"),
        "eval_loss": raw.get("eval_loss"),
        "perplexity": raw.get("perplexity"),
        "best_eval_loss": raw.get("best_eval_loss"),
        "overfitting_gap": raw.get("overfitting_gap"),
        "stopped_early": raw.get("stopped_early"),
        "epochs_completed": raw.get("epochs_completed"),
        "epochs": tc.get("epochs") or raw.get("epochs"),
        "batch_size": tc.get("batch_size"),
        "learning_rate": tc.get("lr"),
        "warmup_ratio": tc.get("warmup_ratio"),
        "duration_seconds": raw.get("duration_seconds"),
        "peak_gpu_memory_gb": raw.get("peak_gpu_memory_gb"),
        "started_at": raw.get("started_at"),
        "ended_at": raw.get("ended_at"),
    }


def load_lora_config(run_dir: Path) -> dict | None:
    """Load LoRA adapter config if present."""
    adapter_path = run_dir / "model" / "adapter" / "adapter_config.json"
    if not adapter_path.exists():
        return None

    with open(adapter_path) as f:
        raw = json.load(f)

    return {
        "r": raw.get("r"),
        "lora_alpha": raw.get("lora_alpha"),
        "lora_dropout": raw.get("lora_dropout"),
        "target_modules": raw.get("target_modules"),
        "base_model_name_or_path": raw.get("base_model_name_or_path"),
    }


def get_training_data_size(run_dir: Path) -> int | None:
    """Get the size of train.jsonl in bytes."""
    data_path = run_dir / "train.jsonl"
    if not data_path.exists():
        return None
    return data_path.stat().st_size


_training_data: list[dict] = []
_training_data_index: dict[str, dict] = {}

_unseen_data: list[dict] = []
_unseen_data_index: dict[str, dict] = {}


def _load_training_data() -> list[dict]:
    """Load and cache training_data.json with an ID index for O(1) lookup."""
    global _training_data, _training_data_index
    if _training_data:
        return _training_data

    data_path = OUTPUT_DIR / pipeline_config.OUTPUT_FILE
    if not data_path.exists():
        return []

    logger.info("Loading training data from %s ...", data_path)
    with open(data_path, "rb") as f:
        raw = _json_load(f)

    # training_data.json wraps samples in a dict with metadata
    samples = raw["samples"] if isinstance(raw, dict) and "samples" in raw else raw
    _training_data = samples
    _training_data_index = {s["id"]: s for s in samples}
    logger.info("Loaded %d training samples.", len(samples))
    return _training_data


UNSEEN_EXPORTS_DIR = PROJECT_ROOT / "exports" / "unseen_exports"


def _load_unseen_data() -> list[dict]:
    """Load and cache unseen samples from exports/unseen_exports/."""
    global _unseen_data, _unseen_data_index
    if _unseen_data:
        return _unseen_data

    if not UNSEEN_EXPORTS_DIR.exists():
        logger.warning("Unseen exports dir not found: %s", UNSEEN_EXPORTS_DIR)
        return []

    logger.info("Loading unseen exports from %s ...", UNSEEN_EXPORTS_DIR)
    messages = load_exports(str(UNSEEN_EXPORTS_DIR))
    samples, stats = extract_samples(
        messages,
        user_id=pipeline_config.USER_ID,
        context_window=pipeline_config.CONTEXT_WINDOW,
        exclude_bots=pipeline_config.EXCLUDE_BOTS,
    )
    sample_dicts = [s.to_dict() for s in samples]
    _unseen_data = sample_dicts
    _unseen_data_index = {s["id"]: s for s in sample_dicts}
    logger.info("Loaded %d unseen samples. Stats: %s", len(sample_dicts), stats)
    return _unseen_data


def _find_sample(sample_id: str) -> dict | None:
    """Look up a sample by ID in training data, then unseen data."""
    _load_training_data()
    sample = _training_data_index.get(sample_id)
    if sample is not None:
        return sample
    _load_unseen_data()
    return _unseen_data_index.get(sample_id)


@app.get("/api/models")
def list_models() -> list[dict]:
    """Return metadata for all model runs in output/."""
    runs = []

    for run_dir in sorted(OUTPUT_DIR.iterdir()):
        if not run_dir.is_dir():
            continue

        config_path = run_dir / "model_config.json"
        if not config_path.exists():
            continue

        # Use pipeline's load_config to get defaults for missing fields
        config = load_config(config_path)
        config_dict = asdict(config)
        # Exclude name_map (contains Discord user IDs)
        config_dict.pop("name_map", None)

        adapter_exists = (run_dir / "model" / "adapter" / "adapter_model.safetensors").exists()

        runs.append({
            "name": run_dir.name,
            "status": "complete" if adapter_exists else "incomplete",
            "model_config": config_dict,
            "lora_config": load_lora_config(run_dir),
            "training_info": load_training_info(run_dir),
            "training_data_size_bytes": get_training_data_size(run_dir),
        })

    return runs


def _sample_fields(s: dict) -> dict:
    """Extract only the fields the frontend needs from a sample dict."""
    return {
        "id": s["id"],
        "channel_name": s.get("channel_name", ""),
        "context": s.get("context", []),
        "response": s.get("response"),
        "reply_context": s.get("reply_context"),
    }


@app.get("/api/samples")
def get_samples(n: int = Query(default=20, ge=1, le=100)) -> list[dict]:
    """Return n randomly-selected training samples."""
    data = _load_training_data()
    if not data:
        return []

    selected = random.sample(data, min(n, len(data)))
    return [_sample_fields(s) for s in selected]


@app.get("/api/unseen-samples")
def get_unseen_samples(n: int = Query(default=20, ge=1, le=100)) -> list[dict]:
    """Return n randomly-selected unseen samples from exports/unseen_exports/."""
    data = _load_unseen_data()
    if not data:
        return []

    selected = random.sample(data, min(n, len(data)))
    return [_sample_fields(s) for s in selected]


def _sse_event(event: str, data: dict) -> str:
    """Format a single SSE event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _run_inference_stream(model_names: list[str], sample_dict: dict):
    """Generator that yields SSE events for an inference comparison job."""
    # Import inference lazily (heavy dependencies: torch, transformers)
    import inference as inf

    sample = ConversationSample.from_dict(sample_dict)
    ground_truth = sample.response.content if sample.response else "(none)"
    total = len(model_names)
    loop = asyncio.get_event_loop()

    logger.info("=== Inference comparison: sample=%s, models=%s ===", sample.id, model_names)
    logger.info("Ground truth: %r", ground_truth[:200])

    cache = inf.get_model_cache()

    for i, name in enumerate(model_names):
        adapter_path = OUTPUT_DIR / name / "model" / "adapter"
        if not adapter_path.exists():
            yield _sse_event("error", {
                "model": name,
                "message": f"Adapter not found at {adapter_path}",
            })
            continue

        try:
            # Resolve base model and determine loading phase
            base_model_id = inf.resolve_base_model_id(adapter_path)
            needs_base_load = not cache.base_loaded(base_model_id)

            yield _sse_event("status", {
                "phase": "loading_base" if needs_base_load else "loading_adapter",
                "model": name,
                "model_index": i,
                "total": total,
            })
            model, tokenizer, model_config = await loop.run_in_executor(
                None, cache.load_adapter, adapter_path, base_model_id
            )

            # Prepare sample for this model's config
            # Set response to None so truncate_and_prepare uses inference headroom
            inference_sample = ConversationSample(
                id=sample.id,
                channel_id=sample.channel_id,
                channel_name=sample.channel_name,
                context=sample.context,
                response=None,
                reply_context=sample.reply_context,
            )
            prepared, dropped, over = truncate_and_prepare(
                inference_sample,
                model_config,
                tokenizer,
                model_config.max_seq_length,
                user_id=pipeline_config.USER_ID,
            )
            logger.info(
                "[%s] Prepared: response=%r, prompt_len=%d, dropped=%d, over=%s",
                name, prepared.response, len(prepared.prompt), dropped, over,
            )

            # Generate
            yield _sse_event("status", {
                "phase": "generating",
                "model": name,
                "model_index": i,
                "total": total,
            })
            def _generate(m=model, t=tokenizer, p=prepared, c=model_config):
                return inf.generate_response(m, t, p, model_config=c)
            result = await loop.run_in_executor(None, _generate)

            generated = result.response
            match = generated.strip() == ground_truth.strip()
            logger.info("[%s] Generated: %r", name, generated[:200])
            if match:
                logger.warning("[%s] EXACT MATCH with ground truth!", name)

            yield _sse_event("result", {
                "model": name,
                "response": generated,
                "prompt": result.prompt,
            })
        except Exception as e:
            yield _sse_event("error", {
                "model": name,
                "message": str(e),
                "traceback": traceback.format_exc(),
            })

    _reset_idle_timer()
    yield _sse_event("done", {})


@app.get("/api/compare")
async def compare(
    models: str = Query(..., description="Comma-separated run names"),
    sample_id: str = Query(..., description="Sample ID from training data"),
):
    """Run inference comparison via SSE stream."""
    if _inference_lock.locked():
        raise HTTPException(409, "Another inference job is already running")

    model_names = [m.strip() for m in models.split(",") if m.strip()]
    if not model_names:
        raise HTTPException(400, "No model names provided")

    # Find sample via O(1) index lookup (checks training then unseen)
    sample_dict = _find_sample(sample_id)
    if sample_dict is None:
        raise HTTPException(404, f"Sample {sample_id} not found")

    async def stream():
        async with _inference_lock:
            async for event in _run_inference_stream(model_names, sample_dict):
                yield event

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/unload")
async def unload_cached_model():
    """Unload cached model to free GPU memory."""
    if _inference_lock.locked():
        raise HTTPException(409, "Inference in progress")
    async with _inference_lock:
        import inference as inf
        cache = inf.get_model_cache()
        if cache.is_loaded():
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, cache.unload)
            return {"status": "unloaded"}
        return {"status": "already_unloaded"}


class CompareRequest(BaseModel):
    models: list[str]
    sample_id: str
    context_override: list[dict]


@app.post("/api/compare")
async def compare_post(req: CompareRequest):
    """Run inference comparison with custom context via SSE stream."""
    if _inference_lock.locked():
        raise HTTPException(409, "Another inference job is already running")

    model_names = [m.strip() for m in req.models if m.strip()]
    if not model_names:
        raise HTTPException(400, "No model names provided")

    sample_dict = _find_sample(req.sample_id)
    if sample_dict is None:
        raise HTTPException(404, f"Sample {req.sample_id} not found")

    # Replace context with the override
    sample_dict = {**sample_dict, "context": req.context_override}

    async def stream():
        async with _inference_lock:
            async for event in _run_inference_stream(model_names, sample_dict):
                yield event

    return StreamingResponse(stream(), media_type="text/event-stream")
