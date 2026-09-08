#!/usr/bin/env python3
"""LLM judge for scoring training sample coherence.

Loads a base model (no LoRA adapter) and evaluates each training sample
on a 1-5 coherence scale. Judgements are stored separately and applied
as a filter during data conversion.
"""

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

import unsloth  # noqa: F401  # Patches transformers before import
import torch

from pipeline.config import USER_ID
from pipeline.formatting import format_context_messages
from pipeline.model_config import MODEL_CONFIGS
from pipeline.sample import ConversationSample

MAX_SEQ_LENGTH = 2048
RESPONSE_PREFILL = '{"reasoning": "'

# ── Judging Prompt ───────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """\
You are evaluating training data quality for a language model fine-tune. \
Each sample contains a conversation context from a discord conversation among friends and the user's response. \
Rate how contextually appropriate the response is to the preceding messages. Low scores for non-sequitors, high scores for direct responses to others. \
The user is Moon, a nerdy lesbian who enjoys talking about League of Legends and other topics with her friends. She often uses emojis as responses or breaks up her sentences into multiple posts (so the response might be the beginning of a thought that will be continued next post).

Score 1-5:
1 = Completely unrelated. The response has no connection to the preceding messages (wrong conversation, non-sequitur, or context is missing/garbage).
2 = Weakly related. There's a vague topical connection but the response doesn't follow naturally from the preceding messages.
3 = Acceptable. The response is on-topic and is a clear response to the preceding messages, even if it branches out into tangentially related topics.
4 = Good. The response clearly follows from the preceding messages and feels like a natural continuation.
5 = Excellent. The response is a direct, engaged reply that strongly connects to the preceding messages.

Respond with JSON only: {"reasoning": "brief explanation", "score": N}\
"""


def build_judge_input(sample: dict, context_limit: int = None, display_name: str = "Moon") -> str:
    """Build the user message showing context and response for the judge.

    Uses pipeline formatting for consistent name substitution and
    [replying to] markers.

    Args:
        sample: Raw training sample dict
        context_limit: If set, only include the last N context messages
        display_name: Name to substitute for the target user (default: "User")
    """
    conv = ConversationSample.from_dict(sample)
    context = conv.context
    if context_limit is not None and context_limit > 0:
        context = context[-context_limit:]

    lines = []
    if context:
        lines.append("=== Conversation Context ===")
        context_text = format_context_messages(
            context, user_id=USER_ID, display_name=display_name,
        )
        lines.append(context_text)

    response = conv.response
    if response:
        reply_marker = " (reply)" if response.is_reply else ""
        lines.append(f"\n=== {display_name} Response{reply_marker} ===")
        lines.append(response.content)

    return "\n".join(lines)


def _truncate_judge_input(sample, tokenizer, max_new_tokens, context_limit=None):
    """Build judge input text, iteratively dropping context to fit token budget.

    Returns the user_content string with context truncated so the full
    chat-template prompt fits within MAX_SEQ_LENGTH - max_new_tokens.
    """
    token_budget = MAX_SEQ_LENGTH - max_new_tokens
    total_context = len(sample.get("context", []))
    limit = min(total_context, context_limit) if context_limit else total_context

    while True:
        user_content = build_judge_input(sample, context_limit=limit)
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        if len(tokenizer.encode(prompt)) <= token_budget or limit <= 1:
            return user_content
        limit -= 1


# ── Score Parsing ────────────────────────────────────────────

def parse_score(text: str) -> tuple[int, str]:
    """Parse score and reasoning from judge output.

    Layered fallback:
      1. JSON parse (clamps scores > 5 to 5)
      2. Regex for JSON-like pattern (clamps scores > 5 to 5)
      3. Partial score extraction from truncated JSON
      4. Truncation detection
      5. Find standalone digit 1-5
      6. Score 0 (unparseable)

    Returns:
        (score, reasoning) tuple. Score 0 means parse failure.
    """
    text = text.strip()

    # Try 1: Full JSON parse
    try:
        data = json.loads(text)
        score = int(data.get("score", 0))
        reasoning = str(data.get("reasoning", ""))
        if score >= 1:
            return min(score, 5), reasoning
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Try 2: Regex for JSON-like pattern (handles markdown fences, trailing text)
    # Score-first: {"score": N, "reasoning": "..."}
    json_match = re.search(r'\{\s*"score"\s*:\s*(\d+)\s*,\s*"reasoning"\s*:\s*"([^"]*)"\s*\}', text)
    if json_match:
        score = int(json_match.group(1))
        reasoning = json_match.group(2)
        if score >= 1:
            return min(score, 5), reasoning
    # Reasoning-first: {"reasoning": "...", "score": N}
    json_match = re.search(r'\{\s*"reasoning"\s*:\s*"([^"]*)"\s*,\s*"score"\s*:\s*(\d+)\s*\}', text)
    if json_match:
        score = int(json_match.group(2))
        reasoning = json_match.group(1)
        if score >= 1:
            return min(score, 5), reasoning

    # Try 3: Partial score extraction (truncated JSON with score field)
    score_match = re.search(r'"score"\s*:\s*(\d+)', text)
    if score_match:
        score = int(score_match.group(1))
        if score >= 1:
            reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', text)
            reasoning = reasoning_match.group(1) if reasoning_match else f"(partial parse: {text[:100]})"
            return min(score, 5), reasoning

    # Try 4: Truncation detection — output started but never closed
    if ('"reasoning"' in text or text.strip().startswith('{')) and '}' not in text:
        return 0, "(truncated)"

    # Try 5: Find standalone digit 1-5
    digit_match = re.search(r'\b([1-5])\b', text)
    if digit_match:
        return int(digit_match.group(1)), f"(parsed from raw output: {text[:100]})"

    # Try 6: Unparseable
    return 0, f"(unparseable: {text[:100]})"


# ── Model Loading ────────────────────────────────────────────

def load_base_model(model_name: str):
    """Load a base model in 4-bit quantization without LoRA.

    Uses Unsloth's FastLanguageModel for Flash Attention and optimized
    kernels, matching the loading pattern in train.py.

    Args:
        model_name: Short name from MODEL_CONFIGS (e.g. "mistral-7b")

    Returns:
        (model, tokenizer) tuple
    """
    from unsloth import FastLanguageModel

    model_cfg = MODEL_CONFIGS[model_name]
    hf_name = model_cfg["model_name"]
    print(f"Loading base model: {hf_name}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=hf_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    FastLanguageModel.for_inference(model)

    print(f"Model loaded on {model.device}")
    return model, tokenizer


# ── Judging Logic ────────────────────────────────────────────

def judge_sample(
    model,
    tokenizer,
    sample: dict,
    temperature: float = 0.1,
    max_new_tokens: int = 64,
    debug: bool = False,
    context_limit: int = None,
) -> tuple[int, str]:
    """Judge a single training sample.

    Args:
        model: Loaded base model
        tokenizer: Model tokenizer
        sample: Raw training sample dict from training_data.json
        temperature: Sampling temperature (low for consistency)
        max_new_tokens: Max tokens for judge response
        context_limit: If set, only include the last N context messages

    Returns:
        (score, reasoning) tuple
    """
    user_content = _truncate_judge_input(sample, tokenizer, max_new_tokens, context_limit)

    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ) + RESPONSE_PREFILL

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens, prepend the prefill
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response_text = RESPONSE_PREFILL + tokenizer.decode(new_tokens, skip_special_tokens=True)

    if debug:
        print(f"\n{'='*60}")
        print(f"DEBUG — Sample: {sample.get('id', '?')}")
        print(f"{'='*60}")
        print(f"PROMPT:\n{prompt}")
        print(f"\nRAW OUTPUT:\n{response_text}")
        print(f"{'='*60}\n")

    score, reasoning = parse_score(response_text)

    # Retry on truncation: fresh session with score-first JSON format
    if score == 0 and reasoning == "(truncated)":
        retry_messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        retry_prefill = '{"score": '
        retry_prompt = tokenizer.apply_chat_template(
            retry_messages, tokenize=False, add_generation_prompt=True,
        ) + retry_prefill
        retry_inputs = tokenizer(retry_prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            retry_outputs = model.generate(
                **retry_inputs,
                max_new_tokens=64,
                temperature=temperature,
                do_sample=temperature > 0,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

        retry_new_tokens = retry_outputs[0][retry_inputs["input_ids"].shape[1]:]
        retry_text = retry_prefill + tokenizer.decode(retry_new_tokens, skip_special_tokens=True)

        if debug:
            print(f"TRUNCATION RETRY OUTPUT:\n{retry_text}")
            print(f"{'='*60}\n")

        score, reasoning = parse_score(retry_text)

    return score, reasoning


def judge_batch(
    model,
    tokenizer,
    samples: list[dict],
    temperature: float = 0.1,
    max_new_tokens: int = 64,
    context_limit: int = None,
) -> list[tuple[str, int, str]]:
    """Judge a batch of training samples in a single model.generate() call.

    Args:
        model: Loaded base model
        tokenizer: Model tokenizer
        samples: List of raw training sample dicts
        temperature: Sampling temperature (low for consistency)
        max_new_tokens: Max tokens for judge response
        context_limit: If set, only include the last N context messages

    Returns:
        List of (sample_id, score, reasoning) tuples
    """
    # Build all prompts (with per-sample token-aware truncation)
    prompts = []
    for sample in samples:
        user_content = _truncate_judge_input(sample, tokenizer, max_new_tokens, context_limit)
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        ) + RESPONSE_PREFILL
        prompts.append(prompt)

    # Configure for batched generation (left-padding)
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Restore original padding side
    tokenizer.padding_side = original_padding_side

    # Decode each sample's new tokens, retrying truncated ones individually
    results = []
    for i, sample in enumerate(samples):
        sid = sample.get("id", "?")
        new_tokens = outputs[i][inputs["input_ids"].shape[1]:]
        response_text = RESPONSE_PREFILL + tokenizer.decode(new_tokens, skip_special_tokens=True)
        score, reasoning = parse_score(response_text)

        # Retry truncated outputs individually
        if score == 0 and reasoning == "(truncated)":
            score, reasoning = judge_sample(
                model, tokenizer, sample,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                context_limit=context_limit,
            )

        results.append((sid, score, reasoning))

    return results


# ── Output I/O ───────────────────────────────────────────────

def load_judgements(path: Path) -> dict:
    """Load existing judgements file, returning empty structure if not found."""
    if not path.exists():
        return {
            "model_used": "",
            "judge_date": "",
            "total_judged": 0,
            "parse_failures": 0,
            "score_distribution": {},
            "scores": {},
        }

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_judgements(data: dict, path: Path) -> None:
    """Atomically save judgements via temp-file rename."""
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write to temp file in same directory, then rename
    fd, tmp_path = tempfile.mkstemp(
        dir=path.parent, suffix=".tmp", prefix=".judgements_"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        # Clean up temp file on failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def rebuild_metadata(data: dict, model_name: str) -> None:
    """Rebuild metadata fields from the scores dict."""
    scores = data["scores"]
    dist = Counter(entry["score"] for entry in scores.values())
    data["model_used"] = model_name
    data["judge_date"] = str(date.today())
    data["total_judged"] = len(scores)
    data["parse_failures"] = dist.get(0, 0)
    data["score_distribution"] = {str(k): v for k, v in sorted(dist.items()) if k > 0}


# ── Main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="LLM judge for training data quality scoring"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mistral-7b",
        choices=list(MODEL_CONFIGS.keys()),
        help="Base model to use as judge (default: mistral-7b)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/training_data.json"),
        help="Path to training_data.json (default: output/training_data.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/judgements.json"),
        help="Judgements output file (default: output/judgements.json)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only judge first N samples (for testing)",
    )
    parser.add_argument(
        "--batch-save",
        type=int,
        default=50,
        help="Save progress every N samples (default: 50)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-judged sample IDs in output file",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Judge sampling temperature (default: 0.1)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max tokens for judge response (default: 128)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of samples to process per model.generate() call (default: 8)",
    )
    parser.add_argument(
        "--context-messages",
        type=int,
        default=None,
        help="Limit context shown to judge to last N messages (default: all)",
    )
    parser.add_argument(
        "--rejudge-failures",
        action="store_true",
        help="Re-judge score-0 failures one-at-a-time (combinable with --resume)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print full judge prompt and raw LLM output for each sample",
    )

    args = parser.parse_args()

    # Refuse to overwrite existing judgements without --resume or --rejudge-failures
    if args.output.exists() and not args.resume and not args.rejudge_failures:
        print(f"Error: Output file already exists: {args.output}")
        print(f"  Use --resume to continue judging, --rejudge-failures to fix score-0 entries,")
        print(f"  or --output to write elsewhere.")
        return 1

    # Load training data
    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    print(f"Loading training data from {args.input}...")
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data["samples"]
    print(f"Found {len(samples)} samples")

    # Handle resume / rejudge-failures
    existing = {}
    if (args.resume or args.rejudge_failures) and args.output.exists():
        judgements = load_judgements(args.output)
        existing = judgements.get("scores", {})
        print(f"Loaded existing: {len(existing)} samples already judged")

    # Prepare output data
    output_data = load_judgements(args.output) if (args.resume or args.rejudge_failures) else {
        "model_used": args.model,
        "judge_date": str(date.today()),
        "total_judged": 0,
        "parse_failures": 0,
        "score_distribution": {},
        "scores": {},
    }
    if args.resume or args.rejudge_failures:
        output_data.setdefault("scores", {}).update(existing)

    scores = output_data["scores"]
    judged_this_run = 0
    parse_failures_this_run = 0

    # Build sample lookup for rejudge phase
    sample_by_id = {s["id"]: s for s in samples}

    # ── Rejudge failures phase ────────────────────────────────
    rejudge_samples = []
    if args.rejudge_failures:
        failure_ids = [sid for sid, entry in scores.items() if entry["score"] == 0]
        rejudge_samples = [sample_by_id[sid] for sid in failure_ids if sid in sample_by_id]
        if args.limit is not None:
            rejudge_samples = rejudge_samples[:args.limit]
        print(f"Found {len(failure_ids)} score-0 failures, {len(rejudge_samples)} matchable to input samples")

    if rejudge_samples:
        # Lazy-load model only when there's work to do
        model, tokenizer = load_base_model(args.model)

        print(f"\nRe-judging {len(rejudge_samples)} failures (batch_size=1)...")
        print("-" * 40)

        for i, sample in enumerate(rejudge_samples):
            sid = sample["id"]
            score, reasoning = judge_sample(
                model, tokenizer, sample,
                temperature=args.temperature,
                max_new_tokens=args.max_tokens,
                debug=args.debug,
                context_limit=args.context_messages,
            )
            old_score = scores[sid]["score"]
            scores[sid] = {"score": score, "reasoning": reasoning}
            judged_this_run += 1
            if score == 0:
                parse_failures_this_run += 1

            processed = i + 1
            if processed % 10 == 0 or processed == len(rejudge_samples):
                print(f"  [rejudge {processed}/{len(rejudge_samples)}] {sid}: {old_score} -> {score}")

            if processed % args.batch_save == 0 and processed < len(rejudge_samples):
                rebuild_metadata(output_data, args.model)
                save_judgements(output_data, args.output)
                print(f"  Saved progress ({len(scores)} total)")

        # Save after rejudge phase
        rebuild_metadata(output_data, args.model)
        save_judgements(output_data, args.output)
        recovered = sum(1 for s in rejudge_samples if scores[s["id"]]["score"] > 0)
        print(f"Rejudge complete: {recovered}/{len(rejudge_samples)} recovered")

    # ── New samples phase ─────────────────────────────────────
    # When --rejudge-failures alone (no --resume), skip new samples
    process_new = args.resume or not args.rejudge_failures

    to_judge = []
    if process_new:
        for sample in samples:
            sid = sample["id"]
            if sid not in scores:
                to_judge.append(sample)
        if args.limit is not None:
            to_judge = to_judge[:args.limit]

    if not to_judge and not rejudge_samples:
        print("Nothing to judge — all samples already scored.")
        return 0

    if to_judge:
        # Load model if not already loaded during rejudge
        if not rejudge_samples:
            model, tokenizer = load_base_model(args.model)

        batch_size = 1 if args.debug else args.batch_size
        print(f"\nJudging {len(to_judge)} new samples (batch_size={batch_size})...")
        print("-" * 40)

        for batch_start in range(0, len(to_judge), batch_size):
            batch = to_judge[batch_start:batch_start + batch_size]

            if args.debug:
                # Single-sample path for readable debug output
                sample = batch[0]
                sid = sample["id"]
                score, reasoning = judge_sample(
                    model, tokenizer, sample,
                    temperature=args.temperature,
                    max_new_tokens=args.max_tokens,
                    debug=True,
                    context_limit=args.context_messages,
                )
                batch_results = [(sid, score, reasoning)]
            else:
                batch_results = judge_batch(
                    model, tokenizer, batch,
                    temperature=args.temperature,
                    max_new_tokens=args.max_tokens,
                    context_limit=args.context_messages,
                )

            for sid, score, reasoning in batch_results:
                scores[sid] = {"score": score, "reasoning": reasoning}
                judged_this_run += 1
                if score == 0:
                    parse_failures_this_run += 1

            # Progress reporting
            processed = batch_start + len(batch)
            if processed % 10 < batch_size or processed == len(to_judge):
                last_score = batch_results[-1][1]
                print(f"  [{processed}/{len(to_judge)}] last score={last_score}")

            # Batch save
            if processed % args.batch_save < batch_size or processed == len(to_judge):
                if processed < len(to_judge):  # Don't double-save at end
                    rebuild_metadata(output_data, args.model)
                    save_judgements(output_data, args.output)
                    print(f"  Saved progress ({len(scores)} total)")

    # Final save
    rebuild_metadata(output_data, args.model)
    save_judgements(output_data, args.output)

    # Summary
    total = len(scores)
    dist = Counter(entry["score"] for entry in scores.values())

    print(f"\n{'='*40}")
    print(f"Judging Complete")
    print(f"{'='*40}")
    print(f"Judged this run:  {judged_this_run}")
    print(f"Parse failures:   {parse_failures_this_run}")
    print(f"Total judged:     {total}")
    print(f"\nScore distribution:")
    for s in range(1, 6):
        count = dist.get(s, 0)
        pct = count / total * 100 if total else 0
        bar = "#" * int(pct / 2)
        print(f"  {s}: {count:5d} ({pct:5.1f}%) {bar}")
    if dist.get(0, 0):
        print(f"  0 (unparseable): {dist[0]}")

    # Threshold preview
    for threshold in [3, 4]:
        kept = sum(count for s, count in dist.items() if s >= threshold or s == 0)
        print(f"\nAt min_score={threshold}, would keep {kept}/{total} samples")

    print(f"\nSaved to {args.output}")
    return 0


if __name__ == "__main__":
    exit(main())
