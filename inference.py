#!/usr/bin/env python3
"""Simple inference script for testing the fine-tuned model."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from pipeline.model_config import ModelConfig, load_config, CONFIG_FILENAME
from pipeline.formatting import format_context_line, format_prompt
from pipeline.sample import PreparedSample, count_prepared_tokens


@dataclass
class InferenceResult:
    """Result from generate_response(), containing both the response and the rendered prompt."""
    response: str
    prompt: str  # The PreparedSample.prompt, before chat template


def resolve_base_model_id(adapter_path: Path, base_model: str = None) -> str:
    """Resolve the base model ID for an adapter.

    Reads training_info.json if present, falls back to default Mistral ID.

    Args:
        adapter_path: Path to LoRA adapter directory
        base_model: Override base model name (returned as-is if provided)

    Returns:
        Base model ID string
    """
    if base_model is not None:
        return base_model

    training_info_path = adapter_path.parent / "training_info.json"
    if training_info_path.exists():
        with open(training_info_path) as f:
            info = json.load(f)
            resolved = info.get("base_model")
            if resolved:
                return resolved

    return "mistralai/Mistral-7B-Instruct-v0.3"


class ModelCache:
    """Keeps the base model in GPU memory, swapping only LoRA adapters.

    This avoids reloading the ~7B parameter base model for each adapter when
    comparing multiple models that share the same base.
    """

    _ADAPTER_NAME = "active"

    def __init__(self):
        self._base_model_id: Optional[str] = None
        self._base_model = None  # raw AutoModelForCausalLM
        self._peft_model = None  # PeftModel wrapper
        self._tokenizer = None
        self._has_adapter: bool = False

    def base_loaded(self, base_model_id: str) -> bool:
        """Check if the given base model is already cached."""
        return self._base_model_id == base_model_id and self._base_model is not None

    def is_loaded(self) -> bool:
        """Check if any model is currently loaded."""
        return self._base_model is not None

    def load_adapter(self, adapter_path: Path, base_model_id: str):
        """Load an adapter, reusing the cached base model if possible.

        Args:
            adapter_path: Path to LoRA adapter directory
            base_model_id: Base model identifier

        Returns:
            Tuple of (model, tokenizer, model_config)
        """
        # Load model config
        config_path = adapter_path / CONFIG_FILENAME
        model_config = load_config(config_path)

        # If base model differs, do a full reload
        if not self.base_loaded(base_model_id):
            self._full_unload()
            print(f"Loading base model: {base_model_id}")

            load_kwargs = dict(device_map="auto", trust_remote_code=True)
            if "bnb-4bit" not in base_model_id:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )

            self._base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id, **load_kwargs
            )
            self._tokenizer = AutoTokenizer.from_pretrained(
                base_model_id, trust_remote_code=True
            )
            self._base_model_id = base_model_id
            self._has_adapter = False

        # Load or swap adapter
        if not self._has_adapter:
            print(f"Loading LoRA adapter from {adapter_path}...")
            self._peft_model = PeftModel.from_pretrained(
                self._base_model, str(adapter_path), adapter_name=self._ADAPTER_NAME
            )
            self._has_adapter = True
        else:
            print(f"Swapping LoRA adapter to {adapter_path}...")
            self._peft_model.delete_adapter(self._ADAPTER_NAME)
            self._peft_model.load_adapter(
                str(adapter_path), adapter_name=self._ADAPTER_NAME
            )
            self._peft_model.set_adapter(self._ADAPTER_NAME)
            torch.cuda.empty_cache()

        return self._peft_model, self._tokenizer, model_config

    def _full_unload(self):
        """Unload everything and free GPU memory."""
        import gc

        if self._peft_model is not None:
            del self._peft_model
            self._peft_model = None
        if self._base_model is not None:
            del self._base_model
            self._base_model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None

        self._base_model_id = None
        self._has_adapter = False

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def unload(self):
        """Public teardown — frees all GPU memory."""
        self._full_unload()
        print("Model cache unloaded, GPU memory freed")


_model_cache: Optional[ModelCache] = None


def get_model_cache() -> ModelCache:
    """Get or create the singleton ModelCache instance."""
    global _model_cache
    if _model_cache is None:
        _model_cache = ModelCache()
    return _model_cache


def unload_model(model, tokenizer):
    """Unload model and free GPU memory.

    Args:
        model: The loaded model to unload
        tokenizer: The tokenizer (for cleanup)
    """
    import gc

    # Delete model and tokenizer
    del model
    del tokenizer

    # Clear CUDA cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Force garbage collection
    gc.collect()

    print("Model unloaded, GPU memory freed")


def load_model(adapter_path: Path, base_model: str = None):
    """Load the fine-tuned model with adapter.

    Args:
        adapter_path: Path to LoRA adapter
        base_model: Override base model name (auto-detected from adapter if None)

    Returns:
        Tuple of (model, tokenizer, model_config)
    """
    print(f"Loading adapter from {adapter_path}...")

    # Load model config if it exists
    config_path = adapter_path / CONFIG_FILENAME
    model_config = load_config(config_path)
    if config_path.exists():
        print(f"Loaded model config from {config_path}")
        if model_config.use_system_prompt:
            print(f"  System prompt enabled")
        else:
            print(f"  System prompt disabled")
    else:
        print(f"No model config found, using defaults")

    # Resolve base model
    base_model = resolve_base_model_id(adapter_path, base_model)
    print(f"Using base model: {base_model}")

    # Load in 4-bit for memory efficiency
    print(f"Loading base model: {base_model}")
    load_kwargs = dict(device_map="auto", trust_remote_code=True)
    if "bnb-4bit" not in base_model:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    # Load adapter
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, str(adapter_path))

    return model, tokenizer, model_config


def generate_response(
    model,
    tokenizer,
    prepared: PreparedSample,
    max_new_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
    model_config: Optional[ModelConfig] = None,
    min_p: Optional[float] = None,
) -> InferenceResult:
    """Generate a response given a PreparedSample.

    Args:
        model: The loaded model
        tokenizer: The tokenizer
        prepared: PreparedSample with prompt already rendered
        max_new_tokens: Maximum tokens to generate (uses config default if None)
        temperature: Sampling temperature (uses config default if None)
        top_p: Nucleus sampling parameter (uses config default if None)
        repetition_penalty: Penalty for repetition (uses config default if None)
        model_config: Model configuration (for default generation params only)
        min_p: Drop tokens below this fraction of the top token's probability
            (uses config default if None; 0 = disabled)

    Returns:
        InferenceResult with generated response text and the rendered prompt
    """
    # Use config defaults if not specified
    if model_config is None:
        model_config = ModelConfig()

    max_new_tokens = max_new_tokens if max_new_tokens is not None else model_config.max_tokens
    temperature = temperature if temperature is not None else model_config.temperature
    top_p = top_p if top_p is not None else model_config.top_p
    repetition_penalty = repetition_penalty if repetition_penalty is not None else model_config.repetition_penalty
    min_p = min_p if min_p is not None else model_config.min_p

    # Use the pre-rendered prompt from PreparedSample
    messages = [{"role": "user", "content": prepared.prompt}]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # The chat template already adds the BOS token; adding it again would give the
    # model a prompt it never saw in training.
    inputs = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            min_p=min_p if min_p > 0 else None,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode and extract response
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Remove the prompt from output
    prompt_text = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)
    response = full_output[len(prompt_text):].strip()

    return InferenceResult(response=response, prompt=prepared.prompt)


def _warn_if_over_budget(prepared: PreparedSample, tokenizer, model_config: ModelConfig):
    """Print a warning if the prompt exceeds the token budget."""
    token_count = count_prepared_tokens(prepared, tokenizer)
    prompt_budget = model_config.max_seq_length - model_config.inference_headroom
    if token_count > prompt_budget:
        print(f"[Warning: prompt is {token_count} tokens, budget is ~{prompt_budget}]")


def interactive_chat(model, tokenizer, model_config, args):
    """Run interactive chat session."""
    print("\n=== Interactive Chat ===")
    print("Enter conversation context (one message per line as 'Author: message')")
    print("Type 'generate' on a new line to get a response")
    print("Type 'clear' to start fresh, 'quit' to exit")
    print("-" * 50)

    context_lines = []

    while True:
        try:
            line = input("> " if not context_lines else "  ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if line.lower() == "quit":
            print("Goodbye!")
            break
        elif line.lower() == "clear":
            context_lines = []
            print("[Context cleared]")
            continue
        elif line.lower() == "generate":
            if not context_lines:
                print("[No context provided]")
                continue

            context = "\n".join(context_lines)
            print("\n[Generating...]")

            prompt = format_prompt(context, model_config)
            prepared = PreparedSample(prompt=prompt)
            _warn_if_over_budget(prepared, tokenizer, model_config)

            result = generate_response(
                model,
                tokenizer,
                prepared,
                model_config=model_config,
                max_new_tokens=args.max_tokens if args.max_tokens else None,
                temperature=args.temperature if args.temperature else None,
                top_p=args.top_p if args.top_p else None,
            )

            if "\n" in result.response:
                print(f"\n[Response]:")
                for part in result.response.split("\n"):
                    print(f"  {part}")
                print()
            else:
                print(f"\n[Response]: {result.response}\n")
            print("-" * 50)

            # Add response to context for multi-turn
            context_lines.append(f"You: {result.response}")
            continue
        else:
            context_lines.append(line)


def batch_generate(model, tokenizer, model_config, input_file: Path, output_file: Path, args):
    """Generate responses for a batch of contexts."""
    print(f"Loading contexts from {input_file}...")

    with open(input_file) as f:
        contexts = [json.loads(line) for line in f]

    print(f"Generating {len(contexts)} responses...")

    results = []
    for i, item in enumerate(contexts):
        context = item.get("context", item.get("prompt", ""))
        channel = item.get("channel", None)

        prompt = format_prompt(context, model_config, channel)
        prepared = PreparedSample(prompt=prompt)
        _warn_if_over_budget(prepared, tokenizer, model_config)

        result = generate_response(
            model,
            tokenizer,
            prepared,
            model_config=model_config,
            max_new_tokens=args.max_tokens if args.max_tokens else None,
            temperature=args.temperature if args.temperature else None,
            top_p=args.top_p if args.top_p else None,
        )

        results.append({
            "context": context,
            "response": result.response,
        })

        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/{len(contexts)}")

    print(f"Writing results to {output_file}...")
    with open(output_file, "w") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Done!")


def main():
    parser = argparse.ArgumentParser(description="Test fine-tuned model")

    # Model path
    parser.add_argument(
        "--adapter", "-a",
        type=Path,
        default=Path("output/model/adapter"),
        help="Path to LoRA adapter"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Override base model name"
    )

    # Generation parameters (None = use config defaults)
    parser.add_argument("--max-tokens", type=int, default=None, help="Max tokens to generate (default: from config)")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (default: from config)")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling p (default: from config)")

    # Mode
    parser.add_argument(
        "--batch",
        type=Path,
        default=None,
        help="Batch input file (JSONL with 'context' field)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/generated.jsonl"),
        help="Batch output file"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default=None,
        help="Single prompt to generate response for"
    )

    args = parser.parse_args()

    # Validate adapter path
    if not args.adapter.exists():
        print(f"Error: Adapter not found at {args.adapter}")
        print("Run train.py first to create the adapter.")
        return 1

    # Load model
    model, tokenizer, model_config = load_model(args.adapter, args.base_model)

    # Run in appropriate mode
    if args.batch:
        batch_generate(model, tokenizer, model_config, args.batch, args.output, args)
    elif args.prompt:
        prompt = format_prompt(args.prompt, model_config)
        prepared = PreparedSample(prompt=prompt)
        _warn_if_over_budget(prepared, tokenizer, model_config)
        result = generate_response(
            model, tokenizer, prepared,
            model_config=model_config,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        if "\n" in result.response:
            print(f"\nResponse:")
            for part in result.response.split("\n"):
                print(f"  {part}")
        else:
            print(f"\nResponse: {result.response}")
    else:
        interactive_chat(model, tokenizer, model_config, args)

    return 0


if __name__ == "__main__":
    exit(main())
