#!/usr/bin/env python3
"""Interactive playground for prompting base instruct models.

Load Mistral 7B, Llama 8B, or Llama 3B and chat interactively
without needing a fine-tuned adapter.

Usage:
    poetry run python3 playground.py                     # Mistral 7B (default)
    poetry run python3 playground.py --model llama-8b    # Llama 3.1 8B
    poetry run python3 playground.py --model llama-3b    # Llama 3.2 3B
    poetry run python3 playground.py --raw               # Raw completion mode
    poetry run python3 playground.py --system "You are a pirate"

Interactive commands:
    /clear              Reset conversation history
    /system <text>      Change system prompt
    /raw                Toggle raw completion mode
    /quit               Exit
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from pipeline.model_config import MODEL_CONFIGS, get_hf_model_id


def load_model(model_name: str):
    """Load a base model with 4-bit quantization."""
    hf_id = get_hf_model_id(model_name)
    print(f"Loading {model_name} ({hf_id})...")

    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        quantization_config=bnb_config,
        device_map="auto",
    )

    print(f"Model loaded on {model.device}")
    return model, tokenizer


def generate(model, tokenizer, prompt_text: str, max_new_tokens: int,
             temperature: float, top_p: float, repetition_penalty: float) -> str:
    """Generate a completion from a fully rendered prompt string."""
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    prompt_decoded = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)
    return full_output[len(prompt_decoded):].strip()


def build_chat_prompt(tokenizer, messages: list[dict], system_prompt: str | None) -> str:
    """Build a prompt string using the model's chat template."""
    full_messages = []
    if system_prompt:
        full_messages.append({"role": "system", "content": system_prompt})
    full_messages.extend(messages)

    return tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def interactive_loop(model, tokenizer, args):
    """Run the interactive REPL."""
    messages = []
    system_prompt = args.system
    raw_mode = args.raw

    model_choices = ", ".join(MODEL_CONFIGS.keys())
    print(f"\n=== Playground: {args.model} ===")
    print(f"Available models: {model_choices}")
    print(f"Mode: {'raw completion' if raw_mode else 'chat'}")
    if system_prompt:
        print(f"System: {system_prompt}")
    print("Commands: /clear /system <text> /raw /quit")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input == "/quit":
            print("Goodbye!")
            break
        elif user_input == "/clear":
            messages = []
            print("[Conversation cleared]")
            continue
        elif user_input.startswith("/system"):
            system_prompt = user_input[len("/system"):].strip() or None
            print(f"[System prompt: {system_prompt or '(none)'}]")
            continue
        elif user_input == "/raw":
            raw_mode = not raw_mode
            print(f"[Mode: {'raw completion' if raw_mode else 'chat'}]")
            continue

        # Generate
        if raw_mode:
            prompt_text = user_input
        else:
            messages.append({"role": "user", "content": user_input})
            prompt_text = build_chat_prompt(tokenizer, messages, system_prompt)

        print("[Generating...]")
        response = generate(
            model, tokenizer, prompt_text,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )

        print(f"\nModel> {response}")

        # Track conversation in chat mode
        if not raw_mode:
            messages.append({"role": "assistant", "content": response})


def main():
    parser = argparse.ArgumentParser(description="Interactive playground for base instruct models")
    parser.add_argument("--model", choices=list(MODEL_CONFIGS.keys()),
                        default="mistral-7b", help="Model to load (default: mistral-7b)")
    parser.add_argument("--raw", action="store_true",
                        help="Raw completion mode (no chat template)")
    parser.add_argument("--system", type=str, default=None,
                        help="System prompt for chat mode")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Max tokens to generate (default: 256)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (default: 0.7)")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Nucleus sampling top-p (default: 0.9)")
    parser.add_argument("--repetition-penalty", type=float, default=1.1,
                        help="Repetition penalty (default: 1.1)")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    interactive_loop(model, tokenizer, args)


if __name__ == "__main__":
    main()
