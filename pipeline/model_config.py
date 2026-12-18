"""Model configuration for training/inference consistency.

This module provides a configuration system that ensures settings like system
prompts are consistent between training and inference time. The ModelConfig
is saved alongside training data and the model adapter.
"""

import json
from dataclasses import dataclass, asdict, field
from functools import lru_cache
from pathlib import Path
from typing import Optional


# Default prompt template used during training and inference.
# Placeholders: {name} = display_name, {conversation} = formatted context lines,
# {channel} = channel name (optional, left as literal "{channel}" if not provided)
DEFAULT_SYSTEM_PROMPT = (
    "You are {name} in a Discord conversation. "
    "Respond in character based on the conversation below.\n"
    "\n"
    "Discord conversation:\n"
    "{conversation}\n"
    "\n"
    "Respond as {name}:"
)


@dataclass
class ModelConfig:
    """Configuration for model training and inference.

    This config is saved during training data conversion and loaded at
    inference time to ensure consistent behavior.
    """

    # System prompt settings
    use_system_prompt: bool = True
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    display_name: str = "User"  # Name used in prompt template ({name})

    # Context window size (number of preceding messages per training sample)
    context_messages: int = 5

    # Reply context mode: "default" = context before response,
    # "reply_anchored" = context around the replied-to message
    reply_context_mode: str = "default"

    # Context strategy: "fixed" = trim to context_messages count then token-truncate,
    # "max_fit" = skip count trim, let token truncation determine how many messages fit
    context_strategy: str = "fixed"

    # Conversion settings
    format_type: str = "sharegpt"       # "sharegpt" or "chatml"
    min_response_length: int = 0        # Skip responses shorter than this
    judgements_path: Optional[str] = None   # Path to judgements JSON file; None = no filtering
    min_score: int = 3                       # Minimum judge score (score 0 = always kept)

    # Training settings
    max_seq_length: int = 512           # Max sequence length for tokenizer
    completion_only_loss: bool = True   # Mask prompt tokens (-100) so loss is response-only

    # Model identity
    model_name: str = "mistral-7b"      # Key into train.MODEL_CONFIGS

    # Inference headroom: tokens reserved for generated response during truncation.
    # 0 = prompt can use full max_seq_length (baseline).
    # E.g. 256 = reserves 256 tokens for generation, prompt budget = max_seq_length - 256.
    inference_headroom: int = 0

    # Staleness cutoff: context messages older than this many minutes before
    # the last context message are dropped. 0 = no cutoff.
    staleness_cutoff_minutes: int = 0

    # Default generation parameters (used unless overridden by CLI)
    temperature: float = 0.7
    max_tokens: int = 256
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    min_p: float = 0.0  # Drop tokens below this fraction of the top token's probability (0 = off)

    # Consecutive post grouping: merge bursts of target-user messages into one sample.
    # None = no grouping (backward compat). 120 = recommended (captures 89% of gaps).
    burst_window_seconds: Optional[int] = None
    burst_separator: str = "\n"  # Separator between grouped messages

    # Early stopping / evaluation settings
    early_stopping_patience: int = 3  # Stop after N eval checks with no improvement (0 = disabled)
    eval_split: float = 0.1           # Fraction of data held out for evaluation
    eval_steps: Optional[int] = None  # Evaluate every N steps (None = auto ~5 per epoch)

    # User ID → display name mapping (built during conversion from training data)
    name_map: dict[str, str] = field(default_factory=dict)

    def render_prompt(self, conversation: str, channel_name: Optional[str] = None) -> str:
        """Render the full prompt from the template and conversation context.

        Replaces placeholders: {name} → display_name, {conversation} → context,
        {channel} → channel_name (if provided).

        When use_system_prompt is False, returns just the raw conversation text
        (ablation mode — no instruction framing).

        Args:
            conversation: Pre-formatted context lines ("Author: message" per line)
            channel_name: Optional channel name for {channel} placeholder

        Returns:
            The fully rendered prompt string
        """
        if not self.use_system_prompt:
            return conversation

        prompt = self.system_prompt
        prompt = prompt.replace("{name}", self.display_name)
        prompt = prompt.replace("{conversation}", conversation)
        if channel_name:
            prompt = prompt.replace("{channel}", channel_name)

        return prompt


def load_judgements(judgements_path: Optional[str]) -> Optional[dict]:
    """Load judgement scores from a JSON file. Returns None if path is None or missing."""
    if judgements_path is None:
        return None
    p = Path(judgements_path)
    if not p.exists():
        print(f"Warning: judgements file not found: {p}")
        return None
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("scores", {})


def save_config(config: ModelConfig, path: Path) -> None:
    """Save model configuration to JSON file.

    Args:
        config: ModelConfig instance to save
        path: Path to save the JSON file
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)


def load_config(path: Path) -> ModelConfig:
    """Load model configuration from JSON file.

    Args:
        path: Path to the JSON file

    Returns:
        ModelConfig instance. If file doesn't exist, returns default config.
    """
    if not path.exists():
        return ModelConfig()

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Handle any missing fields by using defaults
    return ModelConfig(**{
        k: v for k, v in data.items()
        if k in ModelConfig.__dataclass_fields__
    })


# Standard config filename
CONFIG_FILENAME = "model_config.json"

# Model configurations — maps short names to HuggingFace model IDs.
# Moved here from train.py so it's accessible without importing unsloth.
MODEL_CONFIGS = {
    "mistral-7b": {
        "model_name": "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"
    },
    "llama-8b": {
        "model_name": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
    },
    "llama-3b": {
        "model_name": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
    },
}


def get_hf_model_id(model_name: str) -> str:
    """Get the HuggingFace model ID for a short model name.

    Args:
        model_name: Short name like "mistral-7b" (key into MODEL_CONFIGS)

    Returns:
        Full HuggingFace model ID string
    """
    return MODEL_CONFIGS[model_name]["model_name"]


@lru_cache(maxsize=4)
def load_tokenizer(model_name: str):
    """Load a tokenizer by short model name (cached, no GPU required).

    Args:
        model_name: Short name like "mistral-7b" (key into MODEL_CONFIGS)

    Returns:
        HuggingFace AutoTokenizer instance
    """
    from transformers import AutoTokenizer

    hf_model_id = get_hf_model_id(model_name)
    return AutoTokenizer.from_pretrained(hf_model_id)
