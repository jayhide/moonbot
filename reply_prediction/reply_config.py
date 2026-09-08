"""Reply prediction configuration.

Manages parameters for feature extraction, training, and inference.
Saved alongside outputs so experiments are reproducible.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


# Known embedding dimensions by model name
EMBEDDING_DIMS = {
    "all-MiniLM-L6-v2": 384,
    "all-mpnet-base-v2": 768,
    "all-MiniLM-L12-v2": 384,
}

CONFIG_FILENAME = "reply_config.json"


@dataclass
class ReplyConfig:
    """Configuration for reply prediction extraction, training, and inference."""

    # Extraction params
    embedding_model: str = "all-MiniLM-L6-v2"
    activity_features: str = "message_count"  # "time_based", "message_count", or "none"
    time_cap: int = 604800  # 7 days in seconds (for time_based strategy)
    msgs_since_cap: int = 20  # max message count (for message_count strategy)
    recent_active_window: int = 1800  # 30 min in seconds (for message_count strategy)
    reply_window: int = 600  # 10 minutes
    context_window: int = 15  # matches config.CONTEXT_WINDOW

    # Training params
    test_size: float = 0.2
    max_depth: int = 6
    n_estimators: int = 200
    learning_rate: float = 0.1
    early_stopping: int = 20

    @property
    def embedding_dim(self) -> int:
        """Look up embedding dimension from model name."""
        return get_embedding_dim(self.embedding_model)


def get_embedding_dim(model_name: str) -> int:
    """Get embedding dimension for a model, raising if unknown."""
    if model_name in EMBEDDING_DIMS:
        return EMBEDDING_DIMS[model_name]
    raise ValueError(
        f"Unknown embedding model {model_name!r}. "
        f"Known models: {', '.join(EMBEDDING_DIMS)}. "
        f"Add it to EMBEDDING_DIMS in reply_config.py."
    )


def save_config(cfg: ReplyConfig, path: Path) -> None:
    """Save reply config to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)


def load_config(path: Path) -> ReplyConfig:
    """Load reply config from JSON file. Returns defaults if file doesn't exist."""
    if not path.exists():
        return ReplyConfig()

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return ReplyConfig(**{
        k: v for k, v in data.items()
        if k in ReplyConfig.__dataclass_fields__
    })
