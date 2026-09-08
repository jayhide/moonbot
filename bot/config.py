"""Bot configuration.

Manages bot settings and Discord token loading.
"""

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pipeline.config import load_dotenv

log = logging.getLogger(__name__)

CONFIG_FILENAME = "bot_config.json"
TOKEN_FILENAME = "bot.token"


@dataclass
class BotConfig:
    """Configuration for the Discord bot."""

    # Prediction threshold — probability that triggers notification
    threshold: float = 0.5

    # Channels to monitor (empty = all)
    channel_ids: list[str] = field(default_factory=list)

    # Named reply predictor models (name → model dir)
    predictor_models: dict[str, str] = field(
        default_factory=lambda: {"default": "reply_prediction/models"}
    )

    # Path to LoRA adapter dir (None = disable generation)
    adapter_path: str | None = None

    # Seconds between notifications per channel
    notification_cooldown: float = 60.0


def get_bot_token() -> str:
    """Read bot token from env var, .env file, or bot.token file.

    Priority: MOONBOT_DISCORD_TOKEN env var (including .env) → bot.token file.
    """
    load_dotenv()

    token = os.environ.get("MOONBOT_DISCORD_TOKEN")
    if token:
        log.info("Token loaded from environment")
        return token.strip()

    token_path = Path(TOKEN_FILENAME)
    if token_path.exists():
        log.info("Token loaded from %s", TOKEN_FILENAME)
        return token_path.read_text().strip()

    raise RuntimeError(
        "No Discord token found. Set MOONBOT_DISCORD_TOKEN in .env, "
        f"as an env var, or create a {TOKEN_FILENAME} file."
    )


def save_config(cfg: BotConfig, path: Path) -> None:
    """Save bot config to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)


def load_config(path: Path) -> BotConfig:
    """Load bot config from JSON file. Returns defaults if file doesn't exist."""
    if not path.exists():
        log.info("No config at %s, using defaults", path)
        return BotConfig()

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Backward compat: convert old predictor_model_dir to predictor_models
    if "predictor_model_dir" in data and "predictor_models" not in data:
        data["predictor_models"] = {"default": data.pop("predictor_model_dir")}
    else:
        data.pop("predictor_model_dir", None)

    cfg = BotConfig(**{
        k: v for k, v in data.items()
        if k in BotConfig.__dataclass_fields__
    })
    log.info(
        "Config loaded: threshold=%.2f, cooldown=%.0fs, channels=%s, models=%s",
        cfg.threshold, cfg.notification_cooldown,
        cfg.channel_ids or "all",
        list(cfg.predictor_models.keys()),
    )
    return cfg
