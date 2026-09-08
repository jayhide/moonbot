"""Configuration for Discord training data extraction."""

import os
from pathlib import Path


def load_dotenv() -> None:
    """Load .env file into os.environ if it exists."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_dotenv()

# Discord user ID to extract training data for.
# Set MOONBOT_USER_ID in .env or as an environment variable.
USER_ID = os.environ.get("MOONBOT_USER_ID", "")

# Maximum context messages to extract per sample (reservoir).
# The actual number used for training is controlled by ModelConfig.context_messages.
CONTEXT_WINDOW = 50

# Whether to exclude bot messages from context
EXCLUDE_BOTS = True

# Whether to filter out responses containing URLs/hyperlinks
FILTER_URLS = True

# Paths
EXPORTS_DIR = "exports"
OUTPUT_DIR = "output"
OUTPUT_FILE = "training_data.json"


def require_user_id() -> str:
    """Return USER_ID, raising a clear error if it is unset."""
    if not USER_ID:
        raise RuntimeError(
            "No Discord user ID configured. Set MOONBOT_USER_ID in .env "
            "or as an environment variable (see .env.example)."
        )
    return USER_ID
