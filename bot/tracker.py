"""Per-channel context buffer and user activity tracking.

Operates on export-format dicts — no discord.py dependency.
"""

import logging
from collections import deque
from datetime import datetime, timezone

from pipeline.config import CONTEXT_WINDOW, USER_ID
from pipeline.context import is_valid_message_type
from pipeline.formatting import get_author_id, is_bot

log = logging.getLogger(__name__)


class ChannelTracker:
    """Rolling context buffer and user activity for a single channel."""

    def __init__(self):
        self.messages: deque[dict] = deque(maxlen=CONTEXT_WINDOW)
        self.user_last_time: datetime | None = None
        self.msgs_since_user_last: int = 20  # default cap

    def add_message(self, msg_dict: dict) -> None:
        """Append message to buffer and update user timestamp/counter."""
        self.messages.append(msg_dict)
        author_id = get_author_id(msg_dict)
        if author_id == USER_ID:
            self.user_last_time = datetime.now(timezone.utc)
            self.msgs_since_user_last = 0
        elif not is_bot(msg_dict) and is_valid_message_type(msg_dict):
            self.msgs_since_user_last = min(self.msgs_since_user_last + 1, 20)

    def get_context(self) -> list[dict]:
        """Return current buffer contents as a list."""
        return list(self.messages)


class MessageTracker:
    """Global message tracking across all channels."""

    def __init__(self):
        self.channels: dict[str, ChannelTracker] = {}
        self.user_last_global_time: datetime | None = None

    def _get_channel(self, channel_id: str) -> ChannelTracker:
        """Get or create a channel tracker."""
        if channel_id not in self.channels:
            self.channels[channel_id] = ChannelTracker()
            log.debug("New channel tracker created: %s", channel_id)
        return self.channels[channel_id]

    def add_message(self, channel_id: str, msg_dict: dict) -> None:
        """Add a message to the appropriate channel tracker."""
        tracker = self._get_channel(channel_id)
        tracker.add_message(msg_dict)
        if get_author_id(msg_dict) == USER_ID:
            self.user_last_global_time = datetime.now(timezone.utc)

    def get_context(self, channel_id: str) -> list[dict]:
        """Get current context for a channel."""
        return self._get_channel(channel_id).get_context()

    def get_user_last_channel_time(self, channel_id: str) -> datetime | None:
        """Get when user last posted in a specific channel."""
        return self._get_channel(channel_id).user_last_time

    def get_msgs_since_user_last_channel(self, channel_id: str) -> int:
        """Get message count since user's last post in a channel."""
        return self._get_channel(channel_id).msgs_since_user_last

    def is_user_recently_active(self, window: int = 1800) -> int:
        """Check if user posted anywhere within the given window (seconds)."""
        if self.user_last_global_time is None:
            return 0
        delta = (datetime.now(timezone.utc) - self.user_last_global_time).total_seconds()
        return 1 if delta <= window else 0
