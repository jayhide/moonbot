"""DM notification delivery with per-channel cooldown."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import discord

if TYPE_CHECKING:
    from reply_prediction.predict import FeatureContributions

log = logging.getLogger(__name__)


def _format_contributions(contributions: FeatureContributions, n: int = 3) -> str:
    """Format top feature contributions as a compact italic line.

    Example: _^ you were mentioned (+18%) | ^ message content (+9%) | v time since you posted here (-5%)_
    """
    top = contributions.top_features(n)
    parts = []
    for name, impact in top:
        pct = impact * 100
        arrow = "\u2191" if impact >= 0 else "\u2193"
        parts.append(f"{arrow} {name} ({pct:+.0f}%)")
    return f"_{' | '.join(parts)}_"


class Notifier:
    """Sends DM notifications to the user with cooldown management."""

    def __init__(self, cooldown: float = 60.0):
        self.cooldown = cooldown
        self._last_notify: dict[str, float] = {}  # channel_id -> timestamp
        self._dm_channel: discord.DMChannel | None = None
        self._user: discord.User | None = None

    async def setup(self, bot: discord.Client, user_id: int) -> None:
        """Fetch the user and open a DM channel."""
        self._user = await bot.fetch_user(user_id)
        self._dm_channel = await self._user.create_dm()
        log.info("DM channel ready for user %s", self._user.name)

    def should_notify(self, channel_id: str) -> bool:
        """Check whether cooldown has elapsed for this channel."""
        last = self._last_notify.get(channel_id, 0.0)
        return (time.monotonic() - last) >= self.cooldown

    async def notify(
        self,
        channel_id: str,
        channel_name: str,
        message_content: str,
        author_name: str,
        probability: float,
        jump_url: str,
        contributions: FeatureContributions | None = None,
        all_results: dict[str, tuple[float, FeatureContributions]] | None = None,
        threshold: float = 0.5,
    ) -> None:
        """Send a DM notification about a message the user might want to reply to.

        Args:
            all_results: If multiple models, dict of name → (probability, contributions).
                         When provided, shows multi-model format instead of single probability.
            threshold: Threshold for bolding model names in multi-model format.
        """
        if not self._dm_channel:
            log.warning("DM channel not set up, skipping notification")
            return

        # Truncate long messages
        excerpt = message_content[:200]
        if len(message_content) > 200:
            excerpt += "..."

        if all_results and len(all_results) > 1:
            # Multi-model format
            model_parts = []
            for name, (prob, _contribs) in all_results.items():
                label = f"{name} {prob:.0%}"
                if prob >= threshold:
                    label = f"**{label}**"
                model_parts.append(label)
            lines = [
                f"**#{channel_name}** \u2014 {author_name}",
                " | ".join(model_parts),
                f"> {excerpt}",
            ]
        else:
            # Single-model format (unchanged)
            lines = [
                f"**#{channel_name}** \u2014 {author_name} ({probability:.0%})",
                f"> {excerpt}",
            ]

        if contributions is not None:
            lines.append(_format_contributions(contributions))
        lines.append(jump_url)
        text = "\n".join(lines)

        try:
            await self._dm_channel.send(text)
            self._last_notify[channel_id] = time.monotonic()
            log.info(
                "Notified: #%s by %s (%.2f)",
                channel_name, author_name, probability,
            )
        except discord.HTTPException as e:
            log.error("Failed to send DM: %s", e)

    async def send_dm(self, text: str) -> None:
        """Send raw text to DM channel. No cooldown check."""
        if not self._dm_channel:
            log.warning("DM channel not set up, skipping send_dm")
            return

        try:
            await self._dm_channel.send(text)
        except discord.HTTPException as e:
            log.error("Failed to send DM: %s", e)
