"""Main entry point for the MoonBot Discord bot.

Listens to server messages, runs reply predictions, and DMs the user
when the model thinks they'd want to reply.
"""

import argparse
import asyncio
import logging
from pathlib import Path

import discord
from sentence_transformers import SentenceTransformer

from bot.config import CONFIG_FILENAME, BotConfig, get_bot_token, load_config
from bot.convert import message_to_export_dict
from bot.generator import ResponseGenerator
from bot.notifier import Notifier
from bot.tracker import MessageTracker
from pipeline.config import USER_ID
from pipeline.context import is_valid_message_type
from pipeline.formatting import is_bot
from reply_prediction.predict import ReplyPredictor

log = logging.getLogger(__name__)


class MoonBot(discord.Client):
    """Discord client that predicts which messages the user would reply to."""

    def __init__(self, cfg: BotConfig):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.messages = True
        intents.guilds = True
        super().__init__(intents=intents)

        self.cfg = cfg
        self.tracker = MessageTracker()
        self.notifier = Notifier(cooldown=cfg.notification_cooldown)
        self.predictors: dict[str, ReplyPredictor] = {}
        self.generator: ResponseGenerator | None = None

    async def on_ready(self) -> None:
        log.info("Logged in as %s (id=%s)", self.user.name, self.user.id)
        log.info("Guilds: %s", ", ".join(g.name for g in self.guilds))

        # Load predictor models with shared embedding model
        log.info("Loading %d predictor model(s)", len(self.cfg.predictor_models))
        embedder: SentenceTransformer | None = None
        for name, model_dir in self.cfg.predictor_models.items():
            log.info("Loading predictor '%s' from %s", name, model_dir)
            predictor = ReplyPredictor(model_dir, embedder=embedder)
            if embedder is None:
                embedder = predictor.embedder  # share with subsequent predictors
            self.predictors[name] = predictor
        log.info("All predictors loaded")

        # Load LLM generator if configured
        if self.cfg.adapter_path:
            self.generator = ResponseGenerator(self.cfg.adapter_path)
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.generator.load)
            log.info("LLM generator ready")

        # Set up DM channel
        await self.notifier.setup(self, int(USER_ID))
        log.info(
            "Bot ready — threshold=%.2f, cooldown=%.0fs, channels=%s",
            self.cfg.threshold, self.cfg.notification_cooldown,
            self.cfg.channel_ids or "all",
        )

    async def on_message(self, message: discord.Message) -> None:
        # Ignore DMs
        if message.guild is None:
            return

        channel_id = str(message.channel.id)

        # Filter channels if configured
        if self.cfg.channel_ids and channel_id not in self.cfg.channel_ids:
            return

        # Convert to export format
        msg_dict = message_to_export_dict(message)

        # Get context BEFORE adding current message
        context = self.tracker.get_context(channel_id)

        # Add to tracker (updates buffer + timestamps)
        self.tracker.add_message(channel_id, msg_dict)

        # Skip prediction for bots, invalid types
        if is_bot(msg_dict):
            return
        if not is_valid_message_type(msg_dict):
            return

        # Run prediction across all models
        predict_kwargs = dict(
            message=msg_dict,
            context=context,
            channel_id=channel_id,
            user_last_channel_time=self.tracker.get_user_last_channel_time(channel_id),
            user_last_global_time=self.tracker.user_last_global_time,
            msgs_since_user_last_channel=self.tracker.get_msgs_since_user_last_channel(channel_id),
            user_recently_active_global=self.tracker.is_user_recently_active(),
        )

        all_results: dict[str, tuple[float, object]] = {}
        for name, predictor in self.predictors.items():
            prob, contribs = predictor.predict_with_contributions(**predict_kwargs)
            all_results[name] = (prob, contribs)

        # Log all probabilities on one line
        prob_parts = " | ".join(
            f"{name}={prob:.3f}" for name, (prob, _) in all_results.items()
        )
        log.info(
            "#%s %s: %s — %s",
            message.channel.name,
            message.author.name,
            prob_parts,
            message.content[:80],
        )

        # Use highest-probability model for contributions breakdown
        best_name = max(all_results, key=lambda n: all_results[n][0])
        best_prob, best_contribs = all_results[best_name]

        top = best_contribs.top_features(5)
        log.debug(
            "#%s contributions (%s): %s",
            message.channel.name,
            best_name,
            ", ".join(f"{name}={impact:+.3f}" for name, impact in top),
        )

        # Notify if any model exceeds threshold
        if best_prob >= self.cfg.threshold:
            if self.notifier.should_notify(channel_id):
                await self.notifier.notify(
                    channel_id=channel_id,
                    channel_name=message.channel.name,
                    message_content=message.content,
                    author_name=message.author.display_name,
                    probability=best_prob,
                    jump_url=message.jump_url,
                    contributions=best_contribs,
                    all_results=all_results,
                    threshold=self.cfg.threshold,
                )

                # Generate suggested reply in background
                if self.generator is not None:
                    asyncio.create_task(
                        self._generate_and_send(
                            context, msg_dict, channel_id, message.channel.name,
                        )
                    )
            else:
                log.info(
                    "#%s Suppressed (cooldown): %.3f",
                    message.channel.name, best_prob,
                )


    async def _generate_and_send(
        self,
        context: list[dict],
        msg_dict: dict,
        channel_id: str,
        channel_name: str,
    ) -> None:
        """Generate a suggested reply and send it as a follow-up DM."""
        result = await self.generator.generate_async(
            context, msg_dict, channel_id, channel_name,
        )
        if result:
            await self.notifier.send_dm(
                f"**Suggested reply** for #{channel_name}:\n> {result.response}"
            )

def main() -> None:
    """Configure logging, load config, and run the bot."""
    parser = argparse.ArgumentParser(description="MoonBot Discord bot")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging for bot modules")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.debug:
        log.setLevel(logging.DEBUG)
        logging.getLogger("bot").setLevel(logging.DEBUG)
        logging.getLogger("reply_prediction").setLevel(logging.DEBUG)

    cfg = load_config(Path(CONFIG_FILENAME))
    token = get_bot_token()

    bot = MoonBot(cfg)
    bot.run(token, log_handler=None)


if __name__ == "__main__":
    main()
