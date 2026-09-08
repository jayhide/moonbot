"""LLM response generation for the Discord bot.

Loads a fine-tuned LoRA adapter and generates suggested replies
using the shared pipeline functions (no logic duplication).
"""

import asyncio
import logging
from pathlib import Path

from inference import InferenceResult, generate_response, load_model, unload_model
from pipeline.config import CONTEXT_WINDOW, USER_ID
from pipeline.context import collect_context
from pipeline.sample import ConversationSample, truncate_and_prepare

log = logging.getLogger(__name__)


class ResponseGenerator:
    """Manages model lifecycle and async response generation."""

    def __init__(self, adapter_path: str):
        self._adapter_path = Path(adapter_path)
        self._model = None
        self._tokenizer = None
        self._model_config = None
        self._generating = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the fine-tuned model (blocking — call via run_in_executor)."""
        log.info("Loading LLM from %s", self._adapter_path)
        self._model, self._tokenizer, self._model_config = load_model(
            self._adapter_path
        )
        log.info("LLM loaded")

    def unload(self) -> None:
        """Free GPU memory."""
        if self._model is not None:
            unload_model(self._model, self._tokenizer)
            self._model = None
            self._tokenizer = None

    @staticmethod
    def build_sample(
        context_messages: list[dict],
        trigger_message: dict,
        channel_id: str,
        channel_name: str,
    ) -> ConversationSample:
        """Build a ConversationSample from tracker context + trigger message.

        Args:
            context_messages: Messages from tracker BEFORE the trigger.
            trigger_message: The message that triggered the prediction.
            channel_id: Channel ID string.
            channel_name: Channel name string.
        """
        all_messages = context_messages + [trigger_message]
        message_lookup = {m.get("id", ""): m for m in all_messages}

        context = collect_context(
            all_messages,
            end_idx=len(all_messages),
            window=CONTEXT_WINDOW,
            current_msg=trigger_message,
            message_lookup=message_lookup,
        )

        return ConversationSample(
            id=trigger_message.get("id", ""),
            channel_id=channel_id,
            channel_name=channel_name,
            context=context,
            response=None,
        )

    def _generate_sync(
        self,
        context_messages: list[dict],
        trigger_message: dict,
        channel_id: str,
        channel_name: str,
    ) -> InferenceResult:
        """Synchronous generation (runs in executor thread)."""
        sample = self.build_sample(
            context_messages, trigger_message, channel_id, channel_name
        )
        prepared, _, _ = truncate_and_prepare(
            sample, self._model_config, self._tokenizer,
            self._model_config.max_seq_length, USER_ID
        )
        return generate_response(
            self._model,
            self._tokenizer,
            prepared,
            model_config=self._model_config,
        )

    async def generate_async(
        self,
        context_messages: list[dict],
        trigger_message: dict,
        channel_id: str,
        channel_name: str,
    ) -> InferenceResult | None:
        """Generate a response without blocking the event loop.

        Returns None if already generating (skip-if-busy).
        """
        if not self.is_loaded:
            log.warning("Generator not loaded, skipping")
            return None

        if self._generating:
            log.info("Already generating, skipping")
            return None

        self._generating = True
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                self._generate_sync,
                context_messages,
                trigger_message,
                channel_id,
                channel_name,
            )
        except Exception:
            log.exception("Generation failed")
            return None
        finally:
            self._generating = False
