#!/usr/bin/env python3
"""Reply prediction inference.

Provides a ReplyPredictor class that loads the trained XGBoost model,
label encoders, and embedding model, then scores new messages.
"""

import math
import os
import pickle
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from xgboost import DMatrix, XGBClassifier

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import config
from pipeline.context import is_valid_message_type
from pipeline.formatting import format_message_content, get_author_id, is_bot
from reply_prediction.reply_config import CONFIG_FILENAME, load_config

# Text-based name mention pattern (two-tier to avoid false positives from "moon" the celestial body)
_NAME_PATTERN = re.compile(
    r'\bMoon\b'                                  # case-sensitive capitalized
    r'|(?i:^moon(?=[,:\s!?]|$))'                 # case-insensitive at message start
    r'|(?i:\b(?:hey|hi|yo|sup|ok|okay|thanks|thx|ty|gn|gm|wb|bruh)\s+moon\b)'  # address patterns
)


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


_SCALAR_FEATURE_NAMES_BY_STRATEGY = {
    "time_based": [
        "hour", "day_of_week", "channel_id", "author_id",
        "msg_length", "has_attachments", "user_mentioned", "name_mentioned",
        "is_reply_to_user",
        "time_since_channel", "time_since_global",
        "context_msg_count", "unique_authors",
    ],
    "message_count": [
        "hour", "day_of_week", "channel_id", "author_id",
        "msg_length", "has_attachments", "user_mentioned", "name_mentioned",
        "is_reply_to_user",
        "msgs_since_channel", "user_recently_active",
        "context_msg_count", "unique_authors",
    ],
    "none": [
        "hour", "day_of_week", "channel_id", "author_id",
        "msg_length", "has_attachments", "user_mentioned", "name_mentioned",
        "is_reply_to_user",
        "activity_unused_1", "activity_unused_2",
        "context_msg_count", "unique_authors",
    ],
}

FEATURE_DISPLAY_NAMES = {
    "hour": "hour of day",
    "day_of_week": "day of week",
    "channel_id": "channel",
    "author_id": "author",
    "msg_length": "message length",
    "has_attachments": "has attachments",
    "user_mentioned": "you were mentioned",
    "name_mentioned": "your name mentioned",
    "is_reply_to_user": "reply to you",
    "time_since_channel": "time since you posted here",
    "time_since_global": "time since you posted",
    "msgs_since_channel": "messages since you posted here",
    "user_recently_active": "you are recently active",
    "context_msg_count": "conversation activity",
    "unique_authors": "unique authors",
    "message_content": "message content",
    "conversation_context": "conversation context",
}


@dataclass
class FeatureContributions:
    """SHAP-based feature contributions for a single prediction."""

    base_value: float
    logit: float
    scalar_contribs: dict[str, float] = field(default_factory=dict)
    message_content: float = 0.0
    conversation_context: float = 0.0
    probability: float = 0.0

    def top_features(self, n: int = 3) -> list[tuple[str, float]]:
        """Return top N features by absolute percentage-point impact.

        Each value is the marginal impact on probability:
        sigmoid(logit) - sigmoid(logit - contribution).
        Positive means the feature increased the probability.
        """
        all_contribs = {**self.scalar_contribs}
        all_contribs["message_content"] = self.message_content
        all_contribs["conversation_context"] = self.conversation_context

        impacts = []
        for name, c in all_contribs.items():
            impact = _sigmoid(self.logit) - _sigmoid(self.logit - c)
            display_name = FEATURE_DISPLAY_NAMES.get(name, name)
            impacts.append((display_name, impact))

        impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        return impacts[:n]


class ReplyPredictor:
    """Predicts whether the user would reply to a given Discord message."""

    def __init__(self, model_dir: str = "reply_prediction/models",
                 embedder: SentenceTransformer | None = None):
        model_dir = Path(model_dir)

        # Load config
        self.cfg = load_config(model_dir / CONFIG_FILENAME)

        # Load XGBoost model
        self.model = XGBClassifier()
        self.model.load_model(str(model_dir / "xgb_model.json"))

        # Load label encoders
        with open(model_dir / "label_encoders.pkl", "rb") as f:
            encoders = pickle.load(f)
        self.channel_encoder = encoders["channel"]
        self.author_encoder = encoders["author"]

        # Reuse shared embedding model if provided, otherwise load a new one
        self.embedder = embedder or SentenceTransformer(self.cfg.embedding_model)

    def _encode_label(self, encoder, value: str) -> int:
        """Encode a label, mapping unseen values to __unseen__."""
        if value in encoder.classes_:
            return int(encoder.transform([value])[0])
        return int(encoder.transform(["__unseen__"])[0])

    def _parse_timestamp(self, ts: str) -> datetime:
        """Parse a Discord timestamp string."""
        ts = ts.replace("+00:00", "Z")
        if ts.endswith("Z"):
            ts = ts[:-1]
        # Normalize fractional seconds to 6 digits (Python 3.10 compat)
        if "." in ts:
            base, frac = ts.split(".")
            ts = f"{base}.{frac.ljust(6, '0')[:6]}"
        return datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)

    def _build_feature_vector(
        self,
        message: dict,
        context: list[dict],
        channel_id: str,
        user_last_channel_time: datetime | None = None,
        user_last_global_time: datetime | None = None,
        msgs_since_user_last_channel: int = 20,
        user_recently_active_global: int = 0,
    ) -> np.ndarray:
        """Build the feature vector for a message. Returns shape (1, N)."""
        msg_time = self._parse_timestamp(message["timestamp"])
        raw_content = message.get("content", "")
        author_id = get_author_id(message)

        # Time features
        hour = msg_time.hour
        day_of_week = msg_time.weekday()

        # Encoded categoricals
        channel_enc = self._encode_label(self.channel_encoder, channel_id)
        author_enc = self._encode_label(self.author_encoder, author_id)

        # Message features
        msg_length = len(raw_content)
        has_attachments = int(bool(
            message.get("attachments") or message.get("embeds")
            or message.get("stickers")
        ))

        # User mentioned
        user_mentioned = 0
        for mention in message.get("mentions", []):
            if mention.get("id") == config.USER_ID:
                user_mentioned = 1
                break

        # Name mentioned in text (without @ping)
        name_mentioned = int(bool(_NAME_PATTERN.search(raw_content)))

        # Is reply to user
        is_reply_to_user = 0
        ref = message.get("reference")
        if ref and ref.get("messageId"):
            # Check context for the referenced message
            ref_id = ref["messageId"]
            for ctx_msg in context:
                if ctx_msg.get("id") == ref_id:
                    if get_author_id(ctx_msg) == config.USER_ID:
                        is_reply_to_user = 1
                    break

        # Activity features (positions 9-10) — strategy-dependent
        if self.cfg.activity_features == "time_based":
            time_cap = self.cfg.time_cap
            if user_last_channel_time:
                delta = (msg_time - user_last_channel_time).total_seconds()
                activity_feat_1 = math.log1p(min(max(delta, 0), time_cap))
            else:
                activity_feat_1 = math.log1p(time_cap)

            if user_last_global_time:
                delta = (msg_time - user_last_global_time).total_seconds()
                activity_feat_2 = math.log1p(min(max(delta, 0), time_cap))
            else:
                activity_feat_2 = math.log1p(time_cap)

        elif self.cfg.activity_features == "message_count":
            activity_feat_1 = min(msgs_since_user_last_channel, self.cfg.msgs_since_cap)
            activity_feat_2 = user_recently_active_global

        else:  # "none"
            activity_feat_1 = 0
            activity_feat_2 = 0

        # Context features
        valid_context = [
            c for c in context
            if is_valid_message_type(c) and not is_bot(c)
        ]
        context_msg_count = len(valid_context)
        unique_authors = len(set(get_author_id(c) for c in valid_context))

        # Scalar features
        scalar = [
            hour, day_of_week, channel_enc, author_enc,
            msg_length, has_attachments, user_mentioned, name_mentioned,
            is_reply_to_user,
            activity_feat_1, activity_feat_2,
            context_msg_count, unique_authors,
        ]

        # Embeddings
        trigger_text = raw_content.strip() if raw_content.strip() else "[empty]"
        trigger_emb = self.embedder.encode([trigger_text], convert_to_numpy=True)[0]

        if valid_context:
            ctx_texts = [
                c.get("content", "").strip() or "[empty]"
                for c in valid_context
            ]
            ctx_embs = self.embedder.encode(ctx_texts, convert_to_numpy=True)
            context_emb = ctx_embs.mean(axis=0)
        else:
            context_emb = np.zeros(self.cfg.embedding_dim, dtype=np.float32)

        # Build feature vector
        embedding_dim = self.cfg.embedding_dim
        feature_vec = np.zeros((1, 13 + embedding_dim * 2), dtype=np.float32)
        feature_vec[0, :13] = scalar
        feature_vec[0, 13:13 + embedding_dim] = trigger_emb
        feature_vec[0, 13 + embedding_dim:] = context_emb

        return feature_vec

    def predict(
        self,
        message: dict,
        context: list[dict],
        channel_id: str,
        user_last_channel_time: datetime | None = None,
        user_last_global_time: datetime | None = None,
        msgs_since_user_last_channel: int = 20,
        user_recently_active_global: int = 0,
    ) -> float:
        """Predict probability that the user would reply to this message.

        Args:
            message: Discord message dict (same format as exports)
            context: List of preceding message dicts (up to CONTEXT_WINDOW)
            channel_id: The channel ID where this message was posted
            user_last_channel_time: When user last posted in this channel (time_based)
            user_last_global_time: When user last posted anywhere (time_based)
            msgs_since_user_last_channel: Messages since user's last post here (message_count)
            user_recently_active_global: Binary 0/1 if user active recently (message_count)

        Returns:
            Probability between 0 and 1.
        """
        feature_vec = self._build_feature_vector(
            message, context, channel_id,
            user_last_channel_time, user_last_global_time,
            msgs_since_user_last_channel, user_recently_active_global,
        )
        proba = self.model.predict_proba(feature_vec)[0, 1]
        return float(proba)

    def predict_with_contributions(
        self,
        message: dict,
        context: list[dict],
        channel_id: str,
        user_last_channel_time: datetime | None = None,
        user_last_global_time: datetime | None = None,
        msgs_since_user_last_channel: int = 20,
        user_recently_active_global: int = 0,
    ) -> tuple[float, FeatureContributions]:
        """Predict probability and return per-feature SHAP contributions.

        Returns:
            (probability, FeatureContributions) tuple.
        """
        feature_vec = self._build_feature_vector(
            message, context, channel_id,
            user_last_channel_time, user_last_global_time,
            msgs_since_user_last_channel, user_recently_active_global,
        )

        # Get probability
        proba = float(self.model.predict_proba(feature_vec)[0, 1])

        # Get SHAP contributions via TreeSHAP (exact, built into XGBoost)
        booster = self.model.get_booster()
        dmat = DMatrix(feature_vec)
        contribs = booster.predict(dmat, pred_contribs=True)  # shape (1, n_features+1)
        contribs = contribs[0]  # flatten to 1D

        embedding_dim = self.cfg.embedding_dim
        n_scalar = 13

        # Scalar contributions (13 features)
        scalar_names = _SCALAR_FEATURE_NAMES_BY_STRATEGY.get(
            self.cfg.activity_features, _SCALAR_FEATURE_NAMES_BY_STRATEGY["message_count"]
        )
        scalar_contribs = {
            name: float(contribs[i])
            for i, name in enumerate(scalar_names)
        }

        # Sum embedding contributions into two groups
        trigger_start = n_scalar
        trigger_end = trigger_start + embedding_dim
        context_start = trigger_end
        context_end = context_start + embedding_dim

        message_content = float(contribs[trigger_start:trigger_end].sum())
        conversation_context = float(contribs[context_start:context_end].sum())

        # Bias is the last element
        base_value = float(contribs[-1])

        # Total logit (base + all contributions)
        logit = float(contribs.sum())

        return proba, FeatureContributions(
            base_value=base_value,
            logit=logit,
            scalar_contribs=scalar_contribs,
            message_content=message_content,
            conversation_context=conversation_context,
            probability=proba,
        )
