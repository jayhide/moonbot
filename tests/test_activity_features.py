"""Tests for configurable activity features in reply prediction."""

import math
from datetime import datetime, timezone, timedelta
from unittest.mock import patch

import pytest

from reply_prediction.reply_config import ReplyConfig, load_config
from bot.tracker import ChannelTracker, MessageTracker


def make_msg(
    content="hello",
    author="User",
    author_id="1",
    msg_id="100",
    msg_type="Default",
    is_bot=False,
    timestamp="2025-01-01T10:00:00Z",
    reference=None,
    attachments=None,
    embeds=None,
    stickers=None,
    mentions=None,
    channel_id=None,
    channel_name=None,
):
    """Helper to create a Discord message dict."""
    msg = {
        "id": msg_id,
        "content": content,
        "type": msg_type,
        "timestamp": timestamp,
        "author": {
            "name": author,
            "id": author_id,
            "isBot": is_bot,
        },
        "attachments": attachments or [],
        "embeds": embeds or [],
        "stickers": stickers or [],
        "mentions": mentions or [],
    }
    if reference:
        msg["reference"] = reference
    if channel_id:
        msg["_channel_id"] = channel_id
    if channel_name:
        msg["_channel_name"] = channel_name
    return msg


# --- Config validation ---

class TestConfigValidation:
    def test_default_is_message_count(self):
        cfg = ReplyConfig()
        assert cfg.activity_features == "message_count"

    def test_time_based(self):
        cfg = ReplyConfig(activity_features="time_based")
        assert cfg.activity_features == "time_based"
        assert cfg.time_cap == 604800

    def test_none(self):
        cfg = ReplyConfig(activity_features="none")
        assert cfg.activity_features == "none"

    def test_message_count_defaults(self):
        cfg = ReplyConfig(activity_features="message_count")
        assert cfg.msgs_since_cap == 20
        assert cfg.recent_active_window == 1800

    def test_backward_compat_old_config(self, tmp_path):
        """Config files without activity_features load cleanly."""
        config_file = tmp_path / "reply_config.json"
        config_file.write_text('{"time_cap": 604800, "reply_window": 600}')
        cfg = load_config(config_file)
        assert cfg.activity_features == "message_count"  # default
        assert cfg.time_cap == 604800

    def test_unknown_fields_ignored(self, tmp_path):
        """Extra fields in JSON are silently ignored."""
        config_file = tmp_path / "reply_config.json"
        config_file.write_text('{"activity_features": "time_based", "bogus_field": 42}')
        cfg = load_config(config_file)
        assert cfg.activity_features == "time_based"


# --- Feature extraction logic ---

class TestActivityFeatureComputation:
    """Test the activity feature computation logic extracted from extract_features.py.

    We test the core computation patterns directly rather than calling the full
    extract_features_from_exports (which requires embeddings and full export data).
    """

    def _compute_activity_features(self, cfg, local_user_last_channel, msgs_since_user_last,
                                   msg_time, all_user_timestamps):
        """Replicate the activity feature computation from extract_features.py."""
        import bisect

        time_cap = cfg.time_cap

        if cfg.activity_features == "time_based":
            if local_user_last_channel:
                delta = (msg_time - local_user_last_channel).total_seconds()
                feat_1 = math.log1p(min(max(delta, 0), time_cap))
            else:
                feat_1 = math.log1p(time_cap)

            msg_ts = msg_time.timestamp()
            idx = bisect.bisect_left(all_user_timestamps, msg_ts)
            if idx > 0:
                delta = msg_ts - all_user_timestamps[idx - 1]
                feat_2 = math.log1p(min(max(delta, 0), time_cap))
            else:
                feat_2 = math.log1p(time_cap)

        elif cfg.activity_features == "message_count":
            feat_1 = min(msgs_since_user_last, cfg.msgs_since_cap)

            msg_ts = msg_time.timestamp()
            idx = bisect.bisect_left(all_user_timestamps, msg_ts)
            if idx > 0:
                delta = msg_ts - all_user_timestamps[idx - 1]
                feat_2 = 1 if delta <= cfg.recent_active_window else 0
            else:
                feat_2 = 0

        else:  # "none"
            feat_1 = 0
            feat_2 = 0

        return feat_1, feat_2

    # -- message_count strategy --

    def test_message_count_basic(self):
        cfg = ReplyConfig(activity_features="message_count", msgs_since_cap=20)
        msg_time = datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc)
        user_ts = datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc).timestamp()

        f1, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=None, msgs_since_user_last=3,
            msg_time=msg_time, all_user_timestamps=[user_ts],
        )
        assert f1 == 3  # msgs_since_user_last
        assert f2 == 1  # user active 5 min ago (within 1800s)

    def test_message_count_capped(self):
        cfg = ReplyConfig(activity_features="message_count", msgs_since_cap=10)
        msg_time = datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc)

        f1, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=None, msgs_since_user_last=25,
            msg_time=msg_time, all_user_timestamps=[],
        )
        assert f1 == 10  # capped at msgs_since_cap

    def test_message_count_never_posted_channel(self):
        cfg = ReplyConfig(activity_features="message_count", msgs_since_cap=20)
        msg_time = datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc)

        f1, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=None, msgs_since_user_last=20,
            msg_time=msg_time, all_user_timestamps=[],
        )
        assert f1 == 20  # cap value
        assert f2 == 0   # never posted anywhere

    def test_message_count_user_active_within_window(self):
        cfg = ReplyConfig(activity_features="message_count", recent_active_window=1800)
        msg_time = datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc)
        # User posted 5 min ago
        user_ts = datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc).timestamp()

        _, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=None, msgs_since_user_last=0,
            msg_time=msg_time, all_user_timestamps=[user_ts],
        )
        assert f2 == 1

    def test_message_count_user_not_active(self):
        cfg = ReplyConfig(activity_features="message_count", recent_active_window=1800)
        msg_time = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
        # User posted 2 hours ago
        user_ts = datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc).timestamp()

        _, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=None, msgs_since_user_last=0,
            msg_time=msg_time, all_user_timestamps=[user_ts],
        )
        assert f2 == 0

    # -- time_based strategy --

    def test_time_based_basic(self):
        cfg = ReplyConfig(activity_features="time_based", time_cap=604800)
        msg_time = datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc)
        user_channel_time = datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc)
        user_ts = user_channel_time.timestamp()

        f1, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=user_channel_time, msgs_since_user_last=0,
            msg_time=msg_time, all_user_timestamps=[user_ts],
        )
        assert f1 == pytest.approx(math.log1p(300))  # 5 min = 300s
        assert f2 == pytest.approx(math.log1p(300))

    def test_time_based_never_posted(self):
        cfg = ReplyConfig(activity_features="time_based", time_cap=604800)
        msg_time = datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc)

        f1, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=None, msgs_since_user_last=0,
            msg_time=msg_time, all_user_timestamps=[],
        )
        assert f1 == pytest.approx(math.log1p(604800))
        assert f2 == pytest.approx(math.log1p(604800))

    def test_time_based_capped(self):
        cfg = ReplyConfig(activity_features="time_based", time_cap=3600)
        msg_time = datetime(2025, 1, 2, 10, 0, tzinfo=timezone.utc)
        # User posted 24 hours ago
        user_channel_time = datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc)

        f1, _ = self._compute_activity_features(
            cfg, local_user_last_channel=user_channel_time, msgs_since_user_last=0,
            msg_time=msg_time, all_user_timestamps=[user_channel_time.timestamp()],
        )
        assert f1 == pytest.approx(math.log1p(3600))  # capped

    # -- none strategy --

    def test_none_always_zero(self):
        cfg = ReplyConfig(activity_features="none")
        msg_time = datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc)
        user_ts = datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc).timestamp()

        f1, f2 = self._compute_activity_features(
            cfg, local_user_last_channel=datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc),
            msgs_since_user_last=3,
            msg_time=msg_time, all_user_timestamps=[user_ts],
        )
        assert f1 == 0
        assert f2 == 0


# --- Feature names ---

class TestFeatureNames:
    def test_time_based_names(self):
        from reply_prediction.predict import _SCALAR_FEATURE_NAMES_BY_STRATEGY
        names = _SCALAR_FEATURE_NAMES_BY_STRATEGY["time_based"]
        assert names[9] == "time_since_channel"
        assert names[10] == "time_since_global"
        assert len(names) == 13

    def test_message_count_names(self):
        from reply_prediction.predict import _SCALAR_FEATURE_NAMES_BY_STRATEGY
        names = _SCALAR_FEATURE_NAMES_BY_STRATEGY["message_count"]
        assert names[9] == "msgs_since_channel"
        assert names[10] == "user_recently_active"
        assert len(names) == 13

    def test_none_names(self):
        from reply_prediction.predict import _SCALAR_FEATURE_NAMES_BY_STRATEGY
        names = _SCALAR_FEATURE_NAMES_BY_STRATEGY["none"]
        assert names[9] == "activity_unused_1"
        assert names[10] == "activity_unused_2"
        assert len(names) == 13

    def test_display_names_include_new(self):
        from reply_prediction.predict import FEATURE_DISPLAY_NAMES
        assert "msgs_since_channel" in FEATURE_DISPLAY_NAMES
        assert "user_recently_active" in FEATURE_DISPLAY_NAMES


# --- Tracker ---

USER_ID = "111111111111111111"


class TestChannelTracker:
    def test_initial_count_is_cap(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            ct = ChannelTracker()
            assert ct.msgs_since_user_last == 20  # starts at cap

    def test_user_post_resets_counter(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            ct = ChannelTracker()
            ct.add_message(make_msg(author_id="other1", content="hi"))
            ct.add_message(make_msg(author_id="other2", content="hey"))
            # Still at cap since user never posted
            assert ct.msgs_since_user_last == 20

            # User posts -> resets to 0
            ct.add_message(make_msg(author_id=USER_ID, content="hello"))
            assert ct.msgs_since_user_last == 0

    def test_user_post_then_others(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            ct = ChannelTracker()

            # User posts -> reset to 0
            ct.add_message(make_msg(author_id=USER_ID, content="hello"))
            assert ct.msgs_since_user_last == 0

            # 3 non-user messages
            ct.add_message(make_msg(author_id="other1", content="hey"))
            assert ct.msgs_since_user_last == 1
            ct.add_message(make_msg(author_id="other2", content="sup"))
            assert ct.msgs_since_user_last == 2
            ct.add_message(make_msg(author_id="other3", content="yo"))
            assert ct.msgs_since_user_last == 3

    def test_bot_messages_dont_increment(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            ct = ChannelTracker()
            ct.add_message(make_msg(author_id=USER_ID, content="hello"))
            assert ct.msgs_since_user_last == 0

            ct.add_message(make_msg(author_id="bot1", content="beep", is_bot=True))
            assert ct.msgs_since_user_last == 0

    def test_system_messages_dont_increment(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            ct = ChannelTracker()
            ct.add_message(make_msg(author_id=USER_ID, content="hello"))
            assert ct.msgs_since_user_last == 0

            ct.add_message(make_msg(
                author_id="other", content="pinned a message",
                msg_type="ChannelPinnedMessage",
            ))
            assert ct.msgs_since_user_last == 0

    def test_counter_caps_at_20(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            ct = ChannelTracker()
            ct.add_message(make_msg(author_id=USER_ID, content="hello"))

            for i in range(25):
                ct.add_message(make_msg(author_id=f"other{i}", content=f"msg{i}"))

            assert ct.msgs_since_user_last == 20

    def test_user_last_time_still_works(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            ct = ChannelTracker()
            assert ct.user_last_time is None

            ct.add_message(make_msg(author_id=USER_ID, content="hello"))
            assert ct.user_last_time is not None


class TestMessageTracker:
    def test_is_user_recently_active_within_window(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            mt = MessageTracker()
            mt.add_message("ch1", make_msg(author_id=USER_ID, content="hi"))
            # Just posted, should be active
            assert mt.is_user_recently_active(window=1800) == 1

    def test_is_user_recently_active_no_data(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            mt = MessageTracker()
            assert mt.is_user_recently_active() == 0

    def test_is_user_recently_active_outside_window(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            mt = MessageTracker()
            mt.add_message("ch1", make_msg(author_id=USER_ID, content="hi"))
            # Fake the time to be old
            mt.user_last_global_time = datetime.now(timezone.utc) - timedelta(hours=2)
            assert mt.is_user_recently_active(window=1800) == 0

    def test_get_msgs_since_user_last_channel(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            mt = MessageTracker()
            mt.add_message("ch1", make_msg(author_id=USER_ID, content="hi"))
            mt.add_message("ch1", make_msg(author_id="other", content="hey"))
            assert mt.get_msgs_since_user_last_channel("ch1") == 1

    def test_get_user_last_channel_time_still_works(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            mt = MessageTracker()
            assert mt.get_user_last_channel_time("ch1") is None
            mt.add_message("ch1", make_msg(author_id=USER_ID, content="hi"))
            assert mt.get_user_last_channel_time("ch1") is not None

    def test_new_channel_has_default_count(self):
        with patch("bot.tracker.USER_ID", USER_ID):
            mt = MessageTracker()
            assert mt.get_msgs_since_user_last_channel("never_seen") == 20
