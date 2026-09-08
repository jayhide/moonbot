"""Tests for the name_mentioned regex pattern used in reply prediction."""

import pytest

from reply_prediction.predict import _NAME_PATTERN


def _matches(text: str) -> bool:
    return bool(_NAME_PATTERN.search(text))


# --- Should match: capitalized "Moon" as a standalone word ---

class TestCapitalizedMoon:
    def test_start_of_message(self):
        assert _matches("Moon you there?")

    def test_mid_sentence(self):
        assert _matches("hey Moon what do you think?")

    def test_end_of_sentence(self):
        assert _matches("what do you think Moon")

    def test_standalone(self):
        assert _matches("Moon")

    def test_with_punctuation(self):
        assert _matches("Moon, come here")
        assert _matches("Moon!")
        assert _matches("Moon?")


# --- Should match: case-insensitive at start of message ---

class TestStartOfMessage:
    def test_lowercase_with_comma(self):
        assert _matches("moon, what's up")

    def test_lowercase_with_space(self):
        assert _matches("moon you there?")

    def test_lowercase_with_colon(self):
        assert _matches("moon: thoughts?")

    def test_lowercase_alone(self):
        assert _matches("moon")

    def test_uppercase_at_start(self):
        assert _matches("MOON what do you think")

    def test_mixed_case_at_start(self):
        assert _matches("MoOn, hello")


# --- Should match: greeting/address patterns ---

class TestAddressPatterns:
    def test_hey(self):
        assert _matches("hey moon")
        assert _matches("Hey Moon")

    def test_hi(self):
        assert _matches("hi moon")

    def test_yo(self):
        assert _matches("yo moon")

    def test_sup(self):
        assert _matches("sup moon")

    def test_ok(self):
        assert _matches("ok moon sounds good")

    def test_okay(self):
        assert _matches("okay moon")

    def test_thanks(self):
        assert _matches("thanks moon")

    def test_thx(self):
        assert _matches("thx moon")

    def test_ty(self):
        assert _matches("ty moon")

    def test_gn(self):
        assert _matches("gn moon")

    def test_gm(self):
        assert _matches("gm moon")

    def test_wb(self):
        assert _matches("wb moon")

    def test_bruh(self):
        assert _matches("bruh moon")

    def test_address_mid_sentence(self):
        assert _matches("lol hey moon what's good")

    def test_address_case_insensitive(self):
        assert _matches("HEY MOON")
        assert _matches("Thanks Moon")


# --- Should NOT match: celestial body / compound words ---

class TestFalsePositives:
    def test_lowercase_mid_sentence(self):
        assert not _matches("the moon is bright")

    def test_lowercase_end_sentence(self):
        assert not _matches("i love the moon")

    def test_compound_moonlight(self):
        assert not _matches("moonlight sonata")

    def test_compound_moonrise(self):
        assert not _matches("moonrise kingdom")

    def test_compound_moondance(self):
        assert not _matches("moondance")

    def test_full_moon(self):
        assert not _matches("full moon tonight")

    def test_moon_phase(self):
        assert not _matches("the moon phase is waning")

    def test_sailor_moon_lowercase(self):
        assert not _matches("i watched sailor moon last night")

    def test_blood_moon(self):
        assert not _matches("did you see the blood moon")

    def test_to_the_moon(self):
        assert not _matches("this stock is going to the moon")
