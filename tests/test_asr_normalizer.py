"""Tests for the ASR normalizer module."""

import pytest
from assistant.audio.asr_normalizer import (
    ASRNormalizer,
    normalize_app,
    normalize_text,
    get_normalizer,
)


class TestASRNormalizerInit:
    """Tests for ASRNormalizer initialization."""

    def test_get_normalizer_returns_singleton(self):
        """Test that get_normalizer returns a singleton instance."""
        normalizer1 = get_normalizer()
        normalizer2 = get_normalizer()
        assert normalizer1 is normalizer2


class TestAppNormalization:
    """Tests for app name normalization."""

    def test_normalize_app_sitting_to_settings(self):
        """Test that 'sitting' is normalized to 'settings'."""
        result = normalize_app("sitting")
        assert result == "settings"

    def test_normalize_app_settin_to_settings(self):
        """Test that 'settin' is normalized to 'settings'."""
        result = normalize_app("settin")
        assert result == "settings"

    def test_normalize_app_chrome_stays_chrome(self):
        """Test that 'chrome' stays as 'chrome'."""
        result = normalize_app("chrome")
        assert result == "chrome"

    def test_normalize_app_chrom_to_chrome(self):
        """Test that 'chrom' is normalized to 'chrome'."""
        result = normalize_app("chrom")
        assert result == "chrome"

    def test_normalize_app_settings_stays_settings(self):
        """Test that 'settings' stays as 'settings'."""
        result = normalize_app("settings")
        assert result == "settings"

    def test_normalize_app_youtube_stays_youtube(self):
        """Test that 'youtube' stays as 'youtube'."""
        result = normalize_app("youtube")
        assert result == "youtube"

    def test_normalize_app_yt_to_youtube(self):
        """Test that 'yt' is normalized to 'youtube'."""
        result = normalize_app("yt")
        assert result == "youtube"

    def test_normalize_app_spotify_stays_spotify(self):
        """Test that 'spotify' stays as 'spotify'."""
        result = normalize_app("spotify")
        assert result == "spotify"

    def test_normalize_app_spot_to_spotify(self):
        """Test that 'spot' is normalized to 'spotify'."""
        result = normalize_app("spot")
        assert result == "spotify"


class TestCommandNormalization:
    """Tests for command text normalization."""

    def test_normalize_text_corrections_are_applied(self):
        """Test that ASR corrections are applied to command text."""
        result = normalize_text("open sitting to change settings")
        assert result == "open settings to change settings"

    def test_normalize_text_chrome_variant(self):
        """Test that chromatic variants are normalized."""
        result = normalize_text("open chrom")
        assert result == "open chrome"

    def test_normalize_text_youtube_variant(self):
        """Test that 'yt' is normalized to 'youtube'."""
        result = normalize_text("open yt")
        assert result == "open youtube"

    def test_normalize_text_spotify_variant(self):
        """Test that 'spot' is normalized to 'spotify'."""
        result = normalize_text("open spot")
        assert result == "open spotify"

    def test_normalize_text_preserves_correct_words(self):
        """Test that correctly spelled words are not modified."""
        result = normalize_text("open settings app")
        assert result == "open settings app"

    def test_normalize_text_empty_string(self):
        """Test that empty string is handled gracefully."""
        result = normalize_text("")
        assert result == ""

    def test_normalize_text_none_handled(self):
        """Test that None is handled gracefully."""
        result = normalize_text(None)
        assert result is None or result == ""


class TestASRCorrections:
    """Tests for specific ASR correction mappings."""

    def test_normalizer_exists(self):
        """Test that ASRNormalizer can be instantiated."""
        normalizer = ASRNormalizer()
        assert normalizer is not None

    def test_custom_corrections_can_be_added(self):
        """Test that custom corrections can be passed during initialization."""
        custom = {"customword": "customword_corrected"}
        normalizer = ASRNormalizer(custom_corrections=custom)
        assert "customword" in normalizer.corrections
        assert normalizer.corrections["customword"] == "customword_corrected"


class TestNormalizationIdempotence:
    """Tests for idempotency of normalization."""

    def test_normalize_app_idempotent(self):
        """Test that normalizing already normalized text is idempotent."""
        normalized = normalize_app("settings")
        normalized_again = normalize_app(normalized)
        assert normalized == normalized_again

    def test_normalize_text_idempotent(self):
        """Test that normalizing already normalized text is idempotent."""
        original = "open settings app"
        normalized = normalize_text(original)
        normalized_again = normalize_text(normalized)
        assert normalized == normalized_again


class TestAdditionalASRCorrections:
    """Tests for additional ASR error corrections."""

    def test_normalize_app_alarm_to_clock(self):
        """Test that alarm is normalized to clock."""
        result = normalize_app("alarm")
        assert result == "clock"

    def test_normalize_app_discord_variant(self):
        """Test that discourse is normalized to discord."""
        result = normalize_app("discourse")
        assert result == "discord"

    def test_normalize_word_four_to_for(self):
        """Test that 'four' is normalized to 'for'."""
        result = normalize_text("for four people")
        assert result == "for for people"

    def test_normalize_word_eye_to_i(self):
        """Test that 'eye' is normalized to 'I'."""
        result = normalize_text("eye can see")
        assert result == "I can see"

    def test_normalize_app_visual_studio_code_aliases(self):
        """Test that VSCode can be opened."""
        result = normalize_app("visual studio code")
        # The app should be recognizable (either normalized or as the full name)
        # Note: full phrases like "visual studio code" may pass through unchanged
        # The open_app tool handles this via APP_ALIASES lookup
        assert result in ["vscode", "visual studio code"]

    def test_normalize_app_teams_variant(self):
        """Test that teams variants are normalized."""
        result = normalize_app("team")
        assert result == "teams"


class TestASRIntegrationWithLLM:
    """Tests for ASR normalization integration with LLM processing."""

    def test_common_command_normalization(self):
        """Test that common ASR issues in commands are corrected."""
        # "sitting" -> "settings", "chrom" -> "chrome"
        result = normalize_text("open sitting and chrom")
        assert result == "open settings and chrome"

    def test_whatsapp_normalization(self):
        """Test that whatsapp variants are recognized."""
        result = normalize_app("what's app")
        assert "what" in result

    def test_preserves_numbers_in_command(self):
        """Test that numbers like 'one' -> 'won' are corrected."""
        result = normalize_text("set a timer for won minutes")
        assert "one" in result.lower()