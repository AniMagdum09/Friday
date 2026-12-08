"""ASR (Automatic Speech Recognition) normalization layer to handle common transcription errors.

This module provides preprocessing to correct frequent ASR inaccuracies before
processing text with the agent, improving tool selection accuracy for names
and commands that are commonly mis-transcribed.
"""

from typing import Dict, List, Optional, Set, FrozenSet
from difflib import SequenceMatcher
import re


# Common ASR error corrections: (incorrect, correct) pairs
# Only one-way mappings - we correct ASR errors, not "valid" words
ASR_CORRECTIONS = {
    # Common "sitting" -> "settings" (ASR often confuses these)
    "sitting": "settings",
    "settin": "settings",
    "setting": "settings",
    "sutting": "opening",

    # App name confusions (ASR mishearing)
    "fear": "gear",  # "gear" misheard as "fear"
    "sear": "share",  # "share" misheard
    "shell": "skill",  # "skill" misheard

    # "I" vs "eye" confusions
    "eye": "I",
    "i": "I",

    # Common word confusions due to ASR
    "four": "for",
    "too": "to",
    "two": "to",
    "eight": "ate",

    # Date/time confusions
    "sicks": "six",
    "din": "ten",
    "ten": "ten",

    # Number confusions
    "won": "one",
    "won't": "one",
    "forr": "for",

    # "Play" vs "Pause" confusions (common in voice commands)
    "pley": "play",
    "paws": "pause",

    # "Next" confusions
    "nex": "next",
}

# Phonetic groups for app name variations
# Format: (canonical_form, [variants...])
# The first element is ALWAYS the canonical (correct) form
ASR_PHONETIC_GROUPS = [
    # App name variations - canonical form first
    ("chrome", ["chromium", "chrom", "crome", "krome"]),
    ("spotify", ["spot", "spots", "spoty", "spofiy"]),
    ("vscode", ["vsc", "vscod", "code"]),
    ("notepad", ["notes", "note", "notepads", "note pad"]),
    ("calculator", ["calc", "calculatior", "calculater", "calc", "calulator"]),
    ("discord", ["discourse", "discor", "disord", "disc"]),
    ("teams", ["microsoft teams", "ms teams", "msteams", "teams", "team"]),
    ("youtube", ["yt", "yute", "you tube", "youtube", "tub"]),
    ("settings", ["sitting", "settin", "setting", "settings", "settins"]),
    ("outlook", ["email", "mail", "outllok", "outlk"]),
    ("slack", ["slacks", "slack", "slak", "slakc"]),
    ("whatsapp", ["what's app", "what'sap", "whats ap", "whatsapp", "wap"]),
    ("clock", ["alarm", "cloc", "clock", "clok"]),
    ("calendar", ["calender", "calandar", "calendar", "kalendr"]),
]

# App names that can be opened (for direct lookup)
APP_NAMES: Set[str] = {
    # Windows executables
    "chrome", "google chrome", "spotify", "spotify web", "vscode",
    "visual studio code", "notepad", "text editor", "calculator",
    "clock", "alarm", "calendar", "slack", "discord", "teams", "zoom",
    "terminal", "cmd", "command prompt", "setting", "settings",
    "sitting", "calc", "calculatior", "explorer", "file explorer",
    "outlook", "email", "mail", "task manager", "taskmgr", "system monitor",
    "youtube", "yt", "timer", "timers",
    # Common ASR error variants
    "crome", "chrom", "clok", "cloc",
}


def _get_canonical_form(word: str) -> Optional[str]:
    """Get the canonical form of a word from phonetic groups.

    Args:
        word: The word to find canonical form for

    Returns:
        Canonical form if word is in a group, None otherwise
    """
    word_lower = word.lower()
    for canonical, variants in ASR_PHONETIC_GROUPS:
        if word_lower == canonical or word_lower in variants:
            return canonical
    return None


class ASRNormalizer:
    """Normalizes transcribed text to correct common ASR errors.

    Uses multiple strategies:
    1. Exact replacement of known ASR errors
    2. Phonetic group matching for app name variations
    """

    def __init__(self, custom_corrections: Optional[Dict[str, str]] = None):
        """Initialize the ASR normalizer.

        Args:
            custom_corrections: Additional word pairs to add to the correction map
        """
        from assistant.tools.open_app import APP_ALIASES

        # Build the correction map
        self.corrections = dict(ASR_CORRECTIONS)
        if custom_corrections:
            self.corrections.update(custom_corrections)

        # Build lookup sets from APP_ALIASES
        self._app_names_lower = {name.lower() for name in APP_ALIASES.keys()}

    def _find_best_match(self, word: str, candidates: Set[str], threshold: float = 0.75) -> Optional[str]:
        """Find the best matching word from candidates using fuzzy matching.

        Args:
            word: The word to match
            candidates: Set of candidate words
            threshold: Similarity threshold (0-1)

        Returns:
            Best match if similarity > threshold, else None
        """
        word_lower = word.lower()

        # Exact match first
        if word_lower in candidates:
            return word_lower

        # Fuzzy matching
        best_match = None
        best_ratio = 0.0

        for candidate in candidates:
            ratio = SequenceMatcher(None, word_lower, candidate).ratio()
            if ratio > best_ratio and ratio >= threshold:
                best_ratio = ratio
                best_match = candidate

        return best_match

    def normalize_app_name(self, app_name: str) -> str:
        """Normalize an app name to handle ASR errors and variations.

        Args:
            app_name: The app name as transcribed by ASR

        Returns:
            Normalized app name that should match an alias/key in APP_ALIASES
        """
        if not app_name:
            return app_name

        normalized = app_name.lower().strip()

        # 1. Direct correction from ASR_CORRECTIONS (one-way only)
        if normalized in self.corrections:
            corrected = self.corrections[normalized]
            if corrected in self._app_names_lower:
                return corrected

        # 2. Check if already a valid alias
        if normalized in self._app_names_lower:
            return normalized

        # 3. Remove common false prefixes (e.g., "open chrome" -> "chrome")
        for prefix in ["open", "the", "to", "on", "a", "an"]:
            if normalized.startswith(prefix + " "):
                without_prefix = normalized[len(prefix) + 1:]
                if without_prefix in self._app_names_lower:
                    return without_prefix
                # Try correcting the remainder
                if without_prefix in self.corrections:
                    corrected = self.corrections[without_prefix]
                    if corrected in self._app_names_lower:
                        return corrected

        # 4. Phonetic group matching - find canonical form
        canonical = _get_canonical_form(normalized)
        if canonical and canonical in self._app_names_lower:
            return canonical

        # 5. Fuzzy match against alias names (as last resort for typos)
        fuzzy_match = self._find_best_match(normalized, self._app_names_lower)
        if fuzzy_match:
            return fuzzy_match

        return normalized

    def normalize_command(self, text: str) -> str:
        """Normalize a full command text to correct common ASR errors.

        This applies targeted corrections for likely ASR errors while preserving
        correctly-transcribed words. It focuses on:
        1. Known ASR error corrections (e.g., "sitting" -> "settings")
        2. App name variations (e.g., "chrom" -> "chrome")

        Args:
            text: The transcribed command

        Returns:
            Normalized command text with ASR errors corrected
        """
        if not text:
            return text

        words = text.split()
        normalized_words = []

        for word in words:
            # Strip punctuation from start/end for processing
            prefix = ""
            suffix = ""
            clean_word = word

            # Handle leading punctuation
            while clean_word and not clean_word[0].isalnum():
                prefix += clean_word[0]
                clean_word = clean_word[1:]

            # Handle trailing punctuation
            while clean_word and not clean_word[-1].isalnum():
                suffix = clean_word[-1] + suffix
                clean_word = clean_word[:-1]

            if not clean_word:
                normalized_words.append(word)
                continue

            processed = clean_word.lower()

            # 1. Direct correction from ASR_CORRECTIONS (one-way only)
            if processed in self.corrections:
                processed = self.corrections[processed]

            # 2. Phonetic group matching - find canonical form
            # Only apply if the word is a variant (not already canonical)
            canonical = _get_canonical_form(processed)
            if canonical is not None and canonical != processed:
                processed = canonical

            # Preserve original capitalization pattern
            if clean_word[0].isupper():
                processed = processed[0].upper() + processed[1:]

            normalized_words.append(prefix + processed + suffix)

        return ' '.join(normalized_words)


# Global instance for easy access
_normalizer: Optional[ASRNormalizer] = None


def get_normalizer() -> ASRNormalizer:
    """Get or create the global ASR normalizer instance."""
    global _normalizer
    if _normalizer is None:
        _normalizer = ASRNormalizer()
    return _normalizer


def normalize_app(app_name: str) -> str:
    """Normalize an app name for tool processing.

    Convenience function to normalize app names.

    Args:
        app_name: The app name as transcribed by ASR

    Returns:
        Normalized app name
    """
    return get_normalizer().normalize_app_name(app_name)


def normalize_text(text: str) -> str:
    """Normalize full command text.

    Args:
        text: The transcribed text

    Returns:
        Normalized text
    """
    return get_normalizer().normalize_command(text)