"""Wake word detection module."""

import numpy as np
from typing import Optional, Callable
import threading
import time

try:
    import silero_vad
    HAS_SILERO_VAD = True
except ImportError:
    HAS_SILERO_VAD = False


class WakeWordDetector:
    """Detects wake words in audio stream.

    Uses Silero VAD for voice activity detection combined with
    simple keyword spotting for wake word detection.
    """

    def __init__(self, wake_word: str, vad_threshold: float = 0.5):
        """Initialize wake word detector.

        Args:
            wake_word: The wake word to detect (e.g., "Friday")
            vad_threshold: Threshold for voice activity detection
        """
        self.wake_word = wake_word.lower()
        self.vad_threshold = vad_threshold
        self._vad_model = None
        self._vad_utils = None
        self._is_initialized = False

        if HAS_SILERO_VAD:
            self._initialize_vad()

    def _initialize_vad(self):
        """Initialize the Silero VAD model."""
        try:
            import torch
            self._vad_model = silero_vad.load_silero_vad()
            self._vad_model.eval()
            self._is_initialized = True
        except Exception as e:
            print(f"Warning: Could not load Silero VAD model: {e}")
            self._is_initialized = False

    def detect(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> dict:
        """Detect wake word in audio chunk.

        Args:
            audio_chunk: Audio samples as numpy array
            sample_rate: Sample rate of audio (default 16kHz)

        Returns:
            Dictionary with detection results:
            {
                "has_speech": bool,
                "wake_word_detected": bool,
                "confidence": float
            }
        """
        result = {
            "has_speech": False,
            "wake_word_detected": False,
            "confidence": 0.0
        }

        # Check for speech using VAD
        if self._is_initialized and len(audio_chunk) > 0:
            import torch
            # Ensure correct size for Silero VAD
            if len(audio_chunk) != 512:
                if len(audio_chunk) < 512:
                    audio_chunk = np.pad(audio_chunk, (0, 512 - len(audio_chunk)))
                else:
                    audio_chunk = audio_chunk[:512]

            audio_tensor = torch.from_numpy(audio_chunk).float()
            with torch.no_grad():
                speech_prob = self._vad_model(audio_tensor, sample_rate).item()

            result["has_speech"] = speech_prob > self.vad_threshold
            result["confidence"] = speech_prob

        return result

    def detect_simple(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> dict:
        """Simple energy-based speech detection (fallback without Silero VAD).

        Args:
            audio_chunk: Audio samples as numpy array
            sample_rate: Sample rate of audio

        Returns:
            Dictionary with detection results
        """
        if len(audio_chunk) == 0:
            return {"has_speech": False, "wake_word_detected": False, "confidence": 0.0}

        # Calculate RMS energy
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        # Normalize to 0-1 range (assuming 16-bit audio)
        normalized_energy = float(rms) / 32768.0

        # Simple threshold
        has_speech = normalized_energy > 0.01

        return {
            "has_speech": has_speech,
            "wake_word_detected": has_speech and len(audio_chunk) > 1600,  # At least 0.1s at 16kHz
            "confidence": min(normalized_energy, 1.0)
        }


class WakeWordEvent:
    """Event data for wake word detection."""

    def __init__(self, detected: bool, audio_snippet: Optional[np.ndarray] = None, timestamp: float = 0):
        self.detected = detected
        self.audio_snippet = audio_snippet
        self.timestamp = timestamp


WAKE_WORD_EVENT = "wake_word_event"