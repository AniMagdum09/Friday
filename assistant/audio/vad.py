"""Voice Activity Detection (VAD) module using Silero VAD."""

import numpy as np
from typing import Generator, Optional, List
import threading
import time
import warnings

# Suppress Silero VAD deprecation warning about importlib.resources.path
warnings.filterwarnings("ignore", category=DeprecationWarning, module="silero_vad")


class VoiceActivityDetector:
    """Voice Activity Detection using Silero VAD.

    Detects speech segments in real-time audio streams.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        sample_rate: int = 16000
    ):
        """Initialize VAD.

        Args:
            threshold: Speech probability threshold (0-1)
            min_speech_duration_ms: Minimum speech segment duration
            min_silence_duration_ms: Minimum silence duration to end segment
            sample_rate: Audio sample rate
        """
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.sample_rate = sample_rate

        self._model = None
        self._utils = None
        self._is_initialized = False
        self._init_model()

        # State for streaming
        self._speech_buffer: List[np.ndarray] = []
        self._silence_chunks = 0
        self._speech_chunks = 0
        self._in_speech = False
        self._chunk_size = 512  # Silero VAD expects 512 samples at 16kHz

    def _init_model(self):
        """Initialize Silero VAD model."""
        try:
            import silero_vad
            import torch

            self._model = silero_vad.load_silero_vad()
            self._model.eval()
            self._is_initialized = True
        except Exception as e:
            print(f"Warning: Could not initialize Silero VAD: {e}")
            self._is_initialized = False

    def process_chunk(self, audio_chunk: np.ndarray) -> dict:
        """Process a single audio chunk and return VAD state.

        Args:
            audio_chunk: Audio samples (float32, 16kHz)

        Returns:
            Dictionary with:
            - is_speech: bool
            - speech_prob: float
            - state: "silence" | "speech" | "speech_end"
        """
        result = {
            "is_speech": False,
            "speech_prob": 0.0,
            "state": "silence"
        }

        if not self._is_initialized:
            # Fallback: energy-based detection
            return self._energy_based_detection(audio_chunk, result)

        try:
            import torch

            # Ensure chunk is the right size for Silero VAD
            if len(audio_chunk) != self._chunk_size:
                # Pad or truncate
                if len(audio_chunk) < self._chunk_size:
                    audio_chunk = np.pad(audio_chunk, (0, self._chunk_size - len(audio_chunk)))
                else:
                    audio_chunk = audio_chunk[:self._chunk_size]

            # Get speech probability
            audio_tensor = torch.from_numpy(audio_chunk).float()
            with torch.no_grad():
                speech_prob = self._model(audio_tensor, self.sample_rate).item()

            result["speech_prob"] = speech_prob
            result["is_speech"] = speech_prob > self.threshold

            # State machine
            if result["is_speech"]:
                self._speech_chunks += 1
                self._silence_chunks = 0
                if not self._in_speech:
                    self._in_speech = True
                    self._speech_buffer = [audio_chunk.copy()]
                    result["state"] = "speech_start"
                else:
                    self._speech_buffer.append(audio_chunk.copy())
                    result["state"] = "speech"
            else:
                self._silence_chunks += 1
                if self._in_speech:
                    self._speech_buffer.append(audio_chunk.copy())
                    # Check if silence is long enough to end speech
                    silence_ms = (self._silence_chunks * self._chunk_size / self.sample_rate) * 1000
                    if silence_ms >= self.min_silence_duration_ms:
                        result["state"] = "speech_end"
                        self._in_speech = False
                        self._speech_chunks = 0
                        self._silence_chunks = 0

        except Exception as e:
            print(f"VAD processing error: {e}")
            result = self._energy_based_detection(audio_chunk)

        return result

    def _energy_based_detection(self, audio_chunk: np.ndarray, result: dict) -> dict:
        """Fallback energy-based detection."""
        if len(audio_chunk) == 0:
            return result

        rms = np.sqrt(np.mean(audio_chunk ** 2))
        normalized = float(rms) / 32768.0

        result["speech_prob"] = min(normalized * 10, 1.0)  # Scale up for visualization
        result["is_speech"] = normalized > 0.01

        if result["is_speech"]:
            self._speech_chunks += 1
            self._silence_chunks = 0
            if not self._in_speech:
                self._in_speech = True
                result["state"] = "speech_start"
            else:
                result["state"] = "speech"
        else:
            self._silence_chunks += 1
            if self._in_speech:
                silence_ms = (self._silence_chunks * len(audio_chunk) / self.sample_rate) * 1000
                if silence_ms >= self.min_silence_duration_ms:
                    result["state"] = "speech_end"
                    self._in_speech = False
                    self._speech_chunks = 0
                    self._silence_chunks = 0

        return result

    def get_speech_segment(self) -> Optional[np.ndarray]:
        """Get the collected speech segment and reset buffer.

        Returns:
            Concatenated speech audio or None if no complete segment
        """
        if self._speech_buffer:
            segment = np.concatenate(self._speech_buffer)
            self._speech_buffer = []
            return segment
        return None

    def reset(self):
        """Reset VAD state."""
        self._speech_buffer = []
        self._silence_chunks = 0
        self._speech_chunks = 0
        self._in_speech = False

    def stream_vad(self, audio_generator: Generator[np.ndarray, None, None]) -> Generator[dict, None, None]:
        """Process audio stream and yield VAD results.

        Args:
            audio_generator: Generator yielding audio chunks

        Yields:
            VAD result dictionaries
        """
        for chunk in audio_generator:
            yield self.process_chunk(chunk)


def create_vad(config=None) -> VoiceActivityDetector:
    """Factory function to create VAD with optional config."""
    if config:
        return VoiceActivityDetector(
            threshold=getattr(config, 'vad_threshold', 0.5),
            min_speech_duration_ms=getattr(config, 'min_speech_duration_ms', 250),
            min_silence_duration_ms=getattr(config, 'min_silence_duration_ms', 100),
            sample_rate=getattr(config, 'sample_rate', 16000)
        )
    return VoiceActivityDetector()