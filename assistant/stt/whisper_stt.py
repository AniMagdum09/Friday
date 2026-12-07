"""Speech-to-Text using faster-whisper (local Whisper inference)."""

import numpy as np
import time
from typing import Optional, Dict, Any, Generator
from dataclasses import dataclass
import logging

try:
    from faster_whisper import WhisperModel
    HAS_FASTER_WHISPER = True
except ImportError:
    HAS_FASTER_WHISPER = False
    WhisperModel = None

from assistant.config import Config


@dataclass
class STTResult:
    """Result from speech recognition."""
    text: str
    language: str
    language_probability: float
    duration: float
    inference_time_ms: float
    segments: list


class WhisperSTT:
    """Speech-to-Text using faster-whisper.

    Supports multiple model sizes for speed/accuracy tradeoff:
    - tiny: ~39M params, fastest, least accurate
    - base: ~74M params, good balance
    - small: ~244M params, better accuracy
    - medium: ~769M params, high accuracy
    - large: ~1550M params, best accuracy (slow)
    """

    MODEL_SIZES = ["tiny", "base", "small", "medium", "large"]

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        config: Optional[Config] = None
    ):
        """Initialize Whisper STT.

        Args:
            model_size: Model size (tiny, base, small, medium, large)
            device: Device to run on (cpu, cuda)
            compute_type: Quantization (int8, float16, float32)
            config: Assistant configuration
        """
        self.config = config or Config()
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

        self._model: Optional[WhisperModel] = None
        self._is_initialized = False
        self._init_model()

        # Metrics
        self._last_inference_time = 0.0
        self._total_inferences = 0
        self._total_time = 0.0

    def _init_model(self):
        """Initialize the faster-whisper model."""
        if not HAS_FASTER_WHISPER:
            print("Warning: faster-whisper not installed")
            return

        try:
            print(f"Loading Whisper model: {self.model_size} on {self.device} ({self.compute_type})")
            start = time.time()
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type
            )
            self._is_initialized = True
            load_time = time.time() - start
            print(f"Whisper model loaded in {load_time:.2f}s")
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            self._is_initialized = False

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> STTResult:
        """Transcribe audio to text.

        Args:
            audio: Audio samples (float32, mono)
            sample_rate: Sample rate of audio

        Returns:
            STTResult with transcription and metadata
        """
        if not self._is_initialized:
            return STTResult(
                text="",
                language="en",
                language_probability=0.0,
                duration=0.0,
                inference_time_ms=0.0,
                segments=[]
            )

        start_time = time.time()

        # Resample if needed
        if sample_rate != 16000:
            audio = self._resample(audio, sample_rate, 16000)

        # Ensure float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        try:
            # Transcribe
            segments, info = self._model.transcribe(
                audio,
                beam_size=5,
                language="en",
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500)
            )

            # Collect segments
            segment_list = []
            full_text = []
            for segment in segments:
                segment_list.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text,
                    "avg_logprob": segment.avg_logprob
                })
                full_text.append(segment.text)

            inference_time = (time.time() - start_time) * 1000
            audio_duration = len(audio) / 16000.0

            self._last_inference_time = inference_time
            self._total_inferences += 1
            self._total_time += inference_time

            result = STTResult(
                text=" ".join(full_text).strip(),
                language=info.language,
                language_probability=info.language_probability,
                duration=audio_duration,
                inference_time_ms=inference_time,
                segments=segment_list
            )

            print(f"STT: '{result.text}' (inference: {inference_time:.0f}ms, "
                  f"audio: {audio_duration:.2f}s, RTF: {inference_time / (audio_duration * 1000):.2f})")

            return result

        except Exception as e:
            print(f"Transcription error: {e}")
            return STTResult(
                text="",
                language="en",
                language_probability=0.0,
                duration=len(audio) / 16000.0,
                inference_time_ms=(time.time() - start_time) * 1000,
                segments=[]
            )

    def _resample(self, audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
        """Resample audio to target sample rate."""
        if from_rate == to_rate:
            return audio

        try:
            import scipy.signal
            ratio = to_rate / from_rate
            new_length = int(len(audio) * ratio)
            return scipy.signal.resample(audio, new_length).astype(np.float32)
        except ImportError:
            # Simple linear interpolation fallback
            ratio = to_rate / from_rate
            new_length = int(len(audio) * ratio)
            x = np.linspace(0, len(audio) - 1, new_length)
            return np.interp(x, np.arange(len(audio)), audio).astype(np.float32)

    def transcribe_streaming(
        self,
        audio_generator: Generator[np.ndarray, None, None],
        sample_rate: int = 16000
    ) -> Generator[STTResult, None, None]:
        """Transcribe streaming audio (not yet fully implemented for faster-whisper).

        For now, yields results for each chunk individually.
        """
        buffer = np.array([], dtype=np.float32)
        buffer_duration = 0.0
        min_buffer_duration = 1.0  # seconds

        for chunk in audio_generator:
            if sample_rate != 16000:
                chunk = self._resample(chunk, sample_rate, 16000)

            buffer = np.concatenate([buffer, chunk])
            buffer_duration = len(buffer) / 16000.0

            if buffer_duration >= min_buffer_duration:
                result = self.transcribe(buffer, 16000)
                yield result
                # Keep last 0.5s for context
                keep_samples = int(0.5 * 16000)
                buffer = buffer[-keep_samples:] if len(buffer) > keep_samples else buffer

    def get_metrics(self) -> Dict[str, Any]:
        """Get STT performance metrics."""
        return {
            "model_size": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
            "last_inference_ms": self._last_inference_time,
            "total_inferences": self._total_inferences,
            "total_time_ms": self._total_time,
            "avg_inference_ms": (
                self._total_time / self._total_inferences
                if self._total_inferences > 0 else 0
            ),
            "is_initialized": self._is_initialized
        }

    @classmethod
    def create_from_config(cls, config: Config, model_size: str = None) -> "WhisperSTT":
        """Create STT from config."""
        return cls(
            model_size=model_size or getattr(config, 'stt_model_size', 'base'),
            device=getattr(config, 'stt_device', 'cpu'),
            compute_type=getattr(config, 'stt_compute_type', 'int8'),
            config=config
        )


# Convenience function for quick transcription
def transcribe_audio(audio: np.ndarray, sample_rate: int = 16000, model_size: str = "base") -> STTResult:
    """Quick transcription function."""
    stt = WhisperSTT(model_size=model_size)
    return stt.transcribe(audio, sample_rate)