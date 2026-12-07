"""Audio capture module for microphone input with wake word and VAD integration."""

import numpy as np
import sounddevice as sd
import threading
import queue
import time
from typing import Generator, Optional, Callable, Dict, Any
from dataclasses import dataclass
import sys

from assistant.audio.vad import VoiceActivityDetector, create_vad
from assistant.audio.wake_word import WakeWordDetector
from assistant.config import Config


@dataclass
class AudioConfig:
    """Audio configuration."""
    sample_rate: int = 16000
    channels: int = 1
    chunk_size: int = 512  # 32ms at 16kHz
    dtype: str = 'float32'


class AudioCapture:
    """Captures audio from microphone and processes through wake word + VAD pipeline.

    Pipeline: Microphone -> Wake Word Detection -> VAD -> Speech Segments
    """

    WAKE_WORD_EVENT = "wake_word_event"
    SPEECH_START_EVENT = "speech_start"
    SPEECH_END_EVENT = "speech_end"
    SPEECH_CHUNK_EVENT = "speech_chunk"

    def __init__(self, config: Optional[Config] = None, audio_config: Optional[AudioConfig] = None):
        """Initialize audio capture.

        Args:
            config: Assistant configuration
            audio_config: Audio-specific configuration
        """
        self.config = config or Config()
        self.audio_config = audio_config or AudioConfig()

        # Initialize detectors
        self.wake_word_detector = WakeWordDetector(
            wake_word=self.config.wake_word,
            vad_threshold=0.5
        )
        self.vad = create_vad(self.config)

        # State
        self._is_recording = False
        self._is_listening_for_wake = True  # True = listening for wake word, False = listening for command
        self._audio_queue: queue.Queue = queue.Queue()
        self._event_callbacks: Dict[str, list] = {
            self.WAKE_WORD_EVENT: [],
            self.SPEECH_START_EVENT: [],
            self.SPEECH_END_EVENT: [],
            self.SPEECH_CHUNK_EVENT: []
        }
        self._capture_thread: Optional[threading.Thread] = None
        self._process_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Audio stream
        self._stream: Optional[sd.InputStream] = None

        # Metrics
        self._chunk_count = 0
        self._last_wake_word_time = 0

    def add_event_callback(self, event: str, callback: Callable):
        """Add a callback for an event."""
        if event in self._event_callbacks:
            self._event_callbacks[event].append(callback)

    def remove_event_callback(self, event: str, callback: Callable):
        """Remove a callback for an event."""
        if event in self._event_callbacks:
            self._event_callbacks[event].remove(callback)

    def _emit_event(self, event: str, data: Any):
        """Emit event to all registered callbacks."""
        for callback in self._event_callbacks.get(event, []):
            try:
                callback(data)
            except Exception as e:
                print(f"Event callback error: {e}")

    def start(self):
        """Start audio capture."""
        if self._is_recording:
            return

        self._is_recording = True
        self._is_listening_for_wake = True
        self._stop_event.clear()

        # Start input stream
        self._stream = sd.InputStream(
            samplerate=self.audio_config.sample_rate,
            channels=self.audio_config.channels,
            blocksize=self.audio_config.chunk_size,
            dtype=self.audio_config.dtype,
            callback=self._audio_callback
        )
        self._stream.start()

        # Start processing thread
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()

        print(f"Audio capture started. Listening for wake word: '{self.config.wake_word}'")

    def stop(self):
        """Stop audio capture."""
        if not self._is_recording:
            return

        self._is_recording = False
        self._stop_event.set()

        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        if self._process_thread:
            self._process_thread.join(timeout=2.0)
            self._process_thread = None

        print("Audio capture stopped")

    def _audio_callback(self, indata, frames, time_info, status):
        """Sounddevice callback for audio input."""
        if status:
            print(f"Audio callback status: {status}")

        # Convert to float32 mono
        audio_data = indata[:, 0] if indata.ndim > 1 else indata

        # Normalize if needed
        if audio_data.dtype != np.float32:
            if audio_data.dtype == np.int16:
                audio_data = audio_data.astype(np.float32) / 32768.0
            else:
                audio_data = audio_data.astype(np.float32)

        # Put in queue (non-blocking, drop if full)
        try:
            self._audio_queue.put_nowait(audio_data.copy())
        except queue.Full:
            pass  # Drop chunk if queue is full

    def _process_loop(self):
        """Main processing loop for audio chunks."""
        while self._is_recording and not self._stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            self._chunk_count += 1

            if self._is_listening_for_wake:
                # Wake word detection mode
                self._process_wake_word(chunk)
            else:
                # Command listening mode (with VAD)
                self._process_command_audio(chunk)

    def _process_wake_word(self, chunk: np.ndarray):
        """Process chunk for wake word detection."""
        result = self.wake_word_detector.detect(chunk, self.audio_config.sample_rate)

        if result["has_speech"]:
            # We have speech, check if it might be wake word
            # For now, use a simple approach: if speech detected and enough audio,
            # emit wake word event and switch to command mode
            self._last_wake_word_time = time.time()
            self._emit_event(self.WAKE_WORD_EVENT, {
                "detected": True,
                "confidence": result["confidence"],
                "timestamp": time.time()
            })
            self._switch_to_command_mode()

    def _process_command_audio(self, chunk: np.ndarray):
        """Process chunk for command audio with VAD."""
        vad_result = self.vad.process_chunk(chunk)

        if vad_result["state"] == "speech_start":
            self._emit_event(self.SPEECH_START_EVENT, {
                "timestamp": time.time()
            })
        elif vad_result["state"] == "speech":
            self._emit_event(self.SPEECH_CHUNK_EVENT, {
                "audio": chunk,
                "speech_prob": vad_result["speech_prob"],
                "timestamp": time.time()
            })
        elif vad_result["state"] == "speech_end":
            # Get the complete speech segment
            segment = self.vad.get_speech_segment()
            self._emit_event(self.SPEECH_END_EVENT, {
                "audio": segment,
                "duration_ms": len(segment) / self.audio_config.sample_rate * 1000 if segment is not None else 0,
                "timestamp": time.time()
            })
            # Switch back to wake word mode after command
            self._switch_to_wake_word_mode()

    def _switch_to_command_mode(self):
        """Switch from wake word listening to command listening."""
        self._is_listening_for_wake = False
        self.vad.reset()
        print("Wake word detected! Listening for command...")

    def _switch_to_wake_word_mode(self):
        """Switch back to wake word listening."""
        self._is_listening_for_wake = True
        self.vad.reset()
        print(f"Command complete. Listening for wake word: '{self.config.wake_word}'")

    def is_listening_for_wake(self) -> bool:
        """Check if currently listening for wake word."""
        return self._is_listening_for_wake

    def get_device_info(self) -> Dict[str, Any]:
        """Get audio device information."""
        return sd.query_devices()

    @staticmethod
    def list_devices() -> list:
        """List available audio input devices."""
        devices = sd.query_devices()
        return [
            {"index": i, "name": d["name"], "channels": d["max_input_channels"]}
            for i, d in enumerate(devices)
            if d["max_input_channels"] > 0
        ]


class PushToTalkCapture:
    """Simple push-to-talk capture for testing without wake word."""

    def __init__(self, config: Optional[Config] = None, audio_config: Optional[AudioConfig] = None):
        self.config = config or Config()
        self.audio_config = audio_config or AudioConfig()
        self.vad = create_vad(self.config)
        self._is_recording = False
        self._stream: Optional[sd.InputStream] = None
        self._audio_queue: queue.Queue = queue.Queue()
        self._callback: Optional[Callable] = None

    def start(self, callback: Callable[[np.ndarray], None]):
        """Start push-to-talk capture.

        Args:
            callback: Called with complete speech segment when detected
        """
        self._callback = callback
        self._is_recording = True

        self._stream = sd.InputStream(
            samplerate=self.audio_config.sample_rate,
            channels=self.audio_config.channels,
            blocksize=self.audio_config.chunk_size,
            dtype=self.audio_config.dtype,
            callback=self._audio_callback
        )
        self._stream.start()

        # Process in background
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()

    def stop(self):
        """Stop capture."""
        self._is_recording = False
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"PTT status: {status}")
        audio_data = indata[:, 0] if indata.ndim > 1 else indata
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32) / 32768.0
        try:
            self._audio_queue.put_nowait(audio_data.copy())
        except queue.Full:
            pass

    def _process_loop(self):
        while self._is_recording:
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            vad_result = self.vad.process_chunk(chunk)

            if vad_result["state"] == "speech_end":
                segment = self.vad.get_speech_segment()
                if segment is not None and len(segment) > self.audio_config.sample_rate * 0.1:  # At least 100ms
                    if self._callback:
                        self._callback(segment)