"""Voice pipeline integrating wake word, VAD, STT, agent, and TTS."""

import time
import threading
import queue
from typing import Optional, Callable, Dict, Any
from dataclasses import dataclass
import numpy as np

from assistant.config import Config
from assistant.audio.capture import AudioCapture, PushToTalkCapture
from assistant.audio.playback import AudioPlayback
from assistant.stt.whisper_stt import WhisperSTT, STTResult
from assistant.llm.agent_loop import AgentLoop


@dataclass
class PipelineMetrics:
    """Metrics for the voice pipeline."""
    wake_word_time: float = 0.0
    stt_time: float = 0.0
    agent_time: float = 0.0
    tts_time: float = 0.0
    total_time: float = 0.0


class VoicePipeline:
    """Complete voice pipeline: Wake Word -> VAD -> STT -> Agent -> TTS.

    Supports barge-in: if user speaks during TTS, stop TTS and listen.
    """

    def __init__(self, config: Optional[Config] = None):
        """Initialize voice pipeline.

        Args:
            config: Assistant configuration
        """
        self.config = config or Config()

        # Initialize components
        self.audio_capture = AudioCapture(self.config)
        self.stt = WhisperSTT.create_from_config(self.config)
        self.agent = AgentLoop(self.config)
        self.tts = AudioPlayback(self.config)

        # Set up barge-in callback
        self.tts.set_barge_in_callback(self._on_barge_in)

        # State
        self._is_running = False
        self._is_processing = False
        self._processing_thread: Optional[threading.Thread] = None
        self._command_queue: queue.Queue = queue.Queue()

        # Metrics
        self.metrics = PipelineMetrics()
        self._pipeline_start_time = 0.0

        # Callbacks
        self._on_response_callback: Optional[Callable[[str], None]] = None
        self._on_error_callback: Optional[Callable[[str], None]] = None
        self._on_state_change_callback: Optional[Callable[[str], None]] = None

        # Register audio capture callbacks
        self.audio_capture.add_event_callback(
            AudioCapture.WAKE_WORD_EVENT, self._on_wake_word
        )
        self.audio_capture.add_event_callback(
            AudioCapture.SPEECH_END_EVENT, self._on_speech_end
        )

    def set_callbacks(
        self,
        on_response: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_state_change: Optional[Callable[[str], None]] = None
    ):
        """Set pipeline callbacks."""
        self._on_response_callback = on_response
        self._on_error_callback = on_error
        self._on_state_change_callback = on_state_change

    def _emit_state(self, state: str):
        """Emit state change event."""
        if self._on_state_change_callback:
            try:
                self._on_state_change_callback(state)
            except Exception as e:
                print(f"State callback error: {e}")

    def start(self):
        """Start the voice pipeline."""
        if self._is_running:
            return

        self._is_running = True
        self._emit_state("listening")
        self.audio_capture.start()
        print("Voice pipeline started. Say 'Friday' to activate.")

    def stop(self):
        """Stop the voice pipeline."""
        if not self._is_running:
            return

        self._is_running = False
        self.audio_capture.stop()
        self.tts.stop()
        self._emit_state("stopped")
        print("Voice pipeline stopped")

    def _on_wake_word(self, event_data: Dict[str, Any]):
        """Handle wake word detection."""
        if not self._is_running or self._is_processing:
            return

        self.metrics.wake_word_time = time.time()
        self._pipeline_start_time = time.time()
        self._emit_state("wake_word_detected")
        print(f"Wake word detected! (confidence: {event_data.get('confidence', 0):.2f})")

        # Play a brief acknowledgment tone
        self._play_acknowledgment()

    def _on_speech_end(self, event_data: Dict[str, Any]):
        """Handle end of speech segment."""
        if not self._is_running or self._is_processing:
            return

        audio = event_data.get("audio")
        if audio is None or len(audio) < 1600:  # Less than 100ms
            return

        self._is_processing = True
        self._emit_state("processing")

        # Process in background thread
        self._processing_thread = threading.Thread(
            target=self._process_command,
            args=(audio,),
            daemon=True
        )
        self._processing_thread.start()

    def _on_barge_in(self):
        """Handle barge-in during TTS playback."""
        print("Barge-in detected! Stopping TTS and listening...")
        self.tts.stop()
        self._is_processing = False
        self._emit_state("listening")
        # Audio capture should automatically switch back to wake word mode

    def _play_acknowledgment(self):
        """Play a brief acknowledgment sound."""
        # Generate a simple beep
        sample_rate = 16000
        duration = 0.1
        t = np.linspace(0, duration, int(sample_rate * duration))
        beep = 0.3 * np.sin(2 * np.pi * 800 * t)  # 800Hz tone
        beep = beep.astype(np.float32)

        try:
            import sounddevice as sd
            sd.play(beep, sample_rate)
            sd.wait()
        except Exception:
            pass

    def _process_command(self, audio: np.ndarray):
        """Process captured audio through STT -> Agent -> TTS."""
        try:
            # STT
            stt_start = time.time()
            stt_result = self.stt.transcribe(audio, self.config.sample_rate)
            self.metrics.stt_time = (time.time() - stt_start) * 1000

            if not stt_result.text.strip():
                print("STT returned empty text")
                self._is_processing = False
                self._emit_state("listening")
                return

            print(f"User said: '{stt_result.text}'")

            # Agent
            agent_start = time.time()
            agent_result = self.agent.process(stt_result.text)
            self.metrics.agent_time = (time.time() - agent_start) * 1000

            response = agent_result.get("response", "")
            if not response:
                response = "I didn't understand that."

            print(f"Assistant: '{response}'")

            # TTS
            tts_start = time.time()
            self._emit_state("speaking")
            self.tts.speak(response, blocking=True)
            self.metrics.tts_time = (time.time() - tts_start) * 1000

            # Total time
            self.metrics.total_time = (time.time() - self._pipeline_start_time) * 1000

            # Emit response
            if self._on_response_callback:
                try:
                    self._on_response_callback(response)
                except Exception as e:
                    print(f"Response callback error: {e}")

            # Print metrics
            self._print_metrics()

        except Exception as e:
            print(f"Pipeline error: {e}")
            if self._on_error_callback:
                try:
                    self._on_error_callback(str(e))
                except Exception:
                    pass

        finally:
            self._is_processing = False
            self._emit_state("listening")

    def _print_metrics(self):
        """Print pipeline latency metrics."""
        m = self.metrics
        print(f"\n--- Pipeline Latency ---")
        print(f"  Wake Word -> STT:    {m.stt_time:.0f}ms")
        print(f"  STT -> Agent:        {m.agent_time:.0f}ms")
        print(f"  Agent -> TTS:        {m.tts_time:.0f}ms")
        print(f"  Total (end-to-end):  {m.total_time:.0f}ms")
        print(f"  Audio duration:      {self.stt.get_metrics().get('last_inference_ms', 0):.0f}ms STT inference")
        print()

    def get_metrics(self) -> Dict[str, Any]:
        """Get all pipeline metrics."""
        return {
            "pipeline": {
                "wake_word_ms": self.metrics.wake_word_time,
                "stt_ms": self.metrics.stt_time,
                "agent_ms": self.metrics.agent_time,
                "tts_ms": self.metrics.tts_time,
                "total_ms": self.metrics.total_time
            },
            "stt": self.stt.get_metrics(),
            "tts": self.tts.get_metrics()
        }

    def is_running(self) -> bool:
        """Check if pipeline is running."""
        return self._is_running

    def is_processing(self) -> bool:
        """Check if pipeline is processing a command."""
        return self._is_processing


class PushToTalkPipeline:
    """Simplified pipeline for push-to-talk testing (no wake word)."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()

        self.ptt_capture = PushToTalkCapture(self.config)
        self.stt = WhisperSTT.create_from_config(self.config)
        self.agent = AgentLoop(self.config)
        self.tts = AudioPlayback(self.config)

        self._is_running = False
        self._callbacks = {}

    def set_callbacks(self, **callbacks):
        self._callbacks = callbacks

    def start(self):
        """Start push-to-talk mode."""
        self._is_running = True
        self.ptt_capture.start(self._on_audio_captured)
        print("Push-to-talk started. Hold to speak, release to process.")

    def stop(self):
        """Stop push-to-talk mode."""
        self._is_running = False
        self.ptt_capture.stop()
        self.tts.stop()
        print("Push-to-talk stopped")

    def _on_audio_captured(self, audio: np.ndarray):
        """Handle captured audio from PTT."""
        if not self._is_running:
            return

        # STT
        stt_result = self.stt.transcribe(audio, self.config.sample_rate)

        if not stt_result.text.strip():
            return

        print(f"User said: '{stt_result.text}'")

        # Agent
        agent_result = self.agent.process(stt_result.text)
        response = agent_result.get("response", "I didn't understand.")

        print(f"Assistant: '{response}'")

        # TTS
        self.tts.speak(response, blocking=True)

        if self._callbacks.get("on_response"):
            try:
                self._callbacks["on_response"](response)
            except Exception:
                pass