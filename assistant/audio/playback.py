"""Audio playback module using Piper TTS and sounddevice."""

import numpy as np
import sounddevice as sd
import threading
import queue
import time
from typing import Generator, Optional, Callable, List
import subprocess
import tempfile
import os
import sys

try:
    from piper_tts import PiperVoice
    HAS_PIPER = True
except ImportError:
    try:
        # Fallback to old package name for older versions
        import piper
        from piper.voice import PiperVoice
        HAS_PIPER = True
    except ImportError:
        HAS_PIPER = False
        PiperVoice = None

from assistant.config import Config


class AudioPlayback:
    """Handles TTS generation and audio playback with barge-in support."""

    def __init__(self, config: Optional[Config] = None):
        """Initialize audio playback.

        Args:
            config: Assistant configuration
        """
        self.config = config or Config()

        # Piper TTS
        self._piper_voice: Optional[PiperVoice] = None
        self._voice_path: Optional[str] = None
        self._initialize_piper()

        # Playback state
        self._is_playing = False
        self._stop_playback = False
        self._playback_thread: Optional[threading.Thread] = None

        # Barge-in detection
        self._barge_in_callback: Optional[Callable] = None
        self._audio_monitor_thread: Optional[threading.Thread] = None
        self._monitor_stream: Optional[sd.InputStream] = None

        # Sentence queue for streaming TTS
        self._sentence_queue: queue.Queue = queue.Queue()
        self._tts_thread: Optional[threading.Thread] = None

        # Metrics
        self._first_audio_time = 0
        self._tts_start_time = 0

    def _initialize_piper(self):
        """Initialize Piper TTS voice."""
        if not HAS_PIPER:
            print("Warning: Piper TTS not available")
            return

        try:
            import pathlib
            from piper_tts import download_voice, get_voices

            home = pathlib.Path.home()
            voice_dir = home / ".local" / "share" / "piper" / "voices"
            voice_dir.mkdir(parents=True, exist_ok=True)

            # Get available voices
            available_voices = get_voices()
            print(f"Available voices: {list(available_voices.keys())[:5]}...")

            # Find a suitable English voice
            selected_voice = None
            for voice_name in ["lessac-medium", "lessac-high", "en_US-lessac-medium", "en_GB-jenny-medium"]:
                if voice_name in available_voices:
                    selected_voice = voice_name
                    break

            if not selected_voice:
                # Use the first English voice we find
                for voice_name, voice_info in available_voices.items():
                    if "en_" in voice_name or "en-" in voice_name or "english" in str(voice_info).lower():
                        selected_voice = voice_name
                        break

            if not selected_voice:
                selected_voice = "lessac-medium"  # Default fallback

            print(f"Selected voice: {selected_voice}")

            # Download if needed
            try:
                actual_voice = download_voice(selected_voice, voice_dir)
                self._voice_path = actual_voice
            except Exception as download_error:
                print(f"Download error: {download_error}")
                # Try loading directly
                self._voice_path = selected_voice

            # Load voice
            self._piper_voice = PiperVoice.load(self._voice_path)
            print(f"Piper TTS initialized with voice: {self._voice_path}")

        except Exception as e:
            print(f"Warning: Could not initialize Piper TTS: {e}")
            self._piper_voice = None

    def set_barge_in_callback(self, callback: Callable):
        """Set callback for barge-in detection.

        Args:
            callback: Function to call when user starts speaking during playback
        """
        self._barge_in_callback = callback

    def speak(self, text: str, blocking: bool = True) -> bool:
        """Speak text using TTS.

        Args:
            text: Text to speak
            blocking: If True, wait until speech finishes

        Returns:
            True if speech started successfully
        """
        if not self._piper_voice:
            print("Piper TTS not available, using fallback")
            return self._speak_fallback(text, blocking)

        self._stop_playback = False
        self._tts_start_time = time.time()

        if blocking:
            return self._speak_blocking(text)
        else:
            # Non-blocking: start in background thread
            self._playback_thread = threading.Thread(
                target=self._speak_blocking, args=(text,), daemon=True
            )
            self._playback_thread.start()
            return True

    def _speak_blocking(self, text: str) -> bool:
        """Blocking speech synthesis and playback."""
        if not self._piper_voice:
            return False

        self._is_playing = True

        try:
            # Start barge-in monitoring
            self._start_barge_in_monitor()

            # Generate audio using Piper
            self._first_audio_time = 0
            audio_chunks = []

            # Synthesize in streaming fashion
            for audio_chunk in self._piper_voice.synthesize_stream_raw(text):
                if self._stop_playback:
                    break

                if self._first_audio_time == 0:
                    self._first_audio_time = time.time()
                    ttf_audio = (self._first_audio_time - self._tts_start_time) * 1000
                    print(f"TTS Time to First Audio: {ttf_audio:.0f}ms")

                # Convert to float32
                audio_float = audio_chunk.astype(np.float32) / 32768.0

                # Play chunk
                sd.play(audio_float, samplerate=self._piper_voice.config.sample_rate)
                sd.wait()  # Wait for this chunk to finish

                if self._stop_playback:
                    break

            self._stop_barge_in_monitor()
            self._is_playing = False
            return True

        except Exception as e:
            print(f"TTS playback error: {e}")
            self._is_playing = False
            self._stop_barge_in_monitor()
            return False

    def speak_streaming(self, text: str, sentence_callback: Optional[Callable] = None) -> bool:
        """Speak text with sentence-by-sentence streaming for lower latency.

        Args:
            text: Text to speak
            sentence_callback: Optional callback for each sentence

        Returns:
            True if started successfully
        """
        if not self._piper_voice:
            return self._speak_fallback(text, True)

        self._stop_playback = False

        # Split into sentences
        sentences = self._split_sentences(text)

        # Queue sentences
        for sentence in sentences:
            self._sentence_queue.put(sentence)

        # Start TTS thread
        self._tts_thread = threading.Thread(
            target=self._streaming_tts_loop,
            args=(sentence_callback,),
            daemon=True
        )
        self._tts_thread.start()

        return True

    def _streaming_tts_loop(self, sentence_callback: Optional[Callable]):
        """Process sentence queue for streaming TTS."""
        self._start_barge_in_monitor()
        self._is_playing = True
        self._tts_start_time = time.time()

        while not self._sentence_queue.empty() and not self._stop_playback:
            try:
                sentence = self._sentence_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if sentence_callback:
                sentence_callback(sentence)

            # Synthesize this sentence
            try:
                for audio_chunk in self._piper_voice.synthesize_stream_raw(sentence):
                    if self._stop_playback:
                        break

                    if self._first_audio_time == 0:
                        self._first_audio_time = time.time()
                        ttf_audio = (self._first_audio_time - self._tts_start_time) * 1000
                        print(f"TTS Time to First Audio: {ttf_audio:.0f}ms")

                    audio_float = audio_chunk.astype(np.float32) / 32768.0
                    sd.play(audio_float, samplerate=self._piper_voice.config.sample_rate)
                    sd.wait()

                    if self._stop_playback:
                        break

            except Exception as e:
                print(f"Streaming TTS error: {e}")

        self._stop_barge_in_monitor()
        self._is_playing = False

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences for streaming."""
        import re
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        # Filter empty
        return [s for s in sentences if s.strip()]

    def _speak_fallback(self, text: str, blocking: bool) -> bool:
        """Fallback TTS using system say command or edge-tts."""
        try:
            if sys.platform == "darwin":
                subprocess.run(["say", text], check=False)
                return True
            elif sys.platform == "win32":
                # Use edge-tts if available
                try:
                    import edge_tts
                    async def _speak():
                        communicate = edge_tts.Communicate(text, "en-US-AriaNeural")
                        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                            await communicate.save(tmp.name)
                            # Play with sounddevice
                            import soundfile as sf
                            data, sr = sf.read(tmp.name)
                            sd.play(data, sr)
                            sd.wait()
                            os.unlink(tmp.name)

                    import asyncio
                    if blocking:
                        asyncio.run(_speak())
                    else:
                        asyncio.create_task(_speak())
                    return True
                except ImportError:
                    pass

            print(f"[TTS Fallback] {text}")
            return True
        except Exception as e:
            print(f"Fallback TTS error: {e}")
            return False

    def _start_barge_in_monitor(self):
        """Start monitoring microphone for barge-in."""
        if self._barge_in_callback is None:
            return

        self._stop_playback = False
        self._monitor_stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            blocksize=512,
            dtype='float32',
            callback=self._barge_in_audio_callback
        )
        self._monitor_stream.start()

    def _stop_barge_in_monitor(self):
        """Stop barge-in monitoring."""
        if self._monitor_stream:
            self._monitor_stream.stop()
            self._monitor_stream.close()
            self._monitor_stream = None

    def _barge_in_audio_callback(self, indata, frames, time_info, status):
        """Monitor audio for user speech during playback."""
        if not self._is_playing or self._barge_in_callback is None:
            return

        # Simple energy detection
        audio_data = indata[:, 0] if indata.ndim > 1 else indata
        rms = np.sqrt(np.mean(audio_data ** 2))

        # If user speaks loud enough during our playback
        if rms > 0.02:  # Threshold
            print("Barge-in detected!")
            self._stop_playback = True
            self._barge_in_callback()

    def stop(self):
        """Stop current playback."""
        self._stop_playback = True
        self._sentence_queue = queue.Queue()  # Clear queue
        sd.stop()  # Stop any playing audio

        if self._playback_thread:
            self._playback_thread.join(timeout=1.0)
        if self._tts_thread:
            self._tts_thread.join(timeout=1.0)

        self._stop_barge_in_monitor()
        self._is_playing = False

    def is_playing(self) -> bool:
        """Check if currently playing."""
        return self._is_playing

    def get_metrics(self) -> dict:
        """Get playback metrics."""
        return {
            "tts_start_time": self._tts_start_time,
            "first_audio_time": self._first_audio_time,
            "time_to_first_audio_ms": (
                (self._first_audio_time - self._tts_start_time) * 1000
                if self._first_audio_time > 0 else 0
            )
        }


def create_playback(config=None) -> AudioPlayback:
    """Factory function to create AudioPlayback."""
    return AudioPlayback(config)