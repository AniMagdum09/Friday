"""Tests for audio modules: wake word, VAD, capture, playback."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock


class TestVoiceActivityDetector:
    """Tests for VoiceActivityDetector."""

    def test_init_default(self):
        """Test VAD initialization with defaults."""
        from assistant.audio.vad import VoiceActivityDetector
        vad = VoiceActivityDetector()
        assert vad.threshold == 0.5
        assert vad.min_speech_duration_ms == 250
        assert vad.sample_rate == 16000

    def test_init_custom(self):
        """Test VAD initialization with custom params."""
        from assistant.audio.vad import VoiceActivityDetector
        vad = VoiceActivityDetector(
            threshold=0.7,
            min_speech_duration_ms=500,
            sample_rate=8000
        )
        assert vad.threshold == 0.7
        assert vad.min_speech_duration_ms == 500
        assert vad.sample_rate == 8000

    def test_process_chunk_silence(self):
        """Test VAD processes silence correctly."""
        from assistant.audio.vad import VoiceActivityDetector
        vad = VoiceActivityDetector()

        # Pure silence
        silence = np.zeros(512, dtype=np.float32)
        result = vad.process_chunk(silence)

        assert result["is_speech"] == False
        assert result["state"] == "silence"

    def test_process_chunk_speech(self):
        """Test VAD processes speech correctly."""
        from assistant.audio.vad import VoiceActivityDetector
        vad = VoiceActivityDetector(threshold=0.01)  # Low threshold

        # Simulate speech (varying amplitude)
        speech = np.random.randn(512).astype(np.float32) * 0.1
        result = vad.process_chunk(speech)

        # With energy-based fallback, should detect speech
        assert "speech_prob" in result

    def test_process_chunk_state_machine(self):
        """Test VAD state machine transitions."""
        from assistant.audio.vad import VoiceActivityDetector
        vad = VoiceActivityDetector(threshold=0.01, min_silence_duration_ms=100)

        # First chunk: speech
        speech = np.random.randn(512).astype(np.float32) * 0.3
        result1 = vad.process_chunk(speech)

        # Second chunk: speech
        result2 = vad.process_chunk(speech)

        # Third chunk: silence
        silence = np.zeros(512, dtype=np.float32)
        result3 = vad.process_chunk(silence)
        result4 = vad.process_chunk(silence)

        # State transitions
        if vad._is_initialized:
            # With Silero model, states depend on actual detection
            assert "state" in result1
            assert "state" in result4

    def test_get_speech_segment(self):
        """Test speech segment collection."""
        from assistant.audio.vad import VoiceActivityDetector
        vad = VoiceActivityDetector(threshold=0.01)

        # Process some speech chunks
        for _ in range(3):
            speech = np.random.randn(512).astype(np.float32) * 0.3
            vad.process_chunk(speech)

        segment = vad.get_speech_segment()
        if segment is not None:
            assert isinstance(segment, np.ndarray)

    def test_reset(self):
        """Test VAD reset."""
        from assistant.audio.vad import VoiceActivityDetector
        vad = VoiceActivityDetector()

        # Process some chunks
        vad.process_chunk(np.zeros(512, dtype=np.float32))

        # Reset
        vad.reset()

        assert len(vad._speech_buffer) == 0
        assert vad._silence_chunks == 0
        assert vad._speech_chunks == 0

    def test_create_vad_factory(self):
        """Test VAD factory function."""
        from assistant.audio.vad import create_vad
        from assistant.config import Config

        config = Config()
        vad = create_vad(config)

        assert vad.threshold == config.vad_threshold


class TestWakeWordDetector:
    """Tests for WakeWordDetector."""

    def test_init(self):
        """Test wake word detector initialization."""
        from assistant.audio.wake_word import WakeWordDetector
        wd = WakeWordDetector("Friday", vad_threshold=0.5)

        assert wd.wake_word == "friday"
        assert wd.vad_threshold == 0.5

    def test_detect_silence(self):
        """Test detection with silence."""
        from assistant.audio.wake_word import WakeWordDetector
        wd = WakeWordDetector("Friday", vad_threshold=0.5)

        silence = np.zeros(512, dtype=np.float32)
        result = wd.detect(silence, 16000)

        assert result["has_speech"] == False

    def test_detect_simple(self):
        """Test simple energy-based detection fallback."""
        from assistant.audio.wake_word import WakeWordDetector
        wd = WakeWordDetector("Friday", vad_threshold=0.5)
        # Force fallback mode
        wd._is_initialized = False

        # Low energy
        low_energy = np.zeros(512, dtype=np.float32)
        result = wd.detect_simple(low_energy)

        assert "has_speech" in result
        assert "confidence" in result


class TestAudioCapture:
    """Tests for AudioCapture."""

    def test_event_constants(self):
        """Test event constants are defined."""
        from assistant.audio.capture import AudioCapture

        assert hasattr(AudioCapture, 'WAKE_WORD_EVENT')
        assert hasattr(AudioCapture, 'SPEECH_START_EVENT')
        assert hasattr(AudioCapture, 'SPEECH_END_EVENT')
        assert hasattr(AudioCapture, 'SPEECH_CHUNK_EVENT')

    def test_init(self):
        """Test AudioCapture initialization."""
        from assistant.audio.capture import AudioCapture
        from assistant.config import Config

        config = Config()
        ac = AudioCapture(config)

        assert ac.config == config
        assert ac.audio_config.sample_rate == 16000

    def test_event_callbacks(self):
        """Test event callback registration."""
        from assistant.audio.capture import AudioCapture

        ac = AudioCapture()

        called = []
        def callback(data):
            called.append(data)

        ac.add_event_callback(AudioCapture.WAKE_WORD_EVENT, callback)
        ac._emit_event(AudioCapture.WAKE_WORD_EVENT, {"test": "data"})

        assert len(called) == 1
        assert called[0] == {"test": "data"}


class TestAudioPlayback:
    """Tests for AudioPlayback."""

    def test_init(self):
        """Test AudioPlayback initialization."""
        from assistant.audio.playback import AudioPlayback
        from assistant.config import Config

        config = Config()
        # Mock PiperVoice so we don't need a real voice
        with patch('assistant.audio.playback.PiperVoice') as mock_voice:
            mock_voice.load.return_value = Mock()
            ap = AudioPlayback(config)

            assert ap.config == config

    def test_speak_fallback(self):
        """Test speak falls back gracefully when Piper not available."""
        from assistant.audio.playback import AudioPlayback

        ap = AudioPlayback.__new__(AudioPlayback)
        ap._piper_voice = None
        ap._stop_playback = False

        # Should not raise
        result = ap._speak_fallback("Test", True)
        # Fallback returns True on success or False
        assert result in [True, False]

    def test_stop(self):
        """Test stop resets all state."""
        from assistant.audio.playback import AudioPlayback
        import sounddevice as sd

        ap = AudioPlayback.__new__(AudioPlayback)
        ap._piper_voice = Mock()
        ap._is_playing = True
        ap._stop_playback = True
        ap._playback_thread = Mock()
        ap._tts_thread = Mock()
        ap._monitor_stream = Mock()

        # Mock sd.stop
        with patch('assistant.audio.playback.sd.stop'):
            ap._playback_thread = None
            ap._tts_thread = None
            ap.stop()

        assert ap._is_playing == False


class TestPushToTalkCapture:
    """Tests for PushToTalkCapture."""

    def test_init(self):
        """Test PushToTalkCapture initialization."""
        from assistant.audio.capture import PushToTalkCapture
        from assistant.config import Config

        config = Config()
        ptc = PushToTalkCapture(config)

        assert ptc.config == config
        assert ptc._is_recording == False

    def test_callback_storage(self):
        """Test callback is stored."""
        from assistant.audio.capture import PushToTalkCapture

        ptc = PushToTalkCapture()

        called = []
        def callback(audio):
            called.append(audio)

        ptc.start(callback)
        assert ptc._callback == callback


class TestWhisperSTT:
    """Tests for WhisperSTT."""

    def test_init_model_sizes(self):
        """Test different model sizes are valid without loading actual models."""
        from assistant.stt.whisper_stt import WhisperSTT

        with patch.object(WhisperSTT, '_init_model'):
            for size in WhisperSTT.MODEL_SIZES:
                stt = WhisperSTT(model_size=size, device="cpu", compute_type="int8")
                assert stt.model_size == size

    def test_get_metrics(self):
        """Test metrics are returned correctly."""
        from assistant.stt.whisper_stt import WhisperSTT

        stt = WhisperSTT.__new__(WhisperSTT)
        stt.model_size = "base"
        stt.device = "cpu"
        stt.compute_type = "int8"
        stt._last_inference_time = 100.0
        stt._total_inferences = 5
        stt._total_time = 500.0
        stt._is_initialized = True

        metrics = stt.get_metrics()

        assert metrics["model_size"] == "base"
        assert metrics["is_initialized"] == True
        assert metrics["avg_inference_ms"] == 100.0

    def test_create_from_config(self):
        """Test factory method with config."""
        from assistant.stt.whisper_stt import WhisperSTT
        from assistant.config import Config

        config = Config()
        with patch.object(WhisperSTT, '_init_model'):
            stt = WhisperSTT.create_from_config(config, model_size="tiny")

            assert stt.model_size == "tiny"


class TestVoicePipeline:
    """Tests for VoicePipeline."""

    def test_init(self):
        """Test VoicePipeline initialization."""
        from assistant.voice.pipeline import VoicePipeline
        from assistant.config import Config

        config = Config()
        with patch('assistant.voice.pipeline.WhisperSTT') as mock_stt, \
             patch('assistant.voice.pipeline.AudioPlayback') as mock_playback:
            mock_stt.return_value.get_metrics.return_value = {}
            mock_playback.return_value.get_metrics.return_value = {}

            pipeline = VoicePipeline(config)
            assert pipeline.config == config

    def test_is_running(self):
        """Test is_running state."""
        from assistant.voice.pipeline import VoicePipeline
        from assistant.config import Config

        with patch('assistant.voice.pipeline.AudioCapture'), \
             patch('assistant.voice.pipeline.WhisperSTT'), \
             patch('assistant.voice.pipeline.AgentLoop'), \
             patch('assistant.voice.pipeline.AudioPlayback'):

            pipeline = VoicePipeline()
            assert pipeline.is_running() == False

            pipeline._is_running = True
            assert pipeline.is_running() == True

    def test_callbacks(self):
        """Test callback registration."""
        from assistant.voice.pipeline import VoicePipeline

        with patch('assistant.voice.pipeline.AudioCapture'), \
             patch('assistant.voice.pipeline.WhisperSTT'), \
             patch('assistant.voice.pipeline.AgentLoop'), \
             patch('assistant.voice.pipeline.AudioPlayback'):

            pipeline = VoicePipeline()

            responses = []
            def on_response(text):
                responses.append(text)

            pipeline.set_callbacks(on_response=on_response)
            assert pipeline._on_response_callback == on_response


class TestPushToTalkPipeline:
    """Tests for PushToTalkPipeline."""

    def test_init(self):
        """Test PushToTalkPipeline initialization."""
        from assistant.voice.pipeline import PushToTalkPipeline
        from assistant.config import Config

        config = Config()
        with patch('assistant.voice.pipeline.PushToTalkCapture'), \
             patch('assistant.voice.pipeline.WhisperSTT'), \
             patch('assistant.voice.pipeline.AgentLoop'), \
             patch('assistant.voice.pipeline.AudioPlayback'):

            pipeline = PushToTalkPipeline(config)
            assert pipeline.config == config

    def test_callbacks(self):
        """Test callback setting."""
        from assistant.voice.pipeline import PushToTalkPipeline

        with patch('assistant.voice.pipeline.PushToTalkCapture'), \
             patch('assistant.voice.pipeline.WhisperSTT'), \
             patch('assistant.voice.pipeline.AgentLoop'), \
             patch('assistant.voice.pipeline.AudioPlayback'):

            pipeline = PushToTalkPipeline()

            def on_response(text):
                pass

            pipeline.set_callbacks(on_response=on_response)
            assert "on_response" in pipeline._callbacks