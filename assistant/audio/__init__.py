"""Audio capture, wake word detection, VAD, and playback module."""

# Event constants for AudioCapture
WAKE_WORD_EVENT = "wake_word_event"
SPEECH_START_EVENT = "speech_start"
SPEECH_END_EVENT = "speech_end"
SPEECH_CHUNK_EVENT = "speech_chunk"

from assistant.audio.capture import AudioCapture, PushToTalkCapture
from assistant.audio.vad import VoiceActivityDetector, create_vad
from assistant.audio.playback import AudioPlayback
from assistant.audio.wake_word import WakeWordDetector

__all__ = [
    "AudioCapture", "PushToTalkCapture", "VoiceActivityDetector", "create_vad",
    "AudioPlayback", "WakeWordDetector",
    "WAKE_WORD_EVENT", "SPEECH_START_EVENT", "SPEECH_END_EVENT", "SPEECH_CHUNK_EVENT"
]