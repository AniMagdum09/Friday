#!/usr/bin/env python3
"""Command-line interface for testing the voice assistant."""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from assistant.config import Config
from assistant.memory.store import MemoryStore
from assistant.llm.agent_loop import AgentLoop
from assistant.tools.registry import get_registry


def interactive_mode():
    """Run an interactive test session (text-only)."""
    print("=" * 60)
    print("Milestone 1: Text-Only Core Test")
    print("=" * 60)

    # Initialize components
    config = Config()
    memory = MemoryStore(config.db_path)
    registry = get_registry()

    print(f"\nModel: {config.model_name}")
    print(f"Tools available: {', '.join(registry.list_tools())}")
    print(f"\nType 'quit' to exit, 'clear' to clear history")
    print("-" * 40)

    # Create agent
    agent = AgentLoop(config=config, memory=memory, registry=registry)

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ('quit', 'exit', 'bye'):
            print("Goodbye!")
            break

        if user_input.lower() == 'clear':
            agent.clear_history()
            print("Conversation history cleared.")
            continue

        if user_input.lower() == 'history':
            history = agent.get_history()
            print(f"\nConversation history ({len(history)} turns):")
            for turn in history:
                print(f"  {turn['role']}: {turn['content'][:80]}...")
            continue

        if user_input.lower() == 'facts':
            facts = memory.list_facts()
            print(f"\nSaved facts ({len(facts)}):")
            for f in facts:
                print(f"  {f['key']}: {f['value']}")
            continue

        if user_input.lower().startswith('remember '):
            # Handle "remember <key> is <value>" format
            parts = user_input[9:].split(' is ', 1)
            if len(parts) == 2:
                key, value = parts
                memory.store_fact(key.strip(), value.strip())
                print(f"Stored fact: {key.strip()} = {value.strip()}")
                continue

        if user_input.lower().startswith('recall '):
            # Handle "recall <key>" format
            key = user_input[7:].strip()
            value = memory.recall_fact(key)
            if value:
                print(f"{key} = {value}")
            else:
                print(f"I don't know the value for '{key}'")
            continue

        # Process through agent
        print("\nProcessing...")
        result = agent.process(user_input)
        print(f"\nAssistant: {result['response']}")


def test_mode():
    """Run a quick test to verify everything works."""
    print("Running quick integration test...")

    config = Config()
    memory = MemoryStore(config.db_path)
    registry = get_registry()
    agent = AgentLoop(config=config, memory=memory, registry=registry)

    test_queries = [
        "What time is it?",
        "Take a note: my favorite color is blue",
        "Read my notes",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        result = agent.process(query)
        print(f"Response: {result['response']}")

    print("\nTest complete!")


def voice_mode(push_to_talk: bool = False):
    """Run voice pipeline mode."""
    from assistant.voice.pipeline import VoicePipeline, PushToTalkPipeline

    config = Config()

    if push_to_talk:
        print("=" * 60)
        print("Milestone 2: Push-to-Talk Voice Test")
        print("=" * 60)
        pipeline = PushToTalkPipeline(config)
    else:
        print("=" * 60)
        print("Milestone 2: Wake Word Voice Pipeline")
        print("=" * 60)
        pipeline = VoicePipeline(config)

    def on_response(text):
        print(f"\nAssistant: {text}")

    def on_error(error):
        print(f"\nError: {error}")

    def on_state(state):
        print(f"\nState: {state}")

    pipeline.set_callbacks(
        on_response=on_response,
        on_error=on_error,
        on_state_change=on_state
    )

    try:
        pipeline.start()
        print("\nRunning... Press Ctrl+C to stop")
        while pipeline.is_running():
            import time
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        pipeline.stop()


def stt_test():
    """Test STT with a sample audio file or microphone."""
    from assistant.stt.whisper_stt import WhisperSTT
    import sounddevice as sd
    import numpy as np

    config = Config()
    stt = WhisperSTT.create_from_config(config)

    print("STT Test - Recording 5 seconds of audio...")
    sample_rate = 16000
    duration = 5

    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    audio = audio[:, 0]

    print("Transcribing...")
    result = stt.transcribe(audio, sample_rate)
    print(f"Text: '{result.text}'")
    print(f"Language: {result.language} ({result.language_probability:.2f})")
    print(f"Inference time: {result.inference_time_ms:.0f}ms")


def tts_test():
    """Test TTS with a sample text."""
    from assistant.audio.playback import AudioPlayback

    config = Config()
    tts = AudioPlayback(config)

    test_text = "Hello! This is a test of the Piper text-to-speech system. It should sound natural and clear."
    print(f"Speaking: {test_text}")
    tts.speak(test_text, blocking=True)

    metrics = tts.get_metrics()
    print(f"TTS Metrics: {metrics}")


def list_audio_devices():
    """List available audio devices."""
    import sounddevice as sd
    devices = sd.query_devices()
    print("\nAvailable Audio Devices:")
    for i, d in enumerate(devices):
        if d['max_input_channels'] > 0:
            print(f"  [{i}] {d['name']} (in: {d['max_input_channels']} ch)")
        if d['max_output_channels'] > 0:
            print(f"  [{i}] {d['name']} (out: {d['max_output_channels']} ch)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Voice Assistant Test Modes")
    parser.add_argument("--test", action="store_true", help="Run quick integration test")
    parser.add_argument("--voice", action="store_true", help="Run wake word voice pipeline")
    parser.add_argument("--ptt", action="store_true", help="Run push-to-talk voice pipeline")
    parser.add_argument("--stt-test", action="store_true", help="Test STT with microphone")
    parser.add_argument("--tts-test", action="store_true", help="Test TTS")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices")

    args = parser.parse_args()

    if args.test:
        test_mode()
    elif args.voice:
        voice_mode(push_to_talk=False)
    elif args.ptt:
        voice_mode(push_to_talk=True)
    elif args.stt_test:
        stt_test()
    elif args.tts_test:
        tts_test()
    elif args.list_devices:
        list_audio_devices()
    else:
        interactive_mode()