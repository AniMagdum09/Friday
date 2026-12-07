# Local Voice Assistant (Friday)

A fully local, voice-controlled personal assistant (Tony Stark "Friday" style) that listens for a wake word, understands speech, decides which tool to run using an LLM with tool calling, performs the action, and replies by voice. This is a portfolio project for FAANG-level placement interviews.

## Tech Stack
- Python 3.11+
- Ollama (local LLM inference)
- FastAPI (control API + WebSocket)
- SQLite (memory)
- pytest (testing)

## Current Milestone: 2 - Voice Pipeline

Milestone 2 Complete! The voice pipeline is fully implemented with wake word detection, VAD, STT, and TTS.

**Implemented components (Milestone 2):**
- [x] Audio capture with wake word + VAD pipeline
- [x] Wake word detection using Silero VAD with energy fallback
- [x] Voice Activity Detection with streaming state machine
- [x] WhisperSTT using faster-whisper (base model, int8, CPU)
- [x] AudioPlayback with Piper TTS and barge-in monitoring
- [x] VoicePipeline integrating all components
- [x] PushToTalkPipeline for testing without wake word
- [x] 43 pytest tests (37 Milestone 1 + 12 new audio tests)

**Implemented components (Milestone 1):**
- [x] Ollama tool-calling agent loop
- [x] Tool registry with 4 tools (get_time, take_note, read_notes, set_timer)
- [x] SQLite memory for conversation history and facts
- [x] Integration tests with real LLM

### Components
| Component | Module | Description |
|-----------|--------|-------------|
| Config | `assistant/config.py` | Central configuration |
| Memory | `assistant/memory/store.py` | SQLite storage |
| Tools | `assistant/tools/*.py` | Tool implementations |
| Agent | `assistant/llm/agent_loop.py` | Ollama integration |
| Audio Capture | `assistant/audio/capture.py` | Wake word + VAD pipeline |
| Wake Word | `assistant/audio/wake_word.py` | Silero VAD-based detection |
| VAD | `assistant/audio/vad.py` | Voice activity detection |
| STT | `assistant/stt/whisper_stt.py` | Whisper speech-to-text |
| TTS | `assistant/audio/playback.py` | Piper text-to-speech |
| Voice Pipeline | `assistant/voice/pipeline.py` | Complete integration |

### Quick Start

1. Install Python 3.11+ and Ollama
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Pull an Ollama model with tool calling support (requires ~5GB):
   ```bash
   ollama pull qwen2.5:7b-instruct
   ollama serve
   ```
   > **Important:** `phi3:mini` does NOT support tool calling and won't work with this project.

4. Run all tests:
   ```bash
   python -m pytest tests/ -v
   ```
5. Run integration test:
   ```bash
   python main.py --test
   ```
6. Run interactive text mode:
   ```
   python main.py
   ```

### Voice Testing (Microphone Required)

Test the voice pipeline with push-to-talk (no wake word needed):
```bash
python main.py --ptt
```

Test wake word listening:
```bash
python main.py --voice
```

Test STT with microphone recording:
```bash
python main.py --stt-test
```

Test TTS:
```bash
python main.py --tts-test
```

List available audio devices:
```bash
python main.py --list-devices
```

### Available Tools (Milestone 1)
- `get_time` - Get current time and date
- `take_note` - Save a note with content
- `read_notes` - Read all saved notes
- `set_timer` - Set a persistent timer with duration and label

### Example Usage
```
> What time is it?
Assistant: The current time is 2:30:45 PM on Monday, December 07, 2026.

> Take a note: remember to buy milk
Assistant: I've saved your note: remember to buy milk.

> Read my notes
Assistant: Here are your notes:
1. remember to buy milk (Created on 2026-12-07 15:30:00)

> Set a timer for 30 seconds called lunch break
Assistant: I have set a timer for 30 seconds. You will be notified when it's done.
```

### Long-Term Planned Tools
1. Open applications (from allowlist)
2. Web search with summary
3. Media control (play/pause/next/volume)
4. File summarization
5. Fact recall ("remember that...")

## Performance Targets
- End-to-end latency: < 2 seconds for simple commands
- All tools work offline

## Safety Features
- Tool allowlists in configuration
- Confirmation flow for state-changing operations
- Audit logging
- Prompt injection defense

## Project Structure
```
.
├── assistant/           # Main package
│   ├── config.py       # Configuration
│   ├── memory/         # SQLite memory store
│   ├── tools/          # Tool implementations
│   ├── llm/            # Agent loop and prompts
│   ├── audio/          # Audio capture, wake word, VAD, playback
│   ├── stt/            # Speech-to-text (Whisper)
│   ├── tts/            # Text-to-speech (Piper)
│   ├── voice/          # Complete voice pipeline
│   └── __init__.py
├── tests/              # pytest tests
├── docs/               # Design documents
├── main.py             # CLI entry point
├── requirements.txt
└── README.md
```

## Development

Run tests with coverage:
```bash
python -m pytest tests/ -v --cov=assistant --cov-report=html
```

## Model Selection

### qwen2.5:7b-instruct (Recommended)
- **Size:** ~4.7GB
- **Capabilities:** tool calling, completion
- **Status:** ✅ Fully compatible with this project
- **Install:** `ollama pull qwen2.5:7b-instruct`

### phi3:mini (Not Compatible)
- **Size:** ~2.2GB
- **Capabilities:** completion only (NO tool calling)
- **Status:** ❌ Does not support tool calling

## License
MIT - Open source for portfolio demonstration.