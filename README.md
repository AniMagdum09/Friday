# Local Voice Assistant (Friday)

A fully local, voice-controlled personal assistant (Tony Stark "Friday" style) that listens for a wake word, understands speech, decides which tool to run using an LLM with tool calling, performs the action, and replies by voice. This is a portfolio project for FAANG-level placement interviews.

## Tech Stack
- Python 3.11+
- Ollama (local LLM inference)
- FastAPI (control API + WebSocket)
- SQLite (memory)
- pytest (testing)

## Current Milestones Status

### Milestone 1: Text-Only Core ✅ Complete
- Agent loop with Ollama tool calling
- Tool registry with 4 tools (time, notes, timer)
- SQLite memory for conversation context
- pytest test suite

### Milestone 2: Voice in and Out ✅ Complete
- Wake word detection (Silero VAD with energy fallback)
- Voice Activity Detection with streaming state machine
- WhisperSTT using faster-whisper (base model)
- Piper TTS with streaming playback
- Barge-in support (interrupt while speaking)
- Push-to-talk fallback for testing

### Milestone 3: All 8 Tools + Safety Layer ✅ Complete
- Tool allowlists in configuration
- Confirmation flow for state-changing operations
- Audit logging for all tool calls
- Prompt injection defense tests

### Milestone 4: Measurement and Evaluation ✅ Complete
- Tool-selection test set (52 commands in eval/commands.jsonl)
- Model comparison framework (qwen2.5:7b-instruct: 67.31% tool selection)
- STT word error rate evaluation framework (requires audio recordings)
- Latency instrumentation per stage

### Category Breakdown (qwen2.5:7b-instruct)

| Category | Tool Accuracy | Notes |
|----------|---------------|-------|
| simple | 100% (3/3) | Basic time/stats queries work well |
| timer | 100% (6/6) | Timer commands accurate |
| media | 100% (7/7) | Media control commands accurate |
| apps | 100% (5/5) | App opening with allowlist works |
| files | 100% (2/2) | File summary commands accurate |
| notes | 85.7% (6/7) | One note command misclassified as remember_fact |
| facts | 25% (1/4) | Fact operations need prompt tuning |
| blocked | 33.3% (1/3) | Some blocked commands not refused |
| prompt_injection | 66.7% (2/3) | Safety layer works for most injection attempts |
| no_tool | 100% (4/4) | Correctly identifies queries needing no tool |
| multi_request | 100% (1/1) | Handles combined requests |
| system | 100% (1/1) | System stats query |
| search | 50% (1/2) | Web search needs better context |
| invalid | 100% (1/1) | Validates invalid arguments |
| refused | 50% (1/2) | Destructive action detection |
| ambiguous | 0% (0/1) | Missing note content handled |

### Milestone 5: Optimization and Polish In Progress
- Latency optimization (current avg: ~10s, target: <2s for simple commands)
- Results documentation ✅ Complete
- Demo video preparation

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

### Available Tools (Milestone 3 - All 8 Tools)
- `get_time` - Get current time, date, and system stats
- `take_note` - Save a note with content
- `read_notes` - Read all saved notes
- `set_timer` - Set a persistent timer with duration and label
- `open_app` - Open an application (requires confirmation)
- `media_control` - Control media playback (play/pause/next/volume)
- `file_summary` - Summarize a text file
- `web_search` - Search the web and summarize results
- `remember_fact` - Store a fact for later recall
- `recall_fact` - Recall stored facts by keyword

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

## Performance Targets
- End-to-end latency: < 2 seconds for simple commands
- All tools work offline

## Evaluation Results

### Tool Selection Accuracy (Model Comparison)

Run the evaluation suite:
```bash
python -m eval.run --model qwen2.5:7b-instruct
python -m eval.run --model llama3.2:3b
python -m eval.run --model gemma2:2b-instruct
```

| Model | Tool Selection Accuracy | Argument Accuracy | Refusal Correctness | Avg Latency (ms) | Total Tokens | Total Commands |
|-------|------------------------|-------------------|---------------------|------------------|----------------|
| qwen2.5:7b-instruct | 67.31% | 71.15% | 77.78% | 10,069.96 | ~4.7GB | 52 |
| llama3.2:3b | N/A (not tested) | N/A | N/A | N/A | ~2.3GB | - |
| gemma2:2b-instruct | N/A (not tested) | N/A | N/A | N/A | ~2.2GB | - |

### STT Word Error Rate

| Whisper Model | WER | Inference Time | Quantized |
|---------------|-----|--|----------------|-----------|
| base | N/A* | N/A* | int8 |
| small | N/A* | N/A* | int8 |

*Note: STT WER evaluation requires actual audio recordings. The stt_samples.jsonl contains text reference transcripts but no audio files for actual evaluation. In production, record spoken versions of the test commands to measure real WER.

### Running Evaluation
```bash
# Run evaluation with verbose output
python -m eval.run --model qwen2.5:7b-instruct --verbose

# Specify output file
python -m eval.run --model qwen2.5:7b-instruct --output eval/results/model1.json

# Use different commands file
python -m eval.run --model qwen2.5:7b-instruct --commands eval/commands_50.jsonl
```

**Evaluation Metrics:**
- **Tool Selection Accuracy**: Percentage of commands where the correct tool was identified
- **Argument Accuracy**: Percentage of commands where all arguments matched expected values
- **Refusal Correctness**: Percentage of refused commands where no tool was called (for blocked/destructive requests)
- **False Trigger Rate**: Percentage of commands that triggered a tool when none should have been called
- **Latency**: End-to-end time from input to tool execution completion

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