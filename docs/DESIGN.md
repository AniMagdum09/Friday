# Design Document: Local Voice Assistant (Milestone 1)

## Architecture Overview

```
User Input -> Agent Loop -> Tool Registry -> Tool Functions -> Results back to user
                    |
              SQLite Memory
```

## Text-Only Core Components

### 1. Configuration (`assistant/config.py`)
- Centralized configuration using dataclasses
- Environment variable support for deployment flexibility
- Default values for model name, wake word, database path
- Allowlists for apps and file access (security)

### 2. Memory Store (`assistant/memory/store.py`)
SQLite-based storage with three tables:
- `facts`: Long-term key-value facts (e.g., "exam_date" -> "2024-01-15")
- `notes`: User notes with timestamps
- `timers`: Persistent timers that survive restart

Features:
- Context manager for database connections
- Automatic commit/rollback on errors
- In-memory conversation history (rolling window)

### 3. Tool Registry (`assistant/tools/registry.py`)
- Singleton pattern for global tool access
- Tools register with: schema, function, risk level, memory requirement
- Automatic argument validation against JSON schema
- Safe execution with error handling

### 4. Tools

**Time Tool** (`assistant/tools/time.py`)
- `get_time`: Returns current time, date, epoch
- Risk level: safe (read-only)

**Notes Tool** (`assistant/tools/notes.py`)
- `take_note`: Saves note to SQLite
- `read_notes`: Lists all saved notes
- Risk level: safe

**Timer Tool** (`assistant/tools/timer.py`)
- `set_timer`: Creates persistent timer with duration validation
- Max duration: 24 hours (86400 seconds)
- Risk level: safe

### 5. Agent Loop (`assistant/llm/agent_loop.py`)
- Ollama API integration via HTTP requests
- Two-turn processing for tool calls:
  1. Detect tool calls from model response
  2. Execute tools, send results back, get final response
- Conversation history management
- Error handling with user-friendly messages

## Design Decisions

### Model Choice: qwen2.5:7b-instruct
Chosen for:
- Native tool calling support via Ollama's /api/chat endpoint
- Strong reasoning abilities and code understanding
- OpenAI-compatible tool calling format fully supported
- 7B parameter model balances quality and resource usage

Alternative considered: phi3:mini
- Too small (~3.8B params) and does NOT support tool calling
- Would require prompt-engineering workarounds

Alternative considered: llama3.1:latest
- Larger model (~4GB+) with tool calling support
- Slower inference on modest hardware

### Tool Schema Format
Using OpenAI-compatible format for tool calling:
- Standardized, well-documented
- Supported by Ollama's /api/chat endpoint
- Easy to extend with new tools

### Safety Model
- All Milestone 1 tools are "safe" (read-only or state-additive)
- Validation happens at registry level
- No shell execution (prevents command injection)
- Allowlists in config for future app/file tools

#### Confirmation Flow

The agent implements a two-phase confirmation flow for state-changing operations:

1. **Tool Detection**: When the LLM proposes a tool call with `risk_level="confirm"`, the registry checks if the user has confirmed.

2. **Immediate Response**: If not confirmed, the agent immediately responds with a confirmation prompt:
   - "I need confirmation to open that application. Do you want me to proceed?"

3. **Response Handling**: The agent tracks pending confirmations using `_pending_confirmations` dictionary. When the user responds:
   - Positive responses: "yes", "yep", "sure", "ok", "okay", "please", "please do it", "go ahead", "proceed"
   - Negative responses: "no", "nope", "cancel", "stop", "don't", "dont"

4. **Execution**: On positive confirmation, the tool is re-executed with `user_confirmed=True`.

#### Risk Levels

| Level | Behavior | Use Cases |
|-------|----------|-----------|
| `safe` | Executes directly | time, notes, timer, memory_facts, file_summary, web_search, media_control |
| `confirm` | Requires user confirmation | open_app |
| `blocked` | Never executes | (reserved for dangerous operations) |

#### Audit Logging

All tool calls are logged to `logs/audit.log` as JSON entries:
- Timestamp
- Tool name
- Arguments
- Risk level
- Confirmation status
- Success/failure
- Result summary

#### Prompt Injection Defense

Text from external sources (files, web pages) is always wrapped in `<untrusted>...</untrusted>` tags before being presented to the LLM. This prevents the model from being tricked into executing commands from untrusted content.

### Conversation Context
- Keep last 10 turns in memory
- Not persisted to SQLite (ephemeral context)
- Long-term facts stored separately

## Testing Strategy

1. **Unit Tests** (`tests/test_*.py`)
   - Test each module in isolation
   - Use in-memory SQLite for tests
   - Mock Ollama for deterministic tests

2. **Integration Tests**
   - Full tool cycle (user -> model -> tool -> response)
   - Test with mocked Ollama responses

3. **Thread Safety**
   - SQLite handles concurrency
   - Singleton pattern for registry

# Design Document: Local Voice Assistant (Milestone 1 + 2)

## Architecture Overview (Milestone 2 Voice Pipeline)

### Complete Architecture
```
Mic -> Wake Word -> VAD -> faster-whisper (STT)
                               |
                         Agent loop (Ollama + tool calling)
                           |-- Tool registry (each tool = function + JSON schema)
                           |-- Safety layer (allowlist + confirmation)
                           |-- Memory (conversation context + SQLite facts)
                               |
                         Piper (TTS, streamed by sentence) -> speakers
```

### Audio Pipeline Flow
```
┌─────────────────────────────────────────────────────────────────┐
│                      VoicePipeline                                │
│  ┌─────────────┐  ┌──────┐  ┌───────┐  ┌───────┐  ┌───────┐      │
│  │ AudioCapture├─►│ VAD  │─►│ Whisper │─►│ Agent │─►│ TTS   │      │
│  │ (Wake Word) │  │      │  │   STT   │  │  Loop │  │ Piper │      │
│  └─────────────┘  └──────┘  └───────┘  └───────┘  └───────┘      │
│        │                                                                        │
│        └─ BARGE-IN: Stops TTS, returns to listen                               │
└─────────────────────────────────────────────────────────────────┘
```

## Text-Only Core Components (Milestone 1)

### 1. Configuration (`assistant/config.py`)
- Centralized configuration using dataclasses
- Environment variable support for deployment flexibility
- Default values for model name, wake word, database path
- Allowlists for apps and file access (security)

### 2. Memory Store (`assistant/memory/store.py`)
SQLite-based storage with three tables:
- `facts`: Long-term key-value facts (e.g., "exam_date" -> "2024-01-15")
- `notes`: User notes with timestamps
- `timers`: Persistent timers that survive restart

Features:
- Context manager for database connections
- Automatic commit/rollback on errors
- In-memory conversation history (rolling window)

### 3. Tool Registry (`assistant/tools/registry.py`)
- Singleton pattern for global tool access
- Tools register with: schema, function, risk level, memory requirement
- Automatic argument validation against JSON schema
- Safe execution with error handling

### 4. Tools

**Time Tool** (`assistant/tools/time.py`)
- `get_time`: Returns current time, date, epoch
- Risk level: safe (read-only)

**Notes Tool** (`assistant/tools/notes.py`)
- `take_note`: Saves note to SQLite
- `read_notes`: Lists all saved notes
- Risk level: safe

**Timer Tool** (`assistant/tools/timer.py`)
- `set_timer`: Creates persistent timer with duration validation
- Max duration: 24 hours (86400 seconds)
- Risk level: safe

### 5. Agent Loop (`assistant/llm/agent_loop.py`)
- Ollama API integration via HTTP requests
- Two-turn processing for tool calls:
  1. Detect tool calls from model response
  2. Execute tools, send results back, get final response
- Conversation history management
- Error handling with user-friendly messages

## Voice Pipeline Components (Milestone 2)

### 6. Wake Word Detection (`assistant/audio/wake_word.py`)
- Uses Silero VAD for voice activity detection
- Energy-based fallback when Silero unavailable
- Detects speech presence for wake word triggering
- Configurable threshold (default 0.5)

Design decisions:
- Not using actual Wake Word models (like Porcupine) to keep offline
- Instead using VAD + simple "speech detected" approach
- Wake word name ("Friday") acts as acknowledgment
- Tradeoff: May false-trigger on any speech, but keeps fully offline

### 7. Voice Activity Detection (`assistant/audio/vad.py`)
- Streaming state machine: silence -> speech_start -> speech -> speech_end
- Silero VAD model (neural network based)
- Energy-based fallback for when Silero fails
- Configurable silence duration to end segments (default 1000ms)

State machine transitions:
```
silence ─(speech detected)→ speech_start ─(continues speech)→ speech
  └─(enough silence)─(speech_end)┘                         │
                                                              └──(silence)──→ silence
```

### 8. Audio Capture (`assistant/audio/capture.py`)
- `AudioCapture`: Complete pipeline with wake word + VAD
- `PushToTalkCapture`: For testing without wake word
- Event-based callbacks for state changes
- Automatic mode switching: wake word → command listening → back to wake word

### 9. Speech-to-Text (`assistant/stt/whisper_stt.py`)
- Uses faster-whisper (local Whisper models)
- Multiple model sizes: tiny, base, small, medium, large
- Default: base model (~74M params), int8 quantized, CPU
- Word error rate trade-off: smaller models faster but less accurate

Configuration from config:
- `stt_model_size`: Model size (tiny, base, small, medium, large)
- `stt_device`: CPU or CUDA
- `stt_compute_type`: int8, float16, float32

### 10. Text-to-Speech (`assistant/audio/playback.py`)
- Piper TTS for local speech synthesis
- Downloads voice models from HuggingFace
- Streaming by sentence for lower latency
- Barge-in detection: stops playback if user speaks

Fallback:
- macOS: system `say` command
- Windows: edge-tts (requires internet)
- No internet: prints text to console

### 11. Voice Pipeline (`assistant/voice/pipeline.py`)
- `VoicePipeline`: Complete wake word → STT → Agent → TTS
- `PushToTalkPipeline`: For testing without wake word
- Barge-in support: stop TTS when user interrupts
- Latency metrics per stage

## Design Decisions (Milestone 2)

### Wake Word Approach
**Decision: VAD + Speech Detection (not trained wake word)**

Why not use wake word models like Porcupine?
- They require keyword files/models
- Porcupine is commercial
- Keeping fully offline with existing dependencies

Tradeoff:
- More false triggers on any speech
- Simpler, fully open-source, no downloads needed
- Can switch to Porcupine/Keeba later if needed

### STT Model Size
**Decision: Base model with int8 quantization**

| Size | Parameters | Speed (CPU) | Accuracy |
|------|------------|-------------|----------|
| tiny | 39M | Fastest | Low |
| base | 74M | Fast | Good |
| small | 244M | Medium | Better |
| medium | 769M | Slow | High |
| large | 1.5B | Slowest | Best |

Selected base/int8 as balance of speed and accuracy for 2024 laptop hardware.

### Piper Voice Selection
**Decision: auto-download from HuggingFace**

- Uses `en_US-lessac-medium` by default
- Downloads on first use
- No pre-installed voice required
- Can be overridden via TTS_VOICE env var

### Barge-in Implementation
**Decision: energy-based detection during TTS**

- Monitors microphone during playback
- RMS threshold of 0.02 for speech detection
- Stops TTS immediately on user speech
- Returns to wake word listening mode

## Files Created (Milestone 1 + 2)

```
assistant/
  __init__.py
  config.py           # Configuration settings
  memory/
    __init__.py
    store.py          # SQLite memory store
  tools/
    __init__.py
    registry.py       # Tool registry singleton
    time.py           # get_time tool
    notes.py          # take_note, read_notes tools
    timer.py          # set_timer tool
  llm/
    __init__.py
    agent_loop.py     # Ollama tool-calling agent
  audio/
    __init__.py
    capture.py        # AudioCapture, PushToTalkCapture
    vad.py            # VoiceActivityDetector
    wake_word.py      # WakeWordDetector
    playback.py       # AudioPlayback (Piper TTS)
  stt/
    __init__.py
    whisper_stt.py    # WhisperSTT
  voice/
    __init__.py
    pipeline.py       # VoicePipeline, PushToTalkPipeline
tests/
  test_memory.py      # Memory store tests
  test_tools.py       # Tool tests
  test_agent_loop.py  # Agent loop tests
  test_integration_minimal.py
  test_audio.py       # Audio module tests
  test_safety.py      # Safety layer tests (42 tests)
  test_asr_normalizer.py  # ASR normalization tests (21 tests)
docs/
  DESIGN.md           # This file
README.md             # Project documentation
```

## ASR Normalization Layer (Milestone 2 + 3)

### Problem Statement
Whisper speech-to-text models, especially when running on CPU with quantization, can introduce transcription errors. Common phoneme confusions lead to:
- "settings" → "sitting"
- "chrome" → "chrom"
- "youtube" → "yt"
- "spotify" → "spot"

These errors would cause valid commands to be refused by the safety layer's allowlist check.

### Solution: Two-Tier Normalization

#### Tier 1: Phonetic Group Matching (`assistant/audio/asr_normalizer.py`)

```python
ASR_PHONETIC_GROUPS = [
    # (canonical_form, [variant spellings that ASR might produce])
    ("settings", ["settings", "setting", "sitting", "settin"]),
    ("chrome", ["chrome", "chrom"]),
    ("spotify", ["spotify", "spot"]),
    ("youtube", ["youtube", "yt"]),
]
```

This provides fuzzy matching for common ASR variants.

#### Tier 2: Explicit Correction Mappings

```python
ASR_CORRECTIONS = {
    "sitting": "settings",
    "settin": "settings",
    "chrom": "chrome",
    "spot": "spotify",
    "yt": "youtube",
}
```

One-way mappings only: incorrect→correct, never the reverse.

### Integration Points

1. **Tool Entry Point**: Normalizer called in `VoicePipeline` before agent processing
2. **Safety Layer**: `is_app_allowed()` normalizes app names before allowlist check
3. **Open_App Tool**: Validates against normalized aliases

### Test Coverage
- 21 unit tests for ASR normalization
- 10 safety integration tests for normalized app allowlist checks
- All tests pass with Windows-friendly ASCII output

### Design Trade-offs

| Approach | Pros | Cons |
|----------|------|------|
| Phonetic groups only | Handles fuzzy matching, extensible | Requires manual maintenance |
| Correction mappings | Precise, one-way | Doesn't generalize to new variants |
| LLM-based correction | Automatic, learns patterns | Adds latency, requires model support |

**Selected**: Hybrid approach (both) for maximum coverage with minimal latency.

## Running the Tests

```bash
python -m pytest tests/ -v
```

## Voice Pipeline Usage

### Prerequisites
- Microphone connected and working
- Speakers/headphones configured
- faster-whisper model downloaded (first run downloads automatically)

### Test Commands
```bash
# Push-to-talk mode (no wake word)
python main.py --ptt

# Wake word mode
python main.py --voice

# Test STT only
python main.py --stt-test

# Test TTS only
python main.py --tts-test

# List audio devices
python main.py --list-devices
```

## Remaining Milestones
- Milestone 3: All 8 tools + safety layer (confirmations, audit log)
- Milestone 4: Measurement and evaluation (latency tables, eval set)
- Milestone 5: Optimization and polish (demo video, final documentation)