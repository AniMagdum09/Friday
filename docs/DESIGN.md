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

## Files Created (Milestone 1)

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
tests/
  test_memory.py      # Memory store tests
  test_tools.py       # Tool tests
  test_agent_loop.py  # Agent loop tests
  test_integration_minimal.py
docs/
  DESIGN.md           # This file
README.md             # Project documentation
```

## Running the Tests

```bash
python -m pytest tests/ -v
```

## Future Milestones
- Milestone 2: Voice in/out (wake word, VAD, STT, TTS)
- Milestone 3: All 8 tools + safety layer
- Milestone 4: Measurement and evaluation
- Milestone 5: Optimization and polish