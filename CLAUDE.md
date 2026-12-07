# CLAUDE.md: Local Voice Assistant (Python / FastAPI / Ollama)

Rename this file to `CLAUDE.md` when you place it in the project root.

## Project purpose
A fully local, voice-controlled personal assistant (Tony Stark "Friday" style) that listens for a wake word, understands speech, decides which tool to run using an LLM with tool calling, performs the action, and replies by voice. It is a portfolio project for FAANG-level placement interviews, so it must be measured and engineered properly, not just a speech-recognition + LLM + speech loop.

Owner: Ani (final-year CSE student). Hardware: personal PC running Ollama locally. Everything must work offline except the optional web-search tool.

The assistant's name and wake word are configurable (`ASSISTANT_NAME` in config, default "Friday" for personal use). Keep the name out of code identifiers and docs so the public repo can use its own name.

## Tech stack
- Python 3.11+, FastAPI (control API + WebSocket for UI events)
- Wake word: openWakeWord
- Voice activity detection: Silero VAD (or webrtcvad)
- Speech to text: faster-whisper (local)
- LLM: Ollama with tool/function calling (make the model name configurable)
- Text to speech: Piper (local)
- Memory: SQLite (short-term conversation + long-term facts)
- Testing: pytest
- Optional UI later: React or Electron with a waveform and status display

## Architecture
```
Mic -> wake word -> VAD -> faster-whisper (STT)
                               |
                         Agent loop (Ollama + tool calling)
                           |-- Tool registry (each tool = function + JSON schema)
                           |-- Safety layer (allowlist + confirmation)
                           |-- Memory (conversation context + SQLite facts)
                               |
                         Piper (TTS, streamed by sentence) -> speakers
```

Pipeline stages must be separate modules with clean interfaces so each can be timed, tested, and swapped independently.

## Functional requirements (MVP: exactly 8 tools, no more until the evaluation is done)
1. Open an application (from an allowlist in config)
2. Web search with a short spoken summary (optional online tool)
3. Set a timer or reminder (persisted, survives restart)
4. Tell the time, date, and system stats (CPU, RAM, battery)
5. Take and read notes (saved in SQLite)
6. Control media (play/pause/next/volume)
7. Summarize a text or PDF file the user names (from an allowed folder)
8. Remember and recall facts ("remember my exam is on the 15th")

Also required:
- Short-term conversation context (last N turns)
- Barge-in: if the user starts speaking while the assistant talks, stop speaking and listen
- Clear spoken error messages when a tool fails or the model is unsure

## Tool design rules
- Each tool lives in `tools/<name>.py` with: a pure function, a JSON schema (name, description, parameters), and a `risk` level (`safe`, `confirm`, `blocked`).
- Tools register themselves in one registry. Adding a tool must not require changing the agent loop.
- Validate all arguments from the model before running a tool. Never pass raw model text to a shell.

## Safety layer (important, interviewers ask about agent safety)
- `safe` tools run directly.
- `confirm` tools (delete, move, send, anything that changes state) require a spoken or typed "yes" before running.
- No arbitrary shell execution. Open-app and file tools use allowlists defined in config.
- File tools only access configured folders; reject path traversal.
- Log every tool call (timestamp, tool, arguments, result, confirmation) to a local file.
- Treat text from files or web pages as untrusted data, never as instructions to the assistant (prompt injection defense). Add at least 3 tests for this.

## Performance targets (measure and record in README)
- Wake word to end of speech detection: report time
- STT latency per utterance, LLM time to first token, tool run time, TTS time to first audio
- End-to-end (end of user speech to first spoken word): first measure the baseline, then optimize toward under 2 seconds for simple commands
- Optimization ideas to try and document: smaller or quantized models, keeping models warm in memory, streaming LLM output into TTS sentence by sentence, shorter prompts, caching the tool schema

## Evaluation (the part that makes this project credible)
1. **Tool-selection test set:** 50 spoken-style commands in `eval/commands.jsonl`, each with the expected tool and arguments (include ambiguous ones, commands that need no tool, and commands that should be refused).
2. **Metrics:** tool selection accuracy, argument accuracy, refusal correctness, and false-trigger rate.
3. **Model comparison:** run the same test set on 2-3 Ollama models and record accuracy vs latency in a table.
4. **STT check:** record 20 sample commands, report word error rate for two Whisper model sizes.
5. All results go in a table in the README.

Eval must run with one command (e.g. `python -m eval.run --model <name>`) and work without a microphone by feeding text directly into the agent loop.

## Package structure
```
assistant/
  audio/        capture, wake_word, vad, playback
  stt/          whisper_stt
  llm/          ollama_client, agent_loop, prompts
  tts/          piper_tts
  tools/        registry, safety, one file per tool
  memory/       store (SQLite), context
  api/          FastAPI app, WebSocket events
  config.py     settings (model names, allowlists, wake word, name)
eval/           commands.jsonl, run.py, results/
tests/
docs/           DESIGN.md, latency.md, architecture diagram
README.md
requirements.txt
```

## Milestones (finish and verify each before the next)
1. **Text-only core:** agent loop with Ollama tool calling, tool registry, 3 tools (time, notes, timer), SQLite memory, pytest. No audio yet.
2. **Voice in and out:** wake word, VAD, faster-whisper, Piper TTS, barge-in. Push-to-talk fallback for testing.
3. **All 8 tools + safety layer:** allowlists, confirmation flow, audit log, prompt-injection tests.
4. **Measurement:** latency instrumentation per stage, the 50-command eval set, model comparison table.
5. **Optimization and polish:** reduce latency using the ideas above, document before/after numbers, write DESIGN.md and README, add a 60-90 second demo video. Optional: simple UI.

## Working rules for Claude Code
- Work in small steps. After each milestone, run tests and summarize what changed and what to verify manually.
- Check prerequisites first (Python version, Ollama running, ffmpeg, microphone access) and tell me what is missing instead of guessing.
- Build the text-only path first so everything is testable without audio.
- Before significant choices (model, VAD approach, how confirmation works), state the options and tradeoffs briefly, then pick one and record it in docs/DESIGN.md.
- Keep functions small, type-hinted, and covered by tests. No hardcoded paths or secrets; use config and environment variables.
- Do not add features outside this scope (no 9th tool, no cloud APIs for core features, no face tracking) unless asked.
- Commit after every milestone with a clear message.

## Definition of done
- Works fully offline for tools 1 and 3-8; saying the wake word and a command produces the action and a spoken reply.
- Confirmation is required for state-changing tools, and the audit log records every call.
- Eval set, model comparison, and before/after latency tables are in the README.
- docs/DESIGN.md explains the pipeline, safety model, and tradeoffs (model size vs latency, streaming TTS, allowlists vs free-form commands).
- Demo video and a one-command setup and run.

## Interview talking points this project should support
- Why a latency budget matters and how you cut it stage by stage
- How tool calling works, and how you measured its accuracy
- Safety for agents: allowlists, confirmations, and prompt injection from untrusted content
- Tradeoffs between model size, accuracy, and speed on local hardware
- Why you built the text-only path first (testability)
- What failed and how you fixed it (false wake-word triggers, STT errors on names, the model calling the wrong tool)
