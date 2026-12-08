"""Tests for the agent loop module."""

import os
import pytest
import requests
from unittest.mock import patch, MagicMock


class TestAgentLoop:
    """Tests for the AgentLoop class."""

    @pytest.fixture
    def mock_memory(self):
        """Create a mock memory store."""
        import tempfile
        from assistant.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test_agent.db"
            memory = MemoryStore(db_path=db_path)
            yield memory

    @pytest.fixture
    def mock_config(self):
        """Create a test config."""
        from assistant.config import Config
        return Config(model_name="qwen2.5:7b-instruct")

    def test_build_messages(self, mock_config, mock_memory):
        """Test message building for LLM."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)
        messages = agent._build_messages("Hello, how are you?")

        # Should start with system prompt
        assert messages[0]["role"] == "system"

        # Should have user message
        user_msgs = [m for m in messages if m.get("role") == "user"]
        assert len(user_msgs) == 1
        assert user_msgs[0]["content"] == "Hello, how are you?"

    def test_process_simple_query(self, mock_config, mock_memory):
        """Test processing a simple query without tool calls."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)

        # Mock the Ollama response - return tuple (response_dict, error)
        mock_response = {
            "message": {
                "content": "Hello! I'm doing well, thank you for asking.",
                "tool_calls": []
            }
        }

        with patch.object(agent, '_call_ollama', return_value=(mock_response, None)):
            result = agent.process("How are you?")

            assert "response" in result
            assert "doing well" in result["response"].lower()

    def test_process_tool_call(self, mock_config, mock_memory):
        """Test processing a query that triggers a tool call."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)

        # First response with tool call
        tool_call_response = {
            "message": {
                "content": "I'll check the time for you.",
                "tool_calls": [{
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_time",
                        "arguments": "{}"
                    }
                }]
            }
        }

        # Final response after tool
        final_response = {
            "message": {
                "content": "The current time is 2:30:45 PM.",
                "tool_calls": []
            }
        }

        # Need two calls: first for tool detection, second for final response
        with patch.object(agent, '_call_ollama', side_effect=[
            (tool_call_response, None),
            (final_response, None)
        ]):
            result = agent.process("What time is it?")

            assert "response" in result
            assert "time" in result["response"].lower()

    def test_process_ollama_error(self, mock_config, mock_memory):
        """Test handling Ollama API errors."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)

        with patch.object(agent, '_call_ollama', return_value=(None, "Connection refused")):
            result = agent.process("Hello")

            assert "error" in result["response"].lower()
            assert "Connection refused" in result["response"]

    def test_clear_history(self, mock_config, mock_memory):
        """Test clearing conversation history."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)

        agent.memory.add_conversation_turn("user", "Hello")
        assert len(agent.get_history()) == 1

        agent.clear_history()
        assert len(agent.get_history()) == 0


class TestAgentLoopIntegration:
    """Integration tests for the agent loop."""

    @pytest.fixture
    def config(self):
        """Create a test config."""
        from assistant.config import Config
        return Config(model_name="qwen2.5:7b-instruct")

    @pytest.fixture
    def memory(self):
        """Create a memory store for testing."""
        import tempfile
        from assistant.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test_integration.db"
            memory = MemoryStore(db_path=db_path)
            yield memory

    @pytest.fixture
    def registry(self):
        """Create a tool registry."""
        from assistant.tools.registry import ToolRegistry
        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()

        # Register basic tools
        from assistant.tools.time import get_time_tool, TOOL_SCHEMA as time_schema
        from assistant.tools.notes import take_note_tool, read_notes_tool
        from assistant.tools.notes import TAKE_NOTE_SCHEMA, READ_NOTES_SCHEMA
        from assistant.tools.timer import set_timer_tool, SET_TIMER_SCHEMA

        registry.register("get_time", time_schema, get_time_tool)
        registry.register("take_note", TAKE_NOTE_SCHEMA, take_note_tool)
        registry.register("read_notes", READ_NOTES_SCHEMA, read_notes_tool)
        registry.register("set_timer", SET_TIMER_SCHEMA, set_timer_tool)

        return registry

    def test_full_cycle_time_tool(self, config, memory, registry):
        """Test a full cycle with get_time tool."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=config, memory=memory, registry=registry)

        # First response with tool call
        tool_call_response = {
            "message": {
                "content": "Let me check the time.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_time",
                        "arguments": "{}"
                    }
                }]
            }
        }

        # Final response
        final_response = {
            "message": {
                "content": "The current time is 3:45:12 PM.",
                "tool_calls": []
            }
        }

        with patch.object(agent, '_call_ollama', side_effect=[
            (tool_call_response, None),
            (final_response, None)
        ]):
            result = agent.process("What time is it?")

            assert "response" in result
            assert "time" in result["response"].lower() or "PM" in result["response"] or "AM" in result["response"]

    def test_full_cycle_notes_tool(self, config, memory, registry):
        """Test a full cycle with notes tool."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=config, memory=memory, registry=registry)

        # First response with tool call
        tool_call_response = {
            "message": {
                "content": "I'll save that note for you.",
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "take_note",
                        "arguments": '{"content": "Buy groceries"}'
                    }
                }]
            }
        }

        # Final response
        final_response = {
            "message": {
                "content": "I've saved your note: Buy groceries.",
                "tool_calls": []
            }
        }

        with patch.object(agent, '_call_ollama', side_effect=[
            (tool_call_response, None),
            (final_response, None)
        ]):
            result = agent.process("Remember to buy groceries")

            assert "response" in result
            # Verify note was saved
            notes = memory.get_notes()
            assert len(notes) == 1
            assert notes[0]["content"] == "Buy groceries"


class TestConfirmationFlow:
    """Tests for the confirmation flow in AgentLoop."""

    @pytest.fixture
    def mock_memory(self):
        """Create a mock memory store."""
        import tempfile
        from assistant.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test_agent.db"
            memory = MemoryStore(db_path=db_path)
            yield memory

    @pytest.fixture
    def mock_config(self):
        """Create a test config."""
        from assistant.config import Config
        return Config(model_name="qwen2.5:7b-instruct")

    @pytest.fixture
    def registry_with_confirm_tool(self):
        """Create a registry with open_app tool (confirm risk level)."""
        from assistant.tools.registry import ToolRegistry
        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()

        from assistant.tools.open_app import open_app_tool, TOOL_SCHEMA as open_app_schema
        registry.register("open_app", open_app_schema, open_app_tool, risk_level="confirm")

        return registry

    def test_is_confirmation_response_detects_yes(self, mock_config, mock_memory):
        """Test that 'yes' is detected as a positive confirmation response."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)

        # Set up pending confirmation
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        is_request, is_confirmed = agent._is_confirmation_response("yes")
        assert is_request is True
        assert is_confirmed is True

    def test_is_confirmation_response_detects_no(self, mock_config, mock_memory):
        """Test that 'no' is detected as a negative confirmation response."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)

        # Set up pending confirmation
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        is_request, is_confirmed = agent._is_confirmation_response("no")
        assert is_request is True
        assert is_confirmed is False

    def test_is_confirmation_response_rejects_without_pending(self, mock_config, mock_memory):
        """Test that confirmation detection returns False when no pending confirmations."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)
        # No pending confirmations

        is_request, is_confirmed = agent._is_confirmation_response("yes")
        assert is_request is False
        assert is_confirmed is False

    def test_confirmation_flow_yes_executes_tool(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test that saying 'yes' executes the pending tool with confirmation."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # Set up pending confirmation
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        # User says "yes"
        result = agent._handle_confirmation_response("yes")

        assert "response" in result
        # The tool may fail if notepad.exe doesn't exist, but confirmation should work
        assert result["done"] is True

    def test_confirmation_flow_no_cancels_tool(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test that saying 'no' cancels the pending tool execution."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # Set up pending confirmation
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        # User says "no"
        result = agent._handle_confirmation_response("no")

        assert "response" in result
        assert "cancelled" in result["response"].lower()
        assert result["done"] is True
        # Verify pending confirmation is cleared
        assert len(agent._pending_confirmations) == 0

    def test_process_handles_confirmation_response_first(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test that process() checks for confirmation response first."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # Set up pending confirmation
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        # User says "yes" - should handle confirmation, not call LLM
        result = agent.process("yes")

        # Should not have called the LLM, so response should be from confirmation handler
        assert "response" in result
        assert result["done"] is True
        # Pending confirmation should be cleared
        assert len(agent._pending_confirmations) == 0

    def test_confirmation_variations_accepted(self, mock_config, mock_memory):
        """Test various 'yes' responses are accepted."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory)

        agent._pending_confirmations["test"] = {"tool_name": "test", "arguments": {}}

        positive_responses = ["yes", "yep", "sure", "ok", "okay", "please", "go ahead", "proceed", "yes please"]

        for resp in positive_responses:
            is_request, is_confirmed = agent._is_confirmation_response(resp)
            assert is_request is True, f"'{resp}' should be a confirmation request"
            assert is_confirmed is True, f"'{resp}' should be confirmed"