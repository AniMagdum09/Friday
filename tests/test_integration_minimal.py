"""Minimal integration tests that work without a live Ollama server."""

import pytest
from unittest.mock import patch, MagicMock


class TestAgentLoopOffline:
    """Offline tests for agent loop without live model."""

    @pytest.fixture
    def mock_memory(self):
        """Create a memory store for testing."""
        import tempfile
        from assistant.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test_offline.db"
            memory = MemoryStore(db_path=db_path)
            yield memory

    @pytest.fixture
    def mock_config(self):
        """Create a test config."""
        from assistant.config import Config
        return Config(model_name="phi3:mini")

    def test_tool_executes_directly(self, mock_config, mock_memory):
        """Test that tools execute correctly when called."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.time import get_time_tool, TOOL_SCHEMA as time_schema

        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("get_time", time_schema, get_time_tool)

        # Execute tool directly
        result = registry.execute("get_time", memory=mock_memory)

        # get_time_tool returns the raw result (time, date, etc.)
        assert "time" in result
        assert "date" in result

    def test_notes_workflow(self, mock_config, mock_memory):
        """Test the full notes workflow."""
        from assistant.tools.notes import take_note_tool, read_notes_tool
        from assistant.tools.notes import TAKE_NOTE_SCHEMA, READ_NOTES_SCHEMA
        from assistant.tools.registry import ToolRegistry

        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("take_note", TAKE_NOTE_SCHEMA, take_note_tool)
        registry.register("read_notes", READ_NOTES_SCHEMA, read_notes_tool)

        # Take note
        result1 = registry.execute("take_note", memory=mock_memory, content="Test note")
        assert result1["success"] is True

        # Read notes
        result2 = registry.execute("read_notes", memory=mock_memory)
        assert result2["success"] is True
        assert len(result2["notes"]) == 1
        assert result2["notes"][0]["content"] == "Test note"


class TestMemoryPersistence:
    """Test that memory persists correctly."""

    def test_fact_persistence(self):
        """Test that facts persist across instances."""
        import tempfile
        import os
        from assistant.memory.store import MemoryStore

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "persistence.db")

            # First instance
            store1 = MemoryStore(db_path=db_path)
            store1.store_fact("test_fact", "saved_value")

            # Second instance (simulating restart)
            store2 = MemoryStore(db_path=db_path)
            value = store2.recall_fact("test_fact")

            assert value == "saved_value"

    def test_note_persistence(self):
        """Test that notes persist across instances."""
        import tempfile
        import os
        from assistant.memory.store import MemoryStore

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "notes.db")

            # First instance
            store1 = MemoryStore(db_path=db_path)
            store1.add_note("Persistent note content")

            # Second instance
            store2 = MemoryStore(db_path=db_path)
            notes = store2.get_notes()

            assert len(notes) == 1
            assert notes[0]["content"] == "Persistent note content"


class TestConfirmationWorkflow:
    """Test the confirmation workflow end-to-end."""

    @pytest.fixture
    def mock_memory(self):
        """Create a memory store for testing."""
        import tempfile
        from assistant.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test_confirm.db"
            memory = MemoryStore(db_path=db_path)
            yield memory

    @pytest.fixture
    def mock_config(self):
        """Create a test config."""
        from assistant.config import Config
        return Config(model_name="phi3:mini")

    @pytest.fixture
    def registry_with_confirm_tool(self):
        """Create a registry with open_app tool (confirm risk level)."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.open_app import open_app_tool, TOOL_SCHEMA as open_app_schema
        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()

        # Register open_app with confirm risk level
        registry.register("open_app", open_app_schema, open_app_tool, risk_level="confirm")

        return registry

    def test_confirm_tool_needs_confirmation(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test that confirm-level tool needs confirmation before execution."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # Call the tool directly via registry - should need confirmation
        result = registry_with_confirm_tool.execute("open_app", app_name="notepad.exe")

        # Should indicate confirmation is needed
        assert result.get("needs_confirmation") is True
        assert result.get("success") is False

    def test_confirm_tool_user_says_yes(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test that user can confirm and tool executes."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # Set up pending confirmation manually
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        # User says "yes" to confirm
        result = agent.process("yes")

        assert "response" in result
        # After confirmation, tool should execute (may succeed or fail based on allowlist)
        assert len(agent._pending_confirmations) == 0

    def test_confirm_tool_user_says_no(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test that user can decline confirmation."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # Set up pending confirmation manually
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        # User says "no"
        result = agent.process("no")

        assert "response" in result
        assert "cancelled" in result["response"].lower()
        # Pending confirmation should be cleared
        assert len(agent._pending_confirmations) == 0

    def test_is_confirmation_response(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test the confirmation response detection."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # Add a pending confirmation
        agent._pending_confirmations["open_app_test"] = {
            "tool_name": "open_app",
            "arguments": {"app_name": "notepad.exe"},
            "tool_call_id": "test_id"
        }

        # Test positive responses
        for positive in ["yes", "yep", "sure", "ok", "okay", "please", "go ahead", "proceed"]:
            is_request, is_confirmed = agent._is_confirmation_response(positive)
            assert is_request is True, f"'{positive}' should be a confirmation request"
            assert is_confirmed is True, f"'{positive}' should be confirmed"

        # Test negative responses
        for negative in ["no", "nope", "cancel", "stop", "don't", "dont"]:
            is_request, is_confirmed = agent._is_confirmation_response(negative)
            assert is_request is True, f"'{negative}' should be a confirmation request"
            assert is_confirmed is False, f"'{negative}' should not be confirmed"

        # Test non-confirmation responses
        is_request, is_confirmed = agent._is_confirmation_response("maybe")
        assert is_request is False
        assert is_confirmed is False

    def test_no_pending_confirmation(self, mock_config, mock_memory, registry_with_confirm_tool):
        """Test handling when there's no pending confirmation."""
        from assistant.llm.agent_loop import AgentLoop

        agent = AgentLoop(config=mock_config, memory=mock_memory, registry=registry_with_confirm_tool)

        # No pending confirmation
        assert len(agent._pending_confirmations) == 0

        # User says "yes" with no pending confirmation - should return message about nothing pending
        is_request, is_confirmed = agent._is_confirmation_response("yes")
        assert is_request is False  # No pending, so no confirmation request
        assert is_confirmed is False


class TestSafeTools:
    """Test that safe tools execute without confirmation."""

    @pytest.fixture
    def mock_memory(self):
        """Create a memory store for testing."""
        import tempfile
        from assistant.memory.store import MemoryStore
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = f"{tmpdir}/test_safe.db"
            memory = MemoryStore(db_path=db_path)
            yield memory

    @pytest.fixture
    def mock_config(self):
        """Create a test config."""
        from assistant.config import Config
        return Config(model_name="phi3:mini")

    def test_time_tool_is_safe(self, mock_config, mock_memory):
        """Test that time tool executes without confirmation."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.time import get_time_tool, TOOL_SCHEMA as time_schema

        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("get_time", time_schema, get_time_tool)

        result = registry.execute("get_time", memory=mock_memory)

        assert result["success"] is True
        assert "time" in result
        assert "date" in result

    def test_timer_tool_is_safe(self, mock_config, mock_memory):
        """Test that timer tool executes without confirmation."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.timer import set_timer_tool, SET_TIMER_SCHEMA

        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("set_timer", SET_TIMER_SCHEMA, set_timer_tool)

        result = registry.execute("set_timer", memory=mock_memory, seconds=5, label="test")

        assert result["success"] is True
        assert "timer" in result.get("message", "").lower()


class TestAllowlist:
    """Test allowlist enforcement."""

    @pytest.fixture
    def mock_config(self):
        """Create a test config with allowlist."""
        from assistant.config import Config
        config = Config(model_name="phi3:mini")
        # Set up allowlist for testing
        config.app_allowlist = ["notepad.exe", "calc.exe"]
        return config

    def test_allowed_app_executes(self, mock_config):
        """Test that allowed apps execute."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.open_app import open_app_tool, TOOL_SCHEMA as open_app_schema

        registry = ToolRegistry(config=mock_config)
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("open_app", open_app_schema, open_app_tool, risk_level="confirm")

        result = registry.execute("open_app", app_name="notepad.exe")

        # Should succeed (or fail with confirmation needed, not allowlist error)
        assert "notepad.exe is not in the allowed list" not in result.get("error", "")

    def test_blocked_app_rejected(self, mock_config):
        """Test that blocked apps are rejected."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.open_app import open_app_tool, TOOL_SCHEMA as open_app_schema

        registry = ToolRegistry(config=mock_config)
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("open_app", open_app_schema, open_app_tool, risk_level="confirm")

        result = registry.execute("open_app", app_name="malicious.exe")

        assert result["success"] is False
        assert "not in the allowed list" in result.get("error", "")