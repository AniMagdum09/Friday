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