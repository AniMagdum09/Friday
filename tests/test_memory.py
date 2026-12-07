"""Tests for the memory store module."""

import os
import tempfile
import pytest
from assistant.memory.store import MemoryStore


class TestMemoryStore:
    """Tests for MemoryStore class."""

    @pytest.fixture
    def temp_db(self):
        """Create a temporary database for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_memory.db")
            yield db_path

    @pytest.fixture
    def memory(self, temp_db):
        """Create a MemoryStore instance with a temporary database."""
        return MemoryStore(db_path=temp_db)

    def test_init_creates_tables(self, memory):
        """Test that initialization creates all required tables."""
        # Should not raise any exceptions
        memory.store_fact("test_key", "test_value")
        facts = memory.list_facts()
        assert len(facts) == 1

    def test_conversation_turns(self, memory):
        """Test conversation history management."""
        memory.add_conversation_turn("user", "Hello")
        memory.add_conversation_turn("assistant", "Hi there!")

        history = memory.get_conversation_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "Hello"
        assert history[1]["role"] == "assistant"
        assert history[1]["content"] == "Hi there!"

    def test_history_truncation(self, memory):
        """Test that history is truncated to max_turns."""
        memory.max_turns = 5
        for i in range(10):
            memory.add_conversation_turn("user", f"Message {i}")

        history = memory.get_conversation_history()
        assert len(history) == 5
        # Should have the last 5 messages
        assert history[0]["content"] == "Message 5"

    def test_store_and_recall_fact(self, memory):
        """Test storing and recalling facts."""
        memory.store_fact("favorite_color", "blue")
        memory.store_fact("city", "New York")

        assert memory.recall_fact("favorite_color") == "blue"
        assert memory.recall_fact("city") == "New York"
        assert memory.recall_fact("nonexistent") is None

    def test_update_fact(self, memory):
        """Test updating an existing fact."""
        memory.store_fact("key", "old_value")
        memory.store_fact("key", "new_value")

        assert memory.recall_fact("key") == "new_value"

    def test_forget_fact(self, memory):
        """Test removing a fact."""
        memory.store_fact("temp_key", "temp_value")
        assert memory.recall_fact("temp_key") == "temp_value"

        memory.forget_fact("temp_key")
        assert memory.recall_fact("temp_key") is None

    def test_list_facts_pattern(self, memory):
        """Test listing facts with a pattern."""
        memory.store_fact("exam_date", "2024-01-15")
        memory.store_fact("exam_subject", "Calculus")
        memory.store_fact("other_info", "something")

        pattern_results = memory.list_facts("exam%")
        assert len(pattern_results) == 2

        keys = {f["key"] for f in pattern_results}
        assert "exam_date" in keys
        assert "exam_subject" in keys
        assert "other_info" not in keys

    def test_notes_crud(self, memory):
        """Test notes create, read operations."""
        # Add notes
        note_id1 = memory.add_note("First note")
        note_id2 = memory.add_note("Second note")

        # Read notes
        notes = memory.get_notes()
        assert len(notes) == 2

        # Verify content
        contents = [n["content"] for n in notes]
        assert "First note" in contents
        assert "Second note" in contents

        # Delete note
        memory.delete_note(note_id1)
        notes = memory.get_notes()
        assert len(notes) == 1

    def test_timers_crud(self, memory):
        """Test timers create, read, complete operations."""
        # Add timers
        timer_id1 = memory.add_timer("Break", 300)
        timer_id2 = memory.add_timer("Meeting", 3600)

        # Get active timers
        active = memory.get_active_timers()
        assert len(active) == 2

        # Complete one timer
        memory.complete_timer(timer_id1)
        active = memory.get_active_timers()
        assert len(active) == 1
        assert active[0]["label"] == "Meeting"

    def test_clear_conversation_history(self, memory):
        """Test clearing conversation history."""
        memory.add_conversation_turn("user", "Hello")
        memory.add_conversation_turn("assistant", "Hi!")

        memory.clear_conversation_history()
        assert len(memory.get_conversation_history()) == 0


class TestMemoryStoreThreadSafety:
    """Tests for memory store thread safety."""

    def test_concurrent_access(self, temp_db=None):
        """Test that memory store handles concurrent access."""
        import threading
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            memory = MemoryStore(db_path=db_path)

            def add_fact(i):
                memory.store_fact(f"key_{i}", f"value_{i}")

            threads = [threading.Thread(target=add_fact, args=(i,)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            # All facts should be stored
            for i in range(10):
                assert memory.recall_fact(f"key_{i}") == f"value_{i}"