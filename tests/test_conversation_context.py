"""Tests for conversation context management for follow-up understanding."""

import pytest
import time
from datetime import datetime
from assistant.memory.context import ConversationContext, IntentContext, ActiveToolContext
from assistant.memory.store import MemoryStore


class TestConversationContext:
    """Tests for the ConversationContext class."""

    def setup_method(self):
        """Set up a fresh MemoryStore and ConversationContext for each test."""
        self.memory = MemoryStore(":memory:")
        self.context = ConversationContext(self.memory)

    def test_track_timer_action(self):
        """Test tracking a timer action for follow-up."""
        self.context.track_timer_action(timer_id=1, label="lunch", duration_seconds=1800)

        timer_ctx = self.context.get_recent_timer()
        assert timer_ctx is not None
        assert timer_ctx.tool_name == "set_timer"
        assert timer_ctx.last_args["label"] == "lunch"
        assert timer_ctx.last_args["duration_seconds"] == 1800

    def test_track_note_action(self):
        """Test tracking a note action for follow-up."""
        self.context.track_note_action(note_id=1, content="Meeting at 3pm")

        intent = self.context.get_recent_intent("note")
        assert intent is not None
        assert intent.intent_type == "note"
        assert intent.entities["note_id"] == 1

    def test_track_app_action(self):
        """Test tracking an app action for follow-up."""
        self.context.track_app_action("spotify")

        intent = self.context.get_recent_intent("app")
        assert intent is not None
        assert intent.intent_type == "app"
        assert intent.entities["app_name"] == "spotify"

    def test_resolve_timer_reference_it(self):
        """Test resolving 'it' reference to timer."""
        self.context.track_timer_action(timer_id=1, label="lunch", duration_seconds=1800)

        resolved = self.context.resolve_timer_reference("it")
        assert resolved == 1

        resolved = self.context.resolve_timer_reference("that")
        assert resolved == 1

    def test_resolve_timer_reference_label(self):
        """Test resolving timer by label."""
        self.context.track_timer_action(timer_id=1, label="lunch break", duration_seconds=1800)

        resolved = self.context.resolve_timer_reference("lunch")
        assert resolved == 1

    def test_resolve_timer_reference_no_context(self):
        """Test resolution returns None when no context exists."""
        resolved = self.context.resolve_timer_reference("it")
        assert resolved is None

    def test_get_context_summary_no_context(self):
        """Test getting summary when no context exists."""
        summary = self.context.get_context_summary()
        assert "No recent context" in summary

    def test_get_context_summary_with_timer(self):
        """Test getting summary with timer context."""
        self.context.track_timer_action(timer_id=1, label="meeting", duration_seconds=900)
        summary = self.context.get_context_summary()
        assert "meeting" in summary.lower() or "last timer" in summary.lower()


class TestIntentContext:
    """Tests for the IntentContext dataclass."""

    def test_is_recent_true(self):
        """Test that recent context is considered fresh."""
        ctx = IntentContext(intent_type="timer", entities={})
        assert ctx.is_recent(300) is True

    def test_is_recent_false(self):
        """Test that old context is considered stale."""
        from datetime import timedelta
        ctx = IntentContext(
            intent_type="timer",
            entities={},
            timestamp=datetime.utcnow() - timedelta(seconds=400)  # 400 seconds ago
        )
        assert ctx.is_recent(300) is False


class TestActiveToolContext:
    """Tests for the ActiveToolContext dataclass."""

    def test_is_active_true(self):
        """Test that recent context is considered active."""
        ctx = ActiveToolContext(
            tool_name="set_timer",
            last_args={},
            last_result={}
        )
        assert ctx.is_active(300) is True

    def test_is_active_false(self):
        """Test that old context is considered inactive."""
        ctx = ActiveToolContext(
            tool_name="set_timer",
            last_args={},
            last_result={},
            last_timestamp=datetime.utcfromtimestamp(0)  # Epoch
        )
        assert ctx.is_active(1) is False  # 1 second is not enough


class TestContextIntegration:
    """Integration tests for context with MemoryStore."""

    def setup_method(self):
        """Set up fresh store for each test."""
        self.store = MemoryStore(":memory:")
        self.context = self.store.get_conversation_context()

    def test_timer_persistence_through_memory_store(self):
        """Test that context persists through the MemoryStore interface."""
        # Track an action
        self.context.track_timer_action(timer_id=5, label="work", duration_seconds=3600)

        # Get context through the store
        new_context = self.store.get_conversation_context()
        timer = new_context.get_recent_timer()

        assert timer is not None
        assert timer.last_args["timer_id"] == 5

    def test_cleaning_expired_contexts(self):
        """Test that expired contexts are cleaned up."""
        from datetime import datetime, timedelta

        # Add an expired context manually
        self.context._intent_contexts.append(IntentContext(
            intent_type="old_action",
            entities={"data": "old"},
            timestamp=datetime.utcnow() - timedelta(seconds=400)  # Expired
        ))

        # Clean up
        cleared = self.context.clear_expired()
        assert cleared == 1  # One context was cleared

        # Verify it's gone
        intent = self.context.get_recent_intent("old_action")
        assert intent is None