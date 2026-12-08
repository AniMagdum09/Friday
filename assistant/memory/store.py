"""SQLite-based memory store for conversation history and facts."""

import sqlite3
import json
from datetime import datetime
from typing import List, Optional, Dict, Any
from contextlib import contextmanager

from assistant.memory.context import ConversationContext


class MemoryStore:
    """Handles short-term conversation memory and long-term facts storage."""

    def __init__(self, db_path: str = "data/memory.db"):
        self.db_path = db_path
        self.context_turns: List[Dict[str, Any]] = []  # In-memory recent turns
        self.max_turns = 10  # Keep last 10 turns in memory
        self._init_db()

    def _init_db(self) -> None:
        """Initialize the SQLite database."""
        # Ensure directory exists
        import os
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    value TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS timers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    duration_seconds INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP DEFAULT NULL
                )
            """)

    @contextmanager
    def _get_connection(self):
        """Get a database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def add_conversation_turn(self, role: str, content: str) -> None:
        """Add a turn to the conversation context."""
        turn = {"role": role, "content": content}
        self.context_turns.append(turn)
        if len(self.context_turns) > self.max_turns:
            self.context_turns = self.context_turns[-self.max_turns:]

    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get the conversation history for LLM context."""
        return self.context_turns.copy()

    def clear_conversation_history(self) -> None:
        """Clear the conversation history."""
        self.context_turns = []

    def store_fact(self, key: str, value: str) -> bool:
        """Store a long-term fact."""
        with self._get_connection() as conn:
            conn.execute(
                """INSERT INTO facts (key, value)
                   VALUES (?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = ?, updated_at = CURRENT_TIMESTAMP""",
                (key, value, value)
            )
        return True

    def recall_fact(self, key: str) -> Optional[str]:
        """Recall a stored fact by key."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT value FROM facts WHERE key = ?", (key,))
            row = cursor.fetchone()
            return row["value"] if row else None

    def list_facts(self, pattern: str = "%") -> List[Dict[str, Any]]:
        """List all facts matching a pattern."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT key, value, created_at, updated_at FROM facts WHERE key LIKE ?",
                (pattern,)
            )
            return [dict(row) for row in cursor.fetchall()]

    def forget_fact(self, key: str) -> bool:
        """Remove a stored fact."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM facts WHERE key = ?", (key,))
        return cursor.rowcount > 0 if 'cursor' in dir() else True

    def add_note(self, content: str) -> int:
        """Add a note and return its ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO notes (content) VALUES (?)",
                (content,)
            )
            return cursor.lastrowid

    def get_notes(self) -> List[Dict[str, Any]]:
        """Get all notes."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT id, content, created_at FROM notes ORDER BY created_at DESC"
            )
            return [dict(row) for row in cursor.fetchall()]

    def delete_note(self, note_id: int) -> bool:
        """Delete a note by ID."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        return cursor.rowcount > 0 if 'cursor' in dir() else False

    def add_timer(self, label: str, duration_seconds: int) -> int:
        """Add a timer and return its ID."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO timers (label, duration_seconds) VALUES (?, ?)",
                (label, duration_seconds)
            )
            return cursor.lastrowid

    def get_active_timers(self) -> List[Dict[str, Any]]:
        """Get all active (non-completed) timers."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT id, label, duration_seconds, created_at FROM timers WHERE completed_at IS NULL"
            )
            return [dict(row) for row in cursor.fetchall()]

    def complete_timer(self, timer_id: int) -> bool:
        """Mark a timer as completed."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "UPDATE timers SET completed_at = CURRENT_TIMESTAMP WHERE id = ?",
                (timer_id,)
            )
        return cursor.rowcount > 0

    def get_conversation_context(self) -> ConversationContext:
        """Get or create the conversation context manager."""
        if not hasattr(self, '_conversation_context'):
            self._conversation_context = ConversationContext(self)
        return self._conversation_context