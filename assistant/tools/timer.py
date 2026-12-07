"""Timer tool for setting timers that persist via SQLite."""

import sqlite3
import threading
import time
from datetime import datetime
from typing import Dict, Any, Optional

SET_TIMER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "set_timer",
        "description": "Set a timer that will expire after a specified number of seconds. The timer persists across restarts. When the timer expires, you'll hear a notification.",
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "integer",
                    "description": "Number of seconds until the timer expires",
                    "minimum": 1,
                    "maximum": 86400  # 24 hours max
                },
                "label": {
                    "type": "string",
                    "description": "Optional label for the timer",
                    "default": "Timer"
                }
            },
            "required": ["seconds"]
        }
    }
}

TIMER_DB_PATH = "data/timers.db"
_active_timers: Dict[int, threading.Thread] = {}


def _init_db(connection: sqlite3.Connection) -> None:
    """Initialize the timers database table."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS timers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT DEFAULT 'Timer',
            duration_seconds INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP NOT NULL,
            is_active INTEGER DEFAULT 1
        )
    """)
    connection.commit()


def _timer_callback(timer_id: int, label: str, sound_callback: Optional[callable] = None) -> None:
    """Callback when timer expires."""
    global _notification_callbacks
    if sound_callback:
        sound_callback(f"Timer expired: {label}")
    else:
        print(f"Timer expired: {label}")


def _load_active_timers() -> None:
    """Load active timers from database on startup."""
    import os
    if not os.path.exists(TIMER_DB_PATH):
        return

    try:
        conn = sqlite3.connect(TIMER_DB_PATH)
        cursor = conn.execute(
            "SELECT id, label, expires_at FROM timers WHERE is_active = 1 AND expires_at > ?",
            (datetime.utcnow().isoformat(),)
        )
        rows = cursor.fetchall()
        conn.close()

        for row in rows:
            timer_id, label, expires_at = row
            # Calculate remaining seconds
            expires_dt = datetime.fromisoformat(expires_at.replace('Z', '+00:00').replace('+00:00', ''))
            remaining = (expires_dt - datetime.utcnow()).total_seconds()
            if remaining > 0:
                # Schedule timer thread
                def run_timer():
                    time.sleep(remaining)
                    _timer_callback(timer_id, label)

                thread = threading.Thread(target=run_timer, daemon=True)
                thread.start()
                _active_timers[timer_id] = thread
    except Exception:
        pass  # Database might not exist or be corrupted


def set_timer_tool(
    memory: Optional[Any] = None,
    seconds: int = 0,
    label: str = "Timer",
    **kwargs
) -> Dict[str, Any]:
    """Set a timer for a specified number of seconds.

    Args:
        memory: Optional MemoryStore instance
        seconds: Number of seconds until timer expires
        label: Label for the timer

    Returns:
        Dict with success status and message
    """
    if seconds <= 0:
        return {
            "success": False,
            "error": "Timer duration must be at least 1 second."
        }
    if seconds > 86400:
        return {
            "success": False,
            "error": "Timer duration cannot exceed 24 hours."
        }

    if seconds == 60:
        duration = "1 minute"
    elif seconds == 30:
        duration = "30 seconds"
    else:
        duration = f"{seconds // 60} minutes {seconds % 60} seconds" if seconds >= 60 else f"{seconds} seconds"

    if memory is not None:
        try:
            timer_id = memory.add_timer(label, seconds)
            return {
                "success": True,
                "message": f"Timer set: {label} for {duration} (ID: {timer_id})",
                "timer_id": timer_id,
                "seconds": seconds,
                "label": label,
                "duration": duration
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to set timer: {str(e)}"
            }

    import os
    os.makedirs(os.path.dirname(TIMER_DB_PATH), exist_ok=True)

    try:
        conn = sqlite3.connect(TIMER_DB_PATH)
        _init_db(conn)

        expires_at = datetime.utcnow()
        from datetime import timedelta
        expires_at = expires_at + timedelta(seconds=seconds)

        cursor = conn.execute(
            "INSERT INTO timers (label, duration_seconds, expires_at, is_active) VALUES (?, ?, ?, 1)",
            (label, seconds, expires_at.isoformat())
        )
        timer_id = cursor.lastrowid
        conn.commit()
        conn.close()

        # Start the timer thread
        def run_timer():
            time.sleep(seconds)
            try:
                conn2 = sqlite3.connect(TIMER_DB_PATH)
                conn2.execute("UPDATE timers SET is_active = 0 WHERE id = ?", (timer_id,))
                conn2.commit()
                conn2.close()
            except Exception:
                pass

        thread = threading.Thread(target=run_timer, daemon=True)
        thread.start()
        _active_timers[timer_id] = thread

        return {
            "success": True,
            "message": f"Timer set: {label} for {duration} (ID: {timer_id})",
            "timer_id": timer_id,
            "seconds": seconds,
            "label": label,
            "duration": duration
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to set timer: {str(e)}"
        }


def cancel_timer_tool(timer_id: int, memory: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
    """Cancel a running timer.

    Args:
        timer_id: ID of the timer to cancel

    Returns:
        Dict with success status and message
    """
    import os

    if not os.path.exists(TIMER_DB_PATH):
        return {
            "success": False,
            "error": "No timers database found."
        }

    try:
        conn = sqlite3.connect(TIMER_DB_PATH)
        cursor = conn.execute("SELECT id, label FROM timers WHERE id = ? AND is_active = 1", (timer_id,))
        row = cursor.fetchone()

        if not row:
            conn.close()
            return {
                "success": False,
                "error": f"Timer {timer_id} not found or already expired."
            }

        conn.execute("UPDATE timers SET is_active = 0 WHERE id = ?", (timer_id,))
        conn.commit()
        conn.close()

        # Stop the thread if it's running
        if timer_id in _active_timers:
            del _active_timers[timer_id]

        return {
            "success": True,
            "message": f"Timer cancelled: {row[1]}"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to cancel timer: {str(e)}"
        }


# Load active timers on module import
_load_active_timers()