"""Notes tool for taking and reading notes via SQLite."""

import sqlite3
from datetime import datetime
from typing import Dict, Any, Optional

TAKE_NOTE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "take_note",
        "description": "Save a note to SQLite database. Use this to store information like meeting details, ideas, or reminders.",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The text content of the note to save"
                },
                "title": {
                    "type": "string",
                    "description": "Optional title for the note",
                    "default": "Untitled"
                }
            },
            "required": ["content"]
        }
    }
}

READ_NOTES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_notes",
        "description": "Read all saved notes from the SQLite database. Returns notes in reverse chronological order.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
}

NOTES_DB_PATH = "data/notes.db"


def _init_db(connection: sqlite3.Connection) -> None:
    """Initialize the notes database table."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT DEFAULT 'Untitled',
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    connection.commit()


def take_note_tool(
    memory: Optional[Any] = None,
    content: str = "",
    title: str = "Untitled",
    **kwargs
) -> Dict[str, Any]:
    """Take a note and save it to memory store or SQLite.

    Args:
        memory: Optional MemoryStore instance
        content: The note content
        title: Optional note title

    Returns:
        Dict with success status and message
    """
    if memory is not None:
        try:
            note_id = memory.add_note(content)
            return {
                "success": True,
                "content": content,
                "note_id": note_id,
                "message": f"Note saved: \"{title}\" (ID: {note_id})"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to save note: {str(e)}"
            }

    import os
    os.makedirs(os.path.dirname(NOTES_DB_PATH), exist_ok=True)

    try:
        conn = sqlite3.connect(NOTES_DB_PATH)
        _init_db(conn)

        cursor = conn.execute(
            "INSERT INTO notes (title, content, created_at) VALUES (?, ?, ?)",
            (title, content, datetime.utcnow().isoformat())
        )
        conn.commit()
        note_id = cursor.lastrowid
        conn.close()

        return {
            "success": True,
            "content": content,
            "note_id": note_id,
            "message": f"Note saved: \"{title}\" (ID: {note_id})"
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to save note: {str(e)}"
        }


def read_notes_tool(memory: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
    """Read all notes from memory store or SQLite.

    Returns:
        Dict with success status and notes list
    """
    if memory is not None:
        try:
            notes = memory.get_notes()
            if not notes:
                return {
                    "success": True,
                    "message": "No notes found in the database.",
                    "notes": []
                }

            notes_text = "\n".join(
                f"- [{n['id']}] {n.get('title', 'Untitled')}: {n['content']}"
                for n in notes
            )

            return {
                "success": True,
                "message": f"Found {len(notes)} note(s):\n{notes_text}",
                "notes": notes
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to read notes: {str(e)}"
            }

    import os

    if not os.path.exists(NOTES_DB_PATH):
        return {
            "success": True,
            "message": "No notes found. The notes database is empty.",
            "notes": []
        }

    try:
        conn = sqlite3.connect(NOTES_DB_PATH)
        cursor = conn.execute(
            "SELECT id, title, content, created_at FROM notes ORDER BY created_at DESC"
        )
        rows = cursor.fetchall()
        conn.close()

        notes = [
            {
                "id": row[0],
                "title": row[1],
                "content": row[2],
                "created_at": row[3]
            }
            for row in rows
        ]

        if not notes:
            return {
                "success": True,
                "message": "No notes found in the database.",
                "notes": []
            }

        notes_text = "\n".join(
            f"- [{n['id']}] {n['title']}: {n['content']}"
            for n in notes
        )

        return {
            "success": True,
            "message": f"Found {len(notes)} note(s):\n{notes_text}",
            "notes": notes
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to read notes: {str(e)}"
        }