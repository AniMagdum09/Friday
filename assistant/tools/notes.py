"""Notes tool for taking and reading notes."""

from typing import Dict, Any, Optional

# Tool schemas
TAKE_NOTE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "take_note",
        "description": "Save a note for later retrieval. Use this to remember important information.",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The text content of the note to save"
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
        "description": "Read all notes you have saved. Shows content and when each note was created.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
}

def take_note_tool(memory, content: str) -> Dict[str, Any]:
    """Execute the take_note tool.

    Args:
        memory: MemoryStore instance
        content: The note content to save

    Returns:
        Dictionary with operation result
    """
    if not memory:
        return {"success": False, "error": "No memory store available"}

    note_id = memory.add_note(content)
    return {
        "success": True,
        "note_id": note_id,
        "content": content
    }

def read_notes_tool(memory) -> Dict[str, Any]:
    """Execute the read_notes tool.

    Args:
        memory: MemoryStore instance

    Returns:
        Dictionary with notes list
    """
    if not memory:
        return {"success": False, "error": "No memory store available", "notes": []}

    notes = memory.get_notes()
    return {
        "success": True,
        "notes": notes
    }

# Export function names for registry
TAKE_NOTE_FUNCTION_NAME = "take_note"
READ_NOTES_FUNCTION_NAME = "read_notes"
RISK_LEVEL = "safe"

def take_note(content: str, memory=None):
    """Public interface for the take_note tool."""
    result = take_note_tool(memory, content)
    if result["success"]:
        return {
            "content": f"Note saved: {result['content']}",
            "tool_use_id": None
        }
    else:
        return {
            "content": f"Failed to save note: {result['error']}",
            "tool_use_id": None
        }

def read_notes(memory=None):
    """Public interface for the read_notes tool."""
    result = read_notes_tool(memory)
    if result["success"]:
        if result["notes"]:
            notes_text = [];
            for note in result["notes"]:
                notes_text.append(f"- {note['content']} (created: {note['created_at']})")
            return {
                "content": "Your notes:\n" + "\n".join(notes_text),
                "tool_use_id": None
            }
        else:
            return {
                "content": "You have no notes saved yet.",
                "tool_use_id": None
            }
    else:
        return {
            "content": f"Failed to read notes: {result['error']}",
            "tool_use_id": None
        }