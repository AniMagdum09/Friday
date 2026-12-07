"""Timer tool for setting timers."""

import asyncio
from typing import Dict, Any

# Tool schema
SET_TIMER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "set_timer",
        "description": "Set a timer for a specified duration. When the timer completes, it will notify you.",
        "parameters": {
            "type": "object",
            "properties": {
                "duration_seconds": {
                    "type": "integer",
                    "description": "Duration of the timer in seconds",
                    "minimum": 1,
                    "maximum": 86400  # Max 24 hours
                },
                "label": {
                    "type": "string",
                    "description": "A label or description for the timer",
                    "default": "Timer"
                }
            },
            "required": ["duration_seconds"]
        }
    }
}

async def set_timer_async(duration_seconds: int, label: str = "Timer") -> Dict[str, Any]:
    """Execute the set_timer tool asynchronously.

    Args:
        duration_seconds: Duration of the timer in seconds
        label: Label for the timer

    Returns:
        Dictionary with operation result
    """
    if not 1 <= duration_seconds <= 86400:
        return {
            "success": False,
            "error": "Timer duration must be between 1 and 86400 seconds"
        }

    async def complete_timer():
        await asyncio.sleep(duration_seconds)
        return {"timer_label": label, "completed": True}

    return {
        "success": True,
        "duration_seconds": duration_seconds,
        "label": label,
        "completed": False  # Will be updated when timer completes
    }

def set_timer_tool(memory, duration_seconds: int, label: str = "Timer") -> Dict[str, Any]:
    """Synchronous wrapper for the timer tool.

    Stores timer in memory for persistence and returns confirmation.

    Args:
        memory: MemoryStore instance
        duration_seconds: Duration in seconds
        label: Timer label

    Returns:
        Dictionary with operation result
    """
    # Validate duration
    if not 1 <= duration_seconds <= 86400:
        return {
            "success": False,
            "error": "Timer duration must be between 1 and 86400 seconds"
        }

    if memory:
        timer_id = memory.add_timer(label, duration_seconds)
    else:
        timer_id = None

    minutes = duration_seconds // 60
    seconds = duration_seconds % 60

    duration_str = ""
    if minutes > 0:
        duration_str = f"{minutes} minute{'s' if minutes > 1 else ''}"
        if seconds > 0:
            duration_str += f" and {seconds} second{'s' if seconds > 1 else ''}"
    else:
        duration_str = f"{seconds} second{'s' if seconds != 1 else ''}"

    return {
        "success": True,
        "timer_id": timer_id,
        "duration": duration_str,
        "label": label
    }

# Export function name for registry
FUNCTION_NAME = "set_timer"
RISK_LEVEL = "safe"

def set_timer(duration_seconds: int, label: str = "Timer", memory=None):
    """Public interface for the set_timer tool."""
    result = set_timer_tool(memory, duration_seconds, label)
    if result["success"]:
        return {
            "content": f"Timer '{result['label']}' set for {result['duration']} from now.",
            "tool_use_id": None
        }
    else:
        return {
            "content": f"Failed to set timer: {result['error']}",
            "tool_use_id": None
        }