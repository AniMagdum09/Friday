"""Time tool for getting current time and date."""

from datetime import datetime
from typing import Dict, Any

# Tool definition following OpenAI format
TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current time and date. Returns formatted time information.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
}

def get_time_tool(memory=None) -> Dict[str, Any]:
    """Execute the get_time tool.

    Returns current time, date, and system information.

    Args:
        memory: Unused, present for interface consistency

    Returns:
        Dictionary with operation result
    """
    now = datetime.now()
    return {
        "success": True,
        "time": now.strftime("%I:%M:%S %p"),
        "date": now.strftime("%A, %B %d, %Y"),
        "epoch": now.timestamp(),
        "timezone_offset": now.strftime("%z")
    }

# Export function name for registry
FUNCTION_NAME = "get_time"
RISK_LEVEL = "safe"

def get_time():
    """Public interface for the time tool."""
    result = get_time_tool()
    return {
        "content": f"The current time is {result['time']} on {result['date']}.",
        "tool_use_id": None
    }