"""Time tool for getting current time, date, and system stats.

Extension of Milestone 1 time tool to include CPU, RAM, battery stats.
Risk level: safe (read-only system information).
"""

from datetime import datetime
from typing import Dict, Any, Optional

# Tool definition following OpenAI format
TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current time, date, and system stats (CPU, RAM, battery).",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
}

def get_system_stats() -> Dict[str, Any]:
    """Get system resource usage statistics."""
    stats = {
        "cpu_percent": None,
        "ram_percent": None,
        "battery": None,
        "boot_time": None
    }

    try:
        import psutil

        stats["cpu_percent"] = psutil.cpu_percent(interval=0.1)
        stats["ram_percent"] = psutil.virtual_memory().percent

        battery = psutil.sensors_battery()
        if battery:
            stats["battery"] = {
                "percent": battery.percent,
                "charging": battery.power_plugged
            }

        stats["boot_time"] = psutil.boot_time()
    except ImportError:
        # psutil not available - that's okay
        pass
    except Exception as e:
        print(f"Warning: Could not get system stats: {e}")

    return stats

def get_time_tool(memory: Optional[Any] = None) -> Dict[str, Any]:
    """Execute the get_time tool.

    Returns current time, date, and system information.

    Args:
        memory: Unused, present for interface consistency

    Returns:
        Dictionary with operation result
    """
    now = datetime.now()
    stats = get_system_stats()

    return {
        "success": True,
        "time": now.strftime("%I:%M:%S %p"),
        "date": now.strftime("%A, %B %d, %Y"),
        "epoch": now.timestamp(),
        "timezone_offset": now.strftime("%z"),
        "system_stats": {
            "cpu_percent": stats["cpu_percent"],
            "ram_percent": stats["ram_percent"],
            "battery": stats["battery"]
        }
    }

# Export function name for registry
FUNCTION_NAME = "get_time"
RISK_LEVEL = "safe"

def get_time() -> Dict[str, Any]:
    """Public interface for the time tool."""
    result = get_time_tool()
    content_parts = [f"The current time is {result['time']} on {result['date']}."]

    if result.get("system_stats"):
        ss = result["system_stats"]
        if ss.get("cpu_percent") is not None:
            content_parts.append(f"CPU is at {ss['cpu_percent']:.0f}%.")
        if ss.get("ram_percent") is not None:
            content_parts.append(f"RAM is at {ss['ram_percent']:.0f}%.")
        if ss.get("battery"):
            b = ss["battery"]
            charging_str = "charging" if b["charging"] else "discharging"
            content_parts.append(f"Battery is at {b['percent']}% ({charging_str}).")

    return {
        "content": " ".join(content_parts),
        "tool_use_id": None
    }