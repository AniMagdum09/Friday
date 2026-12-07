"""Media control tool - play/pause/next/volume control.

Risk level: safe (uses system media keys, non-destructive)
"""

from typing import Dict, Any, Optional
from enum import Enum


TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "media_control",
        "description": "Control media playback: play/pause, next, previous, or volume adjustment.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["play", "pause", "play_pause", "next", "previous", "volume_up", "volume_down", "mute", "unmute"],
                    "description": "Media action to perform"
                },
                "value": {
                    "type": "integer",
                    "description": "Optional value for volume (0-100) or step size"
                }
            },
            "required": ["action"]
        }
    }
}

FUNCTION_NAME = "media_control"
RISK_LEVEL = "safe"


def send_media_key(key_code: str) -> bool:
    """Simulate a media key press on Windows."""
    try:
        import ctypes
        from ctypes import wintypes

        # Windows media key codes
        MEDIA_KEYS = {
            "media_play_pause": 0xB0,
            "media_next": 0xB3,
            "media_prev": 0xB1,
            "media_volume_up": 0xAF,
            "media_volume_down": 0xAE,
        }

        if key_code not in MEDIA_KEYS:
            return False

        # Use Windows API to simulate media key
        user32 = ctypes.windll.user32
        vk_code = MEDIA_KEYS[key_code]

        # WM_KEYDOWN
        user32.keybd_event(vk_code, 0, 0, 0)
        # WM_KEYUP
        user32.keybd_event(vk_code, 0, 0x0002)

        return True
    except Exception:
        return False


def send_media_key_linux(action: str) -> bool:
    """Simulate media key press on Linux using playerctl or xdotool."""
    import subprocess

    try:
        # Try playerctl first (works with Spotify, VLC, etc.)
        result = subprocess.run(["playerctl", "-p", "spotify", action], capture_output=True, timeout=2)
        if result.returncode == 0:
            return True
    except Exception:
        pass

    try:
        # Fallback to xdotool with media keys
        KEY_MAP = {
            "play": " XF86AudioPlay",
            "pause": "XF86AudioPause",
            "next": "XF86AudioNext",
            "previous": "XF86AudioPrev",
            "volume_up": "XF86AudioRaiseVolume",
            "volume_down": "XF86AudioLowerVolume",
            "mute": "XF86AudioMute",
        }

        if action in KEY_MAP:
            result = subprocess.run(["xdotool", "key", KEY_MAP[action]], capture_output=True, timeout=2)
            return result.returncode == 0
        return False
    except Exception:
        return False


def send_media_key_macos(action: str) -> bool:
    """Simulate media key press on macOS using AppleScript."""
    import subprocess

    try:
        APPLESCRIPT = {
            "play": 'tell application "System Events" to key code 49 using {command down}',
            "pause": 'tell application "System Events" to key code 49 using {command down}',
            "next": 'tell application "System Events" to key code 125 using {command down}',
            "previous": 'tell application "System Events" to key code 126 using {command down}',
        }

        if action in APPLESCRIPT:
            subprocess.run(["osascript", "-e", APPLESCRIPT[action]], timeout=2, capture_output=True)
            return True
        return False
    except Exception:
        return False


def set_system_volume(volume: int) -> bool:
    """Set system volume (0-100)."""
    import subprocess

    try:
        import platform
        system = platform.system()

        if system == "Windows":
            # Windows volume via nircmd or PowerShell
            # Using PowerShell to set volume
            subprocess.run(
                ["powershell", "-Command", f"(Get-Volume -DriveLetter C).SetVolume{clamp(volume, 0, 100)}"],
                timeout=2
            )
            return True
        elif system == "Darwin":  # macOS
            subprocess.run(
                ["osascript", "-e", f"set volume output volume {clamp(volume, 0, 100)}"],
                timeout=2
            )
            return True
        else:  # Linux
            subprocess.run(["amixer", "set", "Master", f"{clamp(volume, 0, 100)}%"], timeout=2)
            return True
    except Exception:
        return False


def clamp(value: int, min_val: int, max_val: int) -> int:
    """Clamp value between min and max."""
    return max(min_val, min(value, max_val))


def media_control_tool(
    memory: Optional[Any] = None,
    action: str = "play",
    value: Optional[int] = None
) -> Dict[str, Any]:
    """Execute the media_control tool.

    Args:
        memory: Unused, present for interface consistency
        action: Media action to perform
        value: Optional value (for volume level)

    Returns:
        Dictionary with operation result
    """
    import platform
    system = platform.system()

    try:
        if system == "Windows":
            success = _handle_windows(action, value)
        elif system == "Darwin":
            success = _handle_macos(action, value)
        else:
            success = _handle_linux(action, value)

        if success:
            return {"success": True, "message": f"Media action '{action}' sent successfully"}
        else:
            return {"success": False, "error": f"Could not execute media action '{action}' on {system}"}

    except Exception as e:
        return {"success": False, "error": f"Error executing media action: {str(e)}"}


def _handle_windows(action: str, value: Optional[int]) -> bool:
    """Handle media control on Windows."""
    ACTION_MAP = {
        "play": "media_play_pause",
        "pause": "media_play_pause",
        "play_pause": "media_play_pause",
        "next": "media_next",
        "previous": "media_prev",
    }

    if action in ACTION_MAP:
        return send_media_key(ACTION_MAP[action])
    elif action in ["volume_up", "volume_down"]:
        # Use nircmd or PowerShell
        try:
            import subprocess
            if action == "volume_up":
                subprocess.run(["nircmd", "setvolume", "10000", "2000"], timeout=2, capture_output=True)
            else:
                subprocess.run(["nircmd", "setvolume", "9000", "2000"], timeout=2, capture_output=True)
            return True
        except Exception:
            # Fallback to keyboard volume keys
            return send_media_key("media_volume_up" if action == "volume_up" else "media_volume_down")
    elif action in ["mute", "unmute"]:
        return send_media_key("media_volume_mute" if action == "mute" else "media_volume_mute")

    return False


def _handle_macos(action: str, value: Optional[int]) -> bool:
    """Handle media control on macOS."""
    return send_media_key_macos(action)


def _handle_linux(action: str, value: Optional[int]) -> bool:
    """Handle media control on Linux."""
    return send_media_key_linux(action)


def media_control_speak(action: str, value: Optional[int] = None) -> str:
    """Public interface returning spoken response."""
    result = media_control_tool(action=action, value=value)
    if result["success"]:
        action_names = {
            "play": "playing",
            "pause": "paused",
            "next": "skipped to next",
            "previous": "went back",
            "volume_up": "volume up",
            "volume_down": "volume down",
            "mute": "muted",
            "unmute": "unmuted"
        }
        description = action_names.get(action, action)
        return f"Media is now {description}."
    else:
        return f"I couldn't {action} the media: {result['error']}"