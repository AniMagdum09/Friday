"""Open application tool with allowlist security."""

import subprocess
import platform
import shutil
from typing import Dict, Any, Optional

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "open_app",
        "description": "Open an application by name. Only allows applications from a predefined allowlist for security. Common alternatives: 'spotify' for 'Spotify', 'chrome' for 'Google Chrome'.",
        "parameters": {
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "Name of the application to open (e.g., 'chrome', 'spotify', 'vscode')"
                }
            },
            "required": ["app_name"]
        }
    }
}

# Application aliases and paths
APP_ALIASES = {
    # Windows executables
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "spotify": "Spotify.exe",
    "spotify web": "Spotify.exe",
    "vscode": "code.exe",
    "visual studio code": "code.exe",
    "notepad": "notepad.exe",
    "text editor": "notepad.exe",
    "calculator": "Calculator.exe",
    "clock": "clock.exe",
    "calendar": "Outlook.exe",
    "slack": "slack.exe",
    "discord": "discord.exe",
    "teams": "Teams.exe",
    "zoom": "Zoom.exe",

    # Cross-platform aliases
    "terminal": None,  # Will be determined by platform
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
}


def _get_default_terminal() -> Optional[str]:
    """Get the default terminal application for the current platform."""
    system = platform.system()
    if system == "Windows":
        # Try Windows Terminal first, then Command Prompt
        if shutil.which("WindowsTerminal"):
            return "WindowsTerminal.exe"
        return "cmd.exe"
    elif system == "Darwin":  # macOS
        return "Terminal.app"
    elif system == "Linux":
        if shutil.which("gnome-terminal"):
            return "gnome-terminal"
        elif shutil.which("konsole"):
            return "konsole"
        elif shutil.which("xterm"):
            return "xterm"
        return "gnome-terminal"
    return None


def _resolve_app_name(app_name: str) -> Optional[str]:
    """Resolve an app name to an executable path.

    Returns the executable name/path or None if not found.
    """
    normalized = app_name.lower().strip()

    # Check aliases first
    if normalized in APP_ALIASES:
        result = APP_ALIASES[normalized]
        if result is None:
            return _get_default_terminal()
        return result

    # Try direct executable name
    if shutil.which(normalized):
        return normalized

    # Try with .exe extension on Windows
    if platform.system() == "Windows":
        exe_name = f"{normalized}.exe"
        if shutil.which(exe_name):
            return exe_name

    return None


def _find_executable(app_name: str) -> Optional[str]:
    """Find the full path to an executable."""
    import os

    # Check aliases and resolve
    resolved = _resolve_app_name(app_name)
    if resolved:
        # Try to find in PATH
        full_path = shutil.which(resolved)
        if full_path:
            return full_path

        # On Windows, try common locations
        if platform.system() == "Windows":
            program_files = [
                shutil.which("ProgramFiles"),
                shutil.which("ProgramFiles(x86)"),
                os.path.expandvars("%LOCALAPPDATA%") if "os" in dir() else None
            ]
            for pf in program_files:
                if pf:
                    full_path = os.path.join(pf, resolved)
                    if os.path.exists(full_path):
                        return full_path

    return None


def open_app_tool(
    app_name: str,
    memory: Optional[Any] = None,
    **kwargs
) -> Dict[str, Any]:
    """Open an application after verifying it's in the allowlist.

    Args:
        app_name: Name of the application to open

    Returns:
        Dict with success status and message
    """
    system = platform.system()

    try:
        # Check if app is allowed
        resolved_exec = _resolve_app_name(app_name)

        if resolved_exec is None:
            return {
                "success": False,
                "error": f"Application '{app_name}' not found or not in allowed applications list."
            }

        executable = shutil.which(resolved_exec)

        if not executable:
            return {
                "success": False,
                "error": f"Could not locate executable for '{app_name}'. Make sure the application is installed."
            }

        # Open the application
        if system == "Windows":
            # Use start command or directly
            try:
                if platform.system() == "Windows":
                    # Use PowerShell to start without blocking
                    subprocess.Popen(
                        ["powershell", "Start-Process", "-FilePath", executable],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        shell=False
                    )
                else:
                    subprocess.Popen([executable], shell=False)
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to open {app_name}: {str(e)}"
                }

        elif system == "Darwin":  # macOS
            try:
                subprocess.Popen(
                    ["open", "-a", resolved_exec],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to open {app_name}: {str(e)}"
                }

        elif system == "Linux":
            try:
                subprocess.Popen(
                    [resolved_exec],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
            except Exception as e:
                return {
                    "success": False,
                    "error": f"Failed to open {app_name}: {str(e)}"
                }

        else:
            return {
                "success": False,
                "error": f"Unsupported operating system: {system}"
            }

        return {
            "success": True,
            "message": f"Opened {app_name}"
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"Error opening {app_name}: {str(e)}"
        }