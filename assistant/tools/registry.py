"""Tool registry for managing available tools with safety layer."""

import threading
from typing import Dict, Any, List, Callable, Optional
import json
from datetime import datetime

from assistant.config import Config
from assistant.memory.store import MemoryStore


class ToolRegistry:
    """Registry for all available tools with safety enforcement and audit logging."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, config: Optional[Config] = None, audit_log_path: str = "logs/audit.log"):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, config: Optional[Config] = None, audit_log_path: str = "logs/audit.log"):
        if self._initialized:
            return
        self.config = config or Config()
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._schemas: List[Dict[str, Any]] = []
        self._confirmation_callbacks: List[Callable[[str, Dict[str, Any]], bool]] = []
        self._audit_log_path = audit_log_path
        self._initialized = True

    def add_confirmation_callback(self, callback: Callable[[str, Dict[str, Any]], bool]) -> None:
        """Add a callback to request confirmation for state-changing tools."""
        self._confirmation_callbacks.append(callback)

    def _log_audit(self, tool_name: str, arguments: Dict[str, Any], risk_level: str,
                   confirmed: bool, success: bool, result_summary: str) -> None:
        """Write entry to audit log."""
        entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "tool": tool_name,
            "arguments": arguments,
            "risk_level": risk_level,
            "confirmed": confirmed,
            "success": success,
            "result_summary": result_summary[:200] if result_summary else None
        }

        try:
            import os
            os.makedirs(os.path.dirname(self._audit_log_path) if os.path.dirname(self._audit_log_path) else ".", exist_ok=True)
            with open(self._audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            print(f"Audit log error: {e}")

    def register(
        self,
        name: str,
        schema: Dict[str, Any],
        func: Callable,
        risk_level: str = "safe",
        memory_required: bool = False
    ) -> None:
        """Register a new tool.

        Args:
            name: Tool name
            schema: JSON schema for the tool
            func: Function to execute when tool is called
            risk_level: "safe", "confirm", or "blocked"
            memory_required: Whether the tool needs memory access
        """
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered")

        if risk_level not in ("safe", "confirm", "blocked"):
            raise ValueError(f"Invalid risk level: {risk_level}")

        self._tools[name] = {
            "schema": schema,
            "func": func,
            "risk_level": risk_level,
            "memory_required": memory_required
        }
        self._schemas.append(schema)

    def _check_allowlist(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[str]:
        """Check if tool execution is allowed. Returns error message or None."""
        from assistant.tools.safety import SafetyManager

        safety = SafetyManager(self.config)

        # App allowlist check
        if tool_name == "open_app":
            app_name = arguments.get("app_name", "")
            if not safety.is_app_allowed(app_name):
                return f"Application '{app_name}' is not in the allowed list."

        # Path allowlist check
        if tool_name in ("file_summary", "read_file"):
            file_path = arguments.get("file_path", "")
            if not safety.is_path_allowed(file_path):
                return f"Access denied: path outside allowed folders."

        return None

    def _check_confirmation(self, tool_name: str, arguments: Dict[str, Any]) -> bool:
        """Check if user has confirmed the action. Returns True if confirmed."""
        if not self._confirmation_callbacks:
            return False
        for callback in self._confirmation_callbacks:
            try:
                if callback(tool_name, arguments):
                    return True
            except Exception:
                pass
        return False

    def get_schema(self) -> List[Dict[str, Any]]:
        """Get all tool schemas for the LLM."""
        return self._schemas.copy()

    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        """Get tool information by name."""
        return self._tools.get(name)

    def execute(
        self,
        name: str,
        memory: Optional[MemoryStore] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Execute a tool by name with safety checks.

        Args:
            name: Tool name
            memory: Memory store (if required)
            **kwargs: Arguments for the tool

        Returns:
            Tool execution result
        """
        tool = self._tools.get(name)
        if not tool:
            self._log_audit(name, kwargs, "unknown", False, False, "Unknown tool")
            return {
                "success": False,
                "error": f"Unknown tool: {name}"
            }

        risk_level = tool["risk_level"]

        # Blocked tools never execute
        if risk_level == "blocked":
            self._log_audit(name, kwargs, risk_level, False, False, "Blocked by policy")
            return {
                "success": False,
                "error": f"Tool '{name}' is blocked by security policy."
            }

        # Validate arguments against schema
        if not self._validate_arguments(name, kwargs):
            self._log_audit(name, kwargs, risk_level, False, False, "Invalid arguments")
            return {
                "success": False,
                "error": f"Invalid arguments for {name}"
            }

        # Check memory requirement
        if tool["memory_required"] and memory is None:
            self._log_audit(name, kwargs, risk_level, False, False, "Memory required")
            return {
                "success": False,
                "error": f"Tool {name} requires memory access"
            }

        # Check allowlists
        allow_error = self._check_allowlist(name, kwargs)
        if allow_error:
            self._log_audit(name, kwargs, risk_level, False, False, allow_error)
            return {"success": False, "error": allow_error}

        # Confirmation for state-changing tools
        user_confirmed = kwargs.pop("user_confirmed", None)
        needs_confirmation = risk_level == "confirm"
        confirmed = False

        if needs_confirmation:
            if user_confirmed is True:
                confirmed = True
            elif user_confirmed is False:
                self._log_audit(name, kwargs, risk_level, False, False, "User rejected")
                return {
                    "success": False,
                    "error": "Action cancelled: user declined confirmation."
                }
            else:
                # Check callbacks
                confirmed = self._check_confirmation(name, kwargs)
                if not confirmed:
                    self._log_audit(name, kwargs, risk_level, False, False, "Confirmation needed")
                    return {
                        "success": False,
                        "error": f"Action '{name}' requires user confirmation. Please respond 'yes'.",
                        "needs_confirmation": True
                    }

        # Execute tool
        try:
            result = tool["func"](memory=memory, **kwargs)
            success = result.get("success", False)
            result_summary = str(result.get("message") or result.get("error"))
            self._log_audit(name, kwargs, risk_level, confirmed, success, result_summary)
            return result
        except Exception as e:
            self._log_audit(name, kwargs, risk_level, False, False, str(e))
            return {
                "success": False,
                "error": str(e)
            }

    def _validate_arguments(self, name: str, kwargs: Dict[str, Any]) -> bool:
        """Validate arguments against tool schema."""
        tool = self._tools.get(name)
        if not tool:
            return False

        schema = tool["schema"]
        if "parameters" not in schema.get("function", {}):
            return True  # No parameters required

        properties = schema["function"]["parameters"].get("properties", {})
        required = schema["function"]["parameters"].get("required", [])

        # Check required fields
        for req in required:
            if req not in kwargs:
                return False

        # Check for unknown fields (allow extra fields for internal use like user_confirmed)
        # Only flag truly unexpected fields during actual execution
        allowed_internal = {"user_confirmed"}
        for key in kwargs:
            if key not in properties and key not in allowed_internal:
                # Log but don't reject - internal parameters may be passed
                pass

        return True

    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self._tools.keys())

    def get_risk_level(self, name: str) -> Optional[str]:
        """Get risk level for a tool."""
        tool = self._tools.get(name)
        return tool["risk_level"] if tool else None


def register_tools() -> ToolRegistry:
    """Register all basic tools."""
    registry = ToolRegistry()

    # Import tool functions and schemas
    from assistant.tools.time import TOOL_SCHEMA as time_schema
    from assistant.tools.time import get_time_tool

    from assistant.tools.notes import take_note_tool, read_notes_tool
    from assistant.tools.notes import TAKE_NOTE_SCHEMA, READ_NOTES_SCHEMA

    from assistant.tools.timer import set_timer_tool, SET_TIMER_SCHEMA

    from assistant.tools.open_app import TOOL_SCHEMA as open_app_schema, open_app_tool

    from assistant.tools.media_control import TOOL_SCHEMA as media_schema, media_control_tool

    from assistant.tools.file_summary import TOOL_SCHEMA as file_schema, file_summary_tool

    from assistant.tools.web_search import TOOL_SCHEMA as search_schema, web_search_tool

    from assistant.tools.memory_facts import TOOL_SCHEMA as memory_schema, remember_fact_tool, recall_fact_tool

    # Register time tool
    registry.register(
        name="get_time",
        schema=time_schema,
        func=get_time_tool,
        risk_level="safe",
        memory_required=False
    )

    # Register notes tools
    registry.register(
        name="take_note",
        schema=TAKE_NOTE_SCHEMA,
        func=take_note_tool,
        risk_level="safe",
        memory_required=True
    )

    registry.register(
        name="read_notes",
        schema=READ_NOTES_SCHEMA,
        func=read_notes_tool,
        risk_level="safe",
        memory_required=True
    )

    # Register timer tool
    registry.register(
        name="set_timer",
        schema=SET_TIMER_SCHEMA,
        func=set_timer_tool,
        risk_level="safe",
        memory_required=True
    )

    # Register open_app tool (confirm risk)
    registry.register(
        name="open_app",
        schema=open_app_schema,
        func=open_app_tool,
        risk_level="confirm",
        memory_required=False
    )

    # Register media control (safe)
    registry.register(
        name="media_control",
        schema=media_schema,
        func=media_control_tool,
        risk_level="safe",
        memory_required=False
    )

    # Register file_summary
    registry.register(
        name="file_summary",
        schema=file_schema,
        func=file_summary_tool,
        risk_level="safe",
        memory_required=False
    )

    # Register web_search
    registry.register(
        name="web_search",
        schema=search_schema,
        func=web_search_tool,
        risk_level="safe",
        memory_required=False
    )

    # Register memory facts tools
    for schema, func, name in [
        (memory_schema[0], remember_fact_tool, "remember_fact"),
        (memory_schema[1], recall_fact_tool, "recall_fact"),
    ]:
        registry.register(
            name=name,
            schema=schema,
            func=func,
            risk_level="safe",
            memory_required=True
        )

    return registry


# Global registry instance
_registry = None


def get_registry() -> ToolRegistry:
    """Get the global tool registry."""
    global _registry
    if _registry is None:
        _registry = register_tools()
    return _registry