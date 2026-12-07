"""Tool registry for managing available tools."""

from typing import Dict, Any, List, Callable, Optional
import threading
import time


class ToolRegistry:
    """Registry for all available tools."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._schemas: List[Dict[str, Any]] = []
        self._initialized = True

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

        self._tools[name] = {
            "schema": schema,
            "func": func,
            "risk_level": risk_level,
            "memory_required": memory_required
        }
        self._schemas.append(schema)

    def get_schema(self) -> List[Dict[str, Any]]:
        """Get all tool schemas for the LLM."""
        return self._schemas.copy()

    def get_tool(self, name: str) -> Optional[Dict[str, Any]]:
        """Get tool information by name."""
        return self._tools.get(name)

    def execute(self, name: str, memory=None, **kwargs) -> Dict[str, Any]:
        """Execute a tool by name.

        Args:
            name: Tool name
            memory: Memory store (if required)
            **kwargs: Arguments for the tool

        Returns:
            Tool execution result
        """
        tool = self._tools.get(name)
        if not tool:
            return {
                "success": False,
                "error": f"Unknown tool: {name}"
            }

        # Validate arguments against schema
        if not self._validate_arguments(name, kwargs):
            return {
                "success": False,
                "error": f"Invalid arguments for {name}"
            }

        # Check memory requirement
        if tool["memory_required"] and memory is None:
            return {
                "success": False,
                "error": f"Tool {name} requires memory access"
            }

        try:
            result = tool["func"](memory=memory, **kwargs)
            return result
        except Exception as e:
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

        # Check for unknown fields
        for key in kwargs:
            if key not in properties:
                return False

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

    # Import tool functions
    from assistant.tools.time import get_time_tool, TOOL_SCHEMA as time_schema
    from assistant.tools.notes import take_note_tool, read_notes_tool
    from assistant.tools.notes import TAKE_NOTE_SCHEMA, READ_NOTES_SCHEMA
    from assistant.tools.timer import set_timer_tool, SET_TIMER_SCHEMA

    # Register tools
    registry.register(
        name="get_time",
        schema=time_schema,
        func=get_time_tool,
        risk_level="safe",
        memory_required=False
    )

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

    registry.register(
        name="set_timer",
        schema=SET_TIMER_SCHEMA,
        func=set_timer_tool,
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