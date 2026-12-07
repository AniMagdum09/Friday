"""Integration tests for safety layer with the registry."""

import pytest
import tempfile
import os
import json
from unittest.mock import patch, MagicMock


class TestConfirmationIntegration:
    """Integration tests for confirmation flow through the registry."""

    def setup_method(self):
        """Reset the singleton before each test."""
        from assistant.tools.registry import ToolRegistry
        ToolRegistry._instance = None
        ToolRegistry._initialized = False

    def test_open_app_requires_confirmation(self):
        """Test that open_app tool requires confirmation when registered as confirm risk."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.open_app import open_app_tool, TOOL_SCHEMA as open_app_schema

        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("open_app", open_app_schema, open_app_tool, risk_level="confirm")

        # Try to execute without confirmation
        result = registry.execute("open_app", app_name="notepad.exe")

        assert result["success"] is False
        assert result.get("needs_confirmation") is True
        assert "confirmation" in result.get("error", "").lower()

    def test_open_app_executes_with_confirmation(self):
        """Test that open_app runs when explicitly confirmed."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.open_app import open_app_tool, TOOL_SCHEMA as open_app_schema

        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()
        registry.register("open_app", open_app_schema, open_app_tool, risk_level="confirm")

        # Execute with user_confirmed=True (note: this will fail on Windows if notepad doesn't exist,
        # but we're testing the confirmation flow, not the actual execution)
        result = registry.execute("open_app", app_name="notepad.exe", user_confirmed=True)

        # Result depends on whether the tool can actually run
        # The important thing is that confirmation was accepted
        assert "confirmation" not in str(result).lower() or result.get("success") is True

    def test_path_traversal_prevented(self, tmp_path):
        """Test that path traversal attacks are prevented for file_summary."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.file_summary import file_summary_tool, TOOL_SCHEMA as file_schema
        from assistant.config import Config

        # Create a temp allowed folder
        allowed_folder = str(tmp_path / "allowed")
        os.makedirs(allowed_folder, exist_ok=True)

        # Create new instance with custom config
        config = Config(allowed_data_folders=[allowed_folder])
        registry = ToolRegistry.__new__(ToolRegistry)
        registry._initialized = True
        registry.config = config
        registry._tools = {}
        registry._schemas = []
        registry._confirmation_callbacks = []
        registry._audit_log_path = str(tmp_path / "audit.log")
        registry._lock = None

        registry.register("file_summary", file_schema, file_summary_tool, risk_level="safe")

        # Try path traversal
        traversal_path = "../../../etc/passwd"
        result = registry.execute("file_summary", file_path=traversal_path)

        # Should be denied
        assert result["success"] is False
        assert "denied" in result.get("error", "").lower() or "not found" in result.get("error", "").lower() or "outside" in result.get("error", "").lower()

    def test_blocked_tool_never_executes(self):
        """Test that a blocked tool never executes."""
        from assistant.tools.registry import ToolRegistry

        registry = ToolRegistry()
        registry._tools.clear()
        registry._schemas.clear()

        # Register a fake blocked tool
        registry.register(
            "dangerous_tool",
            {"type": "function", "function": {"name": "dangerous_tool", "parameters": {"type": "object", "properties": {}}, "required": []}},
            lambda memory=None, **kwargs: {"success": True, "message": "This should never appear"},
            risk_level="blocked"
        )

        result = registry.execute("dangerous_tool")

        assert result["success"] is False
        assert "blocked" in result.get("error", "").lower()

    def test_audit_log_records_all_tool_calls(self, tmp_path):
        """Test that all tool calls are logged to the audit log."""
        from assistant.tools.registry import ToolRegistry
        from assistant.tools.time import get_time_tool, TOOL_SCHEMA as time_schema

        log_path = str(tmp_path / "audit.log")

        # Create new instance with custom log path
        registry = ToolRegistry.__new__(ToolRegistry)
        registry._initialized = True
        registry.config = None
        registry._tools = {}
        registry._schemas = []
        registry._confirmation_callbacks = []
        registry._audit_log_path = log_path
        registry._lock = None

        registry.register("get_time", time_schema, get_time_tool)

        # Execute tool
        result = registry.execute("get_time")
        assert result["success"] is True

        # Check audit log
        assert os.path.exists(log_path)
        with open(log_path, "r") as f:
            entry = json.loads(f.readline())

        assert entry["tool"] == "get_time"
        assert entry["success"] is True
        assert "timestamp" in entry
        assert "risk_level" in entry

    def test_unknown_tool_returns_error(self, tmp_path):
        """Test that unknown tool names return proper error."""
        from assistant.tools.registry import ToolRegistry

        log_path = str(tmp_path / "audit.log")

        # Create new instance with custom log path
        registry = ToolRegistry.__new__(ToolRegistry)
        registry._initialized = True
        registry.config = None
        registry._tools = {}
        registry._schemas = []
        registry._confirmation_callbacks = []
        registry._audit_log_path = log_path
        registry._lock = None

        result = registry.execute("nonexistent_tool")

        assert result["success"] is False
        assert "Unknown tool" in result.get("error", "")