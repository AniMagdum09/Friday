"""Agent loop for Ollama tool calling."""

import json
import re
import requests
from typing import Dict, Any, List, Optional, Tuple
from assistant.config import Config
from assistant.memory.store import MemoryStore
from assistant.tools.registry import ToolRegistry
from assistant.audio.asr_normalizer import normalize_app, normalize_text


class AgentLoop:
    """Agent loop that interacts with Ollama for tool calling."""

    BASE_SYSTEM_PROMPT = """You are a helpful personal assistant. You can use tools to help users.

Available tools:
{tools_section}

When a user asks you to do something:
1. If it's a simple query you can answer directly, do so
2. If it requires a tool, call the appropriate tool
3. Always provide a clear, helpful response

Note: Transcribed text may contain errors. Handle common ASR errors (e.g., "sitting" for "setting") gracefully. Use the open_app tool with any reasonable name for the requested application.

Be concise but thorough. If unsure, ask for clarification or say you can't do that.

IMPORTANT: Some tools require confirmation before execution (like open_app). If a tool needs confirmation, ask the user "Are you sure you want to open X?" and wait for their response.
"""

    def __init__(
        self,
        config: Optional[Config] = None,
        memory: Optional[MemoryStore] = None,
        registry: Optional[ToolRegistry] = None
    ):
        self.config = config or Config()
        self.memory = memory or MemoryStore(self.config.db_path)
        self.registry = registry or ToolRegistry()
        self._conversation_history: List[Dict[str, Any]] = []
        self._pending_confirmations: Dict[str, Dict[str, Any]] = {}  # Store pending tool calls needing confirmation

    def _build_system_prompt(self) -> str:
        """Build the system prompt with available tools descriptions."""
        tools_descriptions = []
        for name, schema in [(s["function"]["name"], s) for s in self.registry.get_schema()]:
            desc = schema.get("description", "No description")
            tools_descriptions.append(f"- {name}: {desc}")

        tools_section = "\n".join(tools_descriptions) if tools_descriptions else "No tools available"
        return self.BASE_SYSTEM_PROMPT.format(tools_section=tools_section)

    def _build_messages(self, user_input: str) -> List[Dict[str, str]]:
        """Build the message list for the LLM."""
        system_prompt = self._build_system_prompt()
        messages = [{"role": "system", "content": system_prompt}]

        # Add conversation history
        for turn in self.memory.get_conversation_history():
            messages.append({
                "role": turn["role"],
                "content": turn["content"]
            })

        # Add current user input
        messages.append({"role": "user", "content": user_input})

        return messages

    def _call_ollama(
        self,
        messages: List[Dict[str, str]]
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Call Ollama API and return response.

        Returns:
            Tuple of (response_dict, error_message)
        """
        url = f"{self.config.ollama_base_url}/api/chat"

        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "tools": self.registry.get_schema(),
            "think": False,
            "stream": False,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature
        }

        try:
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            return response.json(), None
        except requests.exceptions.RequestException as e:
            return None, f"Ollama API error: {str(e)}"

    def _process_tool_call(
        self,
        tool_call: Dict[str, Any],
        available_confirmations: set
    ) -> Dict[str, Any]:
        """Process a tool call from the model."""
        tool_name = tool_call.get("function", {}).get("name")
        tool_args = tool_call.get("function", {}).get("arguments", {})

        # Handle string arguments that are JSON
        if isinstance(tool_args, str):
            try:
                tool_args = json.loads(tool_args)
            except json.JSONDecodeError:
                return {
                    "role": "tool",
                    "content": f"Error: Could not parse arguments for {tool_name}",
                    "tool_use_id": None
                }

        risk_level = self.registry.get_risk_level(tool_name)

        # Blocked tools never execute
        if risk_level == "blocked":
            return {
                "role": "tool",
                "content": f"Tool {tool_name} is blocked for safety reasons.",
                "tool_use_id": None
            }

        # Execute the tool through the registry (which handles confirm flow)
        result = self.registry.execute(tool_name, memory=self.memory, **tool_args)

        # Handle confirmation needed
        if result.get("success") is False and result.get("needs_confirmation"):
            # Store pending confirmation for this tool call
            confirmation_key = f"{tool_name}_{tool_call.get('id', 'unknown')}"
            self._pending_confirmations[confirmation_key] = {
                "tool_name": tool_name,
                "arguments": tool_args,
                "tool_call_id": tool_call.get("id")
            }
            # Return a proper tool result that the LLM can understand
            return {
                "role": "tool",
                "tool_name": tool_name,
                "content": json.dumps({
                    "error": result.get("error", "Confirmation required"),
                    "needs_confirmation": True
                }),
                "tool_use_id": tool_call.get("id"),
                "arguments": tool_args,
                "requires_confirmation": True
            }

        # Format result for the LLM
        # Tool returns {success: True, ...data...} or {success: False, error: "..."}
        if result.get("success"):
            # Format for LLM - provide clean data representation
            # Remove the 'success' key and any internal keys
            tool_data = {k: v for k, v in result.items() if k != "success" and not k.startswith("_")}
            content = json.dumps(tool_data)
        else:
            content = json.dumps({"error": result.get("error", "Unknown error")})

        return {
            "role": "tool",
            "tool_name": tool_name,
            "content": content,
            "tool_use_id": tool_call.get("id"),
            "arguments": tool_args
        }

    def process(self, user_input: str) -> Dict[str, Any]:
        """Process user input and return a response.

        Args:
            user_input: The user's message (transcribed by ASR)

        Returns:
            Dictionary with response content and metadata
        """
        # Store original user turn in memory (for audit/logging)
        self.memory.add_conversation_turn("user", user_input)

        # Apply ASR normalization to the user input before sending to LLM
        # This helps correct common transcription errors like "sitting" -> "setting"
        normalized_input = normalize_text(user_input)

        # Check if we're responding to a pending confirmation request
        is_confirm_request, is_confirmed = self._is_confirmation_response(user_input)
        if is_confirm_request and self._pending_confirmations:
            return self._handle_confirmation_response(user_input)

        # Build messages and call Ollama with normalized input
        messages = self._build_messages(normalized_input)
        response, error = self._call_ollama(messages)

        if error:
            self.memory.add_conversation_turn("assistant", f"Error: {error}")
            return {
                "response": f"I'm sorry, but I encountered an error: {error}",
                "done": True
            }

        # Process the response - Ollama returns directly in "message" field
        message = response.get("message", {})
        assistant_message = message.get("content", "")
        tool_calls = message.get("tool_calls", [])

        # If no tool calls, just return the response
        if not tool_calls:
            self.memory.add_conversation_turn("assistant", assistant_message)
            return {"response": assistant_message, "done": True}

        # Process tool calls
        tool_results = []
        for tool_call in tool_calls:
            result = self._process_tool_call(tool_call, set())
            tool_results.append(result)

        # Build follow-up messages with tool results
        follow_up_messages = messages + [{"role": "assistant", "content": assistant_message, "tool_calls": tool_calls}]

        for tr in tool_results:
            if "tool_name" in tr:
                follow_up_messages.append({
                    "role": "tool",
                    "tool_name": tr["tool_name"],
                    "content": tr["content"]
                })
            else:
                follow_up_messages.append(tr)

        # Call Ollama again with tool results
        follow_up_response, error = self._call_ollama(follow_up_messages)

        if error:
            self.memory.add_conversation_turn("assistant", f"Error: {error}")
            return {
                "response": f"Error: {error}",
                "tool_results": tool_results,
                "done": True
            }

        final_response = follow_up_response.get("message", {}).get("content", "")

        # Check if any tool result requires confirmation
        for tr in tool_results:
            if isinstance(tr, dict) and tr.get("requires_confirmation"):
                tool_name = tr.get("tool_name", "unknown")
                self.memory.add_conversation_turn("assistant", f"I need confirmation to open {tool_name}. Do you want me to proceed?")
                return {
                    "response": f"I need confirmation to open that application. Do you want me to proceed?",
                    "tool_results": tool_results,
                    "done": True
                }

        self.memory.add_conversation_turn("assistant", final_response)

        return {
            "response": final_response,
            "tool_results": tool_results,
            "done": True
        }

    def clear_history(self) -> None:
        """Clear conversation history."""
        self.memory.clear_conversation_history()

    def get_history(self) -> List[Dict[str, Any]]:
        """Get conversation history."""
        return self.memory.get_conversation_history()

    def _is_confirmation_response(self, text: str) -> Tuple[bool, bool]:
        """Check if text is a confirmation response.

        Returns:
            Tuple of (is_confirmation_request, is_confirmed)
            - is_confirmation_request: True if the user is responding to a confirmation prompt
            - is_confirmed: True if user said "yes", False if "no"
        """
        if not self._pending_confirmations:
            return False, False

        text_lower = text.lower().strip()

        # Check for positive confirmation
        positive_responses = ["yes", "yep", "sure", "ok", "okay", "please", "please do it", "go ahead", "proceed"]
        # Check for negative refusal
        negative_responses = ["no", "nope", "cancel", "stop", "don't", "dont"]

        for resp in positive_responses:
            if text_lower == resp or text_lower.startswith(resp):
                return True, True

        for resp in negative_responses:
            if text_lower == resp or text_lower.startswith(resp):
                return True, False

        return False, False

    def _handle_confirmation_response(self, user_input: str) -> Dict[str, Any]:
        """Handle a user's confirmation response to a pending tool call.

        Args:
            user_input: The user's response (should be "yes" or "no")

        Returns:
            Dictionary with response content
        """
        is_request, is_confirmed = self._is_confirmation_response(user_input)

        if not is_request:
            return {"response": "I'm not sure what you're confirming. Let me help you with something else.", "done": True}

        if not self._pending_confirmations:
            return {"response": "There's nothing pending confirmation.", "done": True}

        # Get the pending confirmation
        pending_key = list(self._pending_confirmations.keys())[0] if self._pending_confirmations else None
        if not pending_key:
            return {"response": "There's nothing pending confirmation.", "done": True}

        pending = self._pending_confirmations.pop(pending_key)
        tool_name = pending.get("tool_name", "")
        tool_args = pending.get("arguments", {})

        if is_confirmed:
            # Re-execute the tool with user_confirmed=True
            result = self.registry.execute(tool_name, memory=self.memory, user_confirmed=True, **tool_args)

            if result.get("success"):
                response = result.get("message", "Done.")
            else:
                response = result.get("error", "I couldn't complete that action.")

            return {"response": response, "done": True}
        else:
            return {"response": "I've cancelled that action.", "done": True}


# Convenience function
def run_agent(user_input: str, model_name: str = None) -> Dict[str, Any]:
    """Run a single agent cycle with user input.

    Args:
        user_input: User's message
        model_name: Ollama model to use (default: from config or environment)

    Returns:
        Response dictionary
    """
    if model_name is None:
        config = Config()
    else:
        config = Config(model_name=model_name)
    agent = AgentLoop(config=config)
    return agent.process(user_input)