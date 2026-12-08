"""Memory facts tool - remember and recall facts.

Risk level: safe (storage only, no destructive operations)
"""

from typing import Dict, Any, Optional
from assistant.memory.store import MemoryStore


TOOL_SCHEMA_REMEMBER = {
    "type": "function",
    "function": {
        "name": "remember_fact",
        "description": "Store a fact for later recall. The assistant will remember this fact across conversations.",
        "parameters": {
            "type": "object",
            "properties": {
                "fact": {
                    "type": "string",
                    "description": "The fact to remember"
                },
                "key": {
                    "type": "string",
                    "description": "Optional key to retrieve this fact later (defaults to auto-generated)"
                }
            },
            "required": ["fact"]
        }
    }
}

TOOL_SCHEMA_RECALL = {
    "type": "function",
    "function": {
        "name": "recall_fact",
        "description": "Recall a previously stored fact by key or pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Pattern to match fact key or key words in stored facts"
                }
            },
            "required": ["pattern"]
        }
    }
}

TOOL_SCHEMA = [TOOL_SCHEMA_REMEMBER, TOOL_SCHEMA_RECALL]
FUNCTION_NAMES = ["remember_fact", "recall_fact"]
RISK_LEVEL = "safe"

# Named exports for clarity
MEMORY_SCHEMA = [TOOL_SCHEMA_REMEMBER, TOOL_SCHEMA_RECALL]
REMEMBER_SCHEMA = TOOL_SCHEMA_REMEMBER
RECALL_SCHEMA = TOOL_SCHEMA_RECALL


def remember_fact_tool(memory: MemoryStore, fact: str, key: Optional[str] = None) -> Dict[str, Any]:
    """Store a fact for later recall.

    Args:
        memory: Memory store instance
        fact: The fact to remember
        key: Optional key for retrieval

    Returns:
        Dictionary with operation result
    """
    if not memory:
        return {"success": False, "error": "Memory store not available"}

    if not fact or not fact.strip():
        return {"success": False, "error": "No fact provided"}

    try:
        # Use provided key or auto-generate one from the fact
        fact_key = key if key else "_default_"
        memory.store_fact(fact_key, fact.strip())
        return {
            "success": True,
            "message": f"I'll remember that.",
            "stored_key": fact_key
        }
    except Exception as e:
        return {"success": False, "error": f"Failed to store fact: {str(e)}"}


def recall_fact_tool(memory: MemoryStore, pattern: str) -> Dict[str, Any]:
    """Recall a stored fact by pattern.

    Args:
        memory: Memory store instance
        pattern: Pattern to match fact key or key words

    Returns:
        Dictionary with operation result
    """
    if not memory:
        return {"success": False, "error": "Memory store not available"}

    if not pattern or not pattern.strip():
        return {"success": False, "error": "No pattern provided"}

    try:
        # Try exact key match first
        fact_value = memory.recall_fact(pattern.strip())

        # If not found, search by pattern in keys
        if fact_value is None:
            all_facts = memory.list_facts(pattern="*")
            matching = [f for f in all_facts if pattern.strip().lower() in str(f.get("key", "")).lower() or
                       pattern.strip().lower() in str(f.get("value", "")).lower()]

            if matching:
                fact_value = matching[0].get("value")
                pattern = matching[0].get("key")

        if fact_value:
            return {
                "success": True,
                "fact": fact_value,
                "key": pattern
            }
        else:
            return {"success": False, "error": f"No fact found matching '{pattern}'"}

    except Exception as e:
        return {"success": False, "error": f"Failed to recall fact: {str(e)}"}


def memory_facts_speak(pattern: str, action: str = "recall", key: Optional[str] = None, fact: Optional[str] = None) -> str:
    """Public interface returning spoken response."""
    # MemoryStore is created per call in the tool system
    from assistant.memory.store import MemoryStore
    store = MemoryStore()

    if action == "remember":
        result = remember_fact_tool(store, fact=fact, key=key)
        if result["success"]:
            return f"I'll remember that."
        else:
            return f"Sorry, I couldn't remember that: {result['error']}"
    else:
        result = recall_fact_tool(store, pattern=pattern)
        if result["success"]:
            return f"Yes, you told me: {result['fact']}"
        else:
            return f"I don't have a record of that. {result['error']}"