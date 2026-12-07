#!/usr/bin/env python3
"""Command-line interface for testing Milestone 1 (text-only core)."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from assistant.config import Config
from assistant.memory.store import MemoryStore
from assistant.llm.agent_loop import AgentLoop, run_agent
from assistant.tools.registry import get_registry


def interactive_mode():
    """Run an interactive test session."""
    print("=" * 60)
    print("Milestone 1: Text-Only Core Test")
    print("=" * 60)

    # Initialize components
    config = Config()
    memory = MemoryStore(config.db_path)
    registry = get_registry()

    print(f"\nModel: {config.model_name}")
    print(f"Tools available: {', '.join(registry.list_tools())}")
    print(f"\nType 'quit' to exit, 'clear' to clear history")
    print("-" * 40)

    # Create agent
    agent = AgentLoop(config=config, memory=memory, registry=registry)

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ('quit', 'exit', 'bye'):
            print("Goodbye!")
            break

        if user_input.lower() == 'clear':
            agent.clear_history()
            print("Conversation history cleared.")
            continue

        if user_input.lower() == 'history':
            history = agent.get_history()
            print(f"\nConversation history ({len(history)} turns):")
            for turn in history:
                print(f"  {turn['role']}: {turn['content'][:80]}...")
            continue

        if user_input.lower() == 'facts':
            facts = memory.list_facts()
            print(f"\nSaved facts ({len(facts)}):")
            for f in facts:
                print(f"  {f['key']}: {f['value']}")
            continue

        if user_input.lower().startswith('remember '):
            # Handle "remember <key> is <value>" format
            parts = user_input[9:].split(' is ', 1)
            if len(parts) == 2:
                key, value = parts
                memory.store_fact(key.strip(), value.strip())
                print(f"Stored fact: {key.strip()} = {value.strip()}")
                continue

        if user_input.lower().startswith('recall '):
            # Handle "recall <key>" format
            key = user_input[7:].strip()
            value = memory.recall_fact(key)
            if value:
                print(f"{key} = {value}")
            else:
                print(f"I don't know the value for '{key}'")
            continue

        # Process through agent
        print("\nProcessing...")
        result = agent.process(user_input)
        print(f"\nAssistant: {result['response']}")


def test_mode():
    """Run a quick test to verify everything works."""
    print("Running quick integration test...")

    config = Config()
    memory = MemoryStore(config.db_path)
    registry = get_registry()
    agent = AgentLoop(config=config, memory=memory, registry=registry)

    test_queries = [
        "What time is it?",
        "Take a note: my favorite color is blue",
        "Read my notes",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        result = agent.process(query)
        print(f"Response: {result['response']}")

    print("\nTest complete!")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_mode()
    else:
        interactive_mode()