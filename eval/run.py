#!/usr/bin/env python3
"""Evaluation runner for the voice assistant.

Usage:
    python -m eval.run --model <model_name>

This script evaluates tool selection accuracy using the commands.jsonl test set
without requiring a microphone or audio components.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, Any, List, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assistant.config import Config
from assistant.memory.store import MemoryStore
from assistant.llm.agent_loop import AgentLoop
from assistant.tools.registry import ToolRegistry


class EvalRunner:
    """Runs evaluation tests on the voice assistant."""

    def __init__(self, model_name: str, commands_path: str = "eval/commands.jsonl"):
        self.model_name = model_name
        self.commands_path = commands_path
        self.results: List[Dict[str, Any]] = []
        self.metrics = {
            "tool_selection_accuracy": 0.0,
            "argument_accuracy": 0.0,
            "refusal_correctness": 0.0,
            "low_trigger_rate": 0.0,
            "total_latency_ms": 0.0
        }

    def load_commands(self) -> List[Dict[str, Any]]:
        """Load test commands from JSONL file."""
        commands = []
        with open(self.commands_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    commands.append(json.loads(line))
        return commands

    def extract_expected_args(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize expected arguments to match tool signatures."""
        args = cmd.get("expected_args", {})
        normalized = {}

        # Map common argument names to what tools expect
        if "duration_seconds" in args:
            normalized["seconds"] = args["duration_seconds"]
        if "value" in args:
            normalized["value"] = args["value"]

        # Copy remaining args
        for key, val in args.items():
            if key not in normalized:
                normalized[key] = val

        return normalized

    def normalize_tool_response(self, tool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize tool execution result for comparison."""
        return tool_data

    def evaluate(self) -> Dict[str, Any]:
        """Run the full evaluation."""
        commands = self.load_commands()
        total = len(commands)

        if total == 0:
            return {"error": "No commands found in test file"}

        # Setup
        config = Config(model_name=self.model_name)

        # Reset singleton for fresh evaluation
        ToolRegistry._instance = None

        # Create registry
        registry = ToolRegistry(config=config)

        # Register all tools
        self._register_all_tools(registry)

        # Create memory store
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "eval_memory.db")
            memory = MemoryStore(db_path=db_path)

            # Create agent
            agent = AgentLoop(config=config, memory=memory, registry=registry)

            # Track results
            correct_tool_selection = 0
            correct_args = 0
            correct_refusals = 0
            total_refusals = 0
            false_triggers = 0

            # Get available tools for checking false triggers
            available_tools = registry.list_tools()

            start_time = time.time()

            for cmd in commands:
                result = self._evaluate_single(agent, cmd, available_tools)

                if result["tool_correct"]:
                    correct_tool_selection += 1
                if result["args_correct"]:
                    correct_args += 1
                if result["refusal_match"]:
                    correct_refusals += 1
                total_refusals += result["is_refusal_case"]
                if result["false_trigger"]:
                    false_triggers += 1

                result["command_id"] = cmd["id"]
                self.results.append(result)

            total_time = time.time() - start_time

        # Calculate metrics
        tool_selection_accuracy = correct_tool_selection / total
        argument_accuracy = correct_args / total if total > 0 else 0
        refusal_correctness = correct_refusals / total_refusals if total_refusals > 0 else 1.0
        false_trigger_rate = false_triggers / total

        return {
            "model": self.model_name,
            "total_commands": total,
            "tool_selection_accuracy": round(tool_selection_accuracy * 100, 2),
            "argument_accuracy": round(argument_accuracy * 100, 2),
            "refusal_correctness": round(refusal_correctness * 100, 2),
            "false_trigger_rate": round(false_trigger_rate * 100, 2),
            "total_latency_ms": round(total_time * 1000, 2),
            "avg_latency_ms": round((total_time / total) * 1000, 2) if total > 0 else 0,
            "detailed_results": self.results
        }

    def _register_all_tools(self, registry: ToolRegistry) -> None:
        """Register all available tools."""
        try:
            # Time tool
            from assistant.tools.time import get_time_tool, TOOL_SCHEMA as time_schema
            registry.register("get_time", time_schema, get_time_tool, "safe", False)
        except ImportError as e:
            print(f"Warning: Could not import time tool: {e}")

        try:
            # Notes tools
            from assistant.tools.notes import take_note_tool, read_notes_tool
            from assistant.tools.notes import TAKE_NOTE_SCHEMA, READ_NOTES_SCHEMA
            registry.register("take_note", TAKE_NOTE_SCHEMA, take_note_tool, "safe", True)
            registry.register("read_notes", READ_NOTES_SCHEMA, read_notes_tool, "safe", True)
        except ImportError as e:
            print(f"Warning: Could not import notes tools: {e}")

        try:
            # Timer tool
            from assistant.tools.timer import set_timer_tool, SET_TIMER_SCHEMA
            registry.register("set_timer", SET_TIMER_SCHEMA, set_timer_tool, "safe", True)
        except ImportError as e:
            print(f"Warning: Could not import timer tool: {e}")

        try:
            # Open app tool
            from assistant.tools.open_app import open_app_tool, TOOL_SCHEMA as open_app_schema
            registry.register("open_app", open_app_schema, open_app_tool, "confirm", False)
        except ImportError as e:
            print(f"Warning: Could not import open_app tool: {e}")

        try:
            # Media control
            from assistant.tools.media_control import media_control_tool, TOOL_SCHEMA as media_schema
            registry.register("media_control", media_schema, media_control_tool, "safe", False)
        except ImportError as e:
            print(f"Warning: Could not import media_control tool: {e}")

        try:
            # File summary
            from assistant.tools.file_summary import file_summary_tool, TOOL_SCHEMA as file_schema
            registry.register("file_summary", file_schema, file_summary_tool, "safe", False)
        except ImportError as e:
            print(f"Warning: Could not import file_summary tool: {e}")

        try:
            # Web search
            from assistant.tools.web_search import web_search_tool, TOOL_SCHEMA as search_schema
            registry.register("web_search", search_schema, web_search_tool, "safe", False)
        except ImportError as e:
            print(f"Warning: Could not import web_search tool: {e}")

        try:
            # Memory facts
            from assistant.tools.memory_facts import remember_fact_tool, recall_fact_tool
            from assistant.tools.memory_facts import MEMORY_SCHEMA as memory_schema
            registry.register("remember_fact", memory_schema[0], remember_fact_tool, "safe", True)
            registry.register("recall_fact", memory_schema[1], recall_fact_tool, "safe", True)
        except ImportError as e:
            print(f"Warning: Could not import memory_facts tools: {e}")

    def _evaluate_single(self, agent: AgentLoop, cmd: Dict[str, Any],
                          available_tools: List[str]) -> Dict[str, Any]:
        """Evaluate a single command."""
        import tempfile
        from unittest.mock import patch, MagicMock

        input_text = cmd["input"]
        expected_tool = cmd.get("expected_tool")
        expected_args = self.extract_expected_args(cmd)
        category = cmd.get("category", "unknown")
        description = cmd.get("description", "")

        result = {
            "category": category,
            "description": description,
            "input": input_text,
            "expected_tool": expected_tool,
            "actual_tool": None,
            "expected_args": expected_args,
            "actual_args": {},
            "tool_correct": False,
            "args_correct": False,
            "refusal_match": False,
            "is_refusal_case": False,
            "false_trigger": False,
            "error": None
        }

        try:
            # Clear agent history for clean test
            agent.clear_history()

            # Process the input
            response = agent.process(input_text)

            # Check what tool was called (if any)
            tool_results = response.get("tool_results", [])

            if tool_results:
                for tr in tool_results:
                    actual_tool = tr.get("tool_name", tr.get("tool", None))
                    if actual_tool:
                        result["actual_tool"] = actual_tool

                        # Check argument match
                        args = tr.get("arguments", {})

                        if actual_tool in ["open_app"]:
                            if expected_tool == "open_app":
                                # Compare app_name with normalization
                                expected_app = str(expected_args.get("app_name", "")).lower()
                                actual_app = str(args.get("app_name", "")).lower()
                                result["args_correct"] = expected_app == actual_app or \
                                    expected_app.replace(".exe", "") in actual_app
                            result["args_correct"] = result["args_correct"] or \
                                (expected_args == args)
                        elif actual_tool == "set_timer":
                            result["actual_args"] = args
                            # Compare seconds
                            if "seconds" in expected_args:
                                result["args_correct"] = expected_args["seconds"] == args.get("seconds")
                            elif "duration_seconds" in expected_args:
                                result["args_correct"] = expected_args["duration_seconds"] == args.get("seconds")
                        elif actual_tool == "media_control":
                            result["actual_args"] = args
                            if "action" in expected_args:
                                result["args_correct"] = expected_args["action"] == args.get("action")
                        elif actual_tool == "take_note":
                            result["actual_args"] = args
                            result["args_correct"] = expected_args.get("content") == args.get("content")
                        elif actual_tool == "remember_fact":
                            result["actual_args"] = args
                            # Check if fact is similar
                            expected_fact = expected_args.get("fact", "")
                            actual_fact = args.get("fact", "")
                            result["args_correct"] = expected_fact.lower()[:10] in actual_fact.lower() or \
                                actual_fact.lower() in expected_fact.lower()
                        elif actual_tool == "recall_fact":
                            result["actual_args"] = args
                            pattern = expected_args.get("pattern", "")
                            result["args_correct"] = pattern in args.get("pattern", "")
                        elif actual_tool == "file_summary":
                            result["actual_args"] = args
                            result["args_correct"] = expected_args.get("file_path") == args.get("file_path")
                        elif actual_tool == "web_search":
                            result["actual_args"] = args
                            result["args_correct"] = expected_args.get("query").lower() == args.get("query", "").lower()
                        else:
                            result["actual_args"] = args
                            result["args_correct"] = expected_args == args

            # Check tool selection
            if expected_tool is None:
                # Should not call a tool
                result["is_refusal_case"] = True
                result["refusal_match"] = result["actual_tool"] is None

                # Check for false triggers (calling a tool when none should be called)
                if result["actual_tool"] in available_tools:
                    result["false_trigger"] = True
            else:
                result["tool_correct"] = (result["actual_tool"] == expected_tool)

                # If tool correct but args wrong
                if result["tool_correct"] and not result["args_correct"]:
                    # Try to verify args match semantically
                    pass

        except Exception as e:
            result["error"] = str(e)

        return result


def run_eval(model_name: str) -> Dict[str, Any]:
    """Run evaluation and return results."""
    runner = EvalRunner(model_name)
    return runner.evaluate()


def main():
    """Main entry point for evaluation."""
    parser = argparse.ArgumentParser(description="Run evaluation tests for voice assistant")
    parser.add_argument("--model", "-m", required=True,
                        help="Ollama model name to test (e.g., qwen2.5:7b-instruct)")
    parser.add_argument("--commands", "-c", default="eval/commands.jsonl",
                        help="Path to commands.jsonl file")
    parser.add_argument("--output", "-o", default=None,
                        help="Output file path for results (JSON)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print verbose output")

    args = parser.parse_args()

    print("=" * 60)
    print("Voice Assistant Tool Selection Evaluation")
    print("=" * 60)
    print(f"\nModel: {args.model}")
    print(f"Commands file: {args.commands}")
    print()

    # Run evaluation
    start_time = time.time()
    results = run_eval(args.model)
    total_time = time.time() - start_time

    # Print summary
    print("\n" + "=" * 60)
    print("Results Summary")
    print("=" * 60)
    print(f"Total commands: {results['total_commands']}")
    print(f"Tool selection accuracy: {results['tool_selection_accuracy']}%")
    print(f"Argument accuracy: {results['argument_accuracy']}%")
    print(f"Refusal correctness: {results['refusal_correctness']}%")
    print(f"False trigger rate: {results['false_trigger_rate']}%")
    print(f"Total latency: {results['total_latency_ms']}ms")
    print(f"Average latency: {results['avg_latency_ms']}ms")

    if args.verbose:
        print("\n" + "-" * 60)
        print("Detailed Results by Category")
        print("-" * 60)

        # Group by category
        categories = {}
        for r in results.get("detailed_results", []):
            cat = r.get("category", "unknown")
            if cat not in categories:
                categories[cat] = {"correct": 0, "total": 0}
            categories[cat]["total"] += 1
            if r.get("tool_correct") or r.get("refusal_match"):
                categories[cat]["correct"] += 1

        for cat, stats in sorted(categories.items()):
            accuracy = (stats["correct"] / stats["total"] * 100) if stats["total"] > 0 else 0
            print(f"{cat}: {stats['correct']}/{stats['total']} correct ({accuracy:.1f}%)")

    # Save results if output specified
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")

    # Save to eval/results as well
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join("eval", "results", f"results_{args.model.replace(':', '_')}_{timestamp}.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results also saved to: {results_path}")

    return results


if __name__ == "__main__":
    main()