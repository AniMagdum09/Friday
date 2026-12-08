"""Conversation context manager for follow-up understanding and intent tracking."""

from typing import Dict, Any, List, Optional, Set, Tuple, TYPE_CHECKING
from datetime import datetime
from dataclasses import dataclass, field

if TYPE_CHECKING:
    from assistant.memory.store import MemoryStore


@dataclass
class IntentContext:
    """Represents a user's current intent for follow-up interpretation."""
    intent_type: str  # "timer", "note", "app", "reminder", etc.
    entities: Dict[str, Any] = field(default_factory=dict)  # Named entities from previous action
    timestamp: datetime = field(default_factory=datetime.utcnow)
    confidence: float = 0.9  # Confidence in the intent match

    def is_recent(self, max_age_seconds: int = 300) -> bool:
        """Check if this context is recent enough for follow-up."""
        age = (datetime.utcnow() - self.timestamp).total_seconds()
        return age < max_age_seconds


@dataclass
class ActiveToolContext:
    """Tracks state for tools that might need follow-up interaction."""
    tool_name: str
    last_args: Dict[str, Any]
    last_result: Dict[str, Any]
    last_timestamp: datetime = field(default_factory=datetime.utcnow)

    def is_active(self, max_age_seconds: int = 300) -> bool:
        """Check if this context is still relevant."""
        age = (datetime.utcnow() - self.last_timestamp).total_seconds()
        return age < max_age_seconds


class ConversationContext:
    """Manages context for understanding follow-up commands and conversational state.

    This enables natural conversation flows like:
    - "Set a timer for 30 minutes" -> "Change it to 15 minutes"
    - "Take a note about the meeting" -> "Read my notes"
    - "Open Spotify" -> "Play my workout playlist"
    """

    def __init__(self, memory_store: "MemoryStore"):
        self.memory = memory_store
        self._active_timers: Dict[int, ActiveToolContext] = {}
        self._intent_contexts: List[IntentContext] = []
        self._max_context_age = 300  # 5 minutes

    def track_timer_action(self, timer_id: int, label: str, duration_seconds: int) -> None:
        """Track a timer action for potential follow-ups."""
        self._active_timers[timer_id] = ActiveToolContext(
            tool_name="set_timer",
            last_args={"timer_id": timer_id, "label": label, "duration_seconds": duration_seconds},
            last_result={"label": label}
        )
        self._update_intent("timer", {
            "timer_id": timer_id,
            "label": label,
            "duration_seconds": duration_seconds
        })

    def track_note_action(self, note_id: int, content: str) -> None:
        """Track a note action for potential follow-ups."""
        self._update_intent("note", {
            "note_id": note_id,
            "content": content[:100]  # Truncate for storage
        })

    def track_app_action(self, app_name: str) -> None:
        """Track an app open action for potential follow-ups."""
        self._update_intent("app", {"app_name": app_name})

    def _update_intent(self, intent_type: str, entities: Dict[str, Any]) -> None:
        """Add or update an intent context."""
        # Remove old contexts of same type
        self._intent_contexts = [
            c for c in self._intent_contexts
            if not (c.intent_type == intent_type and not c.is_recent(self._max_context_age))
        ]

        # Add new context
        self._intent_contexts.append(IntentContext(
            intent_type=intent_type,
            entities=entities
        ))

        # Clean up old contexts
        self._cleanup_old_contexts()

    def _cleanup_old_contexts(self) -> None:
        """Remove contexts older than the max age."""
        self._active_timers = {
            k: v for k, v in self._active_timers.items()
            if v.is_active(self._max_context_age)
        }
        self._intent_contexts = [c for c in self._intent_contexts if c.is_recent(self._max_context_age)]

    def get_recent_intent(self, intent_type: Optional[str] = None) -> Optional[IntentContext]:
        """Get the most recent intent context.

        Args:
            intent_type: If provided, only return contexts of this type

        Returns:
            Most recent relevant intent context, or None
        """
        candidates = [
            c for c in self._intent_contexts
            if c.is_recent(self._max_context_age) and
            (intent_type is None or c.intent_type == intent_type)
        ]
        return candidates[-1] if candidates else None

    def get_recent_timer(self) -> Optional[ActiveToolContext]:
        """Get the most recent active timer context."""
        if not self._active_timers:
            return None
        # Get the most recently updated timer
        return max(self._active_timers.values(), key=lambda t: t.last_timestamp)

    def resolve_timer_reference(self, reference: str) -> Optional[int]:
        """Resolve a reference like 'it', 'that', 'the timer' to a timer ID.

        Args:
            reference: The reference word to resolve

        Returns:
            Timer ID if found, None otherwise
        """
        timer_ctx = self.get_recent_timer()
        if timer_ctx is None:
            return None

        reference_lower = reference.lower()

        # "it" or "that" refers to the most recent timer
        if reference_lower in ("it", "that", "this"):
            return timer_ctx.last_args.get("timer_id")

        # "the timer" refers to most recent timer
        if reference_lower == "the timer":
            return timer_ctx.last_args.get("timer_id")

        # Match by label (partial or exact)
        label = timer_ctx.last_args.get("label", "").lower()
        if reference_lower == label or reference_lower in label:
            return timer_ctx.last_args.get("timer_id")

        return None

    def get_context_summary(self) -> str:
        """Get a human-readable summary of current context for the LLM prompt.

        Returns:
            Summary string describing current conversational context
        """
        parts = []

        # Get recent timer
        timer = self.get_recent_timer()
        if timer:
            duration = timer.last_args.get("duration_seconds", 0)
            minutes = duration // 60
            parts.append(f"Last timer: {timer.last_args.get('label', 'timer')} for {minutes} minutes")

        # Get recent intent
        intent = self.get_recent_intent()
        if intent and intent.intent_type != "timer":
            parts.append(f"Last action: {intent.intent_type}")

        if not parts:
            return "No recent context to reference."

        return " | ".join(parts)

    def clear_expired(self) -> int:
        """Clear all expired contexts. Returns count of cleared items."""
        initial_count = len(self._intent_contexts)
        self._cleanup_old_contexts()
        return initial_count - len(self._intent_contexts)

    def get_all_contexts(self) -> Dict[str, Any]:
        """Get all current contexts as a dictionary (for debugging)."""
        return {
            "active_timers": [
                {
                    "timer_id": t.last_args.get("timer_id"),
                    "tool_name": t.tool_name,
                    "last_args": t.last_args,
                    "last_timestamp": t.last_timestamp.isoformat()
                }
                for t in self._active_timers.values()
            ],
            "intent_contexts": [
                {
                    "type": c.intent_type,
                    "entities": c.entities,
                    "timestamp": c.timestamp.isoformat(),
                    "is_recent": c.is_recent(self._max_context_age)
                }
                for c in self._intent_contexts
            ]
        }