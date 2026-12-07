"""Configuration settings for the voice assistant."""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """Configuration for the assistant."""

    # Model settings
    model_name: str = field(default_factory=lambda: os.getenv("ASSISTANT_MODEL", "qwen2.5:7b-instruct"))

    # Wake word and name
    wake_word: str = field(default_factory=lambda: os.getenv("ASSISTANT_WAKE_WORD", "Friday"))
    assistant_name: str = field(default_factory=lambda: os.getenv("ASSISTANT_NAME", "Friday"))

    # Ollama settings
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434"))

    # Memory settings
    db_path: str = field(default_factory=lambda: os.getenv("ASSISTANT_DB_PATH", "data/memory.db"))

    # Conversation history
    max_conversation_history: int = 10  # Keep last 10 turns for context

    # Tool settings
    app_allowlist: List[str] = field(default_factory=lambda: [
        "notepad.exe", "calc.exe", "chrome.exe", "firefox.exe",
        "code.exe", "explorer.exe", "discord.exe", "spotify.exe"
    ])

    # File access
    allowed_data_folders: List[str] = field(default_factory=lambda: [
        os.path.expanduser("~/Documents/AssistantData"),
        os.path.expanduser("~/Desktop")
    ])

    # Performance
    max_tokens: int = 512
    temperature: float = 0.7

    def __post_init__(self):
        """Ensure directories exist."""
        os.makedirs(os.path.dirname(self.db_path) if os.path.dirname(self.db_path) else ".", exist_ok=True)
        for folder in self.allowed_data_folders:
            os.makedirs(folder, exist_ok=True)


# Global config instance
config = Config()