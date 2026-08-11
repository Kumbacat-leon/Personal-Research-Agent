from collections import deque
from typing import List, Dict


class ConversationMemory:
    """
    Simple short-term conversation memory.

    Stores the most recent user/assistant interactions.
    """

    def __init__(self, max_turns: int = 6):
        self.max_turns = max_turns
        self.history = deque(maxlen=max_turns * 2)

    def add_user_message(self, message: str):
        self.history.append(
            {
                "role": "user",
                "content": message,
            }
        )

    def add_assistant_message(self, message: str):
        self.history.append(
            {
                "role": "assistant",
                "content": message,
            }
        )

    def get_history(self) -> List[Dict[str, str]]:
        return list(self.history)

    def get_recent_context(self) -> str:
        if not self.history:
            return "No previous conversation."

        lines = []

        for message in self.history:
            role = message["role"].capitalize()
            content = message["content"]

            lines.append(
                f"{role}: {content}"
            )

        return "\n".join(lines)

    def get_last_user_message(self):
        for message in reversed(self.history):
            if message["role"] == "user":
                return message["content"]

        return None

    def clear(self):
        self.history.clear()