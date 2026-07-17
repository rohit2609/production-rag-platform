from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(slots=True)
class Message:
    role: str
    content: str


class ConversationMemory:
    def __init__(self, window: int = 8) -> None:
        self.window = window
        self._messages: dict[str, deque[Message]] = defaultdict(lambda: deque(maxlen=window))

    def append(self, session_id: str, role: str, content: str) -> None:
        self._messages[session_id].append(Message(role=role, content=content))

    def history(self, session_id: str) -> list[Message]:
        return list(self._messages[session_id])

    def compressed_context(self, session_id: str) -> str:
        return "\n".join(f"{msg.role}: {msg.content}" for msg in self.history(session_id))

