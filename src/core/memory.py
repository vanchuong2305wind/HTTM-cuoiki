from typing import List


class EpisodicMemory:
    """Sliding-window long-term memory storing up to `capacity` self-reflections."""

    def __init__(self, capacity: int = 3):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self._items: List[str] = []

    def add(self, reflection: str) -> None:
        text = reflection.strip()
        if not text or self.capacity == 0:
            return
        self._items.append(text)
        if len(self._items) > self.capacity:
            self._items = self._items[-self.capacity :]

    def get_all(self) -> List[str]:
        return list(self._items)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def format_for_prompt(
        self,
        header: str = "You have attempted this task before and failed. Use the following reflections from previous trials to avoid repeating mistakes:",
    ) -> str:
        if not self._items:
            return ""
        lines = [header]
        for idx, item in enumerate(self._items, 1):
            lines.append(f"- Reflection {idx}: {item}")
        return "\n".join(lines)
