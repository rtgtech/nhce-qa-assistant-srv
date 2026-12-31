"""A conversation that lives only as long as the process."""
import uuid
from collections import deque


class Session:
    def __init__(self, max_turns):
        self.id = str(uuid.uuid4())  # internal: used in logs, never shown
        self._turns = deque(maxlen=max_turns)  # oldest turns drop automatically

    def history(self):
        return list(self._turns)

    def add_turn(self, question, answer):
        self._turns.append((question, answer))
