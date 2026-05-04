import random

from src.agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    def __init__(self, seed: int = None):
        super().__init__("random")
        self._rng = random.Random(seed)

    def act(self, history: list, player_id: int = None) -> int:
        return self._rng.randint(0, 1)
