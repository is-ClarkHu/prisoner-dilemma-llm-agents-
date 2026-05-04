from typing import Optional
from .payoffs import PDPayoff

class RepeatedPrisonersDilemmaEnv:
    def __init__(self, rounds: int = 20, payoff: Optional[PDPayoff] = None):
        self.rounds = rounds
        self.payoff = payoff or PDPayoff()
        self.history = []

    def step(self, a1: str, a2: str):
        r1, r2 = self.payoff.get_rewards(a1, a2)
        self.history.append((a1, a2, r1, r2))
        return r1, r2

    def reset(self):
        self.history = []

    def __repr__(self):
        return f"RepeatedPrisonersDilemmaEnv(rounds={self.rounds})"
