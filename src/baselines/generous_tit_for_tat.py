import random
from src.agents.base_agent import BaseAgent

class GenerousTitForTatAgent(BaseAgent):
    name = "generous_tit_for_tat"

    def __init__(self, forgiveness=0.2):
        super().__init__("generous_tit_for_tat")
        self.forgiveness = forgiveness

    def reset(self):
        pass

    def act(self, history, player_id=None):
        if not history:
            return 0
        opp_last = history[-1].get("action_b") if player_id != 2 else history[-1].get("action_a")
        if opp_last == 0:
            return 0
        return 0 if random.random() < self.forgiveness else 1
