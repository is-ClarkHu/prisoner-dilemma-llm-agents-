from src.agents.base_agent import BaseAgent


class AlwaysCooperateAgent(BaseAgent):
    def __init__(self):
        super().__init__("always_cooperate")

    def act(self, history: list, player_id: int = None) -> int:
        return 0  # Cooperate
