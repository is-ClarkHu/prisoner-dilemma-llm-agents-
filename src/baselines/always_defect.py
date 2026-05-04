from src.agents.base_agent import BaseAgent


class AlwaysDefectAgent(BaseAgent):
    def __init__(self):
        super().__init__("always_defect")

    def act(self, history: list, player_id: int = None) -> int:
        return 1  # Defect
