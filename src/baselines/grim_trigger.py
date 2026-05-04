from src.agents.base_agent import BaseAgent


class GrimTriggerAgent(BaseAgent):
    def __init__(self):
        super().__init__("grim_trigger")

    def act(self, history: list, player_id: int = None) -> int:
        if any(r["opp_action"] == 1 for r in history):
            return 1  # Defect forever once betrayed
        return 0  # Cooperate
