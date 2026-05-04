from src.agents.base_agent import BaseAgent


class TitForTatAgent(BaseAgent):
    def __init__(self):
        super().__init__("tit_for_tat")

    def act(self, history: list, player_id: int = None) -> int:
        if not history:
            return 0  # Start with Cooperate
        return history[-1]["opp_action"]  # Mirror opponent's last action
