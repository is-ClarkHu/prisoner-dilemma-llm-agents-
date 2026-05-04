"""Repeated Prisoner's Dilemma environment.

Action space: 0 = Cooperate, 1 = Defect
"""
from .payoffs import PDPayoff


class RepeatedPrisonersDilemmaEnv:
    def __init__(
        self,
        rounds: int = 20,
        discount: float = 0.95,
        T: int = 5,
        R: int = 3,
        P: int = 1,
        S: int = 0,
    ):
        self.rounds = rounds
        self.discount = discount
        self.payoff = PDPayoff(T=T, R=R, P=P, S=S)
        self.trajectory: list = []
        self._round: int = 0

    def reset(self):
        self.trajectory = []
        self._round = 0

    def step(self, action_a: int, action_b: int):
        """Execute one round.

        Returns:
            (action_a, action_b, reward_a, reward_b)
        """
        reward_a, reward_b = self.payoff.get_rewards(action_a, action_b)
        self.trajectory.append(
            {
                "round": self._round,
                "action_a": action_a,
                "action_b": action_b,
                "reward_a": reward_a,
                "reward_b": reward_b,
            }
        )
        self._round += 1
        return action_a, action_b, reward_a, reward_b

    def run_episode(self, agent_a, agent_b) -> list:
        """Run a full episode between two agents.

        Each agent receives a history list of dicts:
            {"my_action": int, "opp_action": int, "my_reward": float}

        Returns:
            trajectory: list of round dicts
        """
        self.reset()
        history_a: list = []
        history_b: list = []

        for _ in range(self.rounds):
            action_a = agent_a.act(history_a)
            action_b = agent_b.act(history_b)
            _, _, reward_a, reward_b = self.step(action_a, action_b)

            history_a.append(
                {"my_action": action_a, "opp_action": action_b, "my_reward": reward_a}
            )
            history_b.append(
                {"my_action": action_b, "opp_action": action_a, "my_reward": reward_b}
            )

        return list(self.trajectory)

    def __repr__(self):
        return (
            f"RepeatedPrisonersDilemmaEnv(rounds={self.rounds}, discount={self.discount})"
        )
