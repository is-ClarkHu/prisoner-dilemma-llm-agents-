from abc import ABC, abstractmethod


class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name

    def reset(self):
        """Reset any internal state before a new episode begins.

        Stateless agents can leave this as-is.
        Stateful agents (e.g. LLM agents with memory) should override it.
        """

    @abstractmethod
    def act(self, history: list, player_id: int = None) -> int:
        """Choose an action given the interaction history.

        Args:
            history: list of dicts, one per past round:
                {"my_action": int, "opp_action": int, "my_reward": float}

        Returns:
            int: 0 = Cooperate, 1 = Defect
        """
        raise NotImplementedError
