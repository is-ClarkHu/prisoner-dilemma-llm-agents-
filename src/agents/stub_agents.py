from .base_agent import BaseAgent


class DirectLLMAgent(BaseAgent):
    def __init__(self):
        super().__init__("direct_llm_agent")

    def act(self, history: list) -> int:
        return 0  # placeholder: always cooperate


class StructuredReasoningAgent(BaseAgent):
    def __init__(self):
        super().__init__("structured_reasoning_agent")

    def act(self, history: list) -> int:
        return 0  # placeholder: always cooperate
