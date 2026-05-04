"""Structured Reasoning LLM Agent for Repeated Prisoner's Dilemma.

The model is asked to reason in three explicit steps:
  1. Summarise the opponent's behavior pattern.
  2. Estimate long-term payoff for each option.
  3. State a Final Decision.
"""
import os

from src.agents.base_agent import BaseAgent
from src.utils.llm_client import chat

_PROMPT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "prompts",
    "structured_reasoning_prompt.txt",
)
with open(_PROMPT_PATH) as _f:
    _PROMPT_TEMPLATE = _f.read()

_ACTION_LABELS = {0: "Cooperate", 1: "Defect"}


def _format_history(history: list) -> str:
    if not history:
        return "(No previous rounds.)"
    lines = []
    for i, r in enumerate(history, start=1):
        my  = _ACTION_LABELS[r["my_action"]]
        opp = _ACTION_LABELS[r["opp_action"]]
        pts = int(r["my_reward"])
        word = "point" if pts == 1 else "points"
        lines.append(f"Round {i}: You played {my}, Opponent played {opp}, You got {pts} {word}.")
    return "\n".join(lines)


def _parse_action(response: str, agent_name: str) -> int:
    """Extract final decision from structured response.

    Looks for 'Final Decision:' line first; falls back to scanning
    the full text for 'cooperate'/'defect'.
    """
    for line in response.splitlines():
        if "final decision" in line.lower():
            if "defect" in line.lower():
                return 1
            if "cooperate" in line.lower():
                return 0

    # Fallback: scan whole response
    text = response.lower()
    if "defect" in text:
        return 1
    if "cooperate" in text:
        return 0

    print(f"[{agent_name}] WARNING: could not parse response, defaulting to Cooperate.")
    return 0


class StructuredReasoningAgent(BaseAgent):
    """LLM agent that reasons explicitly before deciding."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = None,
        memory_window: int = None,
        temperature: float = 0.0,
    ):
        super().__init__(f"llm_structured_{provider}")
        self.provider = provider
        self.model = model
        self.memory_window = memory_window
        self.temperature = temperature

    def act(self, history: list, player_id: int = None) -> int:
        if self.memory_window is not None:
            history = history[-self.memory_window:]

        history_text = _format_history(history)
        prompt = _PROMPT_TEMPLATE.format(history=history_text)

        response = chat(
            messages=[{"role": "user", "content": prompt}],
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
        )
        return _parse_action(response, self.name)
