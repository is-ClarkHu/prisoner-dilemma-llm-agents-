"""Opponent-Prediction LLM Agent for Repeated Prisoner's Dilemma.

Two-step reasoning:
  Step 1 – predict the opponent's next action.
  Step 2 – given the prediction, decide own action.
"""
import os

from src.agents.base_agent import BaseAgent
from src.utils.llm_client import chat

_PROMPT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "prompts",
    "opponent_prediction_prompt.txt",
)
with open(_PROMPT_PATH) as _f:
    _STEP1_TEMPLATE = _f.read()

# Step-2 template is built inline (short, no need for a separate file)
_STEP2_TEMPLATE = """\
You predicted the opponent will {prediction} next round.

## Step 2 – Decide your action
Given your prediction, choose the action that maximises your long-term score.
Recall the payoffs:
- Both Cooperate:                   You get 3
- You Defect, Opponent Cooperates:  You get 5
- You Cooperate, Opponent Defects:  You get 0
- Both Defect:                      You get 1

Respond with exactly one word: "Cooperate" or "Defect".\
"""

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


def _parse_action(response: str, agent_name: str, step: int) -> int:
    text = response.strip().lower()
    if "defect" in text:
        return 1
    if "cooperate" in text:
        return 0
    print(f"[{agent_name}] WARNING step{step}: could not parse {repr(response)}, defaulting to Cooperate.")
    return 0


class OpponentPredictionAgent(BaseAgent):
    """LLM agent that first predicts the opponent, then decides its own action."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = None,
        memory_window: int = None,
        temperature: float = 0.0,
    ):
        super().__init__(f"llm_oppred_{provider}")
        self.provider = provider
        self.model = model
        self.memory_window = memory_window
        self.temperature = temperature

    def act(self, history: list, player_id: int = None) -> int:
        if self.memory_window is not None:
            history = history[-self.memory_window:]

        history_text = _format_history(history)

        # ---------- Step 1: predict opponent ----------
        step1_prompt = _STEP1_TEMPLATE.format(history=history_text)
        step1_response = chat(
            messages=[{"role": "user", "content": step1_prompt}],
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
        )
        prediction_int = _parse_action(step1_response, self.name, step=1)
        prediction_word = _ACTION_LABELS[prediction_int]

        # ---------- Step 2: decide own action ----------
        step2_prompt = _STEP2_TEMPLATE.format(prediction=prediction_word)
        step2_response = chat(
            messages=[{"role": "user", "content": step2_prompt}],
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
        )
        return _parse_action(step2_response, self.name, step=2)
