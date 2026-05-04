"""LLM vs LLM experiment runner for Repeated Prisoner's Dilemma.

Both sides are LLM agents, each maintaining independent history.

Fixed conditions: horizon=20, discount=0.95, memory=None
Combinations: 6 providers × 6 providers × 3 promptings = 108 experiments
Output: outputs/trajectories/llm_vs_llm/{prompting_a}_{provider_a}_vs_{prompting_b}_{provider_b}.json

Usage:
    PYTHONPATH=. python3 scripts/run_llm_vs_llm.py
    PYTHONPATH=. python3 scripts/run_llm_vs_llm.py --demo --provider_a openai --provider_b openai --prompting direct --horizon 5
"""
import argparse
import json
import os

from src.agents.llm_agent import DirectLLMAgent
from src.agents.llm_agent_opponent_pred import OpponentPredictionAgent
from src.agents.llm_agent_structured import StructuredReasoningAgent
from src.evaluation.metrics import compute_all

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OUT_DIR = os.path.join(_ROOT, "outputs", "trajectories", "llm_vs_llm")

_PROVIDERS = ["openai", "gemini", "deepseek", "anthropic", "moonshot", "mistral"]

_AGENT_CLASSES = {
    "direct":               DirectLLMAgent,
    "opponent_prediction":  OpponentPredictionAgent,
    "structured_reasoning": StructuredReasoningAgent,
}

_ACTION_LABELS = {0: "Cooperate", 1: "Defect"}

HORIZON   = 20
DISCOUNT  = 0.95
PAYOFF    = {"T": 5, "R": 3, "P": 1, "S": 0}


def get_reward(a: int, b: int) -> tuple:
    T, R, P, S = PAYOFF["T"], PAYOFF["R"], PAYOFF["P"], PAYOFF["S"]
    if a == 0 and b == 0:
        return R, R
    elif a == 1 and b == 0:
        return T, S
    elif a == 0 and b == 1:
        return S, T
    else:
        return P, P


def run_episode(agent_a, agent_b, horizon: int) -> list:
    """Run one episode. Each agent sees its own perspective of history."""
    history_a = []  # agent_a's view: my_action=action_a, opp_action=action_b
    history_b = []  # agent_b's view: my_action=action_b, opp_action=action_a
    trajectory = []

    for rnd in range(horizon):
        action_a = agent_a.act(history_a)
        action_b = agent_b.act(history_b)

        reward_a, reward_b = get_reward(action_a, action_b)

        history_a.append({
            "my_action":  action_a,
            "opp_action": action_b,
            "my_reward":  reward_a,
        })
        history_b.append({
            "my_action":  action_b,
            "opp_action": action_a,
            "my_reward":  reward_b,
        })
        trajectory.append({
            "round":    rnd,
            "action_a": action_a,
            "action_b": action_b,
            "reward_a": reward_a,
            "reward_b": reward_b,
        })

    return trajectory


def make_agent(prompting: str, provider: str):
    cls = _AGENT_CLASSES[prompting]
    return cls(provider=provider, memory_window=None, temperature=0.0)


def traj_path(prompting: str, provider_a: str, provider_b: str) -> str:
    fname = f"{prompting}_{provider_a}_vs_{prompting}_{provider_b}.json"
    return os.path.join(_OUT_DIR, fname)


def run_demo(args):
    """Run a single demo match and print round-by-round."""
    horizon = args.horizon
    agent_a = make_agent(args.prompting, args.provider_a)
    agent_b = make_agent(args.prompting, args.provider_b)

    print(f"\n{'='*60}")
    print(f"  DEMO: {args.prompting} | {args.provider_a} vs {args.provider_b}")
    print(f"  Horizon: {horizon}  Discount: {DISCOUNT}")
    print(f"{'='*60}")

    traj = run_episode(agent_a, agent_b, horizon)

    print(f"\n{'Rnd':>4}  {'Agent A':>12}  {'Agent B':>12}  {'Rew_A':>6}  {'Rew_B':>6}")
    print("-" * 48)
    for r in traj:
        print(f"{r['round']+1:>4}  "
              f"{_ACTION_LABELS[r['action_a']]:>12}  "
              f"{_ACTION_LABELS[r['action_b']]:>12}  "
              f"{r['reward_a']:>6}  "
              f"{r['reward_b']:>6}")

    metrics_a = compute_all(traj, agent='a', discount=DISCOUNT)
    metrics_b = compute_all(traj, agent='b', discount=DISCOUNT)
    print(f"\n  Agent A ({args.provider_a}): coop={metrics_a['cooperation_rate']:.2f}  "
          f"avg_reward={metrics_a['average_reward']:.2f}")
    print(f"  Agent B ({args.provider_b}): coop={metrics_b['cooperation_rate']:.2f}  "
          f"avg_reward={metrics_b['average_reward']:.2f}")
    print()


def run_all():
    """Run all 108 combinations with resume support."""
    os.makedirs(_OUT_DIR, exist_ok=True)

    combos = [
        (prompting, pa, pb)
        for prompting in _AGENT_CLASSES
        for pa in _PROVIDERS
        for pb in _PROVIDERS
    ]
    total = len(combos)
    skipped = 0

    print(f"LLM-vs-LLM matrix: {total} experiments")

    for idx, (prompting, pa, pb) in enumerate(combos, 1):
        path = traj_path(prompting, pa, pb)
        tag = f"[{idx}/{total}] {prompting} | {pa} vs {pb}"

        if os.path.exists(path):
            print(f"  SKIP  {tag}")
            skipped += 1
            continue

        print(f"  RUN   {tag}")
        try:
            agent_a = make_agent(prompting, pa)
            agent_b = make_agent(prompting, pb)
            traj = run_episode(agent_a, agent_b, HORIZON)
        except Exception as e:
            print(f"  ERROR {tag}: {e}")
            continue

        try:
            metrics_a = compute_all(traj, agent='a', discount=DISCOUNT)
            metrics_b = compute_all(traj, agent='b', discount=DISCOUNT)
            payload = {
                "prompting":  prompting,
                "provider_a": pa,
                "provider_b": pb,
                "horizon":    HORIZON,
                "discount":   DISCOUNT,
                "metrics_a":  metrics_a,
                "metrics_b":  metrics_b,
                "trajectory": traj,
            }
            with open(path, "w") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            print(f"  SAVE ERROR {tag}: {e}")
            continue

    ran = total - skipped
    print(f"\nDone. Ran {ran}, skipped {skipped}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",       action="store_true")
    parser.add_argument("--provider_a", default="openai")
    parser.add_argument("--provider_b", default="openai")
    parser.add_argument("--prompting",  default="direct",
                        choices=list(_AGENT_CLASSES))
    parser.add_argument("--horizon",    type=int, default=HORIZON)
    args = parser.parse_args()

    if args.demo:
        run_demo(args)
    else:
        run_all()


if __name__ == "__main__":
    main()
