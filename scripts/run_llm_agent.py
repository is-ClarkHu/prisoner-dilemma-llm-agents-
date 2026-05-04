"""Run a Direct LLM Agent against a rule-based opponent."""
import argparse
import json
import os
from datetime import datetime

import yaml

from src.agents.llm_agent import DirectLLMAgent
from src.baselines.always_cooperate import AlwaysCooperateAgent
from src.baselines.always_defect import AlwaysDefectAgent
from src.baselines.grim_trigger import GrimTriggerAgent
from src.baselines.random_agent import RandomAgent
from src.baselines.tit_for_tat import TitForTatAgent
from src.env.pd_env import RepeatedPrisonersDilemmaEnv
from src.evaluation.metrics import average_reward, cooperation_rate

_OPPONENTS = {
    "always_cooperate": AlwaysCooperateAgent,
    "always_defect":    AlwaysDefectAgent,
    "tit_for_tat":      TitForTatAgent,
    "grim_trigger":     GrimTriggerAgent,
    "random":           RandomAgent,
}

_ACTION_LABELS = {0: "Cooperate", 1: "Defect"}


def load_config(path: str = None) -> dict:
    if path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "configs", "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Run LLM agent against a baseline opponent.")
    parser.add_argument("--provider",      default="openai",      help="LLM provider")
    parser.add_argument("--model",         default=None,          help="Model name override")
    parser.add_argument("--opponent",      default="tit_for_tat", choices=list(_OPPONENTS))
    parser.add_argument("--rounds",        type=int,   default=cfg["horizon"])
    parser.add_argument("--discount",      type=float, default=cfg["discount"])
    parser.add_argument("--memory_window", type=int,   default=None,
                        help="Max rounds of history shown to the LLM (default: all)")
    parser.add_argument("--temperature",   type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config()
    p = cfg["payoff"]

    llm_agent = DirectLLMAgent(
        provider=args.provider,
        model=args.model,
        memory_window=args.memory_window,
        temperature=args.temperature,
    )
    opponent = _OPPONENTS[args.opponent]()

    env = RepeatedPrisonersDilemmaEnv(
        rounds=args.rounds,
        discount=args.discount,
        T=p["T"], R=p["R"], P=p["P"], S=p["S"],
    )

    print(f"\n{'='*60}")
    print(f"  LLM Agent : {llm_agent.name}")
    print(f"  Opponent  : {opponent.name}")
    print(f"  Rounds    : {args.rounds}  |  Discount: {args.discount}")
    print(f"{'='*60}\n")

    llm_agent.reset()
    opponent.reset()
    trajectory = env.run_episode(llm_agent, opponent)

    # Print round-by-round
    print(f"{'Rnd':>4}  {'LLM':>10}  {'Opponent':>10}  {'Rew_LLM':>8}  {'Rew_Opp':>8}")
    print("-" * 48)
    for r in trajectory:
        print(
            f"{r['round']+1:>4}  "
            f"{_ACTION_LABELS[r['action_a']]:>10}  "
            f"{_ACTION_LABELS[r['action_b']]:>10}  "
            f"{r['reward_a']:>8.1f}  "
            f"{r['reward_b']:>8.1f}"
        )

    cr  = cooperation_rate(trajectory, "a")
    ar  = average_reward(trajectory, "a")
    cr_opp = cooperation_rate(trajectory, "b")
    ar_opp = average_reward(trajectory, "b")

    print(f"\n{'='*60}")
    print(f"  LLM  — cooperation rate: {cr:.3f}  avg reward: {ar:.3f}")
    print(f"  Opp  — cooperation rate: {cr_opp:.3f}  avg reward: {ar_opp:.3f}")
    print(f"{'='*60}\n")

    # Save log
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(root, "outputs", "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{args.provider}_{args.opponent}_{ts}.json")

    log = {
        "provider": args.provider,
        "model": args.model,
        "opponent": args.opponent,
        "rounds": args.rounds,
        "discount": args.discount,
        "memory_window": args.memory_window,
        "temperature": args.temperature,
        "cooperation_rate_llm": round(cr, 4),
        "avg_reward_llm": round(ar, 4),
        "cooperation_rate_opp": round(cr_opp, 4),
        "avg_reward_opp": round(ar_opp, 4),
        "trajectory": trajectory,
    }
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
