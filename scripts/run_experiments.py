"""Batch experiment runner for Repeated Prisoner's Dilemma with LLM agents.

Reads the experiment matrix from configs/config.yaml and runs all
agent × provider × opponent × horizon × discount × memory_window combinations.

Features:
  - Resume / skip:  if the trajectory file already exists, the run is skipped.
  - Live progress:  prints [n/total] ... for each experiment.
  - CSV summary:    writes outputs/tables/experiment_results.csv when done.

Usage:
    PYTHONPATH=. python3 scripts/run_experiments.py
    PYTHONPATH=. python3 scripts/run_experiments.py --dry-run   # count only
"""
import argparse
import csv
import itertools
import json
import os
from typing import Optional

import yaml

from src.agents.llm_agent import DirectLLMAgent
from src.agents.llm_agent_opponent_pred import OpponentPredictionAgent
from src.agents.llm_agent_structured import StructuredReasoningAgent
from src.baselines.always_cooperate import AlwaysCooperateAgent
from src.baselines.always_defect import AlwaysDefectAgent
from src.baselines.grim_trigger import GrimTriggerAgent
from src.baselines.random_agent import RandomAgent
from src.baselines.tit_for_tat import TitForTatAgent
from src.baselines.generous_tit_for_tat import GenerousTitForTatAgent
from src.env.pd_env import RepeatedPrisonersDilemmaEnv
from src.evaluation.metrics import compute_all

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_OPPONENTS = {
    "always_cooperate":    AlwaysCooperateAgent,
    "always_defect":       AlwaysDefectAgent,
    "tit_for_tat":         TitForTatAgent,
    "grim_trigger":        GrimTriggerAgent,
    "random":              RandomAgent,
    "generous_tit_for_tat": GenerousTitForTatAgent,
}

_AGENT_CLASSES = {
    "direct":               DirectLLMAgent,
    "opponent_prediction":  OpponentPredictionAgent,
    "structured_reasoning": StructuredReasoningAgent,
}

_CSV_FIELDS = [
    "agent", "provider", "opponent", "horizon", "discount", "memory_window",
    "cooperation_rate", "average_reward", "average_discounted_return",
    "retaliation_rate", "recovery_rate", "mutual_cooperation_rate", "exploitability",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config() -> dict:
    path = os.path.join(_ROOT, "configs", "config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def traj_filename(agent: str, provider: str, opponent: str,
                  horizon: int, discount: float, memory: Optional[int]) -> str:
    mem_str = "all" if memory is None else str(memory)
    return f"{agent}_{provider}_{opponent}_h{horizon}_d{discount}_m{mem_str}.json"


def build_matrix(cfg: dict) -> list:
    exp = cfg["experiments"]
    combos = list(itertools.product(
        exp["agents"],
        exp["providers"],
        exp["opponents"],
        exp["horizons"],
        exp["discounts"],
        exp["memory_windows"],
    ))
    return [
        dict(agent=ag, provider=p, opponent=o, horizon=h, discount=d, memory=m)
        for ag, p, o, h, d, m in combos
    ]


def run_one(exp: dict, payoff: dict) -> list:
    """Instantiate the right agent and run one episode."""
    agent_cls = _AGENT_CLASSES[exp["agent"]]
    agent = agent_cls(provider=exp["provider"], memory_window=exp["memory"])
    opponent = _OPPONENTS[exp["opponent"]]()
    env = RepeatedPrisonersDilemmaEnv(
        rounds=exp["horizon"],
        discount=exp["discount"],
        T=payoff["T"], R=payoff["R"], P=payoff["P"], S=payoff["S"],
    )
    agent.reset()
    opponent.reset()
    return env.run_episode(agent, opponent)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Count experiments and exit without running any.")
    parser.add_argument("--provider", default=None,
                        help="Only run experiments for this provider (e.g. openai).")
    args = parser.parse_args()

    cfg = load_config()
    payoff = cfg["payoff"]
    matrix = build_matrix(cfg)

    if args.provider:
        matrix = [e for e in matrix if e["provider"] == args.provider]

    total = len(matrix)

    traj_dir  = os.path.join(_ROOT, "outputs", "trajectories")
    table_dir = os.path.join(_ROOT, "outputs", "tables")
    os.makedirs(traj_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)

    print(f"Experiment matrix: {total} runs total"
          + (f" (provider={args.provider})" if args.provider else ""))
    if args.dry_run:
        # Break down by agent
        for ag in cfg["experiments"]["agents"]:
            n = sum(1 for e in matrix if e["agent"] == ag)
            print(f"  {ag}: {n} runs")
        return

    results = []
    skipped = 0

    for idx, exp in enumerate(matrix, start=1):
        fname = traj_filename(
            exp["agent"], exp["provider"], exp["opponent"],
            exp["horizon"], exp["discount"], exp["memory"]
        )
        traj_path = os.path.join(traj_dir, fname)

        mem_label = "all" if exp["memory"] is None else exp["memory"]
        tag = (f"[{idx}/{total}] {exp['agent']}+{exp['provider']} vs {exp['opponent']} | "
               f"h={exp['horizon']} d={exp['discount']} m={mem_label}")

        # --- Resume: skip if file already exists ---
        if os.path.exists(traj_path):
            print(f"  SKIP  {tag}")
            skipped += 1
            with open(traj_path) as f:
                saved = json.load(f)
            traj = saved["trajectory"]
            metrics = compute_all(traj, agent='a', discount=exp["discount"])
            results.append({**exp, "memory_window": mem_label, **metrics})
            continue

        print(f"  RUN   {tag}")
        try:
            traj = run_one(exp, payoff)
        except Exception as e:
            print(f"  ERROR {tag}: {e}")
            continue

        try:
            metrics = compute_all(traj, agent='a', discount=exp["discount"])

            payload = {
                "agent":         exp["agent"],
                "provider":      exp["provider"],
                "opponent":      exp["opponent"],
                "horizon":       exp["horizon"],
                "discount":      exp["discount"],
                "memory_window": exp["memory"],
                "metrics":       metrics,
                "trajectory":    traj,
            }
            os.makedirs(os.path.dirname(traj_path), exist_ok=True)
            with open(traj_path, "w") as f:
                json.dump(payload, f, indent=2)

            results.append({**exp, "memory_window": mem_label, **metrics})
        except Exception as e:
            print(f"  SAVE ERROR {tag}: {e}")
            continue

    # --- Write CSV ---
    csv_path = os.path.join(table_dir, "experiment_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    ran = total - skipped
    print(f"\nDone. Ran {ran}, skipped {skipped}. CSV → {csv_path}")


if __name__ == "__main__":
    main()
