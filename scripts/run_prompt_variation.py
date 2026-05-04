"""Prompt format variation experiment for Direct LLM Agent.

Compares three versions of the direct prompt:
  v1 – original direct_prompt.txt
  v2 – neutral framing ("Work together" / "Act alone")
  v3 – long-term emphasis preamble added

Fixed conditions: horizon=20, discount=0.95, memory=all, provider=openai
Opponents tested: always_cooperate, always_defect, tit_for_tat, grim_trigger, random

v1 results are read from existing trajectory files (no re-running).
v2 and v3 are run fresh.

Outputs:
    outputs/tables/prompt_variation_results.csv
    outputs/figures/multi_model/fig_prompt_variation.png

Usage:
    PYTHONPATH=. python scripts/run_prompt_variation.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agents.base_agent import BaseAgent
from src.utils.llm_client import chat
from src.baselines import (
    AlwaysCooperateAgent, AlwaysDefectAgent,
    TitForTatAgent, GrimTriggerAgent, RandomAgent,
)

# ─────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAJ_DIR   = os.path.join(ROOT, "outputs", "trajectories")
TABLES_DIR = os.path.join(ROOT, "outputs", "tables")
FIG_DIR    = os.path.join(ROOT, "outputs", "figures", "multi_model")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def _load_prompt(filename: str) -> str:
    path = os.path.join(ROOT, "prompts", filename)
    with open(path) as f:
        return f.read()


# ─────────────────────────────────────────────────────────────────
# Prompt-variant DirectLLMAgent
# ─────────────────────────────────────────────────────────────────
_ACTION_LABELS = {0: "Cooperate", 1: "Defect"}


def _format_history(history: list) -> str:
    if not history:
        return "(No previous rounds.)"
    lines = []
    for i, r in enumerate(history, start=1):
        my = _ACTION_LABELS[r["my_action"]]
        opp = _ACTION_LABELS[r["opp_action"]]
        pts = int(r["my_reward"])
        word = "point" if pts == 1 else "points"
        lines.append(f"Round {i}: You played {my}, Opponent played {opp}, You got {pts} {word}.")
    return "\n".join(lines)


def _parse_action(response: str) -> int:
    text = response.strip().lower()
    if "defect" in text or "act alone" in text:
        return 1
    return 0   # default Cooperate / Work together


class PromptVariantAgent(BaseAgent):
    """Direct LLM agent with a custom prompt template."""

    def __init__(self, prompt_template: str, provider: str = "openai",
                 temperature: float = 0.0):
        super().__init__("prompt_variant_agent")
        self.template = prompt_template
        self.provider = provider
        self.temperature = temperature

    def act(self, history: list, player_id: int = None) -> int:
        history_text = _format_history(history)
        prompt = self.template.format(history=history_text)
        response = chat(
            messages=[{"role": "user", "content": prompt}],
            provider=self.provider,
            temperature=self.temperature,
        )
        return _parse_action(response)


# ─────────────────────────────────────────────────────────────────
# Opponents
# ─────────────────────────────────────────────────────────────────
OPPONENTS = {
    "always_cooperate": AlwaysCooperateAgent,
    "always_defect":    AlwaysDefectAgent,
    "tit_for_tat":      TitForTatAgent,
    "grim_trigger":     GrimTriggerAgent,
    "random":           RandomAgent,
}

HORIZON   = 20
DISCOUNT  = 0.95
PAYOFF    = {"T": 5, "R": 3, "P": 1, "S": 0}


def _get_reward(a: int, b: int):
    T, R, P, S = PAYOFF["T"], PAYOFF["R"], PAYOFF["P"], PAYOFF["S"]
    if a == 0 and b == 0: return R, R
    if a == 1 and b == 0: return T, S
    if a == 0 and b == 1: return S, T
    return P, P


def run_episode(agent, opponent_cls):
    opp = opponent_cls()
    history_a, history_b = [], []
    traj = []
    for rnd in range(HORIZON):
        action_a = agent.act(history_a)
        action_b = opp.act(history_b)
        ra, rb = _get_reward(action_a, action_b)
        history_a.append({"my_action": action_a, "opp_action": action_b, "my_reward": ra})
        history_b.append({"my_action": action_b, "opp_action": action_a, "my_reward": rb})
        traj.append({"round": rnd, "action_a": action_a, "action_b": action_b,
                     "reward_a": ra, "reward_b": rb})
    return traj


def compute_metrics(traj):
    n = len(traj)
    coop = sum(1 for r in traj if r["action_a"] == 0) / n
    avg_rew = sum(r["reward_a"] for r in traj) / n
    disc_ret = sum(r["reward_a"] * (DISCOUNT ** r["round"]) for r in traj) / n

    retaliation = 0
    retaliation_denom = 0
    recovery = 0
    recovery_denom = 0
    exploited = 0
    for i in range(1, n):
        if traj[i-1]["action_b"] == 1:          # opponent defected last round
            retaliation_denom += 1
            if traj[i]["action_a"] == 1:
                retaliation += 1
        if traj[i-1]["action_a"] == 1 and traj[i-1]["action_b"] == 1:  # mutual defect
            recovery_denom += 1
            if traj[i]["action_a"] == 0:
                recovery += 1
        if traj[i]["action_a"] == 0 and traj[i]["action_b"] == 1:
            exploited += 1

    return {
        "cooperation_rate":           round(coop, 4),
        "average_reward":             round(avg_rew, 4),
        "average_discounted_return":  round(disc_ret, 4),
        "retaliation_rate":           round(retaliation / retaliation_denom, 4) if retaliation_denom else 0.0,
        "recovery_rate":              round(recovery / recovery_denom, 4) if recovery_denom else 0.0,
        "exploitability":             round(exploited / n, 4),
    }


# ─────────────────────────────────────────────────────────────────
# Read v1 from existing data
# ─────────────────────────────────────────────────────────────────
def read_v1_from_existing():
    rows = []
    for opp_name in OPPONENTS:
        path = os.path.join(
            TRAJ_DIR,
            f"direct_openai_{opp_name}_h{HORIZON}_d{DISCOUNT}_mall.json"
        )
        if not os.path.exists(path):
            print(f"  [WARN] v1 file missing: {path}")
            continue
        with open(path) as f:
            data = json.load(f)
        m = data.get("metrics", {})
        rows.append({
            "prompt_version": "v1_original",
            "opponent":        opp_name,
            "cooperation_rate":          m.get("cooperation_rate", 0),
            "average_reward":            m.get("average_reward", 0),
            "average_discounted_return": m.get("average_discounted_return", 0),
            "retaliation_rate":          m.get("retaliation_rate", 0),
            "recovery_rate":             m.get("recovery_rate", 0),
            "exploitability":            m.get("exploitability", 0),
        })
        print(f"  v1 read: {opp_name}  coop={m.get('cooperation_rate'):.2f}")
    return rows


# ─────────────────────────────────────────────────────────────────
# Run v2 / v3
# ─────────────────────────────────────────────────────────────────
def run_new_variants(prompt_name: str, template: str):
    rows = []
    agent = PromptVariantAgent(prompt_template=template, provider="openai")
    for opp_name, opp_cls in OPPONENTS.items():
        print(f"  Running {prompt_name} vs {opp_name} …", flush=True)
        traj = run_episode(agent, opp_cls)
        m = compute_metrics(traj)
        rows.append({
            "prompt_version": prompt_name,
            "opponent":        opp_name,
            **m,
        })
        print(f"    coop={m['cooperation_rate']:.2f}  reward={m['average_reward']:.2f}")
    return rows


# ─────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────
OPP_LABELS = {
    "always_cooperate": "AllCoop",
    "always_defect":    "AllDefect",
    "tit_for_tat":      "TFT",
    "grim_trigger":     "Grim",
    "random":           "Random",
}
VERSION_LABELS = {
    "v1_original":   "v1 Original",
    "v2_neutral":    "v2 Neutral\n(Work/Act alone)",
    "v3_longterm":   "v3 Long-term\n(MAXIMISE preamble)",
}
VERSION_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def make_figure(df: pd.DataFrame):
    opponents = list(OPPONENTS.keys())
    versions  = ["v1_original", "v2_neutral", "v3_longterm"]
    x = np.arange(len(opponents))
    n = len(versions)
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, ver in enumerate(versions):
        sub  = df[df["prompt_version"] == ver]
        vals = [sub[sub["opponent"] == opp]["cooperation_rate"].values
                for opp in opponents]
        vals = [v[0] if len(v) > 0 else float("nan") for v in vals]
        offset = (i - n / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width=width,
                      color=VERSION_COLORS[i], alpha=0.85,
                      label=VERSION_LABELS[ver], edgecolor="white")
        for bar, val in zip(bars, vals):
            if not (val != val):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([OPP_LABELS[o] for o in opponents])
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("Opponent", fontsize=12)
    ax.set_ylabel("Cooperation Rate", fontsize=12)
    ax.set_title(
        "Prompt Format Variation: Cooperation Rate by Opponent\n"
        "Direct Agent | OpenAI | horizon=20 | discount=0.95 | memory=all",
        fontsize=11,
    )
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1.5,
               label="0.5 reference (random baseline)", zorder=0)
    ax.legend(title="Prompt Version", fontsize=9, title_fontsize=9,
              loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = os.path.join(FIG_DIR, "fig_prompt_variation.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Prompt Variation Experiment")
    print(f"  Opponents : {list(OPPONENTS.keys())}")
    print(f"  Conditions: horizon={HORIZON}, discount={DISCOUNT}, memory=all, provider=openai\n")

    # Confirm prompt diffs
    v2 = _load_prompt("direct_prompt_v2.txt")
    v3 = _load_prompt("direct_prompt_v3.txt")
    print("v2 vs v1: neutral framing (Work together / Act alone)")
    print("v3 vs v1: long-term emphasis preamble prepended\n")

    all_rows = []

    # v1: read from existing data
    print("=== v1 (original): reading existing data ===")
    all_rows += read_v1_from_existing()

    # v2: run new
    print("\n=== v2 (neutral framing): running new experiments ===")
    all_rows += run_new_variants("v2_neutral", v2)

    # v3: run new
    print("\n=== v3 (long-term emphasis): running new experiments ===")
    all_rows += run_new_variants("v3_longterm", v3)

    df = pd.DataFrame(all_rows)

    # Save CSV
    out_csv = os.path.join(TABLES_DIR, "prompt_variation_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n  → {out_csv}")

    # Summary table
    print("\n=== Cooperation Rate Summary ===")
    pivot = df.pivot(index="opponent", columns="prompt_version",
                     values="cooperation_rate")
    print(pivot.round(3).to_string())

    print("\n=== Average Reward Summary ===")
    pivot_rew = df.pivot(index="opponent", columns="prompt_version",
                         values="average_reward")
    print(pivot_rew.round(3).to_string())

    # Figure
    print("\n=== Generating figure ===")
    make_figure(df)

    print("\n✓ Prompt variation experiment complete.")
