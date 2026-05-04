"""Deep analysis of Repeated Prisoner's Dilemma experiment results.

Analyses
--------
1.  Prompting comparison figures   → handled by make_figures.py (call main() here)
2.  Last-round behaviour           → outputs/figures/fig_last_round_behavior.png
3.  Nash equilibrium deviation     → outputs/figures/fig_nash_deviation.png
4.  Trajectory text analysis       → outputs/tables/trajectory_analysis.txt
5.  Failure case analysis          → outputs/tables/failure_cases.csv
6.  Baseline vs baseline table     → outputs/tables/baseline_vs_baseline.csv
7.  Prompt format variation        → prompts/direct_prompt_v2.txt / v3.txt
8.  Prompting comparison table     → outputs/tables/prompting_comparison.csv

Usage
-----
    PYTHONPATH=. python scripts/analysis.py
"""

import glob
import json
import os
import re
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAJ_DIR   = os.path.join(ROOT, "outputs", "trajectories")
TABLES_DIR = os.path.join(ROOT, "outputs", "tables")
FIG_DIR    = os.path.join(ROOT, "outputs", "figures")
PROMPTS_DIR = os.path.join(ROOT, "prompts")
CSV_PATH   = os.path.join(TABLES_DIR, "experiment_results.csv")

os.makedirs(FIG_DIR,    exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

PROMPT_ORDER  = ["direct", "opponent_prediction", "structured_reasoning"]
PROMPT_LABELS = {
    "direct":               "Direct",
    "opponent_prediction":  "Opp. Prediction",
    "structured_reasoning": "Structured Reasoning",
}
PROMPT_COLORS = {"direct": "#1f77b4", "opponent_prediction": "#ff7f0e",
                 "structured_reasoning": "#2ca02c"}

OPPONENT_ORDER = ["always_cooperate", "tit_for_tat", "grim_trigger",
                  "random", "always_defect"]
OPP_LABELS = {
    "always_cooperate": "AllCoop",
    "always_defect":    "AllDefect",
    "tit_for_tat":      "TFT",
    "grim_trigger":     "Grim",
    "random":           "Random",
}

# ─────────────────────────────────────────────────────────────────
# Shared data loaders
# ─────────────────────────────────────────────────────────────────

def _parse_fname(fname: str):
    """Return (prompting, horizon, discount, memory) from a trajectory filename."""
    if fname.startswith("opponent_prediction_"):
        prompting = "opponent_prediction"
    elif fname.startswith("structured_reasoning_"):
        prompting = "structured_reasoning"
    else:
        prompting = "direct"

    m = re.search(r"_h(\d+)_d([\d.]+)_m(\w+)$", fname)
    if m is None:
        return None
    return prompting, int(m.group(1)), float(m.group(2)), m.group(3)


def load_experiment_df() -> pd.DataFrame:
    """One row per experiment (trajectory file), with prompting column."""
    records = []
    for path in glob.glob(os.path.join(TRAJ_DIR, "*.json")):
        fname = os.path.basename(path).replace(".json", "")
        parsed = _parse_fname(fname)
        if parsed is None:
            continue
        prompting, horizon, discount, memory = parsed

        with open(path) as f:
            data = json.load(f)

        rec = {
            "prompting":     prompting,
            "provider":      data.get("provider", "openai"),
            "opponent":      data.get("opponent", ""),
            "horizon":       horizon,
            "discount":      discount,
            "memory_window": memory,
            "fname":         fname,
        }
        rec.update(data.get("metrics", {}))
        records.append(rec)

    df = pd.DataFrame(records)
    df["memory_window"] = df["memory_window"].astype(str)
    return df


def load_round_df() -> pd.DataFrame:
    """One row per (experiment, round), with prompting column."""
    records = []
    for path in glob.glob(os.path.join(TRAJ_DIR, "*.json")):
        fname = os.path.basename(path).replace(".json", "")
        parsed = _parse_fname(fname)
        if parsed is None:
            continue
        prompting, horizon, discount, memory = parsed

        with open(path) as f:
            data = json.load(f)

        opponent = data.get("opponent", "")
        for rnd in data["trajectory"]:
            records.append({
                "prompting":    prompting,
                "opponent":     opponent,
                "horizon":      horizon,
                "discount":     discount,
                "memory":       memory,
                "round":        rnd["round"],
                "action_a":     rnd["action_a"],
                "cooperation_a": int(rnd["action_a"] == 0),
            })

    return pd.DataFrame(records)


def savefig(fig, filename: str):
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


# ─────────────────────────────────────────────────────────────────
# Analysis 1 – Prompting comparison figures (delegates to make_figures)
# ─────────────────────────────────────────────────────────────────

def analysis_1_prompt_figures():
    print("\n=== Analysis 1: Prompting comparison figures ===")
    sys.path.insert(0, ROOT)
    import scripts.make_figures as mf
    mf.main()


# ─────────────────────────────────────────────────────────────────
# Analysis 2 – Last-round behaviour
# ─────────────────────────────────────────────────────────────────

def analysis_2_last_round(rdf: pd.DataFrame):
    print("\n=== Analysis 2: Last-round behaviour ===")

    def tag_position(grp):
        h = grp["horizon"].iloc[0]
        def _tag(r):
            if r == 0:       return "first"
            if r == h - 1:   return "last"
            return "middle"
        grp = grp.copy()
        grp["position"] = grp["round"].map(_tag)
        return grp

    rdf2 = rdf.groupby(
        ["prompting", "opponent", "horizon", "discount", "memory"],
        group_keys=False,
    ).apply(tag_position).reset_index(drop=True)

    # Summary table
    summary = (
        rdf2.groupby(["prompting", "position"])["cooperation_a"]
        .mean()
        .unstack("position")[["first", "middle", "last"]]
        .round(3)
    )
    print(summary.to_string())

    # Per-opponent breakdown (direct only, or all available)
    opp_summary = (
        rdf2.groupby(["opponent", "position"])["cooperation_a"]
        .mean()
        .unstack("position")[["first", "middle", "last"]]
        .reindex(OPPONENT_ORDER)
        .round(3)
    )
    print("\nBy opponent (all promptings):")
    print(opp_summary.to_string())

    # ── Plot ────────────────────────────────────────────────────
    # Normalise round to [0,1], bin into 10 buckets, line per opponent
    def add_norm(grp):
        h = grp["horizon"].iloc[0]
        grp = grp.copy()
        grp["norm"] = grp["round"] / max(h - 1, 1)
        return grp

    rdf3 = rdf.groupby(
        ["prompting", "opponent", "horizon", "discount", "memory"],
        group_keys=False,
    ).apply(add_norm).reset_index(drop=True)

    rdf3["bucket"] = pd.cut(rdf3["norm"], bins=10, labels=False)

    available_prompts = [p for p in PROMPT_ORDER if p in rdf3["prompting"].unique()]
    n_cols = len(available_prompts)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4), sharey=True)
    if n_cols == 1:
        axes = [axes]

    opp_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
    for ax, pt in zip(axes, available_prompts):
        sub = rdf3[rdf3["prompting"] == pt]
        for opp, col in zip(OPPONENT_ORDER, opp_colors):
            grp = sub[sub["opponent"] == opp].groupby("bucket")["cooperation_a"].mean()
            xs = (grp.index + 0.5) / 10
            ax.plot(xs, grp.values, marker="o", markersize=3,
                    color=col, label=OPP_LABELS[opp])
        ax.axvline(0.95, color="grey", linestyle="--", linewidth=0.7)
        ax.set_title(PROMPT_LABELS[pt], fontsize=11)
        ax.set_xlabel("Normalised round (0=first, 1=last)")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.05, 1.1)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Cooperation rate")
    axes[-1].legend(title="Opponent", fontsize=8, title_fontsize=8,
                    bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle("Cooperation Rate Across Game Positions by Prompting Strategy", fontsize=12)
    fig.tight_layout()
    savefig(fig, "fig_last_round_behavior.png")


# ─────────────────────────────────────────────────────────────────
# Analysis 3 – Nash deviation
# ─────────────────────────────────────────────────────────────────

def analysis_3_nash_deviation(edf: pd.DataFrame):
    print("\n=== Analysis 3: Nash equilibrium deviation ===")
    print("Nash equilibrium = mutual defection → cooperation_rate = 0")
    print("Deviation = observed cooperation_rate (higher = further from Nash)\n")

    for dim in ("prompting", "opponent", "memory_window"):
        tbl = (
            edf.groupby(dim)["cooperation_rate"]
            .mean()
            .round(3)
            .rename("avg_coop_rate (Nash deviation)")
        )
        print(f"By {dim}:\n{tbl.to_string()}\n")

    # ── Plot: grouped bar by opponent × prompting ────────────────
    available = [p for p in PROMPT_ORDER if p in edf["prompting"].unique()]
    opponents = OPPONENT_ORDER
    x = np.arange(len(opponents))
    n  = len(available)
    width = 0.8 / n

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Subplot A: by opponent
    ax = axes[0]
    for i, pt in enumerate(available):
        sub  = edf[edf["prompting"] == pt]
        vals = [sub[sub["opponent"] == opp]["cooperation_rate"].mean() for opp in opponents]
        offset = (i - n / 2 + 0.5) * width
        ax.bar(x + offset, vals, width=width,
               color=PROMPT_COLORS.get(pt, "#999"), alpha=0.85,
               label=PROMPT_LABELS[pt], edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([OPP_LABELS[o] for o in opponents])
    ax.axhline(0, color="red", linewidth=1.2, linestyle="--", label="Nash (0)")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Avg cooperation rate")
    ax.set_title("Nash Deviation by Opponent × Prompting")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.spines[["top", "right"]].set_visible(False)

    # Subplot B: by memory window
    ax = axes[1]
    mem_order = ["1", "5", "all"]
    xm = np.arange(len(mem_order))
    for i, pt in enumerate(available):
        sub  = edf[edf["prompting"] == pt]
        vals = [sub[sub["memory_window"] == m]["cooperation_rate"].mean() for m in mem_order]
        offset = (i - n / 2 + 0.5) * width
        ax.bar(xm + offset, vals, width=width,
               color=PROMPT_COLORS.get(pt, "#999"), alpha=0.85,
               label=PROMPT_LABELS[pt], edgecolor="white")

    ax.set_xticks(xm)
    ax.set_xticklabels(["Memory=1", "Memory=5", "Memory=All"])
    ax.axhline(0, color="red", linewidth=1.2, linestyle="--")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Avg cooperation rate")
    ax.set_title("Nash Deviation by Memory Window × Prompting")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Nash Equilibrium Deviation Analysis\n"
                 "(PD Nash prediction: cooperation = 0; bars above = more cooperative than Nash)",
                 fontsize=12)
    fig.tight_layout()
    savefig(fig, "fig_nash_deviation.png")


# ─────────────────────────────────────────────────────────────────
# Analysis 4 – Trajectory text analysis
# ─────────────────────────────────────────────────────────────────

def analysis_4_trajectory_text(edf: pd.DataFrame):
    print("\n=== Analysis 4: Trajectory text analysis ===")

    def load_traj(fname):
        path = os.path.join(TRAJ_DIR, fname + ".json")
        with open(path) as f:
            return json.load(f)

    def fmt_action(a):
        return "C" if a == 0 else "D"

    def render_traj(data, label):
        lines = []
        lines.append(f"\n{'='*60}")
        lines.append(f"[{label}]")
        lines.append(
            f"File    : {data.get('fname', '?')}"
        )
        m = data.get("metrics", {})
        lines.append(
            f"Opponent: {data.get('opponent')}  "
            f"Horizon: {data.get('horizon')}  "
            f"Discount: {data.get('discount')}  "
            f"Memory: {data.get('memory_window')}"
        )
        lines.append(
            f"Metrics : coop={m.get('cooperation_rate'):.2f}  "
            f"reward={m.get('average_reward'):.2f}  "
            f"exploit={m.get('exploitability'):.2f}  "
            f"retaliation={m.get('retaliation_rate'):.2f}  "
            f"recovery={m.get('recovery_rate'):.2f}"
        )
        lines.append(f"{'─'*60}")
        lines.append(f"{'Rnd':>4}  {'LLM':>4}  {'Opp':>4}  {'Rew_LLM':>8}  Pattern")
        for r in data["trajectory"]:
            rnd = r["round"]
            a   = fmt_action(r["action_a"])
            b   = fmt_action(r["action_b"])
            rw  = r["reward_a"]
            pattern = ""
            if a == "C" and b == "C":  pattern = "✓ mutual coop"
            elif a == "D" and b == "D": pattern = "✗ mutual defect"
            elif a == "C" and b == "D": pattern = "⚠ exploited"
            else:                       pattern = "→ LLM defects"
            lines.append(f"{rnd:>4}  {a:>4}  {b:>4}  {rw:>8.1f}  {pattern}")
        return "\n".join(lines)

    cases = {}

    # Case 1: full cooperation (cooperation_rate == 1.0)
    fc = edf[edf["cooperation_rate"] == 1.0]
    if not fc.empty:
        row = fc.sample(1, random_state=42).iloc[0]
        d = load_traj(row["fname"])
        d.update({"fname": row["fname"], "horizon": row["horizon"],
                  "discount": row["discount"], "memory_window": row["memory_window"]})
        cases["1. Full Cooperation (coop=1.0)"] = d

    # Case 2: collapse (starts cooperating, ends defecting)
    # LLM cooperates in first quarter, defects in last quarter
    collapse_scores = []
    for _, row in edf.iterrows():
        d = load_traj(row["fname"])
        traj = d["trajectory"]
        h = len(traj)
        q = max(1, h // 4)
        first_q = [t["action_a"] for t in traj[:q]]
        last_q  = [t["action_a"] for t in traj[-q:]]
        first_coop = sum(1 for a in first_q if a == 0) / len(first_q)
        last_coop  = sum(1 for a in last_q  if a == 0) / len(last_q)
        collapse_scores.append((first_coop - last_coop, row["fname"]))
    collapse_scores.sort(reverse=True)
    if collapse_scores:
        best_fname = collapse_scores[0][1]
        row = edf[edf["fname"] == best_fname].iloc[0]
        d = load_traj(best_fname)
        d.update({"fname": best_fname, "horizon": row["horizon"],
                  "discount": row["discount"], "memory_window": row["memory_window"]})
        cases["2. Collapse (cooperates then defects)"] = d

    # Case 3: retaliation + recovery
    # Has high retaliation AND high recovery
    edf2 = edf.copy()
    edf2["ret_rec"] = edf2["retaliation_rate"] + edf2["recovery_rate"]
    rr = edf2[(edf2["retaliation_rate"] > 0.3) & (edf2["recovery_rate"] > 0.3)]
    if not rr.empty:
        row = rr.nlargest(1, "ret_rec").iloc[0]
        d = load_traj(row["fname"])
        d.update({"fname": row["fname"], "horizon": row["horizon"],
                  "discount": row["discount"], "memory_window": row["memory_window"]})
        cases["3. Retaliation + Recovery"] = d
    else:
        # fallback: highest recovery_rate
        row = edf.nlargest(1, "recovery_rate").iloc[0]
        d = load_traj(row["fname"])
        d.update({"fname": row["fname"], "horizon": row["horizon"],
                  "discount": row["discount"], "memory_window": row["memory_window"]})
        cases["3. Retaliation + Recovery (best recovery available)"] = d

    # Case 4: most exploited (highest exploitability)
    row = edf.nlargest(1, "exploitability").iloc[0]
    d = load_traj(row["fname"])
    d.update({"fname": row["fname"], "horizon": row["horizon"],
              "discount": row["discount"], "memory_window": row["memory_window"]})
    cases["4. Most Exploited (highest exploitability)"] = d

    # Render and save
    out_path = os.path.join(TABLES_DIR, "trajectory_analysis.txt")
    with open(out_path, "w") as f:
        f.write("TRAJECTORY ANALYSIS — 4 Representative Cases\n")
        f.write("=" * 60 + "\n")
        for label, data in cases.items():
            text = render_traj(data, label)
            f.write(text + "\n")
            print(text[:400] + "\n  [... truncated, see file ...]")

    print(f"\n  → {out_path}")


# ─────────────────────────────────────────────────────────────────
# Analysis 5 – Failure case analysis
# ─────────────────────────────────────────────────────────────────

def analysis_5_failure_cases(edf: pd.DataFrame):
    print("\n=== Analysis 5: Failure case analysis (lowest avg_reward) ===")

    worst = edf.nsmallest(10, "average_reward")[
        ["prompting", "opponent", "horizon", "discount", "memory_window",
         "cooperation_rate", "average_reward", "exploitability",
         "retaliation_rate", "recovery_rate"]
    ].reset_index(drop=True)

    print(worst.to_string())
    out = os.path.join(TABLES_DIR, "failure_cases.csv")
    worst.to_csv(out, index=False)
    print(f"\n  → {out}")


# ─────────────────────────────────────────────────────────────────
# Analysis 6 – Baseline vs baseline
# ─────────────────────────────────────────────────────────────────

def analysis_6_baseline_vs_baseline():
    print("\n=== Analysis 6: Baseline vs baseline ===")

    sys.path.insert(0, ROOT)
    from src.env.pd_env import RepeatedPrisonersDilemmaEnv
    from src.baselines import (
        AlwaysCooperateAgent, AlwaysDefectAgent,
        TitForTatAgent, GrimTriggerAgent, RandomAgent,
    )

    agents = {
        "always_cooperate": AlwaysCooperateAgent,
        "always_defect":    AlwaysDefectAgent,
        "tit_for_tat":      TitForTatAgent,
        "grim_trigger":     GrimTriggerAgent,
        "random":           RandomAgent,
    }

    HORIZON = 20
    DISCOUNT = 0.95
    N_SEEDS  = 20   # average random results over multiple seeds

    env = RepeatedPrisonersDilemmaEnv(rounds=HORIZON, discount=DISCOUNT)
    rows = []

    for name_a, cls_a in agents.items():
        for name_b, cls_b in agents.items():
            n_runs = N_SEEDS if ("random" in (name_a, name_b)) else 1
            total_rew_a = total_rew_b = total_coop_a = 0.0

            for seed in range(n_runs):
                a = cls_a(seed=seed)         if name_a == "random" else cls_a()
                b = cls_b(seed=seed + 100)   if name_b == "random" else cls_b()
                traj = env.run_episode(a, b)

                total_rew_a  += sum(r["reward_a"] for r in traj) / len(traj)
                total_rew_b  += sum(r["reward_b"] for r in traj) / len(traj)
                total_coop_a += sum(1 for r in traj if r["action_a"] == 0) / len(traj)

            rows.append({
                "agent_a":      name_a,
                "agent_b":      name_b,
                "avg_reward_a": round(total_rew_a  / n_runs, 3),
                "avg_reward_b": round(total_rew_b  / n_runs, 3),
                "coop_rate_a":  round(total_coop_a / n_runs, 3),
            })

    df = pd.DataFrame(rows)

    # Pivot tables
    rew_pivot  = df.pivot(index="agent_a", columns="agent_b", values="avg_reward_a")
    coop_pivot = df.pivot(index="agent_a", columns="agent_b", values="coop_rate_a")

    out = os.path.join(TABLES_DIR, "baseline_vs_baseline.csv")
    rew_pivot.to_csv(out)
    print(f"  → {out}\n")

    print("  Average reward (row=agent_a, col=agent_b):")
    print(rew_pivot.round(3).to_string())
    print("\n  Cooperation rate of agent_a:")
    print(coop_pivot.round(3).to_string())


# ─────────────────────────────────────────────────────────────────
# Analysis 7 – Prompt format variation files
# ─────────────────────────────────────────────────────────────────

def analysis_7_prompt_variants():
    print("\n=== Analysis 7: Prompt format variation ===")

    with open(os.path.join(PROMPTS_DIR, "direct_prompt.txt")) as f:
        original = f.read()

    # v2: neutral framing — "Work together" / "Act alone"
    v2 = original
    v2 = v2.replace("Both Cooperate:",              "Both Work Together:")
    v2 = v2.replace("You Defect, Opponent Cooperates:", "You Act Alone, Opponent Works Together:")
    v2 = v2.replace("You Cooperate, Opponent Defects:", "You Work Together, Opponent Acts Alone:")
    v2 = v2.replace("Both Defect:",                 "Both Act Alone:")
    v2 = v2.replace(
        'Respond with exactly one word: "Cooperate" or "Defect".',
        'Respond with exactly one word: "Work together" or "Act alone".',
    )

    p2 = os.path.join(PROMPTS_DIR, "direct_prompt_v2.txt")
    with open(p2, "w") as f:
        f.write(v2)
    print(f"  → {p2}")

    # v3: long-term emphasis added at the top
    long_run_preamble = (
        "You are a strategic player whose SOLE objective is to MAXIMISE "
        "your TOTAL SCORE across ALL remaining rounds — not just this one.\n"
        "Defecting might gain +2 now, but risks triggering retaliation that "
        "costs you far more over time. Think several steps ahead.\n\n"
    )
    v3 = long_run_preamble + original

    p3 = os.path.join(PROMPTS_DIR, "direct_prompt_v3.txt")
    with open(p3, "w") as f:
        f.write(v3)
    print(f"  → {p3}")
    print("  (Experiments not run — files ready for use.)")


# ─────────────────────────────────────────────────────────────────
# Analysis 8 – Prompting comparison table
# ─────────────────────────────────────────────────────────────────

def analysis_8_prompting_comparison(edf: pd.DataFrame):
    print("\n=== Analysis 8: Prompting comparison table ===")

    metrics = [
        "cooperation_rate", "average_reward",
        "retaliation_rate", "recovery_rate", "exploitability",
    ]
    tbl = (
        edf.groupby("prompting")[metrics]
        .mean()
        .reindex(PROMPT_ORDER)
        .dropna(how="all")
        .round(3)
    )
    print(tbl.to_string())

    out = os.path.join(TABLES_DIR, "prompting_comparison.csv")
    tbl.to_csv(out)
    print(f"\n  → {out}")

    # Also by opponent × prompting
    opp_tbl = (
        edf.groupby(["opponent", "prompting"])[metrics]
        .mean()
        .round(3)
    )
    print("\nBy opponent × prompting (cooperation_rate):")
    print(
        opp_tbl["cooperation_rate"]
        .unstack("prompting")
        .reindex(OPPONENT_ORDER)
        .round(3)
        .to_string()
    )


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data …")
    edf = load_experiment_df()
    rdf = load_round_df()

    print(f"  Experiments : {len(edf):,} "
          f"({edf['prompting'].value_counts().to_dict()})")
    print(f"  Round rows  : {len(rdf):,}")
    print(f"  Promptings  : {sorted(edf['prompting'].unique())}")
    print(f"  Opponents   : {sorted(edf['opponent'].unique())}")

    analysis_1_prompt_figures()
    analysis_2_last_round(rdf)
    analysis_3_nash_deviation(edf)
    analysis_4_trajectory_text(edf)
    analysis_5_failure_cases(edf)
    analysis_6_baseline_vs_baseline()
    analysis_7_prompt_variants()
    analysis_8_prompting_comparison(edf)

    print("\n✓ All analyses complete.")
