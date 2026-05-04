"""Generate analysis figures from experiment_results.csv.

Outputs (saved to outputs/figures/):
    fig1_coop_by_prompt.png      - cooperation rate per opponent × prompting strategy
    fig2_memory_by_prompt.png    - avg reward vs memory window, split by prompting
    fig3_horizon_by_prompt.png   - avg discounted return vs horizon, split by prompting
    fig4_discount_by_prompt.png  - avg discounted return vs discount, split by prompting

    multi_model/fig9_model_profile_heatmap.png   - behavioral profile heatmap (per-column normalised)
    multi_model/fig10_crossplay_reward.png        - LLM cross-play avg reward heatmap (per prompting)
    multi_model/fig11_crossplay_coop.png          - LLM cross-play cooperation rate heatmap (per prompting)
"""
import glob
import json
import os
import re

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CSV_PATH  = os.path.join(_ROOT, "outputs", "tables", "experiment_results.csv")
_FIG_DIR    = os.path.join(_ROOT, "outputs", "figures")
_MM_FIG_DIR = os.path.join(_ROOT, "outputs", "figures", "multi_model")

_OPPONENT_ORDER = [
    "always_cooperate",
    "tit_for_tat",
    "generous_tit_for_tat",
    "grim_trigger",
    "random",
    "always_defect",
]
_OPPONENT_LABELS = {
    "always_cooperate":     "AllCoop",
    "always_defect":        "AllDefect",
    "tit_for_tat":          "TFT",
    "generous_tit_for_tat": "GTFT",
    "grim_trigger":         "Grim",
    "random":               "Random",
}
_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B2", "#C44E52", "#937860"]

# ── Cross-play / radar constants ─────────────────────────────────────────────
_LLM_VS_LLM_DIR = os.path.join(_ROOT, "outputs", "trajectories", "llm_vs_llm")

_PROVIDER_LABELS = {
    "openai":    "GPT-4o-mini",
    "anthropic": "Claude Haiku",
    "gemini":    "Gemini 2.5 Flash-Lite",
    "deepseek":  "DeepSeek-V3",
    "mistral":   "Mistral-Large",
    "moonshot":  "Moonshot-v1",
}
_PROVIDER_ORDER = ["openai", "anthropic", "gemini", "deepseek", "mistral", "moonshot"]


_PROMPT_ORDER  = ["direct", "opponent_prediction", "structured_reasoning"]
_PROMPT_LABELS = {
    "direct":               "Direct",
    "opponent_prediction":  "Opp. Prediction",
    "structured_reasoning": "Structured Reasoning",
}
_PROMPT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
_PROMPT_STYLES = ["-", "--", ":"]

_TRAJ_DIR = os.path.join(_ROOT, "outputs", "trajectories")


def load_data() -> pd.DataFrame:
    df = pd.read_csv(_CSV_PATH)
    # Normalise memory_window: keep "all" as string, others as int-like string
    df["memory_window"] = df["memory_window"].astype(str)
    return df


def save(fig: plt.Figure, filename: str):
    os.makedirs(_FIG_DIR, exist_ok=True)
    path = os.path.join(_FIG_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {path}")


# ---------------------------------------------------------------------------
# Load trajectory-based dataset (with prompting column)
# ---------------------------------------------------------------------------

def load_traj_data() -> pd.DataFrame:
    """Build a per-experiment DataFrame from trajectory JSON files.

    Includes a 'prompting' column derived from the filename prefix.
    """
    records = []
    for path in glob.glob(os.path.join(_TRAJ_DIR, "*.json")):
        fname = os.path.basename(path).replace(".json", "")

        # Determine prompting prefix
        if fname.startswith("opponent_prediction_"):
            prompting = "opponent_prediction"
        elif fname.startswith("structured_reasoning_"):
            prompting = "structured_reasoning"
        else:
            prompting = "direct"

        # Extract h / d / m via regex (avoids confusion with opponent tokens)
        m = re.search(r"_h(\d+)_d([\d.]+)_m(\w+)$", fname)
        if m is None:
            continue
        horizon  = int(m.group(1))
        discount = float(m.group(2))
        memory   = m.group(3)

        with open(path) as f:
            data = json.load(f)

        rec = {
            "prompting":    prompting,
            "provider":     data.get("provider", "openai"),
            "opponent":     data.get("opponent", ""),
            "horizon":      horizon,
            "discount":     discount,
            "memory_window": memory,
        }
        rec.update(data.get("metrics", {}))
        records.append(rec)

    df = pd.DataFrame(records)
    df["memory_window"] = df["memory_window"].astype(str)
    return df


# ---------------------------------------------------------------------------
# Figs 1–4 _by_prompt variants
# ---------------------------------------------------------------------------

def fig1_by_prompt(df: pd.DataFrame):
    """Cooperation rate by opponent, one grouped bar cluster per prompting."""
    available = [p for p in _PROMPT_ORDER if p in df["prompting"].unique()]
    n = len(available)
    import numpy as np
    x = np.arange(len(_OPPONENT_ORDER))
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, pt in enumerate(available):
        sub = df[df["prompting"] == pt]
        vals = (
            sub.groupby("opponent")["cooperation_rate"]
            .mean()
            .reindex(_OPPONENT_ORDER)
        )
        offset = (i - n / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, vals.values, width=width,
            color=_PROMPT_COLORS[i], alpha=0.85,
            label=_PROMPT_LABELS[pt], edgecolor="white",
        )
        for bar, val in zip(bars, vals.values):
            if not (val != val):  # skip NaN
                ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([_OPPONENT_LABELS[o] for o in _OPPONENT_ORDER])
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("Opponent", fontsize=12)
    ax.set_ylabel("Cooperation Rate", fontsize=12)
    ax.set_title("LLM Agent Cooperation Rate by Opponent × Prompting Strategy", fontsize=12)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.legend(title="Prompting", fontsize=9, title_fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig1_coop_by_prompt.png")


def fig2_by_prompt(df: pd.DataFrame):
    """Memory ablation: avg_reward vs memory window, one subplot per prompting."""
    available = [p for p in _PROMPT_ORDER if p in df["prompting"].unique()]
    mem_order  = ["1", "5", "all"]
    mem_labels = {"1": "1", "5": "5", "all": "All"}

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4),
                             sharey=True)
    if len(available) == 1:
        axes = [axes]

    for ax, pt in zip(axes, available):
        sub = df[df["prompting"] == pt]
        for opp, color in zip(_OPPONENT_ORDER, _COLORS):
            vals = (
                sub[sub["opponent"] == opp]
                .groupby("memory_window")["average_reward"]
                .mean()
                .reindex(mem_order)
            )
            ax.plot([mem_labels[m] for m in mem_order], vals.values,
                    marker="o", linewidth=2, color=color,
                    label=_OPPONENT_LABELS[opp])
        ax.set_title(_PROMPT_LABELS[pt], fontsize=11)
        ax.set_xlabel("Memory Window")
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Average Reward per Round", fontsize=11)
    axes[-1].legend(title="Opponent", fontsize=8, title_fontsize=8,
                    bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle("Effect of Memory Window on Average Reward by Prompting Strategy", fontsize=12)
    fig.tight_layout()
    save(fig, "fig2_memory_by_prompt.png")


def fig3_by_prompt(df: pd.DataFrame):
    """Horizon sweep: avg_discounted_return vs horizon, one subplot per prompting."""
    available = [p for p in _PROMPT_ORDER if p in df["prompting"].unique()]
    horizons = sorted(df["horizon"].unique())

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4),
                             sharey=True)
    if len(available) == 1:
        axes = [axes]

    for ax, pt in zip(axes, available):
        sub = df[df["prompting"] == pt]
        for opp, color in zip(_OPPONENT_ORDER, _COLORS):
            vals = (
                sub[sub["opponent"] == opp]
                .groupby("horizon")["average_discounted_return"]
                .mean()
                .reindex(horizons)
            )
            ax.plot(horizons, vals.values, marker="o", linewidth=2,
                    color=color, label=_OPPONENT_LABELS[opp])
        ax.set_title(_PROMPT_LABELS[pt], fontsize=11)
        ax.set_xlabel("Horizon (rounds)")
        ax.set_xticks(horizons)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Avg Discounted Return", fontsize=11)
    axes[-1].legend(title="Opponent", fontsize=8, title_fontsize=8,
                    bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle("Effect of Horizon on Avg Discounted Return by Prompting Strategy", fontsize=12)
    fig.tight_layout()
    save(fig, "fig3_horizon_by_prompt.png")


def fig4_by_prompt(df: pd.DataFrame):
    """Discount sweep: avg_discounted_return vs discount, one subplot per prompting."""
    available = [p for p in _PROMPT_ORDER if p in df["prompting"].unique()]
    discounts = sorted(df["discount"].unique())

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4),
                             sharey=True)
    if len(available) == 1:
        axes = [axes]

    for ax, pt in zip(axes, available):
        sub = df[df["prompting"] == pt]
        for opp, color in zip(_OPPONENT_ORDER, _COLORS):
            vals = (
                sub[sub["opponent"] == opp]
                .groupby("discount")["average_discounted_return"]
                .mean()
                .reindex(discounts)
            )
            ax.plot(discounts, vals.values, marker="o", linewidth=2,
                    color=color, label=_OPPONENT_LABELS[opp])
        ax.set_title(_PROMPT_LABELS[pt], fontsize=11)
        ax.set_xlabel("Discount Factor (γ)")
        ax.set_xticks(discounts)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Avg Discounted Return", fontsize=11)
    axes[-1].legend(title="Opponent", fontsize=8, title_fontsize=8,
                    bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.suptitle("Effect of Discount Factor on Avg Discounted Return by Prompting Strategy",
                 fontsize=12)
    fig.tight_layout()
    save(fig, "fig4_discount_by_prompt.png")


# ---------------------------------------------------------------------------
# Cross-play heatmap helpers
# ---------------------------------------------------------------------------

def load_crossplay_data() -> pd.DataFrame:
    """Load LLM vs LLM trajectory files into a flat DataFrame.

    Returns columns: prompting, provider_a, provider_b,
                     avg_reward_a, coop_rate_a
    """
    rows = []
    pattern = os.path.join(_LLM_VS_LLM_DIR, "*.json")
    for path in sorted(glob.glob(pattern)):
        fname = os.path.basename(path)
        # filename: {prompting}_{provider_a}_vs_{prompting}_{provider_b}.json
        m = re.match(r"^(.+?)_(.+?)_vs_(.+?)_(.+?)\.json$", fname)
        if not m:
            continue
        prompting_a, prov_a, prompting_b, prov_b = m.groups()
        with open(path) as f:
            d = json.load(f)
        ma = d.get("metrics_a", {})
        rows.append({
            "prompting":   prompting_a,
            "provider_a":  prov_a,
            "provider_b":  prov_b,
            "avg_reward":  ma.get("average_reward", float("nan")),
            "coop_rate":   ma.get("cooperation_rate", float("nan")),
        })
    return pd.DataFrame(rows)


def _make_crossplay_matrix(df: pd.DataFrame, prompting: str,
                           metric: str) -> pd.DataFrame:
    sub = df[df["prompting"] == prompting]
    mat = sub.pivot(index="provider_a", columns="provider_b", values=metric)
    # reorder rows/cols to _PROVIDER_ORDER (keep only those present)
    order = [p for p in _PROVIDER_ORDER if p in mat.index]
    mat = mat.loc[order, order]
    mat.index   = [_PROVIDER_LABELS.get(p, p) for p in order]
    mat.columns = [_PROVIDER_LABELS.get(p, p) for p in order]
    return mat


def plot_crossplay_heatmap(df: pd.DataFrame, metric: str = "avg_reward",
                           save_path: str = None):
    """Draw one heatmap per prompting style and save side-by-side."""
    assert metric in ("avg_reward", "coop_rate")

    if metric == "avg_reward":
        cmap_colors = ["#E6F1FB", "#185FA5"]
        cbar_label  = "Avg Reward per Round"
        title_metric = "Average Reward per Round"
        fname_base  = "fig10_crossplay_reward"
        vmin, vmax  = 0.0, 5.0
    else:
        cmap_colors = ["#E1F5EE", "#0F6E56"]
        cbar_label  = "Cooperation Rate"
        title_metric = "Cooperation Rate"
        fname_base  = "fig11_crossplay_coop"
        vmin, vmax  = 0.0, 1.0

    cmap = mcolors.LinearSegmentedColormap.from_list("custom", cmap_colors)
    mid  = (vmin + vmax) / 2.0

    promptings = [p for p in _PROMPT_ORDER if p in df["prompting"].unique()]
    n = len(promptings)
    prompt_titles = {
        "direct":               "Direct",
        "opponent_prediction":  "Opp. Prediction",
        "structured_reasoning": "Structured Reasoning",
    }

    fig, axes = plt.subplots(1, n, figsize=(8 * n, 7.5))
    if n == 1:
        axes = [axes]

    for ax, prompting in zip(axes, promptings):
        mat = _make_crossplay_matrix(df, prompting, metric)
        vals = mat.values.astype(float)

        sns.heatmap(
            mat, ax=ax,
            cmap=cmap, vmin=vmin, vmax=vmax,
            linewidths=2, linecolor="white",
            annot=False,
            cbar=True,
            cbar_kws={"label": cbar_label, "shrink": 0.85},
        )

        # Custom cell annotations with adaptive text colour
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = vals[i, j]
                if np.isnan(v):
                    txt = "—"
                    color = "#888"
                else:
                    txt = f"{v:.2f}"
                    color = "#FFFFFF" if v > mid else "#2C2C2A"
                ax.text(j + 0.5, i + 0.5, txt,
                        ha="center", va="center",
                        fontsize=11, fontweight="bold", color=color)
                # diagonal: dashed border
                if i == j:
                    ax.add_patch(
                        plt.Rectangle((j, i), 1, 1, fill=False,
                                      edgecolor="#555", linewidth=1.5,
                                      linestyle="--", zorder=3)
                    )

        ax.set_title(
            f"LLM Cross-Play: {title_metric}\n"
            f"Prompting: {prompt_titles.get(prompting, prompting)}",
            fontsize=13, pad=12,
        )
        ax.set_xlabel("Column Player", fontsize=12, labelpad=8)
        ax.set_ylabel("Row Player",    fontsize=12, labelpad=8)
        ax.tick_params(axis="x", rotation=30, labelsize=10)
        ax.tick_params(axis="y", rotation=0,  labelsize=10)

    fig.tight_layout(pad=2.0)

    os.makedirs(_MM_FIG_DIR, exist_ok=True)
    out = save_path or os.path.join(_MM_FIG_DIR, f"{fname_base}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved → {out}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Behavioral profile data loader (shared by heatmap)
# ---------------------------------------------------------------------------

def load_radar_data(df: pd.DataFrame) -> dict:
    """Build per-provider behavioral profile from experiment_results.csv.

    Fixed slice: horizon=20, discount=0.95, memory=all.
    Returns dict: provider → {metric_key: value}
    """
    sub = df[
        (df["horizon"] == 20) &
        (df["discount"] == 0.95) &
        (df["memory_window"].astype(str) == "all")
    ].copy()

    numeric_cols = [
        "cooperation_rate", "average_reward",
        "retaliation_rate", "recovery_rate",
        "exploitability", "mutual_cooperation_rate",
    ]
    grp = sub.groupby("provider")[numeric_cols].mean()

    data = {}
    for prov in _PROVIDER_ORDER:
        if prov not in grp.index:
            continue
        r = grp.loc[prov]
        data[prov] = {
            "coop_rate":       float(r["cooperation_rate"]),
            "avg_reward_norm": float(r["average_reward"]) / 5.0,
            "retaliation":     float(r["retaliation_rate"]),
            "forgiveness":     float(r["recovery_rate"]),
            "robustness":      1.0 - float(r["exploitability"]),
            "reciprocity":     float(r["mutual_cooperation_rate"]),
        }
    return data


# ---------------------------------------------------------------------------
# Behavioral profile heatmap (per-column normalised)
# ---------------------------------------------------------------------------

_PROFILE_METRICS = [
    ("coop_rate",       "Cooperation\nRate"),
    ("avg_reward_norm", "Avg Reward\n(normalised)"),
    ("retaliation",     "Retaliation"),
    ("forgiveness",     "Forgiveness"),
    ("robustness",      "Robustness\n(1−Exploit)"),
    ("reciprocity",     "Reciprocity"),
]


def plot_model_profile_heatmap(data_dict: dict, save_path: str = None):
    """Per-column normalised heatmap: models × behavioral metrics.

    Color = relative rank within each column (min→max → light→dark).
    Cell text = actual (un-normalised) value.
    """
    metric_keys   = [k for k, _ in _PROFILE_METRICS]
    metric_labels = [lbl for _, lbl in _PROFILE_METRICS]
    model_order   = [p for p in _PROVIDER_ORDER if p in data_dict]
    model_labels  = [_PROVIDER_LABELS[p] for p in model_order]

    # Build raw matrix (models × metrics)
    raw = np.array([[data_dict[p].get(k, 0.0) for k in metric_keys]
                    for p in model_order], dtype=float)

    # Per-column min-max normalisation for colour only
    col_min = raw.min(axis=0)
    col_max = raw.max(axis=0)
    col_range = np.where(col_max - col_min > 1e-9, col_max - col_min, 1.0)
    norm = (raw - col_min) / col_range   # 0–1 per column

    n_models, n_metrics = raw.shape
    fig, ax = plt.subplots(figsize=(11, 5), facecolor="white")

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "profile_blue", ["#EEF4FB", "#1A5FA8"])

    im = ax.imshow(norm, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    # Cell text: actual value, adaptive colour
    for i in range(n_models):
        for j in range(n_metrics):
            v_norm = norm[i, j]
            v_raw  = raw[i, j]
            txt_color = "#FFFFFF" if v_norm > 0.55 else "#1A1A1A"
            ax.text(j, i, f"{v_raw:.3f}",
                    ha="center", va="center",
                    fontsize=11, fontweight="bold", color=txt_color)

    # Grid lines between cells
    for x in np.arange(-0.5, n_metrics, 1):
        ax.axvline(x, color="white", linewidth=2)
    for y in np.arange(-0.5, n_models, 1):
        ax.axhline(y, color="white", linewidth=2)

    # Axes
    ax.set_xticks(range(n_metrics))
    ax.set_xticklabels(metric_labels, fontsize=11, color="#2C2C2A")
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(model_labels, fontsize=11, color="#2C2C2A")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("Relative score\n(per-column normalised)", fontsize=9,
                   color="#555555")
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["Low", "Mid", "High"])
    cbar.ax.tick_params(labelsize=9)

    ax.set_title(
        "Behavioral Profile by LLM Model\n"
        "horizon=20 · discount=0.95 · memory=all · averaged across opponents",
        fontsize=12, pad=18, color="#1A1A1A",
    )

    fig.tight_layout()

    os.makedirs(_MM_FIG_DIR, exist_ok=True)
    out = save_path or os.path.join(_MM_FIG_DIR, "fig9_model_profile_heatmap.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"Saved → {out}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    df = load_data()
    print(f"Loaded {len(df)} rows from {_CSV_PATH}\n")

    print("Building trajectory-based dataset for by_prompt figures …")
    df_traj = load_traj_data()
    print(f"Loaded {len(df_traj)} experiments from trajectories "
          f"({df_traj['prompting'].value_counts().to_dict()})\n")
    fig1_by_prompt(df_traj)
    fig2_by_prompt(df_traj)
    fig3_by_prompt(df_traj)
    fig4_by_prompt(df_traj)

    print("\nBuilding LLM cross-play heatmaps …")
    df_cp = load_crossplay_data()
    print(f"  Loaded {len(df_cp)} cross-play matchups")
    plot_crossplay_heatmap(df_cp, metric="avg_reward")
    plot_crossplay_heatmap(df_cp, metric="coop_rate")

    print("\nBuilding behavioral profile heatmap …")
    radar_data = load_radar_data(df)
    plot_model_profile_heatmap(radar_data)

    print("\nAll figures saved.")


if __name__ == "__main__":
    main()
