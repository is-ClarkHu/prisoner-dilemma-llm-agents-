"""make_figures_v2.py — Redesigned visualization suite.

All figures show per-model breakdown instead of averaging across models.

Outputs saved to outputs/figures/v2/ as PNG (dpi=300).

Figures
-------
fig1_coop_rate_heatmap.png   - 18×6 heatmap (model×prompt rows, opponent cols)
fig2_memory_dotplot.png      - dumbbell dot plot, memory ablation per opponent
fig3_horizon_smallmult.png   - 2×3 small multiples, horizon sweep per opponent
fig4_discount_smallmult.png  - 2×3 small multiples, discount sweep per model
fig5_nash_deviation_strip.png - strip plot, Nash deviation per opponent × model
fig6_lastround_heatmap.png   - last-round defection rate heatmap

Usage
-----
    PYTHONPATH=. python scripts/make_figures_v2.py
"""

import glob
import json
import os
import re

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
_ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CSV_PATH = os.path.join(_ROOT, "outputs", "tables", "experiment_results.csv")
_TRAJ_DIR = os.path.join(_ROOT, "outputs", "trajectories")
_OUT_DIR  = os.path.join(_ROOT, "outputs", "figures", "v2")
os.makedirs(_OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Color schemes
# ─────────────────────────────────────────────────────────────────────────────
MODEL_COLORS = {
    "GPT-4o-mini":           "#534AB7",
    "Claude Haiku":          "#D85A30",
    "Gemini 2.5 Flash-Lite": "#1D9E75",
    "DeepSeek-V3":           "#185FA5",
    "Mistral-Large":         "#D4537E",
    "Moonshot-v1":           "#BA7517",
}

OPPONENT_COLORS = {
    "AllCoop":  "#534AB7",
    "TFT":      "#BA7517",
    "Grim":     "#1D9E75",
    "GTFT":     "#185FA5",
    "Random":   "#D85A30",
    "AllDefect":"#D4537E",
}

PROMPT_COLORS = {
    "Direct":              "#534AB7",
    "Opp. Prediction":     "#D85A30",
    "Structured Reasoning":"#1D9E75",
}

# ─────────────────────────────────────────────────────────────────────────────
# Label maps
# ─────────────────────────────────────────────────────────────────────────────
PROVIDER_TO_MODEL = {
    "openai":    "GPT-4o-mini",
    "anthropic": "Claude Haiku",
    "gemini":    "Gemini 2.5 Flash-Lite",
    "deepseek":  "DeepSeek-V3",
    "mistral":   "Mistral-Large",
    "moonshot":  "Moonshot-v1",
}

AGENT_TO_PROMPT = {
    "direct":               "Direct",
    "opponent_prediction":  "Opp. Prediction",
    "structured_reasoning": "Structured Reasoning",
}

OPPONENT_TO_LABEL = {
    "always_cooperate":     "AllCoop",
    "tit_for_tat":          "TFT",
    "grim_trigger":         "Grim",
    "generous_tit_for_tat": "GTFT",
    "random":               "Random",
    "always_defect":        "AllDefect",
}

MODEL_ORDER    = list(MODEL_COLORS.keys())
PROMPT_ORDER   = list(PROMPT_COLORS.keys())
OPPONENT_ORDER = list(OPPONENT_COLORS.keys())

# Nash payoff under mutual defection (P)
_NASH_PAYOFF = 1.0

# ─────────────────────────────────────────────────────────────────────────────
# Global style
# ─────────────────────────────────────────────────────────────────────────────
matplotlib.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.6,
    "axes.edgecolor":    "#888780",
    "xtick.color":       "#888780",
    "ytick.color":       "#888780",
    "text.color":        "#2C2C2A",
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.grid":         False,
})


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_metrics() -> pd.DataFrame:
    """Load experiment_results.csv and add human-readable label columns."""
    df = pd.read_csv(_CSV_PATH)
    df["memory_window"] = df["memory_window"].astype(str)
    df["model"]     = df["provider"].map(PROVIDER_TO_MODEL)
    df["prompt"]    = df["agent"].map(AGENT_TO_PROMPT)
    df["opp_label"] = df["opponent"].map(OPPONENT_TO_LABEL)
    df["nash_dev"]  = df["average_reward"] - _NASH_PAYOFF
    return df


def _parse_traj_fname(fname: str):
    """Parse trajectory filename using known-prefix matching.

    Returns (agent_key, provider_key, opponent_key) or None.
    Avoids regex ambiguity by trying known prefixes longest-first.
    """
    # Try each agent (longest name first to avoid partial matches)
    for agent_key in sorted(AGENT_TO_PROMPT, key=len, reverse=True):
        prefix = agent_key + "_"
        if not fname.startswith(prefix):
            continue
        rest = fname[len(prefix):]
        # Try each provider
        for prov_key in PROVIDER_TO_MODEL:
            prov_prefix = prov_key + "_"
            if not rest.startswith(prov_prefix):
                continue
            rest2 = rest[len(prov_prefix):]
            # rest2 = "{opponent}_h{h}_d{d}_m{m}.json"
            m = re.match(r"^(.+)_h\d+_d[0-9.]+_m.+\.json$", rest2)
            if m:
                opp_key = m.group(1)
                if opp_key in OPPONENT_TO_LABEL:
                    return agent_key, prov_key, opp_key
    return None


def load_last_round_defect() -> pd.DataFrame:
    """Scan trajectory JSONs and return last-round action per experiment.

    Returns DataFrame: model, prompt, opp_label, last_defect (0=coop, 1=defect)
    """
    rows = []
    for path in glob.glob(os.path.join(_TRAJ_DIR, "*.json")):
        parsed = _parse_traj_fname(os.path.basename(path))
        if parsed is None:
            continue
        agent_key, prov_key, opp_key = parsed
        with open(path) as f:
            data = json.load(f)
        traj = data.get("trajectory", [])
        if not traj:
            continue
        rows.append({
            "model":       PROVIDER_TO_MODEL[prov_key],
            "prompt":      AGENT_TO_PROMPT[agent_key],
            "opp_label":   OPPONENT_TO_LABEL[opp_key],
            "last_defect": int(traj[-1]["action_a"]),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Save helper
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, name: str):
    path = os.path.join(_OUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 — Cooperation Rate Heatmap  (18 rows × 6 cols)
# ─────────────────────────────────────────────────────────────────────────────

def fig1_coop_rate_heatmap(df: pd.DataFrame):
    """18×6 heatmap: rows = model × prompt (grouped), cols = opponent."""
    print("Fig 1: cooperation rate heatmap …")

    grp = (df.groupby(["model", "prompt", "opp_label"])["cooperation_rate"]
             .mean().reset_index())

    row_tuples = [(m, p) for m in MODEL_ORDER for p in PROMPT_ORDER]
    # Short prompt labels for the tick marks
    short_prompt = {"Direct": "Dir", "Opp. Prediction": "OPP",
                    "Structured Reasoning": "SR"}
    row_labels = [short_prompt[p] for _, p in row_tuples]

    mat = np.full((len(row_tuples), len(OPPONENT_ORDER)), np.nan)
    for i, (model, prompt) in enumerate(row_tuples):
        for j, opp in enumerate(OPPONENT_ORDER):
            sub = grp[(grp["model"] == model) & (grp["prompt"] == prompt)
                      & (grp["opp_label"] == opp)]
            if len(sub):
                mat[i, j] = sub["cooperation_rate"].values[0]

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "coop_green", ["#E1F5EE", "#0F6E56"])

    n_rows, n_cols = mat.shape
    fig, ax = plt.subplots(figsize=(10, 12), facecolor="white")
    fig.subplots_adjust(left=0.18)

    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    # Cell text — decimal format (e.g. 0.78)
    for i in range(n_rows):
        for j in range(n_cols):
            v = mat[i, j]
            if np.isnan(v):
                continue
            txt_color = "#FFFFFF" if v > 0.5 else "#1A1A1A"
            ax.text(j, i, f"{v:.2f}",
                    ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color=txt_color)

    # Thick white separator every 3 rows (between model groups)
    for g in range(1, len(MODEL_ORDER)):
        y = g * len(PROMPT_ORDER) - 0.5
        ax.axhline(y, color="white", linewidth=4, zorder=5)

    # Thin white cell grid lines
    for x in np.arange(-0.5, n_cols, 1):
        ax.axvline(x, color="white", linewidth=1.2)
    for y in np.arange(-0.5, n_rows, 1):
        ax.axhline(y, color="white", linewidth=0.5)

    import matplotlib.transforms as mtransforms

    # Hide default tick labels — we draw both layers manually
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([""] * n_rows)
    ax.tick_params(axis="y", length=0)

    # Blended transform: x in axes fraction, y in data coords
    blend = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)

    # Layer 1 — short prompt labels just outside the left spine
    for i, (_, prompt) in enumerate(row_tuples):
        short = {"Direct": "Dir", "Opp. Prediction": "OPP",
                 "Structured Reasoning": "SR"}[prompt]
        ax.text(-0.01, i, short, ha="right", va="center",
                fontsize=8.5, color="#555555", transform=blend)

    # Layer 2 — model group labels, further left with a clear gap
    for gi, model in enumerate(MODEL_ORDER):
        mid_row = gi * len(PROMPT_ORDER) + (len(PROMPT_ORDER) - 1) / 2
        ax.text(-0.13, mid_row, model,
                ha="right", va="center",
                fontsize=9.5, fontweight="bold",
                color=MODEL_COLORS[model],
                transform=blend)

    # Column labels on top
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(OPPONENT_ORDER, fontsize=10)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Opponent", fontsize=11, labelpad=8)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label("Cooperation Rate", fontsize=9, color="#555")
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["0.00", "0.50", "1.00"])
    cbar.ax.tick_params(labelsize=9)

    ax.set_title(
        "Cooperation Rate: Model × Prompting × Opponent\n"
        "(averaged over horizon, discount, memory)",
        fontsize=12, pad=30, color="#1A1A1A",
    )
    _save(fig, "fig12_coop_rate_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 — Memory Ablation Dumbbell Plot
# ─────────────────────────────────────────────────────────────────────────────

def fig2_memory_dotplot(df: pd.DataFrame):
    """2×3 subplots (one per opponent). Y = model, X = avg reward.
    3 markers per model (mem=1, 5, all) connected by line.
    """
    print("Fig 2: memory ablation dumbbell plot …")

    mem_order   = ["1", "5", "all"]
    mem_markers = {"1": "o", "5": "s", "all": "D"}
    mem_labels  = {"1": "mem = 1", "5": "mem = 5", "all": "mem = all"}
    mem_sizes   = {"1": 60, "5": 60, "all": 70}

    grp = (df.groupby(["model", "opp_label", "memory_window"])["average_reward"]
             .mean().reset_index())

    n_cols, n_rows = 3, 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 9),
                             sharey=True, facecolor="white")

    for idx, opp in enumerate(OPPONENT_ORDER):
        ax = axes[idx // n_cols][idx % n_cols]
        sub = grp[grp["opp_label"] == opp]

        for mi, model in enumerate(MODEL_ORDER):
            msub = sub[sub["model"] == model].set_index("memory_window")
            vals = [msub.loc[m, "average_reward"]
                    if m in msub.index else np.nan for m in mem_order]

            valid_x = [v for v in vals if not np.isnan(v)]
            if len(valid_x) > 1:
                ax.plot(valid_x, [mi] * len(valid_x),
                        color=MODEL_COLORS[model], linewidth=1.2,
                        alpha=0.5, zorder=1)

            for m_key, xval in zip(mem_order, vals):
                if np.isnan(xval):
                    continue
                ax.scatter(xval, mi,
                           marker=mem_markers[m_key],
                           s=mem_sizes[m_key],
                           color=MODEL_COLORS[model],
                           edgecolors="white", linewidths=0.7, zorder=2)

        is_left = (idx % n_cols == 0)
        ax.set_yticks(range(len(MODEL_ORDER)))
        ax.set_yticklabels(MODEL_ORDER if is_left else [], fontsize=9)
        ax.set_title(opp, fontsize=11, fontweight="bold", color="#2C2C2A", pad=4)
        ax.spines["left"].set_visible(is_left)
        ax.set_xlim(0, 5.3)
        ax.axvline(1.0, color="#BBBBBB", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_xlabel("Avg Reward / Round", fontsize=9, color="#888780")

    # Legend — upper right of last panel
    legend_handles = [
        plt.scatter([], [], marker=mem_markers[m], s=mem_sizes[m],
                    color="#888780", edgecolors="white", linewidths=0.7,
                    label=mem_labels[m])
        for m in mem_order
    ]
    legend_handles.append(
        plt.Line2D([0], [0], color="#BBBBBB", linewidth=0.8,
                   linestyle="--", label="Nash payoff (P=1)")
    )
    axes[0][n_cols - 1].legend(
        handles=legend_handles, loc="upper right",
        fontsize=9, frameon=True, framealpha=0.95,
        edgecolor="#DDDDDD", title="Memory window", title_fontsize=9,
    )

    fig.suptitle(
        "Memory Ablation: Average Reward per Round by Model\n"
        "(averaged over prompting, horizon, discount)",
        fontsize=13, fontweight="bold", y=1.01, color="#1A1A1A",
    )
    fig.tight_layout()
    _save(fig, "fig13_memory_dotplot.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 — Horizon Small Multiples  (2 × 3)
# ─────────────────────────────────────────────────────────────────────────────

def fig3_horizon_smallmult(df: pd.DataFrame):
    """2×3 small multiples (one per opponent).
    X = horizon, Y = avg discounted return, one line per model.
    """
    print("Fig 3: horizon small multiples (2×3) …")

    grp = (df.groupby(["model", "opp_label", "horizon"])["average_discounted_return"]
             .mean().reset_index())

    horizons = sorted(df["horizon"].unique())
    n_cols, n_rows = 3, 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 8),
                             sharey=False, facecolor="white")

    for idx, opp in enumerate(OPPONENT_ORDER):
        ax = axes[idx // n_cols][idx % n_cols]
        sub = grp[grp["opp_label"] == opp]

        for model in MODEL_ORDER:
            msub = sub[sub["model"] == model].sort_values("horizon")
            if msub.empty:
                continue
            ax.plot(msub["horizon"], msub["average_discounted_return"],
                    color=MODEL_COLORS[model], linewidth=1.8,
                    marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=0.6,
                    label=model, zorder=2)

        ax.set_facecolor("#F8F7F4")
        ax.set_xticks(horizons)
        ax.set_xticklabels([str(h) for h in horizons], fontsize=9)
        ax.set_title(opp, fontsize=11, fontweight="bold",
                     color="#2C2C2A", pad=5)
        ax.set_xlabel("Horizon", fontsize=9, color="#888780")
        is_left = (idx % n_cols == 0)
        if is_left:
            ax.set_ylabel("Avg Discounted Return", fontsize=9, color="#888780")
        ax.spines["left"].set_visible(True)

    # Shared legend bottom-right panel
    handles = [mpatches.Patch(color=MODEL_COLORS[m], label=m)
               for m in MODEL_ORDER]
    axes[1][2].legend(handles=handles, loc="upper right",
                      fontsize=8.5, frameon=True,
                      framealpha=0.95, edgecolor="#DDDDDD")

    fig.suptitle(
        "Horizon Sweep: Avg Discounted Return by Model × Opponent\n"
        "(averaged over prompting, discount, memory)",
        fontsize=13, fontweight="bold", y=1.02, color="#1A1A1A",
    )
    fig.tight_layout()
    _save(fig, "fig14_horizon_smallmult.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 — Discount Sweep  (2 × 3 small multiples, one per opponent)
# ─────────────────────────────────────────────────────────────────────────────

def fig4_discount_smallmult(df: pd.DataFrame):
    """2×3 small multiples, one per opponent.
    X = discount factor, Y = avg discounted return, one line per model.
    Avoids the label-overlap problem of a single slope chart.
    """
    print("Fig 4: discount small multiples (2×3) …")

    grp = (df.groupby(["model", "opp_label", "discount"])["average_discounted_return"]
             .mean().reset_index())

    discounts = sorted(df["discount"].unique())
    n_cols, n_rows = 3, 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 8),
                             sharey=False, facecolor="white")

    for idx, opp in enumerate(OPPONENT_ORDER):
        ax = axes[idx // n_cols][idx % n_cols]
        sub = grp[grp["opp_label"] == opp]

        for model in MODEL_ORDER:
            msub = sub[sub["model"] == model].sort_values("discount")
            if msub.empty:
                continue
            ax.plot(msub["discount"], msub["average_discounted_return"],
                    color=MODEL_COLORS[model], linewidth=1.8,
                    marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=0.6,
                    label=model, zorder=2)

        ax.set_facecolor("#F8F7F4")
        ax.set_xticks(discounts)
        ax.set_xticklabels([str(d) for d in discounts], fontsize=9)
        ax.set_title(opp, fontsize=11, fontweight="bold",
                     color="#2C2C2A", pad=5)
        ax.set_xlabel("Discount (γ)", fontsize=9, color="#888780")
        is_left = (idx % n_cols == 0)
        if is_left:
            ax.set_ylabel("Avg Discounted Return", fontsize=9, color="#888780")
        ax.spines["left"].set_visible(True)

    # Shared legend bottom-right panel
    handles = [mpatches.Patch(color=MODEL_COLORS[m], label=m)
               for m in MODEL_ORDER]
    axes[1][2].legend(handles=handles, loc="upper left",
                      fontsize=8.5, frameon=True,
                      framealpha=0.95, edgecolor="#DDDDDD")

    fig.suptitle(
        "Discount Sweep: Avg Discounted Return by Model × Opponent\n"
        "(averaged over prompting, horizon, memory)",
        fontsize=13, fontweight="bold", y=1.02, color="#1A1A1A",
    )
    fig.tight_layout()
    _save(fig, "fig15_discount_smallmult.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 — Nash Deviation Strip Plot
# ─────────────────────────────────────────────────────────────────────────────

def fig5_nash_deviation_strip(df: pd.DataFrame):
    """Strip plot of Nash deviation (avg_reward − P) per opponent.
    Each point = one experiment condition; color = model.
    Large marker = per-model mean. y=0 dashed line = Nash equilibrium.
    """
    print("Fig 5: Nash deviation strip plot …")

    n_models = len(MODEL_ORDER)
    opp_pos  = {opp: i for i, opp in enumerate(OPPONENT_ORDER)}
    jitter_width = 0.30

    fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")

    for mi, model in enumerate(MODEL_ORDER):
        color = MODEL_COLORS[model]
        msub  = df[df["model"] == model]

        for opp in OPPONENT_ORDER:
            ox   = opp_pos[opp]
            vals = msub[msub["opp_label"] == opp]["nash_dev"].values
            if len(vals) == 0:
                continue

            model_offset = (mi - n_models / 2 + 0.5) * (jitter_width / n_models)
            rng   = np.random.default_rng(seed=mi * 100 + ox)
            jitter = rng.uniform(-0.025, 0.025, size=len(vals))
            x_pos  = ox + model_offset + jitter

            # Small individual-condition dots
            ax.scatter(x_pos, vals, color=color, s=16, alpha=0.30,
                       edgecolors="none", zorder=2)
            # Large mean marker
            ax.scatter(ox + model_offset, vals.mean(),
                       color=color, s=85, zorder=4,
                       edgecolors="white", linewidths=1.0)

    # Nash equilibrium line
    ax.axhline(0, color="#333333", linewidth=1.3, linestyle="--",
               label="Nash equilibrium (y = 0)", zorder=1)

    ax.set_xticks(range(len(OPPONENT_ORDER)))
    ax.set_xticklabels(OPPONENT_ORDER, fontsize=11)
    ax.set_ylabel("Nash Deviation  (avg reward − P)", fontsize=11)
    ax.set_xlabel("Opponent", fontsize=11)

    # Legend: model patches + Nash line
    handles = [mpatches.Patch(color=MODEL_COLORS[m], label=m)
               for m in MODEL_ORDER]
    handles.append(
        plt.Line2D([0], [0], color="#333333", linewidth=1.3,
                   linestyle="--", label="Nash equil. (y = 0)")
    )
    ax.legend(handles=handles, fontsize=9, loc="upper right",
              frameon=True, framealpha=0.95, edgecolor="#DDDDDD",
              title="Large dot = model mean\nSmall dot = one condition",
              title_fontsize=8)

    ax.set_title(
        "Nash Deviation by Opponent and Model\n"
        "(large dot = model mean; small dots = individual conditions)",
        fontsize=12, color="#1A1A1A", pad=10,
    )
    fig.tight_layout()
    _save(fig, "fig16_nash_deviation_strip.png")


# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 — Last-Round Defection Rate Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def fig6_lastround_heatmap(last_df: pd.DataFrame):
    """Heatmap: rows = model, cols = opponent.
    Value = defection rate in the last round (averaged over all conditions).
    All cells shown; light pink = low defection, dark red = high defection.
    """
    print("Fig 6: last-round defection heatmap …")

    grp = (last_df.groupby(["model", "opp_label"])["last_defect"]
               .mean().reset_index())

    mat = np.full((len(MODEL_ORDER), len(OPPONENT_ORDER)), np.nan)
    for i, model in enumerate(MODEL_ORDER):
        for j, opp in enumerate(OPPONENT_ORDER):
            sub = grp[(grp["model"] == model) & (grp["opp_label"] == opp)]
            if len(sub):
                mat[i, j] = sub["last_defect"].values[0]

    # Colormap starts at very faint pink (not white) so 0% cells are visible
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "defect_red", ["#FEE8E5", "#C0392B"])

    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=1)

    # Always show value in every cell
    for i in range(len(MODEL_ORDER)):
        for j in range(len(OPPONENT_ORDER)):
            v = mat[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=10, color="#AAAAAA")
                continue
            txt_color = "#FFFFFF" if v > 0.5 else "#1A1A1A"
            ax.text(j, i, f"{v:.2f}",
                    ha="center", va="center", fontsize=10.5,
                    fontweight="bold", color=txt_color)

    # Cell grid
    for x in np.arange(-0.5, len(OPPONENT_ORDER), 1):
        ax.axvline(x, color="white", linewidth=2.5)
    for y in np.arange(-0.5, len(MODEL_ORDER), 1):
        ax.axhline(y, color="white", linewidth=2.5)

    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER, fontsize=10)
    ax.set_xticks(range(len(OPPONENT_ORDER)))
    ax.set_xticklabels(OPPONENT_ORDER, fontsize=10)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    ax.set_xlabel("Opponent", fontsize=11, labelpad=8)
    ax.set_ylabel("Model", fontsize=11)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Last-Round Defection Rate", fontsize=9, color="#555")
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["0.00", "0.50", "1.00"])
    cbar.ax.tick_params(labelsize=9)

    ax.set_title(
        "Last-Round Defection Rate by Model × Opponent\n"
        "(averaged over prompting, horizon, discount, memory)",
        fontsize=12, pad=30, color="#1A1A1A",
    )
    fig.tight_layout()
    _save(fig, "fig17_lastround_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading data …")
    df      = load_metrics()
    last_df = load_last_round_defect()
    print(f"  Metrics:    {len(df)} rows")
    print(f"  Last-round: {len(last_df)} trajectory files read\n")

    fig1_coop_rate_heatmap(df)
    fig2_memory_dotplot(df)
    fig3_horizon_smallmult(df)
    fig4_discount_smallmult(df)
    fig5_nash_deviation_strip(df)
    fig6_lastround_heatmap(last_df)

    print(f"\nAll figures saved to outputs/figures/v2/")
