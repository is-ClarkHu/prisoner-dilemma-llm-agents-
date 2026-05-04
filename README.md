# Prisoner's Dilemma with LLM Agents

**CSCI 544 Final Project — Group 41**

*Long-Horizon Payoff Seeking and Reciprocity in Repeated Prisoner's Dilemma with LLM Agents*

We investigate whether large language models can exhibit long-horizon payoff seeking, sustained cooperation, and reciprocal behavior in iterated prisoner's dilemma games under varying memory windows, prompting strategies, horizon lengths, and discount factors.

---

## Environment Setup

**Requirements:** Python 3.10+

```bash
git clone <repo-url>
cd 544-final-Prisoner-Dilemma-with-LLM-Agents

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file in the project root with your API keys:

```
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
DEEPSEEK_API_KEY=...
MISTRAL_API_KEY=...
MOONSHOT_API_KEY=...
```

Only the keys for the providers you intend to use are required.

---

## System

All experiments were run on a MacBook Pro (Apple M-series, macOS). The code is CPU-bound on the local side — compute happens on the respective LLM provider's servers via API calls. No GPU is required.

---

## Running the Code

All scripts assume `PYTHONPATH=.` from the project root.

**Run rule-based baseline games** (no API key needed):

```bash
PYTHONPATH=. python scripts/run_baselines.py
```

**Run a single LLM experiment:**

```bash
PYTHONPATH=. python scripts/run_llm_agent.py \
  --agent direct \
  --opponent tit_for_tat \
  --rounds 20 \
  --discount 0.95
```

**Run the full experiment sweep for one provider:**

```bash
PYTHONPATH=. python scripts/run_experiments.py --provider openai
# providers: openai | anthropic | gemini | deepseek | mistral | moonshot
```

**Run LLM-vs-LLM cross-play:**

```bash
PYTHONPATH=. python scripts/run_llm_vs_llm.py
```

**Run prompt-format ablation:**

```bash
PYTHONPATH=. python scripts/run_prompt_variation.py
```

**Pull pre-computed experiment data via DVC** (Google Drive):

```bash
dvc pull
```

Global experiment parameters (horizon, discount, payoff matrix, sweep grid) are in `configs/config.yaml`.

---

## Reproducing Results

Results are generated in three stages:

### 1. Aggregate raw trajectories into a results table

```bash
PYTHONPATH=. python scripts/summarize_results.py
```

Reads per-game trajectory files from `outputs/trajectories/` and writes `outputs/tables/experiment_results.csv` (2,916 rows × 6 models).

### 2. Compute evaluation metrics

```bash
PYTHONPATH=. python scripts/compute_metrics.py
```

Derives per-condition metrics from the CSV:

| Metric | Description |
|--------|-------------|
| `cooperation_rate` | Fraction of rounds the LLM agent cooperated |
| `average_reward` | Mean per-round payoff |
| `average_discounted_return` | Discount-weighted total return |
| `retaliation_rate` | Rate of defection following opponent defection |
| `recovery_rate` | Rate of returning to cooperation after defecting |
| `mutual_cooperation_rate` | Fraction of rounds both players cooperated |
| `exploitability` | Cooperation rate against Always Defect |

### 3. Generate figures

```bash
# Single-model baseline figures (Fig 1–4)
PYTHONPATH=. python scripts/make_figures.py

# Multi-model comparison figures (Fig 5–11) and LLM-vs-LLM matrices
PYTHONPATH=. python scripts/analysis_multi_model.py

# Improved ablation and heatmap figures (Fig 12–17)
PYTHONPATH=. python scripts/make_figures_v2.py
```

All figures are written to `outputs/figures/`. See `outputs/figures/README.md` for a description of each figure (Fig 1–17).

---

## Repository Structure

```
├── configs/config.yaml          # Global experiment parameters
├── docs/                        # Project docs and presentation slides
├── outputs/
│   ├── figures/                 # All generated figures (Fig 1–17)
│   ├── tables/experiment_results.csv
│   └── trajectories/            # Per-game trajectory files (DVC-managed)
├── prompts/                     # Prompt templates for each strategy
├── reports/                     # Proposal, midterm, and final report
├── scripts/                     # Experiment, analysis, and figure scripts
└── src/
    ├── agents/                  # LLM agent implementations
    ├── baselines/               # Rule-based opponents
    ├── env/                     # Prisoner's dilemma environment
    ├── evaluation/              # Metric computation
    └── utils/
```
