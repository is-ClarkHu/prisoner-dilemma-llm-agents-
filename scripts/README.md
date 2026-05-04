# Scripts 使用说明

## 快速开始（按顺序运行）

从零复现完整实验的命令序列：

```bash
# 1. 拉取实验数据（需要 Google Drive 权限）
python3 -m dvc pull

# 2. 运行 baseline vs baseline 对战
PYTHONPATH=. python3 scripts/run_baselines.py

# 3. 运行 LLM agent 完整实验矩阵（405组，需要 OpenAI API Key）
PYTHONPATH=. python3 scripts/run_experiments.py

# 4. 生成分析图表
PYTHONPATH=. python3 scripts/make_figures.py

# 5. 运行深度分析（包含所有 8 项分析）
PYTHONPATH=. python3 scripts/analysis.py
```

---

## 各脚本说明

### run_baselines.py
- **用途**：让 5 个规则型 baseline 策略（always cooperate / always defect / tit-for-tat / grim trigger / random）互相对战，形成 5×5 的 round-robin 锦标赛，作为实验的对照组
- **运行方式**：
  ```bash
  PYTHONPATH=. python3 scripts/run_baselines.py
  ```
- **输出**：`outputs/tables/baseline_results.csv`（各组合的合作率和平均收益）

---

### run_experiments.py
- **用途**：批量运行 LLM agent 的完整实验矩阵。3 种 prompting 策略 × 5 种对手 × 3 种游戏轮数 × 3 种折扣因子 × 3 种记忆窗口 = 405 组实验。支持断点续跑，已有结果自动跳过
- **支持参数**：
  - `--dry-run`：只统计实验数量，不实际运行
- **运行方式**：
  ```bash
  PYTHONPATH=. python3 scripts/run_experiments.py
  PYTHONPATH=. python3 scripts/run_experiments.py --dry-run  # 仅预览数量
  ```
- **输出**：
  - `outputs/trajectories/*.json`（每组实验的完整轨迹）
  - `outputs/tables/experiment_results.csv`（汇总指标）

---

### run_llm_agent.py
- **用途**：单次运行一个 DirectLLM agent 对战指定对手，并打印每轮的决策过程，适合快速测试或调试单个配置
- **支持参数**：
  - `--provider`：LLM 提供商，默认 `openai`
  - `--model`：模型名，默认使用 config.yaml 中的设置
  - `--opponent`：对手策略，可选 `always_cooperate / always_defect / tit_for_tat / grim_trigger / random`，默认 `tit_for_tat`
  - `--rounds`：游戏轮数，默认读取 config.yaml
  - `--discount`：折扣因子，默认读取 config.yaml
  - `--memory_window`：给 LLM 看的历史轮数上限，默认全部
  - `--temperature`：生成温度，默认 0.0
- **运行方式（示例）**：
  ```bash
  PYTHONPATH=. python3 scripts/run_llm_agent.py --opponent always_defect --rounds 10
  PYTHONPATH=. python3 scripts/run_llm_agent.py --opponent tit_for_tat --memory_window 5
  ```
- **输出**：控制台打印每轮行动 + `outputs/logs/<provider>_<opponent>_<timestamp>.json`

---

### compute_metrics.py
- **用途**：读取 `outputs/logs/` 下的单次运行日志文件，计算并汇总评估指标（合作率、平均收益、折扣回报、报复率、恢复率、可剥削性）
- **运行方式**：
  ```bash
  PYTHONPATH=. python3 scripts/compute_metrics.py
  ```
- **输出**：`outputs/tables/metrics_summary.csv` + 控制台表格

---

### make_figures.py
- **用途**：从 `experiment_results.csv` 和轨迹文件生成 8 张分析图，包括合作率柱状图、记忆窗口消融实验、游戏轮数扫描、折扣因子扫描，每张图另有按 prompting 策略拆分的版本
- **运行方式**：
  ```bash
  PYTHONPATH=. python3 scripts/make_figures.py
  ```
- **输出**（保存至 `outputs/figures/`）：
  - `fig1_coop_rate_by_opponent.png`
  - `fig2_memory_ablation.png`
  - `fig3_horizon_sweep.png`
  - `fig4_discount_sweep.png`
  - 以上四张图各有 `_by_prompt` 版本（按 prompting 策略分组）

---

### analysis.py
- **用途**：对实验结果进行 8 项深度分析，涵盖 prompting 策略对比、最后一轮行为、Nash 均衡偏差、典型轨迹案例分析、失败案例、baseline 对战、prompt 格式变体生成、prompting 综合对比表
- **运行方式**：
  ```bash
  PYTHONPATH=. python3 scripts/analysis.py
  ```
- **输出**（保存至 `outputs/figures/` 和 `outputs/tables/`）：
  - `fig_last_round_behavior.png`、`fig_nash_deviation.png`（以及 make_figures.py 生成的 8 张图）
  - `trajectory_analysis.txt`（4个代表性轨迹案例）
  - `failure_cases.csv`（平均收益最低的 10 组实验）
  - `baseline_vs_baseline.csv`（baseline 互打收益矩阵）
  - `prompting_comparison.csv`（三种 prompting 策略指标对比）
  - `prompts/direct_prompt_v2.txt`、`prompts/direct_prompt_v3.txt`（prompt 变体）

---

### summarize_results.py
- **用途**：预留脚本，尚未实现（TODO）
- **运行方式**：
  ```bash
  PYTHONPATH=. python3 scripts/summarize_results.py
  ```
- **输出**：暂无
