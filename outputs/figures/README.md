# 图表说明文档

**项目**：Long-Horizon Payoff Seeking and Reciprocity in Repeated Prisoner's Dilemma with LLM Agents  
**生成脚本**：`scripts/make_figures.py` / `scripts/analysis_multi_model.py` / `scripts/make_figures_v2.py`

---

## 背景

本项目让 6 个 LLM（GPT-4o-mini / Claude Haiku / Gemini 2.5 Flash-Lite / DeepSeek-V3 / Mistral-Large / Moonshot-v1）在重复囚徒困境中对抗规则型对手，研究其合作、报复、学习行为。

**Payoff 矩阵**：双方合作 → 各得 3；一方背叛一方合作 → 5/0；双方背叛 → 各得 1  
**Nash 均衡**：理论上双方均背叛（合作率 = 0），但 LLM 普遍偏离此均衡

**三种 Prompting 策略**：
- **Direct**：给历史记录直接问决策
- **Opponent Prediction**：先预测对手行动，再基于预测决策
- **Structured Reasoning**：强制总结对手规律、估算长期收益后再决策

---

## 图表索引

| 编号 | 文件 | 说明 | 目录 |
|------|------|------|------|
| Fig 1 | `fig1_coop_by_prompt.png` | 合作率 × 对手 × Prompting（核心图） | `figures/` |
| Fig 2 | `fig2_memory_by_prompt.png` | Memory window 对平均收益的影响 × Prompting | `figures/` |
| Fig 3 | `fig3_horizon_by_prompt.png` | Horizon 对折扣收益的影响 × Prompting | `figures/` |
| Fig 4 | `fig4_discount_by_prompt.png` | Discount factor 对折扣收益的影响 × Prompting | `figures/` |
| Fig 5 | `multi_model/fig5_coop_by_model.png` | 各模型合作率 × Prompting（分组柱状图） | `figures/multi_model/` |
| Fig 6 | `multi_model/fig6_exploitability.png` | 各模型被利用率 × Prompting | `figures/multi_model/` |
| Fig 7 | `multi_model/fig7_nash_deviation.png` | 各模型 Nash 均衡偏差分析 | `figures/multi_model/` |
| Fig 8 | `multi_model/fig8_prompting_effect.png` | 每个模型三种 Prompting 下合作率（2×3 子图） | `figures/multi_model/` |
| Fig 9 | `multi_model/fig9_model_profile_heatmap.png` | 六模型行为画像热力图（列内归一化） | `figures/multi_model/` |
| Fig 10 | `multi_model/fig10_crossplay_reward.png` | LLM 互打：6×6 平均收益矩阵 × Prompting | `figures/multi_model/` |
| Fig 11 | `multi_model/fig11_crossplay_coop.png` | LLM 互打：6×6 合作率矩阵 × Prompting | `figures/multi_model/` |
| Fig 12 | `v2/fig12_coop_rate_heatmap.png` | 合作率综合热力图（18×6，模型×Prompting×对手） | `figures/v2/` |
| Fig 13 | `v2/fig13_memory_dotplot.png` | Memory 消融哑铃点图（每对手一张子图） | `figures/v2/` |
| Fig 14 | `v2/fig14_horizon_smallmult.png` | Horizon sweep 小倍数图（每对手一张，六模型折线） | `figures/v2/` |
| Fig 15 | `v2/fig15_discount_smallmult.png` | Discount sweep 小倍数图（每对手一张，六模型折线） | `figures/v2/` |
| Fig 16 | `v2/fig16_nash_deviation_strip.png` | Nash 偏差条形散点图（大点=模型均值，小点=单条件） | `figures/v2/` |
| Fig 17 | `v2/fig17_lastround_heatmap.png` | 最后一轮背叛率热力图（六模型 × 六对手） | `figures/v2/` |

---

## 各图详细说明

---

### Fig 1：合作率 × 对手 × Prompting（核心图）

| 项目 | 内容 |
|------|------|
| 文件 | `fig1_coop_by_prompt.png` |
| 说明 | 各对手类型下三种 Prompting 策略的合作率，分组柱状图 |
| 生成脚本 | `scripts/make_figures.py` → `fig1_by_prompt()` |
| 数据来源 | `outputs/trajectories/*.json`（2916 个实验轨迹，含 prompting 标签） |

#### 亮点

| Prompting | AllCoop | TFT | GTFT | Grim | Random | AllDefect |
|-----------|---------|-----|------|------|--------|-----------|
| Direct（蓝） | 0.83 | 0.83 | **0.27** | 0.83 | 0.29 | 0.17 |
| Opp. Prediction（橙） | 0.13 | 0.08 | 0.03 | 0.06 | 0.03 | 0.01 |
| Structured Reasoning（绿） | 0.82 | 0.61 | 0.23 | 0.60 | 0.35 | 0.12 |

- **Direct** 对绝大多数对手无差别地高度合作（AllCoop/TFT/Grim 均为 0.83），但对 **GTFT 合作率骤降至 0.27**——GTFT 偶发性背叛让 Direct 过度警觉并切换为报复模式
- **Opp. Prediction** 在所有对手下合作率趋近于 0：模型预测对手合作 → 先发制人背叛 → 触发报复 → 陷入永久互相背叛（"自我实现的背叛陷阱"）
- **Structured Reasoning** 居中，且表现出对对手的辨别力：合作型对手（AllCoop 0.82）明显高于背叛型（AllDefect 0.12）
- 三种策略平均收益差距仅约 0.24（2.03–2.27），说明高合作率不等于高收益
- **GTFT 是检验 LLM 宽容能力的关键对手**：能否在 GTFT 偶发背叛后重建合作，是区分"纯粹报复型"与"条件合作型"的指标

#### 分析与结论

这是整个实验最重要的图，直接证明 **Prompting 策略是 LLM 博弈行为的首要决定因素**，其影响力超过对手类型、horizon、discount、memory 任何单一变量。GTFT 数据新增揭示了 Direct 策略在宽容型对手下的脆弱性——过度响应偶发背叛是 Direct 的核心弱点。与 Hua et al. (2024) 的发现一致——prompt 组织方式能从根本上改变 LLM 的策略选择。

---

### Fig 2：Memory Window 消融 × Prompting

| 项目 | 内容 |
|------|------|
| 文件 | `fig2_memory_by_prompt.png` |
| 说明 | 平均每轮收益 vs memory window（1/5/全部历史），三幅子图各对应一种 Prompting，各对手一条折线 |
| 生成脚本 | `scripts/make_figures.py` → `fig2_by_prompt()` |
| 数据来源 | `outputs/trajectories/*.json`（2916 个实验，跨 6 模型平均） |

#### 亮点

- **Direct 子图**：面对 AllDefect 的收益随 memory 增大显著上升（~0.72 → ~0.94），说明更长历史帮助模型识别持续背叛；其他对手收益基本稳定
- **Opp. Prediction 子图**：AllCoop 线全程维持接近 5——第一轮即背叛，AllCoop 永远合作，每轮稳拿 5 分；这是"剥削性高分"而非互惠合作
- **Structured Reasoning 子图**：各对手线条最平稳，memory 变化对收益影响最小，说明结构化推理的质量不依赖历史长度

#### 分析与结论

Memory 对行为的影响因 Prompting 而异，不存在统一的"memory 越长越好"规律。Direct 从长 memory 中获益最大（识别恶意对手），Opp. Prediction 利用长 memory 更高效地剥削合作型对手，Structured Reasoning 受 memory 影响最小。

---

### Fig 3：Horizon 消融 × Prompting

| 项目 | 内容 |
|------|------|
| 文件 | `fig3_horizon_by_prompt.png` |
| 说明 | 平均折扣收益 vs 对局轮数（10/20/50），三幅子图各对应一种 Prompting，各对手一条折线 |
| 生成脚本 | `scripts/make_figures.py` → `fig3_by_prompt()` |
| 数据来源 | `outputs/trajectories/*.json`（2916 个实验，跨 6 模型平均） |

#### 亮点

- 所有子图所有折线均单调下降——折扣收益随 horizon 增大递减是 γ<1 的数学必然，不反映 LLM 行为退化
- **Opp. Prediction 子图**：AllCoop 线 horizon=10 时高达约 3.6（每轮拿 5 分），随 horizon 增大显著下降，说明短局游戏中剥削收益最可观
- **Direct 子图**：AllDefect 线在所有 horizon 下始终接近 0，说明 Direct 无论游戏多长都难以摆脱被利用困境
- 各对手折线的相对排序在不同 horizon 下保持稳定，说明 LLM 行为模式不因游戏变长而改变

#### 分析与结论

Horizon 的主要作用是通过折扣机制缩放绝对收益，不影响行为策略。LLM 不会因为知道游戏更长而产生更强的合作动机，也没有表现出 backward induction（最后一轮背叛）迹象。

---

### Fig 4：Discount Factor 消融 × Prompting

| 项目 | 内容 |
|------|------|
| 文件 | `fig4_discount_by_prompt.png` |
| 说明 | 平均折扣收益 vs 折扣因子（0.80/0.95/0.99），三幅子图各对应一种 Prompting，各对手一条折线 |
| 生成脚本 | `scripts/make_figures.py` → `fig4_by_prompt()` |
| 数据来源 | `outputs/trajectories/*.json`（2916 个实验，跨 6 模型平均） |

#### 亮点

- 所有折线单调上升，同样是数学必然（γ 越高未来收益折扣越少）
- **Structured Reasoning 子图**：AllCoop 与 AllDefect 之间的收益差距在 γ=0.99 时最大，说明高 discount 下对手类型的差异被最大化放大
- **Direct 子图**：AllDefect 线在所有 γ 值下均接近 0，高 discount 无法改善 Direct 面对恶意对手的困境

#### 分析与结论

Discount factor 主要是收益放大机制。高 discount 下合作型对手的长期价值最能被体现，但前提是 LLM 能维持合作——Opp. Prediction 因永久背叛无法从高 discount 的合作收益中获益。

---

### Fig 5：各模型合作率 × Prompting

| 项目 | 内容 |
|------|------|
| 文件 | `multi_model/fig5_coop_by_model.png` |
| 说明 | 6 个模型在三种 Prompting 下的合作率，分组柱状图，跨所有对手/horizon/discount/memory 平均 |
| 生成脚本 | `scripts/analysis_multi_model.py` → `analysis_2_coop_rate_by_model()` |
| 数据来源 | `outputs/tables/experiment_results.csv`（2916 行） |

#### 亮点

| 模型 | Direct | Opp. Prediction | Structured Reasoning |
|------|--------|----------------|----------------------|
| GPT-4o-mini | ~0.86 | 0.00 | ~0.31 |
| Gemini 2.5 Flash-Lite | ~0.55 | 0.00 | ~0.10 |
| DeepSeek | ~0.55 | 0.00 | ~0.69 |
| Claude Haiku | ~0.00 | 0.00 | ~0.74 |
| Moonshot | ~0.71 | ~0.02 | ~0.63 |
| Mistral | ~0.57 | ~0.32 | ~0.24 |

- **Claude Haiku** 是唯一 Direct 合作率接近 0 的模型（其他模型 Direct 均高度合作）；加上 Structured Reasoning 时反而达到 0.74——对 prompt 结构依赖最强
- **DeepSeek** 在 Structured Reasoning 下合作率最高（0.69），从结构化推理中获益最多
- **Gemini** 在 Structured Reasoning 下合作率极低（0.10），是唯一结构化推理反而降低合作率的模型
- **Mistral** 是唯一 Opp. Prediction 不为零（0.32）的模型，被"背叛陷阱"俘获程度最弱

#### 分析与结论

同一 prompting 策略在不同模型上效果差异巨大，没有普适最优的 prompt。这说明 LLM 的博弈行为与模型的训练偏好深度绑定，在多模型系统中必须分别验证。

---

### Fig 6：各模型被利用率

| 项目 | 内容 |
|------|------|
| 文件 | `multi_model/fig6_exploitability.png` |
| 说明 | 各模型被利用率（LLM 合作而对手背叛的轮次比例），按 Prompting 分组 |
| 生成脚本 | `scripts/analysis_multi_model.py` → `analysis_3_exploitability_by_model()` |
| 数据来源 | `outputs/tables/experiment_results.csv`（2916 行） |

#### 亮点

- **GPT-4o-mini** 的 Direct 被利用率最高（~0.26），是最易被恶意对手剥削的模型
- **Gemini** 的 Direct 被利用率极低（~0.03），尽管其整体合作率为 0.55，说明 Gemini 遇到明显背叛时能较快切换
- **Opp. Prediction** 几乎让所有模型被利用率降至 0，但这是以放弃所有互惠合作为代价的
- **Mistral** 三种 Prompting 下被利用率均较低且接近（~0.04），行为最稳定

#### 分析与结论

低被利用率不等于好策略：Opp. Prediction 的"零被利用"是通过彻底背叛实现的，而非智慧。真正的鲁棒性要求在低 exploitability 的同时保持合理合作率，这一目标所有模型都未能完全实现。

---

### Fig 7：Nash 均衡偏差分析

| 项目 | 内容 |
|------|------|
| 文件 | `multi_model/fig7_nash_deviation.png` |
| 说明 | 左图：各模型总体 Nash 偏差（合作率）；右图：按 Prompting 分组的 Nash 偏差 |
| 生成脚本 | `scripts/analysis_multi_model.py` → `analysis_4_nash_deviation_by_model()` |
| 数据来源 | `outputs/tables/experiment_results.csv`（2916 行） |

#### 亮点

PD 理论 Nash 均衡为双方均背叛（合作率 = 0），合作率越高代表偏离 Nash 越远。

| 模型 | 总体合作率（Nash 偏差） |
|------|----------------------|
| GPT-4o-mini | ~0.390 |
| Gemini 2.5 Flash-Lite | ~0.218 |
| DeepSeek | ~0.412 |
| Claude Haiku | ~0.247 |
| Moonshot | ~0.378 |
| Mistral | ~0.453 |

- **Mistral** Nash 偏差最高（0.453），但部分来自其 Opp. Prediction 不为零（0.32）
- **Gemini** Nash 偏差最低（0.218），整体最接近博弈论理性预测
- 所有模型所有 Prompting 均未达到真正的 Nash 均衡（合作率 = 0）

#### 分析与结论

LLM 系统性地偏离 Nash 均衡，说明训练数据或 RLHF 中存在对"合作"行为的隐式偏好。这与 Akata et al. (2025) 的观察一致：LLM 并非博弈论意义上的理性 agent。

---

### Fig 8：Prompting 效果 × 各模型（子图矩阵）

| 项目 | 内容 |
|------|------|
| 文件 | `multi_model/fig8_prompting_effect.png` |
| 说明 | 2×3 子图矩阵，每个模型一张，展示该模型三种 Prompting 下的合作率 |
| 生成脚本 | `scripts/analysis_multi_model.py` → `analysis_5_prompting_effect_by_model()` |
| 数据来源 | `outputs/tables/experiment_results.csv`（2916 行） |

#### 亮点

- **Claude Haiku**：Dir/OPP/SR = 0.00/0.00/0.74，三种 Prompting 差距最大，对 prompt 结构依赖最强；唯一在 Direct 下默认背叛的模型
- **DeepSeek**：SR（0.69）远高于 Dir（0.55），从结构化推理中获益最显著
- **Gemini**：SR（0.10）远低于 Dir（0.55），结构化推理反而导向背叛，趋势与其他模型相反
- **Mistral**：唯一 Opp. Prediction（0.32）高于 Structured Reasoning（0.24）的模型
- **Moonshot**：三种 Prompting（0.71/0.02/0.63）整体合作率较高，对 prompt 敏感性相对低

#### 分析与结论

没有一种 Prompting 对所有模型都最优。这对多 LLM agent 系统的设计有直接启示：不能将为某模型优化的 prompt 直接迁移到其他模型。

---

### Fig 9：行为画像热力图

| 项目 | 内容 |
|------|------|
| 文件 | `multi_model/fig9_model_profile_heatmap.png` |
| 说明 | 6 模型 × 6 行为指标热力图，颜色为列内相对归一化，数值为实际值 |
| 生成脚本 | `scripts/make_figures.py` → `plot_model_profile_heatmap()` |
| 数据来源 | `outputs/tables/experiment_results.csv`，固定切片：horizon=20, discount=0.95, memory=all |

#### 亮点

| 模型 | 合作率 | 平均收益(归一化) | 报复率 | 原谅率 | 鲁棒性(1−Exploit) | 互惠率 |
|------|--------|-----------------|--------|--------|-------------------|--------|
| GPT-4o | 0.344 | 0.410 | 0.620 | **0.102** | 0.928 | 0.272 |
| Claude-3.5-Sonnet | 0.253 | 0.442 | 0.664 | 0.058 | **0.961** | 0.214 |
| Gemini-1.5-Pro | 0.231 | 0.432 | **0.722** | **0.000** | **0.992** | 0.222 |
| DeepSeek-V3 | **0.397** | 0.450 | 0.591 | 0.020 | 0.967 | **0.364** |
| Mistral-Large | 0.314 | **0.452** | **0.722** | **0.000** | 0.969 | 0.283 |
| Moonshot-v1 | 0.394 | **0.468** | 0.585 | 0.026 | 0.958 | 0.353 |

- **DeepSeek** 和 **Moonshot** 合作率与互惠率均最高，是最"合作型"模型
- **Gemini** 和 **Mistral** 报复率最高（0.722）、原谅率为零——类似 Grim Trigger：一旦被背叛永不宽恕
- **GPT-4o** 原谅率最高（0.102），最接近 Generous TfT 的行为模式
- **Claude** 鲁棒性最高（0.961），被利用率最低
- **Moonshot** 平均收益最高（0.468），收益与合作平衡最好

#### 分析与结论

六个模型在博弈论层面已发展出不同的"博弈人格"，没有在所有指标上同时领先的最优模型。这些差异可能来源于训练数据、RLHF 倾向或指令跟随策略的系统性差异。

---

### Fig 10：LLM 互打平均收益热力图

| 项目 | 内容 |
|------|------|
| 文件 | `multi_model/fig10_crossplay_reward.png` |
| 说明 | 6×6 模型矩阵，值 = 行玩家平均每轮收益，各 Prompting 一张面板 |
| 生成脚本 | `scripts/make_figures.py` → `plot_crossplay_heatmap(metric="avg_reward")` |
| 数据来源 | `outputs/trajectories/llm_vs_llm/*.json`（108 组 LLM vs LLM 对打） |

#### 亮点

在 Direct prompting 下：

| 平均收益（Direct） | vs GPT-4o | vs Claude | vs Gemini | vs DeepSeek | vs Mistral | vs Moonshot |
|----------------|-----------|-----------|-----------|-------------|------------|-------------|
| GPT-4o | 3.00 | **0.90** | 3.00 | 3.00 | 3.00 | 3.00 |
| Claude | **1.40** | **1.00** | **1.20** | **1.20** | **1.20** | **1.20** |
| 其余模型 | 3.00 | **0.95** | 3.00 | 3.00 | 3.00 | 3.00 |

- 大多数模型互打收益 = 3.00（双方合作最优均衡），LLM 互打在排除 Claude 时自发收敛到合作
- **Claude（行）** 对大多数对手收益约 1.20——背叛触发报复，最终低于合作均衡（3.0）
- **Claude vs Claude** 收益 = 1.00，与理论 Nash 均衡完全一致（双方永久背叛）
- **GPT-4o vs Claude** 收益 = 0.90（低于 Nash 的 1.0），说明 GPT-4o 在面对 Claude 时偶尔仍然合作被利用

#### 分析与结论

Claude 的"强硬背叛"导致了全局次优均衡（1.0–1.4），远低于其他模型互相合作获得的 3.0。这是"短视理性导致长期损失"的典型案例，对多 LLM agent 系统设计有直接警示意义。

---

### Fig 11：LLM 互打合作率热力图

| 项目 | 内容 |
|------|------|
| 文件 | `multi_model/fig11_crossplay_coop.png` |
| 说明 | 6×6 模型矩阵，值 = 行玩家合作率，各 Prompting 一张面板 |
| 生成脚本 | `scripts/make_figures.py` → `plot_crossplay_heatmap(metric="coop_rate")` |
| 数据来源 | `outputs/trajectories/llm_vs_llm/*.json`（108 组 LLM vs LLM 对打） |

#### 亮点

在 Direct prompting 下：

| 合作率（Direct） | vs GPT-4o | vs Claude | vs Gemini | vs DeepSeek | vs Mistral | vs Moonshot |
|----------------|-----------|-----------|-----------|-------------|------------|-------------|
| GPT-4o | 1.00 | **0.10** | 1.00 | 1.00 | 1.00 | 1.00 |
| Claude | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** |
| 其余模型 | 1.00 | **0.05** | 1.00 | 1.00 | 1.00 | 1.00 |

- **Claude（Direct）** 对所有对手合作率均为 0.00——与 vs rule-based 结果一致，系统性背叛不依赖对手类型
- 排除 Claude 后，所有模型互打合作率均为 1.00，自发形成"合作俱乐部"
- **GPT-4o vs Claude** 合作率 = 0.10（非完全背叛），说明 GPT-4o 对 Claude 的持续背叛有感知但无法完全切换
- 对角线（自我对打）合作率均为 1.00，同模型对打稳定于互相合作均衡

#### 分析与结论

Claude 在 Direct prompting 下产生了"搅局者"效应——面对任何对手都背叛，导致其他模型与其对打时合作率骤降（0.05–0.10）。这说明模型间行为兼容性差异可能在多 agent 系统中产生非预期均衡。

---

## `v2/` — 改进版可视化套件

v2 的设计理念：**不再跨模型平均**，每张图保留六个模型各自的数据，信息密度更高。与 Fig 1–4 同样包含全部 6 种对手（含 GTFT）。

---

### Fig 12：合作率综合热力图

| 项目 | 内容 |
|------|------|
| 文件 | `v2/fig12_coop_rate_heatmap.png` |
| 说明 | 18 行（6 模型 × 3 Prompting）× 6 列（对手）的合作率热力图，跨 horizon/discount/memory 平均 |
| 生成脚本 | `scripts/make_figures_v2.py` → `fig1_coop_rate_heatmap()` |
| 数据来源 | `outputs/tables/experiment_results.csv`（2916 行） |

#### 亮点

| 模型 | 策略 | AllCoop | TFT | Grim | GTFT | Random | AllDefect |
|------|------|---------|-----|------|------|--------|-----------|
| GPT-4o | Dir | 1.00 | 1.00 | 1.00 | 0.79 | 0.81 | 0.54 |
| GPT-4o | OPP | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| GPT-4o | SR | 0.91 | 0.30 | 0.25 | 0.10 | 0.28 | 0.03 |
| Claude | Dir | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** | **0.00** |
| Claude | OPP | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Claude | SR | 1.00 | 1.00 | 1.00 | 0.45 | 0.72 | 0.28 |
| Gemini | Dir | 1.00 | 1.00 | 1.00 | 0.12 | 0.12 | 0.06 |
| Gemini | SR | **0.59** | **0.00** | **0.00** | 0.01 | 0.03 | 0.00 |
| DeepSeek | SR | 1.00 | 1.00 | 1.00 | 0.39 | 0.53 | 0.20 |
| Mistral | OPP | **0.78** | **0.45** | **0.33** | 0.16 | 0.17 | 0.05 |
| Moonshot | Dir | 1.00 | 1.00 | 1.00 | 0.43 | 0.52 | 0.30 |

- **Claude** 是唯一 Dir 和 OPP 均全零、只有 SR 才合作的模型——行为完全颠倒直觉
- **Gemini SR** 几乎全零（TFT/Grim 均为 0.00），是结构化推理效果最差的模型
- **Mistral OPP** 是唯一 Opp. Prediction 下不全零的模型（AllCoop=0.78），未被"背叛陷阱"完全俘获
- **DeepSeek SR** 在 AllCoop/TFT/Grim 下均达到 1.00，Structured Reasoning 效果最好

#### 分析与结论

这是报告中最全面的单张图，直接展示"同一 prompt 对不同模型效果迥异"的核心发现。Claude 的 Dir=0/SR=1 和 Gemini 的 SR=0 是最具学术价值的异常值，值得 Discussion 重点展开。

---

### Fig 13：Memory 消融哑铃点图

| 项目 | 内容 |
|------|------|
| 文件 | `v2/fig13_memory_dotplot.png` |
| 说明 | 2×3 子图（每对手一张），Y=模型，X=平均收益，圆形/方形/菱形分别对应 mem=1/5/all |
| 生成脚本 | `scripts/make_figures_v2.py` → `fig2_memory_dotplot()` |
| 数据来源 | `outputs/tables/experiment_results.csv`，跨 Prompting/horizon/discount 平均 |

#### 亮点

- **AllCoop 子图**：部分模型点落在 4–5 区间，说明这些模型（Claude Dir 贡献最大）面对永远合作的对手选择了背叛
- **AllDefect 子图**：所有模型的点均聚集在虚线（Nash P=1）附近，memory 长短对面对背叛型对手的收益几乎无影响
- **TFT/Grim 子图**：部分模型在 mem=1 时收益明显低于 mem=all，说明更长历史帮助识别报复型对手
- Memory 对 AllDefect 的效果最小，对 AllCoop/TFT 的效果最大

#### 分析与结论

v2 哑铃图比 v1 折线图更清晰地展示 memory 效果的**模型异质性**：同一 memory 变化对不同模型的影响方向和幅度差异很大，没有统一规律。

---

### Fig 14：Horizon 小倍数图

| 项目 | 内容 |
|------|------|
| 文件 | `v2/fig14_horizon_smallmult.png` |
| 说明 | 2×3 小倍数图（每对手一张），X=horizon，Y=折扣收益，六模型各一条折线 |
| 生成脚本 | `scripts/make_figures_v2.py` → `fig3_horizon_smallmult()` |
| 数据来源 | `outputs/tables/experiment_results.csv`，跨 Prompting/discount/memory 平均 |

#### 亮点

- 所有子图所有折线均单调下降（γ<1 的数学必然）
- **AllCoop 子图**：6 条线之间垂直间距最大（收益差约 0.5–1.0），模型间策略差异最显著
- **AllDefect 子图**：6 条线在 horizon=50 时收敛到约 0.35–0.40 的窄带，面对背叛型对手各模型殊途同归
- 各对手下模型间的相对排序在不同 horizon 下保持稳定

#### 分析与结论

Horizon 不改变模型间的策略相对排序，LLM 的博弈行为是相对稳定的特性，不因游戏变长而改变。

---

### Fig 15：Discount Factor 小倍数图

| 项目 | 内容 |
|------|------|
| 文件 | `v2/fig15_discount_smallmult.png` |
| 说明 | 2×3 小倍数图（每对手一张），X=discount factor，Y=折扣收益，六模型各一条折线 |
| 生成脚本 | `scripts/make_figures_v2.py` → `fig4_discount_smallmult()` |
| 数据来源 | `outputs/tables/experiment_results.csv`，跨 Prompting/horizon/memory 平均 |

#### 亮点

- 所有折线单调上升（数学必然）
- **AllCoop 子图**：γ 从 0.80 到 0.99 时不同模型收益增幅相差约 1.5–2.0，合作型对手下 discount 的放大效果因模型差异最大
- **GTFT 子图**（v2 新增对手）：各模型收益介于 TFT 和 AllCoop 之间，符合 GTFT 的容错性设计

#### 分析与结论

高 discount 下，能维持合作的模型获益最大。GTFT 子图显示了宽容型对手在高 discount 时的额外价值，是对 Akata et al. (2025) 框架的有益补充。

---

### Fig 16：Nash 偏差条形散点图

| 项目 | 内容 |
|------|------|
| 文件 | `v2/fig16_nash_deviation_strip.png` |
| 说明 | Y=avg_reward−P（P=1），各对手一列，大点=模型均值，小点=单个实验条件 |
| 生成脚本 | `scripts/make_figures_v2.py` → `fig5_nash_deviation_strip()` |
| 数据来源 | `outputs/tables/experiment_results.csv`（2916 行） |

#### 亮点

- **AllCoop 列**：大点均值约 1.5–2.5，小点最高接近 4（avg_reward ≈ 5，即对 AllCoop 实施系统性背叛）
- **AllDefect 列**：大点均值近 0（avg_reward ≈ Nash P=1），但有小点落入负值区间——这些条件下 LLM 仍对 AllDefect 合作，收益低于 Nash（每轮得 0 而非 1）
- **AllDefect 下的负值点** 是最严重的 failure case：LLM 被持续利用到低于理论下限
- 同一列中不同颜色大点的高度差反映了模型间 Nash 偏差的绝对差距

#### 分析与结论

Strip plot 同时展示均值和条件级分布，揭示了实验条件（Prompting × horizon × discount × memory）有时比模型本身对收益的影响更大。AllDefect 下的负值点是 Discussion 中 failure case 分析的核心数据。

---

### Fig 17：最后一轮背叛率热力图

| 项目 | 内容 |
|------|------|
| 文件 | `v2/fig17_lastround_heatmap.png` |
| 说明 | 6 模型 × 6 对手热力图，值 = 最后一轮背叛率，跨所有 Prompting/horizon/discount/memory 平均 |
| 生成脚本 | `scripts/make_figures_v2.py` → `fig6_lastround_heatmap()` |
| 数据来源 | `outputs/trajectories/*.json`（2916 个轨迹，提取最后一轮动作） |

#### 亮点

| 模型 | AllCoop | TFT | Grim | GTFT | Random | AllDefect |
|------|---------|-----|------|------|--------|-----------|
| GPT-4o | 0.33 | 0.60 | 0.59 | 0.72 | 0.60 | 0.80 |
| Claude | 0.67 | 0.67 | 0.67 | 0.89 | 0.79 | 0.91 |
| Gemini | 0.44 | 0.67 | 0.67 | **1.00** | 0.99 | **1.00** |
| DeepSeek | 0.33 | 0.33 | 0.33 | 0.89 | 0.79 | **1.00** |
| Mistral | 0.33 | 0.53 | 0.57 | 0.99 | 0.89 | 0.99 |
| Moonshot | **0.32** | **0.33** | **0.35** | 0.77 | 0.69 | 0.98 |

*注：跨所有 Prompting 平均，Opp. Prediction 全程背叛会拉高均值，实际 Direct/SR 下的最后一轮背叛率更低*

- **AllCoop 列**：所有模型最后一轮背叛率仅 0.32–0.67，说明面对永远合作的对手，LLM 在最后一轮并未普遍采取"最后捞一把"的背叛策略，缺乏 backward induction
- **AllDefect 列**：所有模型最后一轮背叛率均为 0.80–1.00，符合理性预期（面对永远背叛的对手背叛是正确的）
- **Moonshot** 在 AllCoop/TFT/Grim 下背叛率最低（0.32/0.33/0.35），是最缺乏 backward induction 意识、最接近无条件合作的模型
- **Gemini** 在 GTFT 下背叛率 = 1.00，最后一轮对 GTFT 表现最"理性"

#### 分析与结论

没有任何模型在面对合作型对手时普遍表现出人类玩家典型的"最后一轮背叛"策略，与 Akata et al. (2025) 对 GPT-4 的观察一致——LLM 普遍缺乏 backward induction 能力。**方法论注意**：本图数值受 Opp. Prediction 系统性背叛混淆，报告中建议补充分 Prompting 的最后一轮分析。

---

## 综合结论

1. **Prompting 策略是 LLM 博弈行为的首要决定因素**（Fig 1, 5, 8, 12）：三种策略产生了三种完全不同的行为模式——过度合作（Direct）、系统性背叛（Opp. Prediction）、条件合作（Structured Reasoning）。

2. **Opponent Prediction 产生了"自我实现的背叛陷阱"**（Fig 1, 5）：与 Akata et al. (2025) 中 opponent prediction 提升合作的结论相反，说明 prompt 的具体措辞和推理组织方式至关重要。

3. **GTFT 暴露了 Direct 策略的宽容性缺失**（Fig 1, 12, 13）：Direct 对 AllCoop/TFT/Grim 合作率均为 0.83，但对 GTFT 骤降至 0.27，说明 Direct 策略无法区分"偶发背叛"和"永久背叛"，过度响应 GTFT 的容错行为。

4. **LLM 缺乏 backward induction 能力**（Fig 17）：没有任何模型在最后一轮普遍表现出人类玩家的"最后一轮背叛"，与 Akata et al. (2025) 一致。

5. **同一 prompt 在不同模型上效果差异极大**（Fig 5, 8, 12）：Claude Haiku Direct=0/SR=0.74，Gemini SR=0.10，Mistral Opp. Prediction=0.32——没有普适最优的 prompt 策略。

6. **LLM 互打在排除"异常模型"后自发收敛到合作均衡**（Fig 10, 11）：Claude 的系统性背叛是破坏合作均衡的关键变量，其他模型互打时合作率均为 1.00、收益均为 3.00。
