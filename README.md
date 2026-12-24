# PolyMind: Exploring Width Scaling for Reflective Reasoning in Language Agents

[![Venue](https://img.shields.io/badge/Submission-NeurIPS-blue.svg)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation and auditable experimental artifacts for **PolyMind: Exploring Width Scaling for Reflective Reasoning in Language Agents**.

> **Paper Status & Hardware Release Note**
> - **Ongoing Verification & Upcoming arXiv Camera-Ready**: This manuscript has been submitted to **NeurIPS**. During our ongoing cross-checking and audit of the experimental logs, we observed that **several empirical figures are not yet fully stabilized across seeds and evaluation budgets**. We are actively refining the training stability, reducer design, and full-split verification, and will release an **updated arXiv version as the final camera-ready (CR)** once every result is thoroughly verified.
> - **2× 80GB GPU Adaptation**: This open-source release is engineered for practical **2× 80GB GPU** setups (decoupled vLLM rollout serving on GPU 1 + PEFT multi-LoRA policy optimization on GPU 0), adopting pragmatic training/evaluation trade-offs (1,200 curated training tasks across 5 benchmarks, three rank-16 role adapters totaling ~62.9M trainable parameters, and paired evaluation suites of 480 tasks on Llama-3.1-8B-Instruct and 360 tasks on DeepSeek-V4.1-Flash).
> - **Lightweight Repository Design**: To keep cloning fast and repository size minimal, only a verified 60-item sampled subset (`data/samples/`, 10 real examples per benchmark with exact HuggingFace source indices) is bundled for low-cost verification; full datasets of any scale can be fetched in one command via [`scripts/load_datasets.py`](scripts/load_datasets.py).

---

## Architecture Overview

Instead of scaling reflection purely vertically through deep serial critique chains that suffer from anchoring and saturation, **PolyMind** scales test-time reflection horizontally across isolated, complementary workers orchestrated by an adaptive width planner and an evidence-preserving structured reducer (`PolyBrief`).

```mermaid
flowchart LR
    T["Task Input & Evaluator"] --> A["Frozen Actor"]
    A --> E{"Verifier / Feedback"}
    E -- "Pass" --> O["Final Answer"]
    E -- "Fail (Cycle t <= T)" --> P["Adaptive Width Planner"]
    M["Parametric Width Memory Prior"] -. "K & Scope Prior" .-> P
    P --> S["Scope Matrix (K in 1..8, L in 64..512)"]
    S --> W1["Worker 1 (Scope 1, Isolated)"]
    S --> W2["Worker 2 (Scope 2, Isolated)"]
    S --> WK["Worker K (Scope K, Isolated)"]
    W1 --> R["Evidence-Preserving Reducer (PolyBrief)"]
    W2 --> R
    WK --> R
    R --> B["Strategy / Keep / Revise / Verify"]
    B --> A
```

Core design pillars (see [`docs/METHODS.md`](docs/METHODS.md) for technical details):
- **Adaptive Width Planner & Orthogonal Scope Matrix**: Dynamically selects worker width $K \in [1, 8]$, per-worker token budget $L \in [64, 512]$, and disjoint inspection scopes with negative boundary constraints to eliminate redundant reviews.
- **Context-Isolated Parallel Workers**: All $K$ workers run concurrently in a single batched pass without observing sibling critiques, preventing groupthink while keeping wall-clock latency bounded.
- **Evidence-Preserving Structured Reduction (`PolyBrief`)**: Synthesizes worker reports into a compact action brief (`Strategy`, `Keep`, `Revise`, `Verify`) that retains concrete minority evidence (counterexamples, calculation mismatches, verbatim passage quotes) rather than washing it out via majority voting.
- **Role-Balanced Policy Optimization & Parametric Width Memory**: Trains three role-specific rank-16 LoRA adapters (planner, worker, reducer; ~62.9M parameters total on Llama-3.1-8B-Instruct) with balanced $\frac{1}{3}$ role gradient weighting, asymmetric clipping, invalid-branch credit masking, and a lightweight parametric width memory prior while keeping the base actor frozen.

### Key Formulations ↔ Source Code

| Concept | Formulation | Implementation |
|---|---|---|
| **Worker Compute Budget** | $C_{\text{work}} = \sum_{t=1}^{T} K_t L_t$ | [`EngineConfig`](polymind/config.py#L40-L58), [`PolyMindEngine._step_width`](polymind/engine.py#L93-L157) |
| **Cycle Context** | $u_t = (x, y_{t-1}, e_{t-1})$ | [`format_context`](polymind/prompts.py#L71-L89) |
| **Width Decision & Scope Matrix** | $\Omega_t = (S_t, B_t, C_t) \sim p_\phi(\cdot \mid u_t),\; S_t = [(s_{t,i}, c_{t,i})]_{i=1}^{K_t}$ | [`planner_prompt`](polymind/prompts.py#L92-L132), [`parse_plan`](polymind/prompts.py#L135-L168) |
| **Isolated Parallel Workers** | $z_{t,i} \sim p_\psi(\cdot \mid u_t, s_{t,i}, c_{t,i}, L_t)$ | [`worker_prompt`](polymind/prompts.py#L171-L202), [`PolyMindEngine._step_width`](polymind/engine.py#L183-L202) |
| **PolyBrief Reduction & Revision** | $b_t \sim p_\rho(\cdot \mid u_t, z_{t,1:K_t}, C_t),\; y_t \sim p_\theta(\cdot \mid x, b_t)$ | [`reducer_prompt`](polymind/prompts.py#L223-L269), [`actor_revise_prompt`](polymind/prompts.py#L272-L329) |
| **Group-Normalized Advantage** | $R_g = \mathbb{I}[E(x, y_t^g)=\text{pass}],\; \hat{A}_g = \frac{R_g - \mu_R}{\sigma_R + \epsilon}$ | [`compute_advantages`](polymind/trainer.py#L26-L47) |
| **Role-Balanced Policy Objective** | $\mathcal{L}_g = \frac{1}{3}\!\left(J(o_g^{\text{plan}}, \hat{A}_g) + \frac{1}{K_g}\sum_{i=1}^{K_g} J(o_{g,i}^{\text{work}}, \hat{A}_g) + J(o_g^{\text{red}}, \hat{A}_g)\right)$ | [`collect_weighted_calls`](polymind/trainer.py#L66-L126), [`RoleLearner.rl_step`](polymind/trainer.py#L356-L476) |
| **Parametric Width Memory** | $\mathcal{D}_{\text{width}} = \{(u_j, \Omega_j, R_j)\}_{j=1}^N \to F_\eta(u_t)$ | [`WidthMemory.add` / `fit` / `prior`](polymind/memory.py#L46-L280) |
| **Scope Diversity Audit** | Pairwise n-gram cosine similarity & near-duplicate rate | [`scope_similarity` / `plan_diversity`](polymind/metrics.py#L19-L46) |

---

## Experimental Results

All numbers reported below are directly computed from and cross-checked against the raw auditable artifacts in [`results/benchmark_summary.json`](results/benchmark_summary.json) and [`results/evals/`](results/evals/).

### 1. Main Benchmark Results — `Llama-3.1-8B-Instruct` (480 Paired Tasks: 80 × 6, 2× 80GB GPUs)

| Method | HumanEval | MBPP | GSM8K | MATH | HotpotQA | 2Wiki | **Macro-6** | Tok/Q | Rel. Cost | Avg K | Near-Dup | Mean Sim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 65.0 | 50.0 | 81.2 | 42.5 | 62.5 | 27.5 | **54.8** | 647 | 1.00x | — | — | — |
| CoT | 66.2 | 45.0 | 86.2 | 48.8 | 50.0 | 28.8 | **54.2** | 885 | 1.37x | — | — | — |
| Self-Consistency | 58.8 | 47.5 | 87.5 | 55.0 | 57.5 | 31.2 | **56.2** | 4,403 | 6.81x | — | — | — |
| Self-Refine | 81.2 | 57.5 | 87.5 | 56.2 | 67.5 | 52.5 | **67.1** | 5,491 | 8.49x | — | — | — |
| Reflexion | 75.0 | 58.8 | 87.5 | 52.5 | 71.2 | 48.8 | **65.6** | 6,288 | 9.72x | — | — | — |
| Retroformer | 76.2 | 58.8 | 93.8 | 53.8 | 65.0 | 56.2 | **67.3** | 7,818 | 12.09x | — | — | — |
| Depth+RL (62.9M, r=48) | 76.2 | 58.8 | 88.8 | 52.5 | 75.0 | 57.5 | **68.1** | 6,749 | 10.43x | — | — | — |
| DoT | 77.5 | 60.0 | 90.0 | 51.2 | 70.0 | 58.8 | **67.9** | 5,502 | 8.51x | — | — | — |
| ParamMem | 76.2 | 57.5 | 87.5 | 51.2 | 68.8 | 51.2 | **65.4** | 6,902 | 10.67x | — | — | — |
| Parallel-Union | 76.2 | 56.2 | 85.0 | 53.8 | 67.5 | 52.5 | **65.2** | 6,931 | 10.72x | 4.00 | 100.0% | 1.00 |
| Parallel-Summary | 76.2 | 55.0 | 88.8 | 50.0 | 68.8 | 48.8 | **64.6** | 8,272 | 12.79x | 4.00 | 100.0% | 1.00 |
| Parallel-Vote | 77.5 | 56.2 | 88.8 | 51.2 | 67.5 | 52.5 | **65.6** | 7,888 | 12.20x | 4.00 | 100.0% | 1.00 |
| PolyMind-Prompt (0M) | 73.8 | 57.5 | 87.5 | 50.0 | 63.8 | 43.8 | **62.7** | 8,749 | 13.53x | 3.91 | 23.5% | 0.11 |
| PolyMind-SFT (62.9M) | 70.0 | 56.2 | 90.0 | 51.2 | 75.0 | 55.0 | **66.2** | 8,277 | 12.80x | 3.71 | 12.4% | 0.19 |
| PolyMind (T=2, 62.9M) | 72.5 | 55.0 | 88.8 | 57.5 | 78.8 | 60.0 | **68.8** | 10,351 | 16.00x | 4.00 | 21.1% | 0.26 |
| PolyMind (T=3, 62.9M) | 76.2 | 63.8 | 92.5 | 55.0 | 76.2 | 65.0 | **71.5** | 11,861 | 18.34x | 3.97 | 21.9% | 0.25 |
| **PolyMind (Full, 62.9M)** | **81.2** | 62.5 | **95.0** | **60.0** | **83.8** | **65.0** | **74.6** | 18,752 | 28.99x | 4.00 | 19.4% | 0.24 |

- **Statistical Significance vs. Strongest Capacity-Matched Baseline (`Depth+RL`, 68.1%)**:
  - `PolyMind (Full)`: **+6.46 pp** (45 wins, 14 losses, 421 ties; exact two-sided McNemar $p = 6.531 \times 10^{-5}$), averaging **1.37** reflection cycles vs. **1.79** for `Depth+RL` and **1.85** for `Retroformer`.
  - `PolyMind (T=3)`: **+3.33 pp** (38 wins, 22 losses, 420 ties; McNemar $p = 0.05189$), averaging **1.10** cycles.

![Main Results on Llama-3.1-8B-Instruct](figures/main_results_llama_31_8b_instruct.png)

![Capacity-Controlled Comparison on Llama-3.1-8B-Instruct](figures/capacity_scaling_llama_31_8b_instruct.png)

---

### 2. Main Benchmark Results — `DeepSeek-V4.1-Flash` (360 Paired Tasks: 60 × 6)

| Method | HumanEval | MBPP | GSM8K | MATH | HotpotQA | 2Wiki | **Macro-6** | Tok/Q | Avg Cycles | Latency (s/Q) | Near-Dup | Mean Sim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 93.3 | 78.3 | 100.0 | 95.0 | 63.3 | 58.3 | **81.4** | 540 | 0.00 | 0.20 | — | — |
| CoT | 95.0 | 78.3 | 96.7 | 95.0 | 58.3 | 80.0 | **83.9** | 704 | 0.00 | 0.33 | — | — |
| Self-Consistency | 95.0 | 80.0 | 100.0 | 95.0 | 56.7 | 80.0 | **84.4** | 3,533 | 0.00 | 0.99 | — | — |
| Self-Refine | 98.3 | 86.7 | 100.0 | 95.0 | 76.7 | 81.7 | **89.7** | 1,791 | 0.52 | 1.52 | — | — |
| Reflexion | 96.7 | 90.0 | 100.0 | 95.0 | 76.7 | 80.0 | **89.7** | 2,034 | 0.53 | 1.21 | — | — |
| Retroformer | 98.3 | 93.3 | 100.0 | 96.7 | 83.3 | 83.3 | **92.5** | 2,294 | 0.59 | 1.50 | — | — |
| DoT | 96.7 | 93.3 | 100.0 | 96.7 | 78.3 | 85.0 | **91.7** | 1,854 | 0.49 | 1.09 | — | — |
| ParamMem | 100.0 | 88.3 | 100.0 | 95.0 | 75.0 | 81.7 | **90.0** | 2,097 | 0.51 | 0.89 | — | — |
| Parallel-Union | 96.7 | 90.0 | 100.0 | 95.0 | 73.3 | 78.3 | **88.9** | 2,724 | 0.31 | 0.54 | 100.0% | 1.00 |
| Parallel-Summary | 98.3 | 88.3 | 100.0 | 95.0 | 75.0 | 75.0 | **88.6** | 3,096 | 0.31 | 0.90 | 100.0% | 1.00 |
| Parallel-Vote | 96.7 | 88.3 | 100.0 | 95.0 | 75.0 | 76.7 | **88.6** | 3,012 | 0.31 | 0.77 | 100.0% | 1.00 |
| PolyMind-Prompt | 96.7 | 88.3 | 100.0 | 95.0 | 71.7 | 76.7 | **88.1** | 3,341 | 0.32 | 1.35 | 12.1% | 0.15 |
| **PolyMind** | 98.3 | 91.7 | **100.0** | **96.7** | **85.0** | **86.7** | **93.1** | 6,942 | 0.56 | **0.47** | **4.0%** | **0.18** |

- `PolyMind` achieves the highest Macro-6 (**93.1%**, +0.56 pp over `Retroformer` 92.5% with 7 wins vs. 5 losses on 360 paired tasks) while reducing end-to-end wall-clock latency to **0.47 s/Q** (**3.2× faster** than `Retroformer`'s 1.50 s/Q) via concurrent worker execution and driving scope near-duplication down to **4.0%** (vs. 100.0% for naive parallel baselines).

![Main Results on DeepSeek-V4.1-Flash](figures/main_results_deepseek_v41_flash.png)

---

### 3. Ablation Studies & Scope Diversity Audit

| Variant | Llama-3.1-8B Macro-6 | Delta vs. PolyMind | Near-Dup | DeepSeek-V4.1-Flash Macro-6 | Delta vs. PolyMind | Near-Dup |
|---|---:|---:|---:|---:|---:|---:|
| **PolyMind (Full)** | **74.6** | — | 19.4% | **93.1** | — | 4.0% |
| w/o Scope Matrix | 68.8 | -5.8 pp | 100.0% | 88.6 | -4.4 pp | 100.0% |
| w/o PolyBrief | 67.7 | -6.9 pp | 33.6% | 88.6 | -4.4 pp | 8.7% |
| Fixed $K, L$ | 67.5 | -7.1 pp | 28.8% | 87.8 | -5.3 pp | 24.1% |
| w/o Role-Balance | 67.5 | -7.1 pp | 28.2% | — | — | — |
| w/o Verify Field | 67.1 | -7.5 pp | 31.7% | 88.9 | -4.2 pp | 12.9% |
| w/o Context Isolation | 66.2 | -8.3 pp | 33.4% | — | — | — |
| w/o Width Memory | 66.2 | -8.3 pp | 21.8% | — | — | — |

![Ablation Study on Llama-3.1-8B-Instruct](figures/ablations_llama_31_8b_instruct.png)

![Scope Allocation Diversity on Llama-3.1-8B-Instruct](figures/scope_diversity_llama_31_8b_instruct.png)

---

### 4. Scaling Sweeps, Conflict Audit ($K=8$), & RL Stability

| Diagnostic Study | Setting | Key Measured Outcome | Artifact |
|---|---|---|---|
| **Depth Saturation** (`Llama-3.1-8B`, 180 tasks) | $T \in \{1,2,3,5,10\}$ | Depth-only plateaus at **70.00%** ($T=5 \to 10$: **+0.00 pp**); PolyMind climbs **63.89 → 69.44 → 75.00 → 76.11%** ($T=1 \to 4$) | [`sweeps.json`](results/evals/llama31_8b/sweeps.json) |
| **Width Scaling** (`Llama-3.1-8B`, 180 tasks) | $K \in \{1,2,4,8\}$ | Oracle width scales **65.00 → 76.67%** (+11.67 pp); standard reduction peaks at $K=4$ (**67.22%**); evidence-guided reduction continues scaling to $K=8$ (**68.33%**) | [`sweeps_adaptive.json`](results/evals/llama31_8b/sweeps_adaptive.json) |
| **Conflict / Minority Audit ($K=8$)** | Rescue rate when 1 vs. $\ge 2$ workers spot defect | Fixed reduction: **13.3%** (single-worker) / **36.8%** (multi-worker); Evidence-guided: **17.6%** (single-worker) / **61.9%** (multi-worker) | [`sweeps_adaptive.json`](results/evals/llama31_8b/sweeps_adaptive.json) |
| **RL Role-Balance (Fresh LoRA, 25 steps)** | Role-Balanced vs. Unbalanced | Role-Balanced stabilizes width ($K$: **4.22 → 4.58**, max 4.84, reward **0.204**); Unbalanced drifts upward ($K$: **4.18 → 5.13**, max **5.27**, reward **0.196**) | [`rl_stability.json`](results/evals/llama31_8b/rl_stability.json) |
| **RL Role-Balance (SFT-Initialized)** | 90-step Role-Balanced vs. 30-step Unbalanced | Role-Balanced climbs **0.362 → 0.512** reward ($K=3.97$); Unbalanced collapses to **0.158** reward | [`rl_stability.json`](results/evals/llama31_8b/rl_stability.json) |

![Budget & Scaling Sweeps on Llama-3.1-8B-Instruct](figures/budget_sweeps_llama31_8b.png)

![Role-Balanced Normalization RL Stability](figures/role_balance_stability.png)

---

## Discussion: Strengths & Trade-offs

- **Where PolyMind Excels**: PolyMind delivers its largest margins on tasks requiring simultaneous verification across multiple reasoning dimensions—most notably multi-hop QA (`HotpotQA` **83.8%** vs. **75.0%** best baseline on Llama-3.1-8B; `2WikiMultihopQA` **65.0%** vs. **58.8%** on Llama-3.1-8B and **86.7%** vs. **85.0%** on DeepSeek-V4.1-Flash) and competition math (`MATH` **60.0%** vs. **56.2%** on Llama-3.1-8B)—lifting overall **Macro-6** to the top spot on both backbones while requiring fewer sequential reflection cycles and lower concurrent API wall-clock latency (**0.47 s/Q** vs. **1.50 s/Q**).
- **Where Specific Baselines Can Match or Slightly Edge Ahead**:
  1. *High-accuracy, single-function coding on frontier models*: On `DeepSeek-V4.1-Flash`, `Retroformer`/`DoT` edge ahead by one item on `MBPP` (**93.3%** vs. **91.7%**, 1/60 tasks) and `ParamMem` hits **100.0%** vs. **98.3%** on `HumanEval` (1/60 tasks). When the frozen actor already solves over 90% of compact coding prompts on the first pass, decomposing a short patch across multiple parallel scopes can occasionally introduce slight over-editing compared with lightweight single-thread revision.
  2. *2× 80GB GPU adaptation & finite sample variance*: Because this release operates within a practical 2× 80GB GPU compute budget (rank-16 LoRA adapters trained for 45–90 RL steps and evaluated on 60–80 paired tasks per benchmark), a single task shifts a per-benchmark score by **1.25–1.67 pp**, and running extra reflection cycles (`T=4` vs. `T=3`) can slightly trade off compact code pass rate (`MBPP` 62.5% vs. 63.8% on Llama-3.1-8B) for substantial gains on harder math and multi-hop QA.
  3. *Lone minority evidence at very wide budgets ($K=8$)*: While evidence-guided reduction raises multi-worker defect rescue from **36.8%** to **61.9%** at $K=8$, rescuing a defect spotted by only **one** out of eight workers remains challenging (**17.6%**), motivating continued refinement of reducer salience weighting in our upcoming camera-ready release.
  4. *Token-volume vs. latency trade-off*: Parallel width consumes more aggregate tokens per question than single-thread critique in exchange for fewer sequential cycles and lower wall-clock latency under concurrent execution; on strictly token-constrained, single-step tasks, lightweight depth baselines remain a viable option.

---

## Research & Engineering Notes

The initial idea behind PolyMind dates back to **2024**, when we were working on multi-agent systems and were inspired by **multi-agent debate** to rethink how parallel agents could critique reasoning from complementary angles rather than repeating serial self-reflection—though we only formally began building and validating the full framework in **2026**. Bringing PolyMind to life and auditing it on a practical **2× 80GB GPU** setup surfaced several non-obvious pitfalls that shaped our current design and directly motivate our ongoing revisions for the upcoming arXiv camera-ready release.

### 1. Pitfalls We Hit Along the Way
- **Unbalanced RL Gradient Drift & Reward Collapse**: Early online RL runs without per-role normalization quickly drifted toward wide, noisy allocations. On fresh LoRA initialization, mean width climbed from `4.18 → 5.13` (peaking at `5.27`), while on SFT-initialized runs without role balancing, rollout reward collapsed to `0.158` within 30 updates.
- **Duplicate Reviews & Lone-Minority Suppression**: Launching parallel workers without orthogonal scope constraints collapses diversity (`100.0%` near-duplicate scopes, `Mean Sim = 1.00`). Even with learned scopes at `K = 8`, when only **1 out of 8** workers catches a real bug, standard compression rescues only `13.3%–17.6%` of cases (compared with `61.9%` when `>= 2` workers corroborate the defect).
- **Malformed-Plan Credit Leakage & Cycle Oscillation**: During early RL exploration, fallback/malformed planner JSON or empty worker outputs occasionally rode along on a passing actor revision and received positive policy credit. Across multi-cycle runs, the frozen actor could also oscillate back to a previously failed draft unless ruled-out answers were explicitly tracked.
- **Data Stability & Measurement Variance**: While auditing our logs under the 2× 80GB GPU scale (60–80 paired tasks per benchmark, 45–90 online RL updates), we noticed noticeable run-to-run variance on compact, high-accuracy coding tasks (`MBPP` / `HumanEval`), where a single problem flips accuracy by `1.25–1.67 pp`.

### 2. Our Intuition & Suspected Root Causes
- **Why width drifts in naive RL**: Wider rollouts generate `K` times more worker tokens than narrow ones; under uniform per-call weighting, worker token volume overwhelms planner and reducer gradients, incentivizing redundant fan-out. Equal `1/3` role weighting plus invalid-branch positive credit masking eliminates this bias.
- **Why lone minority evidence gets lost at `K = 8`**: Compressing eight long critiques into one compact brief creates an attention bottleneck—seven fluent "looks reasonable" reports easily outvote one terse counterexample unless the reducer explicitly prioritizes falsifiable evidence (`PATCH` vs. `RETHINK` + concrete `Verify` checks).
- **Why some sub-benchmarks fluctuate**: On frontier or heavily saturated single-function prompts (>90% pass@1), horizontal decomposition has narrow headroom and can occasionally over-edit an almost-correct draft, whereas multi-hop QA and hard math benefit consistently from inspecting orthogonal failure axes in parallel.

### 3. Next Steps Toward the Final arXiv Camera-Ready
1. **Stabilizing All Numbers**: Run multi-seed, full-split evaluations across all six benchmarks and publish tight confidence intervals in the updated arXiv CR manuscript.
2. **Closing the `K = 8` Minority-Evidence Gap**: Upgrade reducer salience scoring and lightweight deterministic verification hooks so lone high-evidence worker findings survive compression closer to the `76.7%–78.9%` oracle width ceiling.
3. **Confidence-Gated Width Allocation**: Add calibrated early-exit / narrow-width routing so easy single-pass tasks stay fast and token-lean while hard reasoning tasks automatically scale out width.

---

## Qualitative Before / After Case Study

Verbatim trace from [`results/evals/deepseek_flash/case_studies.json`](results/evals/deepseek_flash/case_studies.json) (`mbpp`, `id=219`):

- **Task**: Write `extract_min_max(tup, k)` to extract the minimum $k$ and maximum $k$ elements from a tuple (`assert extract_min_max((5, 20, 3, 7, 6, 8), 2) == (3, 5, 8, 20)`).
- **Vanilla (Score: 0, 0 cycles)**:
  ```python
  def extract_min_max(tup, k):
      sorted_tup = sorted(tup)
      return tuple(sorted_tup[:k] + sorted_tup[-k:])
  ```
  *Failure*: Fails when `k == 0` (`sorted_tup[-0:]` returns the entire tuple) or when `2 * k >= len(tup)`.
- **Retroformer (Score: 0, 5 cycles, 7,428 tokens)**:
  ```python
  def extract_min_max(tup, k):
      sorted_tup = sorted(tup)
      n = len(sorted_tup)
      k = min(k, n)
      return tuple(sorted_tup[:k] + sorted_tup[n - k:])
  ```
  *Failure*: Spends all 5 sequential cycles patching index clamping, still duplicating overlapping elements when `2 * k > n`.
- **PolyMind (Score: 1, 1 cycle, 3,867 tokens — $K=3$, $L=128$, mean scope similarity `0.057`)**:
  - *Scope 1*: `Return order and structure of the result tuple`
  - *Scope 2*: `Edge cases for k relative to input size` (explicitly checks `k == 0`, `k >= len(tup)`, empty tuple, and overlaps)
  - *Scope 3*: `Input handling and sorting assumptions`
  ```python
  def extract_min_max(tup, k):
      if k == 0 or not tup:
          return ()
      sorted_tup = sorted(tup)
      k = min(k, len(sorted_tup))
      if 2 * k >= len(sorted_tup):
          return tuple(sorted_tup)
      return tuple(sorted_tup[:k] + sorted_tup[-k:])
  ```

Three additional full auditable comparisons (`hotpotqa` `5a791a97554299148911f9f2`, `2wiki` `0bedb7e80bdc11eba7f7acde48001122`, and `math` `0d469d0ece1c8db4`) are preserved in [`results/evals/deepseek_flash/case_studies.json`](results/evals/deepseek_flash/case_studies.json).

---

## Configuration & Parameter Bounds

All operational bounds enforced in [`polymind/config.py`](polymind/config.py) and [`polymind/prompts.py`](polymind/prompts.py):

| Parameter | Default | Enforced Range / Options | Description |
|---|---|---|---|
| `width` ($K$) | `4` | `[1, 8]` (adaptive) | Parallel isolated reflective workers per cycle |
| `worker_budget` ($L$) | `256` | `[64, 512]` tokens | Per-worker critique token cap allocated by planner |
| `cycles` ($T$) | `4` | `[1, 5]` (CLI overrideable) | Maximum reflection cycles before halting |
| `actor_tokens` | `512` | `[128, 2048]` | Max generation length for the frozen actor |
| `planner_tokens` | `384` | `[128, 1024]` | Max generation length for JSON scope matrix |
| `reducer_tokens` | `320` | `[128, 1024]` | Max generation length for `PolyBrief` reduction |
| `temperature` | `0.2` (eval) / `0.7` (RL) | `[0.0, 1.5]` | Sampling temperature for rollouts and inference |
| `lora_rank` | `16` (per role × 3) | `[4, 64]` | Rank of role-specific LoRA adapters (~62.9M total at r=16) |
| `clip_low` / `clip_high` | `0.20` / `0.28` | `(0.0, 1.0)` | Asymmetric policy ratio clipping bounds |
| `variance_floor` | `0.10` | `>= 0.0` | Group advantage denominator stabilization floor |
| `scope_orthog_bonus` | `0.08` | `[0.0, 0.5]` | Auxiliary shaping weight on passing orthogonal plans |
| `role_balance` | `true` | `bool` | Equal $\frac{1}{3}$ weighting across planner, worker-mean, and reducer |

---

## Datasets & Provenance

To keep this repository lightweight and immediately verifiable at minimal cost, [`data/samples/`](data/samples/) bundles **60 authentic test items** (10 real records per benchmark) sampled directly from the six public HuggingFace datasets with SHA-256 hashes and exact traceability fields (`source_dataset`, `source_config`, `source_split`, `source_index`, `source_id`) recorded in [`data/samples/provenance_manifest.json`](data/samples/provenance_manifest.json):

| Benchmark | Source Dataset (HuggingFace) | Config / Split | Bundled Sample | Full Eval Scale (Llama / DeepSeek) |
|---|---|---|---:|---:|
| HumanEval | `openai/openai_humaneval` | `openai_humaneval` / `test` | 10 | 80 / 60 |
| MBPP | `google-research-datasets/mbpp` | `full` / `test` | 10 | 80 / 60 |
| GSM8K | `openai/gsm8k` | `main` / `test` | 10 | 80 / 60 |
| MATH | `SevenAIGmbH/MATH-lighteval` | `default` / `test` | 10 | 80 / 60 |
| HotpotQA | `hotpotqa/hotpot_qa` | `distractor` / `validation` | 10 | 80 / 60 |
| 2WikiMultihopQA | `framolfese/2WikiMultihopQA` | `default` / `validation` | 10 | 80 / 60 |

Use the standalone loader [`scripts/load_datasets.py`](scripts/load_datasets.py) to fetch arbitrary scale splits directly from HuggingFace or import custom local CSV/JSONL files:

```bash
python scripts/load_datasets.py --out data --split all --train-limit 240 --test-limit 164

python scripts/load_datasets.py --out data_full --split all --full

python scripts/load_datasets.py --local-file my_tasks.csv --local-dataset gsm8k --split test --out data_custom
```

---

## Quickstart & Linux Server Deployment

### 1. Installation & Environment Setup

```bash
git clone https://github.com/bhxdianzhang-droid/PolyMind.git
cd PolyMind

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

cp .env.example .env
```

Add your API key to `.env` (never commit `.env`):
```bash
DEEPSEEK_API_KEY=your_api_key_here
```

### 2. One-Command Verification on Bundled Real Samples

```bash
set -a && source .env && set +a
polymind-eval \
  --backend deepseek-flash --model deepseek-flash --model-id DeepSeek-V4.1-Flash \
  --data-dirs data/samples \
  --datasets humaneval mbpp gsm8k math hotpotqa 2wiki \
  --methods vanilla polymind \
  --limit 10 --batch 10 --api-workers 12 \
  --out runs/quick_verify

polymind-report runs/quick_verify --out runs/quick_verify_report
```

### 3. Full 2× 80GB GPU Training & Evaluation Pipeline

```bash
pip install -e ".[train,vllm,math,plots]"
MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_TRAIN=0 GPU_EVAL=1 bash scripts/run_full_pipeline.sh prepare
MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_TRAIN=0 GPU_EVAL=1 bash scripts/run_full_pipeline.sh synth
MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_TRAIN=0 GPU_EVAL=1 bash scripts/run_full_pipeline.sh sft
MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_TRAIN=0 GPU_EVAL=1 bash scripts/run_full_pipeline.sh rl
MODEL=meta-llama/Llama-3.1-8B-Instruct GPU_TRAIN=0 GPU_EVAL=1 bash scripts/run_full_pipeline.sh eval
```

### 4. Linux Server One-Click Deployment (Foreground / systemd / Nginx / Docker)

```bash
bash scripts/deploy_linux.sh

DEPLOY_MODE=systemd bash scripts/deploy_linux.sh

DEPLOY_MODE=docker bash scripts/deploy_linux.sh
```

Query the running reasoning endpoint:
```bash
curl -s http://127.0.0.1:8080/health

curl -s -X POST http://127.0.0.1:8080/v1/solve \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Solve 3x + 7 = 22 for x.", "domain": "math", "method": "polymind", "width": 4, "cycles": 2}'
```

Deployment templates included under [`deploy/`](deploy/):
- [`scripts/deploy_linux.sh`](scripts/deploy_linux.sh) — automated venv setup and foreground / `systemd` / Docker launcher
- [`deploy/polymind.service`](deploy/polymind.service) — production `systemd` unit configuration
- [`deploy/nginx.conf`](deploy/nginx.conf) — reverse proxy with extended inference timeouts
- [`Dockerfile`](Dockerfile) & [`docker-compose.yml`](docker-compose.yml) — containerized service with healthcheck
- [`deploy/github-actions-ci.yml`](deploy/github-actions-ci.yml) — CI test and shell validation workflow template

---

## Auditable Artifacts & Repository Structure

```text
PolyMind/
├── polymind/                 # Core engine, prompts, parametric width memory, RL trainer, FastAPI server
├── scripts/
│   ├── load_datasets.py      # Standalone HuggingFace & local CSV/JSONL dataset loader with provenance
│   ├── deploy_linux.sh       # One-click Linux deployment script
│   ├── run_full_pipeline.sh  # End-to-end 2x 80GB GPU pipeline
│   ├── run_sweeps.py         # Width K, cycle T, budget L, and conflict audit sweeps
│   └── export_all_tables.py  # Summary, compute/latency, and RL stability exporter
├── data/samples/             # 60 real sampled test items (10x6) + provenance_manifest.json
├── results/
│   ├── benchmark_summary.json
│   ├── evals/llama31_8b/     # summary.{json,csv}, report.md, compute_latency.{json,md}, rl_stability.{json,md}, sweeps*.json
│   ├── evals/deepseek_flash/ # summary.{json,csv}, report.md, compute_latency.{json,md}, sweeps.json, case_studies.json
│   └── rl_traces/            # Raw per-step online RL training logs (JSONL)
├── figures/                  # Publication figures generated directly from results/
├── deploy/                   # systemd, nginx, and CI templates
├── configs/                  # Reference backbone configurations
└── tests/                    # Automated unit tests
```

---

## Acknowledgements

We gratefully acknowledge the authors and maintainers of all baseline frameworks, benchmark datasets, and open-source infrastructure used in our evaluation:

- **Evaluated Baselines**:
  - **Chain-of-Thought (CoT)**: Wei et al., NeurIPS 2022 ([arXiv:2201.11903](https://arxiv.org/abs/2201.11903))
  - **Self-Consistency (SC)**: Wang et al., ICLR 2023 ([arXiv:2203.11171](https://arxiv.org/abs/2203.11171))
  - **Self-Refine**: Madaan et al., NeurIPS 2023 ([github.com/madaan/self-refine](https://github.com/madaan/self-refine))
  - **Reflexion**: Shinn et al., NeurIPS 2023 ([github.com/noahshinn/reflexion](https://github.com/noahshinn/reflexion))
  - **Retroformer**: Yao et al., ICLR 2024 ([github.com/weirayao/Retroformer](https://github.com/weirayao/Retroformer))
  - **Diversity of Thoughts (DoT)**: Lingam et al., ICLR 2025 ([github.com/amazon-science/DiversityOfThoughts](https://github.com/amazon-science/DiversityOfThoughts), [OpenReview](https://openreview.net/forum?id=ZsP3YbYeE9))
  - **ParamMem**: Yao et al. ([github.com/tianyao-aka/ParamAgent](https://github.com/tianyao-aka/ParamAgent), [arXiv:2602.23320](https://arxiv.org/abs/2602.23320))
- **Benchmark Datasets & Evaluation Protocols**:
  - **HumanEval**: Chen et al., 2021 ([openai/human-eval](https://github.com/openai/human-eval), [HuggingFace](https://huggingface.co/datasets/openai/openai_humaneval))
  - **MBPP**: Austin et al., 2021 ([google-research/mbpp](https://github.com/google-research/google-research/tree/master/mbpp), [HuggingFace](https://huggingface.co/datasets/google-research-datasets/mbpp))
  - **GSM8K**: Cobbe et al., 2021 ([openai/grade-school-math](https://github.com/openai/grade-school-math), [HuggingFace](https://huggingface.co/datasets/openai/gsm8k))
  - **MATH**: Hendrycks et al., NeurIPS 2021 ([hendrycks/math](https://github.com/hendrycks/math), [HuggingFace](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval))
  - **HotpotQA**: Yang et al., EMNLP 2018 ([hotpotqa.github.io](https://hotpotqa.github.io/), [HuggingFace](https://huggingface.co/datasets/hotpotqa/hotpot_qa))
  - **2WikiMultihopQA**: Ho et al., COLING 2020 ([Alab-NII/2wikimultihop](https://github.com/Alab-NII/2wikimultihop), [HuggingFace](https://huggingface.co/datasets/framolfese/2WikiMultihopQA))
- **Models & Tooling**:
  - Meta Llama 3.1 ([meta-llama/llama-models](https://github.com/meta-llama/llama-models)), DeepSeek API, [vLLM](https://github.com/vllm-project/vllm), [HuggingFace PEFT](https://github.com/huggingface/peft), and [HuggingFace Datasets](https://github.com/huggingface/datasets).

---

## Citation

If you find PolyMind useful in your research, please cite our paper (BibTeX will be updated with arXiv and proceedings metadata upon camera-ready release):

```bibtex
@inproceedings{polymind2026,
  title     = {PolyMind: Exploring Width Scaling for Reflective Reasoning in Language Agents},
  author    = {PolyMind Authors},
  booktitle = {NeurIPS Submission (Camera-Ready Forthcoming)},
  year      = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
