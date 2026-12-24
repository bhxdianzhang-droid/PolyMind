# PolyMind Methodology

## 1. Core Reflective Width Architecture

**PolyMind** (*Exploring Width Scaling for Reflective Reasoning in Language Agents*) allocates test-time reflective compute horizontally across specialized parallel reviewers rather than relying solely on deep serial self-critique cycles:

1. **Adaptive Width Planner**:
   Given the current task context, failed draft, evaluator feedback, and an optional prior from Parametric Width Memory, the planner outputs a compact JSON allocation specifying worker count $K \in [1, 8]$, per-worker token budget $L \in [64, 512]$, and a complementary **Scope Matrix** pairing each worker with a non-overlapping diagnostic scope and output constraint.
2. **Isolated Parallel Workers**:
   Each worker inspects only its assigned scope in strict context isolation (never viewing sibling workers' outputs) within a single batched GPU or concurrent API pass, keeping wall-clock latency low while preventing anchoring bias.
3. **Evidence-Preserving Structured Reduction (`PolyBrief`)**:
   The reducer compresses all $K$ isolated reports into a compact **PolyBrief** with explicit `Strategy` (`PATCH` or `RETHINK`), `Keep`, `Revise`, and `Verify` fields. High-evidence minority findings (concrete counterexamples, calculation contradictions, or verbatim passage quotes) are preserved rather than suppressed by naive majority voting.
4. **Frozen Actor with Dual-Branch Verification**:
   The base solver remains frozen across training. When localized patching fails on an early cycle, subsequent cycles track previously ruled-out wrong answers to prevent oscillation and compare a localized patch candidate against an independent rethink candidate using deterministic gold-blind checks and pairwise verification.

## 2. Role-Balanced Online Reinforcement Learning & Width Memory

The planner, worker, and reducer share one frozen backbone via three role-specific rank-16 LoRA adapters ($\approx 62.9\text{M}$ trainable parameters on Llama-3.1-8B-Instruct):

- **Rejection-Sampled SFT Warmup**: High-quality teacher trajectories verified end-to-end against the frozen student actor initialize structured JSON planning, scope-bound reviewing, and `PolyBrief` compression.
- **Role-Balanced Policy Optimization**: Group-normalized verifiable outcome rewards weight the planner, the mean across all $K_g$ workers, and the reducer equally ($\frac{1}{3}$ each), preventing wider rollouts from dominating gradient updates and avoiding width drift toward $K_{\max}$.
- **Stabilized Asymmetric Policy Updates**: We combine asymmetric upper clipping ($\epsilon_{\text{low}} = 0.20, \epsilon_{\text{high}} = 0.28$), variance-floor advantage normalization, invalid-branch positive credit masking (blocking positive updates on fallback plans or empty worker outputs), and a mild scope orthogonality shaping bonus on passing rollouts.
- **Parametric Width Memory**: High-reward rollout records (top 20% per epoch) train a lightweight 2-layer MLP over 768-d context embeddings to provide warm-start priors for $K$ and top-3 complementary scope phrases that the planner may follow or override.
- **2× 80GB GPU Decoupled Training**: A dedicated multi-LoRA vLLM rollout worker serves hot-reloaded adapters on GPU 1 while the PEFT learner updates gradients on GPU 0, enabling practical end-to-end training on two 80GB GPUs.
