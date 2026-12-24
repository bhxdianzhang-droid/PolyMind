from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ROLES = ("planner", "worker", "reducer")

ALL_METHODS = (
    "vanilla",
    "cot",
    "sc",
    "self_refine",
    "reflexion",
    "retroformer",
    "depth_rl",
    "dot",
    "parammem",
    "parallel_union",
    "parallel_summary",
    "parallel_vote",
    "polymind_prompt",
    "polymind_sft",
    "polymind_t2",
    "polymind_t3",
    "polymind",
    "wo_scope_matrix",
    "wo_isolation",
    "wo_polybrief",
    "wo_verify",
    "wo_role_balance",
    "wo_width_memory",
    "fixed_kl",
    "oracle_width",
    "best_of_k",
)

BENCHMARKS = ("humaneval", "mbpp", "gsm8k", "math", "hotpotqa", "2wiki")


@dataclass
class EngineConfig:
    width: int = 4
    max_width: int = 8
    cycles: int = 2
    worker_tokens: int = 256
    actor_tokens: int = 1024
    planner_tokens: int = 384
    reducer_tokens: int = 448
    temperature: float = 0.7
    actor_init_temperature: float = 0.0
    actor_revise_temperature: float = 0.0
    sc_samples: int = 5
    refine_cycles: int = 4
    reflexion_cycles: int = 4
    retroformer_cycles: int = 5
    dot_cycles: int = 4
    parammem_cycles: int = 4
    show_previous_draft: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if not (1 <= self.width <= self.max_width <= 12):
            raise ValueError(f"Invalid width={self.width}, max_width={self.max_width}")
        if not (1 <= self.cycles <= 12):
            raise ValueError(f"Invalid cycles={self.cycles}")
        if min(self.actor_tokens, self.planner_tokens, self.worker_tokens, self.reducer_tokens) < 32:
            raise ValueError("Token budgets must be >= 32")
        if self.temperature < 0 or self.actor_init_temperature < 0 or self.actor_revise_temperature < 0:
            raise ValueError("Temperatures must be non-negative")


@dataclass
class TrainConfig:
    model_path: str = ""
    out_dir: str = "runs/train"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    layer_stride: int = 2
    depth_rl_rank: int = 48
    lr: float = 3e-5
    sft_lr: float = 1.5e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_length: int = 4096
    micro_batch: int = 2
    rl_algo: Literal["grpo", "poly_grpo"] = "poly_grpo"
    role_balanced: bool = True
    clip_low: float = 0.20
    clip_high: float = 0.28
    branch_validity_mask: bool = True
    diversity_bonus: float = 0.08
    group_size: int = 8
    batch_tasks: int = 4
    total_steps: int = 250
    epochs: int = 2
    save_every: int = 25
    seed: int = 42
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "up_proj", "gate_proj", "down_proj",
        ]
    )
