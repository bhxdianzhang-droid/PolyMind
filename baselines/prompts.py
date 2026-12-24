from __future__ import annotations

from typing import Sequence

DOT_ANGLES = [
    "Examine the core reasoning chain and problem translation: identify any wrong assumption, misread constraint, or broken logical step.",
    "Try to falsify the current attempt using a concrete counterexample, edge case, or contradictory passage quote.",
    "Set aside the previous derivation style and solve from an alternative angle or independent method to pinpoint where the two diverge.",
    "Audit every arithmetic/code/entity detail and final output format against all constraints in the original prompt.",
]


def naive_width_reducer_prompt(ctx: str, packed: str, mode: str) -> str:
    if mode == "vote":
        inst = (
            "Identify the majority recommendation across the independent reviewers. "
            "Output ONLY the consensus diagnosis and consensus correction supported by the most reviewers."
        )
    else:
        inst = "Write a concise summary combining the key points from the reviewer reports for the next attempt."
    return f"{ctx}\n\n### Parallel Reviewer Outputs\n{packed}\n\n### Reduction Task\n{inst}\n\nBrief:"


def serial_reflection_prompt(
    ctx: str,
    history: Sequence[str],
    mode: str,
    cycle_idx: int,
    param_prior: str = "",
) -> str:
    hist_block = ""
    if history and mode in ("reflexion", "retroformer", "depth_rl", "parammem"):
        joined = "\n".join(f"- Prior reflection {i}: {h.strip()}" for i, h in enumerate(history[-3:], 1))
        hist_block = f"\n### Previous Reflections (do not repeat failed fixes)\n{joined}\n"

    if mode == "dot":
        angle = DOT_ANGLES[(cycle_idx - 1) % len(DOT_ANGLES)]
        inst = f"Reflect from this specific fresh angle: {angle} Give a concrete fix."
    elif mode == "parammem":
        prior_txt = f"\nCross-sample reflective prior:\n{param_prior}\n" if param_prior else ""
        inst = (
            f"Use the cross-sample reflection memory below to avoid repetitive mistakes and diagnose the exact root cause.{prior_txt}"
            "Give a distinct, specific correction and verification check."
        )
    elif mode in ("retroformer", "depth_rl"):
        inst = "Analyze the failed attempt and evaluator feedback. Identify the root error and give a precise, actionable correction for the next trial."
    elif mode == "reflexion":
        inst = "Write a concise verbal reflection diagnosing why the attempt failed and what concrete change to make next, avoiding any previously tried failed fixes."
    else:
        inst = "Critique the current attempt concisely. Identify the mistake and specify how to fix it."

    return f"{ctx}{hist_block}\n\n{inst}\n\nReflection:"
