from __future__ import annotations

from collections import Counter
import time
from typing import Any

from polymind.prompts import actor_initial_prompt, actor_revise_prompt, format_context
from polymind.tasks import Task, evaluate_batch, extract_answer
from .prompts import serial_reflection_prompt


def majority_vote_answer(task: Task, answers: list[str]) -> str:
    keys = [extract_answer(task, a) for a in answers]
    counts = Counter(k for k in keys if k)
    if not counts:
        return answers[0]
    best_key = counts.most_common(1)[0][0]
    return answers[keys.index(best_key)]


def run_sc(engine, tasks: list[Task]) -> list[dict[str, Any]]:
    cfg = engine.cfg
    t0 = time.monotonic()
    states = [
        {"task": t, "calls": [], "cycle": 0, "plans": [], "notes": [], "history": [], "wall_s": 0.0}
        for t in tasks
    ]
    rep_states = [s for s in states for _ in range(cfg.sc_samples)]
    rep_prompts = [actor_initial_prompt(s["task"], cot=True) for s in rep_states]
    rep_seeds = [cfg.seed + 100 * i + j for i in range(len(tasks)) for j in range(cfg.sc_samples)]
    outs = engine._call(rep_states, "actor", rep_prompts, cfg.actor_tokens, cfg.temperature, seeds=rep_seeds)
    chosen = [
        majority_vote_answer(tasks[i], outs[i * cfg.sc_samples : (i + 1) * cfg.sc_samples])
        for i in range(len(tasks))
    ]
    evals = evaluate_batch(tasks, chosen)
    dt = (time.monotonic() - t0) / max(1, len(tasks))
    for s, ans, ev in zip(states, chosen, evals):
        s.update(answer=ans, initial_answer=ans, eval=ev, reward=ev.reward, passed=ev.passed, wall_s=dt)
    return states


def run_best_of_k(engine, tasks: list[Task]) -> list[dict[str, Any]]:
    cfg = engine.cfg
    t0 = time.monotonic()
    k = cfg.width
    states = [
        {"task": t, "calls": [], "cycle": 0, "plans": [], "notes": [], "history": [], "wall_s": 0.0}
        for t in tasks
    ]
    rep_states = [s for s in states for _ in range(k)]
    rep_prompts = [actor_initial_prompt(s["task"], cot=True) for s in rep_states]
    rep_seeds = [cfg.seed + 100 * i + j for i in range(len(tasks)) for j in range(k)]
    outs = engine._call(rep_states, "actor", rep_prompts, cfg.actor_tokens, cfg.temperature, seeds=rep_seeds)
    all_ev = evaluate_batch([s["task"] for s in rep_states], outs)
    dt = (time.monotonic() - t0) / max(1, len(tasks))
    for i, s in enumerate(states):
        cands = list(zip(outs[i * k : (i + 1) * k], all_ev[i * k : (i + 1) * k]))
        winner = next(((a, e) for a, e in cands if e.passed), cands[0])
        s.update(
            answer=winner[0],
            initial_answer=cands[0][0],
            eval=winner[1],
            reward=winner[1].reward,
            passed=winner[1].passed,
            wall_s=dt,
        )
    return states


def step_serial_baseline(engine, active: list[dict[str, Any]], method: str, training: bool = False) -> None:
    cfg = engine.cfg
    t0 = time.monotonic()
    ctxs = [format_context(s["task"], s["answer"], s["eval"].feedback) for s in active]
    reflect_role = "depth_rl" if method == "depth_rl" else "worker"
    temp = cfg.temperature if method != "parammem" else max(cfg.temperature, 0.8)
    prompts = [
        serial_reflection_prompt(
            ctx,
            s["notes"],
            mode=method,
            cycle_idx=s["cycle"],
            param_prior=engine.reflective_memory.retrieve(s["task"].family) if method == "parammem" else "",
        )
        for s, ctx in zip(active, ctxs)
    ]
    seeds = [cfg.seed + 1000 * s["cycle"] + i for i, s in enumerate(active)]
    reflections = engine._call(active, reflect_role, prompts, cfg.worker_tokens, temp, seeds=seeds)
    for s, ref in zip(active, reflections):
        s["notes"].append(ref)

    briefs = [
        "\n\n".join(s["notes"][-3:]) if method in ("reflexion", "parammem") else ref
        for s, ref in zip(active, reflections)
    ]
    rev_prompts = [
        actor_revise_prompt(
            s["task"],
            s["answer"],
            s["eval"].feedback,
            b,
            show_previous_draft=cfg.show_previous_draft,
            evidence_guided=False,
        )
        for s, b in zip(active, briefs)
    ]
    rev_temp = 0.4 if training else cfg.actor_revise_temperature
    rev_seeds = [cfg.seed + 5000 * s["cycle"] + i for i, s in enumerate(active)]
    revised = engine._call(active, "actor", rev_prompts, cfg.actor_tokens, rev_temp, seeds=rev_seeds)
    evals = evaluate_batch([s["task"] for s in active], revised)
    dt = (time.monotonic() - t0) / max(1, len(active))
    for s, ans, ev in zip(active, revised, evals):
        s["answer"] = ans
        s["eval"] = ev
        s["reward"] = ev.reward
        s["passed"] = ev.passed
        if not ev.passed and ev.extracted and s["task"].family != "code":
            s.setdefault("rejected", []).append(ev.extracted)
        s["wall_s"] += dt
        s["history"].append({"cycle": s["cycle"], "passed": ev.passed, "error_type": ev.error_type})
