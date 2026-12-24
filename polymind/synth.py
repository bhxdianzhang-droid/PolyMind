from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from baselines.prompts import serial_reflection_prompt
from .backends import DeepSeekFlashBackend, VLLMBackend
from .config import EngineConfig
from .engine import PolyMindEngine
from .memory import WidthMemory
from .prompts import (
    actor_revise_prompt,
    format_context,
    parse_plan,
    planner_prompt,
    reducer_prompt,
    worker_prompt,
)
from .tasks import Task, assert_disjoint, evaluate_batch, load_tasks


def synthesize_sft_data(
    train_tasks: list[Task],
    teacher: DeepSeekFlashBackend,
    out_dir: Path,
    *,
    student_actor=None,
    cfg: EngineConfig | None = None,
    evidence_guided: bool = True,
    batch_size: int = 16,
    max_verified: int = 900,
) -> dict:
    cfg = cfg or EngineConfig(width=4, max_width=6, cycles=1, worker_tokens=256, planner_tokens=384, reducer_tokens=384)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_roles.jsonl"
    depth_sft_path = out_dir / "sft_depth.jsonl"
    traj_path = out_dir / "verified_trajectories.jsonl"
    mem = WidthMemory(seed=cfg.seed)

    seen_ids: set[str] = set()
    if traj_path.exists():
        for ln in traj_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                seen_ids.add(f"{rec['dataset']}:{rec['id']}")

    actor_engine = PolyMindEngine(teacher, cfg, actor_backend=student_actor or teacher)
    stats = Counter()
    stats["verified"] = len(seen_ids)
    t0 = time.monotonic()

    pending = [t for t in train_tasks if f"{t.dataset}:{t.id}" not in seen_ids]
    by_ds: dict[str, list[Task]] = {}
    for t in pending:
        by_ds.setdefault(t.dataset, []).append(t)
    interleaved: list[Task] = []
    max_len = max((len(v) for v in by_ds.values()), default=0)
    for idx in range(max_len):
        for ds_list in by_ds.values():
            if idx < len(ds_list):
                interleaved.append(ds_list[idx])
    pending = interleaved
    for start in range(0, len(pending), batch_size):
        if stats["verified"] >= max_verified:
            break
        chunk = pending[start : start + batch_size]
        init_states = actor_engine.initial_attempts(chunk, cot=False, temperature=0.0)
        failed = [s for s in init_states if not s["passed"]]
        stats["initial_total"] += len(chunk)
        stats["initial_failed"] += len(failed)
        if not failed:
            continue

        ctxs = [format_context(s["task"], s["answer"], s["eval"].feedback) for s in failed]
        p_prompts = [planner_prompt(ctx, cfg, fixed=False, evidence_guided=evidence_guided) for ctx in ctxs]
        p_outs = teacher.generate("planner", p_prompts, cfg.planner_tokens, temperature=0.5)

        plans = [parse_plan(o["response"], s["task"], cfg, fixed=False) for o, s in zip(p_outs, failed)]

        w_prompts, w_meta = [], []
        for idx, (s, ctx, (scopes, cap_l, is_fb)) in enumerate(zip(failed, ctxs, plans)):
            for sc, cn in scopes:
                w_prompts.append(worker_prompt(ctx, sc, cn, evidence_guided=evidence_guided))
                w_meta.append((idx, sc, cn))
        w_outs = teacher.generate("worker", w_prompts, cfg.worker_tokens, temperature=0.5)
        w_by_idx: list[list[tuple[str, str]]] = [[] for _ in failed]
        for (idx, _, _), wp, wo in zip(w_meta, w_prompts, w_outs):
            w_by_idx[idx].append((wp, wo["response"]))

        red_mode = "polybrief_evidence" if evidence_guided else "polybrief"
        r_prompts = [
            reducer_prompt(ctx, [resp for _, resp in w_by_idx[i]], assignments=plans[i][0], mode=red_mode)
            for i, ctx in enumerate(ctxs)
        ]
        r_outs = teacher.generate("reducer", r_prompts, cfg.reducer_tokens, temperature=0.4)

        r_std_prompts = [
            reducer_prompt(ctx, [resp for _, resp in w_by_idx[i]], assignments=plans[i][0], mode="polybrief")
            for i, ctx in enumerate(ctxs)
        ]
        r_std_outs = teacher.generate("reducer", r_std_prompts, cfg.reducer_tokens, temperature=0.4) if evidence_guided else r_outs

        rev_prompts = [
            actor_revise_prompt(
                s["task"], s["answer"], s["eval"].feedback, ro["response"],
                show_previous_draft=True, evidence_guided=evidence_guided,
            )
            for s, ro in zip(failed, r_outs)
        ]
        verifier_backend = student_actor or teacher
        rev_outs = verifier_backend.generate("actor", rev_prompts, cfg.actor_tokens, temperature=0.0)
        rev_evals = evaluate_batch([s["task"] for s in failed], [o["response"] for o in rev_outs])

        win_indices = [i for i, ev in enumerate(rev_evals) if ev.passed and not plans[i][2]]
        d_prompts = [serial_reflection_prompt(ctxs[i], [], mode="depth_rl", cycle_idx=1) for i in win_indices]
        d_outs = teacher.generate("depth_rl", d_prompts, cfg.worker_tokens, temperature=0.4) if d_prompts else []

        with (
            sft_path.open("a", encoding="utf-8") as fsft,
            depth_sft_path.open("a", encoding="utf-8") as fdep,
            traj_path.open("a", encoding="utf-8") as ftr,
        ):
            for i, (s, ev) in enumerate(zip(failed, rev_evals)):
                scopes, cap_l, is_fb = plans[i]
                if not is_fb:
                    mem.add(ctxs[i], [a for a, _ in scopes], ev.reward, domain=s["task"].family, error_type=s["eval"].error_type)
                if not ev.passed or is_fb:
                    continue
                stats["verified"] += 1
                stats[f"fam_{s['task'].family}"] += 1
                fsft.write(json.dumps({"role": "planner", "prompt": p_prompts[i], "response": p_outs[i]["response"],
                                       "dataset": s["task"].dataset, "id": s["task"].id}, ensure_ascii=False) + "\n")
                for wp, wr in w_by_idx[i]:
                    if wr.strip():
                        fsft.write(json.dumps({"role": "worker", "prompt": wp, "response": wr,
                                               "dataset": s["task"].dataset, "id": s["task"].id}, ensure_ascii=False) + "\n")
                fsft.write(json.dumps({"role": "reducer", "prompt": r_prompts[i], "response": r_outs[i]["response"],
                                       "dataset": s["task"].dataset, "id": s["task"].id, "variant": "evidence"}, ensure_ascii=False) + "\n")
                if evidence_guided:
                    fsft.write(json.dumps({"role": "reducer", "prompt": r_std_prompts[i], "response": r_std_outs[i]["response"],
                                           "dataset": s["task"].dataset, "id": s["task"].id, "variant": "standard"}, ensure_ascii=False) + "\n")
                ftr.write(json.dumps({
                    "dataset": s["task"].dataset,
                    "id": s["task"].id,
                    "family": s["task"].family,
                    "error_type": s["eval"].error_type,
                    "K": len(scopes),
                    "L": cap_l,
                    "scopes": [a for a, _ in scopes],
                    "brief": r_outs[i]["response"],
                    "passed": True,
                }, ensure_ascii=False) + "\n")

            for i, dp, do in zip(win_indices, d_prompts, d_outs):
                fdep.write(json.dumps({"role": "depth_rl", "prompt": dp, "response": do["response"],
                                       "dataset": failed[i]["task"].dataset, "id": failed[i]["task"].id}, ensure_ascii=False) + "\n")

        print(
            f"[synth] processed={min(start + batch_size, len(pending))}/{len(pending)} "
            f"failed={stats['initial_failed']} verified={stats['verified']} "
            f"by_fam={{code:{stats['fam_code']},math:{stats['fam_math']},qa:{stats['fam_qa']}}} "
            f"elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )

    mem.fit()
    mem.save(out_dir / "width_memory_init.json")
    summary = dict(stats, teacher_stats=teacher.stats, memory_vocab=len(mem.vocab))
    (out_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Synthesize verified SFT trajectories using DeepSeek-V4.1-Flash")
    p.add_argument("--data-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["mbpp", "gsm8k", "math", "hotpotqa", "2wiki"])
    p.add_argument("--limit-per-dataset", type=int, default=220)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--student-model", type=Path, default=None, help="Optional local vLLM actor to collect realistic student failures")
    p.add_argument("--max-verified", type=int, default=600)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--cache", type=Path, default=Path("cache/deepseek_flash_cache.sqlite"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    train_tasks, test_tasks = [], []
    for ds in args.datasets:
        train_tasks.extend(load_tasks(ds, split="train", limit=args.limit_per_dataset, seed=args.seed, data_dirs=args.data_dirs))
        test_tasks.extend(load_tasks(ds, split="test", limit=500, seed=args.seed, data_dirs=args.data_dirs))
    assert_disjoint(train_tasks, test_tasks)
    print(f"Loaded {len(train_tasks)} disjoint train tasks across {args.datasets}", flush=True)

    teacher = DeepSeekFlashBackend(max_workers=args.workers, cache_path=args.cache)
    student = VLLMBackend(args.student_model, seed=args.seed, enforce_eager=True, gpu_memory_utilization=0.80) if args.student_model else None
    summary = synthesize_sft_data(
        train_tasks,
        teacher,
        args.out,
        student_actor=student,
        batch_size=args.batch,
        max_verified=args.max_verified,
    )
    print("Synthesis complete:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
