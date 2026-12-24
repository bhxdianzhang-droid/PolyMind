from __future__ import annotations

import argparse
import json
from pathlib import Path

from polymind.backends import DeepSeekFlashBackend, VLLMBackend
from polymind.config import EngineConfig
from polymind.engine import PolyMindEngine
from polymind.memory import WidthMemory
from polymind.tasks import load_tasks


def _eval_acc(states: list[dict]) -> float:
    return round(100.0 * sum(int(s["passed"]) for s in states) / max(1, len(states)), 2)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Run PolyMind Figs 1 & 4 budget sweeps & failure-type audit")
    p.add_argument("--backend", choices=["deepseek-flash", "vllm"], required=True)
    p.add_argument("--model", type=str, default="deepseek-flash")
    p.add_argument("--adapters", type=Path, default=None)
    p.add_argument("--memory", type=Path, default=None)
    p.add_argument("--data-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["humaneval", "mbpp", "gsm8k", "math", "hotpotqa", "2wiki"])
    p.add_argument("--limit", type=int, default=40, help="Per-dataset sample count for sweep diagnostics")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache", type=Path, default=Path("cache/deepseek_flash_cache.sqlite"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    tasks = []
    for ds in args.datasets:
        tasks.extend(load_tasks(ds, split="test", limit=args.limit, seed=args.seed, data_dirs=args.data_dirs))
    print(f"[sweeps] Loaded {len(tasks)} tasks across {args.datasets}", flush=True)

    if args.backend == "deepseek-flash":
        backend = DeepSeekFlashBackend(model=args.model, max_workers=24, cache_path=args.cache)
    else:
        backend = VLLMBackend(args.model, seed=args.seed, adapter_dir=args.adapters, enforce_eager=True, gpu_memory_utilization=0.82)

    mem = WidthMemory.load(args.memory) if args.memory and args.memory.is_file() else None
    if mem is None and args.adapters and (args.adapters / "memory.json").is_file():
        mem = WidthMemory.load(args.adapters / "memory.json")

    base_cfg = EngineConfig(width=4, max_width=8, cycles=2, worker_tokens=256, seed=args.seed)
    engine = PolyMindEngine(backend, base_cfg, width_memory=mem)
    shared = engine.initial_attempts(tasks, cot=False)
    print(f"[sweeps] Initial Vanilla acc = {_eval_acc(shared)}%", flush=True)

    results: dict = {
        "n_tasks": len(tasks),
        "vanilla": _eval_acc(shared),
        "width_K": {"polymind": {}, "naive": {}, "oracle": {}, "best_of_k": {}},
        "cycles_T": {"depth": {}, "polymind": {}},
        "budget_L": {"polymind": {}, "naive": {}},
        "failure_types_K8": {},
    }

    for k in (1, 2, 4, 8):
        engine.cfg.width = k
        engine.cfg.max_width = max(k, 8)
        engine.cfg.cycles = 1
        engine.cfg.worker_tokens = 256
        pm_s = engine.run(tasks, "fixed_kl", shared_initial=shared, cycles_override=1)
        nv_s = engine.run(tasks, "parallel_vote", shared_initial=shared, cycles_override=1)
        or_s = engine.run(tasks, "oracle_width", shared_initial=shared, cycles_override=1)
        bk_s = engine.run(tasks, "best_of_k", shared_initial=shared)
        results["width_K"]["polymind"][str(k)] = _eval_acc(pm_s)
        results["width_K"]["naive"][str(k)] = _eval_acc(nv_s)
        results["width_K"]["oracle"][str(k)] = _eval_acc(or_s)
        results["width_K"]["best_of_k"][str(k)] = _eval_acc(bk_s)
        print(f"[sweeps] K={k}: Oracle={results['width_K']['oracle'][str(k)]} PolyMind={results['width_K']['polymind'][str(k)]} Naive={results['width_K']['naive'][str(k)]} BestOfK={results['width_K']['best_of_k'][str(k)]}", flush=True)

        if k == 8:
            full_s = engine.run(tasks, "polymind", shared_initial=shared, cycles_override=1)
            buckets = {"single_worker_found": [], "multi_worker_found": []}
            for o_st, p_st, pl_st in zip(or_s, pm_s, full_s):
                hits = int(o_st.get("oracle_hits", 0))
                if hits == 1:
                    buckets["single_worker_found"].append((int(o_st["passed"]), int(p_st["passed"]), int(pl_st["passed"])))
                elif hits >= 2:
                    buckets["multi_worker_found"].append((int(o_st["passed"]), int(p_st["passed"]), int(pl_st["passed"])))
            for bname, triples in buckets.items():
                if triples:
                    results["failure_types_K8"][bname] = {
                        "n": len(triples),
                        "oracle_pct": round(100.0 * sum(a for a, _, _ in triples) / len(triples), 1),
                        "polymind_fixed_pct": round(100.0 * sum(b for _, b, _ in triples) / len(triples), 1),
                        "polymind_adaptive_pct": round(100.0 * sum(c for _, _, c in triples) / len(triples), 1),
                    }

    engine.cfg.width = 4
    engine.cfg.worker_tokens = 256
    depth_full = engine.run(tasks, "retroformer", shared_initial=shared, cycles_override=10)
    for t_cap in (1, 2, 3, 5, 10):
        passed = sum(
            any(h["passed"] and h["cycle"] <= t_cap for h in st["history"])
            for st in depth_full
        )
        results["cycles_T"]["depth"][str(t_cap)] = round(100.0 * passed / max(1, len(tasks)), 2)
    pm_full = engine.run(tasks, "polymind", shared_initial=shared, cycles_override=4)
    for t_cap in (1, 2, 3, 4):
        passed = sum(
            any(h["passed"] and h["cycle"] <= t_cap for h in st["history"])
            for st in pm_full
        )
        results["cycles_T"]["polymind"][str(t_cap)] = round(100.0 * passed / max(1, len(tasks)), 2)
    print(f"[sweeps] Depth saturation T=1..10: {results['cycles_T']['depth']} | PolyMind T=1..4: {results['cycles_T']['polymind']}", flush=True)

    engine.cfg.width = 4
    engine.cfg.cycles = 2
    for l_cap in (64, 128, 256, 384, 512):
        engine.cfg.worker_tokens = l_cap
        pm_l = engine.run(tasks, "fixed_kl", shared_initial=shared, cycles_override=2)
        nv_l = engine.run(tasks, "parallel_vote", shared_initial=shared, cycles_override=2)
        results["budget_L"]["polymind"][str(l_cap)] = _eval_acc(pm_l)
        results["budget_L"]["naive"][str(l_cap)] = _eval_acc(nv_l)
        print(f"[sweeps] L={l_cap}: PolyMind={results['budget_L']['polymind'][str(l_cap)]} Naive={results['budget_L']['naive'][str(l_cap)]}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[sweeps] Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
