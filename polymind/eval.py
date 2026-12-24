from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from baselines.memory import ReflectiveMemory
from .backends import DeepSeekFlashBackend, VLLMBackend
from .config import ALL_METHODS, BENCHMARKS, EngineConfig
from .engine import PolyMindEngine
from .memory import WidthMemory
from .metrics import build_report
from .tasks import Task, load_tasks


def _usage_summary(calls: list[dict]) -> dict:
    by_role: dict[str, dict[str, int]] = {}
    for c in calls:
        r = by_role.setdefault(c["role"], {"input_tokens": 0, "output_tokens": 0, "calls": 0})
        r["input_tokens"] += int(c.get("input_tokens", 0))
        r["output_tokens"] += int(c.get("output_tokens", 0))
        r["calls"] += 1
    return {
        "input_tokens": sum(v["input_tokens"] for v in by_role.values()),
        "output_tokens": sum(v["output_tokens"] for v in by_role.values()),
        "by_role": by_role,
    }


def _load_done(pred_file: Path) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not pred_file.exists():
        return done
    with pred_file.open("rb+") as fh:
        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                fh.truncate(pos)
                break
            if not line.strip():
                continue
            rec = json.loads(line)
            done.add((rec["dataset"], str(rec["id"]), rec["method"]))
    return done


def run_evaluation(
    tasks: list[Task],
    methods: list[str],
    engine: PolyMindEngine,
    out_dir: Path,
    *,
    model_id: str,
    actor_id: str,
    batch_size: int = 32,
    cycles_override: int | None = None,
    method_tag: str = "",
    save_trace: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / "predictions.jsonl"
    done = _load_done(pred_file)

    by_ds: dict[str, list[Task]] = {}
    for t in tasks:
        by_ds.setdefault(t.dataset, []).append(t)
    order: list[Task] = []
    max_len = max((len(v) for v in by_ds.values()), default=0)
    for i in range(max_len):
        for ds_list in by_ds.values():
            if i < len(ds_list):
                order.append(ds_list[i])

    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        tagged = [(m, f"{m}{method_tag}" if method_tag else m) for m in methods]
        if all((t.dataset, t.id, tm) in done for t in chunk for _, tm in tagged):
            continue

        need_shared = any(m not in ("cot", "sc", "best_of_k") for m, _ in tagged)
        shared = engine.initial_attempts(chunk, cot=False) if need_shared else None

        for m, tm in tagged:
            if all((t.dataset, t.id, tm) in done for t in chunk):
                continue
            t0 = time.monotonic()
            states = engine.run(chunk, m, shared_initial=shared, cycles_override=cycles_override)
            elapsed = time.monotonic() - t0
            correct = 0
            with pred_file.open("a", encoding="utf-8") as fh:
                for s in states:
                    t = s["task"]
                    if (t.dataset, t.id, tm) in done:
                        continue
                    done.add((t.dataset, t.id, tm))
                    correct += int(s["passed"])
                    rec = {
                        "dataset": t.dataset,
                        "id": t.id,
                        "task_hash": t.task_hash,
                        "split": t.meta.get("split", "test"),
                        "model": model_id,
                        "actor": actor_id,
                        "method": tm,
                        "seed": engine.cfg.seed,
                        "score": int(s["passed"]),
                        "f1": round(float(s["eval"].f1), 4),
                        "error_type": s["eval"].error_type,
                        "cycles": int(s["cycle"]),
                        "wall_s": round(float(s["wall_s"]), 4),
                        "plans": s["plans"],
                        "history": s["history"],
                        "prediction": s["answer"],
                        **_usage_summary(s["calls"]),
                    }
                    if "oracle_hits" in s:
                        rec["oracle_hits"] = s["oracle_hits"]
                        rec["oracle_k"] = s["oracle_k"]
                    if save_trace:
                        rec["calls"] = [
                            {"role": c["role"], "cycle": c["cycle"], "response": c["response"]}
                            for c in s["calls"]
                        ]
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"[eval] {tm:<18s} batch={start+len(chunk):>4d}/{len(order)} "
                f"acc={100.0*correct/max(1,len(states)):5.1f}% ({correct}/{len(states)}) "
                f"dt={elapsed:5.1f}s",
                flush=True,
            )

    (out_dir / "DONE").touch()
    return pred_file


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Evaluate PolyMind and comparative baselines across six benchmarks")
    p.add_argument("--backend", choices=["deepseek-flash", "vllm"], required=True)
    p.add_argument("--model", type=str, default="", help="Local model path (for vllm) or DeepSeek model ID")
    p.add_argument("--model-id", type=str, default="", help="Human-readable model name in tables")
    p.add_argument("--actor", choices=["same", "deepseek-flash"], default="same")
    p.add_argument("--adapters", type=Path, default=None, help="Directory with planner/worker/reducer/depth_rl LoRAs")
    p.add_argument("--memory", type=Path, default=None, help="Path to fitted WidthMemory JSON")
    p.add_argument("--parammem-traj", type=Path, default=None, help="Optional verified trajectories JSONL for ParamMem")
    p.add_argument("--data-dirs", nargs="+", type=Path, default=[Path("data")])
    p.add_argument("--datasets", nargs="+", default=list(BENCHMARKS))
    p.add_argument("--methods", nargs="+", choices=ALL_METHODS, required=True)
    p.add_argument("--method-tag", type=str, default="", help="Optional suffix appended to method names (e.g. _K8)")
    p.add_argument("--limit", type=int, default=164)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--max-width", type=int, default=8)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--cycles-override", type=int, default=None)
    p.add_argument("--worker-tokens", type=int, default=256)
    p.add_argument("--actor-tokens", type=int, default=1024)
    p.add_argument("--planner-tokens", type=int, default=384)
    p.add_argument("--reducer-tokens", type=int, default=448)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--api-workers", type=int, default=24)
    p.add_argument("--cache", type=Path, default=Path("cache/deepseek_flash_cache.sqlite"))
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    tasks: list[Task] = []
    for ds in args.datasets:
        tasks.extend(load_tasks(ds, split="test", limit=args.limit, seed=args.seed, data_dirs=args.data_dirs))
    print(f"Loaded {len(tasks)} evaluation tasks across {args.datasets}", flush=True)

    cfg = EngineConfig(
        width=args.width,
        max_width=args.max_width,
        cycles=args.cycles,
        worker_tokens=args.worker_tokens,
        actor_tokens=args.actor_tokens,
        planner_tokens=args.planner_tokens,
        reducer_tokens=args.reducer_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )

    if args.backend == "deepseek-flash":
        backend = DeepSeekFlashBackend(
            model=args.model or "deepseek-flash",
            max_workers=args.api_workers,
            cache_path=args.cache,
        )
        model_id = args.model_id or "DeepSeek-V4.1-Flash"
    else:
        backend = VLLMBackend(
            args.model,
            seed=args.seed,
            adapter_dir=args.adapters,
            gpu_memory_utilization=args.gpu_mem,
            enforce_eager=args.enforce_eager,
        )
        model_id = args.model_id or Path(args.model).name

    actor_backend = None
    actor_id = model_id
    if args.actor == "deepseek-flash" and args.backend != "deepseek-flash":
        actor_backend = DeepSeekFlashBackend(max_workers=args.api_workers, cache_path=args.cache)
        actor_id = "DeepSeek-V4.1-Flash"

    wmem = WidthMemory.load(args.memory) if args.memory and args.memory.is_file() else None
    if wmem is None and args.adapters and (args.adapters / "memory.json").is_file():
        wmem = WidthMemory.load(args.adapters / "memory.json")
    rmem = ReflectiveMemory.from_trajectories(args.parammem_traj) if args.parammem_traj else ReflectiveMemory()

    engine = PolyMindEngine(backend, cfg, actor_backend=actor_backend, width_memory=wmem, reflective_memory=rmem)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")

    run_evaluation(
        tasks,
        args.methods,
        engine,
        args.out,
        model_id=model_id,
        actor_id=actor_id,
        batch_size=args.batch,
        cycles_override=args.cycles_override,
        method_tag=args.method_tag,
        save_trace=args.trace,
    )
    build_report([args.out], args.out / "report")
    print(f"Done! Report at {args.out / 'report' / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
