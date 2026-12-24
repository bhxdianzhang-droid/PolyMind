from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from polymind.metrics import build_report, load_predictions


def build_compute_summary(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_model_method: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_model_method[r.get("model", "unknown")][r["method"]].append(r)

    out: dict[str, list[dict[str, Any]]] = {}
    for model, mmap in sorted(by_model_method.items()):
        v_toks = None
        if "vanilla" in mmap and mmap["vanilla"]:
            v_toks = fmean(r["input_tokens"] + r["output_tokens"] for r in mmap["vanilla"])
        entries = []
        for method, recs in sorted(mmap.items()):
            role_out = defaultdict(list)
            for r in recs:
                br = r.get("by_role") or {}
                for rl in ("actor", "planner", "worker", "reducer", "depth_rl"):
                    entry = br.get(rl) or {}
                    role_out[rl].append(int(entry.get("output_tokens", 0)))
            tot_in = fmean(r["input_tokens"] for r in recs)
            tot_out = fmean(r["output_tokens"] for r in recs)
            tot = tot_in + tot_out
            wall = fmean(r.get("wall_s", 0.0) for r in recs)
            cycles = fmean(r.get("cycles", 0) for r in recs)
            entries.append({
                "method": method,
                "n": len(recs),
                "actor_out_tok": round(fmean(role_out["actor"]), 1),
                "planner_out_tok": round(fmean(role_out["planner"]), 1),
                "worker_out_tok": round(fmean(role_out["worker"]) + fmean(role_out["depth_rl"]), 1),
                "reducer_out_tok": round(fmean(role_out["reducer"]), 1),
                "total_in_tok": round(tot_in, 1),
                "total_out_tok": round(tot_out, 1),
                "total_tok": round(tot, 1),
                "rel_cost": round(tot / v_toks, 2) if v_toks else 1.0,
                "avg_cycles": round(cycles, 2),
                "wall_s_per_q": round(wall, 3),
            })
        out[model] = entries
    return out


def summarize_rl_runs(run_dirs: list[Path]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rd in run_dirs:
        mp = rd / "metrics.jsonl"
        if not mp.is_file():
            continue
        recs = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
        upd = [r for r in recs if r.get("updated")]
        if not upd:
            continue
        first5 = upd[:5]
        last5 = upd[-5:]
        out[rd.name] = {
            "total_updates": len(upd),
            "total_batches": len(recs),
            "early_mean_k": round(fmean(r.get("mean_k", 0.0) for r in first5), 3),
            "final_mean_k": round(fmean(r.get("mean_k", 0.0) for r in last5), 3),
            "max_mean_k": round(max(r.get("mean_k", 0.0) for r in upd), 3),
            "final_k8_pct": round(100.0 * fmean(r.get("k8_frac", 0.0) for r in last5), 2),
            "max_k8_pct": round(100.0 * max(r.get("k8_frac", 0.0) for r in upd), 2),
            "early_reward": round(fmean(r.get("mean_reward", 0.0) for r in first5), 4),
            "final_reward": round(fmean(r.get("mean_reward", 0.0) for r in last5), 4),
            "mean_grad_norm": round(fmean(r.get("grad_norm", 0.0) for r in upd), 4),
            "elapsed_s": upd[-1].get("elapsed_s", 0.0),
        }
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Export PolyMind evaluation, compute, and RL stability summaries")
    p.add_argument("--eval-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--rl-dirs", nargs="*", type=Path, default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    build_report(args.eval_dirs, args.out)
    rows = load_predictions(args.eval_dirs)

    comp = build_compute_summary(rows)
    (args.out / "compute_latency.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    md_c = ["# End-to-End Compute, Per-Role Tokens, and Latency", ""]
    for model, entries in comp.items():
        md_c.append(f"## Backbone: `{model}`")
        md_c.append("")
        md_c.append("| Method | N | Actor Out | Planner Out | Worker Out | Reducer Out | Total Tok/Q | Rel. Cost | Avg Cycles | Latency (s/Q) |")
        md_c.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for e in entries:
            md_c.append(
                f"| `{e['method']}` | {e['n']} | {e['actor_out_tok']:.0f} | {e['planner_out_tok']:.0f} | "
                f"{e['worker_out_tok']:.0f} | {e['reducer_out_tok']:.0f} | {e['total_tok']:.0f} | "
                f"{e['rel_cost']:.2f}x | {e['avg_cycles']:.2f} | {e['wall_s_per_q']:.2f} |"
            )
        md_c.append("")
    (args.out / "compute_latency.md").write_text("\n".join(md_c) + "\n", encoding="utf-8")

    if args.rl_dirs:
        rl_sum = summarize_rl_runs(args.rl_dirs)
        (args.out / "rl_stability.json").write_text(json.dumps(rl_sum, indent=2) + "\n", encoding="utf-8")
        md_rl = ["# Online RL Role-Balance & Width Stability Summary", ""]
        md_rl.append("| Run | Updates | Early K | Final K | Max K | Final K=8 (%) | Max K=8 (%) | Early Rew | Final Rew | Elapsed (s) |")
        md_rl.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, s in rl_sum.items():
            md_rl.append(
                f"| `{name}` | {s['total_updates']} | {s['early_mean_k']:.2f} | {s['final_mean_k']:.2f} | "
                f"{s['max_mean_k']:.2f} | {s['final_k8_pct']:.1f}% | {s['max_k8_pct']:.1f}% | "
                f"{s['early_reward']:.3f} | {s['final_reward']:.3f} | {s['elapsed_s']:.0f} |"
            )
        (args.out / "rl_stability.md").write_text("\n".join(md_rl) + "\n", encoding="utf-8")

    print(f"Exported evaluation suite to {args.out}")


if __name__ == "__main__":
    main()
