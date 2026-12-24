from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from statistics import fmean
from typing import Any, Sequence

from .config import BENCHMARKS

_WORD_RE = re.compile(r"[a-z0-9]+")


def scope_similarity(a: str, b: str) -> float:
    def grams(s: str) -> Counter[str]:
        toks = _WORD_RE.findall(s.casefold())
        g = Counter(toks)
        for i in range(len(toks) - 1):
            g[f"{toks[i]}_{toks[i+1]}"] += 1
        return g

    ca, cb = grams(a), grams(b)
    if not ca or not cb:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def plan_diversity(scopes: Sequence[str], dup_threshold: float = 0.50) -> dict[str, float]:
    n = len(scopes)
    if n < 2:
        return {"mean_sim": 0.0, "max_sim": 0.0, "near_duplicate": 0.0}
    sims = [scope_similarity(scopes[i], scopes[j]) for i in range(n) for j in range(i + 1, n)]
    max_s = max(sims)
    return {
        "mean_sim": sum(sims) / len(sims),
        "max_sim": max_s,
        "near_duplicate": 1.0 if max_s >= dup_threshold else 0.0,
    }


def mcnemar_exact(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    if k == n // 2 and n % 2 == 0:
        return 1.0
    term = total = 1
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i
        total += term
    return float(min(Decimal(1), Decimal(2 * total) / (1 << n)))


def load_predictions(paths: Sequence[str | Path]) -> list[dict]:
    files: set[Path] = set()
    for p in map(Path, paths):
        if p.is_file():
            files.add(p.resolve())
        elif p.is_dir():
            files.update(f.resolve() for f in p.rglob("predictions.jsonl"))
    rows: list[dict] = []
    seen: set[tuple] = set()
    for f in sorted(files):
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip() or not line.endswith("\n"):
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (rec.get("model"), rec.get("method"), rec.get("dataset"), str(rec.get("id")), rec.get("seed"))
                if key not in seen:
                    seen.add(key)
                    rows.append(rec)
    return rows


def build_report(paths: Sequence[str | Path], out_dir: str | Path) -> dict:
    rows = load_predictions(paths)
    by_model: dict[str, dict[str, dict[str, dict[str, dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    for r in rows:
        by_model[r.get("model", "unknown")][r["method"]][r["dataset"]][str(r["id"])] = r

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_lines = ["# PolyMind Evaluation Report", ""]
    all_summary: dict[str, Any] = {}

    for model_name, methods in sorted(by_model.items()):
        md_lines.append(f"## Backbone: `{model_name}`")
        md_lines.append("")
        header = "| Method | " + " | ".join(BENCHMARKS) + " | Macro-6 | Tokens/Q | Rel. Cost | Avg K | Near-Dup | Mean Sim |"
        sep = "|---|" + "|".join(["---:"] * (len(BENCHMARKS) + 6)) + "|"
        md_lines.extend([header, sep])

        vanilla_toks = None
        if "vanilla" in methods:
            v_all = [r for d in methods["vanilla"].values() for r in d.values()]
            if v_all:
                vanilla_toks = fmean(r["input_tokens"] + r["output_tokens"] for r in v_all)

        table_rows = []
        for method, ds_map in methods.items():
            scores = {}
            all_recs = []
            for ds in BENCHMARKS:
                recs = list(ds_map.get(ds, {}).values())
                if recs:
                    scores[ds] = 100.0 * sum(r["score"] for r in recs) / len(recs)
                    all_recs.extend(recs)
            macro = fmean(scores.values()) if len(scores) == len(BENCHMARKS) else (fmean(scores.values()) if scores else 0.0)
            toks = fmean(r["input_tokens"] + r["output_tokens"] for r in all_recs) if all_recs else 0.0
            rel = (toks / vanilla_toks) if vanilla_toks else 1.0

            ks, dups, sims = [], [], []
            for r in all_recs:
                for p in r.get("plans") or []:
                    sc = p.get("scopes") or []
                    if sc:
                        ks.append(len(sc))
                        div = plan_diversity(sc)
                        dups.append(div["near_duplicate"])
                        sims.append(div["mean_sim"])
            avg_k = fmean(ks) if ks else 0.0
            dup_pct = 100.0 * fmean(dups) if dups else 0.0
            mean_sim = fmean(sims) if sims else 0.0

            table_rows.append(
                {
                    "method": method,
                    "scores": scores,
                    "macro6": macro,
                    "n_benchmarks": len(scores),
                    "tokens_per_q": toks,
                    "rel_cost": rel,
                    "avg_k": avg_k,
                    "near_dup_pct": dup_pct,
                    "mean_sim": mean_sim,
                }
            )

        table_rows.sort(key=lambda x: x["macro6"], reverse=True)
        for tr in table_rows:
            cols = [f"{tr['scores'][ds]:.1f}" if ds in tr["scores"] else "—" for ds in BENCHMARKS]
            k_str = f"{tr['avg_k']:.2f}" if tr["avg_k"] > 0 else "—"
            dup_str = f"{tr['near_dup_pct']:.1f}%" if tr["avg_k"] > 0 else "—"
            sim_str = f"{tr['mean_sim']:.2f}" if tr["avg_k"] > 0 else "—"
            md_lines.append(
                f"| `{tr['method']}` | "
                + " | ".join(cols)
                + f" | **{tr['macro6']:.1f}** | {tr['tokens_per_q']:.0f} | {tr['rel_cost']:.2f}x | {k_str} | {dup_str} | {sim_str} |"
            )
        md_lines.append("")

        baselines = {
            "vanilla", "cot", "sc", "self_refine", "reflexion", "retroformer",
            "depth_rl", "dot", "parammem", "parallel_union", "parallel_summary", "parallel_vote",
        }
        base_rows = [r for r in table_rows if r["method"] in baselines and r["n_benchmarks"] > 0]
        if base_rows:
            best_base = base_rows[0]["method"]
            md_lines.append(f"### Paired Comparison vs Strongest Baseline (`{best_base}`)")
            md_lines.append("")
            md_lines.append("| Method | Paired N | Delta (pp) | Wins | Losses | Ties | McNemar p |")
            md_lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for target in ("polymind", "polymind_t3", "polymind_t2", "polymind_sft", "polymind_prompt"):
                if target not in methods or best_base not in methods:
                    continue
                wins = losses = ties = 0
                for ds in BENCHMARKS:
                    a_map = methods[target].get(ds, {})
                    b_map = methods[best_base].get(ds, {})
                    for uid in set(a_map) & set(b_map):
                        sa, sb = int(a_map[uid]["score"]), int(b_map[uid]["score"])
                        if sa > sb:
                            wins += 1
                        elif sa < sb:
                            losses += 1
                        else:
                            ties += 1
                tot = wins + losses + ties
                if tot > 0:
                    delta = 100.0 * (wins - losses) / tot
                    pval = mcnemar_exact(wins, losses)
                    md_lines.append(f"| `{target}` | {tot} | {delta:+.2f} | {wins} | {losses} | {ties} | {pval:.4g} |")
            md_lines.append("")

        all_summary[model_name] = table_rows

    (out / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(all_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "method", *BENCHMARKS, "macro6", "tokens_per_q", "rel_cost", "avg_k", "near_dup_pct", "mean_sim"])
        for model_name, rows_list in all_summary.items():
            for tr in rows_list:
                w.writerow([
                    model_name, tr["method"],
                    *[round(tr["scores"][d], 2) if d in tr["scores"] else "" for d in BENCHMARKS],
                    round(tr["macro6"], 2), round(tr["tokens_per_q"], 1), round(tr["rel_cost"], 2),
                    round(tr["avg_k"], 2), round(tr["near_dup_pct"], 2), round(tr["mean_sim"], 3),
                ])
    return all_summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Generate PolyMind evaluation tables & McNemar report")
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    build_report(args.paths, args.out)
    print(f"Report written to {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
