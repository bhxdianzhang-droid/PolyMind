from __future__ import annotations

import argparse
import json
from pathlib import Path


def generate_figures(
    summary_json: Path,
    sweeps_json: Path | None,
    out_dir: Path,
    *,
    sweeps_name: str = "budget_sweeps.png",
    rl_rb_metrics: Path | None = None,
    rl_norb_metrics: Path | None = None,
) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    saved: list[Path] = []

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    for model_name, rows in summary.items():
        slug = model_name.lower().replace(" ", "_").replace("/", "_").replace("-", "_").replace(".", "")
        row_map = {r["method"]: r for r in rows}

        order = [
            ("vanilla", "Vanilla", "#94a3b8"),
            ("cot", "CoT", "#94a3b8"),
            ("sc", "Self-Consist.", "#94a3b8"),
            ("self_refine", "Self-Refine", "#64748b"),
            ("reflexion", "Reflexion", "#64748b"),
            ("retroformer", "Retroformer", "#475569"),
            ("depth_rl", "Depth+RL", "#334155"),
            ("dot", "DoT", "#0ea5e9"),
            ("parammem", "ParamMem", "#0284c7"),
            ("parallel_union", "Par-Union", "#f59e0b"),
            ("parallel_summary", "Par-Summary", "#f59e0b"),
            ("parallel_vote", "Par-Vote", "#d97706"),
            ("polymind_prompt", "PolyMind-Prompt", "#6366f1"),
            ("polymind_sft", "PolyMind-SFT", "#4f46e5"),
            ("polymind_t3", "PolyMind (T=3)", "#2563eb"),
            ("polymind", "PolyMind", "#10b981"),
        ]
        present = [(k, lbl, col) for k, lbl, col in order if k in row_map]
        if present:
            fig, ax = plt.subplots(figsize=(11.2, 4.4), dpi=220)
            vals = [row_map[k]["macro6"] for k, _, _ in present]
            labels = [lbl for _, lbl, _ in present]
            colors = [col for _, _, col in present]
            bars = ax.bar(range(len(present)), vals, color=colors, width=0.68, edgecolor="#1e293b", linewidth=0.5)
            ax.set_xticks(range(len(present)))
            ax.set_xticklabels(labels, rotation=28, ha="right")
            ax.set_ylabel("Macro-6 Accuracy / EM / Pass@1 (%)")
            ax.set_title(f"Main Results Across Six Benchmarks — {model_name}")
            ax.set_ylim(max(0, min(vals) - 8), min(100, max(vals) + 6))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
            fig.tight_layout()
            p = out_dir / f"main_results_{slug}.png"
            fig.savefig(p)
            plt.close(fig)
            saved.append(p)

        base_key = "polymind" if "polymind" in row_map else ("polymind_t3" if "polymind_t3" in row_map else "polymind_prompt")
        ablation_keys = [
            ("wo_scope_matrix", "w/o Scope Matrix"),
            ("wo_polybrief", "w/o PolyBrief"),
            ("wo_isolation", "w/o Isolation"),
            ("wo_role_balance", "w/o Role-Balance"),
            ("wo_verify", "w/o Verify Field"),
            ("wo_width_memory", "w/o Width Memory"),
            ("fixed_kl", "Fixed K, L"),
        ]
        abl_present = [(k, lbl) for k, lbl in ablation_keys if k in row_map]
        if abl_present and base_key in row_map:
            ref_score = row_map[base_key]["macro6"]
            fig, ax = plt.subplots(figsize=(7.8, 4.1), dpi=220)
            deltas = [row_map[k]["macro6"] - ref_score for k, _ in abl_present]
            y_pos = np.arange(len(abl_present))
            ax.barh(y_pos, deltas, color="#ef4444", alpha=0.85, edgecolor="#7f1d1d", linewidth=0.6)
            ax.axvline(0, color="#0f172a", linewidth=1.0)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([lbl for _, lbl in abl_present])
            ax.invert_yaxis()
            ax.set_xlabel("Delta vs PolyMind (pp)")
            ax.set_title(f"Ablation Study — {model_name}")
            lo = min(deltas)
            hi = max(deltas)
            pad = max(1.0, abs(lo) * 0.22)
            ax.set_xlim(min(0.0, lo) - pad, max(0.4, hi + 0.6))
            for y, d in zip(y_pos, deltas):
                ax.text(d - 0.15 if d < 0 else d + 0.15, y, f"{d:+.1f} pp", va="center", ha="right" if d < 0 else "left", fontsize=9, fontweight="bold")
            fig.tight_layout()
            p = out_dir / f"ablations_{slug}.png"
            fig.savefig(p)
            plt.close(fig)
            saved.append(p)

        if "polymind_prompt" in row_map and ("polymind" in row_map or "polymind_t3" in row_map):
            entries = []
            if "parallel_vote" in row_map:
                entries.append(("Naive\nWidth", row_map["parallel_vote"], "#f59e0b"))
            entries.append(("PolyMind\nPrompt", row_map["polymind_prompt"], "#94a3b8"))
            if "polymind_sft" in row_map:
                entries.append(("PolyMind\nSFT", row_map["polymind_sft"], "#6366f1"))
            if "polymind_t3" in row_map:
                entries.append(("PolyMind\n(T=3)", row_map["polymind_t3"], "#2563eb"))
            if "polymind" in row_map:
                entries.append(("PolyMind\n(Full)", row_map["polymind"], "#10b981"))

            fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=220)
            xs = range(len(entries))
            lbls = [e[0] for e in entries]
            cols = [e[2] for e in entries]
            nd_vals = [e[1]["near_dup_pct"] for e in entries]
            sm_vals = [e[1]["mean_sim"] for e in entries]

            b0 = axes[0].bar(xs, nd_vals, color=cols, width=0.55, edgecolor="#1e293b", linewidth=0.5)
            axes[0].set_xticks(xs)
            axes[0].set_xticklabels(lbls, fontsize=8.5)
            axes[0].set_ylabel("Near-Duplicate Scopes (%)")
            axes[0].set_title("Scope Near-Duplicates (Lower = Better)")
            axes[0].set_ylim(0, max(nd_vals) * 1.16)
            for b, v in zip(b0, nd_vals):
                axes[0].text(b.get_x() + b.get_width() / 2, v + max(nd_vals) * 0.02, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

            b1 = axes[1].bar(xs, sm_vals, color=cols, width=0.55, edgecolor="#1e293b", linewidth=0.5)
            axes[1].set_xticks(xs)
            axes[1].set_xticklabels(lbls, fontsize=8.5)
            axes[1].set_ylabel("Mean Pairwise Similarity")
            axes[1].set_title("Mean Scope Similarity (Lower = Better)")
            axes[1].set_ylim(0, max(sm_vals) * 1.16)
            for b, v in zip(b1, sm_vals):
                axes[1].text(b.get_x() + b.get_width() / 2, v + max(sm_vals) * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

            fig.suptitle(f"Scope Allocation Diversity — {model_name}")
            fig.tight_layout()
            p = out_dir / f"scope_diversity_{slug}.png"
            fig.savefig(p)
            plt.close(fig)
            saved.append(p)

        cap_order = [
            ("retroformer", "Retroformer\n(0M, Depth)", "#64748b"),
            ("depth_rl", "Depth+RL\n(62.9M, r=48)", "#334155"),
            ("polymind_prompt", "PolyMind-Prompt\n(0M, Width)", "#6366f1"),
            ("polymind_sft", "PolyMind-SFT\n(62.9M, 3×r16)", "#4f46e5"),
            ("polymind_t3", "PolyMind (T=3)\n(62.9M, RL)", "#2563eb"),
            ("polymind", "PolyMind\n(62.9M, Full)", "#10b981"),
        ]
        cap_present = [(k, lbl, col) for k, lbl, col in cap_order if k in row_map]
        if len(cap_present) >= 4 and ("depth_rl" in row_map or "polymind_sft" in row_map):
            fig, ax = plt.subplots(figsize=(8.4, 4.0), dpi=220)
            vals = [row_map[k]["macro6"] for k, _, _ in cap_present]
            bars = ax.bar(
                range(len(cap_present)),
                vals,
                color=[c for _, _, c in cap_present],
                width=0.58,
                edgecolor="#0f172a",
                linewidth=0.6,
            )
            ax.set_xticks(range(len(cap_present)))
            ax.set_xticklabels([lbl for _, lbl, _ in cap_present], fontsize=9)
            ax.set_ylabel("Macro-6 Accuracy / EM / Pass@1 (%)")
            ax.set_title(f"Capacity-Controlled Comparison (~62.9M LoRA Params) — {model_name}")
            ax.set_ylim(max(0, min(vals) - 6), min(100, max(vals) + 5))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
            fig.tight_layout()
            p = out_dir / f"capacity_scaling_{slug}.png"
            fig.savefig(p)
            plt.close(fig)
            saved.append(p)

    if sweeps_json and sweeps_json.is_file():
        sw = json.loads(sweeps_json.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), dpi=220)
        if "width_K" in sw:
            ks = sorted(int(k) for k in sw["width_K"]["polymind"])
            axes[0].plot(ks, [sw["width_K"]["polymind"][str(k)] for k in ks], "o-", color="#2563eb", lw=2, label="PolyMind")
            if "naive" in sw["width_K"]:
                axes[0].plot(ks, [sw["width_K"]["naive"][str(k)] for k in ks], "s--", color="#94a3b8", lw=1.8, label="Naive Width")
            if "oracle" in sw["width_K"]:
                axes[0].plot(ks, [sw["width_K"]["oracle"][str(k)] for k in ks], "^:", color="#10b981", lw=1.8, label="Oracle Width")
            axes[0].set_xlabel("Reflective Workers K")
            axes[0].set_ylabel("Performance (%)")
            axes[0].set_title("(a) Reflective Width K")
            axes[0].legend(frameon=False)
        if "cycles_T" in sw:
            ts = sorted(int(t) for t in sw["cycles_T"]["depth"])
            axes[1].plot(ts, [sw["cycles_T"]["depth"][str(t)] for t in ts], "s--", color="#64748b", lw=1.8, label="Depth-Only")
            if "polymind" in sw["cycles_T"]:
                pts = sorted(int(t) for t in sw["cycles_T"]["polymind"])
                axes[1].plot(pts, [sw["cycles_T"]["polymind"][str(t)] for t in pts], "o-", color="#2563eb", lw=2, label="PolyMind")
            axes[1].set_xlabel("Reflection Cycles T")
            axes[1].set_title("(b) Depth Saturation & Cycles T")
            axes[1].legend(frameon=False)
        if "budget_L" in sw:
            ls = sorted(int(l) for l in sw["budget_L"]["polymind"])
            axes[2].plot(ls, [sw["budget_L"]["polymind"][str(l)] for l in ls], "o-", color="#2563eb", lw=2, label="PolyMind")
            if "naive" in sw["budget_L"]:
                axes[2].plot(ls, [sw["budget_L"]["naive"][str(l)] for l in ls], "s--", color="#94a3b8", lw=1.8, label="Naive Width")
            axes[2].set_xlabel("Worker Token Budget L")
            axes[2].set_title("(c) Worker Token Budget L")
            axes[2].legend(frameon=False)
        fig.tight_layout()
        p = out_dir / sweeps_name
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    if rl_rb_metrics and rl_rb_metrics.is_file() and rl_norb_metrics and rl_norb_metrics.is_file():
        def _load_traj(fp: Path):
            steps, mk, k8, rew = [], [], [], []
            for ln in fp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("updated"):
                    steps.append(int(r["step"]))
                    mk.append(float(r.get("mean_k", 0.0)))
                    k8.append(100.0 * float(r.get("k8_frac", 0.0)))
                    rew.append(float(r.get("mean_reward", 0.0)))
            return steps, mk, k8, rew

        def _rolling(xs: list[float], win: int = 5) -> list[float]:
            return [sum(xs[max(0, i - win + 1) : i + 1]) / (i - max(0, i - win + 1) + 1) for i in range(len(xs))]

        s_rb, mk_rb, k8_rb, rw_rb = _load_traj(rl_rb_metrics)
        s_no, mk_no, k8_no, rw_no = _load_traj(rl_norb_metrics)
        if s_rb and s_no:
            fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), dpi=220)
            axes[0].plot(s_rb, mk_rb, "o-", color="#2563eb", lw=2.0, ms=3.5, label="Role-Balanced")
            axes[0].plot(s_no, mk_no, "s--", color="#ef4444", lw=2.0, ms=3.5, label="w/o Role-Balance")
            axes[0].set_xlabel("RL Update Step")
            axes[0].set_ylabel("Mean Selected Width K")
            axes[0].set_title("(a) Mean Reflective Width Drift (Fresh LoRA)")
            axes[0].legend(frameon=False)

            sft_rb = rl_rb_metrics.parent / "polymind_rl_s1_45.jsonl"
            sft_rb90 = rl_rb_metrics.parent / "polymind_rl_s46_90.jsonl"
            sft_no = rl_rb_metrics.parent / "unbalanced_sft.jsonl"
            if sft_rb.is_file() and sft_no.is_file():
                s1, _, _, r1 = _load_traj(sft_rb)
                if sft_rb90.is_file():
                    s2, _, _, r2 = _load_traj(sft_rb90)
                    s1 = s1 + [s1[-1] + x for x in s2]
                    r1 = r1 + r2
                sn, _, _, rn = _load_traj(sft_no)
                axes[1].plot(s1, _rolling(r1, 7), "o-", color="#2563eb", lw=2.0, ms=2.8, label="Role-Balanced (90 steps)")
                axes[1].plot(sn, _rolling(rn, 7), "s--", color="#ef4444", lw=2.0, ms=2.8, label="w/o Role-Balance (30 steps)")
                axes[1].set_xlabel("RL Update Step")
                axes[1].set_ylabel("Rolling Mean Rollout Reward")
                axes[1].set_title("(b) Online RL Reward Stability")
                axes[1].legend(frameon=False)
            else:
                axes[1].plot(s_rb, _rolling(rw_rb, 5), "o-", color="#2563eb", lw=2.0, ms=3.5, label="Role-Balanced")
                axes[1].plot(s_no, _rolling(rw_no, 5), "s--", color="#ef4444", lw=2.0, ms=3.5, label="w/o Role-Balance")
                axes[1].set_xlabel("RL Update Step")
                axes[1].set_ylabel("Rolling Mean Rollout Reward")
                axes[1].set_title("(b) Rollout Reward Trajectory")
                axes[1].legend(frameon=False)

            fig.suptitle("Role-Balanced Normalization Prevents Width Drift & Stabilizes Online RL")
            fig.tight_layout()
            p = out_dir / "role_balance_stability.png"
            fig.savefig(p)
            plt.close(fig)
            saved.append(p)

    return saved


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Generate PolyMind evaluation figures")
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--sweeps", type=Path, default=None)
    p.add_argument("--sweeps-name", type=str, default="budget_sweeps.png")
    p.add_argument("--rl-rb", type=Path, default=None)
    p.add_argument("--rl-norb", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args(argv)
    paths = generate_figures(
        args.summary,
        args.sweeps,
        args.out,
        sweeps_name=args.sweeps_name,
        rl_rb_metrics=args.rl_rb,
        rl_norb_metrics=args.rl_norb,
    )
    for f in paths:
        print("Saved figure:", f)


if __name__ == "__main__":
    main()
