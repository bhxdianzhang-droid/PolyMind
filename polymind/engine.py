from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

from baselines.memory import ReflectiveMemory
from baselines.runner import run_best_of_k, run_sc, step_serial_baseline
from .config import ALL_METHODS, EngineConfig
from .memory import WidthMemory
from .metrics import plan_diversity
from .prompts import (
    actor_initial_prompt,
    actor_rethink_prompt,
    actor_revise_prompt,
    format_context,
    format_worker_reports,
    parse_plan,
    planner_prompt,
    reducer_prompt,
    verify_rerank_prompt,
    worker_prompt,
)
from .tasks import Task, evaluate_batch, extract_answer, extract_code


class PolyMindEngine:
    def __init__(
        self,
        roles_backend,
        cfg: EngineConfig,
        *,
        actor_backend=None,
        width_memory: WidthMemory | None = None,
        reflective_memory: ReflectiveMemory | None = None,
    ):
        self.roles = roles_backend
        self.actor = actor_backend if actor_backend is not None else roles_backend
        self.cfg = cfg
        self.width_memory = width_memory
        self.reflective_memory = reflective_memory or ReflectiveMemory()

    def _call(
        self,
        states: list[dict[str, Any]],
        role: str,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        seeds: list[int] | None = None,
    ) -> list[str]:
        if not states:
            return []
        backend = self.actor if role == "actor" else self.roles
        calls = backend.generate(role, prompts, max_tokens, temperature, seeds=seeds)
        texts: list[str] = []
        for s, c in zip(states, calls):
            c = dict(c)
            c["cycle"] = s["cycle"]
            s["calls"].append(c)
            texts.append(c["response"])
        return texts

    def initial_attempts(
        self,
        tasks: list[Task],
        *,
        cot: bool = False,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        temp = self.cfg.actor_init_temperature if temperature is None else temperature
        states: list[dict[str, Any]] = [
            {"task": t, "calls": [], "cycle": 0, "plans": [], "notes": [], "history": [], "wall_s": 0.0}
            for t in tasks
        ]
        t0 = time.monotonic()
        prompts = [actor_initial_prompt(t, cot=cot) for t in tasks]
        seeds = [self.cfg.seed + i for i in range(len(tasks))]
        outs = self._call(states, "actor", prompts, self.cfg.actor_tokens, temp, seeds=seeds)
        evals = evaluate_batch(tasks, outs)
        dt = (time.monotonic() - t0) / max(1, len(tasks))
        for s, ans, ev in zip(states, outs, evals):
            s["answer"] = ans
            s["initial_answer"] = ans
            s["eval"] = ev
            s["reward"] = ev.reward
            s["passed"] = ev.passed
            s["wall_s"] += dt
            s["rejected"] = [] if ev.passed else ([ev.extracted] if (ev.extracted and s["task"].family != "code") else [])
            s["history"].append({"cycle": 0, "passed": ev.passed, "error_type": ev.error_type})
        return states

    def _step_width(
        self,
        active: list[dict[str, Any]],
        method: str,
        training: bool = False,
    ) -> None:
        cfg = self.cfg
        t0 = time.monotonic()
        evidence_guided = method in ("polymind", "polymind_t2")
        naive_width = method in ("parallel_union", "parallel_summary", "parallel_vote", "wo_scope_matrix")
        fixed_kl = method in ("fixed_kl", "oracle_width")
        use_memory = (
            self.width_memory is not None
            and self.width_memory.fitted
            and method not in ("wo_width_memory", "polymind_prompt", "wo_scope_matrix")
            and not naive_width
        )
        ctxs = [
            format_context(
                s["task"], s["answer"], s["eval"].feedback,
                rejected_answers=(s.get("rejected") if evidence_guided else None),
            )
            for s in active
        ]

        plans: list[tuple[list[tuple[str, str]], int, bool]] = []
        if naive_width:
            generic = ("Independently critique this failed attempt", "Give concrete evidence of any defect and a specific fix.")
            plans = [([generic] * cfg.width, cfg.worker_tokens, False) for _ in active]
        else:
            priors = [
                self.width_memory.prior(ctx, domain=s["task"].family, error_type=s["eval"].error_type)
                if use_memory
                else ""
                for s, ctx in zip(active, ctxs)
            ]
            p_prompts = [
                planner_prompt(ctx, cfg, prior=pr, fixed=fixed_kl, evidence_guided=evidence_guided, cycle_idx=s["cycle"])
                for s, ctx, pr in zip(active, ctxs, priors)
            ]
            p_seeds = [cfg.seed + 2000 * s["cycle"] + i for i, s in enumerate(active)]
            raw_plans = self._call(active, "planner", p_prompts, cfg.planner_tokens, cfg.temperature, seeds=p_seeds)
            for s, raw_p, pr in zip(active, raw_plans, priors):
                scopes, cap_l, is_fb = parse_plan(raw_p, s["task"], cfg, fixed=fixed_kl)
                plans.append((scopes, cap_l, is_fb))
                if pr and self.width_memory is not None:
                    m_k = self.width_memory.predict(
                        format_context(s["task"], s["answer"], s["eval"].feedback),
                        domain=s["task"].family,
                        error_type=s["eval"].error_type,
                    )
                    if m_k is not None and m_k[0] != len(scopes):
                        self.width_memory.stats["overrides"] += 1

        for s, (scopes, cap_l, is_fb) in zip(active, plans):
            scope_names = [a for a, _ in scopes]
            div = plan_diversity(scope_names)
            s["plans"].append(
                {
                    "cycle": s["cycle"],
                    "K": len(scopes),
                    "L": cap_l,
                    "scopes": scope_names,
                    "constraints": [b for _, b in scopes],
                    "fallback": is_fb,
                    "mean_sim": round(div["mean_sim"], 4),
                    "near_duplicate": bool(div["near_duplicate"]),
                }
            )

        reviews: list[list[str]] = [[] for _ in active]
        if method == "wo_isolation":
            max_k = max(len(sc) for sc, _, _ in plans)
            for slot in range(max_k):
                slot_indices = [i for i, (sc, _, _) in enumerate(plans) if slot < len(sc)]
                by_cap: dict[int, list[tuple[int, str, int]]] = defaultdict(list)
                for i in slot_indices:
                    sc, cap_l, _ = plans[i]
                    a, b = sc[slot]
                    wp = worker_prompt(ctxs[i], a, b, evidence_guided=False, prior_worker_notes=reviews[i])
                    by_cap[cap_l].append((i, wp, cfg.seed + 3000 * active[i]["cycle"] + 37 * i + slot))
                for cap_l, items in by_cap.items():
                    outs = self._call(
                        [active[i] for i, _, _ in items],
                        "worker",
                        [p for _, p, _ in items],
                        cap_l,
                        cfg.temperature,
                        seeds=[sd for _, _, sd in items],
                    )
                    for (i, _, _), out in zip(items, outs):
                        reviews[i].append(out)
        else:
            by_cap = defaultdict(list)
            for i, (scopes, cap_l, _) in enumerate(plans):
                for j, (a, b) in enumerate(scopes):
                    wp = worker_prompt(ctxs[i], a, b, evidence_guided=evidence_guided, prior_worker_notes=None)
                    by_cap[cap_l].append((i, wp, cfg.seed + 3000 * active[i]["cycle"] + 37 * i + j))
            for cap_l, items in by_cap.items():
                outs = self._call(
                    [active[i] for i, _, _ in items],
                    "worker",
                    [p for _, p, _ in items],
                    cap_l,
                    cfg.temperature,
                    seeds=[sd for _, _, sd in items],
                )
                for (i, _, _), out in zip(items, outs):
                    reviews[i].append(out)

        if method == "oracle_width":
            rev_states, rev_prompts, rev_seeds, owner_idx = [], [], [], []
            for i, (s, reps) in enumerate(zip(active, reviews)):
                for j, rep in enumerate(reps):
                    rev_states.append(s)
                    rev_prompts.append(
                        actor_revise_prompt(
                            s["task"], s["answer"], s["eval"].feedback, rep,
                            show_previous_draft=cfg.show_previous_draft, evidence_guided=False,
                        )
                    )
                    rev_seeds.append(cfg.seed + 7000 * s["cycle"] + 31 * i + j)
                    owner_idx.append(i)
            all_rev = self._call(rev_states, "actor", rev_prompts, cfg.actor_tokens, cfg.actor_revise_temperature, seeds=rev_seeds)
            all_ev = evaluate_batch([active[i]["task"] for i in owner_idx], all_rev)
            grouped: dict[int, list[tuple[str, Any]]] = defaultdict(list)
            for idx, ans, ev in zip(owner_idx, all_rev, all_ev):
                grouped[idx].append((ans, ev))
            dt = (time.monotonic() - t0) / max(1, len(active))
            for i, s in enumerate(active):
                cands = grouped[i]
                winner = next(((a, e) for a, e in cands if e.passed), cands[0])
                s["answer"], s["eval"] = winner
                s["reward"], s["passed"] = winner[1].reward, winner[1].passed
                s["oracle_hits"] = sum(int(e.passed) for _, e in cands)
                s["oracle_k"] = len(cands)
                s["wall_s"] += dt
                s["history"].append({"cycle": s["cycle"], "passed": s["passed"], "error_type": s["eval"].error_type})
            return

        if method == "parallel_union":
            briefs = [format_worker_reports(rs) for rs in reviews]
        else:
            mode_map = {
                "parallel_summary": "summary",
                "wo_polybrief": "no_brief",
                "parallel_vote": "vote",
                "wo_verify": "no_verify",
                "polymind": "polybrief_evidence",
                "polymind_t2": "polybrief_evidence",
            }
            red_mode = mode_map.get(method, "polybrief")
            r_prompts = [
                reducer_prompt(ctx, rs, assignments=plan[0], mode=red_mode)
                for ctx, rs, plan in zip(ctxs, reviews, plans)
            ]
            r_seeds = [cfg.seed + 4000 * s["cycle"] + i for i, s in enumerate(active)]
            briefs = self._call(active, "reducer", r_prompts, cfg.reducer_tokens, cfg.temperature, seeds=r_seeds)

        rev_prompts = [
            actor_revise_prompt(
                s["task"],
                s["answer"],
                s["eval"].feedback,
                b,
                show_previous_draft=cfg.show_previous_draft,
                evidence_guided=evidence_guided,
            )
            for s, b in zip(active, briefs)
        ]
        rev_temp = 0.4 if training else (0.2 if (evidence_guided and active[0]["cycle"] >= 2) else cfg.actor_revise_temperature)
        rev_seeds = [cfg.seed + 5000 * s["cycle"] + i for i, s in enumerate(active)]
        revised = self._call(active, "actor", rev_prompts, cfg.actor_tokens, rev_temp, seeds=rev_seeds)

        if evidence_guided and not training:
            rerank_idxs = [i for i, s in enumerate(active) if s["cycle"] >= 2]
            if rerank_idxs:
                alt_states = [active[i] for i in rerank_idxs]
                alt_prompts = [
                    actor_rethink_prompt(
                        active[i]["task"],
                        active[i]["answer"],
                        active[i]["eval"].feedback,
                        briefs[i],
                        rejected_answers=active[i].get("rejected"),
                    )
                    for i in rerank_idxs
                ]
                alt_seeds = [cfg.seed + 8000 * active[i]["cycle"] + i for i in rerank_idxs]
                alt_cands = self._call(alt_states, "actor", alt_prompts, cfg.actor_tokens, 0.65, seeds=alt_seeds)

                need_judge = []
                for i, cand_b in zip(rerank_idxs, alt_cands):
                    cand_a = revised[i]
                    t = active[i]["task"]
                    rej_set = set(active[i].get("rejected") or [])
                    if t.family == "code":
                        def _compiles(ans: str) -> bool:
                            code = extract_code(ans, t.meta.get("entry_point", ""))
                            try:
                                compile(code, "<cand>", "exec")
                                return bool(code.strip())
                            except SyntaxError:
                                return False
                        ok_a, ok_b = _compiles(cand_a), _compiles(cand_b)
                        if ok_b and not ok_a:
                            revised[i] = cand_b
                            continue
                        if ok_a and not ok_b:
                            continue
                    else:
                        ext_a, ext_b = extract_answer(t, cand_a), extract_answer(t, cand_b)
                        if ext_a == ext_b:
                            continue
                        if ext_a in rej_set and ext_b and ext_b not in rej_set:
                            revised[i] = cand_b
                            continue
                        if ext_b in rej_set and ext_a and ext_a not in rej_set:
                            continue
                    need_judge.append((i, cand_a, cand_b))

                if need_judge:
                    j_states = [active[i] for i, _, _ in need_judge]
                    j_prompts = [
                        verify_rerank_prompt(
                            active[i]["task"],
                            active[i]["eval"].feedback,
                            briefs[i],
                            ca,
                            cb,
                            rejected_answers=active[i].get("rejected"),
                        )
                        for i, ca, cb in need_judge
                    ]
                    j_seeds = [cfg.seed + 9000 * active[i]["cycle"] + i for i, _, _ in need_judge]
                    judgments = self._call(j_states, "actor", j_prompts, 192, 0.0, seeds=j_seeds)
                    for (i, ca, cb), jtxt in zip(need_judge, judgments):
                        last_lines = "\n".join(jtxt.strip().splitlines()[-3:]).upper()
                        if "CHOICE: B" in last_lines or "CANDIDATE B" in last_lines.splitlines()[-1]:
                            revised[i] = cb

        evals = evaluate_batch([s["task"] for s in active], revised)
        dt = (time.monotonic() - t0) / max(1, len(active))
        for s, ans, ev, b in zip(active, revised, evals, briefs):
            s["last_brief"] = b
            s["answer"] = ans
            s["eval"] = ev
            s["reward"] = ev.reward
            s["passed"] = ev.passed
            if not ev.passed and ev.extracted and s["task"].family != "code":
                s.setdefault("rejected", []).append(ev.extracted)
            s["wall_s"] += dt
            s["history"].append({"cycle": s["cycle"], "passed": ev.passed, "error_type": s["eval"].error_type})

    def run(
        self,
        tasks: list[Task],
        method: str,
        *,
        shared_initial: list[dict[str, Any]] | None = None,
        cycles_override: int | None = None,
    ) -> list[dict[str, Any]]:
        if method not in ALL_METHODS:
            raise ValueError(f"Unknown method {method!r}")
        cfg = self.cfg

        if method == "sc":
            return run_sc(self, tasks)
        if method == "best_of_k":
            return run_best_of_k(self, tasks)
        if method == "cot":
            return self.initial_attempts(tasks, cot=True)
        if method == "vanilla":
            if shared_initial is not None:
                return [
                    dict(s, calls=list(s["calls"]), plans=list(s["plans"]), notes=list(s["notes"]), history=list(s["history"]))
                    for s in shared_initial
                ]
            return self.initial_attempts(tasks, cot=False)

        if shared_initial is None:
            states = self.initial_attempts(tasks, cot=False)
        else:
            states = [
                dict(s, calls=list(s["calls"]), plans=list(s["plans"]), notes=list(s["notes"]),
                     history=list(s["history"]), rejected=list(s.get("rejected", [])))
                for s in shared_initial
            ]

        default_cycles = {
            "self_refine": cfg.refine_cycles,
            "reflexion": cfg.reflexion_cycles,
            "retroformer": cfg.retroformer_cycles,
            "depth_rl": cfg.retroformer_cycles,
            "dot": cfg.dot_cycles,
            "parammem": cfg.parammem_cycles,
            "polymind": max(cfg.cycles, 4),
            "polymind_t3": 3,
            "polymind_t2": 2,
            "oracle_width": 1,
        }.get(method, cfg.cycles)
        max_cycles = cycles_override if cycles_override is not None else default_cycles

        serial_methods = {"self_refine", "reflexion", "retroformer", "depth_rl", "dot", "parammem"}
        for _ in range(max_cycles):
            active = [s for s in states if not s["passed"]]
            if not active:
                break
            for s in active:
                s["cycle"] += 1
            if method in serial_methods:
                step_serial_baseline(self, active, method, training=False)
            else:
                self._step_width(active, method, training=False)
        return states

    def sample_rl_groups(
        self,
        failed_states: list[dict[str, Any]],
        group_size: int,
        *,
        method: str = "polymind",
    ) -> list[list[dict[str, Any]]]:
        groups: list[list[dict[str, Any]]] = []
        flat: list[dict[str, Any]] = []
        for idx, base in enumerate(failed_states):
            grp = []
            for g in range(group_size):
                st = {
                    "task": base["task"],
                    "answer": base["answer"],
                    "initial_answer": base["answer"],
                    "eval": base["eval"],
                    "reward": 0.0,
                    "passed": False,
                    "cycle": 1,
                    "calls": [],
                    "plans": [],
                    "notes": [],
                    "history": [],
                    "wall_s": 0.0,
                    "_group_idx": idx,
                    "_rollout_idx": g,
                }
                grp.append(st)
                flat.append(st)
            groups.append(grp)

        if method == "depth_rl":
            step_serial_baseline(self, flat, "depth_rl", training=True)
        else:
            self._step_width(flat, method, training=True)
        return groups
