from __future__ import annotations

import json
import re
from typing import Sequence

from .config import EngineConfig
from .tasks import Task

DEFAULT_SCOPES = {
    "code": [
        ("Boundary & empty inputs", "List concrete edge inputs (empty, single item, negative, max) and expected vs actual outputs."),
        ("Loop, index & state transitions", "Trace one tricky iteration step-by-step and flag any off-by-one or state-mutation bug."),
        ("Return type, signature & contract", "Check exact function name, parameter order, and return type/format against the specification and example test."),
        ("Core algorithm & invariants", "Check whether the underlying algorithm is logically sound; if flawed, give a minimal counterexample and better approach."),
        ("Hidden assumptions & sorting/duplicates", "Identify any unstated assumption about ordering, duplicates, case sensitivity, or data types."),
        ("Exception & special-value handling", "Check division by zero, None, floating-point precision, or unicode/whitespace edge cases."),
        ("Complexity & termination", "Check for infinite loops, excessive recursion, or timeout risks on larger inputs."),
        ("Alternative decomposition", "Verify the logic independently by contrasting with a direct brute-force reference on small inputs."),
    ],
    "math": [
        ("Problem conditions & translation", "List every given constraint/condition and flag any misread, dropped, or mistranslated quantity."),
        ("Algebraic & arithmetic verification", "Independently recompute each critical equation and pinpoint the first step with a calculation or sign error."),
        ("Domain, cases & boundary checks", "Check integer/positive/distinct constraints, extraneous roots, edge cases, or over/under-counting."),
        ("Back-substitution & sanity check", "Substitute the attempted answer back into the original problem statement to verify or falsify it."),
        ("Alternative solution method", "Outline a different derivation path (e.g., complementary counting, modular check, or symmetry) and compare results."),
        ("Final simplification & answer form", "Check whether the final fraction, radical, units, or requested quantity matches what the question actually asks for."),
        ("Hidden case split", "Check if the problem splits into multiple mutually exclusive cases that were merged or omitted."),
        ("Extreme/small-n check", "Test the derived formula on a tiny concrete case (n=1 or n=2) to verify the formula itself."),
    ],
    "qa": [
        ("Bridge entity & hop-1 verification", "Quote the exact sentence from the passages establishing the first entity/fact and check if the wrong entity was selected."),
        ("Second-hop relation & comparison", "Quote the exact passage sentence for the second hop (date, birthplace, director, nationality, comparison) and verify the link."),
        ("Disambiguation & distractor check", "Check whether two similarly named people/works/places in the passages were conflated."),
        ("Exact answer format & minimality", "Check what the question specifically asks (person name, date, location, yes/no) and ensure the span is exact and minimal."),
        ("Temporal & numerical comparison", "Explicitly compare dates, ages, or orderings quoted verbatim from the passages."),
        ("Missing supporting passage", "Scan all supplied passages for any overlooked paragraph directly mentioning the bridge entity."),
        ("Negation & question-type check", "Verify whether the question asks 'same/different', 'first/last', 'older/younger', or 'which country/city'."),
        ("Direct quote consistency", "Verify every claim in the attempt is directly grounded in a verbatim quote from the passages."),
    ],
}


def output_format_instruction(task: Task, direct: bool = False) -> str:
    fam = task.family
    if fam == "code":
        if direct:
            return "Return ONLY one complete Python code block (```python ... ```) implementing the required function, including any needed imports. Do not include tests or extra prose."
        return "Return one complete Python code block (```python ... ```) implementing the required function, including any needed imports. Do not include test code inside the final block."
    if fam == "math":
        if direct:
            return "Solve concisely and put ONLY the exact final numeric/symbolic answer on the last line as `Answer: <value>` (no units or extra words after it)."
        return "End with the exact final numeric/symbolic answer on the last line formatted strictly as `Answer: <value>` (no units or extra text on that line)."
    if direct:
        return "Using ONLY the supplied passages, give the exact concise answer on a single line formatted strictly as `Answer: <short entity, date, or yes/no>`."
    return "Using ONLY the supplied passages, reason briefly over the supporting facts and end with the exact minimal answer on the last line formatted strictly as `Answer: <short entity, date, or yes/no>` (e.g., `Answer: yes` or `Answer: Paris`)."


def actor_initial_prompt(task: Task, cot: bool = False) -> str:
    if cot:
        if task.family == "code":
            cue = "First outline the algorithm and edge cases concisely, then write the complete solution."
        elif task.family == "math":
            cue = "Think step by step, verify each calculation carefully, and then give the final answer."
        else:
            cue = "Identify the relevant bridge facts from the supplied passages step by step, then give the exact minimal answer."
        return f"{task.prompt}\n\n{cue}\n{output_format_instruction(task, direct=False)}"
    return f"{task.prompt}\n\n{output_format_instruction(task, direct=True)}"


def format_context(
    task: Task,
    attempt: str,
    feedback: str,
    rejected_answers: Sequence[str] | None = None,
) -> str:
    draft = attempt.strip()
    if len(draft) > 3500:
        draft = draft[:3500] + "\n...[truncated]"
    rej_block = ""
    if rejected_answers:
        uniq = list(dict.fromkeys(a for a in rejected_answers if a and len(a) < 120))[:5]
        if uniq:
            rej_block = "\n\n### Previously Ruled-Out Wrong Answers (do NOT repeat)\n" + ", ".join(repr(a) for a in uniq)
    return (
        f"### Task\n{task.prompt}\n\n"
        f"### Current Attempt\n{draft}\n\n"
        f"### Evaluator Feedback\n{feedback}{rej_block}"
    )


def planner_prompt(
    ctx: str,
    cfg: EngineConfig,
    prior: str = "",
    fixed: bool = False,
    evidence_guided: bool = False,
    cycle_idx: int = 1,
) -> str:
    if fixed:
        budget_spec = f"Set K={cfg.width} and L={cfg.worker_tokens}."
    else:
        budget_spec = (
            f"Choose K between 1 and {cfg.max_width} (typically {cfg.width}; use K=2-3 for localized errors, "
            f"K=4-6 for multi-step or structural errors) and L between 96 and {cfg.worker_tokens} (typically {cfg.worker_tokens})."
        )
    prior_block = f"\nWidth Memory Prior: {prior}\nYou may follow or override this prior if the current failure warrants a different decomposition.\n" if prior else ""
    extra = ""
    if evidence_guided:
        if cycle_idx >= 2:
            extra = (
                " Since an earlier revision attempt already failed, dedicate at least one reviewer to a "
                "completely alternative solution strategy or overlooked passage/case rather than minor patching."
            )
        else:
            extra = (
                " Make sure scopes cover both localized bug hunting (edge cases, arithmetic/entity verification) "
                "and high-level validity of the chosen approach."
            )
    return (
        "You are allocating parallel review work on a failed attempt. Given the task, the current answer, "
        "and the evaluator feedback, output ONLY a valid JSON object with fields "
        "`K` (number of reviewers), `L` (token cap per reviewer), and `scopes` (a list of exactly K entries, "
        "each with `scope` and `constraint`).\n"
        f"{budget_spec}\n"
        "Each scope must name one DISTINCT, non-overlapping aspect of the current answer to inspect. "
        "Two scopes must NEVER inspect the same aspect. Do NOT solve the task yourself."
        f"{extra}"
        f"{prior_block}\n"
        'JSON schema example: {"K": 4, "L": 256, "scopes": [{"scope": "...", "constraint": "..."}]}\n\n'
        f"{ctx}\n\nJSON:"
    )


def parse_plan(
    text: str,
    task: Task,
    cfg: EngineConfig,
    fixed: bool = False,
) -> tuple[list[tuple[str, str]], int, bool]:
    try:
        cleaned = text.split("</think>")[-1].strip()
        start = cleaned.find("{")
        if start != -1:
            raw, _ = json.JSONDecoder().raw_decode(cleaned[start:])
            k_raw = int(raw.get("K", cfg.width))
            l_raw = int(raw.get("L", cfg.worker_tokens))
            k = cfg.width if fixed else max(1, min(cfg.max_width, k_raw))
            cap = cfg.worker_tokens if fixed else max(64, min(cfg.worker_tokens, l_raw))
            rows: list[tuple[str, str]] = []
            seen: set[str] = set()
            for item in (raw.get("scopes") or []):
                if not isinstance(item, dict):
                    continue
                sc = str(item.get("scope", "")).strip()[:180]
                cn = str(item.get("constraint", "")).strip()[:220]
                if sc and cn and sc.casefold() not in seen:
                    seen.add(sc.casefold())
                    rows.append((sc, cn))
                if len(rows) == k:
                    break
            if len(rows) >= 1 and (len(rows) == k or (not fixed and len(rows) >= 2)):
                return rows, cap, False
    except Exception:
        pass
    defaults = DEFAULT_SCOPES[task.family]
    k = cfg.width
    return [(s, c) for s, c in defaults[:k]], cfg.worker_tokens, True


def worker_prompt(
    ctx: str,
    scope: str,
    constraint: str,
    evidence_guided: bool = False,
    prior_worker_notes: Sequence[str] | None = None,
) -> str:
    prev_block = ""
    if prior_worker_notes:
        joined = "\n".join(f"- Reviewer {i}: {note}" for i, note in enumerate(prior_worker_notes, 1))
        prev_block = f"\n### Earlier Reviewers' Notes\n{joined}\n"

    if evidence_guided:
        format_req = (
            "Stay strictly within your assigned scope. Give concrete evidence (a specific failing input, "
            "arithmetic contradiction, wrong step, or verbatim passage quote) and a precise actionable fix. "
            "If you find a concrete smoking-gun defect, tag it `[HIGH-EVIDENCE]`. "
            "Tag `[APPROACH-FLAW]` ONLY if the overall algorithm/bridge-entity is fundamentally unfixable by patching. Be concise."
        )
    else:
        format_req = (
            "Stay strictly within your assigned scope. Give concrete evidence (counterexample, wrong step, "
            "or verbatim fact) and a specific actionable fix if a defect exists. Be concise."
        )

    return (
        f"You are an independent specialist reviewer inspecting ONLY one assigned aspect of a failed attempt.\n"
        f"Assigned Scope: {scope}\n"
        f"Output Constraint: {constraint}\n"
        f"{format_req}\n\n"
        f"{ctx}{prev_block}\n\nReview:"
    )


def format_worker_reports(
    reports: Sequence[str],
    assignments: Sequence[tuple[str, str]] | None = None,
    branch_aware: bool = False,
) -> str:
    if branch_aware and assignments is not None:
        lines = []
        for idx, ((sc, cn), rep) in enumerate(zip(assignments, reports), 1):
            clean = rep.strip()
            status = "returned" if clean else "empty"
            lines.append(
                f"[Branch {idx} | Scope: {sc} | Constraint: {cn} | Status: {status}]\n"
                f"{clean if clean else '(empty response — ignore)'}"
            )
        return "\n\n".join(lines)
    return "\n\n".join(f"Reviewer {i}:\n{rep.strip()}" for i, rep in enumerate(reports, 1))


def reducer_prompt(
    ctx: str,
    reports: Sequence[str],
    assignments: Sequence[tuple[str, str]] | None = None,
    mode: str = "polybrief",
) -> str:
    branch_aware = mode == "polybrief_evidence"
    packed = format_worker_reports(reports, assignments=assignments, branch_aware=branch_aware)

    if mode == "polybrief_evidence":
        inst = (
            "Compile the parallel branch reports into a structured **PolyBrief** for the solver.\n"
            "Rules:\n"
            "1. Ignore any branch with Status: empty or vague speculation without concrete evidence.\n"
            "2. Preserve high-evidence minority findings: if even ONE branch provides a `[HIGH-EVIDENCE]` "
            "concrete failing input, calculation error, or verbatim quote proving a defect, include its fix in Revise rather than dropping it by majority vote.\n"
            "3. Set `Strategy: RETHINK` ONLY if a branch provides concrete `[APPROACH-FLAW]` proof that the core method/entity is fundamentally wrong (or if prior revisions already failed); otherwise set `Strategy: PATCH`.\n"
            "Output strictly these four sections:\n"
            "Strategy: <PATCH or RETHINK>\n"
            "Keep: <verified correct parts to retain; write 'None — rebuild cleanly' if Strategy is RETHINK>\n"
            "Revise: <numbered concrete fixes backed by specific evidence, avoiding any previously ruled-out wrong answers>\n"
            "Verify: <2-3 quick concrete checks the solver must pass before emitting the final answer>"
        )
    elif mode == "polybrief":
        inst = (
            "Compress the independent reviewer reports into a concise, actionable **PolyBrief** with exactly three fields:\n"
            "Keep: <parts of the current attempt confirmed correct so the solver does not break them>\n"
            "Revise: <concrete, specific repairs supported by reviewer evidence; resolve conflicts by preferring concrete evidence and corroborated findings>\n"
            "Verify: <concrete checklist of conditions/tests the revised answer must satisfy>\n"
            "Be compact, accurate, and directly usable for revision."
        )
    elif mode == "no_verify":
        inst = (
            "Compress the independent reviewer reports into a concise revision brief with exactly two fields:\n"
            "Keep: <parts of the current attempt confirmed correct>\n"
            "Revise: <concrete, specific repairs supported by reviewer evidence>\n"
            "Be compact and actionable."
        )
    elif mode == "no_brief":
        inst = "Write a concise summary combining the key points from the reviewer reports for the next attempt."
    elif mode in ("summary", "vote"):
        from baselines.prompts import naive_width_reducer_prompt
        return naive_width_reducer_prompt(ctx, packed, mode)
    else:
        raise ValueError(f"Unknown reducer mode: {mode}")

    return f"{ctx}\n\n### Parallel Reviewer Outputs\n{packed}\n\n### Reduction Task\n{inst}\n\nBrief:"


def actor_revise_prompt(
    task: Task,
    prev_attempt: str,
    feedback: str,
    brief: str,
    show_previous_draft: bool = True,
    evidence_guided: bool = False,
) -> str:
    rethink = evidence_guided and bool(re.search(r"(?im)^\s*Strategy\s*:\s*RETHINK\b", brief))
    draft = prev_attempt.strip()
    if len(draft) > 3200:
        draft = draft[:3200] + "\n...[truncated]"

    if rethink:
        header = (
            "A review of your previous failed attempt concluded that the overall approach was flawed (Strategy: RETHINK). "
            "Discard the faulty strategy from the previous attempt and solve the task cleanly from first principles using the PolyBrief below."
        )
        draft_block = f"\n### Previous Failed Attempt (Do NOT repeat its flawed approach)\n{draft}\n" if show_previous_draft else ""
    else:
        header = (
            "Your previous attempt did not pass verification. Revise it carefully using the review brief below: "
            "preserve everything in `Keep`, apply every correction in `Revise`, and verify all items in `Verify` before outputting your final answer."
        )
        draft_block = f"\n### Previous Attempt\n{draft}\n" if show_previous_draft else ""

    return (
        f"### Task\n{task.prompt}\n"
        f"{draft_block}\n"
        f"### Evaluator Feedback\n{feedback}\n\n"
        f"### Review Brief\n{brief.strip()}\n\n"
        f"### Revision Instructions\n{header}\n"
        f"{output_format_instruction(task, direct=False)}"
    )


def actor_rethink_prompt(
    task: Task,
    prev_attempt: str,
    feedback: str,
    brief: str,
    rejected_answers: Sequence[str] | None = None,
) -> str:
    rej = ""
    if rejected_answers:
        uniq = list(dict.fromkeys(a for a in rejected_answers if a and len(a) < 120))[:5]
        if uniq:
            rej = f"\nPreviously ruled-out wrong answers (you MUST NOT output any of these): {', '.join(repr(a) for a in uniq)}\n"
    return (
        f"### Task\n{task.prompt}\n\n"
        f"### Evaluator Feedback on Earlier Failed Attempts\n{feedback}{rej}\n"
        f"### Specialist Findings & Minority Evidence\n{brief.strip()}\n\n"
        "### Fresh Rethink Instructions\n"
        "Earlier localized patches failed. Set aside the previous flawed approach completely and solve the task "
        "from a genuinely different angle, paying special attention to any minority evidence, overlooked passage, "
        "or alternative algorithm/derivation.\n"
        f"{output_format_instruction(task, direct=False)}"
    )


def verify_rerank_prompt(
    task: Task,
    feedback: str,
    brief: str,
    cand_a: str,
    cand_b: str,
    rejected_answers: Sequence[str] | None = None,
) -> str:
    rej = ""
    if rejected_answers:
        uniq = list(dict.fromkeys(a for a in rejected_answers if a and len(a) < 120))[:5]
        if uniq:
            rej = f"\nPreviously ruled-out wrong answers (penalize any candidate that repeats these): {', '.join(repr(a) for a in uniq)}\n"
    return (
        "You are a strict gold-blind verifier comparing two candidate revised solutions (Candidate A vs Candidate B) "
        "against the original task, evaluator feedback, and the Verify checklist.\n"
        "Check every constraint, edge case, calculation step, or verbatim passage fact. "
        "Respond with a brief 2-line justification followed by a final line strictly formatted as `CHOICE: A` or `CHOICE: B`.\n\n"
        f"### Task\n{task.prompt}\n\n"
        f"### Evaluator Feedback\n{feedback}{rej}\n"
        f"### PolyBrief & Verify Checklist\n{brief.strip()}\n\n"
        f"### Candidate A (Localized Patch)\n{cand_a.strip()[:2400]}\n\n"
        f"### Candidate B (Alternative Rethink)\n{cand_b.strip()[:2400]}\n\n"
        "Verification:"
    )
