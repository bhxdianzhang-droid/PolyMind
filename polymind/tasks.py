from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import random
import re
import resource
import string
import subprocess
import sys
import tempfile
import textwrap
from typing import Iterable

CODE_DATASETS = {"humaneval", "mbpp"}
MATH_DATASETS = {"gsm8k", "math"}
QA_DATASETS = {"hotpotqa", "2wiki"}

HF_SOURCES = {
    "gsm8k": ("openai/gsm8k", "main"),
    "math": ("SevenAIGmbH/MATH-lighteval", "default"),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor"),
    "2wiki": ("framolfese/2WikiMultihopQA", "default"),
    "mbpp": ("google-research-datasets/mbpp", "full"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval"),
}


@dataclass
class Task:
    id: str
    dataset: str
    prompt: str
    answer: str
    meta: dict = field(default_factory=dict)

    @property
    def family(self) -> str:
        ds = canonical(self.dataset)
        if ds in CODE_DATASETS:
            return "code"
        if ds in QA_DATASETS:
            return "qa"
        return "math"

    @property
    def task_hash(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()


@dataclass
class EvalResult:
    passed: bool
    reward: float
    feedback: str
    error_type: str
    extracted: str
    f1: float = 0.0


def canonical(name: str) -> str:
    key = re.sub(r"[-_\s]", "", name.lower())
    aliases = {
        "2wikimultihopqa": "2wiki",
        "2wikiqa": "2wiki",
        "hotpot": "hotpotqa",
        "openaihumaneval": "humaneval",
    }
    key = aliases.get(key, key)
    if key not in HF_SOURCES:
        raise ValueError(f"Unknown dataset {name!r}. Valid: {list(HF_SOURCES)}")
    return key


def _last_boxed(text: str) -> str:
    for match in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))):
        depth = 1
        for i in range(match.end(), len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[match.end():i].strip()
    return ""


def _strip_think(text: str) -> str:
    return text.split("</think>")[-1].strip()


def _extract_final_span(text: str) -> str:
    text = _strip_think(text)
    if not text:
        return ""
    tags = re.findall(r"<(?:answer|final)>(.*?)</(?:answer|final)>", text, re.S | re.I)
    if tags:
        text = tags[-1].strip()
    marked = re.split(
        r"(?im)(?:^|\n)\s*(?:\*{0,2}(?:final\s+answer|answer)\*{0,2}\s*(?::|：|is\b)|####)\s*",
        text,
    )
    if len(marked) > 1:
        tail = marked[-1].strip()
        first_line = next((ln.strip() for ln in tail.splitlines() if ln.strip()), "")
        boxed = _last_boxed(tail)
        return boxed or first_line.strip("*` ").strip()
    boxed = _last_boxed(text)
    if boxed:
        return boxed
    inline = re.findall(r"(?i)\b(?:final\s+answer|answer)\s*(?::|：)\s*([^\n]+)", text)
    if inline:
        return inline[-1].strip().strip("*` ").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip("*` ").strip() if lines else ""


def _clean_qa_span(span: str) -> str:
    s = span.strip().strip("*`\"' ")
    s = re.sub(
        r"(?i)^(?:the\s+(?:final\s+)?answer\s+is|it\s+is|they\s+are|answer\s*:)\s+",
        "",
        s,
    ).strip()
    m_yn = re.match(r"(?i)^(yes|no)\b(?:[.,;:!]\s.*)?$", s)
    if m_yn:
        return m_yn.group(1).lower()
    s = s.rstrip(".! ")
    return s


def normalize_qa(text: str) -> str:
    s = _clean_qa_span(text).lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(?:a|an|the)\b", " ", s).split())


def qa_f1(prediction: str, gold: str) -> float:
    p, g = normalize_qa(prediction), normalize_qa(gold)
    if not p or not g:
        return 0.0
    if p == g:
        return 1.0
    if {p, g} & {"yes", "no", "noanswer"}:
        return 0.0
    a, b = p.split(), g.split()
    common = sum((Counter(a) & Counter(b)).values())
    return 2.0 * common / (len(a) + len(b))


def normalize_math(text: str) -> str:
    s = text.strip().strip("*$` ").rstrip(".").strip("$ ")
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\$", "")
    s = re.sub(r"\\[td]frac", r"\\frac", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:,|!|;|quad|qquad|spaces| )|\s+", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:,|\.|$))", "", s)
    s = re.sub(r"^[a-zA-Z]=", "", s)
    s = re.sub(r"^([+-]?)\\frac\{([+-]?\d+)\}\{(\d+)\}$", r"\1\2/\3", s)
    s = re.sub(r"^([+-]?)\\frac(\d)(\d)$", r"\1\2/\3", s)
    s = s.replace(r"\%", "%").replace(r"\circ", "")
    m_unit = re.fullmatch(r"([+-]?(?:\d+/\d+|\d*\.?\d+)%?)(?:[a-zA-Z]+)", s)
    if m_unit:
        s = m_unit.group(1)
    if re.fullmatch(r"[+-]?(?:\d+/\d+|\d*\.?\d+)%?", s) and len(s) < 128:
        try:
            val = Fraction(s.rstrip("%"))
            if s.endswith("%"):
                val = val / 100
            return str(val)
        except (ZeroDivisionError, ValueError):
            pass
    return s


def _sympy_equal(pred: str, gold: str) -> bool:
    if not pred or not gold or len(pred) > 160 or len(gold) > 160:
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:
        return False

    trans = standard_transformations + (implicit_multiplication_application, convert_xor)

    def _latex_to_sympy_str(s: str) -> str:
        s = s.strip().strip("$").replace(r"\left", "").replace(r"\right", "")
        s = s.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
        s = re.sub(r"\\[td]?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        s = s.replace(r"\pi", "pi").replace(r"\cdot", "*").replace(r"\times", "*")
        s = s.replace("{", "(").replace("}", ")")
        return s

    def _parse(expr: str):
        cleaned = _latex_to_sympy_str(expr)
        try:
            return parse_expr(cleaned, transformations=trans)
        except Exception:
            try:
                return sympy.sympify(cleaned)
            except Exception:
                return None

    a, b = _parse(pred), _parse(gold)
    if a is None or b is None:
        return False
    try:
        if sympy.simplify(a - b) == 0:
            return True
        if a.is_number and b.is_number:
            return abs(complex(a.evalf()) - complex(b.evalf())) < 1e-6
    except Exception:
        return False
    return False


_CODE_FENCE = re.compile(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)


def extract_code(response: str, entry_point: str = "") -> str:
    text = _strip_think(response)
    blocks = _CODE_FENCE.findall(text)
    if blocks:
        if entry_point:
            pattern = re.compile(rf"(?m)^(?:async\s+)?def\s+{re.escape(entry_point)}\s*\(")
            matching = [b for b in blocks if pattern.search(b)]
            if matching:
                return matching[-1].strip("\n")
        return blocks[-1].strip("\n")
    open_fence = re.search(r"```(?:python3?|py)?[ \t]*\r?\n(.*)", text, re.S | re.I)
    if open_fence:
        return open_fence.group(1).strip("\n")
    return text.strip("\n")


def extract_answer(task: Task, response: str) -> str:
    ds = canonical(task.dataset)
    if ds in CODE_DATASETS:
        return extract_code(response, task.meta.get("entry_point", ""))
    span = _extract_final_span(response)
    if ds in QA_DATASETS:
        return normalize_qa(span)
    if ds == "gsm8k":
        m = re.fullmatch(r"[\s*$]*([+−-]?[\d,]+(?:\.\d+)?(?:/\d+)?)[ .*$]*(?:[a-zA-Z%]+)?", span)
        if m:
            span = m.group(1)
        else:
            nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?(?:/\d+)?", span)
            if nums:
                span = nums[-1]
    return normalize_math(span)


_HARNESS = r'''
import json, resource, signal, sys, traceback

def _limit():
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
    except Exception:
        pass

def _timeout(signum, frame):
    raise TimeoutError("Execution exceeded 4s time limit")

def main():
    _limit()
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(4)
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    tests = payload["tests"]
    ns = {"__name__": "candidate"}
    try:
        compile(code, "<solution>", "exec")
    except SyntaxError as e:
        print(json.dumps({"passed": False, "error_type": "SyntaxError",
                          "feedback": f"SyntaxError at line {e.lineno}: {e.msg}"}))
        return
    try:
        exec(code, ns)
    except Exception as e:
        tb = traceback.format_exc(limit=2).splitlines()[-1]
        print(json.dumps({"passed": False, "error_type": type(e).__name__,
                          "feedback": f"Error loading function: {tb[:260]}"}))
        return
    # Run tests line-by-line when MBPP assertions are separated, or whole block for HumanEval check()
    try:
        exec(tests, ns)
        print(json.dumps({"passed": True, "error_type": "none", "feedback": "All unit tests passed."}))
    except AssertionError as e:
        tb_lines = traceback.format_exc().splitlines()
        # Extract the exact failing assert statement when possible (without revealing hidden code)
        detail = str(e).strip()
        failing_line = ""
        for ln in reversed(tb_lines):
            s = ln.strip()
            if s.startswith("assert ") or "candidate(" in s:
                failing_line = s
                break
        msg = f"AssertionError: {detail}" if detail else "AssertionError: unit test failed."
        if failing_line and len(failing_line) < 200:
            msg = f"AssertionError on test `{failing_line}`" + (f" ({detail})" if detail else "")
        print(json.dumps({"passed": False, "error_type": "AssertionError", "feedback": msg[:300]}))
    except TimeoutError as e:
        print(json.dumps({"passed": False, "error_type": "TimeoutError", "feedback": str(e)}))
    except Exception as e:
        tb = traceback.format_exc(limit=3).splitlines()[-1]
        print(json.dumps({"passed": False, "error_type": type(e).__name__,
                          "feedback": f"Runtime {type(e).__name__}: {tb[:260]}"}))

if __name__ == "__main__":
    main()
'''


def _eval_code(task: Task, code: str) -> EvalResult:
    if not code.strip():
        return EvalResult(False, 0.0, "Empty code output: no Python implementation found.", "EmptyOutput", "")
    entry = task.meta.get("entry_point", "")
    starter = task.meta.get("starter", "")
    full_code = code
    if starter and entry and not re.search(rf"\bdef\s+{re.escape(entry)}\s*\(", full_code):
        full_code = starter + "\n" + textwrap.indent(textwrap.dedent(full_code), "    ")
    tests = task.meta.get("tests", "")
    if not tests.strip():
        raise ValueError(f"Code task {task.id} missing unit tests")

    payload = json.dumps({"code": full_code, "tests": tests})
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0"}
    with tempfile.TemporaryDirectory(prefix="pm_sandbox_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                cwd=tmpdir,
                env=env,
                timeout=6,
            )
        except subprocess.TimeoutExpired:
            return EvalResult(False, 0.0, "TimeoutError: execution exceeded 6s wall limit.", "TimeoutError", code)
    stdout = (proc.stdout or "").strip().splitlines()
    if stdout:
        try:
            res = json.loads(stdout[-1])
            passed = bool(res.get("passed", False))
            return EvalResult(
                passed=passed,
                reward=1.0 if passed else 0.0,
                feedback=str(res.get("feedback", "")),
                error_type=str(res.get("error_type", "unknown")),
                extracted=code,
            )
        except json.JSONDecodeError:
            pass
    err = (proc.stderr or "").strip().splitlines()
    msg = err[-1][:240] if err else f"Sandbox exited with code {proc.returncode}"
    return EvalResult(False, 0.0, f"Execution failed: {msg}", "RuntimeError", code)


def evaluate_task(task: Task, response: str) -> EvalResult:
    ds = canonical(task.dataset)
    if ds in CODE_DATASETS:
        code = extract_code(response, task.meta.get("entry_point", ""))
        return _eval_code(task, code)

    raw_span = _extract_final_span(response)
    if ds in QA_DATASETS:
        pred = normalize_qa(raw_span)
        gold = normalize_qa(task.answer)
        passed = bool(pred and gold) and pred == gold
        f1 = qa_f1(raw_span, task.answer)
        if passed:
            fb = "Answer verified."
            err = "none"
        elif not pred:
            fb = "Verifier: no final answer extracted. End with `Answer: <short entity, date, or yes/no>`."
            err = "FormatError"
        elif len(pred.split()) > 8:
            fb = (
                f"Verifier: extracted answer '{raw_span[:80]}' did not pass verification and appears verbose. "
                "Re-verify every hop in the supplied passages and output only a minimal exact entity, date, or yes/no."
            )
            err = "VerboseAnswer"
        else:
            fb = (
                f"Verifier: extracted answer '{raw_span[:80]}' did not pass verification. "
                "Re-check entity linking, multi-hop bridge facts, and exact answer phrasing against the passages."
            )
            err = "WrongAnswer"
        return EvalResult(passed, 1.0 if passed else 0.0, fb, err, pred, f1=f1)

    pred = extract_answer(task, response)
    gold_raw = task.answer.split("####")[-1].strip() if ds == "gsm8k" else task.answer.strip()
    gold = normalize_math(_last_boxed(gold_raw) or gold_raw)
    passed = bool(pred and gold) and (pred == gold or (ds == "math" and _sympy_equal(pred, gold)))
    if passed:
        fb = "Answer verified."
        err = "none"
    elif not pred:
        fb = "Verifier: no final numeric/symbolic answer extracted. End with `Answer: <exact value>`."
        err = "FormatError"
    else:
        fb = (
            f"Verifier: the final answer '{raw_span[:80]}' is incorrect. "
            "Re-check problem constraints, algebra/arithmetic steps, sign/domain conditions, and simplification."
        )
        err = "WrongAnswer"
    return EvalResult(passed, 1.0 if passed else 0.0, fb, err, pred)


def evaluate_batch(tasks: Iterable[Task], responses: Iterable[str], max_workers: int = 16) -> list[EvalResult]:
    pairs = list(zip(tasks, responses))
    if not pairs:
        return []
    if any(t.family == "code" for t, _ in pairs) and len(pairs) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(pairs))) as pool:
            return list(pool.map(lambda pr: evaluate_task(pr[0], pr[1]), pairs))
    return [evaluate_task(t, r) for t, r in pairs]


def _enrich_mbpp_prompt(prompt: str, tests: str) -> str:
    if "assert " in prompt or "Example" in prompt:
        return prompt
    first_assert = next((ln.strip() for ln in tests.splitlines() if ln.strip().startswith("assert ")), "")
    if not first_assert:
        return prompt
    return f"{prompt.rstrip()}\nExample test case:\n{first_assert}"


def _format_qa_context(ctx) -> str:
    if isinstance(ctx, str):
        return ctx
    if isinstance(ctx, dict):
        ctx = zip(ctx["title"], ctx["sentences"])
    lines = []
    for item in ctx:
        title, sents = (item["title"], item["sentences"]) if isinstance(item, dict) else item
        body = sents if isinstance(sents, str) else " ".join(sents)
        lines.append(f"[{title}] {body}")
    return "\n".join(lines)


def _mbpp_entry_point(row: dict) -> str:
    if row.get("entry_point"):
        return row["entry_point"]
    tests = "\n".join(row.get("test_list") or [])
    calls = re.findall(r"\b([A-Za-z_]\w*)\s*\(", tests)
    if row.get("code"):
        defined = set(re.findall(r"(?m)^def\s+(\w+)\s*\(", row["code"]))
        calls = [c for c in calls if c in defined] or calls
    if not calls:
        raise ValueError("Cannot infer MBPP entry_point")
    return calls[0]


def _normalize_row(ds: str, row: dict, split: str) -> Task:
    if "prompt" in row and "meta" in row and "dataset" in row:
        meta = dict(row["meta"])
        meta.setdefault("split", split)
        prompt = row["prompt"]
        if ds == "mbpp" and meta.get("tests"):
            prompt = _enrich_mbpp_prompt(prompt, meta["tests"])
        return Task(
            id=str(row["id"]),
            dataset=ds,
            prompt=prompt,
            answer=str(row.get("answer") or ""),
            meta=meta,
        )

    meta = {"split": split}
    answer = str(row.get("answer") or "").strip()
    if ds == "humaneval":
        entry = row["entry_point"]
        starter = row["prompt"]
        meta.update(entry_point=entry, starter=starter, tests=row["test"] + f"\ncheck({entry})")
        prompt = "Complete the following Python function cleanly (including imports and signature):\n" + starter
        answer = ""
    elif ds == "mbpp":
        entry = _mbpp_entry_point(row)
        tests = "\n".join([row.get("test_setup_code") or "", *(row.get("test_list") or [])]).strip()
        meta.update(entry_point=entry, tests=tests)
        base_prompt = f"Write a Python function named `{entry}`.\n" + (row.get("text") or row.get("prompt") or "")
        prompt = _enrich_mbpp_prompt(base_prompt, tests)
        answer = ""
    elif ds in QA_DATASETS:
        prompt = _format_qa_context(row.get("context") or []) + "\n\nQuestion: " + row["question"]
        meta["question"] = row["question"]
    elif ds == "gsm8k":
        prompt = row.get("question") or row.get("prompt")
        answer = answer.split("####")[-1].strip()
    elif ds == "math":
        prompt = row.get("problem") or row.get("question") or row.get("prompt")
        if not answer:
            sol = row.get("solution") or ""
            answer = _last_boxed(sol)
    else:
        raise ValueError(ds)

    uid = next((str(row[k]) for k in ("id", "_id", "task_id") if row.get(k) is not None), None)
    uid = uid or hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    return Task(id=uid, dataset=ds, prompt=prompt, answer=answer, meta=meta)


def resolve_dataset_file(data_dirs: list[Path], dataset: str, split: str) -> Path | None:
    ds = canonical(dataset)
    candidates = [f"{ds}.{split}.jsonl"]
    if ds in QA_DATASETS and split == "test":
        candidates.append(f"{ds}.validation.jsonl")
    for root in data_dirs:
        for sub in (root, root / f"data-{ds}", root.parent / f"data-{ds}"):
            for name in candidates:
                p = sub / name
                if p.is_file():
                    return p
    return None


def load_tasks(
    dataset: str,
    split: str = "test",
    limit: int | None = None,
    seed: int = 42,
    data_dirs: list[Path] | None = None,
) -> list[Task]:
    ds = canonical(dataset)
    if data_dirs:
        path = resolve_dataset_file(data_dirs, ds, split)
        if path is not None:
            with path.open("r", encoding="utf-8-sig") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            tasks = [_normalize_row(ds, r, split) for r in rows]
            return tasks[:limit] if limit else tasks

    from datasets import load_dataset

    hf_split = "validation" if (ds in QA_DATASETS and split == "test") else split
    rows = load_dataset(*HF_SOURCES[ds], split=hf_split)
    idxs = list(range(len(rows)))
    random.Random(seed).shuffle(idxs)
    chosen = idxs[:limit] if limit else idxs
    return [_normalize_row(ds, dict(rows[i]), hf_split) for i in chosen]


def assert_disjoint(train_tasks: list[Task], test_tasks: list[Task]) -> None:
    seen = {(canonical(t.dataset), t.id) for t in train_tasks}
    seen_q = {" ".join((t.meta.get("question") or t.prompt).casefold().split()) for t in train_tasks}
    for t in test_tasks:
        q = " ".join((t.meta.get("question") or t.prompt).casefold().split())
        if (canonical(t.dataset), t.id) in seen or q in seen_q:
            raise ValueError(f"Train/test contamination detected: {t.dataset}/{t.id}")
