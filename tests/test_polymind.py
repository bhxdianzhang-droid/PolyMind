from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from polymind.config import ALL_METHODS, EngineConfig
from polymind.engine import PolyMindEngine
from polymind.memory import WidthMemory
from polymind.metrics import build_report, mcnemar_exact, plan_diversity
from polymind.prompts import parse_plan
from polymind.tasks import Task, evaluate_task, normalize_math, normalize_qa
from polymind.trainer import collect_weighted_calls


class MockBackend:
    def __init__(self):
        self.calls = 0
        self.stats = {"prompts": 0, "input_tokens": 0, "output_tokens": 0}

    def generate(self, role, prompts, max_tokens, temperature, seeds=None):
        out = []
        for p in prompts:
            self.calls += 1
            if role == "planner":
                resp = json.dumps({
                    "K": 3,
                    "L": 128,
                    "scopes": [
                        {"scope": "Boundary empty input check", "constraint": "List failing edge case."},
                        {"scope": "Arithmetic sign check", "constraint": "Recompute intermediate value."},
                        {"scope": "Return format & contract", "constraint": "Verify return type and final line."},
                    ],
                })
            elif role == "worker":
                resp = "Evidence: Found off-by-one mistake.\nSeverity: CRITICAL\nFix: Return 42 or exact sum."
            elif role == "reducer":
                resp = "Strategy: PATCH\nKeep: Input parsing.\nRevise: Fix computation to exact target.\nVerify: Re-check sample."
            elif role == "depth_rl":
                resp = "Root cause: arithmetic slip. Fix: output exact target."
            else:
                if "Review Brief" in p:
                    if "def add_two" in p:
                        resp = "```python\ndef add_two(a, b):\n    return a + b\n```"
                    elif "Capital of France" in p:
                        resp = "Answer: Paris"
                    else:
                        resp = "After checking carefully.\nAnswer: 42"
                else:
                    if "def add_two" in p:
                        resp = "```python\ndef add_two(a, b):\n    return a - b\n```"
                    elif "Capital of France" in p:
                        resp = "Answer: Lyon"
                    else:
                        resp = "Answer: 41"
            out.append({
                "role": role,
                "response": resp,
                "input_tokens": max(10, len(p) // 4),
                "output_tokens": max(5, len(resp) // 4),
                "latency_s": 0.01,
                "temperature": temperature,
            })
        return out


class TestPolyMindCore(unittest.TestCase):
    def test_math_and_qa_graders(self):
        self.assertEqual(normalize_math(r"\frac{3}{6}"), "1/2")
        self.assertEqual(normalize_math("50%"), "1/2")
        self.assertEqual(normalize_qa("Answer: Yes, both are from France."), "yes")
        self.assertEqual(normalize_qa("The answer is Albert Einstein."), "albert einstein")

        t_math = Task("m1", "gsm8k", "What is 6*7?", "42", {"split": "test"})
        self.assertTrue(evaluate_task(t_math, "Step 1: 6*7=42.\nAnswer: 42").passed)
        ev_fail = evaluate_task(t_math, "Answer: 41")
        self.assertFalse(ev_fail.passed)
        self.assertIn("41", ev_fail.feedback)
        self.assertNotIn("42", ev_fail.feedback)

        t_qa = Task("q1", "2wiki", "Passage: Paris is the capital of France.\nQuestion: Capital of France?", "Paris", {"split": "validation"})
        self.assertTrue(evaluate_task(t_qa, "Reasoning...\nAnswer: The answer is Paris.").passed)

    def test_code_sandbox_feedback(self):
        t_code = Task(
            "c1", "mbpp", "Write `add_two(a, b)`.", "",
            {"split": "test", "entry_point": "add_two", "tests": "assert add_two(2, 3) == 5\nassert add_two(-1, 1) == 0"},
        )
        ev_bad = evaluate_task(t_code, "```python\ndef add_two(a, b):\n    return a - b\n```")
        self.assertFalse(ev_bad.passed)
        self.assertEqual(ev_bad.error_type, "AssertionError")
        self.assertIn("AssertionError", ev_bad.feedback)

        ev_good = evaluate_task(t_code, "```python\ndef add_two(a, b):\n    return a + b\n```")
        self.assertTrue(ev_good.passed)

    def test_plan_parsing_and_diversity(self):
        cfg = EngineConfig()
        t = Task("m1", "gsm8k", "Q", "1", {"split": "test"})
        scopes, cap, fb = parse_plan('{"K":3,"L":200,"scopes":[{"scope":"Boundary cases","constraint":"Check 0"},{"scope":"Loop indexing","constraint":"Trace i"},{"scope":"Return type","constraint":"Check tuple"}]}', t, cfg)
        self.assertFalse(fb)
        self.assertEqual(len(scopes), 3)
        self.assertEqual(cap, 200)
        div = plan_diversity([a for a, _ in scopes])
        self.assertLess(div["mean_sim"], 0.2)
        self.assertEqual(div["near_duplicate"], 0.0)

        dup = plan_diversity(["check boundary inputs", "check boundary inputs and edge"])
        self.assertEqual(dup["near_duplicate"], 1.0)

    def test_width_memory_fit_and_roundtrip(self):
        mem = WidthMemory(seed=42)
        for i in range(12):
            mem.add(f"code bug assertion error list index {i}", ["boundary cases", "loop indexing", "return type"], 1.0 if i % 2 == 0 else 0.0, domain="code", error_type="AssertionError")
        mem.fit()
        self.assertTrue(mem.fitted)
        prior = mem.prior("code bug assertion error list index", domain="code", error_type="AssertionError")
        self.assertIn("Prior suggests K = 3", prior)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem.json"
            mem.save(p)
            mem2 = WidthMemory.load(p)
            self.assertEqual(mem2.prior("code bug assertion error list index", domain="code", error_type="AssertionError"), prior)

    def test_role_balanced_weighting_and_branch_mask(self):
        def make_rollout(k, reward, fallback=False, empty_first=False):
            calls = [{"role": "planner", "cycle": 1, "response": "p"}]
            for j in range(k):
                calls.append({"role": "worker", "cycle": 1, "response": "" if (empty_first and j == 0) else f"w{j}"})
            calls.append({"role": "reducer", "cycle": 1, "response": "r"})
            return {"reward": reward, "calls": calls, "plans": [{"K": k, "fallback": fallback, "mean_sim": 0.2}]}

        grp = [make_rollout(2, 1.0, fallback=True, empty_first=True), make_rollout(6, 0.0)]
        items, masked = collect_weighted_calls(grp, role_balanced=True, branch_validity_mask=True)
        self.assertEqual(masked["fallback_plan"], 1)
        self.assertEqual(masked["empty_worker"], 1)
        neg = [(c["role"], w) for c, adv, w in items if adv < 0]
        w_plan = sum(w for r, w in neg if r == "planner")
        w_work = sum(w for r, w in neg if r == "worker")
        w_red = sum(w for r, w in neg if r == "reducer")
        self.assertAlmostEqual(w_plan, w_work, places=6)
        self.assertAlmostEqual(w_plan, w_red, places=6)

    def test_all_engine_methods_end_to_end(self):
        tasks = [
            Task("c1", "mbpp", "def add_two(a, b):", "", {"split": "test", "entry_point": "add_two", "tests": "assert add_two(2, 3) == 5"}),
            Task("m1", "gsm8k", "What is 6*7?", "42", {"split": "test"}),
            Task("q1", "hotpotqa", "Capital of France?", "Paris", {"split": "validation"}),
        ]
        backend = MockBackend()
        cfg = EngineConfig(width=3, max_width=4, cycles=2, sc_samples=3, refine_cycles=2, reflexion_cycles=2, retroformer_cycles=2, dot_cycles=2, parammem_cycles=2)
        engine = PolyMindEngine(backend, cfg)
        shared = engine.initial_attempts(tasks, cot=False)
        for method in ALL_METHODS:
            res = engine.run(tasks, method, shared_initial=shared)
            self.assertEqual(len(res), 3, f"Method {method} returned wrong count")
            if method in ("polymind_prompt", "polymind_t2", "polymind_t3", "polymind"):
                self.assertTrue(all(s["passed"] for s in res), f"{method} should rescue all 3 mock tasks")

    def test_mcnemar_and_report(self):
        self.assertLess(mcnemar_exact(12, 1), 0.01)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "predictions.jsonl"
            rows = [
                {"model": "M", "method": "vanilla", "dataset": "gsm8k", "id": "1", "seed": 42, "score": 0, "input_tokens": 100, "output_tokens": 50, "plans": []},
                {"model": "M", "method": "polymind", "dataset": "gsm8k", "id": "1", "seed": 42, "score": 1, "input_tokens": 400, "output_tokens": 200, "plans": [{"scopes": ["a", "b"]}]},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            summary = build_report([p], Path(td) / "out")
            self.assertIn("M", summary)


if __name__ == "__main__":
    unittest.main()
