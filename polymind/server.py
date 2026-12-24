from __future__ import annotations

import argparse
from pathlib import Path

from .backends import DeepSeekFlashBackend, VLLMBackend
from .config import EngineConfig
from .engine import PolyMindEngine
from .memory import WidthMemory
from .tasks import Task


def create_app(engine: PolyMindEngine, default_method: str = "polymind"):
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="PolyMind Reflective Reasoning Server", version="1.0.0")

    class SolveRequest(BaseModel):
        prompt: str
        domain: str = "math"
        method: str = default_method
        tests: str = ""
        entry_point: str = ""
        expected_answer: str = ""
        width: int = 4
        cycles: int = 2

    @app.get("/health")
    def health():
        return {"status": "ok", "default_method": default_method, "backend_stats": engine.roles.stats}

    @app.post("/v1/solve")
    def solve(req: SolveRequest):
        ds = {"code": "mbpp", "math": "gsm8k", "qa": "hotpotqa"}.get(req.domain, "gsm8k")
        meta = {"split": "test", "tests": req.tests, "entry_point": req.entry_point}
        task = Task(id="api-req", dataset=ds, prompt=req.prompt, answer=req.expected_answer, meta=meta)
        engine.cfg.width = req.width
        engine.cfg.cycles = req.cycles
        state = engine.run([task], req.method)[0]
        return {
            "method": req.method,
            "answer": state["answer"],
            "passed": state["passed"] if (req.tests or req.expected_answer) else None,
            "cycles": state["cycle"],
            "plans": state["plans"],
            "last_brief": state.get("last_brief", ""),
            "wall_s": round(state["wall_s"], 3),
        }

    return app


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Start PolyMind HTTP reasoning service")
    p.add_argument("--backend", choices=["deepseek-flash", "vllm"], default="deepseek-flash")
    p.add_argument("--model", type=str, default="deepseek-flash")
    p.add_argument("--adapters", type=Path, default=None)
    p.add_argument("--memory", type=Path, default=None)
    p.add_argument("--method", type=str, default="polymind")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args(argv)

    cfg = EngineConfig()
    if args.backend == "deepseek-flash":
        backend = DeepSeekFlashBackend(model=args.model)
    else:
        backend = VLLMBackend(args.model, adapter_dir=args.adapters)
    mem = WidthMemory.load(args.memory) if args.memory and args.memory.is_file() else None
    engine = PolyMindEngine(backend, cfg, width_memory=mem)

    import uvicorn

    app = create_app(engine, default_method=args.method)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
