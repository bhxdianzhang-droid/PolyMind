from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock

from .backends import VLLMBackend


def serve_rollout_worker(model_path: str, host: str, port: int, *, max_length: int = 4096, gpu_mem: float = 0.85, seed: int = 42, enforce_eager: bool = True) -> None:
    backend = VLLMBackend(
        model_path,
        seed=seed,
        max_length=max_length,
        enable_lora=True,
        max_lora_rank=64,
        gpu_memory_utilization=gpu_mem,
        enforce_eager=enforce_eager,
        max_num_seqs=128,
    )
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "adapters": list(backend.adapters.keys()), "stats": backend.stats})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/reload":
                with lock:
                    backend.load_adapters(Path(body["adapter_dir"]), version_tag=str(body.get("version_tag", "v")))
                self._send(200, {"ok": True, "adapters": list(backend.adapters.keys())})
            elif self.path == "/generate":
                with lock:
                    calls = backend.generate(
                        body["role"],
                        body["prompts"],
                        int(body["max_tokens"]),
                        float(body["temperature"]),
                        seeds=body.get("seeds"),
                    )
                self._send(200, {"calls": calls})
            else:
                self._send(404, {"error": "not found"})

    print(f"[rollout_worker] Listening on http://{host}:{port} | model={model_path}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Run dedicated vLLM Multi-LoRA Rollout Worker")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18451)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    serve_rollout_worker(args.model, args.host, args.port, max_length=args.max_length, gpu_mem=args.gpu_mem, seed=args.seed)


if __name__ == "__main__":
    main()
