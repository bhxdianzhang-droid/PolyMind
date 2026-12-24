from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import sqlite3
import ssl
from threading import Lock
import time
from typing import Any
from urllib.parse import urlsplit

from .config import ROLES

VALID_ROLES = (*ROLES, "actor", "depth_rl")


class _SQLiteCache:

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT payload FROM responses WHERE cache_key = ?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def put(self, key: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (cache_key, payload) VALUES (?, ?)",
                (key, json.dumps(payload, ensure_ascii=False)),
            )
            self._conn.commit()


def _tls_context() -> ssl.SSLContext:
    for ca in (
        os.environ.get("SSL_CERT_FILE", ""),
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
    ):
        if ca and Path(ca).is_file():
            return ssl.create_default_context(cafile=ca)
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


class DeepSeekFlashBackend:

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_workers: int = 20,
        max_calls: int = 50000,
        thinking: bool = False,
        cache_path: str | Path | None = "cache/deepseek_flash_cache.sqlite",
        timeout: int = 120,
    ):
        self.model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/chat/completions")
        self._url = urlsplit(self.base_url)
        key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY environment variable is required for DeepSeekFlashBackend")
        self._key = key
        self.max_workers = max_workers
        self.max_calls = max_calls
        self.thinking = thinking
        self._timeout = timeout
        self.timeout = timeout
        self._ssl_ctx = _tls_context()
        self._cache = _SQLiteCache(cache_path) if cache_path else None
        self._lock = Lock()
        self.calls = 0
        self.stats = {
            "prompts": 0,
            "api_calls": 0,
            "cache_hits": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "wall_time_s": 0.0,
        }

    def _cache_key(self, prompt: str, max_tokens: int, temperature: float, seed: int) -> str:
        raw = json.dumps(
            [self.model, self.thinking, max_tokens, round(temperature, 4), seed if temperature > 0 else 0, prompt],
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _post_once(self, prompt: str, max_tokens: int, temperature: float) -> tuple[int, float, dict[str, Any] | None]:
        body_dict: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if not self.thinking:
            body_dict["thinking"] = {"type": "disabled"}
        body = json.dumps(body_dict).encode("utf-8")
        t0 = time.monotonic()
        conn = (
            http.client.HTTPSConnection(
                self._url.hostname, self._url.port or 443, timeout=self.timeout, context=self._ssl_ctx
            )
            if self._url.scheme == "https"
            else http.client.HTTPConnection(self._url.hostname, self._url.port or 80, timeout=self.timeout)
        )
        try:
            conn.request(
                "POST",
                self._url.path or "/chat/completions",
                body=body,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            raw_bytes = resp.read()
            status = int(resp.status)
            elapsed = time.monotonic() - t0
            if status != 200:
                retry_after = resp.getheader("Retry-After", "")
                delay = int(retry_after) if retry_after.isdigit() else 0
                return status, float(min(delay, 30)), None
            data = json.loads(raw_bytes.decode("utf-8"))
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage") or {}
            return status, elapsed, {
                "response": text,
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "api_model": str(data.get("model", self.model)),
                "latency_s": round(elapsed, 4),
                "temperature": temperature,
            }
        finally:
            conn.close()

    def _call_one(self, role: str, prompt: str, max_tokens: int, temperature: float, seed: int) -> dict[str, Any]:
        ck = self._cache_key(prompt, max_tokens, temperature, seed)
        if self._cache is not None:
            hit = self._cache.get(ck)
            if hit is not None:
                with self._lock:
                    self.stats["prompts"] += 1
                    self.stats["cache_hits"] += 1
                    self.stats["input_tokens"] += hit["input_tokens"]
                    self.stats["output_tokens"] += hit["output_tokens"]
                return {"role": role, **hit, "cached": True}

        last_err = None
        for attempt in range(5):
            with self._lock:
                if self.calls >= self.max_calls:
                    raise RuntimeError(f"DeepSeek API request budget exhausted ({self.max_calls})")
                self.calls += 1
            try:
                status, meta_t, result = self._post_once(prompt, max_tokens, temperature)
                if result is not None:
                    if self._cache is not None:
                        self._cache.put(ck, result)
                    with self._lock:
                        self.stats["prompts"] += 1
                        self.stats["api_calls"] += 1
                        self.stats["input_tokens"] += result["input_tokens"]
                        self.stats["output_tokens"] += result["output_tokens"]
                        self.stats["wall_time_s"] += result["latency_s"]
                    return {"role": role, **result, "cached": False}
                if status not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"DeepSeek API returned HTTP {status}")
                wait = max(meta_t, (1.5 ** attempt) + random.uniform(0.1, 0.6))
                time.sleep(min(wait, 25.0))
            except Exception as exc:
                last_err = exc
                if attempt == 4:
                    raise RuntimeError(f"DeepSeek API failed after retries: {exc}") from exc
                time.sleep(min(2.0 ** attempt + random.uniform(0.1, 0.5), 20.0))
        raise RuntimeError(f"DeepSeek API failed: {last_err}")

    def generate(
        self,
        role: str,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        seeds: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role: {role}")
        if not prompts:
            return []
        seed_list = seeds if seeds is not None else [i for i in range(len(prompts))]
        t0 = time.monotonic()
        if len(prompts) == 1:
            out = [self._call_one(role, prompts[0], max_tokens, temperature, seed_list[0])]
        else:
            workers = min(self.max_workers, len(prompts))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(self._call_one, role, p, max_tokens, temperature, s)
                    for p, s in zip(prompts, seed_list)
                ]
                out = [f.result() for f in futs]
        batch_s = time.monotonic() - t0
        for item in out:
            item["batch_latency_s"] = round(batch_s, 4)
        return out


def _stop_token_ids(tokenizer, gen_config=None) -> list[int]:
    ids: list[int] = []
    if gen_config is not None:
        eos = getattr(gen_config, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            ids.extend(int(x) for x in eos if x is not None)
        elif eos is not None:
            ids.append(int(eos))
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    vocab = tokenizer.get_added_vocab()
    for tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>"):
        if tok in vocab:
            ids.append(int(vocab[tok]))
    return list(dict.fromkeys(ids))


class VLLMBackend:

    def __init__(
        self,
        model_path: str | Path,
        *,
        seed: int = 42,
        max_length: int = 8192,
        adapter_dir: str | Path | None = None,
        enable_lora: bool = False,
        max_lora_rank: int = 64,
        gpu_memory_utilization: float = 0.85,
        enforce_eager: bool = False,
        max_num_seqs: int = 128,
    ):
        from transformers import AutoTokenizer, GenerationConfig
        from vllm import LLM

        self.model_path = str(model_path)
        self.seed = seed
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        try:
            gen_cfg = GenerationConfig.from_pretrained(self.model_path)
        except OSError:
            gen_cfg = None
        self.stop_ids = _stop_token_ids(self.tokenizer, gen_cfg)
        self.request_count = 0
        self.adapters: dict[str, Any] = {}
        self._lora_uid = 1
        self.stats = {
            "prompts": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "truncated_prompts": 0,
            "wall_time_s": 0.0,
        }

        use_lora = bool(enable_lora or adapter_dir)
        extra: dict[str, Any] = {}
        if use_lora:
            extra = {
                "enable_lora": True,
                "max_loras": 4,
                "max_cpu_loras": 8,
                "max_lora_rank": max_lora_rank,
            }
        self.llm = LLM(
            model=self.model_path,
            seed=seed,
            max_model_len=max_length,
            tensor_parallel_size=1,
            generation_config="vllm",
            gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs,
            enforce_eager=enforce_eager,
            **extra,
        )
        if adapter_dir:
            self.load_adapters(adapter_dir)

    def load_adapters(self, adapter_dir: str | Path, version_tag: str = "v0") -> None:
        from vllm.lora.request import LoRARequest

        root = Path(adapter_dir).resolve()
        loaded: dict[str, Any] = {}
        for role in (*ROLES, "depth_rl"):
            sub = root / role
            if (sub / "adapter_config.json").is_file():
                uid = self._lora_uid
                self._lora_uid += 1
                loaded[role] = LoRARequest(f"{role}_{version_tag}_{uid}", uid, str(sub))
        self.adapters = loaded

    def _encode_prompt(self, text: str, max_tokens: int) -> tuple[list[int], int]:
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            date_string="26 Jul 2024",
        )
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        room = self.max_length - max_tokens
        trunc = max(0, len(ids) - room)
        if trunc > 0:
            head_len = min(room // 3, 512)
            tail_len = room - head_len
            ids = ids[:head_len] + ids[-tail_len:]
        return ids, trunc

    def generate(
        self,
        role: str,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        seeds: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        from vllm import SamplingParams

        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role: {role}")
        if not prompts:
            return []
        encoded = [self._encode_prompt(p, max_tokens) for p in prompts]
        inputs = [ids for ids, _ in encoded]
        truncs = [tr for _, tr in encoded]
        seed_list = seeds if seeds is not None else [self.seed + self.request_count + i for i in range(len(inputs))]

        params = [
            SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=-1,
                top_p=1.0,
                stop_token_ids=self.stop_ids,
                detokenize=False,
                seed=int(s),
            )
            for s in seed_list
        ]
        lora_req = None if role == "actor" else self.adapters.get(role)
        t0 = time.monotonic()
        outputs = self.llm.generate(
            [{"prompt_token_ids": ids} for ids in inputs],
            sampling_params=params,
            use_tqdm=False,
            lora_request=lora_req,
        )
        elapsed = time.monotonic() - t0
        self.request_count += len(inputs)

        calls: list[dict[str, Any]] = []
        per_item_lat = elapsed / max(1, len(inputs))
        for prompt_ids, out, tr in zip(inputs, outputs, truncs):
            raw_toks = list(out.outputs[0].token_ids)
            end = next((i + 1 for i, tid in enumerate(raw_toks) if tid in self.stop_ids), len(raw_toks))
            toks = raw_toks[:end] if raw_toks else [self.stop_ids[0]]
            text = self.tokenizer.decode(toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            calls.append(
                {
                    "role": role,
                    "prompt_ids": prompt_ids,
                    "response_ids": toks,
                    "response": text,
                    "input_tokens": len(prompt_ids),
                    "output_tokens": len(toks),
                    "temperature": temperature,
                    "latency_s": round(per_item_lat, 4),
                    "batch_latency_s": round(elapsed, 4),
                }
            )
            self.stats["prompts"] += 1
            self.stats["input_tokens"] += len(prompt_ids)
            self.stats["output_tokens"] += len(toks)
            self.stats["truncated_prompts"] += int(tr > 0)
        self.stats["wall_time_s"] += elapsed
        return calls


class HFPolicyBackend:

    def __init__(self, learner, batch_size: int = 16, seed: int = 42):
        self.learner = learner
        self.batch_size = batch_size
        self.seed = seed
        self.tokenizer = learner.tokenizer
        self.max_length = learner.max_length
        self.stop_ids = _stop_token_ids(self.tokenizer, learner.model.generation_config)
        self.request_count = 0
        self.stats = {"prompts": 0, "input_tokens": 0, "output_tokens": 0, "wall_time_s": 0.0}

    def generate(
        self,
        role: str,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        seeds: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        import torch
        from transformers import GenerationConfig

        if not prompts:
            return []
        room = self.max_length - max_tokens
        inputs = []
        for p in prompts:
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                date_string="26 Jul 2024",
            )
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            if len(ids) > room:
                head = min(room // 3, 512)
                ids = ids[:head] + ids[-(room - head):]
            inputs.append(ids)

        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.stop_ids[0]
        opts: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "pad_token_id": pad,
            "eos_token_id": self.stop_ids,
            "do_sample": temperature > 0,
            "num_beams": 1,
            "use_cache": True,
            "repetition_penalty": 1.0,
        }
        if temperature > 0:
            opts.update(temperature=temperature, top_k=0, top_p=1.0)
        gcfg = GenerationConfig(**opts)

        t0 = time.monotonic()
        all_out: list[list[int]] = []
        device = self.learner.device
        devices = [] if device.type == "cpu" else [device.index or 0]
        with self.learner.policy(role) as model, torch.random.fork_rng(devices=devices):
            for start in range(0, len(inputs), self.batch_size):
                batch = inputs[start : start + self.batch_size]
                w = max(len(r) for r in batch)
                x = [[pad] * (w - len(r)) + r for r in batch]
                m = [[0] * (w - len(r)) + [1] * len(r) for r in batch]
                s = self.seed + self.request_count + start
                torch.manual_seed(s)
                if device.type == "cuda":
                    torch.cuda.manual_seed(s)
                toks = model.generate(
                    input_ids=torch.tensor(x, device=device),
                    attention_mask=torch.tensor(m, device=device),
                    generation_config=gcfg,
                )
                all_out.extend(toks[:, w:].tolist())
        elapsed = time.monotonic() - t0
        self.request_count += len(inputs)
        calls = []
        for p_ids, r_ids in zip(inputs, all_out):
            end = next((i + 1 for i, tid in enumerate(r_ids) if tid in self.stop_ids), len(r_ids))
            toks = r_ids[:end] if r_ids else [self.stop_ids[0]]
            text = self.tokenizer.decode(toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            calls.append(
                {
                    "role": role,
                    "prompt_ids": p_ids,
                    "response_ids": toks,
                    "response": text,
                    "input_tokens": len(p_ids),
                    "output_tokens": len(toks),
                    "temperature": temperature,
                    "latency_s": round(elapsed / max(1, len(inputs)), 4),
                    "batch_latency_s": round(elapsed, 4),
                }
            )
            self.stats["prompts"] += 1
            self.stats["input_tokens"] += len(p_ids)
            self.stats["output_tokens"] += len(toks)
        self.stats["wall_time_s"] += elapsed
        return calls
