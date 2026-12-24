from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import inspect
import json
import math
from pathlib import Path
import random
import shutil
from threading import RLock
import time
from typing import Any
import urllib.request

from .backends import HFPolicyBackend
from .config import EngineConfig, ROLES, TrainConfig
from .engine import PolyMindEngine
from .memory import WidthMemory
from .metrics import plan_diversity
from .prompts import format_context
from .tasks import assert_disjoint, load_tasks


def compute_advantages(
    rewards: list[float],
    *,
    diversities: list[float] | None = None,
    diversity_bonus: float = 0.0,
    variance_floor_norm: bool = False,
    eps: float = 1e-6,
) -> list[float]:
    if not rewards:
        return []
    shaped = list(rewards)
    if diversities is not None and diversity_bonus > 0.0:
        shaped = [r + (diversity_bonus * d if r > 0.5 else 0.0) for r, d in zip(rewards, diversities)]
    mean = sum(shaped) / len(shaped)
    var = sum((r - mean) ** 2 for r in shaped) / len(shaped)
    if var < 1e-12:
        return [0.0] * len(shaped)
    if variance_floor_norm:
        denom = max(math.sqrt(var), 0.25)
        return [(r - mean) / denom for r in shaped]
    std = math.sqrt(var)
    return [(r - mean) / (std + eps) for r in shaped]


def invalid_positive_positions(rollout: dict[str, Any], advantage: float) -> dict[int, str]:
    if advantage <= 0.0:
        return {}
    blocked: dict[int, str] = {}
    calls = rollout.get("calls", [])
    plans = rollout.get("plans", [])
    planner_idxs = [i for i, c in enumerate(calls) if c["role"] == "planner"]
    for pos, plan in zip(planner_idxs, plans):
        if plan.get("fallback"):
            blocked[pos] = "fallback_plan"
    for i, c in enumerate(calls):
        if c["role"] == "worker" and not str(c.get("response", "")).strip():
            blocked[i] = "empty_worker"
    return blocked


def collect_weighted_calls(
    group: list[dict[str, Any]],
    *,
    role_balanced: bool = True,
    branch_validity_mask: bool = True,
    diversity_bonus: float = 0.0,
    variance_floor_norm: bool = False,
    depth_rl: bool = False,
) -> tuple[list[tuple[dict[str, Any], float, float]], Counter[str]]:
    rewards = [float(r["reward"]) for r in group]
    divs = []
    for r in group:
        plans = r.get("plans") or []
        if plans and not plans[0].get("fallback"):
            divs.append(1.0 - float(plans[0].get("mean_sim", 0.5)))
        else:
            divs.append(0.0)
    advs = compute_advantages(
        rewards,
        diversities=divs if (not depth_rl and diversity_bonus > 0) else None,
        diversity_bonus=diversity_bonus,
        variance_floor_norm=variance_floor_norm,
    )
    masked_counts: Counter[str] = Counter()
    items: list[tuple[dict[str, Any], float, float]] = []
    g_n = len(group)

    for rollout, adv in zip(group, advs):
        if abs(adv) < 1e-9:
            continue
        calls = rollout.get("calls", [])
        if depth_rl:
            trainable = [c for c in calls if c["role"] == "depth_rl"]
            if not trainable:
                continue
            w = 1.0 / (g_n * len(trainable))
            for c in trainable:
                items.append((c, adv, w))
            continue

        blocked = invalid_positive_positions(rollout, adv) if branch_validity_mask else {}
        masked_counts.update(blocked.values())
        by_cycle: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for i, c in enumerate(calls):
            if c["role"] in ROLES:
                by_cycle[int(c.get("cycle", 1))].append((i, c))
        if not by_cycle:
            continue
        n_cycles = len(by_cycle)
        for cyc_calls in by_cycle.values():
            role_counts = Counter(c["role"] for _, c in cyc_calls)
            total_calls = len(cyc_calls)
            for i, c in cyc_calls:
                if i in blocked:
                    continue
                if role_balanced:
                    w = 1.0 / (g_n * n_cycles * 3.0 * max(1, role_counts[c["role"]]))
                else:
                    w = 1.0 / (g_n * n_cycles * max(1, total_calls)) * (total_calls / 6.0)
                items.append((c, adv, w))
    return items, masked_counts


class RemoteVLLMClient:

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.stats = {"prompts": 0, "input_tokens": 0, "output_tokens": 0, "wall_time_s": 0.0}

    def reload_adapters(self, adapter_dir: str | Path, version_tag: str) -> None:
        req = urllib.request.Request(
            f"{self.base_url}/reload",
            data=json.dumps({"adapter_dir": str(Path(adapter_dir).resolve()), "version_tag": version_tag}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            json.loads(resp.read())

    def generate(
        self,
        role: str,
        prompts: list[str],
        max_tokens: int,
        temperature: float,
        seeds: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        if not prompts:
            return []
        payload = {
            "role": role,
            "prompts": prompts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seeds": seeds,
        }
        req = urllib.request.Request(
            f"{self.base_url}/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read())
        calls = data["calls"]
        for c in calls:
            self.stats["prompts"] += 1
            self.stats["input_tokens"] += int(c.get("input_tokens", 0))
            self.stats["output_tokens"] += int(c.get("output_tokens", 0))
        return calls


class RoleLearner:

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        device: str = "cuda:0",
        resume: str | Path | None = None,
        depth_rl: bool = False,
        grad_checkpointing: bool = True,
    ):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.depth_rl = depth_rl
        self.active_roles = ("depth_rl",) if depth_rl else ROLES
        self.device = torch.device(device)
        self.max_length = cfg.max_length
        self._lock = RLock()
        self.step_count = 0

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(cfg.model_path, torch_dtype=dtype)
        base.to(self.device).requires_grad_(False)
        self.keep_suffix = "logits_to_keep" in inspect.signature(base.forward).parameters
        if grad_checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if resume:
            rpath = Path(resume)
            first = self.active_roles[0]
            model = PeftModel.from_pretrained(base, str(rpath / first), adapter_name=first, is_trainable=True)
            for role in self.active_roles[1:]:
                model.load_adapter(str(rpath / role), adapter_name=role, is_trainable=True)
        else:
            rank = cfg.depth_rl_rank if depth_rl else cfg.lora_rank
            alpha = rank * 2 if depth_rl else cfg.lora_alpha
            layers = list(range(0, base.config.num_hidden_layers, cfg.layer_stride))

            def make_lcfg():
                return LoraConfig(
                    r=rank,
                    lora_alpha=alpha,
                    lora_dropout=cfg.lora_dropout,
                    bias="none",
                    target_modules=list(cfg.target_modules),
                    layers_to_transform=layers,
                    task_type="CAUSAL_LM",
                )

            model = get_peft_model(base, make_lcfg(), adapter_name=self.active_roles[0])
            for role in self.active_roles[1:]:
                model.add_adapter(role, make_lcfg())

        self.model = model.eval()
        named = sorted((n, p) for n, p in model.named_parameters() if ".lora_" in n)
        self.params = [p for _, p in named]
        self.trainable_params = sum(p.numel() for p in self.params)
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    @contextmanager
    def policy(self, role: str):
        import torch

        with self._lock, torch.inference_mode():
            self.model.eval()
            if role == "actor":
                with self.model.disable_adapter():
                    yield self.model
            elif role in self.active_roles:
                self.model.set_adapter(role)
                yield self.model
            else:
                raise ValueError(f"Unknown role {role} for active_roles={self.active_roles}")

    def _encode_pair(self, prompt: str, response: str) -> tuple[list[int], list[int]]:
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            date_string="26 Jul 2024",
        )
        p_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        r_ids = self.tokenizer.encode(response, add_special_tokens=False)
        if self.tokenizer.eos_token_id is not None and (not r_ids or r_ids[-1] != self.tokenizer.eos_token_id):
            r_ids.append(int(self.tokenizer.eos_token_id))
        room = self.max_length - len(r_ids)
        if room < 64:
            r_ids = r_ids[: self.max_length // 3]
            room = self.max_length - len(r_ids)
        if len(p_ids) > room:
            head = min(room // 3, 512)
            p_ids = p_ids[:head] + p_ids[-(room - head):]
        return p_ids, r_ids

    def _forward_logprobs(self, batch_rows: list[tuple[list[int], list[int], float]]):
        import torch
        from torch.nn import functional as F

        pad = self.tokenizer.pad_token_id
        seqs = [p + r[:-1] for p, r, _ in batch_rows]
        max_len = max(len(s) for s in seqs)
        tail = max(len(r) for _, r, _ in batch_rows)
        x = torch.tensor([[pad] * (max_len - len(s)) + s for s in seqs], device=self.device)
        lens = torch.tensor([len(s) for s in seqs], device=self.device)
        mask = (torch.arange(max_len, device=self.device)[None, :] >= max_len - lens[:, None]).long()
        pos = (mask.cumsum(-1) - 1).clamp_min(0)
        kw = {"logits_to_keep": tail} if self.keep_suffix else {}
        logits = self.model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=False, **kw).logits
        out_logps = []
        for row_logits, (_, r_ids, temp) in zip(logits, batch_rows):
            y = torch.tensor(r_ids, device=self.device)
            lp = -F.cross_entropy(row_logits[-len(r_ids):].float() / max(temp, 1e-4), y, reduction="none")
            out_logps.append(lp)
        return out_logps

    def sft_train(self, examples: list[dict[str, Any]], *, epochs: int = 2, lr: float | None = None, batch_size: int = 12) -> list[dict]:
        import torch

        if not examples:
            raise ValueError("No SFT examples provided")
        sft_lr = lr or self.cfg.sft_lr
        by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ex in examples:
            if ex["role"] in self.active_roles and ex.get("response", "").strip():
                by_role[ex["role"]].append(ex)

        rng = random.Random(self.cfg.seed)
        flat_batches: list[tuple[str, list[dict[str, Any]]]] = []
        for ep in range(epochs):
            ep_batches = []
            for role, rows in by_role.items():
                shuf = list(rows)
                rng.shuffle(shuf)
                for i in range(0, len(shuf), batch_size):
                    ep_batches.append((role, shuf[i : i + batch_size]))
            rng.shuffle(ep_batches)
            flat_batches.extend(ep_batches)

        total = len(flat_batches)
        warm = max(1, int(total * self.cfg.warmup_ratio))
        opt = torch.optim.AdamW(self.params, lr=sft_lr, weight_decay=0.01)
        logs = []
        t0 = time.monotonic()

        with self._lock:
            self.model.train()
            for step_i, (role, chunk) in enumerate(flat_batches, 1):
                opt.zero_grad(set_to_none=True)
                self.model.set_adapter(role)
                encoded = [(*self._encode_pair(ex["prompt"], ex["response"]), 1.0) for ex in chunk]
                encoded.sort(key=lambda r: len(r[0]) + len(r[1]))
                loss_val = 0.0
                n_items = len(encoded)
                for mb in range(0, n_items, self.cfg.micro_batch):
                    sub = encoded[mb : mb + self.cfg.micro_batch]
                    lps = self._forward_logprobs(sub)
                    loss = sum(-lp.mean() for lp in lps) / n_items
                    loss.backward()
                    loss_val += float(loss.detach())
                norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm))
                fac = (step_i / warm) if step_i <= warm else 0.5 * (1.0 + math.cos(math.pi * (step_i - warm) / max(1, total - warm)))
                cur_lr = sft_lr * fac
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                rec = {"sft_step": step_i, "total": total, "role": role, "loss": round(loss_val, 4), "grad_norm": round(norm, 3), "lr": cur_lr}
                logs.append(rec)
                if step_i == 1 or step_i % 20 == 0 or step_i == total:
                    print(f"[sft] {step_i}/{total} role={role:<8s} loss={loss_val:.4f} norm={norm:.2f} dt={time.monotonic()-t0:.1f}s", flush=True)
            self.model.eval()
        self.optimizer = torch.optim.AdamW(self.params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        return logs

    def rl_step(self, groups: list[list[dict[str, Any]]], *, total_steps: int) -> dict[str, Any]:
        import torch

        asymmetric = self.cfg.rl_algo == "poly_grpo"
        batches: dict[str, list[tuple[list[int], list[int], float, float, float]]] = defaultdict(list)
        masked_total: Counter[str] = Counter()
        active_groups = 0
        all_rewards = []

        for grp in groups:
            all_rewards.extend(float(r["reward"]) for r in grp)
            weighted, masked = collect_weighted_calls(
                grp,
                role_balanced=self.cfg.role_balanced,
                branch_validity_mask=(self.cfg.branch_validity_mask and asymmetric),
                diversity_bonus=(self.cfg.diversity_bonus if asymmetric else 0.0),
                variance_floor_norm=asymmetric,
                depth_rl=self.depth_rl,
            )
            masked_total.update(masked)
            if not weighted:
                continue
            active_groups += 1
            for c, adv, w in weighted:
                role = c["role"]
                if role not in self.active_roles:
                    continue
                if "prompt_ids" in c and "response_ids" in c:
                    p_ids = list(c["prompt_ids"])
                    r_ids = list(c["response_ids"])
                    room = self.max_length - len(r_ids)
                    if len(p_ids) > room and room >= 64:
                        head = min(room // 3, 512)
                        p_ids = p_ids[:head] + p_ids[-(room - head):]
                else:
                    p_ids, r_ids = self._encode_pair(c.get("prompt", ""), c.get("response", ""))
                if not p_ids or not r_ids or len(p_ids) + len(r_ids) > self.max_length:
                    continue
                temp = max(float(c.get("temperature", 0.7)), 0.1)
                batches[role].append((p_ids, r_ids, temp, adv, w))

        stats: dict[str, Any] = {
            "step": self.step_count,
            "updated": False,
            "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
            "active_groups": active_groups,
            "total_groups": len(groups),
            "calls": sum(len(v) for v in batches.values()),
            "masked": dict(masked_total),
            "loss": 0.0,
            "grad_norm": 0.0,
            "lr": 0.0,
        }
        if not batches or active_groups == 0:
            return stats

        clip_lo = self.cfg.clip_low
        clip_hi = self.cfg.clip_high if asymmetric else self.cfg.clip_low
        ppo_epochs = 2 if asymmetric else 1

        with self._lock:
            self.model.train()
            ref_logps: dict[tuple[str, int], Any] = {}
            with torch.no_grad():
                for role, rows in batches.items():
                    self.model.set_adapter(role)
                    rows.sort(key=lambda r: len(r[0]) + len(r[1]))
                    for mb in range(0, len(rows), self.cfg.micro_batch):
                        sub = rows[mb : mb + self.cfg.micro_batch]
                        lps = self._forward_logprobs([(p, r, t) for p, r, t, _, _ in sub])
                        for off, lp in enumerate(lps):
                            ref_logps[(role, mb + off)] = lp.detach()

            total_loss = torch.zeros((), device=self.device)
            norm = 0.0
            cur_lr = self.cfg.lr
            try:
                warm = max(1, int(total_steps * self.cfg.warmup_ratio))
                i = self.step_count
                fac = ((i + 1) / warm) if i < warm else 0.5 * (1.0 + math.cos(math.pi * min(i - warm, total_steps - warm) / max(1, total_steps - warm)))
                cur_lr = self.cfg.lr * max(0.05, fac)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = cur_lr

                for _ep in range(ppo_epochs):
                    self.optimizer.zero_grad(set_to_none=True)
                    ep_loss = torch.zeros((), device=self.device)
                    for role, rows in batches.items():
                        self.model.set_adapter(role)
                        for mb in range(0, len(rows), self.cfg.micro_batch):
                            sub = rows[mb : mb + self.cfg.micro_batch]
                            lps = self._forward_logprobs([(p, r, t) for p, r, t, _, _ in sub])
                            mb_losses = []
                            for off, (lp, (_, _, _, adv, w)) in enumerate(zip(lps, sub)):
                                ref = ref_logps[(role, mb + off)]
                                ratio = (lp - ref).exp()
                                unclipped = ratio * adv
                                clipped = ratio.clamp(1.0 - clip_lo, 1.0 + clip_hi) * adv
                                tok_loss = -torch.minimum(unclipped, clipped).mean()
                                mb_losses.append((w / active_groups) * tok_loss)
                            loss = sum(mb_losses)
                            loss.backward()
                            ep_loss += loss.detach()
                    norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm))
                    if not math.isfinite(norm) or not math.isfinite(ep_loss):
                        raise FloatingPointError(f"Non-finite RL gradient/loss: norm={norm}")
                    self.optimizer.step()
                    total_loss = ep_loss

                self.step_count += 1
                stats.update(
                    step=self.step_count,
                    updated=True,
                    loss=round(float(total_loss), 5),
                    grad_norm=round(norm, 4),
                    lr=cur_lr,
                )
            finally:
                self.optimizer.zero_grad(set_to_none=True)
                self.model.eval()
        return stats

    def save(self, out_dir: str | Path) -> Path:
        path = Path(out_dir)
        tmp = path.with_name(path.name + f".tmp_{time.time_ns()}")
        tmp.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.model.save_pretrained(str(tmp), safe_serialization=True, save_embedding_layers=False)
        (tmp / "meta.json").write_text(
            json.dumps({"step": self.step_count, "roles": list(self.active_roles), "trainable_params": self.trainable_params}, indent=2),
            encoding="utf-8",
        )
        (tmp / "READY").touch()
        if path.exists():
            shutil.rmtree(path)
        tmp.rename(path)
        return path


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Train PolyMind role adapters or serial depth control")
    p.add_argument("stage", choices=["sft", "rl"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--sft-data", type=Path, default=None)
    p.add_argument("--sft-variant", choices=["all", "standard", "evidence"], default="all")
    p.add_argument("--data-dirs", nargs="+", type=Path, default=[Path("data")])
    p.add_argument("--datasets", nargs="+", default=["mbpp", "gsm8k", "math", "hotpotqa", "2wiki"])
    p.add_argument("--limit-per-dataset", type=int, default=220)
    p.add_argument("--rl-algo", choices=["grpo", "poly_grpo"], default="poly_grpo")
    p.add_argument("--method", choices=["polymind", "polymind_t3", "depth_rl"], default="polymind")
    p.add_argument("--no-role-balance", action="store_true")
    p.add_argument("--depth-rl", action="store_true")
    p.add_argument("--rollout-url", type=str, default="", help="Optional URL of decoupled vLLM rollout worker (2-GPU mode)")
    p.add_argument("--init-memory", type=Path, default=None, help="Optional pre-seeded WidthMemory JSON")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--gen-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--sft-lr", type=float, default=1.5e-4)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    import torch

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    is_depth = args.depth_rl or args.method == "depth_rl"
    tcfg = TrainConfig(
        model_path=str(args.model),
        out_dir=str(args.out),
        lr=args.lr,
        sft_lr=args.sft_lr,
        rl_algo=args.rl_algo,
        role_balanced=not args.no_role_balance,
        group_size=args.group,
        batch_tasks=args.batch,
        micro_batch=args.micro_batch,
        total_steps=args.steps,
        epochs=args.epochs,
        save_every=args.save_every,
        seed=args.seed,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    learner = RoleLearner(tcfg, resume=args.resume, depth_rl=is_depth)
    print(f"Initialized RoleLearner | roles={learner.active_roles} | trainable_params={learner.trainable_params:,}", flush=True)

    if args.stage == "sft":
        assert args.sft_data and args.sft_data.is_file(), "--sft-data JSONL is required for stage=sft"
        examples = []
        for ln in args.sft_data.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ex = json.loads(ln)
            if args.sft_variant != "all" and ex.get("role") == "reducer" and ex.get("variant"):
                if ex["variant"] != args.sft_variant:
                    continue
            examples.append(ex)
        print(f"Loaded {len(examples)} SFT examples from {args.sft_data}", flush=True)
        logs = learner.sft_train(examples, epochs=args.epochs, lr=args.sft_lr)
        ckpt = learner.save(args.out / "sft_final")
        if args.init_memory and args.init_memory.is_file():
            shutil.copy2(args.init_memory, ckpt / "memory.json")
        (args.out / "sft_logs.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
        (args.out / "latest.json").write_text(json.dumps({"path": str(ckpt), "step": 0, "stage": "sft"}), encoding="utf-8")
        (args.out / "DONE").touch()
        print(f"SFT checkpoint saved to {ckpt}", flush=True)
        return

    train_tasks, test_tasks = [], []
    for ds in args.datasets:
        train_tasks.extend(load_tasks(ds, split="train", limit=args.limit_per_dataset, seed=args.seed, data_dirs=args.data_dirs))
        test_tasks.extend(load_tasks(ds, split="test", limit=500, seed=args.seed, data_dirs=args.data_dirs))
    assert_disjoint(train_tasks, test_tasks)
    print(f"RL training on {len(train_tasks)} disjoint train tasks | algo={args.rl_algo} | role_balanced={tcfg.role_balanced}", flush=True)

    mem = WidthMemory.load(args.init_memory) if (args.init_memory and args.init_memory.is_file()) else WidthMemory(seed=args.seed)
    if args.resume and not mem.fitted and (args.resume / "memory.json").is_file():
        mem = WidthMemory.load(args.resume / "memory.json")

    ecfg = EngineConfig(
        width=4, max_width=8, cycles=1,
        worker_tokens=256, actor_tokens=512, planner_tokens=320, reducer_tokens=320,
        temperature=0.7, actor_init_temperature=0.0, actor_revise_temperature=0.4, seed=args.seed,
    )

    remote = RemoteVLLMClient(args.rollout_url) if args.rollout_url else None
    sync_dir = args.out / "_sync_adapter"
    if remote is not None:
        learner.save(sync_dir)
        remote.reload_adapters(sync_dir, "init")
        rollout_backend = remote
    else:
        rollout_backend = HFPolicyBackend(learner, batch_size=args.gen_batch, seed=args.seed)

    engine = PolyMindEngine(rollout_backend, ecfg, width_memory=mem)
    metrics_path = args.out / "metrics.jsonl"
    deadline = time.monotonic() + args.hours * 3600.0
    width_history: list[int] = []
    t_start = time.monotonic()

    def save_ckpt(tag: str) -> Path:
        mem.fit()
        ck = learner.save(args.out / tag)
        mem.save(ck / "memory.json")
        (args.out / "latest.json").write_text(
            json.dumps({"path": str(ck), "step": learner.step_count, "mean_k": round(sum(width_history) / max(1, len(width_history)), 2)}),
            encoding="utf-8",
        )
        return ck

    step_iter = 0
    for epoch in range(args.epochs):
        shuf = list(train_tasks)
        random.Random(args.seed + epoch * 97).shuffle(shuf)
        for i in range(0, len(shuf), args.batch):
            if time.monotonic() >= deadline or learner.step_count >= args.steps:
                break
            chunk = shuf[i : i + args.batch]
            step_iter += 1
            ecfg.seed = args.seed + step_iter * 1009
            init_states = engine.initial_attempts(chunk, cot=False, temperature=0.0)
            failed = [s for s in init_states if not s["passed"]]
            if not failed:
                continue

            groups = engine.sample_rl_groups(failed, args.group, method=("depth_rl" if is_depth else args.method))
            for base, grp in zip(failed, groups):
                ctx = format_context(base["task"], base["answer"], base["eval"].feedback)
                for r in grp:
                    if r["plans"]:
                        p0 = r["plans"][0]
                        width_history.append(int(p0["K"]))
                        if not p0["fallback"]:
                            mem.add(ctx, p0["scopes"], r["reward"], domain=base["task"].family, error_type=base["eval"].error_type)

            stats = learner.rl_step(groups, total_steps=args.steps)
            if stats["updated"] and remote is not None:
                learner.save(sync_dir)
                remote.reload_adapters(sync_dir, f"s{learner.step_count}")

            recent_k = width_history[-64:]
            stats["epoch"] = epoch
            stats["mean_k"] = round(sum(recent_k) / max(1, len(recent_k)), 2) if recent_k else 0.0
            stats["k8_frac"] = round(sum(k == 8 for k in recent_k) / max(1, len(recent_k)), 3) if recent_k else 0.0
            stats["elapsed_s"] = round(time.monotonic() - t_start, 1)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(stats) + "\n")
            print(json.dumps(stats), flush=True)

            if stats["updated"] and learner.step_count % args.save_every == 0:
                save_ckpt(f"ckpt-{learner.step_count:04d}")

        mem.fit()
        save_ckpt(f"ckpt-epoch{epoch+1}-s{learner.step_count:04d}")
        if time.monotonic() >= deadline or learner.step_count >= args.steps:
            break

    final_ck = save_ckpt(f"ckpt-final-s{learner.step_count:04d}")
    (args.out / "DONE").touch()
    print(f"RL training complete! Final checkpoint: {final_ck}", flush=True)


if __name__ == "__main__":
    main()
