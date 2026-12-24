from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import zlib
from typing import Sequence

_DIM = 768
_HIDDEN = 64
_MAX_K = 8
_VOCAB = 32
_TOKEN_RE = re.compile(r"[\u3400-\u9fff]|[^\W\u3400-\u9fff]+|[^\w\s]")


def _sparse_counts(text: str, domain: str = "", error_type: str = "") -> list[tuple[int, int]]:
    counts: Counter[int] = Counter()
    tokens = _TOKEN_RE.findall(text.casefold())[:600]
    prev = ""
    for tok in tokens:
        for gram in (tok, f"{prev}\0{tok}"):
            code = zlib.crc32(gram.encode("utf-8"))
            counts[code % _DIM] += 1 if code < 2**31 else -1
        prev = tok
    for tag in (f"__dom:{domain.lower()}", f"__err:{error_type.lower()}", f"__pair:{domain.lower()}:{error_type.lower()}"):
        if tag.endswith(":"):
            continue
        code = zlib.crc32(tag.encode("utf-8"))
        counts[code % _DIM] += 4 if code < 2**31 else -4
    return [(i, n) for i, n in counts.items() if n]


def _dense_vec(counts: list[tuple[int, int]]) -> list[float]:
    vec = [0.0] * _DIM
    norm = math.sqrt(sum(n * n for _, n in counts))
    if norm > 0:
        inv = 1.0 / norm
        for i, n in counts:
            vec[i] = n * inv
    return vec


class WidthMemory:

    def __init__(self, seed: int = 42, top_k_scopes: int = 3):
        self.seed = seed
        self.top_k_scopes = top_k_scopes
        self._pending: list[tuple[list[tuple[int, int]], list[str], float]] = []
        self._selected: list[tuple[list[tuple[int, int]], list[str], float]] = []
        self.vocab: list[str] = []
        self._w1: list[list[float]] | None = None
        self._b1: list[float] | None = None
        self._wk: list[list[float]] | None = None
        self._bk: list[float] | None = None
        self._ws: list[list[float]] | None = None
        self._bs: list[float] | None = None
        self.stats = {"queries": 0, "overrides": 0}

    @property
    def fitted(self) -> bool:
        return self._w1 is not None and len(self.vocab) > 0

    def add(
        self,
        context: str,
        scopes: Sequence[str],
        reward: float,
        *,
        domain: str = "",
        error_type: str = "",
        split: str = "train",
    ) -> None:
        if split != "train":
            raise ValueError("WidthMemory only accepts training records")
        clean = [" ".join(s.casefold().split())[:80] for s in scopes if s and s.strip()]
        if not 1 <= len(clean) <= _MAX_K:
            return
        self._pending.append((_sparse_counts(context, domain, error_type), clean, float(reward)))

    def fit(self, keep_fraction: float = 0.20, max_records: int = 2400) -> "WidthMemory":
        if not self._pending and not self._selected:
            return self
        rng = random.Random(self.seed)
        records = list(self._selected) + list(self._pending)
        rng.shuffle(records)
        records.sort(key=lambda r: r[2], reverse=True)
        n_keep = max(2, min(max_records, int(len(records) * keep_fraction)))
        kept = [r for r in records[:n_keep] if r[2] > 0.0]
        if len(kept) < 2:
            kept = [r for r in records if r[2] > 0.0][:max_records]
        if len(kept) < 2:
            return self

        phrase_counts = Counter(p for _, phrases, _ in kept for p in phrases)
        vocab = [p for p, _ in sorted(phrase_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:_VOCAB]]
        idx = {p: i for i, p in enumerate(vocab)}

        try:
            self._fit_torch(kept, vocab, idx)
        except Exception:
            try:
                self._fit_numpy(kept, vocab, idx)
            except Exception:
                self._fit_pure_python(kept, vocab, idx)

        self.vocab = vocab
        self._selected = kept
        self._pending = []
        return self

    def _fit_torch(self, kept, vocab, idx) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        torch.manual_seed(self.seed)
        X = torch.tensor([_dense_vec(c) for c, _, _ in kept], dtype=torch.float32)
        yk = torch.tensor([min(_MAX_K, len(sc)) - 1 for _, sc, _ in kept], dtype=torch.long)
        ys = torch.zeros((len(kept), len(vocab)), dtype=torch.float32)
        for row_i, (_, sc, _) in enumerate(kept):
            hits = [idx[p] for p in sc if p in idx]
            if hits:
                for h in hits:
                    ys[row_i, h] = 1.0

        fc1 = nn.Linear(_DIM, _HIDDEN)
        head_k = nn.Linear(_HIDDEN, _MAX_K)
        head_s = nn.Linear(_HIDDEN, len(vocab))
        opt = torch.optim.AdamW(list(fc1.parameters()) + list(head_k.parameters()) + list(head_s.parameters()), lr=2e-2, weight_decay=1e-3)

        epochs = min(120, max(30, 3000 // max(1, len(kept))))
        for _ in range(epochs):
            opt.zero_grad()
            h = torch.tanh(fc1(X))
            loss_k = F.cross_entropy(head_k(h), yk)
            loss_s = F.binary_cross_entropy_with_logits(head_s(h), ys)
            loss = loss_k + loss_s
            loss.backward()
            opt.step()

        with torch.no_grad():
            self._w1 = fc1.weight.cpu().tolist()
            self._b1 = fc1.bias.cpu().tolist()
            self._wk = head_k.weight.cpu().tolist()
            self._bk = head_k.bias.cpu().tolist()
            self._ws = head_s.weight.cpu().tolist()
            self._bs = head_s.bias.cpu().tolist()

    def _fit_numpy(self, kept, vocab, idx) -> None:
        import numpy as np

        rng = np.random.default_rng(self.seed)
        X = np.array([_dense_vec(c) for c, _, _ in kept], dtype=np.float32)
        yk = np.array([min(_MAX_K, len(sc)) - 1 for _, sc, _ in kept], dtype=np.int64)
        ys = np.zeros((len(kept), len(vocab)), dtype=np.float32)
        for i, (_, sc, _) in enumerate(kept):
            for p in sc:
                if p in idx:
                    ys[i, idx[p]] = 1.0

        w1 = rng.normal(0, 0.08, (_HIDDEN, _DIM)).astype(np.float32)
        b1 = np.zeros(_HIDDEN, dtype=np.float32)
        wk = rng.normal(0, 0.08, (_MAX_K, _HIDDEN)).astype(np.float32)
        bk = np.zeros(_MAX_K, dtype=np.float32)
        ws = rng.normal(0, 0.08, (len(vocab), _HIDDEN)).astype(np.float32)
        bs = np.zeros(len(vocab), dtype=np.float32)
        lr = 0.08
        n = len(kept)
        for _ in range(80):
            h = np.tanh(X @ w1.T + b1)
            lk = h @ wk.T + bk
            lk -= lk.max(axis=1, keepdims=True)
            pk = np.exp(lk)
            pk /= pk.sum(axis=1, keepdims=True)
            dk = pk
            dk[np.arange(n), yk] -= 1.0
            dk /= n

            ls = h @ ws.T + bs
            ps = 1.0 / (1.0 + np.exp(-np.clip(ls, -20, 20)))
            ds = (ps - ys) / (n * max(1, len(vocab)))

            dh = (dk @ wk + ds @ ws) * (1.0 - h * h)
            wk -= lr * (dk.T @ h)
            bk -= lr * dk.sum(axis=0)
            ws -= lr * (ds.T @ h)
            bs -= lr * ds.sum(axis=0)
            w1 -= lr * (dh.T @ X)
            b1 -= lr * dh.sum(axis=0)

        self._w1, self._b1 = w1.tolist(), b1.tolist()
        self._wk, self._bk = wk.tolist(), bk.tolist()
        self._ws, self._bs = ws.tolist(), bs.tolist()

    def _fit_pure_python(self, kept, vocab, idx) -> None:
        rng = random.Random(self.seed)
        hid = 24
        lim1 = math.sqrt(6.0 / (hid + _DIM))
        w1 = [[rng.uniform(-lim1, lim1) for _ in range(_DIM)] for _ in range(hid)]
        b1 = [0.0] * hid
        limk = math.sqrt(6.0 / (_MAX_K + hid))
        wk = [[rng.uniform(-limk, limk) for _ in range(hid)] for _ in range(_MAX_K)]
        bk = [0.0] * _MAX_K
        lims = math.sqrt(6.0 / (len(vocab) + hid))
        ws = [[rng.uniform(-lims, lims) for _ in range(hid)] for _ in range(len(vocab))]
        bs = [0.0] * len(vocab)

        data = []
        for counts, sc, _ in kept:
            norm = math.sqrt(sum(n * n for _, n in counts)) or 1.0
            feats = [(i, n / norm) for i, n in counts]
            yk = min(_MAX_K, len(sc)) - 1
            ys = {idx[p] for p in sc if p in idx}
            data.append((feats, yk, ys))

        epochs = min(30, max(8, 600 // max(1, len(data))))
        for ep in range(epochs):
            rng.shuffle(data)
            lr = 0.12 / (1.0 + 1.5 * ep / epochs)
            for feats, yk, ys in data:
                h = [math.tanh(sum(row[i] * v for i, v in feats) + b) for row, b in zip(w1, b1)]
                dh = [0.0] * hid
                lk = [sum(w * v for w, v in zip(row, h)) + b for row, b in zip(wk, bk)]
                pk_max = max(lk)
                exps = [math.exp(v - pk_max) for v in lk]
                tot = sum(exps)
                for j in range(_MAX_K):
                    g = exps[j] / tot - (1.0 if j == yk else 0.0)
                    for m in range(hid):
                        dh[m] += g * wk[j][m]
                        wk[j][m] -= lr * g * h[m]
                    bk[j] -= lr * g
                for j in range(len(vocab)):
                    z = sum(w * v for w, v in zip(ws[j], h)) + bs[j]
                    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                    g = (p - (1.0 if j in ys else 0.0)) / max(1, len(vocab))
                    for m in range(hid):
                        dh[m] += g * ws[j][m]
                        ws[j][m] -= lr * g * h[m]
                    bs[j] -= lr * g
                for m in range(hid):
                    step = lr * (1.0 - h[m] * h[m]) * dh[m]
                    for i, v in feats:
                        w1[m][i] -= step * v
                    b1[m] -= step

        self._w1, self._b1 = w1, b1
        self._wk, self._bk = wk, bk
        self._ws, self._bs = ws, bs

    def predict(self, context: str, domain: str = "", error_type: str = "") -> tuple[int, list[str]] | None:
        if not self.fitted or not context.strip():
            return None
        counts = _sparse_counts(context, domain, error_type)
        norm = math.sqrt(sum(n * n for _, n in counts))
        if norm == 0:
            return None
        inv = 1.0 / norm
        h = [
            math.tanh(sum(row[i] * (n * inv) for i, n in counts) + b)
            for row, b in zip(self._w1, self._b1)
        ]
        k_logits = [sum(w * v for w, v in zip(row, h)) + b for row, b in zip(self._wk, self._bk)]
        s_logits = [sum(w * v for w, v in zip(row, h)) + b for row, b in zip(self._ws, self._bs)]
        best_k = 1 + max(range(_MAX_K), key=lambda i: k_logits[i])
        top_n = min(self.top_k_scopes, len(self.vocab))
        top_idx = sorted(range(len(self.vocab)), key=lambda i: s_logits[i], reverse=True)[:top_n]
        phrases = [self.vocab[i] for i in top_idx]
        return best_k, phrases

    def prior(self, context: str, domain: str = "", error_type: str = "") -> str:
        pred = self.predict(context, domain=domain, error_type=error_type)
        if pred is None:
            return ""
        self.stats["queries"] += 1
        k, phrases = pred
        return f"Prior suggests K = {k} with scopes similar to {{{', '.join(phrases)}}}."

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "seed": self.seed,
            "top_k_scopes": self.top_k_scopes,
            "vocab": self.vocab,
            "weights": None if not self.fitted else {
                "w1": self._w1, "b1": self._b1,
                "wk": self._wk, "bk": self._bk,
                "ws": self._ws, "bs": self._bs,
            },
            "selected": self._selected,
            "pending": self._pending,
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path) -> "WidthMemory":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(seed=raw.get("seed", 42), top_k_scopes=raw.get("top_k_scopes", 3))
        obj.vocab = raw.get("vocab", [])
        obj._selected = raw.get("selected", [])
        obj._pending = raw.get("pending", [])
        w = raw.get("weights")
        if w is not None:
            obj._w1, obj._b1 = w["w1"], w["b1"]
            obj._wk, obj._bk = w["wk"], w["bk"]
            obj._ws, obj._bs = w["ws"], w["bs"]
        return obj
