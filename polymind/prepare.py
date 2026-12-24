from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import urllib.parse
import urllib.request

from .config import BENCHMARKS
from .tasks import HF_SOURCES, QA_DATASETS, _normalize_row

API_BASES = [
    "https://datasets-server.huggingface.co/rows",
    "https://hf-mirror.com/datasets-server/rows",
]


def _fetch_api_rows(repo: str, config: str, split: str, needed: int) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    page = 100
    while len(rows) < needed:
        length = min(page, needed - len(rows))
        qs = urllib.parse.urlencode({"dataset": repo, "config": config, "split": split, "offset": offset, "length": length})
        fetched = None
        for base in API_BASES:
            url = f"{base}?{qs}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "PolyMind/1.0"})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    fetched = [item["row"] for item in data.get("rows", [])]
                    break
                except Exception:
                    time.sleep(1.0 + attempt)
            if fetched is not None:
                break
        if not fetched:
            break
        rows.extend(fetched)
        offset += len(fetched)
        if len(fetched) < length:
            break
    return rows


def prepare_dataset(
    ds: str,
    out_dir: Path,
    *,
    train_n: int = 300,
    test_n: int = 164,
    seed: int = 42,
) -> dict:
    repo, config = HF_SOURCES[ds]
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [("test", test_n)]
    if ds != "humaneval" and train_n > 0:
        splits.insert(0, ("train", train_n))

    info = {}
    for split, target in splits:
        dst = out_dir / f"{ds}.{split}.jsonl"
        if dst.is_file() and sum(1 for _ in dst.open(encoding="utf-8")) >= target:
            info[split] = {"path": str(dst), "count": target, "cached": True}
            continue
        hf_split = "validation" if (ds in QA_DATASETS and split == "test") else split
        fetch_n = min(max(target * 2, target), 600 if split == "train" else 300)
        if ds == "humaneval":
            fetch_n = 164
        try:
            from datasets import load_dataset
            raw_ds = load_dataset(repo, config, split=hf_split)
            raw_rows = [dict(raw_ds[i]) for i in range(len(raw_ds))]
        except Exception:
            raw_rows = _fetch_api_rows(repo, config, hf_split, fetch_n)

        if not raw_rows:
            raise RuntimeError(f"Failed to download {ds}/{hf_split} from {repo}")
        idxs = list(range(len(raw_rows)))
        random.Random(seed).shuffle(idxs)
        tasks = []
        seen_ids = set()
        for i in idxs:
            try:
                t = _normalize_row(ds, raw_rows[i], hf_split)
            except Exception:
                continue
            if t.id in seen_ids:
                continue
            seen_ids.add(t.id)
            tasks.append(t)
            if len(tasks) >= target:
                break
        with dst.open("w", encoding="utf-8") as fh:
            for t in tasks:
                fh.write(json.dumps({"id": t.id, "dataset": t.dataset, "prompt": t.prompt, "answer": t.answer, "meta": t.meta}, ensure_ascii=False) + "\n")
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        info[split] = {"path": str(dst), "count": len(tasks), "sha256": sha}
        print(f"[prepare] {ds:<10s} {split:<5s} -> {len(tasks)} tasks ({dst})", flush=True)
    return info


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Prepare all 6 PolyMind benchmarks locally")
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--datasets", nargs="+", default=list(BENCHMARKS))
    p.add_argument("--train", type=int, default=240)
    p.add_argument("--test", type=int, default=164)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    manifest = {}
    for ds in args.datasets:
        manifest[ds] = prepare_dataset(ds, args.out, train_n=args.train, test_n=args.test, seed=args.seed)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[prepare] Complete! Manifest saved to {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
