from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import ssl
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from polymind.config import BENCHMARKS
from polymind.tasks import HF_SOURCES, QA_DATASETS, _normalize_row, canonical

API_BASES = [
    "https://datasets-server.huggingface.co/rows",
    "https://hf-mirror.com/datasets-server/rows",
]


def _tls_ctx():
    ctx = ssl.create_default_context()
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def _fetch_api_rows(repo: str, config: str, split: str, limit: int | None) -> list[tuple[int, dict]]:
    rows: list[tuple[int, dict]] = []
    offset = 0
    page = 100
    ctx = _tls_ctx()
    while limit is None or len(rows) < limit:
        length = page if limit is None else min(page, limit - len(rows))
        qs = urllib.parse.urlencode({"dataset": repo, "config": config, "split": split, "offset": offset, "length": length})
        fetched = None
        for base in API_BASES:
            url = f"{base}?{qs}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "PolyMind/1.0"})
                    with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    fetched = [(int(item.get("row_idx", offset + j)), item["row"]) for j, item in enumerate(data.get("rows", []))]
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


def _load_hf_rows(repo: str, config: str, split: str, limit: int | None) -> list[tuple[int, dict]]:
    if limit is not None and limit <= 300:
        rows = _fetch_api_rows(repo, config, split, max(limit * 3, min(limit + 40, 100)))
        if rows:
            return rows
    try:
        from datasets import load_dataset
        raw_ds = load_dataset(repo, config, split=split)
        total = len(raw_ds)
        return [(i, dict(raw_ds[i])) for i in range(total)]
    except Exception:
        fetch_cap = None if limit is None else max(limit * 2, limit)
        return _fetch_api_rows(repo, config, split, fetch_cap)


def load_from_local(src: Path, dataset: str, out_dir: Path, split: str, limit: int | None) -> dict:
    ds = canonical(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[tuple[int, dict]] = []
    if src.suffix.lower() == ".csv":
        with src.open("r", encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                raw_rows.append((idx, dict(row)))
    else:
        with src.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if line.strip():
                    raw_rows.append((idx, json.loads(line)))

    dst = out_dir / f"{ds}.{split}.jsonl"
    records = []
    for idx, row in raw_rows:
        if "prompt" in row and "dataset" in row and "id" in row:
            rec = dict(row)
            rec.setdefault("source_dataset", str(src.name))
            rec.setdefault("source_split", split)
            rec.setdefault("source_index", idx)
            rec.setdefault("source_id", str(row["id"]))
        else:
            t = _normalize_row(ds, row, split)
            rec = {
                "id": t.id,
                "dataset": t.dataset,
                "prompt": t.prompt,
                "answer": t.answer,
                "meta": t.meta,
                "source_dataset": str(src.name),
                "source_split": split,
                "source_index": idx,
                "source_id": t.id,
            }
        records.append(rec)
        if limit is not None and len(records) >= limit:
            break

    with dst.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    return {"path": str(dst), "count": len(records), "source": str(src.name), "sha256": sha}


def download_benchmark(
    ds: str,
    out_dir: Path,
    *,
    splits: list[str],
    train_limit: int | None,
    test_limit: int | None,
    seed: int = 42,
    sample_mode: bool = False,
) -> dict:
    ds = canonical(ds)
    repo, config = HF_SOURCES[ds]
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {}

    for split in splits:
        if ds == "humaneval" and split == "train":
            continue
        target = test_limit if split == "test" else train_limit
        hf_split = "validation" if (ds in QA_DATASETS and split == "test") else split
        indexed_rows = _load_hf_rows(repo, config, hf_split, target)
        if not indexed_rows:
            raise RuntimeError(f"Failed to load {ds}/{hf_split} from {repo}")

        order = list(range(len(indexed_rows)))
        if target is not None and target < len(order):
            random.Random(seed).shuffle(order)

        dst = out_dir / f"{ds}.{split}.jsonl"
        written = []
        seen_ids = set()
        for pos in order:
            src_idx, raw_row = indexed_rows[pos]
            try:
                t = _normalize_row(ds, raw_row, hf_split)
            except Exception:
                continue
            if t.id in seen_ids:
                continue
            seen_ids.add(t.id)
            rec = {
                "id": t.id,
                "dataset": t.dataset,
                "prompt": t.prompt,
                "answer": t.answer,
                "meta": t.meta,
                "source_dataset": repo,
                "source_config": config,
                "source_split": hf_split,
                "source_index": int(src_idx),
                "source_id": str(raw_row.get("task_id", raw_row.get("_id", raw_row.get("id", t.id)))),
            }
            written.append(rec)
            if target is not None and len(written) >= target:
                break

        with dst.open("w", encoding="utf-8") as fh:
            for rec in written:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        info[split] = {
            "path": dst.name if sample_mode else str(dst),
            "source_dataset": repo,
            "source_config": config,
            "source_split": hf_split,
            "count": len(written),
            "source_indices": [r["source_index"] for r in written] if sample_mode else [written[0]["source_index"], written[-1]["source_index"]],
            "sha256": sha,
        }
        print(f"[load_datasets] {ds:<10s} {split:<5s} ({repo} [{hf_split}]) -> {len(written)} items", flush=True)
    return info


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Load full or sampled PolyMind benchmark datasets from HuggingFace or local CSV/JSONL")
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--datasets", nargs="+", default=list(BENCHMARKS))
    p.add_argument("--split", choices=["test", "train", "all"], default="test")
    p.add_argument("--train-limit", type=int, default=240)
    p.add_argument("--test-limit", type=int, default=164)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-manifest", action="store_true")
    p.add_argument("--local-file", type=Path, default=None)
    p.add_argument("--local-dataset", type=str, default="gsm8k")
    args = p.parse_args(argv)

    if args.local_file is not None:
        lim = None if args.full else args.test_limit
        res = load_from_local(args.local_file, args.local_dataset, args.out, "test" if args.split != "train" else "train", lim)
        print(json.dumps(res, indent=2))
        return

    splits = ["train", "test"] if args.split == "all" else [args.split]
    tr_lim = None if args.full else args.train_limit
    te_lim = None if args.full else args.test_limit
    manifest = {}
    for ds in args.datasets:
        manifest[ds] = download_benchmark(
            ds,
            args.out,
            splits=splits,
            train_limit=tr_lim,
            test_limit=te_lim,
            seed=args.seed,
            sample_mode=args.sample_manifest,
        )
    mf_name = "provenance_manifest.json" if args.sample_manifest else "manifest.json"
    (args.out / mf_name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[load_datasets] Manifest written to {args.out / mf_name}")


if __name__ == "__main__":
    main()
