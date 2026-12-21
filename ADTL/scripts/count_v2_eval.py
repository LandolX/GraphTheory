#!/usr/bin/env python3
"""Evaluate a D-v2 count reader on val-dev conditional count queries."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

import torch  # noqa: E402

from adtl.count_v2.data import FeatureStore, load_queries, majority_constants, summarize_accuracy  # noqa: E402
from adtl.count_v2.model import CountReader  # noqa: E402
from adtl.count_v2.train import evaluate_reader, predict_reader, resolve_device  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate D-v2 count reader")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-queries", default=None, help="optional: derive count/exist majority constants from train queries")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--per-query", action="store_true")
    ap.add_argument("--membership-decode", default="round", choices=["round", "threshold", "mode"],
                    help="D-v3 membership-to-count decoder")
    args = ap.parse_args(argv)
    queries = load_queries(args.queries)
    store = FeatureStore.load(args.features)
    queries = [q for q in queries if q["image_key"] in store]
    device = resolve_device(args.device)
    model = CountReader.load(args.checkpoint, device=device)
    majority = majority_constants(load_queries(args.train_queries)) if args.train_queries else None
    metrics = evaluate_reader(model, queries, store, batch_size=args.batch_size, device=device, majority=majority,
                              membership_decode=args.membership_decode)
    preds = predict_reader(model, queries, store, batch_size=args.batch_size, device=device,
                           membership_decode=args.membership_decode)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "stage": "count_v2_eval",
        "split": "val-dev",
        "count_source": "head",
        "checkpoint": str(args.checkpoint),
        "features": str(args.features),
        "queries": str(args.queries),
        "n": len(queries),
        "membership_decode": args.membership_decode,
        "majority_constants": majority,
        "metrics": metrics,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.per_query:
        with open(out.with_suffix(".jsonl"), "w", encoding="utf-8") as handle:
            for q, p in zip(queries, preds):
                handle.write(json.dumps({
                    "qid": q["qid"], "image_key": q["image_key"], "op": q["op"],
                    "label": q["label"], "pred": int(p), "R": q.get("R"),
                    "all4": set(q.get("R") or []) == {"color", "shape", "spatial", "count"},
                }, ensure_ascii=False) + "\n")
    sub = metrics.get("subsets", {})
    keys = ["all_final", "all4_final_count_exist", "all4_numeric_count", "all4_exist", "color_shape_spatial"]
    summary = {k: {kk: sub[k].get(kk) for kk in ("n", "accuracy", "majority_accuracy")} for k in keys if k in sub}
    print(json.dumps({"n": len(queries), "summary": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
