#!/usr/bin/env python3
"""Dump count/exist query predictions for E5 from a D-v2 count reader.

This is the Phase-3 bridge: E5 image predictions (color/shape/spatial) still
come from the target checkpoint's normal dump; count/exist query predictions
come from this reader.  It writes the same query_predictions.jsonl schema as
scripts/dump_e5_predictions.py, so eval_composite.py can consume the combined
prediction tables.  No GT capability labels are used.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

import torch  # noqa: E402

from adtl.count_v2.data import FeatureStore, image_key, condition_flags  # noqa: E402
from adtl.count_v2.model import CountReader  # noqa: E402
from adtl.count_v2.train import predict_reader, resolve_device  # noqa: E402
from adtl.e5.program_executor import build_query_spec  # noqa: E402


def build_queries(qa_path: str | Path, limit_questions: int | None = None) -> list[dict]:
    rows = []
    with open(qa_path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if limit_questions is not None and line_no >= int(limit_questions):
                break
            rec = json.loads(line)
            program = rec.get("program") or []
            qa_id = str(rec["id"])
            for node_index, node in enumerate(program):
                op = node.get("function")
                if op not in ("count", "exist"):
                    continue
                spec = build_query_spec(program, qa_id, op, node_index)
                query_program = list(spec.condition_program) + [
                    {"function": op, "inputs": [spec.condition_root], "value_inputs": []}
                ]
                rows.append({
                    "qid": f"{qa_id}#node{node_index}",
                    "qa_id": qa_id,
                    "node_index": int(node_index),
                    "image_key": image_key("val-dev", int(rec["image_index"])),
                    "image_index": int(rec["image_index"]),
                    "program": query_program,
                    "op": op,
                    "label": None,
                    "partition": "val-dev",
                    **condition_flags(query_program),
                })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Dump E5 count/exist query predictions from D-v2 reader")
    ap.add_argument("--checkpoint", required=True, help="D-v2 reader.pt")
    ap.add_argument("--features", required=True, help="val-dev feature cache from target checkpoint")
    ap.add_argument("--qa-file", default=str(ADTL_ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--image-predictions", default=None, help="optional: copy target image_predictions.jsonl into out-dir")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit-questions", type=int, default=None)
    ap.add_argument("--membership-decode", default="round", choices=["round", "threshold", "mode"],
                    help="D-v3 membership-to-count decoder")
    ap.add_argument("--final", action="store_true", help="only needed for val-test; never used in development")
    args = ap.parse_args(argv)
    qa_path = Path(args.qa_file)
    if qa_path.name == "qa_val_test.jsonl" and not args.final:
        print("ERROR: val-test query dump requires explicit --final; development uses val-dev.", file=sys.stderr)
        return 2
    if qa_path.name not in ("qa_val_dev.jsonl", "qa_val_test.jsonl"):
        print("ERROR: only qa_val_dev.jsonl or qa_val_test.jsonl are allowed.", file=sys.stderr)
        return 2
    split = "val-dev" if qa_path.name == "qa_val_dev.jsonl" else "val-test"
    # The feature cache is built with image_key(partition,...); val-test is not available in Phase 0.
    if split != "val-dev":
        print("ERROR: Phase 0 feature caches are val-dev only; val-test not used.", file=sys.stderr)
        return 2
    queries = build_queries(qa_path, args.limit_questions)
    store = FeatureStore.load(args.features)
    missing_keys = sorted({q["image_key"] for q in queries if q["image_key"] not in store})
    if missing_keys:
        print(f"ERROR: feature cache missing {len(missing_keys)} images, e.g. {missing_keys[:5]}", file=sys.stderr)
        return 2
    device = resolve_device(args.device)
    model = CountReader.load(args.checkpoint, device=device)
    preds = predict_reader(model, queries, store, batch_size=args.batch_size, device=device,
                           membership_decode=args.membership_decode)
    grouped = defaultdict(lambda: {"counts": {}, "exists": {}})
    for q, pred in zip(queries, preds):
        qa_id = q["qa_id"]
        node = q["node_index"]
        if q["op"] == "count":
            grouped[qa_id]["counts"][str(node)] = int(pred)
        else:
            grouped[qa_id]["exists"][str(node)] = bool(int(pred))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "query_predictions.jsonl"
    with open(out_path, "w", encoding="utf-8") as handle:
        for qa_id in sorted(grouped, key=lambda x: int(x.split(":")[1]) if ":" in x and x.split(":")[1].isdigit() else x):
            handle.write(json.dumps({"id": qa_id, **grouped[qa_id]}, ensure_ascii=False) + "\n")
    if args.image_predictions:
        shutil.copyfile(args.image_predictions, out_dir / "image_predictions.jsonl")
    manifest = {
        "schema_version": 1,
        "stage": "count_v2_e5_query_dump",
        "split": split,
        "checkpoint": str(args.checkpoint),
        "features": str(args.features),
        "qa_file": str(qa_path),
        "n_query_nodes": len(queries),
        "n_qa_rows": len(grouped),
        "image_predictions_copied": bool(args.image_predictions),
        "membership_decode": args.membership_decode,
        "note": "count/exist query predictions from D-v2 reader; image color/shape/spatial must come from the same target checkpoint separately",
        "final": bool(args.final),
    }
    (out_dir / "count_v2_query_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
