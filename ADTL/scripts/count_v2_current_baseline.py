#!/usr/bin/env python3
"""Current D (pre-D-v2) baseline on the same val-dev final count/exist subset.

Uses existing E5 query predictions (model outputs only) and QA labels; no new
model inference.  This is a diagnostic baseline for docs/31, not a new result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.count_v2.data import load_queries, majority_constants, summarize_accuracy  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-queries", required=True)
    ap.add_argument("--train-queries", required=True)
    ap.add_argument("--baseline-predictions", required=True, help="E5 query_predictions.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--e5-per-question", default=None, help="optional E5 per_question.jsonl for all4 overall")
    ap.add_argument("--qa-val-dev", default=str(ADTL_ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"))
    args = ap.parse_args(argv)
    val = load_queries(args.val_queries)
    train = load_queries(args.train_queries)
    majority = majority_constants(train)
    preds_by_qa = {}
    with open(args.baseline_predictions, "r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            preds_by_qa[rec["id"]] = rec
    rows = []
    missing = 0
    for q in val:
        node = len(q["program"]) - 1
        rec = preds_by_qa.get(q["qid"])
        if rec is None:
            missing += 1
            continue
        pred = rec.get("counts", {}).get(str(node)) if q["op"] == "count" else rec.get("exists", {}).get(str(node))
        if pred is None:
            missing += 1
            continue
        rows.append((q, int(pred)))
    metrics = summarize_accuracy([q for q, _ in rows], [p for _, p in rows], majority=majority)
    out = {
        "schema_version": 1,
        "stage": "current_D_baseline_on_Dv2_eval",
        "split": "val-dev",
        "count_source": "head",
        "baseline_predictions": args.baseline_predictions,
        "n_queries": len(val),
        "n_used": len(rows),
        "n_missing": missing,
        "majority_constants": majority,
        "metrics": metrics,
    }
    if args.e5_per_question:
        qa = {}
        with open(args.qa_val_dev, "r", encoding="utf-8") as handle:
            for line in handle:
                d = json.loads(line)
                qa[d["id"]] = d
        per = []
        with open(args.e5_per_question, "r", encoding="utf-8") as handle:
            for line in handle:
                d = json.loads(line)
                if set(d.get("R") or []) == {"color", "shape", "spatial", "count"}:
                    per.append(d)
        seen = 0
        train_prior = 0
        val_optimal = 0
        for d in per:
            q = qa[d["id"]]
            fn = q["program"][-1]["function"]
            if fn == "count":
                train_prior += int(str(q["answer"]) == str(majority["count"]))
                val_optimal += int(str(q["answer"]) == "1")
            elif fn == "exist":
                train_prior += int((str(q["answer"]).lower() == "yes") == (majority["exist"] == 1))
                val_optimal += int(str(q["answer"]).lower() == "no")
            elif fn in ("greater_than", "less_than", "equal_integer"):
                train_prior += int(str(q["answer"]).lower() == "no")
                val_optimal += int(str(q["answer"]).lower() == "no")
            seen += 1
        out["all4_overall"] = {
            "n": seen,
            "accuracy": sum(1 for d in per if d["correct"]) / max(seen, 1),
            "train_prior_majority": train_prior / max(seen, 1),
            "val_optimal_majority": val_optimal / max(seen, 1),
        }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_used": len(rows), "n_missing": missing, "metrics": metrics.get("subsets", {}).get("all4_final_count_exist", {}), "all4_overall": out.get("all4_overall")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
