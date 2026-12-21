#!/usr/bin/env python3
"""Pre-declared equal-weight ensemble for all4 existence (task-27).

Rule (primary, fixed before evaluation):
  - each spec produces an existence score for the final op=exist query;
  - models without membership_head use softmax(exist_logits)[yes];
  - models with membership_head (D-v3) use 1 - prod_objects(1 - sigmoid(membership_logit))
    (probability at least one object is selected by the program);
  - average scores equally across specs; threshold 0.5 -> yes.
No val labels are used to choose weights/threshold. val-dev only; no val-test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

import torch  # noqa: E402

from adtl.count_v2.data import FeatureStore, QueryCollator, load_queries  # noqa: E402
from adtl.count_v2.model import CountReader  # noqa: E402
from adtl.count_v2.train import _batch_to_device, resolve_device  # noqa: E402

ALL4 = {"color", "shape", "spatial", "count"}


def scores_for_spec(name, ckpt, features, queries, *, device="cuda", batch_size=256):
    store = FeatureStore.load(features)
    qs = [q for q in queries if q["image_key"] in store]
    model = CountReader.load(ckpt, device=device)
    model.eval()
    collator = QueryCollator()
    out = {}
    for start in range(0, len(qs), batch_size):
        chunk = qs[start:start + batch_size]
        batch = collator.collate(chunk, {"val-dev": store, "native-train": store, "probe": store})
        batch = _batch_to_device(batch, torch.device(device))
        with torch.no_grad():
            res = model(
                batch["feats"], batch["boxes"], batch["box_mask"],
                batch["program_func"], batch["program_val"], batch["program_mask"], batch["op"],
                geom=batch.get("geom"),
            )
        if res.get("membership_logits") is not None:
            p = torch.sigmoid(res["membership_logits"]) * batch["box_mask"].to(torch.float32)
            score = 1.0 - torch.prod(1.0 - p, dim=1)
            mode = "membership_union_prob"
        else:
            score = torch.softmax(res["exist_logits"].float(), dim=-1)[:, 1]
            mode = "exist_logit_prob"
        for q, s in zip(chunk, score.detach().cpu().tolist()):
            out[str(q["qid"])] = {"score": float(s), "mode": mode}
    return out, len(qs), len(queries), mode


def summarize(rows):
    def acc(rs):
        n = len(rs); c = sum(1 for r in rs if r["label"] == r["pred"])
        return {"n": n, "correct": c, "accuracy": (c / n if n else None)}
    return {
        "exist_all": acc(rows),
        "all4_exist": acc([r for r in rows if r["all4"]]),
        "exist_by_r_size": {str(k): acc([r for r in rows if r["r_size"] == k]) for k in (1, 2, 3, 4)},
        "all4_exist_by_gold": {"yes": acc([r for r in rows if r["all4"] and r["label"] == 1]), "no": acc([r for r in rows if r["all4"] and r["label"] == 0])},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Equal-weight exist ensemble (pre-declared)")
    ap.add_argument("--queries", default="temp_work/count-v2/queries-full-qa/val_queries.jsonl")
    ap.add_argument("--spec", action="append", required=True, help="name=checkpoint=features")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)
    specs = []
    for raw in args.spec:
        parts = raw.split("=")
        if len(parts) != 3:
            raise SystemExit(f"bad --spec {raw!r}; expected name=checkpoint=features")
        specs.append(parts)
    queries = [q for q in load_queries(args.queries) if q["op"] == "exist"]
    scores = {}
    info = {}
    for name, ckpt, features in specs:
        info[name], n_used, n_all, mode = scores_for_spec(name, ckpt, features, queries, device=args.device, batch_size=args.batch_size)
        scores[name] = info[name]
        print(f"[ensemble] {name} n_used={n_used}/{n_all} mode={mode}", flush=True)
    qids = [str(q["qid"]) for q in queries]
    missing = [q for q in qids if any(q not in scores[name] for name, _, _ in specs)]
    qids = [qid for qid in qids if qid not in missing]
    rows = []
    for q in queries:
        qid = str(q["qid"])
        if qid not in qids:
            continue
        per = {name: float(scores[name][qid]["score"]) for name, _, _ in specs}
        ens = sum(per.values()) / len(per)
        rows.append({
            "qid": qid, "label": int(q["label"]), "pred": int(ens >= args.threshold),
            "prob_yes": float(ens), "R": list(q.get("R") or []),
            "all4": set(q.get("R") or []) == ALL4, "r_size": len(set(q.get("R") or [])),
            "model_scores": per,
        })
    summary = summarize(rows)
    per_model = {}
    for name, _, _ in specs:
        rs = [{"label": int(q["label"]), "pred": int(scores[name][str(q["qid"])]["score"] >= args.threshold),
               "all4": set(q.get("R") or []) == ALL4, "r_size": len(set(q.get("R") or []))} for q in queries if str(q["qid"]) in qids]
        per_model[name] = summarize(rs)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1, "stage": "count_v2_exist_explore_ensemble",
        "rule": "equal-weight mean of per-model existence scores; non-membership=models use softmax(exist_logits)[yes]; membership models use 1-prod(1-sigmoid(membership)*mask); threshold 0.5; no label-based tuning",
        "specs": [{"name": n, "checkpoint": c, "features": f} for n, c, f in specs],
        "n_queries": len(rows), "missing_queries": len(missing), "threshold": args.threshold,
        "ensemble": summary, "per_model": per_model,
        "out_dir": str(out_dir),
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "per_query.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"ensemble": summary, "per_model": {k: {"all4_exist": v["all4_exist"], "exist_by_r_size": v["exist_by_r_size"]} for k, v in per_model.items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
