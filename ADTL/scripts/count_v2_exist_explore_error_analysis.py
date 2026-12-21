#!/usr/bin/env python3
"""Error-bucket analysis for all4 existence predictions (val-dev only).

Accepts a per-query JSONL with fields qid,label,pred,op,R,all4 (count_v2_eval --per-query)
and the val queries JSONL. No GPU, no val-test, no production changes.
"""
from __future__ import annotations
import argparse, json, collections
from pathlib import Path

COLOR = {"filter_color", "query_color", "same_color", "equal_color"}
SHAPE = {"filter_shape", "query_shape", "same_shape", "equal_shape"}
RELATE = {"relate"}
SIZE_MAT = {"filter_size", "filter_material", "query_size", "query_material", "same_size", "same_material"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--queries", default="temp_work/count-v2/queries-full-qa/val_queries.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    qs = {str(q["qid"]): q for q in (json.loads(l) for l in open(args.queries) if l.strip())}
    rows = [json.loads(l) for l in open(args.predictions) if l.strip()]
    def enrich(r):
        q = qs.get(str(r.get("qid", "")))
        if q is None: return r
        funcs = [n["function"] for n in q.get("program", [])]
        vals = [v for n in q.get("program", []) for v in n.get("value_inputs", [])]
        r = dict(r)
        r["_funcs"] = funcs
        r["_has_color"] = bool(set(funcs) & COLOR)
        r["_has_shape"] = bool(set(funcs) & SHAPE)
        r["_has_relate"] = bool(set(funcs) & RELATE)
        r["_has_size_material"] = bool(set(funcs) & SIZE_MAT)
        r["_rels"] = [v for n in q.get("program", []) if n["function"] == "relate" for v in n.get("value_inputs", [])]
        r["_has_more_than_one_relate"] = sum(f == "relate" for f in funcs) > 1
        return r
    rows = [enrich(r) for r in rows]
    all4 = [r for r in rows if set(r.get("R") or []) == {"color", "shape", "spatial", "count"}]
    def acc(rs):
        n = len(rs); c = sum(1 for r in rs if r["label"] == r["pred"])
        return {"n": n, "correct": c, "accuracy": (c / n if n else None)}
    def bucket(rs, keyfn):
        out = {}
        groups = collections.defaultdict(list)
        for r in rs:
            k = keyfn(r)
            if isinstance(k, list):
                for kk in k: groups[kk].append(r)
            else:
                groups[k].append(r)
        for k, v in sorted(groups.items(), key=lambda kv: str(kv[0])):
            out[str(k)] = acc(v)
        return out
    all4_exist = [r for r in all4 if r.get("op", "exist") == "exist"]
    summary = {
        "predictions": args.predictions,
        "queries": args.queries,
        "n_rows": len(rows),
        "all4_exist": acc(all4_exist),
        "all4_all": acc(all4),
        "exist_all": acc([r for r in rows if r.get("op", "exist") == "exist"]),
        "all4_exist_by_gold": bucket(all4_exist, lambda r: "yes" if r["label"] == 1 else "no"),
        "all4_exist_confusion": {
            "tp": sum(1 for r in all4_exist if r["label"] == 1 and r["pred"] == 1),
            "fn": sum(1 for r in all4_exist if r["label"] == 1 and r["pred"] == 0),
            "fp": sum(1 for r in all4_exist if r["label"] == 0 and r["pred"] == 1),
            "tn": sum(1 for r in all4_exist if r["label"] == 0 and r["pred"] == 0),
        },
        "all4_exist_by_R": bucket(all4_exist, lambda r: "+".join(r.get("R") or [])),
        "all4_exist_by_relation": bucket(all4_exist, lambda r: r.get("_rels") or ["<none>"]),
        "all4_exist_by_has_color": bucket(all4_exist, lambda r: r.get("_has_color")),
        "all4_exist_by_has_shape": bucket(all4_exist, lambda r: r.get("_has_shape")),
        "all4_exist_by_has_relate": bucket(all4_exist, lambda r: r.get("_has_relate")),
        "all4_exist_by_has_size_material": bucket(all4_exist, lambda r: r.get("_has_size_material")),
        "all4_exist_by_multi_relate": bucket(all4_exist, lambda r: r.get("_has_more_than_one_relate")),
        "all4_exist_by_gold_and_relation": bucket(all4_exist, lambda r: f"gold={'yes' if r['label']==1 else 'no'}|rel={','.join(r.get('_rels') or ['<none>'])}"),
        "all4_exist_by_gold_and_size_material": bucket(all4_exist, lambda r: f"gold={'yes' if r['label']==1 else 'no'}|sm={r.get('_has_size_material')}"),
    }
    # error examples for manual inspection
    errs = [r for r in all4_exist if r["label"] != r["pred"]]
    summary["n_errors"] = len(errs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k in ("all4_exist", "all4_exist_by_gold", "all4_exist_confusion", "n_errors", "all4_exist_by_has_relate", "all4_exist_by_relation", "all4_exist_by_gold_and_size_material")}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
