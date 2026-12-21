#!/usr/bin/env python3
"""Analysis artifacts for the existence pilot (val-dev only, no val-test).

Writes results/peer-tree-exist/analysis.json with:
  * R-size task counts from CLEVR val-dev existence questions;
  * exact/GNN/baseline summaries for the 3 pilot seeds;
  * exact reliability by |R| and optimal-tree shape distribution;
  * existence accuracy (hybrid and D-v3 head) by |R| with bootstrap CIs.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ["ADTL_PEER_TREE_CAPSET"] = "exist"
import sys
sys.path.insert(0, str(ROOT / "src"))

from adtl.peer_tree.data import generate_instances, load_task_specs  # noqa: E402
from adtl.peer_tree.solver import exact_solve  # noqa: E402

QA = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
OUT = ROOT / "results/peer-tree-exist"


def bootstrap_ci(vals, seed=0, reps=2000):
    n = len(vals)
    if n == 0:
        return [None, None]
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return [means[int(0.025 * len(means))], means[int(0.975 * len(means))]]


def existence_accuracy():
    qa = {json.loads(l)["id"]: json.loads(l) for l in open(QA)}
    set_rows = {r["id"]: r for r in (json.loads(l) for l in open(ROOT / "temp_work/count-v2/e5-A06-set-diag/per_question.jsonl"))}
    head_rows = {r["id"]: r for r in (json.loads(l) for l in open(ROOT / "results/count-v2/e5-A06-new-eval/per_question.jsonl"))}
    hybrid = {i: head_rows[i] if set_rows[i]["execution_failed"] else set_rows[i] for i in set_rows}
    d3 = {}
    for l in open(ROOT / "temp_work/count-v2/D-teacher-v3-eval-round.jsonl"):
        r = json.loads(l)
        d3[r["qid"].split("#")[0]] = r
    out = {}
    for label, src in (("hybrid_set_head", hybrid), ("d_v3_head", d3)):
        out[label] = {}
        for name, pred in (
            ("R2", lambda q: len(q["R"]) == 2),
            ("R3", lambda q: len(q["R"]) == 3),
            ("R4_all4", lambda q: len(q["R"]) == 4),
            ("all_exist", lambda q: True),
        ):
            ids = [i for i, q in qa.items() if q["program"][-1]["function"] == "exist" and pred(q) and i in src]
            vals = [1 if src[i].get("correct") or src[i].get("pred") == src[i].get("label") else 0 for i in ids]
            out[label][name] = {
                "n": len(ids),
                "n_correct": int(sum(vals)),
                "accuracy": float(sum(vals) / len(vals)) if vals else None,
                "ci95": bootstrap_ci(vals),
            }
    return out


def main():
    specs = load_task_specs(QA, limit=None, seed=0)
    payload = {
        "split": "val-dev",
        "no_val_test": True,
        "task_counts": {
            "n_specs": len(specs),
            "by_R_size": dict(sorted(Counter(len(r) for r, _, _ in specs).items())),
            "root_counts": dict(Counter(r for _, r, _ in specs)),
        },
        "pilot": {},
        "optimal_topology": {},
        "existence_accuracy": existence_accuracy(),
    }
    per_seed = []
    for seed in (0, 1, 2):
        m = json.loads((OUT / f"seed{seed}/metrics.json").read_text())
        test = m["test_baselines"]
        g = m["gnn"]["test"]
        per_seed.append({
            "seed": seed,
            "exact": test["exact_mean"],
            "gnn": g["gnn_reliability"],
            "gnn_gap": g["mean_gap"],
            "star": test["star_opt_mean_infeasible_as_zero"],
            "chain": test["chain_opt_mean_infeasible_as_zero"],
            "random": test["random_feasible_mean"],
            "star_feasible": test["star_feasible_fraction"],
            "chain_feasible": test["chain_feasible_fraction"],
        })
        insts = generate_instances(QA, 1000, seed=seed, reliability_profile="exist_measured")
        test_insts = insts[850:]
        by_r = defaultdict(list)
        topo = Counter()
        for inst in test_insts:
            sol = exact_solve(inst, "any")
            by_r[len(inst.required)].append(sol.reliability)
            topo["star" if sol.is_star else ("chain" if sol.is_chain else "branched")] += 1
        payload["optimal_topology"][str(seed)] = {
            "test_n": len(test_insts),
            "shape_counts": dict(topo),
            "exact_by_R_size": {str(k): {"n": len(v), "mean": float(np.mean(v))} for k, v in sorted(by_r.items())},
        }
    payload["pilot"]["runs"] = per_seed
    payload["pilot"]["aggregate"] = {
        k: {"mean": float(np.mean([x[k] for x in per_seed])), "std": float(np.std([x[k] for x in per_seed], ddof=1))}
        for k in ("exact", "gnn", "gnn_gap", "star", "chain", "random", "star_feasible", "chain_feasible")
    }
    (OUT / "analysis.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
