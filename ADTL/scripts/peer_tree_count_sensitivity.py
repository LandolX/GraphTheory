#!/usr/bin/env python3
"""Sensitivity of BET expected reliability to count-agent accuracy.

No new model is trained/evaluated here: this is a *what-if* analysis using the
E1-calibrated A/B/C reliabilities and varying the count-capability p.  It makes
explicit how much the absolute pilot reliability depends on the count model.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adtl.peer_tree.data import generate_instances
from adtl.peer_tree.model import AGENTS
from adtl.peer_tree.solver import exact_solve


def main() -> None:
    qa = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
    insts = generate_instances(qa, 1000, seed=0, reliability_profile="e1")
    test = insts[850:]
    targets = [0.625, 0.75, 0.85, 0.90, 0.95]
    rows = []
    for target in targets:
        all_rels = []
        count_rels = []
        for inst in test:
            p = inst.p.copy()
            for i, ag in enumerate(AGENTS):
                if ag.capability == "count":
                    p[i] = target
            inst2 = replace(inst, p=p)
            sol = exact_solve(inst2, "any")
            all_rels.append(sol.reliability)
            if "count" in inst.required:
                count_rels.append(sol.reliability)
        rows.append(
            {
                "count_p": target,
                "mean_all_test": float(np.mean(all_rels)),
                "mean_count_tasks": float(np.mean(count_rels)),
                "n_count_tasks": len(count_rels),
            }
        )
    out = ROOT / "results/peer-tree-pilot/count_sensitivity.json"
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
