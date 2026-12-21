#!/usr/bin/env python3
"""Aggregate peer-tree pilot metrics across seeds/configs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/peer-tree-pilot"


def load_runs(base: Path | None = None) -> List[Dict[str, object]]:
    base = Path(base) if base is not None else BASE
    runs = []
    for p in sorted(base.glob("*/metrics.json")):
        m = json.loads(p.read_text())
        b = m["test_baselines"]
        g = m.get("gnn", {}).get("test", {})
        cfg = m["config"]
        runs.append(
            {
                "run": p.parent.name,
                "n_tasks": cfg["n_tasks"],
                "seed": cfg["seed"],
                "profile": cfg.get("reliability_profile", "controlled"),
                "exact": b["exact_mean"],
                "star": b["star_opt_mean_infeasible_as_zero"],
                "chain": b["chain_opt_mean_infeasible_as_zero"],
                "random": b["random_feasible_mean"],
                "gnn": g.get("gnn_reliability"),
                "gnn_gap": g.get("mean_gap"),
                "star_feasible": b["star_feasible_fraction"],
                "chain_feasible": b["chain_feasible_fraction"],
                "exact_star_common": b["exact_minus_star_on_common"],
                "exact_chain_common": b["exact_minus_chain_on_common"],
            }
        )
    return runs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Aggregate peer-tree pilot metrics")
    ap.add_argument("--base", default=str(BASE))
    args = ap.parse_args(argv)
    base = Path(args.base)
    runs = load_runs(base)
    # Group by (profile, n_tasks) for the multi-seed aggregate.
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in runs:
        groups.setdefault((r["profile"], r["n_tasks"]), []).append(r)

    summary = {"runs": runs, "groups": []}
    for key, items in sorted(groups.items()):
        profile, n = key
        rec = {"profile": profile, "n_tasks": n, "n_runs": len(items)}
        for k in ["exact", "star", "chain", "random", "gnn", "gnn_gap", "star_feasible", "chain_feasible", "exact_star_common", "exact_chain_common"]:
            vals = [float(x[k]) for x in items if x[k] is not None]
            if vals:
                rec[k + "_mean"] = float(np.mean(vals))
                rec[k + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary["groups"].append(rec)

    out = base / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["groups"], indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
