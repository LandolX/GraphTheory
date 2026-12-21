#!/usr/bin/env python3
"""Plot the existence-only Budgeted Evidence Tree pilot (val-dev, no val-test)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/peer-tree-exist/analysis.json"
OUT = ROOT / "docs/figures/peer_tree_exist_pilot.png"


def main() -> None:
    a = json.loads(ANALYSIS.read_text())
    g = a["pilot"]["aggregate"]
    labels = ["Exact", "Star-opt", "Chain-opt", "Random", "GNN"]
    keys = ["exact", "star", "chain", "random", "gnn"]
    vals = [g[k]["mean"] for k in keys]
    errs = [g[k]["std"] for k in keys]
    colors = ["#2E7D32", "#C62828", "#EF6C00", "#6A1B9A", "#1565C0"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    ax.bar(labels, vals, yerr=errs, capsize=3, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("mean expected reliability (test)")
    ax.set_title("Existence pilot: exact graph search vs baselines and GNN", fontsize=10)
    ax.tick_params(axis="x", labelrotation=15, labelsize=9)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    by_r = {2: [], 3: [], 4: []}
    for seed in ("0", "1", "2"):
        for k, rec in a["optimal_topology"][seed]["exact_by_R_size"].items():
            by_r[int(k)].append(rec["mean"])
    rs = [2, 3, 4]
    rvals = [float(np.mean(by_r[r])) for r in rs]
    rerrs = [float(np.std(by_r[r], ddof=1)) for r in rs]
    rcolors = ["#3B82F6", "#8B5CF6", "#DC2626"]
    ax.bar([f"|R|={r}" for r in rs], rvals, yerr=rerrs, capsize=3, color=rcolors)
    for i, v in enumerate(rvals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_title("Exact reliability by number of required capabilities", fontsize=10)
    ax.set_ylabel("mean expected reliability")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Four capabilities: color / shape / spatial / existence  (val-dev; 1000 tasks × 3 seeds; measured profile)", fontsize=10.5)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
