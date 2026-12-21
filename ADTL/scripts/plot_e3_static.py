#!/usr/bin/env python3
"""Plot the current E3 static-topology results (3 seeds; descriptive only).

Reads the real local mirrors under results/e3/seed{0,1,2} and writes
docs/figures/e3_static_topology_summary.png. No GPU, no data/model changes.

The figure intentionally shows the *executed* one-shot static plans, because
the current path/chain plans do not reuse edges (R3/R4 are empty). This is a
display of the existing E3 runs, not a new experiment.
"""
from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.ticker import MultipleLocator

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

METHODS = ["none", "path", "chain", "star", "cycle", "random", "complete"]
CAPS = ["color", "shape", "spatial", "count"]
CAP_NAME = {"color": "color", "shape": "shape", "spatial": "spatial", "count": "count"}
NODE_CAP = {"A": "color", "B": "shape", "C": "spatial", "D": "count"}
NODE_POS = {"A": (0.0, 1.0), "B": (1.0, 1.0), "C": (1.0, 0.0), "D": (0.0, 0.0)}
NODE_COLOR = {"A": "#E45756", "B": "#4C78A8", "C": "#54A24B", "D": "#F58518"}
BAR_COLOR = {
    "none": "#9E9E9E",
    "path": "#4C78A8",
    "chain": "#72B7B2",
    "star": "#F58518",
    "cycle": "#54A24B",
    "random": "#B279A2",
    "complete": "#E45756",
}
PLAN_LABELS = {
    "none": ("none", "0 edges · 0/4 active rounds"),
    "path": ("path / chain", "3 edges · 2/4 active rounds\n(R3/R4 empty; one-shot)"),
    "star": ("star", "3 edges · 3/4 active rounds"),
    "cycle": ("cycle", "4 edges · 2/4 active rounds"),
    "random": ("random (seed0)", "4 edges (5 executions) · 4/4 active rounds\n(plan varies by seed)"),
    "complete": ("complete", "6 edges · 3/4 active rounds\n(unbounded; B=4 ignored)"),
}


def load_data():
    per_seed = {m: [] for m in METHODS}
    cap_seed = {m: {c: [] for c in CAPS} for m in METHODS}
    plans = {}
    edges = {}
    for m in METHODS:
        for s in range(3):
            d = json.loads((ROOT / "results" / "e3" / f"seed{s}" / m / "metrics.json").read_text())
            per_seed[m].append(float(d["metrics"]["mean_accuracy"]))
            for c in CAPS:
                cap_seed[m][c].append(float(d["metrics"]["capability_accuracy"][c]))
            if s == 0:
                plans[m] = json.loads(
                    (ROOT / "results" / "e3" / f"seed{s}" / m / "plan.json").read_text()
                )["rounds"]
                edges[m] = d["edges"]
    return per_seed, cap_seed, plans, edges


def draw_plan(ax, edges, method):
    ax.set_xlim(-0.36, 1.36)
    ax.set_ylim(-0.88, 1.30)
    ax.set_aspect("equal")
    ax.axis("off")
    for u, v in sorted({tuple(sorted(e)) for e in edges}):
        x1, y1 = NODE_POS[u]
        x2, y2 = NODE_POS[v]
        ax.plot([x1, x2], [y1, y2], color="#6B7280", lw=2.0, zorder=1, solid_capstyle="round")
    for n, (x, y) in NODE_POS.items():
        ax.add_patch(Circle((x, y), 0.17, facecolor=NODE_COLOR[n], edgecolor="white", lw=1.2, zorder=3))
        ax.text(x, y, n, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=4)
    title, note = PLAN_LABELS[method]
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=4)
    ax.text(
        0.5, -0.44, note, ha="center", va="top", fontsize=7.8,
        color="#333333", linespacing=1.25, transform=ax.transData,
    )


def main():
    per_seed, cap_seed, plans, edges = load_data()
    means = {m: statistics.mean(per_seed[m]) for m in METHODS}
    stds = {m: statistics.stdev(per_seed[m]) for m in METHODS}
    cap_vals = np.array([[statistics.mean(cap_seed[m][c]) for c in CAPS] for m in METHODS])

    fig = plt.figure(figsize=(16, 12.3), dpi=170)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.12, 1.72], hspace=0.30, wspace=0.22,
        left=0.075, right=0.975, top=0.855, bottom=0.205,
    )

    fig.suptitle("Cross-group distillation (E3 static topologies): current results (n=3 seeds)", fontsize=17.5, fontweight="bold", y=0.965)
    fig.text(
        0.5, 0.936,
        "E3 mean_accuracy (4 capabilities × 4 experts); error bars ±1 SD; dots = seeds. All edges are cross-group; "
        "K=4 support + probe KD; head scope. Edge/round/assignment not matched; descriptive only.",
        ha="center", va="center", fontsize=10.2, color="#444444",
    )

    # A. executed plan schematics (path and chain are identical in all three seeds)
    gs_top = gs[0, :].subgridspec(1, 6, wspace=0.10)
    for i, m in enumerate(["none", "path", "star", "cycle", "random", "complete"]):
        ax = fig.add_subplot(gs_top[0, i])
        plan = plans[m] if m != "path" else plans["path"]
        ed = [
            (str(e[0]).split("-")[0], str(e[1]).split("-")[0])
            for r in plan for e in r
        ]
        draw_plan(ax, ed, m)
    fig.text(
        0.075, 0.902,
        "A. Executed cross-group static plans (seed0; path/chain merged). "
        "A=color, B=shape, C=spatial, D=count; edges = distinct edges used.",
        ha="left", va="top", fontsize=9.8, fontweight="bold",
    )

    # B. primary metric bars with seeds
    axb = fig.add_subplot(gs[1, 0])
    x = np.arange(len(METHODS))
    for i, m in enumerate(METHODS):
        axb.bar(
            x[i], means[m], width=0.72, color=BAR_COLOR[m],
            edgecolor="white", linewidth=0.8,
            hatch="//" if m == "complete" else None,
            zorder=2,
        )
    axb.errorbar(
        x, [means[m] for m in METHODS], yerr=[stds[m] for m in METHODS],
        fmt="none", ecolor="#222222", elinewidth=1.3, capsize=4, zorder=4,
    )
    offsets = np.array([-0.13, 0.0, 0.13])
    for i, m in enumerate(METHODS):
        axb.scatter(x[i] + offsets, per_seed[m], s=15, color="#222222", zorder=5, linewidths=0)
    base = means["none"]
    axb.axhline(base, color="#777777", lw=1.0, ls="--", zorder=1)
    for i, m in enumerate(METHODS):
        top = means[m] + stds[m] + 0.012
        axb.text(x[i], top, f"{means[m]:.3f}", ha="center", va="bottom", fontsize=8.8, color="#222222")
    axb.set_xticks(x)
    axb.set_xticklabels(
        [
            "none\n0e · 0r", "path\n3e · 2r", "chain\n3e · 2r", "star\n3e · 3r",
            "cycle\n4e · 2r", "random\n4e · 4r", "complete*\n6e · 3r",
        ],
        fontsize=8.7,
    )
    axb.set_ylim(0.42, 0.735)
    axb.yaxis.set_major_locator(MultipleLocator(0.05))
    axb.set_ylabel("E3 mean_accuracy", fontsize=9.5)
    axb.set_title("B. 3-seed mean (error bars ±1 SD; dots = seeds)", fontsize=12.0, fontweight="bold", pad=8)
    axb.grid(axis="y", color="#E5E7EB", lw=0.7, zorder=0)
    axb.set_axisbelow(True)
    for s in ["top", "right"]:
        axb.spines[s].set_visible(False)
    axb.text(
        0.008, 0.985,
        "dashed = none baseline (.4524)\nvs none: p_perm=0.25 (exact), Holm=1.0\n3 seeds → descriptive only; no significance claim",
        ha="left", va="top", fontsize=8.2, color="#555555", transform=axb.transAxes,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#DDDDDD", alpha=0.9),
    )
    axb.text(0.99, 0.995, "* complete is unbounded (6 edges; B=4 ignored)", ha="right", va="top", fontsize=8.2, color="#555555", transform=axb.transAxes)

    # C. capability heatmap
    axc = fig.add_subplot(gs[1, 1])
    im = axc.imshow(cap_vals, aspect="auto", cmap="YlGnBu", vmin=0.30, vmax=0.98)
    axc.set_xticks(range(len(CAPS)))
    axc.set_xticklabels([CAP_NAME[c] for c in CAPS], fontsize=9.8)
    axc.set_yticks(range(len(METHODS)))
    axc.set_yticklabels(METHODS, fontsize=9.5)
    axc.set_title("C. Per-capability accuracy (3-seed mean)", fontsize=12.0, fontweight="bold", pad=8)
    for i in range(len(METHODS)):
        for j in range(len(CAPS)):
            v = cap_vals[i, j]
            axc.text(
                j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.8,
                color="white" if v > 0.74 else "#111111",
            )
    axc.set_xticks(np.arange(-0.5, len(CAPS), 1), minor=True)
    axc.set_yticks(np.arange(-0.5, len(METHODS), 1), minor=True)
    axc.grid(which="minor", color="white", lw=1.2)
    axc.tick_params(which="minor", bottom=False, left=False)
    axc.set_xlabel("capability", fontsize=9.5)
    cbar = fig.colorbar(im, ax=axc, fraction=0.046, pad=0.035)
    cbar.ax.tick_params(labelsize=8.5)
    cbar.set_label("capability accuracy", fontsize=9)

    footnote = (
        "Data: results/e3/seed{0,1,2}; E6 summary (2026-12-19 re-review). n=3 seeds; E3 mean_accuracy is not the E5 per-expert all4 composite. e = distinct edges; r = active rounds (with at least one edge).\n"
        "Plans: path/chain execute only R1 {A-B,C-D} and R2 {B-C}; R3/R4 are empty and edges are never reused. star has 3 active rounds; cycle 2; random 4 (seed0: 5 executions / 4 distinct edges); complete uses 6 edges (unbounded).\n"
        "Confounds: path/star both use 3 distinct edges but differ in active rounds; star's hub is fixed as A-color. In seed0, color contributes about 0.071 (~83%) of the star−path mean gap. This figure does not support 'star is optimal' or 'the path hypothesis is refuted'.\n"
        "Statistics: paired sign-flip across 3 seeds has minimum p=0.25; vs none, p_perm=0.25 (exact), Holm=1.0; descriptive/exploratory only."
    )
    fig.text(0.075, 0.145, footnote, ha="left", va="top", fontsize=8.1, color="#333333", linespacing=1.35)

    out_dir = ROOT / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "e3_static_topology_summary.png"
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
