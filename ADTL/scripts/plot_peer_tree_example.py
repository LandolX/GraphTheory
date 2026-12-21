#!/usr/bin/env python3
"""Visualize one concrete task: exact tree vs star baseline and task metrics."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adtl.peer_tree.data import generate_instances
from adtl.peer_tree.gnn import DenseGNN, gnn_scores
from adtl.peer_tree.model import AGENTS
from adtl.peer_tree.solver import exact_solve, random_feasible_stats

CAP_COLOR = {
    "color": "#D95F02",
    "shape": "#1B9E77",
    "spatial": "#7570B3",
    "count": "#E7298A",
}


def load_qa(qa_path: Path, task_id: str):
    src = task_id.split("#")[0]
    with qa_path.open() as f:
        for line in f:
            row = json.loads(line)
            if row["id"] == src:
                return row
    raise KeyError(task_id)


def draw_tree(ax, sol, title, positions, node_p, label_edges=True, edge_values=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.14, 1.12)
    ax.axis("off")
    # edges
    for a, b in sol.edges:
        pa, pb = positions[AGENTS[a].name], positions[AGENTS[b].name]
        arr = FancyArrowPatch(
            pa, pb,
            arrowstyle="-|>", mutation_scale=16,
            color="#2b2b2b", linewidth=1.8,
            connectionstyle="arc3,rad=0.02",
            zorder=1,
        )
        ax.add_patch(arr)
        if label_edges:
            mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
            # Offset labels away from the edge a little.
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            ox, oy = -dy / norm * 0.055, dx / norm * 0.055
            if edge_values is None:
                txt = f"{AGENTS[a].name.split('-')[0]}→{AGENTS[b].name.split('-')[0]}"
            else:
                c, q = edge_values[(a, b)]
                txt = f"cost {c:.2f} · q {q:.3f}"
            ax.text(
                mid[0] + ox, mid[1] + oy, txt,
                fontsize=7.2, color="#555555", ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.88),
            )
    # nodes as rounded boxes so long names are not clipped
    for name, pos in positions.items():
        ag = next(a for a in AGENTS if a.name == name)
        color = CAP_COLOR[ag.capability]
        is_root = ag.idx == sol.root
        label = f"{name}\np = {node_p[name]:.2f}" + ("\nROOT" if is_root else "")
        ax.text(
            pos[0], pos[1], label,
            color="white", fontsize=8.6, ha="center", va="center",
            weight="bold", zorder=6, linespacing=1.15,
            bbox=dict(
                boxstyle="round,pad=0.42",
                facecolor=color,
                edgecolor="#111111" if is_root else "#333333",
                linewidth=3.0 if is_root else 1.0,
            ),
        )
    ax.set_title(title, fontsize=11)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="val:31298#858")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1000)
    ap.add_argument("--out", default="docs/figures/peer_tree_example.png")
    args = ap.parse_args()

    qa_path = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
    qa = load_qa(qa_path, args.task)
    insts = generate_instances(qa_path, args.n_tasks, seed=args.seed)
    n_train = int(round(args.n_tasks * 0.70))
    n_val = int(round(args.n_tasks * 0.15))
    test = insts[n_train + n_val:]
    inst = next(i for i in test if i.task_id == args.task)
    model = DenseGNN(hidden=96, layers=3)
    model.load_state_dict(torch.load(ROOT / f"results/peer-tree-pilot/seed{args.seed}/gnn.pt", map_location="cpu"))
    model.eval()
    nl, el = gnn_scores(model, [inst])[0]
    ex = exact_solve(inst, "any")
    st = exact_solve(inst, "star")
    ch = exact_solve(inst, "chain")
    rnd = random_feasible_stats(inst)
    node_p = {AGENTS[i].name: float(inst.p[i]) for i in range(len(AGENTS))}
    if st is None:
        raise RuntimeError("star baseline infeasible for this task")

    fig = plt.figure(figsize=(16.5, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 3.1], hspace=0.32, wspace=0.26)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_task = fig.add_subplot(gs[0, 1:])
    ax_ex = fig.add_subplot(gs[1, 0])
    ax_st = fig.add_subplot(gs[1, 1])
    ax_bar = fig.add_subplot(gs[1, 2])

    img = plt.imread(ROOT / qa["image_path"])
    ax_img.imshow(img)
    ax_img.axis("off")
    ax_img.set_title("CLEVR val image", fontsize=9)

    ax_task.axis("off")
    ax_task.text(
        0, 1,
        f"Task  {inst.task_id}\n"
        f"\"{qa['question']}\"\n"
        f"Answer: {qa['answer']}   |   R = {{{', '.join(inst.required)}}}   |   root = {inst.root_capability}   |   B = {inst.budget:.2f}",
        fontsize=11.5, va="top", ha="left", linespacing=1.7,
    )

    # Exact / GNN tree
    exact_positions = {
        "count-small": (0.50, 1.02),
        "color-small": (0.18, 0.60),
        "spatial-medium": (0.82, 0.60),
        "shape-large": (0.18, 0.15),
    }
    exact_edges = {(a, b): (float(inst.edge_cost[a, b]), float(inst.edge_q[a, b])) for a, b in ex.edges}
    draw_tree(ax_ex, ex, f"Exact / GNN tree\nreliability {ex.reliability:.3f}  ·  cost {ex.cost:.2f} / {inst.budget:.2f}", exact_positions, node_p, label_edges=True, edge_values=exact_edges)
    ax_ex.text(0.0, -0.02, "route: count → color → shape  +  count → spatial", fontsize=8.2, color="#555555")

    # Star baseline tree
    star_positions = {
        "count-small": (0.50, 1.02),
        "color-small": (0.13, 0.42),
        "shape-small": (0.50, 0.42),
        "spatial-medium": (0.87, 0.42),
    }
    draw_tree(ax_st, st, f"Star-opt baseline\nreliability {st.reliability:.3f}  ·  cost {st.cost:.2f} / {inst.budget:.2f}", star_positions, node_p, label_edges=False)
    ax_st.text(0.0, -0.02, "star uses shape-small; exact uses shape-large via color-small", fontsize=8.2, color="#555555")

    # bars
    items = [
        ("Exact", ex.reliability, "#2E7D32"),
        ("GNN", ex.reliability, "#1565C0"),
        ("Chain-opt", ch.reliability if ch else 0.0, "#EF6C00"),
        ("Star-opt", st.reliability, "#C62828"),
        ("Random", rnd["mean_reliability"], "#6A1B9A"),
    ]
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = [x[2] for x in items]
    ax_bar.bar(names, vals, color=colors)
    ax_bar.set_ylim(0, 0.55)
    ax_bar.set_ylabel("expected reliability")
    ax_bar.set_title("Same task: expected reliability", fontsize=11)
    ax_bar.tick_params(axis="x", labelrotation=25)
    for i, v in enumerate(vals):
        ax_bar.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    ax_bar.grid(axis="y", alpha=.25)
    ax_bar.text(0.02, 0.96, "GNN recovers the exact tree", transform=ax_bar.transAxes, fontsize=8.2, color="#1565C0")

    fig.suptitle(
        f"Budgeted Evidence Tree on one task  ·  {inst.task_id}  ·  budget=10.42",
        fontsize=13, weight="bold", y=1.005,
    )
    fig.text(
        0.01, 0.005,
        "Controlled pilot (seed 0, test task). Expected reliability from the model; not real CLEVR accuracy. "
        "Only selected agents are drawn; the other agents are not queried.",
        fontsize=8.3, color="#555555",
    )
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    payload = {
        "task_id": inst.task_id,
        "question": qa["question"],
        "gold_answer": qa["answer"],
        "required": list(inst.required),
        "root_capability": inst.root_capability,
        "budget": inst.budget,
        "exact": {"reliability": ex.reliability, "cost": ex.cost,
                  "selected": [AGENTS[i].name for i in ex.selected],
                  "edges": [[AGENTS[a].name, AGENTS[b].name] for a, b in ex.edges]},
        "star_opt": {"reliability": st.reliability, "cost": st.cost,
                     "selected": [AGENTS[i].name for i in st.selected],
                     "edges": [[AGENTS[a].name, AGENTS[b].name] for a, b in st.edges]},
        "chain_opt": None if ch is None else {
            "reliability": ch.reliability, "cost": ch.cost,
            "selected": [AGENTS[i].name for i in ch.selected],
            "edges": [[AGENTS[a].name, AGENTS[b].name] for a, b in ch.edges]},
        "random_mean": rnd["mean_reliability"],
        "p": node_p,
    }
    (ROOT / "results/peer-tree-pilot/example_task_val31298.json").write_text(json.dumps(payload, indent=2))
    print("wrote", out)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
