#!/usr/bin/env python3
"""Illustrative color-root BET task: 'What color is the block right of the red cylinder...?'

This is a 3-capability task (color + shape + spatial; no existence required) used
to show the tree mechanics.  It is NOT one of the 6,664 existence-only benchmark
tasks; p uses E1-calibrated A/B/C reliabilities and edge q is retained.  The
answer owner is color; the tree can route through spatial to avoid a low-q edge.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["ADTL_PEER_TREE_CAPSET"] = "exist"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from adtl.peer_tree.data import make_instance  # noqa: E402
from adtl.peer_tree.model import AGENTS  # noqa: E402
from adtl.peer_tree.solver import exact_solve, random_feasible_stats  # noqa: E402
from plot_peer_tree_example import draw_tree, load_qa  # noqa: E402

QA = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
TASK = "val:4563"
REQUIRED = ("color", "shape", "spatial")
ROOT_CAP = "color"


def main() -> None:
    qa = load_qa(QA, TASK)
    exec_exact_path = ROOT / "results/peer-tree-execution/val4563.json"
    exec_star_path = ROOT / "results/peer-tree-execution/val4563-star.json"
    exec_gnn_path = ROOT / "results/peer-tree-execution/val4563-gnn.json"
    exec_exact = json.loads(exec_exact_path.read_text()) if exec_exact_path.is_file() else None
    exec_star = json.loads(exec_star_path.read_text()) if exec_star_path.is_file() else None
    exec_gnn = json.loads(exec_gnn_path.read_text()) if exec_gnn_path.is_file() else None
    gnn_metrics_path = ROOT / "results/peer-tree-color-gnn/seed0/metrics.json"
    gnn_metrics = json.loads(gnn_metrics_path.read_text()) if gnn_metrics_path.is_file() else None
    executed_note = ""
    executed_caption = ""
    exec_for_note = exec_gnn or exec_exact
    if exec_for_note and not exec_for_note.get("execution_failed"):
        prefix = "SLM-1.5B → R → GNN tree" if exec_for_note is exec_gnn else "exact tree"
        executed_note = (
            f"\nExecuted ({prefix}): answer = {exec_for_note.get('answer')}  ·  gold = {qa['answer']}  ·  "
            f"correct = {exec_for_note.get('correct')}"
        )
        gnn_part = ""
        if exec_gnn and gnn_metrics:
            test = gnn_metrics.get("test", {})
            gnn_part = (
                f" Color-root GNN test expected reliability {test.get('gnn_reliability', 0):.4f} vs exact "
                f"{test.get('exact_reliability', 0):.4f} (gap {test.get('mean_gap', 0):.5f}); holdout selects the exact tree. "
            )
        executed_caption = (
            f"Full chain on val:4563 (GPU): SLM-1.5B → R={{{', '.join(exec_gnn.get('required', []))}}} "
            f"(raw required_capabilities omitted shape; R repaired from its own steps) → GNN tree → real E1 checkpoints → "
            f"answer {exec_gnn.get('answer') if exec_gnn else exec_for_note.get('answer')} "
            f"(correct={exec_gnn.get('correct') if exec_gnn else exec_for_note.get('correct')}); star-opt also answered "
            f"{exec_star.get('answer') if exec_star else 'n/a'}.\n"
            + gnn_part
        )
    inst = make_instance(TASK + "#illustrative", REQUIRED, ROOT_CAP, np.random.default_rng(0), reliability_profile="e1")
    ex = exact_solve(inst, "any")
    st = exact_solve(inst, "star")
    ch = exact_solve(inst, "chain")
    rnd = random_feasible_stats(inst)
    node_p = {AGENTS[i].name: float(inst.p[i]) for i in range(len(AGENTS))}

    fig = plt.figure(figsize=(15.5, 7.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 3.1], hspace=0.32, wspace=0.24)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_task = fig.add_subplot(gs[0, 1:])
    ax_ex = fig.add_subplot(gs[1, 0])
    ax_st = fig.add_subplot(gs[1, 1])
    ax_bar = fig.add_subplot(gs[1, 2])

    ax_img.imshow(plt.imread(ROOT / qa["image_path"]))
    ax_img.axis("off")
    ax_img.set_title("CLEVR val image", fontsize=9)

    ax_task.axis("off")
    ax_task.text(
        0, 1,
        f"Task {TASK} (illustrative)\n"
        f"\"{qa['question']}\"\n"
        f"Gold answer: {qa['answer']}   |   R = {{{', '.join(REQUIRED)}}}   |   root = {ROOT_CAP}   |   B = {inst.budget:.2f}"
        + executed_note,
        fontsize=11.2, va="top", ha="left", linespacing=1.7,
    )

    exact_positions = {
        "color-small": (0.50, 1.02),
        "spatial-medium": (0.80, 0.60),
        "shape-small": (0.22, 0.12),
    }
    exact_edges = {(a, b): (float(inst.edge_cost[a, b]), float(inst.edge_q[a, b])) for a, b in ex.edges}
    draw_tree(ax_ex, ex, f"Exact tree\nreliability {ex.reliability:.3f}  ·  cost {ex.cost:.2f} / {inst.budget:.2f}",
              exact_positions, node_p, label_edges=True, edge_values=exact_edges)
    ax_ex.text(0.0, -0.04, "route: color → spatial → shape", fontsize=8.4, color="#555555")

    star_positions = {
        "color-small": (0.50, 1.02),
        "shape-small": (0.20, 0.48),
        "spatial-medium": (0.82, 0.48),
    }
    star_edges = {(a, b): (float(inst.edge_cost[a, b]), float(inst.edge_q[a, b])) for a, b in st.edges}
    draw_tree(ax_st, st, f"Star-opt baseline\nreliability {st.reliability:.3f}  ·  cost {st.cost:.2f} / {inst.budget:.2f}",
              star_positions, node_p, label_edges=True, edge_values=star_edges)
    ax_st.text(0.0, -0.04, "star: color asks shape directly; edge q=0.906", fontsize=8.4, color="#555555")

    items = [("Exact", ex.reliability, "#2E7D32"), ("Chain-opt", ch.reliability, "#EF6C00"),
             ("Star-opt", st.reliability, "#C62828"), ("Random", rnd["mean_reliability"], "#6A1B9A")]
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = [x[2] for x in items]
    ax_bar.bar(names, vals, color=colors)
    ax_bar.set_ylim(0, 1.0)
    ax_bar.set_ylabel("expected reliability")
    ax_bar.set_title("Model expected reliability (not observed)", fontsize=11)
    ax_bar.tick_params(axis="x", labelrotation=20)
    for i, v in enumerate(vals):
        ax_bar.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5)
    ax_bar.grid(axis="y", alpha=0.25)

    title_prefix = "SLM→GNN→EXECUTED" if (exec_gnn and executed_note) else ("EXECUTED" if executed_note else "PLANNED")
    fig.suptitle(f"{title_prefix} tree on a color-root task  ·  {TASK}  ·  gold = {qa['answer']}  ·  budget = {inst.budget:.2f}",
                 fontsize=13, weight="bold", y=1.005)
    fig.text(
        0.01, 0.005,
        (executed_caption if executed_note else "")
        + "One-task chain, not benchmark accuracy; 0.949/0.899 are model expected reliabilities, not measured accuracy. "
        "Root hosts the program interpreter; this is tree-routed, not decentralized peer execution.\n"
        "3 of 4 capabilities (no existence required); not one of the 6,664 existence-only benchmark tasks; no val-test. Only selected agents are drawn.",
        fontsize=7.8, color="#555555",
    )
    out = ROOT / "docs/figures/peer_tree_color_example.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    payload = {
        "task_id": TASK,
        "question": qa["question"],
        "gold_answer": qa["answer"],
        "required": list(REQUIRED),
        "root_capability": ROOT_CAP,
        "budget": float(inst.budget),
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
        "note": "color-root task; E1 p for A/B/C; executed exact and star-opt trees with E1-seed0 checkpoints; single-task execution, not benchmark accuracy; not existence-only benchmark; no val-test",
        "execution": None if exec_exact is None else {
            "exact": {"answer": exec_exact.get("answer"), "correct": exec_exact.get("correct"),
                      "route": exec_exact.get("route")},
            "star_opt": None if exec_star is None else {
                "answer": exec_star.get("answer"), "correct": exec_star.get("correct"),
                "route": exec_star.get("route")},
            "result_files": {
                "exact": "results/peer-tree-execution/val4563.json",
                "star_opt": "results/peer-tree-execution/val4563-star.json",
            },
        },
    }
    (ROOT / "results/peer-tree-exist/example_task_val4563_color.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print("wrote", out)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
