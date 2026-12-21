#!/usr/bin/env python3
"""Train/select a GNN for color-root tasks and emit a tree for one held-out task.

The existence-mode pilot trained its GNN only on tasks whose root is ``exist``.
The illustrative color task ``val:4563`` has root ``color`` and
``R={color, shape, spatial}``, so that GNN is out of distribution.  This script
builds a color-root training set, trains the same GNN architecture on it, and
decodes a tree for a held-out color task.  It uses the CLEVR QA capability set
as supervision (the planner's training target), not SLM output.

This is a GPU-oriented script; no model inference is run on the laptop.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ["ADTL_PEER_TREE_CAPSET"] = "exist"

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adtl.peer_tree.data import make_instance  # noqa: E402
from adtl.peer_tree.gnn import (  # noqa: E402
    DenseGNN,
    GNNTrainConfig,
    evaluate_gnn,
    gnn_scores,
    train_gnn,
)
from adtl.peer_tree.model import AGENTS  # noqa: E402
from adtl.peer_tree.solver import decode_gnn, exact_solve  # noqa: E402

QA_FILE = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"


def load_color_specs(qa_path: Path, exclude_ids: set[str] | None = None):
    """Color-answer tasks with root=color, 2<=|R|<=4 (CLEVR QA oracle R)."""
    exclude_ids = exclude_ids or set()
    rows = []
    with qa_path.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("answer_type") != "color":
                continue
            R = tuple(row.get("R") or [])
            if "color" not in R or not (2 <= len(set(R)) <= 4):
                continue
            if str(row.get("id")) in exclude_ids:
                continue
            rows.append((R, "color", str(row.get("id")), row.get("question", ""), row.get("answer", "")))
    return rows


def build_instances(specs, *, n: int, seed: int, profile: str):
    """Deterministically sample and materialize color-root instances."""
    rng = np.random.default_rng(seed)
    if n < len(specs):
        idx = rng.choice(len(specs), size=n, replace=False)
        specs = [specs[int(i)] for i in idx]
    inst_rng = np.random.default_rng(seed + 10_000)
    out = []
    for i, (R, root, qa_id, question, answer) in enumerate(specs):
        inst = make_instance(
            f"{qa_id}#color{i}", R, root, inst_rng, reliability_profile=profile
        )
        out.append((inst, qa_id, question, answer))
    return out


def tree_payload(inst, sol) -> dict[str, Any] | None:
    if sol is None:
        return None
    return {
        "reliability": float(sol.reliability),
        "cost": float(sol.cost),
        "selected": [AGENTS[int(i)].name for i in sol.selected],
        "edges": [[AGENTS[int(p)].name, AGENTS[int(c)].name] for p, c in sol.edges],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train color-root GNN and select tree for held-out val:4563")
    ap.add_argument("--qa", default=str(QA_FILE))
    ap.add_argument("--holdout-id", default="val:4563")
    ap.add_argument("--n-tasks", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--profile", default="e1", choices=["e1", "controlled"])
    ap.add_argument("--slm-result", default=None, help="optional SLM JSON; its required_capabilities becomes holdout R")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/peer-tree-color-gnn/seed0")
    args = ap.parse_args(argv)

    started = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_specs = load_color_specs(Path(args.qa), exclude_ids={args.holdout_id})
    print(f"[color-gnn] color-root specs excluding holdout: {len(all_specs)}", flush=True)
    if len(all_specs) < args.n_tasks:
        raise SystemExit("not enough color-root tasks")
    materialized = build_instances(
        all_specs, n=args.n_tasks, seed=args.seed, profile=args.profile
    )
    instances = [m[0] for m in materialized]
    n_train = int(round(args.n_tasks * 0.70))
    n_val = int(round(args.n_tasks * 0.15))
    train, val, test = instances[:n_train], instances[n_train : n_train + n_val], instances[n_train + n_val :]
    print(f"[color-gnn] split train={len(train)} val={len(val)} test={len(test)}", flush=True)

    cfg = GNNTrainConfig(
        epochs=args.epochs,
        hidden=args.hidden,
        layers=args.layers,
        batch_size=args.batch_size,
        seed=args.seed,
        listwise_weight=1.0,
        bce_weight=0.05,
    )
    torch.manual_seed(args.seed)
    model, history = train_gnn(train, val, cfg, device=args.device, verbose=True)
    val_metrics = evaluate_gnn(model, val, device=args.device)
    test_metrics = evaluate_gnn(model, test, device=args.device)
    print("[color-gnn] val:", json.dumps(val_metrics), flush=True)
    print("[color-gnn] test:", json.dumps(test_metrics), flush=True)
    torch.save(model.state_dict(), out_dir / "gnn.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    # Reproduce the illustrative val:4563 instance used by the planning figure.
    all_qa = {}
    with Path(args.qa).open() as f:
        for line in f:
            row = json.loads(line)
            all_qa[str(row.get("id"))] = row
    holdout_row = all_qa.get(args.holdout_id)
    if holdout_row is None:
        raise SystemExit(f"holdout {args.holdout_id!r} not found")
    holdout_root = "color"
    if args.slm_result:
        slm_path = Path(args.slm_result)
        if not slm_path.is_absolute():
            slm_path = ROOT / slm_path
        slm = json.loads(slm_path.read_text())
        holdout_R = tuple(slm.get("required_capabilities") or [])
        r_source = f"slm:{slm.get('r_source')}"
        if slm.get("task_id") not in (None, args.holdout_id):
            raise SystemExit("SLM result task_id does not match holdout")
    else:
        holdout_R = tuple(holdout_row.get("R") or [])
        r_source = "oracle_qa"
    if "color" not in holdout_R or not (2 <= len(set(holdout_R)) <= 4):
        raise SystemExit(f"holdout R from {r_source} is not a valid color-root task: {holdout_R}")
    holdout_inst = make_instance(
        f"{args.holdout_id}#illustrative",
        holdout_R,
        holdout_root,
        np.random.default_rng(0),
        reliability_profile=args.profile,
    )
    scores = gnn_scores(model, [holdout_inst], device=args.device, batch=1)[0]
    gnn_sol = decode_gnn(holdout_inst, scores[0], scores[1], "any")
    exact_sol = exact_solve(holdout_inst, "any")
    holdout = {
        "task_id": args.holdout_id,
        "question": holdout_row.get("question"),
        "gold_answer": holdout_row.get("answer"),
        "required": list(holdout_R),
        "root_capability": holdout_root,
        "R_source": r_source,
        "slm_result": args.slm_result,
        "budget": float(holdout_inst.budget),
        "p": {AGENTS[i].name: float(holdout_inst.p[i]) for i in range(len(AGENTS))},
        "exact": tree_payload(holdout_inst, exact_sol),
        "gnn": tree_payload(holdout_inst, gnn_sol),
        "note": "color-root GNN trained on val-dev color tasks excluding this holdout; training labels use oracle QA R; the holdout tree uses R from the provided SLM result when --slm-result is set; no val-test",
    }
    (out_dir / "holdout_val4563.json").write_text(json.dumps(holdout, ensure_ascii=False, indent=2))
    print("[color-gnn] holdout gnn:", json.dumps(holdout["gnn"]), flush=True)
    print("[color-gnn] holdout exact:", json.dumps(holdout["exact"]), flush=True)

    metrics = {
        "config": {
            **vars(args),
            "capability_set": "exist",
            "required_root": "color",
            "n_color_specs_available": len(all_specs),
        },
        "split": {"train": len(train), "val": len(val), "test": len(test)},
        "gnn_config": asdict(cfg),
        "val": val_metrics,
        "test": test_metrics,
        "holdout": holdout,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[color-gnn] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
