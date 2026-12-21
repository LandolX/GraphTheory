#!/usr/bin/env python3
"""Run a small controlled pilot for the Budgeted Evidence Tree model.

This is the first feasibility test for the 12-agent self-organizing
collaboration story:
  1. construct tasks from real CLEVR val-dev requirements;
  2. solve the collaboration tree exactly with graph search;
  3. compare strong topology baselines;
  4. train a small GNN to predict the optimal tree;
  5. save metrics, history, model, and an example.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adtl.peer_tree.data import RELIABILITY_PROFILES, generate_instances
from adtl.peer_tree.gnn import (
    GNNTrainConfig,
    evaluate_gnn,
    gnn_scores,
    train_gnn,
)
from adtl.peer_tree.model import AGENTS, CAPSET_NAME, Instance
from adtl.peer_tree.solver import (
    decode_gnn,
    exact_solve,
    get_candidate_bank,
    random_feasible_stats,
)


def baseline_summary(instances: Sequence[Instance]) -> Dict[str, float]:
    rows = []
    star_feasible = 0
    chain_feasible = 0
    common_star = []
    common_chain = []
    for inst in instances:
        ex = exact_solve(inst, "any")
        st = exact_solve(inst, "star")
        ch = exact_solve(inst, "chain")
        rnd = random_feasible_stats(inst)
        rows.append(
            [
                ex.reliability if ex else 0.0,
                st.reliability if st else 0.0,
                ch.reliability if ch else 0.0,
                rnd["mean_reliability"] if rnd else 0.0,
            ]
        )
        if st is not None:
            star_feasible += 1
            common_star.append(ex.reliability - st.reliability)
        if ch is not None:
            chain_feasible += 1
            common_chain.append(ex.reliability - ch.reliability)
    arr = np.asarray(rows, dtype=np.float64)
    return {
        "n": int(arr.shape[0]),
        "exact_mean": float(arr[:, 0].mean()),
        "star_opt_mean_infeasible_as_zero": float(arr[:, 1].mean()),
        "chain_opt_mean_infeasible_as_zero": float(arr[:, 2].mean()),
        "random_feasible_mean": float(arr[:, 3].mean()),
        "star_feasible_fraction": float(star_feasible / len(instances)),
        "chain_feasible_fraction": float(chain_feasible / len(instances)),
        "exact_minus_star_on_common": float(np.mean(common_star)) if common_star else 0.0,
        "exact_minus_chain_on_common": float(np.mean(common_chain)) if common_chain else 0.0,
        "exact_minus_random": float(arr[:, 0].mean() - arr[:, 3].mean()),
    }


def example_payload(instances: Sequence[Instance], model, device: str) -> List[Dict[str, object]]:
    scores = gnn_scores(model, instances, device=device, batch=64)
    out = []
    for inst, (nl, el) in zip(instances, scores):
        ex = exact_solve(inst, "any")
        st = exact_solve(inst, "star")
        ch = exact_solve(inst, "chain")
        gn = decode_gnn(inst, nl, el, "any")
        def agent_names(ids):
            return [AGENTS[int(i)].name for i in ids]
        out.append(
            {
                "task_id": inst.task_id,
                "required": list(inst.required),
                "root_capability": inst.root_capability,
                "budget": float(inst.budget),
                "p": [float(x) for x in inst.p],
                "node_cost": [float(x) for x in inst.node_cost],
                "exact": None
                if ex is None
                else {
                    "reliability": ex.reliability,
                    "cost": ex.cost,
                    "selected": agent_names(ex.selected),
                    "edges": [[AGENTS[p].name, AGENTS[c].name] for p, c in ex.edges],
                    "is_star": ex.is_star,
                    "is_chain": ex.is_chain,
                },
                "star_opt": None
                if st is None
                else {"reliability": st.reliability, "cost": st.cost},
                "chain_opt": None
                if ch is None
                else {"reliability": ch.reliability, "cost": ch.cost},
                "gnn": None
                if gn is None
                else {
                    "reliability": gn.reliability,
                    "cost": gn.cost,
                    "selected": agent_names(gn.selected),
                    "edges": [[AGENTS[p].name, AGENTS[c].name] for p, c in gn.edges],
                },
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="datasets/derived/clevr_capability/qa_val_dev.jsonl")
    ap.add_argument("--n-tasks", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-gnn", action="store_true")
    ap.add_argument("--reliability-profile", default="controlled", choices=sorted(RELIABILITY_PROFILES))
    ap.add_argument("--out", default="results/peer-tree-pilot/seed0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    instances = generate_instances(
        args.qa,
        args.n_tasks,
        seed=args.seed,
        reliability_profile=args.reliability_profile,
    )
    n_train = int(round(args.n_tasks * args.train_frac))
    n_val = int(round(args.n_tasks * args.val_frac))
    train = instances[:n_train]
    val = instances[n_train : n_train + n_val]
    test = instances[n_train + n_val :]
    print(f"instances: train={len(train)} val={len(val)} test={len(test)}")

    # Baselines on test (all baselines are exact under their topology restrictions).
    t0 = time.time()
    base = baseline_summary(test)
    print("baselines:", json.dumps(base, indent=2))
    print(f"baseline time {time.time()-t0:.1f}s")

    result: Dict[str, object] = {
        "goal": "Budgeted Evidence Tree pilot: graph-theoretic exact solver vs restricted topologies / random, then GNN.",
        "config": {
            "n_tasks": args.n_tasks,
            "seed": args.seed,
            "train_frac": args.train_frac,
            "val_frac": args.val_frac,
            "epochs": args.epochs,
            "hidden": args.hidden,
            "layers": args.layers,
            "batch_size": args.batch_size,
            "eval_every": args.eval_every,
            "device": args.device,
            "source_tasks": args.qa,
            "reliability_profile": args.reliability_profile,
            "capability_set": CAPSET_NAME,
        },
        "test_baselines": base,
        "split": {"train": len(train), "val": len(val), "test": len(test)},
    }

    if not args.no_gnn:
        cfg = GNNTrainConfig(
            epochs=args.epochs,
            hidden=args.hidden,
            layers=args.layers,
            batch_size=args.batch_size,
            eval_every=args.eval_every,
            seed=args.seed,
            listwise_weight=1.0,
            bce_weight=0.05,
        )
        t0 = time.time()
        model, history = train_gnn(train, val, cfg, device=args.device, verbose=True)
        train_seconds = time.time() - t0
        val_metrics = evaluate_gnn(model, val, device=args.device)
        test_metrics = evaluate_gnn(model, test, device=args.device)
        print("val:", json.dumps(val_metrics, indent=2))
        print("test:", json.dumps(test_metrics, indent=2))
        result["gnn"] = {
            "config": asdict(cfg),
            "train_seconds": train_seconds,
            "val": val_metrics,
            "test": test_metrics,
            "history": history,
        }
        torch.save(model.state_dict(), out_dir / "gnn.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        (out_dir / "examples.json").write_text(
            json.dumps(example_payload(test[:5], model, args.device), indent=2)
        )

    result["elapsed_seconds"] = time.time() - started
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print("wrote", out_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
