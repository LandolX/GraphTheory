#!/usr/bin/env python3
"""Synthetic smoke for v1 graph-theoretic baselines (no real KD, no GPU).

This compares:
  * Graph baseline: target-first selection + exact schedulable in-arborescence
    under additive static log-gain weights (Edmonds also reported separately);
  * Synthetic oracle: exact over target-first selections and target-rooted
    trees under the synthetic nested max-propagation model (B = r - 1).

The synthetic transfer model is a mechanism test, NOT real CLEVR KD.  All
numbers here are artificial and must not be presented as paper results.

Run:
  .venv/bin/python scripts/run_single_target_graph_smoke.py
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adtl.single_target.baselines import graph_baseline  # noqa: E402
from adtl.single_target.pool import ExpertPool  # noqa: E402
from adtl.single_target.synthetic import (  # noqa: E402
    evaluate_synthetic_plan,
    random_synthetic_model,
    static_synthetic_graph_weights,
    synthetic_oracle,
)

ALL4 = ("color", "shape", "spatial", "count")
SYNTHETIC_CONFIG = {
    "native_low": 0.60,
    "native_high": 0.90,
    "gain_low": 0.50,
    "gain_high": 0.95,
    "threshold": 0.50,
}


def _benchmark_one(pool, caps, seed: int) -> dict:
    model = random_synthetic_model(pool, caps, seed=seed, **SYNTHETIC_CONFIG)
    edge_w, node_w = static_synthetic_graph_weights(model, pool)

    t0 = time.perf_counter()
    graph = graph_baseline(
        pool,
        caps,
        budget=3,
        rounds=2,
        edge_weights=edge_w,
        node_weights=node_w,
        solver="exact_schedulable",
    )
    graph_seconds = time.perf_counter() - t0
    if graph is None:
        raise RuntimeError("graph baseline unexpectedly returned None")
    graph_metrics = evaluate_synthetic_plan(
        graph.selection, graph.plan, model, budget=3, rounds=2
    )

    t0 = time.perf_counter()
    edmonds = graph_baseline(
        pool,
        caps,
        budget=3,
        rounds=2,
        edge_weights=edge_w,
        node_weights=node_w,
        solver="edmonds",
    )
    edmonds_seconds = time.perf_counter() - t0
    edmonds_metrics = (
        evaluate_synthetic_plan(
            edmonds.selection, edmonds.plan, model, budget=3, rounds=2
        )
        if edmonds is not None
        else None
    )

    t0 = time.perf_counter()
    oracle = synthetic_oracle(
        pool, caps, budget=3, rounds=2, model=model
    )
    oracle_seconds = time.perf_counter() - t0
    if oracle is None:
        raise RuntimeError("synthetic oracle unexpectedly returned None")

    return {
        "seed": seed,
        "graph": {
            "target": graph.selection.target,
            "members": {
                g: n for g, n in graph.selection.members
            },
            "tree_edges": [list(e) for e in graph.tree_edges],
            "plan": [[list(e) for e in m] for m in graph.plan],
            "target_accuracy": graph_metrics.target_accuracy,
            "target_utility": graph_metrics.target_utility,
            "target_success": graph_metrics.target_success,
            "objective": graph.objective,
            "seconds": round(graph_seconds, 4),
        },
        "edmonds": (
            {
                "target": edmonds.selection.target,
                "members": {
                    g: n for g, n in edmonds.selection.members
                },
                "tree_edges": [list(e) for e in edmonds.tree_edges],
                "plan": [[list(e) for e in m] for m in edmonds.plan],
                "target_utility": edmonds_metrics.target_utility,
                "target_success": edmonds_metrics.target_success,
                "seconds": round(edmonds_seconds, 4),
            }
            if edmonds is not None
            else None
        ),
        "oracle": {
            "target": oracle.selection.target,
            "members": {g: n for g, n in oracle.selection.members},
            "tree_edges": [list(e) for e in oracle.tree_edges],
            "plan": [[list(e) for e in m] for m in oracle.plan],
            "target_accuracy": oracle.metrics.target_accuracy,
            "target_utility": oracle.metrics.target_utility,
            "target_success": oracle.metrics.target_success,
            "seconds": round(oracle_seconds, 4),
        },
        "graph_matches_oracle_structure": (
            graph.selection == oracle.selection
            and graph.tree_edges == oracle.tree_edges
            and graph.plan == oracle.plan
        ),
    }


def _mean(values):
    values = list(values)
    return round(statistics.mean(values), 6) if values else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "v1-graph-baseline-smoke"),
    )
    args = ap.parse_args(argv)
    if args.seeds <= 0:
        raise SystemExit("--seeds 必须为正")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = ExpertPool.default()
    t0 = time.perf_counter()
    rows = [
        _benchmark_one(pool, ALL4, seed)
        for seed in range(int(args.seeds))
    ]
    elapsed = time.perf_counter() - t0

    graph_success = [r["graph"]["target_success"] for r in rows]
    oracle_success = [r["oracle"]["target_success"] for r in rows]
    edmonds_rows = [r["edmonds"] for r in rows if r["edmonds"] is not None]
    graph_util = [r["graph"]["target_utility"] for r in rows]
    oracle_util = [r["oracle"]["target_utility"] for r in rows]
    edmonds_util = [r["target_utility"] for r in edmonds_rows]

    payload = {
        "schema_version": 1,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "label": "v1-graph-baseline-synthetic-smoke",
        "route": "docs/24 v1 (frozen 2026-12-19)",
        "scope": (
            "Synthetic heterogeneous transfer only: NOT real KD, NOT real CLEVR "
            "accuracy, NOT GNN, no GPU, no val-test."
        ),
        "task": {
            "required_capabilities": list(ALL4),
            "budget": 3,
            "rounds": 2,
            "target_first_selections": 324,
            "synthetic_model": SYNTHETIC_CONFIG,
        },
        "seed_count": int(args.seeds),
        "seeds": list(range(int(args.seeds))),
        "summary": {
            "graph_success_count": int(sum(graph_success)),
            "oracle_success_count": int(sum(oracle_success)),
            "oracle_vs_graph_success_gap": int(
                sum(oracle_success) - sum(graph_success)
            ),
            "graph_mean_target_utility": _mean(graph_util),
            "oracle_mean_target_utility": _mean(oracle_util),
            "mean_target_utility_gap": (
                round(statistics.mean(oracle_util) - statistics.mean(graph_util), 6)
                if graph_util and oracle_util
                else None
            ),
            "graph_mean_objective": _mean(r["graph"]["objective"] for r in rows),
            "graph_equals_oracle_structure_count": int(
                sum(r["graph_matches_oracle_structure"] for r in rows)
            ),
            "edmonds_returned_count": len(edmonds_rows),
            "edmonds_success_count": int(
                sum(1 for r in edmonds_rows if r["target_success"])
            ),
            "edmonds_mean_target_utility": _mean(edmonds_util),
        },
        "timing_seconds": {
            "total": round(elapsed, 3),
            "mean_graph": _mean(r["graph"]["seconds"] for r in rows),
            "mean_edmonds": _mean(
                r["edmonds"]["seconds"] for r in rows if r["edmonds"] is not None
            ),
            "mean_oracle": _mean(r["oracle"]["seconds"] for r in rows),
        },
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    s = payload["summary"]
    lines = [
        "# V1 graph-baseline synthetic smoke",
        "",
        f"- created: {payload['created_at']}",
        "- route: docs/24 v1 (frozen 2026-12-19)",
        "- **scope: synthetic heterogeneous transfer only; no real KD, no GNN, no GPU, no val-test.**",
        f"- task: all4, B=3, T=2; synthetic configuration `{SYNTHETIC_CONFIG}`",
        f"- seeds: {args.seeds}",
        "",
        "## Results (synthetic; mechanism test only)",
        "",
        "| method | feasible returned | target success | mean target utility |",
        "|---|---:|---:|---:|",
        f"| graph baseline (exact schedulable tree) | {args.seeds}/{args.seeds} | "
        f"{s['graph_success_count']}/{args.seeds} | {s['graph_mean_target_utility']} |",
        f"| Edmonds tree + scheduler | {s['edmonds_returned_count']}/{args.seeds} | "
        f"{s['edmonds_success_count']}/{args.seeds} | {s['edmonds_mean_target_utility']} |",
        f"| synthetic oracle (B=r-1 trees) | {args.seeds}/{args.seeds} | "
        f"{s['oracle_success_count']}/{args.seeds} | {s['oracle_mean_target_utility']} |",
        "",
        "## Interpretation",
        "",
        "The graph baseline is structurally valid and optimizes a static additive",
        "log-gain surrogate. It is separated from the synthetic oracle by the",
        "surrogate gap: the oracle evaluates the true nested transfer dynamics.",
        "This demonstrates that the graph layer is implementable and that target /",
        "selection / topology can be differentiated once transfer weights are",
        "heterogeneous. It says nothing yet about real CLEVR KD or GNN superiority.",
        "",
        "## Boundaries",
        "",
        "- synthetic weights only; no E1 checkpoints, no real KD, no composite-task E5;",
        "- graph baseline uses B=r-1 tree structures; B>r-1 extra-edge DAGs are not covered;",
        "- Edmonds is reported as the unconstrained-optimal-tree + scheduler variant;",
        "- no GNN and no GPU were used.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"wrote {out_dir / 'summary.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
