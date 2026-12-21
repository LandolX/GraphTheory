#!/usr/bin/env python3
"""Run the first v1 structural smoke: frozen selection + directed ideal model.

This is a *structural* test of the frozen route (docs/24):
  - target-first selection counts on the 12-node pool;
  - directed matching / no-target-teaching / budget / DAG / target success;
  - exhaustive-search baseline under B/T;
  - the canonical four-node example.

It does NOT run real KD, train a GNN, or use a GPU. The ideal structural layer
does not distinguish expert scales or target choices when B/T are sufficient;
all 324 target-first selections are feasible for all4 at B=3, T=2. That is a
result about the ideal abstraction, not evidence about real KD performance.

Run:
  .venv/bin/python scripts/run_single_target_smoke.py
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adtl.single_target.env import SingleTargetEnv  # noqa: E402
from adtl.single_target.pool import ExpertPool  # noqa: E402
from adtl.single_target.search import (  # noqa: E402
    find_plan_for_nodes,
    summarize_search,
)
from adtl.single_target.selection import (  # noqa: E402
    selection_count,
    selection_from_nodes,
)

ALL4 = ("color", "shape", "spatial", "count")
SELECTION_CASES = [
    ("r1", ("color",)),
    ("r2", ("color", "shape")),
    ("r3", ("color", "shape", "spatial")),
    ("r4", ALL4),
]
SEARCH_CASES = [
    ("all4_B3_T2", ALL4, 3, 2),
    ("all4_B2_T2", ALL4, 2, 2),
    ("all4_B3_T1", ALL4, 3, 1),
    ("r3_B2_T2", ("color", "shape", "spatial"), 2, 2),
    ("r2_B1_T1", ("color", "shape"), 1, 1),
]
CORE_NODES = [
    "A-color-large",
    "B-shape-medium",
    "C-spatial-large",
    "D-count-large",
]


def _target_group_counts(summary):
    return dict(summary.n_feasible_by_target_group)


def _example(pool: ExpertPool, target: str) -> dict:
    outcome = find_plan_for_nodes(
        pool, ALL4, CORE_NODES, target, budget=3, rounds=2
    )
    if outcome is None:
        raise RuntimeError(f"expected a plan for target {target}")
    env = SingleTargetEnv.from_selection(outcome.selection, budget=3, rounds=2)
    info = env.run_plan(outcome.plan)
    return {
        "target": target,
        "selection": {
            "target": outcome.selection.target,
            "members": dict(outcome.selection.members),
        },
        "plan": [
            [list(edge) for edge in matching]
            for matching in outcome.plan
        ],
        "rounds_used": outcome.rounds_used,
        "used_edges": [list(e) for e in outcome.used_edges],
        "execution_cost": outcome.execution_cost,
        "valid": info.valid,
        "target_knowledge": sorted(info.knowledge[outcome.selection.target]),
        "other_experts_all4": {
            node: set(ALL4).issubset(info.knowledge[node])
            for node in outcome.selection.nodes
            if node != outcome.selection.target
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "v1-structural-smoke"),
    )
    args = ap.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    pool = ExpertPool.default()
    timestamp = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")

    selection_counts = {
        label: selection_count(pool, caps) for label, caps in SELECTION_CASES
    }

    search_results = []
    for label, caps, budget, rounds in SEARCH_CASES:
        t0 = time.perf_counter()
        summary = summarize_search(pool, caps, budget=budget, rounds=rounds)
        search_results.append(
            {
                "label": label,
                "required_capabilities": list(caps),
                "budget": budget,
                "rounds": rounds,
                "n_selections": summary.n_selections,
                "n_feasible": summary.n_feasible,
                "n_feasible_by_target_group": _target_group_counts(summary),
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
            }
        )

    examples = {
        "Amy": _example(pool, "B-shape-medium"),
        "Mike": _example(pool, "C-spatial-large"),
    }

    # Also verify the canonical plan for Amy through the public check_plan path.
    sel = selection_from_nodes(pool, ALL4, CORE_NODES, "B-shape-medium")
    env = SingleTargetEnv.from_selection(sel, budget=3, rounds=2)
    canonical_plan = (
        (("A-color-large", "B-shape-medium"), ("D-count-large", "C-spatial-large")),
        (("C-spatial-large", "B-shape-medium"),),
    )
    canonical_ok, canonical_errors = env.check_plan(canonical_plan)

    full = next(r for r in search_results if r["label"] == "all4_B3_T2")
    payload = {
        "schema_version": 1,
        "created_at": timestamp,
        "label": "v1-structural-smoke",
        "route": "docs/24 v1 (frozen 2026-12-19)",
        "note": (
            "Ideal structural layer only; no real KD, no GNN training, no GPU. "
            "All 324 target-first selections are feasible for all4 at B=3,T=2; "
            "the ideal abstraction cannot distinguish target/scale choices. "
            "Real KD/accuracy is required for selection learning."
        ),
        "pool": {
            "n_experts": len(pool.experts),
            "groups": list(pool.by_group),
        },
        "selection_counts": selection_counts,
        "search_results": search_results,
        "canonical_Amy_plan": {
            "plan": [[list(e) for e in m] for m in canonical_plan],
            "valid": canonical_ok,
            "errors": canonical_errors,
        },
        "examples": examples,
        "all4_B3_T2_all_target_first_feasible": (
            full["n_selections"] == full["n_feasible"] == 324
        ),
        "all_target_group_counts_at_B3_T2": full["n_feasible_by_target_group"],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# V1 structural smoke (ideal capability sets)",
        "",
        f"- created: {timestamp}",
        "- route: docs/24 v1 (frozen 2026-12-19)",
        "- scope: ideal structural layer only; **no real KD / no GNN training / no GPU**",
        "",
        "## Selection counts",
        "",
        "| task | target-first selections |",
        "|---|---:|",
    ]
    for label, caps in SELECTION_CASES:
        lines.append(f"| {label}: {', '.join(caps)} | {selection_counts[label]} |")
    lines += [
        "",
        "## Exhaustive structural search",
        "",
        "| case | B | T | selections | feasible |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in search_results:
        lines.append(
            f"| {r['label']} | {r['budget']} | {r['rounds']} | "
            f"{r['n_selections']} | {r['n_feasible']} |"
        )
    lines += [
        "",
        "## Canonical four-node example",
        "",
        f"- target Amy; valid={canonical_ok}; errors={canonical_errors}",
        "- plan: R1 Alice→Amy, Sam→Mike; R2 Mike→Amy; B=3, T=2",
        "",
        "## Key observation",
        "",
        "For the ideal structural layer, all 324 target-first selections are feasible "
        "for all four capabilities at B=3 and T=2. The ideal abstraction has no signal "
        "for choosing target, group members, or scale; that signal must come from real "
        "KD/accuracy and cost. This smoke validates the contract, not the GNN policy.",
        "",
        "## Boundaries",
        "",
        "- old E3/E4 checkpoints and metrics are not v1 evidence;",
        "- no val-test and no new GPU work;",
        "- a GNN controller has not been trained or evaluated yet.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_dir / 'summary.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    print(json.dumps({"selection_counts": selection_counts, "search": [
        {k: r[k] for k in ("label", "n_selections", "n_feasible")} for r in search_results
    ]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
