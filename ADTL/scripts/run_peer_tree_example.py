#!/usr/bin/env python3
"""Execute one selected Budgeted Evidence Tree on a real CLEVR task.

This is the end-to-end counterpart of the "planned tree" figure: the tree
selected by the solver is actually instantiated with the chosen agents'
checkpoints, and the root answers by routing each required capability through
the selected edges.

The root still hosts the program interpreter; this is tree-routed central
execution at the root, not a decentralized peer-to-peer protocol.  All
color/shape/spatial outputs come from the selected agents' real checkpoints.
`size`/`material` remain the allowed oracle context of E5, and boxes are
derived boxes (not GT boxes).

Example::

    .venv-train/bin/python scripts/run_peer_tree_example.py \
        --task-id val:4563 \
        --plan results/peer-tree-exist/example_task_val4563_color.json \
        --plan-key exact \
        --pool checkpoints/expert_pool/e1-seed0/manifest.json \
        --out results/peer-tree-execution/val4563.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adtl.e5.adapters import PredictionTableProvider  # noqa: E402
from adtl.e5.checkpoint_provider import (  # noqa: E402
    CheckpointPredictor,
    resolve_checkpoint_from_pool,
    sha256_file,
)
from adtl.e5.evaluate import load_qa  # noqa: E402
from adtl.e5.oracle import DEFAULT_DERIVED_DIR, evidence_from_record, load_derived_records  # noqa: E402
from adtl.peer_tree.execute import (  # noqa: E402
    PeerNode,
    TreeRoutingError,
    execute_tree_program,
)

QA_FILE = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
DERIVED_FILE = ROOT / "datasets/derived/clevr_capability/derived_boxes.jsonl"

PREFIX_TO_CAPABILITY = {
    "A": "color",
    "B": "shape",
    "C": "spatial",
    "D": "count",
}
CAPABILITY_NAMES = ("color", "shape", "spatial", "count", "exist")


def capability_for_node(name: str) -> str:
    """Infer capability from either a plan name (color-small) or pool ID (A-color-small)."""
    prefix = name.split("-", 1)[0]
    if prefix in PREFIX_TO_CAPABILITY:
        return PREFIX_TO_CAPABILITY[prefix]
    if prefix in CAPABILITY_NAMES:
        return prefix
    raise ValueError(f"cannot infer capability from node name {name!r}")


def expert_id_for_node(name: str, pool_nodes: dict[str, Any]) -> str:
    """Map a solver node name (color-small) to a pool node ID (A-color-small)."""
    if name in pool_nodes:
        return name
    capability = capability_for_node(name)
    scale = name.rsplit("-", 1)[-1]
    candidates = [
        node
        for node in pool_nodes
        if capability_for_node(node) == capability and node.rsplit("-", 1)[-1] == scale
    ]
    if len(candidates) != 1:
        raise SystemExit(
            f"plan node {name!r} maps to {candidates!r}; expected exactly one pool node"
        )
    return candidates[0]


def _rel(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Execute one selected BET tree on a real task")
    ap.add_argument("--task-id", default="val:4563")
    ap.add_argument("--plan", default="results/peer-tree-exist/example_task_val4563_color.json")
    ap.add_argument("--plan-key", default="exact", help="exact | star_opt | chain_opt")
    ap.add_argument("--pool", default="checkpoints/expert_pool/e1-seed0/manifest.json")
    ap.add_argument("--out", default="results/peer-tree-execution/val4563.json")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--qa-file", default=str(QA_FILE))
    ap.add_argument("--derived", default=str(DERIVED_FILE))
    ap.add_argument("--limit", type=int, default=None, help="smoke only; limit QA rows before lookup")
    return ap.parse_args(argv)


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.time()
    plan_path = Path(args.plan)
    if not plan_path.is_absolute():
        plan_path = ROOT / plan_path
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if args.plan_key not in plan:
        raise SystemExit(f"plan has no key {args.plan_key!r}; keys={sorted(plan)}")
    selected_plan = plan[args.plan_key]
    selected = list(selected_plan["selected"])
    edges = [list(e) for e in selected_plan["edges"]]
    root_capability = str(plan["root_capability"])
    required = list(plan["required"])
    root_candidates = [n for n in selected if capability_for_node(n) == root_capability]
    if len(root_candidates) != 1:
        raise SystemExit(
            f"expected exactly one selected node for root capability {root_capability!r}, "
            f"got {root_candidates} among {selected}"
        )
    root = root_candidates[0]

    qa_file = Path(args.qa_file)
    if not qa_file.is_absolute():
        qa_file = ROOT / qa_file
    records = load_qa(qa_file, limit=args.limit)
    matches = [r for r in records if str(r.get("id")) == args.task_id]
    if not matches:
        raise SystemExit(f"task {args.task_id!r} not found in {qa_file}")
    rec = matches[0]
    if rec.get("partition") == "val-test":
        raise SystemExit("val-test is not allowed in this script; use val-dev")
    image_index = int(rec["image_index"])
    derived_path = Path(args.derived)
    if not derived_path.is_absolute():
        derived_path = ROOT / derived_path
    derived = load_derived_records(
        derived_path, partition=str(rec.get("partition", "val-dev")), image_indices={image_index}
    )
    if image_index not in derived:
        raise SystemExit(f"no derived record for image_index {image_index}")
    evidence = evidence_from_record(derived[image_index])

    device = _resolve_device(args.device)
    pool_path = Path(args.pool)
    if not pool_path.is_absolute():
        pool_path = ROOT / pool_path

    from adtl.pool import load_pool_manifest

    pool_nodes = (load_pool_manifest(pool_path).get("nodes") or {})
    nodes: dict[str, PeerNode] = {}
    node_info: dict[str, Any] = {}
    for name in selected:
        capability = capability_for_node(name)
        expert_id = expert_id_for_node(name, pool_nodes)
        ckpt, info = resolve_checkpoint_from_pool(pool_path, expert_id)
        t0 = time.time()
        predictor = CheckpointPredictor(ckpt, device=device, batch_size=1)
        pred = predictor.predict_images([evidence])[image_index]
        table = PredictionTableProvider({image_index: pred}, name=name)
        nodes[name] = PeerNode(name=name, capability=capability, provider=table)
        node_info[name] = {
            "capability": capability,
            "pool_node": expert_id,
            "checkpoint": _rel(ckpt),
            "checkpoint_sha256": sha256_file(ckpt),
            "pool": info,
            "seconds": round(time.time() - t0, 2),
        }
        # Only the node's own capability is served through the tree.  Other
        # heads in the same checkpoint are not used for this task.
        if capability == "color":
            node_info[name]["own_prediction"] = list(pred.color or ())
        elif capability == "shape":
            node_info[name]["own_prediction"] = list(pred.shape or ())
        elif capability == "spatial":
            node_info[name]["own_prediction"] = [
                [[int(x) for x in cell] for cell in row] for row in (pred.spatial or ())
            ]
        del predictor
        print(f"[tree] loaded {name} ({capability}) -> {_rel(ckpt)} in {node_info[name]['seconds']}s")

    try:
        result = execute_tree_program(
            task_id=args.task_id,
            program=rec["program"],
            evidence=evidence,
            root=root,
            nodes=nodes,
            edges=edges,
            gold=str(rec.get("answer")),
            qa_id=str(rec.get("id")),
        )
    except TreeRoutingError as exc:
        raise SystemExit(f"tree execution routing failed: {exc}")

    payload: dict[str, Any] = {
        "schema_version": 1,
        "tool": "scripts/run_peer_tree_example.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "tree_routed_offline_root",
        "decentralized_peer_execution": False,
        "note": (
            "Real per-node checkpoint predictions routed along the selected tree. The root hosts "
            "the program interpreter and aggregates child answers; this is not a decentralized "
            "peer-to-peer protocol. Expected reliability in the plan is a model quantity, not "
            "measured accuracy. size/material remain E5 oracle context; boxes are derived boxes."
        ),
        "task_id": args.task_id,
        "question": rec.get("question"),
        "gold": rec.get("answer"),
        "required": required,
        "root_capability": root_capability,
        "root": root,
        "plan_key": args.plan_key,
        "plan_file": _rel(plan_path),
        "planner": args.plan_key,
        "R_source": plan.get("R_source"),
        "slm_result": plan.get("slm_result"),
        "plan": {
            "expected_reliability": selected_plan.get("reliability"),
            "cost": selected_plan.get("cost"),
            "selected": selected,
            "edges": edges,
            "expected_reliability_note": "E1-calibrated model expected reliability; not observed accuracy",
        },
        "node_info": node_info,
        "result": result.as_dict(),
        "correct": result.correct,
        "answer": result.answer,
        "execution_failed": result.execution_failed,
        "category": result.category,
        "detail": result.detail,
        "node": result.node,
        "route": result.route,
        "route_provider_events": len(result.route),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "device": device,
            "cuda_available": None,
        },
        "elapsed_seconds": round(time.time() - started, 2),
    }
    try:
        import torch

        payload["environment"]["torch"] = torch.__version__
        payload["environment"]["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[tree] answer={result.answer!r} gold={rec.get('answer')!r} correct={result.correct}")
    print(f"[tree] route={json.dumps(result.route, ensure_ascii=False)}")
    if result.execution_failed:
        print(f"[tree] execution failed: {result.category}: {result.detail} (node {result.node})")
    print(f"[tree] wrote {out_path}")
    return 0 if result.answer is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
