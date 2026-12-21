"""Tests for tree-routed execution of a selected Budgeted Evidence Tree."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adtl.e5.evaluate import load_qa  # noqa: E402
from adtl.e5.oracle import evidence_from_record, load_derived_records  # noqa: E402
from adtl.peer_tree.execute import (  # noqa: E402
    PeerNode,
    RoutedTreeProvider,
    TreeRoutingError,
    execute_tree_program,
)

QA_FILE = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
DERIVED_FILE = ROOT / "datasets/derived/clevr_capability/derived_boxes.jsonl"

# Ground-truth scene 456, used only to build fake per-capability agents.  The
# execution under test still only sees the labels returned by those agents.
_COLORS = ["red", "purple", "gray", "purple", "cyan", "red", "purple", "purple", "brown", "yellow"]
_SHAPES = ["sphere", "cylinder", "sphere", "cylinder", "cylinder", "cylinder", "cube", "cube", "cube", "cube"]
_RELS = {
    "right": [[1, 3, 4, 6, 7, 9], [3, 4, 6, 7], [0, 1, 3, 4, 5, 6, 7, 8, 9], [7], [3, 6, 7], [0, 1, 3, 4, 6, 7, 9], [3, 7], [], [0, 1, 3, 4, 5, 6, 7, 9], [1, 3, 4, 6, 7]],
    "behind": [[1, 2, 3, 5, 6, 7, 8], [], [1, 3, 5, 8], [1, 5], [0, 1, 2, 3, 5, 6, 7, 8], [1], [0, 1, 2, 3, 5, 8], [1, 2, 3, 5, 6, 8], [1, 3, 5], [0, 1, 2, 3, 4, 5, 6, 7, 8]],
    "front": [[4, 9], [0, 2, 3, 4, 5, 6, 7, 8, 9], [0, 4, 6, 7, 9], [0, 2, 4, 6, 7, 8, 9], [9], [0, 2, 3, 4, 6, 7, 8, 9], [0, 4, 7, 9], [0, 4, 9], [0, 2, 4, 6, 7, 9], []],
    "left": [[2, 5, 8], [0, 2, 5, 8, 9], [], [0, 1, 2, 4, 5, 6, 8, 9], [0, 1, 2, 5, 8, 9], [2, 8], [0, 1, 2, 4, 5, 8, 9], [0, 1, 2, 3, 4, 5, 6, 8, 9], [2], [0, 2, 5, 8]],
}
_SPATIAL = [
    [[1 if j in _RELS[rel][i] else 0 for rel in ("left", "right", "front", "behind")] for j in range(10)]
    for i in range(10)
]


class _FakeAgent:
    def __init__(self, capability: str):
        self.capability = capability

    def color_labels(self, evidence):
        return tuple(_COLORS)

    def shape_labels(self, evidence):
        return tuple(_SHAPES)

    def spatial_labels(self, evidence):
        return tuple(tuple(tuple(bits) for bits in row) for row in _SPATIAL)


def _qa_and_evidence():
    rec = next(r for r in load_qa(QA_FILE) if r["id"] == "val:4563")
    derived = load_derived_records(
        DERIVED_FILE, partition="val-dev", image_indices={int(rec["image_index"])}
    )
    return rec, evidence_from_record(derived[int(rec["image_index"])])


def _chain_nodes():
    return {
        "color-small": PeerNode("color-small", "color", _FakeAgent("color")),
        "spatial-medium": PeerNode("spatial-medium", "spatial", _FakeAgent("spatial")),
        "shape-small": PeerNode("shape-small", "shape", _FakeAgent("shape")),
    }


def test_route_paths_follow_children_only():
    provider = RoutedTreeProvider(
        root="color-small",
        nodes=_chain_nodes(),
        edges=[["color-small", "spatial-medium"], ["spatial-medium", "shape-small"]],
    )
    assert provider.locate("color") == ["color-small"]
    assert provider.locate("spatial") == ["color-small", "spatial-medium"]
    assert provider.locate("shape") == ["color-small", "spatial-medium", "shape-small"]


def test_execute_val4563_returns_purple_and_records_route():
    rec, evidence = _qa_and_evidence()
    result = execute_tree_program(
        task_id="val:4563",
        program=rec["program"],
        evidence=evidence,
        root="color-small",
        nodes=_chain_nodes(),
        edges=[["color-small", "spatial-medium"], ["spatial-medium", "shape-small"]],
        gold=str(rec["answer"]),
        qa_id=str(rec["id"]),
    )
    assert not result.execution_failed
    assert result.answer == "purple"
    assert result.correct is True
    assert result.answer_type == "color"
    assert result.route is not None
    by_cap = {event["capability"]: event for event in result.route}
    assert by_cap["color"]["path"] == ["color-small"]
    assert by_cap["spatial"]["path"] == ["color-small", "spatial-medium"]
    assert by_cap["shape"]["path"] == ["color-small", "spatial-medium", "shape-small"]
    # The owner really is the agent at the end of the path.
    assert by_cap["shape"]["served_by"] == "shape-small"


def test_answer_owner_must_be_root():
    rec, evidence = _qa_and_evidence()
    nodes = {
        "color-small": PeerNode("color-small", "color", _FakeAgent("color")),
        "shape-small": PeerNode("shape-small", "shape", _FakeAgent("shape")),
        "spatial-medium": PeerNode("spatial-medium", "spatial", _FakeAgent("spatial")),
    }
    with pytest.raises(TreeRoutingError, match="answer owner"):
        execute_tree_program(
            task_id="val:4563",
            program=rec["program"],
            evidence=evidence,
            root="shape-small",  # wrong owner for a query_color task
            nodes=nodes,
            edges=[["shape-small", "color-small"], ["shape-small", "spatial-medium"]],
        )


def test_unreachable_capability_is_not_served():
    rec, evidence = _qa_and_evidence()
    nodes = _chain_nodes()
    with pytest.raises(TreeRoutingError, match="unreachable|not reachable"):
        RoutedTreeProvider(
            root="color-small",
            nodes={
                "color-small": nodes["color-small"],
                "spatial-medium": nodes["spatial-medium"],
                "shape-small": nodes["shape-small"],
            },
            edges=[["color-small", "spatial-medium"]],  # shape-small disconnected
        )


def test_selected_node_without_required_capability():
    rec, evidence = _qa_and_evidence()
    nodes = {
        "color-small": PeerNode("color-small", "color", _FakeAgent("color")),
        "shape-small": PeerNode("shape-small", "shape", _FakeAgent("shape")),
    }
    provider = RoutedTreeProvider(
        root="color-small",
        nodes=nodes,
        edges=[["color-small", "shape-small"]],
    )
    with pytest.raises(TreeRoutingError, match="spatial"):
        provider.locate("spatial")
