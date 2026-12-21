"""Pool, target-first selection, and frozen-pool counts (structural v1)."""
from __future__ import annotations

import pytest

from adtl.single_target.pool import ExpertPool
from adtl.single_target.selection import (
    Selection,
    SelectionError,
    enumerate_target_first,
    required_groups,
    selection_count,
    selection_from_nodes,
    target_candidates,
)

ALL4 = ("color", "shape", "spatial", "count")


def test_default_pool_has_twelve_nodes_in_four_groups():
    pool = ExpertPool.default()
    assert len(pool.experts) == 12
    assert pool.nodes() == (
        "A-color-small",
        "A-color-medium",
        "A-color-large",
        "B-shape-small",
        "B-shape-medium",
        "B-shape-large",
        "C-spatial-small",
        "C-spatial-medium",
        "C-spatial-large",
        "D-count-small",
        "D-count-medium",
        "D-count-large",
    )
    assert pool.expert("A-color-small").native_capability == "color"
    assert pool.expert("B-shape-medium").scale == "medium"
    assert [e.node for e in pool.by_group["C"]] == [
        "C-spatial-small",
        "C-spatial-medium",
        "C-spatial-large",
    ]


def test_target_first_counts_are_r_times_three_to_r():
    pool = ExpertPool.default()
    expected = {
        ("color",): 3,
        ("color", "shape"): 18,
        ("color", "shape", "count"): 81,
        ALL4: 324,
    }
    for caps, count in expected.items():
        assert selection_count(pool, caps) == count


def test_target_head_candidates_cover_all_required_groups():
    pool = ExpertPool.default()
    candidates = target_candidates(pool, ALL4)
    assert len(candidates) == 12
    assert {e.group for e in candidates} == {"A", "B", "C", "D"}
    assert [e.node for e in candidates[:3]] == [
        "A-color-small",
        "A-color-medium",
        "A-color-large",
    ]


def test_target_first_order_and_target_group_auto():
    pool = ExpertPool.default()
    selections = list(enumerate_target_first(pool, ALL4))
    assert len(selections) == 324
    assert selections[0].target == "A-color-small"
    assert selections[0].group_map["A"] == "A-color-small"
    assert selections[-1].target == "D-count-large"

    for sel in selections:
        assert sel.target in sel.nodes
        assert sel.group_map[sel.target_group] == sel.target
        assert len(sel.members) == 4
        assert len(set(sel.nodes)) == 4
        assert sel.required_capabilities == ALL4

    # Four target groups, 81 target-first combinations each.
    by_group = {}
    for sel in selections:
        by_group.setdefault(sel.target_group, 0)
        by_group[sel.target_group] += 1
    assert by_group == {"A": 81, "B": 81, "C": 81, "D": 81}


def test_required_groups_follow_group_order_not_input_order():
    assert required_groups(("count", "color")) == ("A", "D")
    assert required_groups(ALL4) == ("A", "B", "C", "D")


def test_selection_from_nodes_for_four_node_example():
    pool = ExpertPool.default()
    sel = selection_from_nodes(
        pool,
        ALL4,
        ["A-color-large", "B-shape-medium", "C-spatial-large", "D-count-large"],
        "B-shape-medium",
    )
    assert sel.nodes == (
        "A-color-large",
        "B-shape-medium",
        "C-spatial-large",
        "D-count-large",
    )
    assert sel.target_group == "B"
    assert sel.group_map["B"] == "B-shape-medium"


def test_selection_rejects_missing_or_extra_group_and_bad_target():
    pool = ExpertPool.default()
    with pytest.raises(SelectionError):
        selection_from_nodes(
            pool,
            ALL4,
            ["A-color-large", "B-shape-medium", "C-spatial-large"],
            "B-shape-medium",
        )
    with pytest.raises(SelectionError):
        selection_from_nodes(
            pool,
            ALL4,
            ["A-color-large", "A-color-medium", "C-spatial-large", "D-count-large"],
            "A-color-large",
        )
    with pytest.raises(SelectionError):
        selection_from_nodes(
            pool,
            ("color", "shape"),
            ["A-color-large", "B-shape-medium", "C-spatial-large"],
            "B-shape-medium",
        )


def test_selection_object_rejects_target_not_in_required_group():
    with pytest.raises(SelectionError):
        Selection(
            target="C-spatial-small",
            target_group="C",
            members=(("A", "A-color-small"), ("B", "B-shape-small")),
            required_capabilities=("color", "shape"),
        )

    with pytest.raises(SelectionError):
        Selection(
            target="B-shape-small",
            target_group="B",
            members=(("A", "A-color-small"), ("B", "B-shape-medium")),
            required_capabilities=("color", "shape"),
        )
