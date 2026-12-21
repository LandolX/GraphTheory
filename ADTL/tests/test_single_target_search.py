"""Exhaustive ideal-structure search baseline tests."""
from __future__ import annotations

from adtl.single_target.pool import ExpertPool
from adtl.single_target.search import (
    find_plan_for_nodes,
    search_selection,
    summarize_search,
)
from adtl.single_target.selection import enumerate_target_first, selection_from_nodes

ALL4 = ("color", "shape", "spatial", "count")
POOL = ExpertPool.default()


def test_all_target_first_selections_are_structurally_feasible_at_b3_t2():
    summary = summarize_search(POOL, ALL4, budget=3, rounds=2)
    assert summary.n_selections == 324
    assert summary.n_feasible == 324
    assert summary.n_feasible_by_target_group == {"A": 81, "B": 81, "C": 81, "D": 81}
    assert set(summary.first_feasible_by_target_group) == {"A", "B", "C", "D"}
    for outcome in summary.first_feasible_by_target_group.values():
        assert outcome.valid
        assert outcome.target_success
        assert outcome.all_nodes_reach_target
        assert outcome.rounds_used <= 2
        assert len(outcome.used_edges) <= 3


def test_budget_two_or_one_round_is_infeasible_for_all_four():
    assert summarize_search(POOL, ALL4, budget=2, rounds=2).n_feasible == 0
    assert summarize_search(POOL, ALL4, budget=3, rounds=1).n_feasible == 0
    assert summarize_search(POOL, ALL4, budget=2, rounds=3).n_feasible == 0


def test_two_and_three_capability_tasks_are_structurally_feasible():
    s2 = summarize_search(POOL, ("color", "shape"), budget=1, rounds=1)
    assert (s2.n_selections, s2.n_feasible) == (18, 18)
    s3 = summarize_search(POOL, ("color", "shape", "spatial"), budget=2, rounds=2)
    assert (s3.n_selections, s3.n_feasible) == (81, 81)


def test_named_amy_and_mike_examples_find_valid_plans():
    nodes = [
        "A-color-large",
        "B-shape-medium",
        "C-spatial-large",
        "D-count-large",
    ]
    amy = find_plan_for_nodes(POOL, ALL4, nodes, "B-shape-medium", budget=3, rounds=2)
    mike = find_plan_for_nodes(POOL, ALL4, nodes, "C-spatial-large", budget=3, rounds=2)
    assert amy is not None and amy.valid
    assert mike is not None and mike.valid
    assert amy.selection.target == "B-shape-medium"
    assert mike.selection.target == "C-spatial-large"


def test_search_result_obeys_target_no_outgoing_and_budget():
    for selection in list(enumerate_target_first(POOL, ALL4))[:25]:
        outcome = search_selection(selection, budget=3, rounds=2)
        if outcome is None:
            continue
        for matching in outcome.plan:
            for u, _v in matching:
                assert u != selection.target
        assert len(outcome.used_edges) <= 3
