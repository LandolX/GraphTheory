"""Directed single-target structural environment tests (ideal capability sets)."""
from __future__ import annotations

import pytest

from adtl.single_target.env import (
    IllegalAction,
    SingleTargetEnv,
    all_nodes_reach_target,
    enumerate_directed_matchings,
    is_acyclic,
)
from adtl.single_target.pool import ExpertPool
from adtl.single_target.selection import selection_from_nodes

ALL4 = ("color", "shape", "spatial", "count")
POOL = ExpertPool.default()
CORE_NODES = ["A-color-large", "B-shape-medium", "C-spatial-large", "D-count-large"]


def _selection(target, nodes=CORE_NODES):
    return selection_from_nodes(POOL, ALL4, nodes, target)


def _amy_env(**kwargs):
    env = SingleTargetEnv.from_selection(_selection("B-shape-medium"), budget=3, rounds=2)
    for k, v in kwargs.items():
        setattr(env, k, v)
    return env


def test_directed_matching_counts_for_four_nodes():
    nodes = ["A-color-large", "B-shape-medium", "C-spatial-large", "D-count-large"]
    # All directed matchings, including empty: 1 + 6*2 + 3*2^2 = 25.
    assert len(enumerate_directed_matchings(nodes)) == 25
    # The target may not teach: 1 + 9 + 6 = 16.
    assert len(enumerate_directed_matchings(nodes, target="B-shape-medium")) == 16
    assert () in enumerate_directed_matchings(nodes, target="B-shape-medium")


def test_amy_plan_is_valid_and_only_target_masters_all_four():
    env = _amy_env()
    env.step((("A-color-large", "B-shape-medium"), ("D-count-large", "C-spatial-large")))
    assert env.knows("B-shape-medium", "color")
    assert env.knows("B-shape-medium", "shape")
    assert env.knows("C-spatial-large", "spatial")
    assert env.knows("C-spatial-large", "count")
    assert not env.knows("B-shape-medium", "spatial")
    assert not env.knows("B-shape-medium", "count")
    assert env.target_mastery_fraction == 0.5
    assert not env.all_nodes_reach_target  # Sam/Mike have not reached Amy yet
    assert not env.terminal_valid

    env.step((("C-spatial-large", "B-shape-medium"),))
    assert env.terminal_valid
    assert env.knows("B-shape-medium", "spatial")
    assert env.knows("B-shape-medium", "count")
    assert env.rounds_done == 2
    assert env.execution_cost == 3
    assert env.used_edges == (
        ("A-color-large", "B-shape-medium"),
        ("C-spatial-large", "B-shape-medium"),
        ("D-count-large", "C-spatial-large"),
    )
    assert env.knows("A-color-large", "color")
    assert env.knows("D-count-large", "count")
    assert not set(ALL4).issubset(env.knowledge["A-color-large"])
    assert not set(ALL4).issubset(env.knowledge["D-count-large"])


def test_amy_plan_rechecks_cleanly():
    env = _amy_env()
    plan = (
        (("A-color-large", "B-shape-medium"), ("D-count-large", "C-spatial-large")),
        (("C-spatial-large", "B-shape-medium"),),
    )
    ok, errors = env.check_plan(plan)
    assert ok and not errors
    assert env.run_plan(plan).valid


def test_target_mike_variant_also_valid():
    env = SingleTargetEnv.from_selection(_selection("C-spatial-large"), budget=3, rounds=2)
    plan = (
        (("A-color-large", "B-shape-medium"), ("D-count-large", "C-spatial-large")),
        (("B-shape-medium", "C-spatial-large"),),
    )
    info = env.run_plan(plan)
    assert info.valid
    assert set(ALL4).issubset(info.knowledge["C-spatial-large"])
    assert info.rounds_used == 2
    assert info.execution_cost == 3


def test_target_cannot_teach_in_any_legal_action():
    env = _amy_env()
    target = env.target
    assert env.legal_actions()
    for action in env.legal_actions():
        for u, _ in action:
            assert u != target
    with pytest.raises(IllegalAction):
        env.step((("B-shape-medium", "A-color-large"),))


def test_cycle_is_masked():
    # Target Sam (D); A->B and B->A would create a cycle in round 2.
    env = SingleTargetEnv.from_selection(_selection("D-count-large"), budget=3, rounds=2)
    env.step((("A-color-large", "B-shape-medium"), ("C-spatial-large", "D-count-large")))
    assert env.is_legal((("B-shape-medium", "A-color-large"),)) is False
    with pytest.raises(IllegalAction):
        env.step((("B-shape-medium", "A-color-large"),))
    assert is_acyclic(env.nodes, env.used_edges)


def test_budget_counts_distinct_directed_edges_but_reuse_costs_each_execution():
    # r=2 task: color + shape; target Amy needs Alice's color.
    sel = selection_from_nodes(
        POOL, ("color", "shape"), ["A-color-large", "B-shape-medium"], "B-shape-medium"
    )
    env = SingleTargetEnv.from_selection(sel, budget=1, rounds=2)
    edge = ("A-color-large", "B-shape-medium")
    assert env.is_legal((edge,))
    env.step((edge,))
    assert env.terminal_valid
    assert env.execution_cost == 1
    # Reuse is allowed and does not consume a second distinct edge; it does cost again.
    assert env.is_legal((edge,))
    env.step((edge,))
    assert env.used_edges == (edge,)
    assert len(env.used_edges) == 1
    assert env.execution_cost == 2


def test_budget_prevents_a_third_distinct_edge():
    env = _amy_env()
    env.budget = 2
    env.rounds = 2
    env.reset()
    env.step((("A-color-large", "B-shape-medium"), ("D-count-large", "C-spatial-large")))
    # C->B would be the third distinct directed edge.
    assert env.is_legal((("C-spatial-large", "B-shape-medium"),)) is False
    # Reusing an already-counted edge is allowed and does not raise the distinct count.
    assert env.is_legal((("D-count-large", "C-spatial-large"),)) is True
    assert env.is_legal(()) is True


def test_no_same_round_relay_via_matching_and_snapshot():
    # With one edge per node in a matching, a student cannot also be a teacher
    # in that same round. Verify the explicit round-start snapshot in step().
    env = _amy_env()
    env.step((("A-color-large", "B-shape-medium"),))
    # Amy has learned color but cannot teach this same round because the round
    # is already over; the next round is a new matching.
    assert env.knows("B-shape-medium", "color")
    assert env.knows("B-shape-medium", "shape")
    assert not env.all_nodes_reach_target


def test_all_nodes_reach_target_utility_and_initial_state():
    env = _amy_env()
    assert not env.terminal_valid
    assert not all_nodes_reach_target(env.nodes, (), env.target)
    env.step((("A-color-large", "B-shape-medium"), ("D-count-large", "C-spatial-large")))
    assert not env.all_nodes_reach_target
    env.step((("C-spatial-large", "B-shape-medium"),))
    assert env.all_nodes_reach_target
    assert env.target_success


def test_plan_can_stop_early_for_two_capability_task():
    sel = selection_from_nodes(
        POOL, ("color", "shape"), ["A-color-large", "B-shape-medium"], "B-shape-medium"
    )
    env = SingleTargetEnv.from_selection(sel, budget=1, rounds=2)
    info = env.run_plan(((("A-color-large", "B-shape-medium"),),))
    assert info.valid
    assert info.rounds_used == 1
    assert info.target_success
