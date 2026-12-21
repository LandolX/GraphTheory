"""Graph-theoretic baseline primitives for v1 (arborescence / schedule / matching)."""
from __future__ import annotations

import itertools
import random

import pytest

from adtl.single_target.env import (
    SingleTargetEnv,
    all_nodes_reach_target,
    is_acyclic,
)
from adtl.single_target.graph import (
    GraphError,
    best_schedulable_tree,
    enumerate_in_arborescences,
    max_weight_in_arborescence,
    schedule_arborescence,
    weighted_directed_matching,
)
from adtl.single_target.pool import ExpertPool
from adtl.single_target.selection import selection_from_nodes

ALL4 = ("color", "shape", "spatial", "count")
POOL = ExpertPool.default()
NODES = ["A-color-large", "B-shape-medium", "C-spatial-large", "D-count-large"]
TARGET = "B-shape-medium"


def _random_weights(nodes, *, seed=0, target=None):
    rng = random.Random(seed)
    weights = {}
    for u in nodes:
        for v in nodes:
            if u == v or u == target:
                continue
            weights[(u, v)] = rng.uniform(-2.0, 2.0)
    return weights


def _brute_arborescence(nodes, target, weights):
    others = [n for n in nodes if n != target]
    best = None
    for parents in itertools.product(nodes, repeat=len(others)):
        if any(p == n for n, p in zip(others, parents)):
            continue
        edges = tuple(sorted((n, p) for n, p in zip(others, parents)))
        if not (
            all_nodes_reach_target(nodes, edges, target)
            and is_acyclic(nodes, edges)
        ):
            continue
        score = sum(weights[(u, v)] for u, v in edges)
        if best is None or score > best[0]:
            best = (score, edges)
    return best


@pytest.mark.parametrize("seed", range(8))
def test_edmonds_matches_bruteforce_for_small_graphs(seed):
    weights = _random_weights(NODES, seed=seed, target=TARGET)
    tree = max_weight_in_arborescence(NODES, TARGET, weights)
    score = sum(weights[e] for e in tree)
    best = _brute_arborescence(NODES, TARGET, weights)
    assert best is not None
    assert len(tree) == len(NODES) - 1
    assert all(u != TARGET for u, _v in tree)
    assert all_nodes_reach_target(NODES, tree, TARGET)
    assert score == pytest.approx(best[0])
    assert tree == best[1] or score == pytest.approx(best[0])


def test_edmonds_ignores_target_outgoing_and_requires_reachability():
    weights = _random_weights(NODES, seed=0, target=TARGET)
    weights[(TARGET, "A-color-large")] = 100.0
    tree = max_weight_in_arborescence(NODES, TARGET, weights)
    assert all(u != TARGET for u, _v in tree)

    # Remove all arcs converging on target: no target-rooted arborescence.
    broken = {e: w for e, w in weights.items() if e[1] != TARGET}
    with pytest.raises(GraphError):
        max_weight_in_arborescence(NODES, TARGET, broken)


def test_arborescence_enumeration_is_exactly_cayley_count():
    trees = list(enumerate_in_arborescences(NODES, TARGET))
    assert len(trees) == 4 ** (4 - 2)  # Cayley, fixed root
    for tree in trees:
        assert len(tree) == 3
        assert all(u != TARGET for u, _v in tree)
        assert all_nodes_reach_target(NODES, tree, TARGET)


@pytest.mark.parametrize("rounds,expected", [(1, False), (2, True), (3, True)])
def test_scheduler_fits_balanced_tree(rounds, expected):
    tree = (
        ("A-color-large", TARGET),
        ("D-count-large", "C-spatial-large"),
        ("C-spatial-large", TARGET),
    )
    plan = schedule_arborescence(NODES, TARGET, tree, rounds=rounds)
    assert (plan is not None) is expected
    if plan is not None:
        env = SingleTargetEnv.from_selection(
            selection_from_nodes(POOL, ALL4, NODES, TARGET),
            budget=3,
            rounds=rounds,
        )
        ok, errors = env.check_plan(plan)
        assert ok, errors


@pytest.mark.parametrize("rounds", [1, 2])
def test_scheduler_rejects_star_to_target_too_early(rounds):
    star = (
        ("A-color-large", TARGET),
        ("C-spatial-large", TARGET),
        ("D-count-large", TARGET),
    )
    assert schedule_arborescence(NODES, TARGET, star, rounds=rounds) is None
    plan = schedule_arborescence(NODES, TARGET, star, rounds=3)
    assert plan is not None and len(plan) == 3


def test_scheduler_rejects_chain_that_needs_three_rounds_at_two():
    chain = (
        ("D-count-large", "C-spatial-large"),
        ("C-spatial-large", "A-color-large"),
        ("A-color-large", TARGET),
    )
    assert schedule_arborescence(NODES, TARGET, chain, rounds=2) is None
    plan = schedule_arborescence(NODES, TARGET, chain, rounds=3)
    assert plan is not None
    env = SingleTargetEnv.from_selection(
        selection_from_nodes(POOL, ALL4, NODES, TARGET), budget=3, rounds=3
    )
    ok, errors = env.check_plan(plan)
    assert ok, errors


def test_best_schedulable_tree_respects_round_cap():
    weights = _random_weights(NODES, seed=11, target=TARGET)
    found = best_schedulable_tree(NODES, TARGET, weights, rounds=2)
    assert found is not None
    tree, plan, score = found
    assert score == pytest.approx(sum(weights[e] for e in tree))
    assert len(plan) <= 2
    env = SingleTargetEnv.from_selection(
        selection_from_nodes(POOL, ALL4, NODES, TARGET), budget=3, rounds=2
    )
    ok, errors = env.check_plan(plan)
    assert ok, errors


def test_weighted_directed_matching_matches_bruteforce():
    def brute(weights):
        best_score, best_edges = 0.0, ()

        def rec(remaining, cur, score):
            nonlocal best_score, best_edges
            if score > best_score + 1e-12:
                best_score, best_edges = score, tuple(sorted(cur))
            for i, u in enumerate(remaining):
                for v in remaining[i + 1 :]:
                    for a, b in ((u, v), (v, u)):
                        if a == TARGET:
                            continue
                        w = weights.get((a, b))
                        if w is None or w <= 0:
                            continue
                        rec(
                            [x for x in remaining if x not in (u, v)],
                            cur + [(a, b)],
                            score + w,
                        )

        rec(list(NODES), [], 0.0)
        return best_edges, best_score

    for seed in range(10):
        weights = {
            (u, v): random.Random(seed * 100 + i + j).uniform(-1, 1)
            for i, u in enumerate(NODES)
            for j, v in enumerate(NODES)
            if u != v
        }
        got = weighted_directed_matching(NODES, weights, target=TARGET)
        got_score = sum(weights[e] for e in got)
        expected, expected_score = brute(weights)
        assert got_score == pytest.approx(expected_score)
        assert all(u != TARGET for u, _v in got)
        # a matching: no node is used by two edges
        flat = [n for e in got for n in e]
        assert len(flat) == len(set(flat))


def test_matching_decoder_skips_nonpositive_and_obeys_allowed_edges():
    weights = {
        ("A-color-large", TARGET): 0.9,
        ("D-count-large", "C-spatial-large"): 0.8,
        (TARGET, "C-spatial-large"): 10.0,  # target may not teach
    }
    got = weighted_directed_matching(NODES, weights, target=TARGET)
    assert got == (("A-color-large", TARGET), ("D-count-large", "C-spatial-large"))
    only = weighted_directed_matching(
        NODES,
        weights,
        target=TARGET,
        allowed_edges=[("A-color-large", TARGET)],
    )
    assert only == (("A-color-large", TARGET),)
    # A cannot both teach the target and receive from C in one round: the
    # heavier C->A orientation wins and excludes A->target.
    got_exclusive = weighted_directed_matching(
        NODES,
        {
            ("A-color-large", TARGET): 0.9,
            ("C-spatial-large", "A-color-large"): 2.0,
        },
        target=TARGET,
    )
    assert got_exclusive == (("C-spatial-large", "A-color-large"),)
    none = weighted_directed_matching(
        NODES,
        {("A-color-large", TARGET): 0.0, ("C-spatial-large", TARGET): -1.0},
        target=TARGET,
    )
    assert none == ()
