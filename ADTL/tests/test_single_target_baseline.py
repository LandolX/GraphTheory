"""Graph baseline + synthetic heterogeneous transfer smoke tests."""
from __future__ import annotations

import pytest

from adtl.single_target.baselines import graph_baseline
from adtl.single_target.env import SingleTargetEnv
from adtl.single_target.pool import Expert, ExpertPool
from adtl.single_target.selection import enumerate_target_first
from adtl.single_target.synthetic import (
    SyntheticModelError,
    evaluate_synthetic_plan,
    random_synthetic_model,
    static_synthetic_graph_weights,
    synthetic_oracle,
)

ALL4 = ("color", "shape", "spatial", "count")
POOL = ExpertPool.default()
SYNTHETIC = dict(
    native_low=0.60,
    native_high=0.90,
    gain_low=0.50,
    gain_high=0.95,
    threshold=0.5,
)


def test_graph_baseline_returns_structurally_valid_plan_and_selection():
    model = random_synthetic_model(POOL, ALL4, seed=0, **SYNTHETIC)
    edge_w, node_w = static_synthetic_graph_weights(model, POOL)
    out = graph_baseline(
        POOL,
        ALL4,
        budget=3,
        rounds=2,
        edge_weights=edge_w,
        node_weights=node_w,
    )
    assert out is not None
    assert out.solver == "exact_schedulable"
    assert out.selection.target in out.selection.nodes
    assert out.selection.nodes == tuple(
        n for _g, n in out.selection.members
    )
    assert len(out.tree_edges) == 3
    assert out.n_candidate_selections == 324
    env = SingleTargetEnv.from_selection(out.selection, budget=3, rounds=2)
    ok, errors = env.check_plan(out.plan)
    assert ok, errors
    assert out.objective == pytest.approx(out.tree_weight + out.node_weight)


def test_graph_baseline_with_edmonds_is_structurally_valid_when_found():
    model = random_synthetic_model(POOL, ALL4, seed=0, **SYNTHETIC)
    edge_w, node_w = static_synthetic_graph_weights(model, POOL)
    out = graph_baseline(
        POOL,
        ALL4,
        budget=3,
        rounds=2,
        edge_weights=edge_w,
        node_weights=node_w,
        solver="edmonds",
    )
    # It is allowed to miss if the unconstrained maximum tree is not
    # schedulable at T=2; if it returns, it must be a legal v1 plan.
    if out is not None:
        env = SingleTargetEnv.from_selection(out.selection, budget=3, rounds=2)
        ok, errors = env.check_plan(out.plan)
        assert ok, errors


def test_graph_baseline_rejects_budget_smaller_than_tree():
    model = random_synthetic_model(POOL, ALL4, seed=0, **SYNTHETIC)
    edge_w, node_w = static_synthetic_graph_weights(model, POOL)
    assert (
        graph_baseline(
            POOL,
            ALL4,
            budget=2,
            rounds=2,
            edge_weights=edge_w,
            node_weights=node_w,
        )
        is None
    )


def test_synthetic_model_initial_state_is_native_only():
    model = random_synthetic_model(POOL, ALL4, seed=0, **SYNTHETIC)
    selection = next(iter(enumerate_target_first(POOL, ALL4)))
    initial = model.initial_state(selection.nodes)
    for node in selection.nodes:
        native = Expert.from_node_id(node).native_capability
        assert initial[node][native] == pytest.approx(model.native_accuracy[node])
        for c in ALL4:
            if c != native:
                assert initial[node][c] == 0.0


def test_synthetic_evaluate_rejects_structurally_invalid_plan():
    model = random_synthetic_model(POOL, ALL4, seed=0, **SYNTHETIC)
    selection = next(iter(enumerate_target_first(POOL, ALL4)))
    # target teaches -> illegal under A5
    bad_plan = (((selection.target, next(n for n in selection.nodes if n != selection.target)),),)
    with pytest.raises(SyntheticModelError):
        evaluate_synthetic_plan(
            selection, bad_plan, model, budget=3, rounds=2
        )


def test_synthetic_oracle_is_valid_and_graph_baseline_does_not_require_true_model():
    model = random_synthetic_model(POOL, ALL4, seed=0, **SYNTHETIC)
    oracle = synthetic_oracle(POOL, ALL4, budget=3, rounds=2, model=model)
    assert oracle is not None
    env = SingleTargetEnv.from_selection(oracle.selection, budget=3, rounds=2)
    ok, errors = env.check_plan(oracle.plan)
    assert ok, errors
    assert oracle.metrics.target_success in (True, False)

    edge_w, node_w = static_synthetic_graph_weights(model, POOL)
    baseline = graph_baseline(
        POOL,
        ALL4,
        budget=3,
        rounds=2,
        edge_weights=edge_w,
        node_weights=node_w,
    )
    assert baseline is not None
    metrics = evaluate_synthetic_plan(
        baseline.selection,
        baseline.plan,
        model,
        budget=3,
        rounds=2,
    )
    # The static baseline is not expected to match the oracle, but its plan
    # must be evaluated by the same synthetic dynamics.
    assert 0.0 <= metrics.target_utility <= 1.0
    assert metrics.execution_cost == 3


def test_synthetic_oracle_scope_is_explicitly_b_r_minus_one():
    model = random_synthetic_model(POOL, ALL4, seed=0, **SYNTHETIC)
    with pytest.raises(SyntheticModelError):
        synthetic_oracle(POOL, ALL4, budget=4, rounds=2, model=model)
