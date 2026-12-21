"""E3 plans：匹配枚举/预算/连通/复用/静态 baseline/plan-file 解析。"""
from __future__ import annotations

import pytest

from adtl.topology.plans import (
    PlanError,
    baseline_feasibility,
    can_complete_connectivity,
    cumulative_edges,
    enumerate_matchings,
    is_connected,
    legal_matchings,
    normalize_matching,
    normalize_plan,
    plan_from_payload,
    plan_to_lists,
    static_plan,
    validate_matching_action,
    validate_plan,
)

NODES = ["A", "B", "C", "D"]


def test_enumerate_matchings_counts_and_validity():
    assert len(enumerate_matchings(NODES)) == 10  # M_4 = 10
    assert len(enumerate_matchings([f"n{i}" for i in range(8)])) == 764  # 电话数
    for m in enumerate_matchings(NODES):
        assert m == normalize_matching(m)
        assert m == tuple(sorted(m))
        if m:
            for i in range(len(m)):
                for j in range(i + 1, len(m)):
                    assert set(m[i]).isdisjoint(set(m[j]))  # matching
        for u, v in m:
            assert u < v and u != v


def test_matching_and_plan_normalization_errors():
    assert normalize_matching([("B", "A")]) == (("A", "B"),)
    with pytest.raises(ValueError):
        normalize_matching([("A", "A")])
    with pytest.raises(ValueError):
        normalize_matching([("A", "B"), ("A", "C")])
    with pytest.raises(ValueError):
        normalize_matching([("A", "B"), ("B", "A")])  # duplicate after canonicalization
    assert normalize_plan([[]]) == ((),)


def test_validate_plan_constraints():
    path = [[("A", "B"), ("C", "D")], [("B", "C")]]
    assert validate_plan(path, NODES, budget=3, rounds=2) == []
    assert cumulative_edges(path) == [("A", "B"), ("C", "D"), ("B", "C")]
    assert is_connected(cumulative_edges(path), NODES)

    # per-round matching violation
    bad_matching = [[("A", "B"), ("A", "C")]]
    errs = validate_plan(bad_matching, NODES, budget=3, rounds=2)
    assert any("一对一" in e for e in errs)

    # budget exceeded (cumulative distinct edges)
    errs = validate_plan([[("A", "B")], [("A", "C")], [("A", "D")]], NODES, budget=2, rounds=3)
    assert any("预算超限" in e for e in errs)

    # disconnected final graph
    errs = validate_plan([[("A", "B")]], NODES, budget=3, rounds=2)
    assert any("不连通" in e for e in errs)
    assert validate_plan([[("A", "B")]], NODES, budget=3, rounds=2, require_connected=False) == []

    # reuse forbid：三轮 plan 第 3 轮复用第 1 轮旧边（累计图已连通）
    plan_reuse = [[("A", "B"), ("C", "D")], [("B", "C")], [("A", "B")]]
    assert validate_plan(plan_reuse, NODES, budget=3, rounds=3, reuse_allowed=True) == []
    errs = validate_plan(plan_reuse, NODES, budget=3, rounds=3, reuse_allowed=False)
    assert any("reuse=forbid" in e for e in errs)

    # rounds length checks
    assert any("> rounds" in e for e in validate_plan(path + [[]], NODES, budget=3, rounds=2))
    assert any("!=" in e for e in validate_plan([], NODES, budget=3, rounds=2, require_exact_rounds=True))
    # unknown node
    assert any("未知节点" in e for e in validate_plan([[("A", "Z")]], NODES, budget=3, rounds=2, require_connected=False))


def test_completion_feasibility_and_legal_actions_hard_mask():
    # 4 nodes, T=2, B=3: need 3 edges; round 0 legal actions must be 2-edge matchings
    legal = legal_matchings(NODES, set(), 0, 2, 3, connectivity_required=True, reuse_allowed=True)
    assert len(legal) == 3
    assert all(len(m) == 2 for m in legal)
    assert () not in legal  # selecting empty cannot complete connectivity in remaining 1 round (k=4 > 2)
    assert can_complete_connectivity(NODES, set(), 3, 2) is True
    assert can_complete_connectivity(NODES, set(), 3, 1) is False  # 4 components need log2(4)=2 rounds
    assert can_complete_connectivity(NODES, set(), 2, 2) is False  # need 3 edges, budget 2

    # after taking one 2-edge matching (components=2), round 1 must be an edge between components
    first = legal[0]
    after = set(first)
    legal2 = legal_matchings(NODES, after, 1, 2, 3, connectivity_required=True, reuse_allowed=True)
    assert legal2
    comps = [set(g) for g in __import__("adtl.topology.plans", fromlist=["components"]).components(NODES, after)]
    assert len(comps) == 2
    for m in legal2:
        assert len(m) == 1
        assert any((u in comps[0] and v in comps[1]) or (u in comps[1] and v in comps[0]) for u, v in m)
    assert validate_matching_action((), NODES, after, 3, 1, 2, connectivity_required=True) != []
    assert validate_matching_action((), NODES, after, 3, 1, 2, connectivity_required=False) == []

    # reuse forbid: old edges not legal
    legal_reuse = legal_matchings(NODES, after, 1, 2, 3, connectivity_required=True, reuse_allowed=False)
    assert legal_reuse
    for m in legal_reuse:
        assert not (set(m) & after)


def test_static_baseline_generation_and_infeasible_reports():
    # path A-B-C-D over T=2, B=3; chain via capability order; random deterministic
    native = {"A": "color", "B": "shape", "C": "spatial", "D": "count"}
    path = static_plan("path", NODES, budget=3, rounds=2, native_capabilities=native)
    assert path.feasible and path.plan is not None and validate_plan(path.plan, NODES, 3, 2) == []
    assert cumulative_edges(path.plan) == [("A", "B"), ("C", "D"), ("B", "C")]
    chain = static_plan("chain", NODES, budget=3, rounds=2, native_capabilities=native)
    assert chain.feasible and chain.plan is not None
    r1 = static_plan("random", NODES, budget=3, rounds=2, seed=7)
    r2 = static_plan("random", NODES, budget=3, rounds=2, seed=7)
    assert r1.feasible and r1.plan == r2.plan
    assert validate_plan(r1.plan, NODES, 3, 2) == []

    star = static_plan("star", NODES, budget=3, rounds=2, hub="A")
    assert not star.feasible and star.plan is None and any("排入" in e for e in star.errors)
    star3 = static_plan("star", NODES, budget=3, rounds=3, hub="A")
    assert star3.feasible and star3.plan is not None

    cyc = static_plan("cycle", NODES, budget=3, rounds=2)
    assert not cyc.feasible and any("预算超限" in e for e in cyc.errors)
    cyc4 = static_plan("cycle", NODES, budget=4, rounds=2)
    assert cyc4.feasible and cyc4.plan is not None

    comp2 = static_plan("complete", NODES, budget=3, rounds=2)
    assert not comp2.feasible and comp2.unbounded
    comp3 = static_plan("complete", NODES, budget=3, rounds=3)
    assert comp3.feasible and comp3.unbounded and comp3.n_distinct_edges == 6
    assert comp3.notes and "unbounded" in " ".join(comp3.notes)

    none = static_plan("none", NODES, budget=3, rounds=2)
    assert none.feasible and none.plan == ((), ())
    assert validate_plan(none.plan, NODES, 3, 2, require_connected=False) == []

    all_baselines = baseline_feasibility(NODES, 3, 2, native_capabilities=native)
    assert set(all_baselines) == {"path", "star", "chain", "cycle", "random", "complete", "none"}
    assert all_baselines["path"]["feasible"] and not all_baselines["star"]["feasible"]


def test_plan_from_payload_ids_and_indices():
    nodes, plan = plan_from_payload({"nodes": NODES, "rounds": [[["A", "B"], ["C", "D"]], [["B", "C"]]]})
    assert nodes == NODES and plan_to_lists(plan) == [[["A", "B"], ["C", "D"]], [["B", "C"]]]
    nodes2, plan2 = plan_from_payload({"rounds": [[[0, 1], [2, 3]], [[1, 2]]]}, default_nodes=NODES)
    assert nodes2 == NODES and plan2 == plan
    nodes3, plan3 = plan_from_payload([[["A", "B"]]], default_nodes=NODES)
    assert nodes3 == NODES and plan3 == ((("A", "B"),),)
    with pytest.raises(ValueError):
        plan_from_payload({"nodes": NODES, "rounds": [[[0, 9]]]})
    with pytest.raises(ValueError):
        plan_from_payload({"nodes": NODES})
