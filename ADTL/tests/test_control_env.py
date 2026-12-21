"""E4 control env/state 测试：匹配枚举、硬约束（匹配/预算/复用/连通）、state/特征、12 节点拒绝。"""
from __future__ import annotations

import pytest
import torch

from adtl.control.state import (
    action_pair_keys,
    build_features,
    edge_key,
    feature_dims,
    normalize_action,
    snapshot_from_env,
)
from adtl.control.toy_env import ToyTopologyEnv, enumerate_matchings
from adtl.labels import CAPABILITIES


def _env(**kw):
    base = dict(budget=4, rounds=2, nodes=4, seed=0, jitter=0.0)
    base.update(kw)
    return ToyTopologyEnv(**base)


def test_matching_enumeration_counts():
    assert len(enumerate_matchings(["a", "b"])) == 2  # empty + one edge
    assert len(enumerate_matchings(["a", "b", "c", "d"])) == 10  # M4 = 1 + 6 + 3
    assert len(enumerate_matchings(["a", "b", "c", "d", "e", "f"])) == 76  # M6 = 1+15+45+15
    ms = enumerate_matchings(["a", "b", "c", "d"])
    assert () in ms
    for m in ms:
        nodes = [x for e in m for x in e]
        assert len(nodes) == len(set(nodes))  # 一对一
        assert all(u < v for u, v in m)
        assert list(m) == sorted(m)


def test_action_normalization_and_plan_export_format():
    from adtl.control.algos import plan_export_dict

    assert normalize_action(None) == ()
    assert normalize_action([("B", "A")]) == (("A", "B"),)
    assert normalize_action([("b", "a"), ("c", "d")]) == (("a", "b"), ("c", "d"))
    d = plan_export_dict(["A-color-medium", "B-shape-medium"], [(), [("B-shape-medium", "A-color-medium")]])
    assert d == {"nodes": ["A-color-medium", "B-shape-medium"], "rounds": [[], [["A-color-medium", "B-shape-medium"]]]}


def test_legal_actions_hard_mask_budget_and_connectivity():
    env = _env(budget=3, rounds=2)
    env.reset(seed=0)
    legal = env.legal_actions()
    # S=4, T=2, B=3：首轮空匹配无法在 1 轮内连通 4 节点 → 不合法；合法数 9（6 单边 + 3 双完美匹配）
    assert () not in legal
    assert len(legal) == 9
    # 所有合法动作的累计不同边 ≤ B
    for m in legal:
        assert len(set(normalize_action(m))) <= 3
    # 所有合法动作都可通过后续合法动作完成连通（硬约束预判）
    for m in legal:
        env.reset(seed=0)
        env.step(m)
        legal2 = env.legal_actions()
        assert legal2
        for m2 in legal2:
            p = (normalize_action(m), normalize_action(m2))
            env.reset(seed=0)
            # 最终累计图连通（全部 4 节点）
            info = env.run_plan(list(p))
            assert info["done"] is True
            edges = {tuple(e) for e in info["distinct_edges"]}
            assert len(edges) <= 3
            # 连通性检查：BFS
            adj = {n: set() for n in env.nodes}
            for u, v in edges:
                adj[u].add(v)
                adj[v].add(u)
            seen, stack = {env.nodes[0]}, [env.nodes[0]]
            while stack:
                x = stack.pop()
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            assert len(seen) == 4


def test_step_rejects_illegal_actions():
    env = _env(budget=3, rounds=2)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="非法动作"):
        env.step(())  # 首轮空匹配不满足可行性
    with pytest.raises(ValueError, match="非法动作"):
        env.step((("A-color-medium", "B-shape-medium"), ("A-color-medium", "C-spatial-medium")))  # 非匹配（A 用两次）

    # 超出预算：B=2, T=2 无法连通 4 节点 → 构造时直接拒绝
    with pytest.raises(ValueError, match="不可行"):
        _env(budget=2, rounds=2)
    with pytest.raises(ValueError, match="不可行"):
        _env(budget=4, rounds=1)


def test_budget_reuse_and_connectivity_modes():
    # reuse forbid：任何一轮都不能复用旧边（T=3 留出复用机会）
    env = _env(budget=4, rounds=3, reuse="forbid")
    env.reset(seed=0)
    m0 = (("A-color-medium", "B-shape-medium"), ("C-spatial-medium", "D-count-medium"))
    assert normalize_action(m0) in [normalize_action(x) for x in env.legal_actions()]
    env.step(m0)
    used = set(normalize_action(m0))
    legal1 = env.legal_actions()
    assert legal1
    for m in legal1:
        assert not (set(normalize_action(m)) & used)
    bridge = (("A-color-medium", "C-spatial-medium"),)
    assert normalize_action(bridge) in [normalize_action(x) for x in legal1]
    env.step(bridge)
    used |= set(normalize_action(bridge))
    legal2 = env.legal_actions()
    assert legal2
    for m in legal2:
        assert not (set(normalize_action(m)) & used)

    # reuse allow：T=3 时，连通后剩余轮次可以复用旧边（也允许空匹配）
    env2 = _env(budget=4, rounds=3, reuse="allow")
    env2.reset(seed=0)
    env2.step(m0)
    legal1 = [normalize_action(x) for x in env2.legal_actions()]
    assert normalize_action(bridge) in legal1
    env2.step(bridge)
    legal2 = [normalize_action(x) for x in env2.legal_actions()]
    assert () in legal2, "连通后空匹配应合法"
    assert any(set(m) & set(normalize_action(m0)) for m in legal2), "allow 时应允许复用旧边"
    env2.reset(seed=0)
    info = env2.run_plan([m0, bridge, ()])
    assert info["done"] is True and info["distinct_edge_count"] == 3

    # connectivity none：空匹配在首轮合法；全空计划可行（T=1，B=4，无连通要求）
    env3 = _env(budget=4, rounds=1, connectivity="none")
    env3.reset(seed=0)
    assert () in [normalize_action(x) for x in env3.legal_actions()]
    info = env3.run_plan([()])
    assert info["done"] is True
    assert info["distinct_edges"] == []
    assert info["objective"] == pytest.approx(info["initial_objective"], abs=1e-9)


def test_reset_restores_state_and_transfer_changes_objective():
    env = _env(budget=4, rounds=2, jitter=0.0)
    env.reset(seed=0)
    init_state = env.state()
    m0 = (("A-color-medium", "B-shape-medium"), ("C-spatial-medium", "D-count-medium"))
    info1 = env.step(m0)
    assert env.round == 1
    after = env.state()
    assert after["cap_accuracy"] != init_state["cap_accuracy"]
    assert info1["reward"] != 0.0
    env.reset(seed=0)
    again = env.state()
    assert again["cap_accuracy"] == init_state["cap_accuracy"]
    assert again["round"] == 0 and again["edges"] == []
    # 完整 plan 的 terminal 累计 reward 与 final_evaluate 一致
    env.reset(seed=0)
    plan = [m0, (("A-color-medium", "C-spatial-medium"),)]
    info = env.run_plan(plan)
    fin = env.final_evaluate()
    assert fin["done"] is True
    assert info["terminal_reward"] == pytest.approx(fin["terminal_reward"])
    assert fin["coverage"] == info["coverage"] and fin["objective"] == pytest.approx(info["objective"])


def test_run_plan_errors():
    env = _env()
    env.reset(seed=0)
    env.step((("A-color-medium", "B-shape-medium"),))
    with pytest.raises(RuntimeError, match="reset"):
        env.run_plan([(), ()])
    env.reset(seed=0)
    with pytest.raises(ValueError, match="plan 长度"):
        env.run_plan([()])
    env.reset(seed=0)
    with pytest.raises(ValueError, match="非法动作"):
        env.run_plan([(), ()])


def test_state_and_features_shapes():
    env = _env(jitter=0.02)
    info = env.reset(seed=3)
    snap = snapshot_from_env(env, info)
    assert snap.nodes == env.nodes
    assert snap.capabilities == CAPABILITIES
    assert snap.round == 0 and snap.rounds == 2
    assert snap.budget == 4 and snap.budget_remaining == 4
    assert snap.required == CAPABILITIES
    assert snap.known["A-color-medium"] == ["color"]  # native 0.9 ≥ 0.6；jitter 0.02 仍 > 0.6
    assert snap.native_capability["C-spatial-medium"] == "spatial"
    feats = build_features(snap)
    dims = feature_dims(4)
    assert feats["node"].shape == (4, dims["node"])
    assert feats["global"].shape == (dims["global"],)
    assert feats["pair"].shape == (6, dims["pair"])  # C(4,2)
    assert len(feats["pair_keys"]) == 6
    assert feats["edge_index"].shape == (2, 0)  # 初始无边
    assert all(torch.isfinite(x).all() for x in (feats["node"], feats["global"], feats["pair"]))
    # 走一步后累计边进入消息传递图
    m = (("A-color-medium", "B-shape-medium"),)
    env.step(m)
    snap2 = snapshot_from_env(env, info)
    assert len(snap2.edges) == 1
    assert len(snap2.known) == 4
    f2 = build_features(snap2)
    assert f2["edge_index"].shape == (2, 2)  # 无向边 → 两个方向
    assert f2["edge_attr"].shape[0] == 2
    # 动作对 key 规范化
    assert action_pair_keys([("B-shape-medium", "A-color-medium")]) == [("A-color-medium", "B-shape-medium")]
    assert edge_key("B", "A") == ("A", "B")


def test_node_limit_and_required_validation():
    with pytest.raises(ValueError, match="n_nodes<=8"):
        ToyTopologyEnv(nodes=9, budget=10, rounds=4)
    with pytest.raises(ValueError, match="n_nodes<=8"):
        ToyTopologyEnv(nodes=12, budget=12, rounds=4)
    with pytest.raises(ValueError, match="未知能力"):
        ToyTopologyEnv(required_capabilities=["color", "nope"])
    with pytest.raises(ValueError, match="至少需要"):
        ToyTopologyEnv(nodes=1)
    env = _env()
    assert env.nodes == ["A-color-medium", "B-shape-medium", "C-spatial-medium", "D-count-medium"]
    assert env.required_capabilities == CAPABILITIES
    assert env.budget == 4 and env.rounds == 2 and env.T == 2 and env.B == 4


def test_unknown_env_state_falls_back_gracefully():
    """适配层：只有 env.nodes/budget/rounds 与 info.capability_accuracy 时也能构造快照（E3 兜底）。"""
    class _Mini:
        nodes = ["n1", "n2"]
        budget = 2
        rounds = 1
        required_capabilities = ["color", "shape"]
        round = 0
        def reset(self):
            return {"capability_accuracy": {"color": {"n1": 0.8, "n2": 0.1}, "shape": {"n1": 0.1, "n2": 0.7}}, "round": 0}
        def legal_actions(self):
            return [()]
        def state(self):
            return {
                "nodes": ["n1", "n2"],
                "cap_accuracy": {"n1": {"color": 0.8, "shape": 0.1}, "n2": {"color": 0.1, "shape": 0.7}},
                "known": {"n1": ["color"], "n2": ["shape"]},
                "native_capability": {"n1": "color", "n2": "shape"},
                "scale": {"n1": 12.0, "n2": 86.0},
                "degree": {"n1": 0, "n2": 0},
                "recent_involved": {"n1": False, "n2": False},
                "involved": {"n1": True, "n2": True},
                "edges": [{"u": "n1", "v": "n2", "last_used_round": 0, "used_count": 1}],
                "required_capabilities": ["color", "shape"],
                "budget": 2,
                "budget_remaining": 1,
                "round": 0,
                "rounds": 1,
            }

    mini = _Mini()
    snap = snapshot_from_env(mini, mini.reset())
    assert snap.nodes == ["n1", "n2"]
    assert snap.edges == {("n1", "n2"): {"last_used_round": 0.0, "used_count": 1.0}}
    assert snap.ever_involved["n1"] is True  # involved 兜底
    f = build_features(snap)
    assert f["node"].shape[0] == 2 and f["pair"].shape[0] == 1
