"""E3 TopologyEnv：reset/legal_actions/step/run_plan/final_evaluate、KD 改变/可复现、support-K、非法动作硬掩码。"""
from __future__ import annotations

import pytest

from adtl.topology.env import TopologyEnv
from adtl.topology.plans import PlanError, static_plan, validate_matching_action
from adtl.topology.probe import build_probe_samples, load_labeled_samples

CAPS = ["color", "shape", "spatial", "count"]
MOCK_NODES = [
    {"id": "A-color-small", "mock": True},
    {"id": "B-shape-small", "mock": True},
    {"id": "C-spatial-small", "mock": True},
    {"id": "D-count-small", "mock": True},
]


@pytest.fixture(scope="module")
def samples():
    state = {c: load_labeled_samples(c, "meta-train", limit=2, shuffle=True, seed=1) for c in CAPS}
    final = {c: load_labeled_samples(c, "val-dev", limit=2, shuffle=False, seed=0) for c in CAPS}
    probe = {c: build_probe_samples(c, limit=2, seed=0) for c in CAPS}
    return {"state": state, "final": final, "probe": probe}


def make_env(samples, **overrides):
    kw = dict(
        nodes=MOCK_NODES,
        required_capabilities=CAPS,
        budget=3,
        rounds=2,
        state_samples=samples["state"],
        final_eval_samples=samples["final"],
        probe_samples=samples["probe"],
        kd_scope="head",
        kd_weight=1.0,
        support_weight=0.0,
        support_k=0,
        episode_seed=0,
        kd_steps=1,
        batch_size=2,
        support_batch_size=0,
        lr=1e-3,
        probe_limit=2,
        state_limit=2,
        final_limit=2,
        known_threshold=0.0,
        retrain_known=True,
        connectivity_required=True,
        reuse_allowed=True,
        device="cpu",
        seed=0,
        compute_initial_final_eval=False,
        final_eval_batch_size=2,
    )
    kw.update(overrides)
    return TopologyEnv(**kw)


def _checksum(env, node: str) -> float:
    return float(sum(float(v.double().sum()) for v in env.experts[node].state_dict().values() if v.is_floating_point()))


def test_env_contract_legal_actions_and_reset(samples):
    env = make_env(samples)
    assert env.nodes == [n["id"] for n in MOCK_NODES]
    assert env.required_capabilities == CAPS
    assert env.budget == 3 and env.rounds == 2 and env.round == 0 and env.done is False
    info = env.reset()
    st = env.state()
    assert info["round"] == 0 and info["done"] is False
    assert st["edges"] == [] and st["degree"] == {n: 0 for n in env.nodes}
    assert st["known"]["A-color-small"] == ["color"]
    assert st["known"]["B-shape-small"] == ["shape"]
    assert st["cap_accuracy"]["A-color-small"]["color"] is not None
    # 4 nodes / T=2 / B=3 / connectivity required：round0 合法动作是 3 个 2-edge matchings
    legal = env.legal_actions()
    assert len(legal) == 3 and all(len(m) == 2 for m in legal)
    assert () not in legal
    for m in legal:
        assert m == tuple(sorted(m))
        assert m == tuple((u, v) if u < v else (v, u) for u, v in m)
        assert validate_matching_action(
            m, env.nodes, set(), env.budget, 0, env.rounds,
            connectivity_required=env.connectivity_required, reuse_allowed=env.reuse_allowed,
        ) == []


def test_step_kd_changes_student_and_reset_restores_weights(samples):
    env = make_env(samples, support_k=0, known_threshold=0.0)
    init_checks = {n: _checksum(env, n) for n in env.nodes}
    st0 = env.state()
    m = env.legal_actions()[0]
    info = env.step(m)
    assert info["round"] == 1 and info["done"] is False
    assert info["used_edges"] == [list(e) for e in m]
    assert info["n_distinct_edges"] == len(m)
    assert info["n_transfers"] >= 4  # A↔B color/shape, C↔D spatial/count (at least the native directions)
    assert all(t["kd_enabled"] for t in info["kd_transfers"])
    assert all(t["kd_loss"] is not None and t["steps"] == 1 for t in info["kd_transfers"])
    # 至少一个学生参数发生变化；teacher 在迁移过程中也可能作为另一方向的学生
    changed = [n for n in env.nodes if abs(_checksum(env, n) - init_checks[n]) > 1e-9]
    assert changed, "KD 后没有学生参数变化"
    step1_checks = {n: _checksum(env, n) for n in env.nodes}
    # known 更新（阈值 0.0 => 训练后的能力标记 known）
    assert len(info["known"]["B-shape-small"]) >= 2
    # reset 恢复初始权重与状态
    env.reset()
    assert env.round == 0 and env.state()["edges"] == []
    for n in env.nodes:
        assert abs(_checksum(env, n) - init_checks[n]) < 1e-6
    assert env.state()["known"]["A-color-small"] == ["color"]

    # 同一 env reset 后重复同一动作，结果可复现
    info2 = env.step(m)
    assert info2["round"] == info["round"]
    assert info2["mean_accuracy"] == info["mean_accuracy"]
    assert info2["coverage"] == info["coverage"]
    assert info2["known"] == info["known"]
    for n in env.nodes:
        assert abs(_checksum(env, n) - step1_checks[n]) < 1e-6


def test_reset_accepts_sample_overrides(samples):
    """E4 兼容：reset(state_samples=..., final_eval_samples=...) 可替换样本并回到初始权重。"""
    env = make_env(samples)
    m = env.legal_actions()[0]
    env.step(m)
    assert env.round == 1 and env.state()["edges"]
    info = env.reset(state_samples=samples["state"], final_eval_samples=samples["final"])
    assert info["round"] == 0 and info["done"] is False
    assert env.state()["edges"] == []
    assert env.state()["known"]["A-color-small"] == ["color"]
    env.reset()
    assert env.round == 0 and env.state()["edges"] == []


def test_illegal_actions_rejected_hard_mask(samples):
    env = make_env(samples, reuse_allowed=False, known_threshold=0.0)
    # 非 matching（两个边共享节点）被拒绝
    with pytest.raises(PlanError):
        env.step((("A-color-small", "B-shape-small"), ("A-color-small", "C-spatial-small")))
    m = env.legal_actions()[0]
    env.step(m)
    assert env.round == 1 and not env.done
    legal2 = env.legal_actions()
    assert legal2
    for m2 in legal2:
        assert not (set(m2) & set(m)), "reuse=forbid 时合法动作不得复用旧边"
    with pytest.raises(PlanError):
        env.step(m)  # 复用旧边被拒绝
    # connectivity required 且剩余 1 轮时，空 matching 不可完成连通 -> 非法
    assert () not in legal2
    with pytest.raises(PlanError):
        env.step(())
    # connectivity none：允许空 plan/空 matching（无连通硬约束）
    env_free = make_env(samples, connectivity_required=False, kd_weight=0.0, support_k=0, support_weight=0.0)
    assert () in env_free.legal_actions()
    info = env_free.run_plan([(), ()], reset=True, evaluate_final=False)
    assert info["done"] and info["round"] == 2
    assert all(h["n_transfers"] == 0 for h in info["round_infos"])
    assert info["mean_accuracy"] == env_free.state()["mean_accuracy"]


def test_kd_only_vs_support_only_and_noop(samples):
    # probe-KD only（默认）：转移只靠无标注 probe 软目标
    env_kd = make_env(samples, kd_weight=1.0, support_k=0, support_weight=0.0)
    info = env_kd.step(env_kd.legal_actions()[0])
    assert info["n_transfers"] >= 4
    assert all(t["kd_enabled"] for t in info["kd_transfers"])
    assert all(not t["support_enabled"] for t in info["kd_transfers"])
    # support-only（kd_weight=0, support_k=2）：无 teacher 前向、但 K-shot 监督经边训练非本域能力
    env_sup = make_env(samples, kd_weight=0.0, support_k=2, support_weight=1.0)
    assert env_sup.probe_samples == {}
    info2 = env_sup.step(env_sup.legal_actions()[0])
    assert info2["n_transfers"] >= 2
    sup_transfers = [t for t in info2["kd_transfers"] if t["support_enabled"]]
    assert sup_transfers, "K-shot-only 应至少有一条边上的 support 监督"
    assert all(t["kd_enabled"] is False for t in info2["kd_transfers"])
    assert all(t["kd_loss"] is None for t in info2["kd_transfers"])
    # kd_weight=0 & support_k=0：无训练信号；边仍被记录但不改权重
    env_noop = make_env(samples, kd_weight=0.0, support_k=0, support_weight=0.0)
    before = env_noop.state()
    info3 = env_noop.step(env_noop.legal_actions()[0])
    assert info3["n_transfers"] >= 1 and all(t["steps"] == 0 for t in info3["kd_transfers"])
    assert info3["mean_accuracy"] == before["mean_accuracy"]
    assert info3["coverage"] == before["coverage"]


def test_run_plan_final_evaluate_and_none_baseline(samples):
    env = make_env(samples, kd_weight=1.0, support_k=0, support_weight=0.0, compute_initial_final_eval=True)
    assert env.initial_final_eval is not None
    before_state = env.state()
    plan = static_plan("path", env.nodes, env.budget, env.rounds).plan
    info = env.run_plan(plan, reset=True, evaluate_final=True)
    assert info["ok"] and info["feasible"] and info["done"]
    assert info["rounds"] == 2 and len(info["round_infos"]) == 2
    assert info["round"] == 2
    assert isinstance(info["edges"], list) and len(info["edges"]) == 3
    fe = info["final_eval"]
    assert fe is not None and fe["partition"] == "val-dev"
    assert set(fe["capability_accuracy"]) == set(CAPS)
    assert all(v is not None for v in fe["capability_accuracy"].values())
    assert "coverage" in fe and "mean_accuracy" in fe
    assert set(fe["per_node_capability"]) == set(env.nodes)
    assert env.final_evaluate()["partition"] == "val-dev"
    # 重算 final_eval 不应改变模型/状态
    assert env.state()["round"] == 2
    # No-distillation / --method none 语义：空 plan、不要求连通、不训练
    env_none = make_env(samples, connectivity_required=False, kd_weight=0.0, support_k=0, support_weight=0.0)
    none_plan = static_plan("none", env_none.nodes, env_none.budget, env_none.rounds).plan
    info_none = env_none.run_plan(none_plan, reset=True, evaluate_final=True)
    assert info_none["done"] and all(h["n_transfers"] == 0 for h in info_none["round_infos"])
    assert info_none["mean_accuracy"] == pytest.approx(before_state["mean_accuracy"])
    # 非法完整 plan（不连通）被拒绝，不改变当前状态
    env2 = make_env(samples)
    with pytest.raises(PlanError):
        env2.run_plan([[("A-color-small", "B-shape-small")]], reset=True)
