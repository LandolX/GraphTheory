"""E4 策略/特征测试：特征维度、严格动作掩码、GNN/MLP 对照、梯度、value。"""
from __future__ import annotations

import pytest
import torch

from adtl.control.algos import E4Config
from adtl.control.models import GNNPolicy, MLPPolicy, ValueNet
from adtl.control.state import build_features, feature_dims, normalize_action, snapshot_from_env
from adtl.control.toy_env import ToyTopologyEnv


def _env_and_legal():
    env = ToyTopologyEnv(budget=4, rounds=2, nodes=4, seed=0, jitter=0.0)
    info = env.reset(seed=0)
    snap = snapshot_from_env(env, info)
    legal = env.legal_actions()
    return env, snap, legal


def test_gnn_policy_logits_only_over_legal_actions():
    env, snap, legal = _env_and_legal()
    policy = GNNPolicy(hidden=16, gnn_layers=2)
    logits = policy.action_logits(snap, legal, device="cpu")
    assert logits.shape == (len(legal),)
    assert torch.isfinite(logits).all()
    assert torch.softmax(logits, dim=-1).sum().item() == pytest.approx(1.0, abs=1e-5)

    # 严格掩码：只在 legal 子集上输出，且子集 logits 等于全量 logits 的对应项（无非法动作参与）
    sub_idx = [0, 2, 5, len(legal) - 1]
    sub_legal = [legal[i] for i in sub_idx]
    sub_logits = policy.action_logits(snap, sub_legal, device="cpu")
    assert sub_logits.shape == (len(sub_legal),)
    assert torch.allclose(sub_logits, logits[sub_idx], atol=1e-6)

    # 采样只可能落在 legal 内（50 次）
    torch.manual_seed(0)
    seen = set()
    for _ in range(50):
        idx, lp, ent = policy.act(snap, legal, greedy=False, device="cpu")
        assert 0 <= idx < len(legal)
        assert torch.isfinite(lp) and torch.isfinite(ent)
        seen.add(idx)
    assert len(seen) >= 1
    # greedy 与 argmax 一致
    idx_g, _, _ = policy.act(snap, legal, greedy=True, device="cpu")
    assert idx_g == int(torch.argmax(logits).item())
    with pytest.raises(ValueError, match="legal_actions 为空"):
        policy.action_logits(snap, [], device="cpu")


def test_mlp_policy_same_interface_and_mask():
    env, snap, legal = _env_and_legal()
    policy = MLPPolicy(hidden=16)
    logits = policy.action_logits(snap, legal, device="cpu")
    assert logits.shape == (len(legal),)
    sub = policy.action_logits(snap, legal[:4], device="cpu")
    assert torch.allclose(sub, logits[:4], atol=1e-6)
    idx, lp, ent = policy.act(snap, legal, greedy=False, device="cpu")
    assert 0 <= idx < len(legal) and torch.isfinite(lp) and torch.isfinite(ent)


def test_policies_use_same_feature_dims():
    assert GNNPolicy(hidden=8).dims == MLPPolicy(hidden=8).dims == feature_dims(4)
    assert GNNPolicy(hidden=8).capabilities == MLPPolicy(hidden=8).capabilities


def test_edge_logits_and_action_scores_consistency():
    env, snap, legal = _env_and_legal()
    policy = GNNPolicy(hidden=16)
    pair_keys = build_features(snap)["pair_keys"]
    e = policy.edge_logits(snap, device="cpu")
    assert e.shape == (len(pair_keys),)
    logits = policy.action_logits(snap, legal, device="cpu")
    # 非空动作 logit = 匹配内边分之和；空动作 = empty_logit
    pair_index = build_features(snap)["pair_index"]
    for i, action in enumerate(legal):
        pairs = normalize_action(action)
        if not pairs:
            expected = policy.empty_logit
        else:
            expected = sum(e[pair_index[p]] for p in pairs)
        assert torch.allclose(logits[i], expected, atol=1e-6)


def test_gradients_flow_through_gnn_and_mlp():
    env, snap, legal = _env_and_legal()
    for cls in (lambda: GNNPolicy(hidden=16), lambda: MLPPolicy(hidden=16)):
        policy = cls()
        logits = policy.action_logits(snap, legal, device="cpu")
        dist = torch.distributions.Categorical(logits=logits)
        loss = -dist.log_prob(torch.tensor(1)) - 0.01 * dist.entropy()
        loss.backward()
        grads = [p.grad for p in policy.parameters() if p.grad is not None]
        assert grads, "策略梯度为空"
        assert any(float(g.abs().sum()) > 0 for g in grads)


def test_value_net_scalar():
    env, snap, _ = _env_and_legal()
    vn = ValueNet(hidden=16)
    feats = build_features(snap)
    v = vn(feats["node"], feats["global"])
    assert v.shape == ()
    assert torch.isfinite(v)
    assert isinstance(vn.value(snap, device="cpu"), float)


def test_snapshot_policy_after_step_with_edges():
    env, _, _ = _env_and_legal()
    m = (("A-color-medium", "B-shape-medium"),)
    env.step(m)
    snap = snapshot_from_env(env)
    assert len(snap.edges) == 1
    legal = env.legal_actions()
    policy = GNNPolicy(hidden=8)
    logits = policy.action_logits(snap, legal, device="cpu")
    assert logits.shape == (len(legal),) and torch.isfinite(logits).all()
    # 边特征进入消息传递：edge_index/edge_attr 形状
    f = build_features(snap)
    assert f["edge_index"].shape == (2, 2)


def test_config_defaults_reward_mode_and_final_eval():
    cfg = E4Config()
    assert cfg.reward_mode == "sum"
    assert cfg.final_eval is False
    assert cfg.connectivity == "required" and cfg.reuse == "allow"
