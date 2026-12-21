"""E4 回归：策略 rollout 的 env.step 必须在 grad 模式下执行。

背景：E4 的 topology env 在 env.step() 里做 KD 训练（loss.backward()）；旧
rollout_policy_episode 把整个 loop（含 env.step）包在 torch.no_grad() 里，导致
PPO/REINFORCE/BC 的真实 topology pilot 首步报
"element 0 of tensors does not require grad and does not have a grad_fn"。
这里用 toy env 断言 env.step 被调用时 torch.is_grad_enabled() 为 True。
"""
from __future__ import annotations

import torch

from adtl.control.algos import E4Config, rollout_policy_episode
from adtl.control.models import GNNPolicy
from adtl.control.toy_env import ToyTopologyEnv


def test_rollout_policy_episode_keeps_grad_for_env_step():
    env = ToyTopologyEnv(budget=4, rounds=2, nodes=4, seed=0, jitter=0.0)
    policy = GNNPolicy(hidden=8, gnn_layers=2)
    original_step = env.step
    flags: list[bool] = []

    def wrapped_step(action):
        flags.append(bool(torch.is_grad_enabled()))
        return original_step(action)

    env.step = wrapped_step  # type: ignore[method-assign]
    cfg = E4Config(
        algo="ppo",
        episodes=1,
        eval_episodes=1,
        budget=4,
        rounds=2,
        nodes=4,
        hidden=8,
        gnn_layers=2,
        search_plans=4,
        max_exhaustive_plans=200,
        seed=0,
    )
    rec = rollout_policy_episode(env, policy, cfg, seed=0, greedy=True, device="cpu")
    assert flags and all(flags), "env.step 在 no_grad 下执行；topology KD 会失败"
    assert len(rec["plan"]) == 2
