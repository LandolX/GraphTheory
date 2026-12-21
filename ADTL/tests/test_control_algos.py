"""E4 algos/baselines 冒烟测试：动作始终合法、计划满足约束、RL 一次更新、metrics 字段、可复现。"""
from __future__ import annotations

import json

import pytest
import torch

from adtl.control.algos import (
    ALL_ALGOS,
    E4Config,
    ExhaustiveLimitExceeded,
    episode_to_public,
    plan_export_dict,
    run_algo,
    summarize_metrics,
    to_jsonable,
)
from adtl.control.models import GNNPolicy, MLPPolicy
from adtl.control.state import normalize_action
from adtl.control.toy_env import ToyTopologyEnv

NODES = 4
B, T = 4, 2


def make_env(**kw):
    base = dict(budget=B, rounds=T, nodes=NODES, seed=0, jitter=0.0)
    base.update(kw)
    return ToyTopologyEnv(**base)


def make_cfg(algo: str, **kw) -> E4Config:
    base = dict(
        algo=algo,
        seed=0,
        episodes=2,
        eval_episodes=1,
        budget=B,
        rounds=T,
        nodes=NODES,
        hidden=8,
        gnn_layers=2,
        lr=1e-2,
        ppo_epochs=1,
        batch_episodes=2,
        search_plans=4,
        max_exhaustive_plans=200,
        bc_episodes=1,
        bc_epochs=2,
        bc_expert="search",
        reward_mode="sum",
    )
    base.update(kw)
    return E4Config(**base)


def assert_valid_plan(env: ToyTopologyEnv, plan, *, connectivity: str = "required", budget: int = B) -> None:
    """重放：每个动作都在 env.legal_actions() 内；最终累计不同边≤B；required 时连通全部节点。"""
    actions = [normalize_action(a) for a in plan]
    assert len(actions) == env.rounds
    env.reset(seed=0)
    used: set[tuple[str, str]] = set()
    for a in actions:
        legal = [normalize_action(x) for x in env.legal_actions()]
        assert a in legal, f"动作 {a} 不在 legal_actions"
        env.step(a)
        used |= set(a)
    assert len(used) <= budget
    if connectivity == "required":
        adj = {n: set() for n in env.nodes}
        for u, v in used:
            adj[u].add(v)
            adj[v].add(u)
        seen, stack = {env.nodes[0]}, [env.nodes[0]]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        assert len(seen) == len(env.nodes), f"最终累计图不连通: {used}"


def assert_metrics_block(metrics: dict, cfg: E4Config, env: ToyTopologyEnv) -> None:
    for key in ("experiment", "method", "variant", "seed", "budget", "rounds", "nodes", "required_capabilities",
                "mock_backbone", "partition", "edges", "cost", "metrics"):
        assert key in metrics, f"metrics 缺字段 {key}"
    assert metrics["experiment"] == "E4"
    assert metrics["seed"] == cfg.seed
    assert metrics["budget"] == env.budget and metrics["rounds"] == env.rounds
    assert metrics["nodes"] == env.nodes
    assert metrics["required_capabilities"] == list(env.required_capabilities)
    assert "distinct_edges" in metrics["edges"] and "executed_edges" in metrics["edges"]
    assert "elapsed_seconds" in metrics["cost"] and "gpu_seconds" in metrics["cost"]
    assert metrics["cost"]["gpu_seconds"] == 0.0  # CPU
    assert "mean_accuracy" in metrics["metrics"]["primary"]
    assert "per_capability" in metrics["metrics"]
    assert metrics["metrics"]["primary"]["n"] == cfg.eval_episodes
    # JSON 可写盘
    json.dumps(to_jsonable(metrics), ensure_ascii=False)


@pytest.mark.parametrize("algo", ["random", "greedy", "search", "exhaustive"])
def test_baselines_run_legal_and_metrics(algo):
    env = make_env()
    cfg = make_cfg(algo, eval_episodes=1 if algo == "exhaustive" else 2)
    run = run_algo(env, cfg, device="cpu")
    assert run["method"] == algo
    assert len(run["eval_results"]) == cfg.eval_episodes
    for rec in run["eval_results"]:
        assert_valid_plan(env, rec["plan"])
        assert rec["distinct_edges"] <= B
        assert rec["executed_edges"] <= T * (NODES // 2)
        assert torch.isfinite(torch.tensor(rec["return"]))
        assert rec["elapsed_seconds"] >= 0.0
    metrics = summarize_metrics(cfg, run, env)
    assert_metrics_block(metrics, cfg, env)
    if algo in ("greedy", "search", "exhaustive"):
        assert run["eval_results"][0]["plans_evaluated"] >= 1


@pytest.mark.parametrize("algo", ["reinforce", "ppo"])
def test_rl_one_update_changes_params_and_plans_legal(algo):
    env = make_env()
    cfg = make_cfg(algo, eval_episodes=2)
    torch.manual_seed(cfg.seed)
    fresh = GNNPolicy(hidden=cfg.hidden, gnn_layers=cfg.gnn_layers)
    run = run_algo(env, cfg, device="cpu")
    assert run["train_history"] is not None
    assert run["train_history"]["episodes"] == cfg.episodes
    policy = run["policy"]
    assert isinstance(policy, GNNPolicy)
    changed = any(not torch.allclose(a, b) for a, b in zip(policy.state_dict().values(), fresh.state_dict().values()))
    assert changed, f"{algo} 训练后参数未变化（应至少有一次更新）"
    for rec in run["eval_results"]:
        assert_valid_plan(env, rec["plan"])
    metrics = summarize_metrics(cfg, run, env)
    assert_metrics_block(metrics, cfg, env)
    assert metrics["train"]["episodes"] == cfg.episodes
    assert metrics["train"]["updates"] >= 1


@pytest.mark.parametrize("algo", ["bc", "gnn-greedy", "mlp-greedy"])
def test_supervised_and_mlp_baselines(algo):
    env = make_env()
    cfg = make_cfg(algo, eval_episodes=2)
    torch.manual_seed(cfg.seed)
    fresh = MLPPolicy(hidden=cfg.hidden) if algo == "mlp-greedy" else GNNPolicy(hidden=cfg.hidden, gnn_layers=cfg.gnn_layers)
    run = run_algo(env, cfg, device="cpu")
    assert run["train_history"] is not None
    policy = run["policy"]
    assert isinstance(policy, (GNNPolicy, MLPPolicy))
    changed = any(not torch.allclose(a, b) for a, b in zip(policy.state_dict().values(), fresh.state_dict().values()))
    assert changed, f"{algo} 训练后参数未变化"
    for rec in run["eval_results"]:
        assert_valid_plan(env, rec["plan"])
    metrics = summarize_metrics(cfg, run, env)
    assert_metrics_block(metrics, cfg, env)
    if algo in ("bc", "gnn-greedy"):
        assert run["train_history"]["n_samples"] >= 1
        assert run["train_history"]["bc_episodes"] == cfg.bc_episodes
    assert metrics["method"] == {"bc": "bc", "gnn-greedy": "gnn_greedy", "mlp-greedy": "mlp"}[algo]


def test_exhaustive_limit_is_enforced():
    env = make_env()
    cfg = make_cfg("exhaustive", eval_episodes=1, max_exhaustive_plans=2)
    with pytest.raises(ExhaustiveLimitExceeded):
        run_algo(env, cfg, device="cpu")


def test_constraint_modes_flow_through_algos():
    # reuse=forbid：随机基线计划中不出现复用边
    env = make_env(reuse="forbid")
    cfg = make_cfg("random", eval_episodes=2, reuse="forbid")
    run = run_algo(env, cfg, device="cpu")
    for rec in run["eval_results"]:
        assert_valid_plan(env, rec["plan"], connectivity="required", budget=B)
        env.reset(seed=0)
        seen: set[tuple[str, str]] = set()
        for a in rec["plan"]:
            edges = set(normalize_action(a))
            assert not (edges & seen), "reuse=forbid 时出现复用边"
            seen |= edges
            env.step(a)

    # connectivity=none：允许空匹配；只受 matching+budget 约束
    env2 = make_env(connectivity="none")
    cfg2 = make_cfg("random", eval_episodes=2, connectivity="none")
    run2 = run_algo(env2, cfg2, device="cpu")
    for rec in run2["eval_results"]:
        assert_valid_plan(env2, rec["plan"], connectivity="none", budget=B)
    # 空匹配在 connectivity=none 下合法
    env2.reset(seed=0)
    assert () in [normalize_action(x) for x in env2.legal_actions()]


def test_reproducible_same_seed():
    env_a = make_env()
    env_b = make_env()
    run_a = run_algo(env_a, make_cfg("search", eval_episodes=2, search_plans=5), device="cpu")
    run_b = run_algo(env_b, make_cfg("search", eval_episodes=2, search_plans=5), device="cpu")
    assert [r["return"] for r in run_a["eval_results"]] == [r["return"] for r in run_b["eval_results"]]
    assert [r["plan"] for r in run_a["eval_results"]] == [r["plan"] for r in run_b["eval_results"]]


def test_public_episode_and_export_format():
    env = make_env()
    cfg = make_cfg("random", eval_episodes=1)
    run = run_algo(env, cfg, device="cpu")
    rec = run["eval_results"][0]
    pub = episode_to_public(rec)
    assert "_records" not in pub
    assert "plan_rounds" in pub
    assert len(pub["plan_rounds"]) == T
    assert "final_info" not in pub or isinstance(pub["final_info"], dict)
    d = plan_export_dict(env.nodes, rec["plan"])
    assert set(d.keys()) == {"nodes", "rounds"}
    assert d["nodes"] == env.nodes
    assert len(d["rounds"]) == T
    for matching in d["rounds"]:
        for e in matching:
            assert len(e) == 2 and e[0] < e[1]
    json.dumps(to_jsonable(pub))


def test_all_algos_registry():
    assert set(ALL_ALGOS) == {"reinforce", "ppo", "random", "greedy", "search", "exhaustive", "bc", "gnn-greedy", "mlp-greedy"}


def test_valid_plan_helper_negative():
    env = make_env()
    with pytest.raises(AssertionError):
        assert_valid_plan(env, [(), ()])  # 首轮空匹配不合法（B=4,T=2 时也不可行）→ 断言失败
