"""E4 控制器算法与 baselines（纯 torch；env 只依赖 reset/legal_actions/step/run_plan/final_evaluate/state）。

方法（algo 名 → metrics.method）：
  reinforce  → reinforce   GNN 策略 + REINFORCE+baseline（batch mean 或 none）
  ppo        → ppo         GNN 策略 + PPO（clip、value baseline、GAE）
  mlp-greedy → mlp         MLP 策略 + PPO（无消息传递，GNN 对照）；评测贪心
  bc         → bc          GNN 策略监督模仿专家轨迹（专家 = search/greedy/exhaustive）
  gnn-greedy → gnn_greedy  GNN 边打分器 + 边级 BCE 监督 + 匹配级贪心解码（RL-free）
  random     → random      随机合法计划（每个 eval episode 采一个）
  greedy     → greedy      一步 lookahead（用 reset+run_plan 评估候选动作 + 可行补全）
  search     → search      随机搜索 N 个合法计划取最优
  exhaustive → exhaustive  小规模穷举全部合法计划（> max_exhaustive_plans 明确拒绝）

所有方法的 env 相同、预算/轮次相同；动作只来自 env.legal_actions()；评测只用 meta-train 内部 eval 划
（toy env 无数据；接 E3 时由脚本传 state_samples/final_eval_samples——不用 val-dev/val-test）。
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from ..labels import CAPABILITIES
from .models import GNNPolicy, MLPPolicy, ValueNet
from .state import (
    StateSnapshot,
    action_pair_keys,
    build_features,
    normalize_action,
    snapshot_from_env,
)

METHOD_NAMES = {
    "reinforce": "reinforce",
    "ppo": "ppo",
    "random": "random",
    "greedy": "greedy",
    "search": "search",
    "exhaustive": "exhaustive",
    "bc": "bc",
    "gnn-greedy": "gnn_greedy",
    "mlp-greedy": "mlp",
}
ALL_ALGOS = list(METHOD_NAMES)


@dataclass
class E4Config:
    algo: str = "random"
    env_kind: str = "toy"
    episodes: int = 8
    eval_episodes: int = 4
    budget: int = 4
    rounds: int = 2
    nodes: int = 4
    required_capabilities: list[str] | None = None
    seed: int = 0
    hidden: int = 32
    gnn_layers: int = 2
    lr: float = 3e-3
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    ppo_epochs: int = 2
    batch_episodes: int = 4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    reward_mode: str = "sum"  # sum（推荐；逐步 reward 求和=终端提升；toy 与 terminal 等价）| terminal（用 env terminal_reward）
    final_eval: bool = False  # 是否在每次 evaluate 后调 env.final_evaluate()（E3 真实 env 会很贵；默认关；toy 可开）
    baseline: str = "mean"  # REINFORCE: mean | none
    search_plans: int = 16
    max_exhaustive_plans: int = 2000
    bc_episodes: int = 8
    bc_epochs: int = 20
    bc_expert: str = "search"
    connectivity: str = "required"
    reuse: str = "allow"
    device: str = "cpu"
    grad_clip: float = 1.0
    # 运行元数据
    variant: str = ""
    mock_backbone: bool = True
    partition: str = "toy-synthetic"
    partition_train: str = "meta-train[46024,60000)"
    partition_eval: str = "meta-train[60000,70000)"
    expert_pool: str | None = None
    direction: str | None = None
    support_k: int | None = None
    kd_weight: float | None = None


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _reset_env(env: Any, seed: int | None = None, **kwargs: Any) -> dict[str, Any]:
    """兼容 env.reset(seed=...)、env.reset()；E3 可传 state_samples/final_eval_samples。"""
    try:
        return env.reset(seed=seed, **kwargs) if seed is not None else env.reset(**kwargs)
    except TypeError:
        pass
    try:
        return env.reset(**kwargs)
    except TypeError:
        return env.reset()


def _num_rounds(env: Any, cfg: E4Config) -> int:
    for attr in ("rounds", "T"):
        v = getattr(env, attr, None)
        if isinstance(v, int):
            return int(v)
    return int(cfg.rounds)


def _legal(env: Any) -> list[Any]:
    legal = list(env.legal_actions())
    if not legal:
        raise RuntimeError("env.legal_actions() 为空：当前状态没有合法动作（检查约束/参数/可行性）")
    return legal


def _action_index(legal: Sequence[Any], action: Any) -> int:
    target = normalize_action(action)
    for i, a in enumerate(legal):
        if normalize_action(a) == target:
            return i
    raise ValueError(f"动作 {target} 不在 legal_actions 中")


def _merge_final(env: Any, last_info: Mapping[str, Any] | None, do_final: bool = False) -> dict[str, Any]:
    """合并最后一步 info 与（可选）env.final_evaluate() 的结果。

    do_final 默认 False：E3 的 final_evaluate 会跑 final_eval_samples（真实蒸馏/评测，贵），
    E4 搜索候选计划时不能每步都调；toy env 上 final_evaluate 很便宜，测试/脚本可显式开。
    """
    merged: dict[str, Any] = {}
    if isinstance(last_info, Mapping):
        merged.update(last_info)
    if do_final and hasattr(env, "final_evaluate"):
        try:
            fe = env.final_evaluate()
        except Exception:  # noqa: BLE001
            fe = None
        if isinstance(fe, Mapping):
            for k, v in fe.items():
                if v is not None or k not in merged:
                    merged[k] = v
    return merged


def _extract_return(cfg: E4Config, step_rewards: Sequence[float], final_info: Mapping[str, Any]) -> tuple[float, list[float]]:
    """返回 (优化目标 return, 逐轮 reward 列表)。terminal 模式只用终端奖励（其余轮为 0）。"""
    T = len(step_rewards)
    if cfg.reward_mode == "sum":
        rewards = [float(x) for x in step_rewards]
        return float(sum(rewards)), rewards
    tr = final_info.get("terminal_reward")
    if tr is None:
        tr = final_info.get("reward")
    if tr is None:
        tr = step_rewards[-1] if step_rewards else 0.0
    tr = float(tr)
    rewards = [0.0] * max(0, T - 1) + [tr] if T > 0 else []
    return tr, rewards


def _cap_accuracy(final_info: Mapping[str, Any]) -> dict[str, float]:
    """提取 per-capability 指标（cap -> float）。

    兼容：
      - toy: capability_accuracy = {cap: best_acc}
      - E3:  capability_accuracy/cap_accuracy = {node: {cap: acc}}，另有 cap_accuracy_mean = {cap: mean}
    """
    raw = final_info.get("cap_accuracy_mean")
    if isinstance(raw, Mapping) and raw and all(isinstance(v, (int, float)) for v in raw.values()):
        return {str(k): float(v) for k, v in raw.items()}
    raw = final_info.get("capability_accuracy")
    if raw is None:
        raw = final_info.get("cap_accuracy")
    out: dict[str, float] = {}
    if not isinstance(raw, Mapping) or not raw:
        return out
    vals_are_maps = all(isinstance(v, Mapping) for v in raw.values())
    if vals_are_maps:
        # node -> {cap: acc}：按 cap 取节点均值（只在 E3 无 cap_accuracy_mean 时兜底）
        caps: list[str] = []
        for row in raw.values():
            for c in row:
                if str(c) not in caps:
                    caps.append(str(c))
        for c in caps:
            nums = [float(row[c]) for row in raw.values() if c in row and isinstance(row[c], (int, float))]
            if nums:
                out[c] = sum(nums) / len(nums)
        return out
    for k, v in raw.items():
        if isinstance(v, Mapping):
            for key in ("accuracy", "acc", "primary", "value"):
                if key in v:
                    try:
                        out[str(k)] = float(v[key])
                        break
                    except (TypeError, ValueError):
                        continue
            else:
                nums = [float(x) for x in v.values() if isinstance(x, (int, float))]
                if nums:
                    out[str(k)] = sum(nums) / len(nums)
        elif isinstance(v, (int, float)):
            out[str(k)] = float(v)
    return out


def _objective_from_info(final_info: Mapping[str, Any], required: Sequence[str], caps: Mapping[str, float]) -> float:
    # toy 有 objective；E3 有 mean_accuracy（R 上 node 均值）；优先 env 自己的 primary 口径
    for key in ("objective", "mean_accuracy", "primary_accuracy"):
        v = final_info.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    req = [c for c in required if c in caps]
    if req:
        return float(sum(caps[c] for c in req) / len(req))
    if caps:
        return float(sum(caps.values()) / len(caps))
    return 0.0


def _distinct_count(final_info: Mapping[str, Any], plan_actions: Sequence[Any]) -> int:
    for key in ("distinct_edge_count", "n_distinct_edges"):
        if isinstance(final_info.get(key), int):
            return int(final_info[key])
    de = final_info.get("distinct_edges")
    if isinstance(de, (list, tuple, set)):
        return len(de)
    edges: set[tuple[str, str]] = set()
    for a in plan_actions:
        edges |= set(normalize_action(a))
    return len(edges)


def _executed_count(final_info: Mapping[str, Any], plan_actions: Sequence[Any]) -> int:
    v = final_info.get("executed_edges_total")
    if isinstance(v, int):
        return int(v)
    return sum(len(normalize_action(a)) for a in plan_actions)


def _episode_record(
    env: Any,
    cfg: E4Config,
    seed: int,
    plan_actions: Sequence[Any],
    step_rewards: Sequence[float],
    rewards_used: Sequence[float],
    final_info: Mapping[str, Any],
    *,
    greedy: bool,
    elapsed: float,
    device: str | torch.device = "cpu",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    caps = _cap_accuracy(final_info)
    objective = _objective_from_info(final_info, list(getattr(env, "required_capabilities", [])), caps)
    rec = {
        "seed": int(seed),
        "greedy": bool(greedy),
        "return": float(rewards_used[-1] if (cfg.reward_mode != "sum" and rewards_used) else sum(rewards_used)),
        "objective": float(objective),
        "coverage": float(final_info.get("coverage", 0.0) or 0.0),
        "capability_accuracy": caps,
        "required_capabilities": list(getattr(env, "required_capabilities", [])),
        "distinct_edges": _distinct_count(final_info, plan_actions),
        "executed_edges": _executed_count(final_info, plan_actions),
        "step_rewards": [float(x) for x in step_rewards],
        "rewards": [float(x) for x in rewards_used],
        "plan": [normalize_action(a) for a in plan_actions],
        "elapsed_seconds": float(elapsed),
        "device": str(device),
        "gpu_seconds": float(elapsed) if str(device).startswith("cuda") else 0.0,
        "final_info": final_info,
    }
    if extra:
        rec.update(dict(extra))
    return rec


def plan_to_rounds(plan: Sequence[Any]) -> list[list[list[str]]]:
    """plan -> [[[u,v], ...], ...]（E3 --plan-file / export 格式的 rounds 字段）。"""
    return [[[str(u), str(v)] for (u, v) in normalize_action(a)] for a in plan]


def plan_export_dict(nodes: Sequence[str], plan: Sequence[Any]) -> dict[str, Any]:
    """E3 `--plan-file` 约定格式：{"nodes":[...], "rounds":[[["A","B"],...], ...]}。"""
    return {"nodes": [str(n) for n in nodes], "rounds": plan_to_rounds(plan)}


# --------------------------------------------------------------------------- #
# 策略 rollout / 评估
# --------------------------------------------------------------------------- #
def rollout_policy_episode(
    env: Any,
    policy: torch.nn.Module,
    cfg: E4Config,
    seed: int,
    *,
    greedy: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """用策略执行一个 episode（动作只来自 env.legal_actions()），不保留计算图。"""
    dev = torch.device(device)
    t0 = time.perf_counter()
    info = _reset_env(env, seed)
    T = _num_rounds(env, cfg)
    records: list[dict[str, Any]] = []
    actions: list[Any] = []
    step_rewards: list[float] = []
    # 注意：不能把整个 loop（含 env.step）放进 torch.no_grad()。
    # E4 的 topology env 在 env.step() 内执行 KD 训练（含 loss.backward()）；
    # 外层 no_grad 会让 KD 的 loss 不 require grad，PPO/REINFORCE/BC rollout 首步即报
    # “element 0 of tensors does not require grad and does not have a grad_fn”（2026-12-18 云端 pilot 踩过）。
    # 只对策略动作采样本身 no_grad；env.step 的 KD 需要保留梯度。
    for _ in range(T):
        snap = snapshot_from_env(env, info)
        legal = _legal(env)
        with torch.no_grad():
            logits = policy.action_logits(snap, legal, device=dev)
            dist = torch.distributions.Categorical(logits=logits)
            idx = int(torch.argmax(logits)) if greedy else int(dist.sample())
            logp = float(dist.log_prob(torch.tensor(idx, device=dev)).item())
            ent = float(dist.entropy().item())
        action = legal[idx]
        info = env.step(action)
        actions.append(action)
        step_rewards.append(float(info.get("reward", 0.0)))
        records.append(
            {
                "snapshot": snap,
                "legal": legal,
                "action_idx": idx,
                "action": action,
                "log_prob": logp,
                "entropy": ent,
            }
        )
        if bool(info.get("done", False)):
            break
    _sync(dev)
    elapsed = time.perf_counter() - t0
    final_info = _merge_final(env, info, cfg.final_eval)
    ret, rewards_used = _extract_return(cfg, step_rewards, final_info)
    rec = _episode_record(
        env, cfg, seed, actions, step_rewards, rewards_used, final_info, greedy=greedy, elapsed=elapsed, device=dev
    )
    # 供 RL 更新用的额外信息（不写入 JSON）
    rec["_records"] = records
    rec["_final_info_full"] = final_info
    return rec


def evaluate_policy(
    env: Any,
    policy: torch.nn.Module,
    cfg: E4Config,
    *,
    device: str | torch.device = "cpu",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for i in range(max(1, int(cfg.eval_episodes))):
        seed = int(cfg.seed) + 1000 + i
        results.append(rollout_policy_episode(env, policy, cfg, seed, greedy=True, device=device))
    return results


# --------------------------------------------------------------------------- #
# Baselines：计划级
# --------------------------------------------------------------------------- #
def sample_random_plan(env: Any, cfg: E4Config, seed: int, rng: random.Random) -> list[Any]:
    _reset_env(env, seed)
    T = _num_rounds(env, cfg)
    plan: list[Any] = []
    for _ in range(T):
        legal = _legal(env)
        action = legal[rng.randrange(len(legal))]
        plan.append(action)
        env.step(action)
    return plan


def evaluate_plan(env: Any, cfg: E4Config, seed: int, plan: Sequence[Any]) -> dict[str, Any]:
    """在给定 seed 的 episode 上评估一个完整 plan；返回 _episode_record（含终端奖励/指标）。"""
    dev = torch.device("cpu")
    t0 = time.perf_counter()
    actions = [normalize_action(a) for a in plan]
    T = _num_rounds(env, cfg)
    if len(actions) != T:
        raise ValueError(f"plan 长度 {len(actions)} != env rounds {T}")
    _reset_env(env, seed)
    info: Mapping[str, Any] = {}
    if cfg.reward_mode == "sum" or not hasattr(env, "run_plan"):
        step_rewards: list[float] = []
        for a in actions:
            info = env.step(a)
            step_rewards.append(float(info.get("reward", 0.0)))
        final_info = _merge_final(env, info, cfg.final_eval)
    else:
        info = env.run_plan(list(actions))  # 使用 E3/toy 的 run_plan 契约（要求刚 reset；E3 默认自带 reset）
        final_info = _merge_final(env, info, cfg.final_eval)
        step_rewards = [float(info.get("reward", 0.0))]
    _sync(dev)
    elapsed = time.perf_counter() - t0
    ret, rewards_used = _extract_return(cfg, step_rewards, final_info)
    return _episode_record(
        env, cfg, seed, actions, step_rewards, rewards_used, final_info, greedy=True, elapsed=elapsed, device=cfg.device
    )


def _complete_plan(env: Any, cfg: E4Config, seed: int, prefix: Sequence[Any]) -> list[Any]:
    """可行补全：优先空匹配（()），若当前不合法则取 legal_actions 第一个（保持可行性）。"""
    T = _num_rounds(env, cfg)
    _reset_env(env, seed)
    plan = [normalize_action(a) for a in prefix]
    for a in plan:
        env.step(a)
    while len(plan) < T:
        legal = _legal(env)
        nxt = () if () in [normalize_action(x) for x in legal] else legal[0]
        plan.append(normalize_action(nxt))
        env.step(nxt)
    return plan


def greedy_plan(env: Any, cfg: E4Config, seed: int) -> dict[str, Any]:
    """一步 lookahead：每轮对每个合法动作做"prefix+动作+可行补全"的完整计划评估，取最优。"""
    T = _num_rounds(env, cfg)
    prefix: list[Any] = []
    plans_evaluated = 0
    for _ in range(T):
        _reset_env(env, seed)
        for a in prefix:
            env.step(a)
        legal = _legal(env)
        best: tuple[float, Any] | None = None
        for cand in legal:
            full_plan = _complete_plan(env, cfg, seed, prefix + [cand])
            res = evaluate_plan(env, cfg, seed, full_plan)
            plans_evaluated += 1
            if best is None or res["return"] > best[0] + 1e-12:
                best = (res["return"], cand)
        assert best is not None
        prefix.append(normalize_action(best[1]))
    res = evaluate_plan(env, cfg, seed, prefix)
    res["plans_evaluated"] = plans_evaluated
    return res


def random_search_plan(env: Any, cfg: E4Config, seed: int) -> dict[str, Any]:
    """随机搜索 N 个合法计划，取 eval return 最优（同 budget/rounds/env）。"""
    n = max(1, int(cfg.search_plans))
    rng = random.Random(int(seed) * 100003 + 7919)
    best: dict[str, Any] | None = None
    for _ in range(n):
        plan = sample_random_plan(env, cfg, seed, rng)
        res = evaluate_plan(env, cfg, seed, plan)
        if best is None or res["return"] > best["return"] + 1e-12:
            best = res
    assert best is not None
    best["plans_evaluated"] = n
    return best


class ExhaustiveLimitExceeded(RuntimeError):
    pass


def enumerate_legal_plans(env: Any, cfg: E4Config, seed: int, max_plans: int) -> list[list[Any]]:
    """DFS 枚举所有合法计划（每轮选 env.legal_actions() 中一个动作）；超过 max_plans 抛错。"""
    T = _num_rounds(env, cfg)
    plans: list[list[Any]] = []
    if max_plans < 1:
        raise ExhaustiveLimitExceeded("max_exhaustive_plans 必须 >=1")
    # 用显式栈/递归（T 很小）；每个节点 reset+重放 prefix 以保证 legal_actions 精确
    def dfs(prefix: list[Any]) -> None:
        if len(plans) > max_plans:
            raise ExhaustiveLimitExceeded(f"合法计划数超过 max_exhaustive_plans={max_plans}；exhaustive 仅用于小规模（S=4 等）")
        if len(prefix) == T:
            plans.append([normalize_action(a) for a in prefix])
            return
        _reset_env(env, seed)
        for a in prefix:
            env.step(a)
        for a in _legal(env):
            dfs(prefix + [a])
            if len(plans) > max_plans:
                raise ExhaustiveLimitExceeded(f"合法计划数超过 max_exhaustive_plans={max_plans}；exhaustive 仅用于小规模（S=4 等）")

    dfs([])
    return plans


def exhaustive_plan(env: Any, cfg: E4Config, seed: int) -> dict[str, Any]:
    plans = enumerate_legal_plans(env, cfg, seed, int(cfg.max_exhaustive_plans))
    best: dict[str, Any] | None = None
    for plan in plans:
        res = evaluate_plan(env, cfg, seed, plan)
        if best is None or res["return"] > best["return"] + 1e-12:
            best = res
    assert best is not None
    best["plans_evaluated"] = len(plans)
    return best


def baseline_eval(env: Any, cfg: E4Config, kind: str) -> list[dict[str, Any]]:
    """对 random/greedy/search/exhaustive 在 eval seeds 上跑并返回 per-episode 结果。"""
    results: list[dict[str, Any]] = []
    for i in range(max(1, int(cfg.eval_episodes))):
        seed = int(cfg.seed) + 1000 + i
        if kind == "random":
            rng = random.Random(seed * 100003 + 4241)
            plan = sample_random_plan(env, cfg, seed, rng)
            res = evaluate_plan(env, cfg, seed, plan)
        elif kind == "greedy":
            res = greedy_plan(env, cfg, seed)
        elif kind == "search":
            res = random_search_plan(env, cfg, seed)
        elif kind == "exhaustive":
            res = exhaustive_plan(env, cfg, seed)
        else:
            raise ValueError(f"未知 baseline kind={kind}")
        results.append(res)
    return results


# --------------------------------------------------------------------------- #
# 专家轨迹（供 BC / gnn-greedy 监督）
# --------------------------------------------------------------------------- #
def _expert_plan(env: Any, cfg: E4Config, seed: int) -> dict[str, Any]:
    if cfg.bc_expert == "search":
        return random_search_plan(env, cfg, seed)
    if cfg.bc_expert == "greedy":
        return greedy_plan(env, cfg, seed)
    if cfg.bc_expert == "exhaustive":
        return exhaustive_plan(env, cfg, seed)
    raise ValueError(f"bc_expert 必须是 search|greedy|exhaustive，得到 {cfg.bc_expert}")


def collect_expert_samples(env: Any, cfg: E4Config) -> tuple[list[dict[str, Any]], int]:
    """采集专家 plan 并重放成 (snapshot, legal, action_idx) 样本；同时返回专家计划评估数（成本记录）。

    只在训练 episodes 的种子（meta-train train 划）上采集；专家默认 search（与 search baseline 同 search_plans）。
    """
    samples: list[dict[str, Any]] = []
    plans_evaluated = 0
    for i in range(max(1, int(cfg.bc_episodes))):
        seed = int(cfg.seed) + i
        exp = _expert_plan(env, cfg, seed)
        plans_evaluated += int(exp.get("plans_evaluated", 0))
        plan = [normalize_action(a) for a in exp["plan"]]
        info = _reset_env(env, seed)
        for t, action in enumerate(plan):
            snap = snapshot_from_env(env, info)
            legal = _legal(env)
            idx = _action_index(legal, action)
            samples.append({"snapshot": snap, "legal": legal, "action_idx": idx, "seed": seed, "round": t})
            info = env.step(action)
    return samples, plans_evaluated


# --------------------------------------------------------------------------- #
# RL：REINFORCE+baseline / PPO
# --------------------------------------------------------------------------- #
def train_reinforce(env: Any, policy: torch.nn.Module, cfg: E4Config, device: str | torch.device = "cpu") -> dict[str, Any]:
    dev = torch.device(device)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    episodes = max(1, int(cfg.episodes))
    batch = max(1, int(cfg.batch_episodes))
    updates = max(1, math.ceil(episodes / batch))
    history: list[dict[str, Any]] = []
    done_episodes = 0
    for u in range(updates):
        n_this = min(batch, episodes - done_episodes)
        rollouts = [
            rollout_policy_episode(env, policy, cfg, int(cfg.seed) + done_episodes + i, greedy=False, device=dev)
            for i in range(n_this)
        ]
        done_episodes += n_this
        returns = torch.tensor([r["return"] for r in rollouts], dtype=torch.float32, device=dev)
        baseline = returns.mean() if cfg.baseline == "mean" else torch.zeros((), device=dev)
        opt.zero_grad()
        total = torch.zeros((), device=dev)
        n_steps = 0
        for ei, r in enumerate(rollouts):
            adv = returns[ei] - baseline
            for rec in r["_records"]:
                logits = policy.action_logits(rec["snapshot"], rec["legal"], device=dev)
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(torch.tensor(rec["action_idx"], device=dev))
                ent = dist.entropy()
                total = total + (-adv * logp - cfg.entropy_coef * ent)
                n_steps += 1
        loss = total / max(1, n_steps)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        opt.step()
        item = {
            "update": u,
            "episodes": [int(cfg.seed) + done_episodes - n_this + i for i in range(n_this)],
            "seeds": [int(r["seed"]) for r in rollouts],
            "episode_returns": [float(r["return"]) for r in rollouts],
            "episode_objectives": [float(r["objective"]) for r in rollouts],
            "episode_plans": [plan_to_rounds(r["plan"]) for r in rollouts],
            "mean_return": float(returns.mean().item()),
            "baseline": float(baseline.item()),
            "loss": float(loss.item()),
            "n_steps": n_steps,
        }
        history.append(item)
        print(
            f"[reinforce] update {u+1}/{updates} episodes={item['episodes']} mean_return={item['mean_return']:.4f} "
            f"baseline={item['baseline']:.4f} loss={item['loss']:.4f}",
            flush=True,
        )
    return {"history": history, "episodes": done_episodes, "updates": updates}


def _value_for_snapshot(value_net: ValueNet, snap: StateSnapshot, device: torch.device) -> torch.Tensor:
    feats = build_features(snap)
    node = feats["node"].to(device)
    g = feats["global"].to(device)
    return value_net(node, g)


def train_ppo(
    env: Any,
    policy: torch.nn.Module,
    value_net: ValueNet,
    cfg: E4Config,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    dev = torch.device(device)
    opt = torch.optim.Adam(list(policy.parameters()) + list(value_net.parameters()), lr=cfg.lr)
    episodes = max(1, int(cfg.episodes))
    batch = max(1, int(cfg.batch_episodes))
    updates = max(1, math.ceil(episodes / batch))
    history: list[dict[str, Any]] = []
    done_episodes = 0
    for u in range(updates):
        n_this = min(batch, episodes - done_episodes)
        rollouts = [
            rollout_policy_episode(env, policy, cfg, int(cfg.seed) + done_episodes + i, greedy=False, device=dev)
            for i in range(n_this)
        ]
        done_episodes += n_this
        # 收集每一步的 (snap, legal, idx, old_logp, adv, ret)
        items: list[dict[str, Any]] = []
        for r in rollouts:
            recs = r["_records"]
            T = len(recs)
            rewards = list(r["rewards"])
            old_values = [_value_for_snapshot(value_net, rec["snapshot"], dev).detach() for rec in recs]
            next_value = torch.zeros((), device=dev)
            advs: list[torch.Tensor] = [torch.zeros((), device=dev)] * T
            gae = torch.zeros((), device=dev)
            for t in range(T - 1, -1, -1):
                delta = rewards[t] + cfg.gamma * next_value - old_values[t]
                gae = delta + cfg.gamma * cfg.gae_lambda * gae
                advs[t] = gae
                next_value = old_values[t]
            for t, rec in enumerate(recs):
                items.append(
                    {
                        "record": rec,
                        "adv": advs[t],
                        "ret": advs[t] + old_values[t],
                        "old_logp": torch.tensor(rec["log_prob"], dtype=torch.float32, device=dev),
                    }
                )
        adv_all = torch.stack([it["adv"] for it in items])
        if items and len(items) > 1:
            adv_all = (adv_all - adv_all.mean()) / (adv_all.std(unbiased=False) + 1e-8)
        for it, a in zip(items, adv_all):
            it["adv"] = a.detach()
        losses = []
        for epoch in range(max(1, int(cfg.ppo_epochs))):
            opt.zero_grad()
            total = torch.zeros((), device=dev)
            for it in items:
                rec = it["record"]
                logits = policy.action_logits(rec["snapshot"], rec["legal"], device=dev)
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(torch.tensor(rec["action_idx"], device=dev))
                ent = dist.entropy()
                ratio = torch.exp(new_logp - it["old_logp"])
                s1 = ratio * it["adv"]
                s2 = torch.clamp(ratio, 1.0 - cfg.clip, 1.0 + cfg.clip) * it["adv"]
                pi_loss = -torch.minimum(s1, s2).mean() if s1.dim() > 0 else -torch.minimum(s1, s2)
                new_v = _value_for_snapshot(value_net, rec["snapshot"], dev)
                v_loss = (new_v - it["ret"].detach()) ** 2
                total = total + pi_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent
            loss = total / max(1, len(items))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value_net.parameters()), cfg.grad_clip)
            opt.step()
            losses.append(float(loss.item()))
        returns = [float(r["return"]) for r in rollouts]
        item = {
            "update": u,
            "episodes": [int(cfg.seed) + done_episodes - n_this + i for i in range(n_this)],
            "seeds": [int(r["seed"]) for r in rollouts],
            "episode_returns": returns,
            "episode_objectives": [float(r["objective"]) for r in rollouts],
            "episode_plans": [plan_to_rounds(r["plan"]) for r in rollouts],
            "mean_return": float(sum(returns) / len(returns)),
            "policy_losses": losses,
            "n_steps": len(items),
        }
        history.append(item)
        print(
            f"[ppo] update {u+1}/{updates} episodes={item['episodes']} mean_return={item['mean_return']:.4f} "
            f"losses={[round(x,4) for x in losses]}",
            flush=True,
        )
    return {"history": history, "episodes": done_episodes, "updates": updates}


# --------------------------------------------------------------------------- #
# 监督 baselines：BC（匹配级）/ GNN 边打分 + 贪心解码
# --------------------------------------------------------------------------- #
def train_bc(env: Any, policy: torch.nn.Module, cfg: E4Config, device: str | torch.device = "cpu") -> dict[str, Any]:
    dev = torch.device(device)
    samples, expert_plans_evaluated = collect_expert_samples(env, cfg)
    if not samples:
        raise RuntimeError("BC 没有采到专家样本")
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    history: list[dict[str, Any]] = []
    for epoch in range(max(1, int(cfg.bc_epochs))):
        opt.zero_grad()
        total = torch.zeros((), device=dev)
        correct = 0
        for s in samples:
            logits = policy.action_logits(s["snapshot"], s["legal"], device=dev)
            target = torch.tensor(s["action_idx"], device=dev)
            total = total + F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            correct += int(int(torch.argmax(logits).item()) == s["action_idx"])
        loss = total / len(samples)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        opt.step()
        item = {"epoch": epoch, "loss": float(loss.item()), "accuracy": correct / len(samples)}
        history.append(item)
        if epoch == 0 or epoch == cfg.bc_epochs - 1 or (epoch + 1) % max(1, cfg.bc_epochs // 4) == 0:
            print(f"[bc] epoch {epoch+1}/{cfg.bc_epochs} loss={item['loss']:.4f} acc={item['accuracy']:.3f}", flush=True)
    return {
        "history": history,
        "episodes": int(cfg.bc_episodes),
        "updates": int(cfg.bc_epochs),
        "n_samples": len(samples),
        "expert": cfg.bc_expert,
        "bc_episodes": int(cfg.bc_episodes),
        "plans_evaluated": int(expert_plans_evaluated),
    }


def train_gnn_edge_bc(env: Any, policy: GNNPolicy, cfg: E4Config, device: str | torch.device = "cpu") -> dict[str, Any]:
    """GNN 边打分器：用专家动作的边标签做 BCE（每轮正例=专家匹配里的边），解码时匹配内边分求和后贪心。"""
    dev = torch.device(device)
    samples, expert_plans_evaluated = collect_expert_samples(env, cfg)
    if not samples:
        raise RuntimeError("gnn-greedy 没有采到专家样本")
    # 预计算边标签
    data: list[dict[str, Any]] = []
    for s in samples:
        pair_keys = build_features(s["snapshot"])["pair_keys"]
        pos = set(normalize_action(s["legal"][s["action_idx"]]))
        labels = [1.0 if k in pos else 0.0 for k in pair_keys]
        data.append({"snapshot": s["snapshot"], "labels": torch.tensor(labels, dtype=torch.float32, device=dev)})
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    history: list[dict[str, Any]] = []
    for epoch in range(max(1, int(cfg.bc_epochs))):
        opt.zero_grad()
        total = torch.zeros((), device=dev)
        for d in data:
            logits = policy.edge_logits(d["snapshot"], device=dev)
            total = total + F.binary_cross_entropy_with_logits(logits, d["labels"])
        loss = total / len(data)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        opt.step()
        history.append({"epoch": epoch, "loss": float(loss.item())})
        if epoch == 0 or epoch == cfg.bc_epochs - 1 or (epoch + 1) % max(1, cfg.bc_epochs // 4) == 0:
            print(f"[gnn-greedy] epoch {epoch+1}/{cfg.bc_epochs} bce={float(loss.item()):.4f}", flush=True)
    with torch.no_grad():
        policy.empty_logit.zero_()  # 贪心解码时空匹配分数为 0（边分求和）
    return {
        "history": history,
        "episodes": int(cfg.bc_episodes),
        "updates": int(cfg.bc_epochs),
        "n_samples": len(data),
        "expert": cfg.bc_expert,
        "bc_episodes": int(cfg.bc_episodes),
        "plans_evaluated": int(expert_plans_evaluated),
    }


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def _policy_for(algo: str, cfg: E4Config) -> torch.nn.Module:
    if algo == "mlp-greedy":
        return MLPPolicy(hidden=cfg.hidden)
    return GNNPolicy(hidden=cfg.hidden, gnn_layers=cfg.gnn_layers)


def run_algo(env: Any, cfg: E4Config, *, device: str | torch.device = "cpu") -> dict[str, Any]:
    """跑一个 algo：训练（如需）+ eval（cfg.eval_episodes 个 eval seeds），返回结果与历史。"""
    dev = torch.device(device)
    algo = cfg.algo
    if algo not in METHOD_NAMES:
        raise ValueError(f"不支持 algo={algo}；可选 {ALL_ALGOS}")
    _set_seed(int(cfg.seed))
    method = METHOD_NAMES[algo]
    t0 = time.perf_counter()
    train_history: dict[str, Any] | None = None
    train_elapsed = 0.0
    policy: torch.nn.Module | None = None
    value_net: ValueNet | None = None

    if algo in ("random", "greedy", "search", "exhaustive"):
        eval_results = baseline_eval(env, cfg, algo)
    else:
        policy = _policy_for(algo, cfg).to(dev)
        tt0 = time.perf_counter()
        if algo == "reinforce":
            train_history = train_reinforce(env, policy, cfg, device=dev)
        elif algo == "ppo":
            value_net = ValueNet(hidden=cfg.hidden).to(dev)
            train_history = train_ppo(env, policy, value_net, cfg, device=dev)
        elif algo == "mlp-greedy":
            value_net = ValueNet(hidden=cfg.hidden).to(dev)
            train_history = train_ppo(env, policy, value_net, cfg, device=dev)
        elif algo == "bc":
            train_history = train_bc(env, policy, cfg, device=dev)
        elif algo == "gnn-greedy":
            assert isinstance(policy, GNNPolicy)
            train_history = train_gnn_edge_bc(env, policy, cfg, device=dev)
        else:  # pragma: no cover
            raise ValueError(algo)
        _sync(dev)
        train_elapsed = time.perf_counter() - tt0
        eval_results = evaluate_policy(env, policy, cfg, device=dev)

    _sync(dev)
    total_elapsed = time.perf_counter() - t0
    return {
        "algo": algo,
        "method": method,
        "train_history": train_history,
        "eval_results": eval_results,
        "train_elapsed": float(train_elapsed),
        "total_elapsed": float(total_elapsed),
        "policy": policy,
        "value_net": value_net,
    }


# --------------------------------------------------------------------------- #
# 汇总 metrics.json（Lead 约定的最小块 + 扩展）
# --------------------------------------------------------------------------- #
def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _std(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return float(math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs)))


def summarize_metrics(
    cfg: E4Config,
    run: Mapping[str, Any],
    env: Any,
    *,
    device: str | torch.device = "cpu",
    output_dir: str | None = None,
) -> dict[str, Any]:
    dev = torch.device(device)
    eval_results = list(run["eval_results"])
    returns = [float(r["return"]) for r in eval_results]
    objectives = [float(r["objective"]) for r in eval_results]
    cap_keys: list[str] = []
    for r in eval_results:
        for k in r.get("capability_accuracy", {}):
            if k not in cap_keys:
                cap_keys.append(k)
    per_cap = {k: _mean([float(r.get("capability_accuracy", {}).get(k, 0.0)) for r in eval_results]) for k in cap_keys}
    req = list(getattr(env, "required_capabilities", []) or [])
    per_cap_req = {k: per_cap.get(k, 0.0) for k in req}
    nodes = list(getattr(env, "nodes", []))
    mock_flag = bool(getattr(env, "contains_mock", cfg.mock_backbone))
    metrics: dict[str, Any] = {
        "experiment": "E4",
        "method": run["method"],
        "algo": run["algo"],
        "variant": cfg.variant or f"{run['algo']}@{cfg.env_kind}",
        "seed": int(cfg.seed),
        "budget": int(getattr(env, "budget", cfg.budget)),
        "rounds": int(getattr(env, "rounds", cfg.rounds)),
        "nodes": nodes,
        "required_capabilities": req,
        "mock_backbone": mock_flag,
        "partition": cfg.partition,
        "edges": {
            "distinct_edges": _mean([float(r["distinct_edges"]) for r in eval_results]),
            "executed_edges": _mean([float(r["executed_edges"]) for r in eval_results]),
            "per_episode_distinct": [int(r["distinct_edges"]) for r in eval_results],
            "per_episode_executed": [int(r["executed_edges"]) for r in eval_results],
        },
        "cost": {
            "elapsed_seconds": float(run["total_elapsed"]),
            "train_seconds": float(run["train_elapsed"]),
            "eval_seconds": float(max(0.0, run["total_elapsed"] - run["train_elapsed"])),
            "gpu_seconds": float(run["total_elapsed"]) if dev.type == "cuda" else 0.0,
            "device": str(dev),
            "note": "gpu_seconds 仅在 cuda 设备上等于墙钟秒；CPU 上为 0；不含 E3 蒸馏实际 GPU 成本（待 E3 计时）",
        },
        "metrics": {
            "primary": {
                "mean_accuracy": _mean(objectives),
                "std": _std(objectives),
                "n": len(objectives),
                "note": "primary accuracy = 每 episode 最终 objective（required 能力上最佳专家准确率均值；cost 未计入）；mean_return 另列",
            },
            "mean_return": _mean(returns),
            "std_return": _std(returns),
            "return_definition": "terminal: objective_final - objective_initial - edge_cost*cost_units（见 cfg.reward_mode/cost）",
            "per_capability": per_cap,
            "per_required_capability": per_cap_req,
            "coverage": _mean([float(r.get("coverage", 0.0)) for r in eval_results]),
            "returns": returns,
            "objectives": objectives,
            "eval_seeds": [int(r["seed"]) for r in eval_results],
        },
        "config": {
            "algo": run["algo"],
            "env_kind": cfg.env_kind,
            "episodes": cfg.episodes,
            "eval_episodes": cfg.eval_episodes,
            "budget": cfg.budget,
            "rounds": cfg.rounds,
            "nodes": nodes,
            "required_capabilities": req,
            "seed": cfg.seed,
            "hidden": cfg.hidden,
            "gnn_layers": cfg.gnn_layers,
            "lr": cfg.lr,
            "gamma": cfg.gamma,
            "gae_lambda": cfg.gae_lambda,
            "clip": cfg.clip,
            "ppo_epochs": cfg.ppo_epochs,
            "batch_episodes": cfg.batch_episodes,
            "entropy_coef": cfg.entropy_coef,
            "value_coef": cfg.value_coef,
            "reward_mode": cfg.reward_mode,
            "baseline": cfg.baseline,
            "search_plans": cfg.search_plans,
            "max_exhaustive_plans": cfg.max_exhaustive_plans,
            "bc_episodes": cfg.bc_episodes,
            "bc_epochs": cfg.bc_epochs,
            "bc_expert": cfg.bc_expert,
            "connectivity": cfg.connectivity,
            "reuse": cfg.reuse,
            "direction": cfg.direction,
            "support_k": cfg.support_k,
            "kd_weight": cfg.kd_weight,
            "expert_pool": cfg.expert_pool,
            "partition_train": cfg.partition_train,
            "partition_eval": cfg.partition_eval,
            "output_dir": output_dir,
        },
        "constraint_flags": {
            "connectivity": cfg.connectivity,
            "reuse": cfg.reuse,
            "direction": cfg.direction,
            "support_k": cfg.support_k,
            "kd_weight": cfg.kd_weight,
            "note": "toy env 实现 connectivity/reuse；direction/support_k/kd_weight 仅透传 E3（toy 不支持）",
        },
        "environment": {
            "env_class": type(env).__name__,
            "env_kind": cfg.env_kind,
            "mock": mock_flag,
            "note": "toy = 合成动力学，仅验证代码通路，不是真实模型/数据结果；E3 env 为真实蒸馏（CPU 冒烟/mock C 权重，GPU 未验证）",
        },
        "train": {
            "episodes": int((run.get("train_history") or {}).get("episodes", 0)),
            "updates": int((run.get("train_history") or {}).get("updates", 0)),
            "samples": int((run.get("train_history") or {}).get("n_samples", 0)),
            "train_plans_evaluated": int((run.get("train_history") or {}).get("plans_evaluated", 0)),
            "eval_plans_evaluated": int(sum(int(r.get("plans_evaluated", 0)) for r in eval_results)),
            "plans_evaluated": int(
                sum(int(r.get("plans_evaluated", 0)) for r in eval_results)
                + int((run.get("train_history") or {}).get("plans_evaluated", 0))
            ),
        },
    }
    return metrics


def to_jsonable(obj: Any) -> Any:
    """把记录转成 JSON 可序列化对象（tensor/numpy/Path/未知类型兜底）。"""
    import json as _json

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        try:
            return obj.tolist()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(obj, "__fspath__"):
        return str(obj)
    try:
        _json.dumps(obj)
        return obj
    except Exception:  # noqa: BLE001
        return repr(obj)


def episode_to_public(rec: Mapping[str, Any]) -> dict[str, Any]:
    """去掉内部字段（_records 等含大对象），保留可写盘的 per-seed 结果与 plan。"""
    out = {k: v for k, v in rec.items() if not str(k).startswith("_")}
    out["plan_rounds"] = plan_to_rounds(list(rec.get("plan", [])))
    return to_jsonable(out)


__all__ = [
    "ALL_ALGOS",
    "E4Config",
    "ExhaustiveLimitExceeded",
    "METHOD_NAMES",
    "baseline_eval",
    "collect_expert_samples",
    "enumerate_legal_plans",
    "episode_to_public",
    "evaluate_plan",
    "evaluate_policy",
    "exhaustive_plan",
    "greedy_plan",
    "plan_export_dict",
    "plan_to_rounds",
    "random_search_plan",
    "rollout_policy_episode",
    "run_algo",
    "sample_random_plan",
    "summarize_metrics",
    "to_jsonable",
    "train_bc",
    "train_gnn_edge_bc",
    "train_ppo",
    "train_reinforce",
]
