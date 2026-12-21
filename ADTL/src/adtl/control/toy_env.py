"""E4 控制器开发用 toy 拓扑环境（合成动力学，不是真实 CLEVR/专家结果）。

目的：在 E3 `TopologyEnv` 落盘前，用与 task-10 完全相同的接口契约（reset / legal_actions /
step / run_plan / final_evaluate / state）驱动控制器与 baselines，并测试动作合法性、匹配/预算/连通约束、
RL 更新与 baselines 的可运行性。

接口契约（与 task-10 计划一致；E4 只依赖这些）：
  env.nodes: list[str]           节点 id（默认 S=4 medium reps：A-color-medium, B-shape-medium,
                                 C-spatial-medium, D-count-medium，便于导出 E3 可直接用的 plan）
  env.required_capabilities      默认 all4 = [color, shape, spatial, count]
  env.budget (B) / env.rounds (T) / env.T / env.B
  reset(seed=None, state_samples=None, final_eval_samples=None) -> info
  legal_actions() -> list[matching]，matching = ((u,v), ...) 无向边 tuple（规范排序）；空匹配 ()
  step(matching) -> info
  run_plan(plan) -> info（要求 run_plan 前已 reset；plan 长度 = rounds）
  final_evaluate() -> info
  state() -> dict（控制器特征用，见 adtl.control.state）

动作合法性（硬掩码，非惩罚）：
  - matching：每节点每轮至多一条边；
  - 累计不同边数 ≤ B（reuse=allow 时复用旧边不增预算；reuse=forbid 时禁止复用）；
  - connectivity=required 时：当前累计图必须能在剩余轮次与预算内完成"覆盖全部 N 节点的连通"，
    否则该动作不进入 legal_actions（保证选中动作一定可行；不把约束交给惩罚）；
  - connectivity=none：只受 matching + 预算约束（用于消融/对照）。

合成动力学（仅 toy）：每执行一条 (u,v) 边，双方对每个能力按 transfer_rate 向对方较高准确率靠拢
（双向互学；旧边复用可继续缩小差距）；初始仅 native 能力高（0.9），其余低（0.05）。
终端奖励 = required 能力上"最佳专家准确率"均值 − 参考基线（初始值） − edge_cost × 成本项。
  reward_aggregate: "mean"（默认：所有节点平均；transfer 会提升均值）| "max"（每能力取最佳专家；初始即 0.9，toy 下无提升）
  cost_mode: "executed"（按执行边数，含复用）| "distinct"（按新增不同边数）
  jitter: reset(seed) 时对初始准确率做 ±jitter 抖动（默认 0；用于给不同 episode 引入差异）
**以上数值纯属合成测试，不构成任何能力/性能结论。**
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

from ..labels import CAPABILITIES
from .state import edge_key, normalize_action

DEFAULT_NODES = ["A-color-medium", "B-shape-medium", "C-spatial-medium", "D-count-medium"]
DEFAULT_SCALES = {
    "A-color-medium": 25_560_000.0,
    "B-shape-medium": 23_570_000.0,
    "C-spatial-medium": 30_480_000.0,
    "D-count-medium": 25_560_000.0,
}
EXTRA_SCALES = [12_000_000.0, 86_000_000.0, 12_000_000.0, 86_000_000.0]
MAX_NODES = 8


def native_capability_for(node: str, capabilities: Sequence[str] = CAPABILITIES) -> str:
    low = str(node).lower()
    for c in capabilities:
        if c in low:
            return c
    return capabilities[0]


def _matchings_for(nodes: Sequence[str]) -> list[tuple[tuple[str, str], ...]]:
    """枚举所有严格匹配（含空匹配），返回规范排序的 tuple；n<=8。"""
    names = [str(n) for n in nodes]
    n = len(names)
    out: list[tuple[tuple[str, str], ...]] = []
    used = [False] * n

    def rec(i: int, cur: list[tuple[str, str]]) -> None:
        if i >= n:
            out.append(tuple(sorted(cur)))
            return
        if used[i]:
            rec(i + 1, cur)
            return
        # 让 i 不参与本轮
        rec(i + 1, cur)
        # i 与 j 配对
        used[i] = True
        for j in range(i + 1, n):
            if used[j]:
                continue
            used[j] = True
            cur.append(edge_key(names[i], names[j]))
            rec(i + 1, cur)
            cur.pop()
            used[j] = False
        used[i] = False

    rec(0, [])
    # 去重 + 确定性排序：按边数、再按字典序
    uniq = sorted(set(out), key=lambda m: (len(m), m))
    return uniq


_MATCHING_CACHE: dict[tuple[str, ...], list[tuple[tuple[str, str], ...]]] = {}


def enumerate_matchings(nodes: Sequence[str]) -> list[tuple[tuple[str, str], ...]]:
    key = tuple(str(n) for n in nodes)
    if key not in _MATCHING_CACHE:
        _MATCHING_CACHE[key] = _matchings_for(key)
    return list(_MATCHING_CACHE[key])


@lru_cache(maxsize=None)
def _matching_count(n: int) -> int:
    """K_n 的匹配数（含空），小 n 用递归。"""
    if n <= 1:
        return 1
    return _matching_count(n - 1) + (n - 1) * _matching_count(n - 2)


class ToyTopologyEnv:
    """toy 环境；接口与 E3 TopologyEnv 契约对齐（见模块 docstring）。"""

    def __init__(
        self,
        *,
        nodes: Sequence[str] | int | None = None,
        capabilities: Sequence[str] | None = None,
        required_capabilities: Sequence[str] | None = None,
        budget: int = 4,
        rounds: int = 2,
        init_native_accuracy: float = 0.9,
        init_other_accuracy: float = 0.05,
        transfer_rate: float = 0.6,
        known_threshold: float = 0.6,
        metric_threshold: float = 0.6,
        edge_cost: float = 0.02,
        cost_mode: str = "executed",
        reward_aggregate: str = "mean",
        connectivity: str = "required",
        reuse: str = "allow",
        direction: str = "undirected",
        seed: int = 0,
        jitter: float = 0.0,
        native_capability: Mapping[str, str] | None = None,
        node_scale: Mapping[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        caps = list(capabilities or CAPABILITIES)
        if nodes is None:
            names = list(DEFAULT_NODES)
        elif isinstance(nodes, int):
            n = int(nodes)
            if n < 2:
                raise ValueError("toy env 至少需要 2 个节点")
            if n <= len(DEFAULT_NODES):
                names = DEFAULT_NODES[:n]
            else:
                names = list(DEFAULT_NODES) + [f"extra-{i}" for i in range(1, n - len(DEFAULT_NODES) + 1)]
        else:
            names = [str(n) for n in nodes]
        if len(names) > MAX_NODES:
            raise ValueError(
                f"动作空间枚举仅支持 n_nodes<=8（收到 {len(names)}）；12 节点压力设置未支持，请等 E4/E3 的 12 节点专用实现"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"节点 id 重复: {names}")
        self.nodes: list[str] = names
        self.node_ids = self.nodes
        self.capabilities: list[str] = caps
        if required_capabilities is None:
            req = [c for c in dict.fromkeys(native_capability_for(n, caps) for n in names)]
        else:
            req = [str(c) for c in required_capabilities]
        unknown = [c for c in req if c not in caps]
        if unknown:
            raise ValueError(f"required_capabilities 含未知能力 {unknown}（能力空间 {caps}）")
        self.required_capabilities: list[str] = req
        self.required = self.required_capabilities
        self.budget = int(budget)
        self.B = self.budget
        self.rounds = int(rounds)
        self.T = self.rounds
        self.init_native_accuracy = float(init_native_accuracy)
        self.init_other_accuracy = float(init_other_accuracy)
        self.transfer_rate = float(transfer_rate)
        self.known_threshold = float(known_threshold)
        self.metric_threshold = float(metric_threshold)
        self.edge_cost = float(edge_cost)
        if cost_mode not in ("executed", "distinct"):
            raise ValueError("cost_mode 必须是 executed|distinct")
        self.cost_mode = cost_mode
        if reward_aggregate not in ("max", "mean"):
            raise ValueError("reward_aggregate 必须是 max|mean")
        self.reward_aggregate = reward_aggregate
        if connectivity not in ("required", "none"):
            raise ValueError("connectivity 必须是 required|none")
        self.connectivity = connectivity
        if reuse not in ("allow", "forbid"):
            raise ValueError("reuse 必须是 allow|forbid")
        self.reuse = reuse
        if direction not in ("undirected",):
            raise NotImplementedError("toy env 只实现 undirected（direction 透传留给 E3 TopologyEnv）")
        self.direction = direction
        self.seed = int(seed)
        self.jitter = float(jitter)

        nat = dict(native_capability or {})
        self.native_capability: dict[str, str] = {
            n: str(nat.get(n, native_capability_for(n, caps))) for n in names
        }
        scale = dict(node_scale or {})
        self.node_scale: dict[str, float] = {}
        for i, n in enumerate(names):
            if n in scale:
                self.node_scale[n] = float(scale[n])
            elif n in DEFAULT_SCALES:
                self.node_scale[n] = DEFAULT_SCALES[n]
            else:
                self.node_scale[n] = float(EXTRA_SCALES[(i - len(DEFAULT_NODES)) % len(EXTRA_SCALES)])

        # 预计算全部匹配（n<=8）
        self._all_matchings = enumerate_matchings(self.nodes)
        self._feas_cache: dict[tuple[frozenset, int], bool] = {}

        if self.budget < 1:
            raise ValueError("budget 至少为 1")
        if self.rounds < 1:
            raise ValueError("rounds 至少为 1")
        if self.connectivity == "required":
            max_new = self.rounds * (len(self.nodes) // 2)
            if len(self.nodes) - 1 > self.budget:
                raise ValueError(
                    f"约束不可行：连通 {len(self.nodes)} 节点至少需 {len(self.nodes)-1} 条不同边，但 budget={self.budget}"
                )
            if len(self.nodes) - 1 > max_new:
                raise ValueError(
                    f"约束不可行：T={self.rounds} 轮匹配最多新增 {max_new} 条不同边，连通 {len(self.nodes)} 节点需 {len(self.nodes)-1}"
                )

        self._init = True
        self.reset(seed=self.seed)

    # ------------------------------------------------------------------ #
    # 约束/可行性
    # ------------------------------------------------------------------ #
    def _connected(self, edges: Iterable[tuple[str, str]]) -> bool:
        adj: dict[str, set[str]] = {n: set() for n in self.nodes}
        for u, v in edges:
            if u in adj and v in adj:
                adj[u].add(v)
                adj[v].add(u)
        seen = {self.nodes[0]}
        stack = [self.nodes[0]]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return len(seen) == len(self.nodes)

    def _feasible(self, edges: frozenset, remaining_rounds: int) -> bool:
        """当前累计边集合是否可在 remaining_rounds 内、预算 B 内完成覆盖全部节点的连通。"""
        if self.connectivity == "none":
            return True
        if self._connected(edges):
            return True
        if remaining_rounds <= 0:
            return False
        key = (edges, remaining_rounds)
        if key in self._feas_cache:
            return self._feas_cache[key]
        budget_left = self.budget - len(edges)
        ok = False
        for m in self._all_matchings:
            new = [e for e in m if e not in edges]
            if not new or len(new) > budget_left:
                continue
            if self._feasible(frozenset(set(edges) | set(new)), remaining_rounds - 1):
                ok = True
                break
        self._feas_cache[key] = ok
        return ok

    def legal_actions(self) -> list[tuple[tuple[str, str], ...]]:
        """当前轮合法 matching 列表（硬约束，含可行性预判；不合法动作不会出现）。"""
        if getattr(self, "done", False):
            raise RuntimeError("episode 已结束；请先 reset()")
        current = set(self._edges.keys())
        remaining_after = self.rounds - self._round - 1
        out: list[tuple[tuple[str, str], ...]] = []
        for m in self._all_matchings:
            if self.reuse == "forbid" and any(e in current for e in m):
                continue
            new = {e for e in m if e not in current}
            if len(current) + len(new) > self.budget:
                continue
            if self.connectivity == "required" and not self._feasible(frozenset(current | new), remaining_after):
                continue
            out.append(m)
        return out

    # ------------------------------------------------------------------ #
    # 合成动力学与状态
    # ------------------------------------------------------------------ #
    def _objective(self) -> float:
        if not self.required_capabilities:
            return 0.0
        if self.reward_aggregate == "max":
            vals = [max(self._acc[n][c] for n in self.nodes) for c in self.required_capabilities]
        else:
            vals = [sum(self._acc[n][c] for n in self.nodes) / len(self.nodes) for c in self.required_capabilities]
        return float(sum(vals) / len(vals))

    def _coverage(self) -> float:
        if not self.required_capabilities:
            return 0.0
        hit = 0
        for c in self.required_capabilities:
            best = max(self._acc[n][c] for n in self.nodes)
            if best >= self.metric_threshold:
                hit += 1
        return hit / len(self.required_capabilities)

    def _capability_accuracy(self) -> dict[str, float]:
        return {
            c: (max(self._acc[n][c] for n in self.nodes) if self.reward_aggregate == "max" else sum(self._acc[n][c] for n in self.nodes) / len(self.nodes))
            for c in self.capabilities
        }

    def reset(self, seed: int | None = None, state_samples: Any = None, final_eval_samples: Any = None, **kwargs: Any) -> dict[str, Any]:
        import random as _random

        self._seed = self.seed if seed is None else int(seed)
        rng = _random.Random(self._seed * 1000003 + 17)
        j = self.jitter
        self._acc: dict[str, dict[str, float]] = {}
        for n in self.nodes:
            row: dict[str, float] = {}
            for c in self.capabilities:
                base = self.init_native_accuracy if self.native_capability.get(n) == c else self.init_other_accuracy
                if j > 0:
                    base = base + rng.uniform(-j, j)
                row[c] = max(0.0, min(1.0, float(base)))
            self._acc[n] = row
        self._edges: dict[tuple[str, str], dict[str, float]] = {}
        self._round = 0
        self.done = False
        self.executed_edges = 0
        self._cum_reward = 0.0
        self._recent: set[str] = set()
        self._ever: set[str] = set()
        self._initial_objective = self._objective()
        self._last_objective = self._initial_objective
        self._feas_cache = {}
        return self._info(step_reward=0.0, matching=(), step=False)

    def _info(self, *, step_reward: float, matching: tuple[tuple[str, str], ...] = (), step: bool = True) -> dict[str, Any]:
        return {
            "reward": float(step_reward),
            "done": bool(self.done),
            "round": int(self._round),
            "rounds": int(self.rounds),
            "used_edges": [list(e) for e in matching],
            "executed_edges_total": int(self.executed_edges),
            "distinct_edges": [list(e) for e in sorted(self._edges)],
            "distinct_edge_count": len(self._edges),
            "capability_accuracy": self._capability_accuracy(),
            "node_capability_accuracy": {n: dict(self._acc[n]) for n in self.nodes},
            "coverage": self._coverage(),
            "objective": self._objective(),
            "initial_objective": self._initial_objective,
            "budget": int(self.budget),
            "budget_remaining": int(self.budget - len(self._edges)),
            "cumulative_reward": float(self._cum_reward),
            "terminal_reward": float(self._cum_reward) if self.done else None,
            "required_capabilities": list(self.required_capabilities),
            "step": bool(step),
        }

    def state(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "capabilities": list(self.capabilities),
            "cap_accuracy": {n: dict(self._acc[n]) for n in self.nodes},
            "known": {n: [c for c in self.capabilities if self._acc[n][c] >= self.known_threshold] for n in self.nodes},
            "native_capability": dict(self.native_capability),
            "scale": {n: float(self.node_scale.get(n, 0.0)) for n in self.nodes},
            "degree": {n: sum(1 for e in self._edges if n in e) for n in self.nodes},
            "recent_involved": {n: (n in self._recent) for n in self.nodes},
            "ever_involved": {n: (n in self._ever) for n in self.nodes},
            "edges": [(u, v, int(info["last_used_round"]), int(info["used_count"])) for (u, v), info in sorted(self._edges.items())],
            "required": list(self.required_capabilities),
            "budget": int(self.budget),
            "budget_remaining": int(self.budget - len(self._edges)),
            "round": int(self._round),
            "rounds": int(self.rounds),
            "distinct_edges": [list(e) for e in sorted(self._edges)],
            "used_edges": [list(e) for e in sorted(self._edges)],
        }

    # ------------------------------------------------------------------ #
    # 交互
    # ------------------------------------------------------------------ #
    def step(self, matching: Any) -> dict[str, Any]:
        if self.done:
            raise RuntimeError("episode 已结束；请先 reset()")
        action = normalize_action(matching)
        legal = self.legal_actions()
        if action not in legal:
            raise ValueError(
                f"非法动作：{action} 不在 legal_actions 中（匹配/预算/复用/连通可行性约束；合法数={len(legal)}）"
            )
        # 合成双向互学：用旧值同时更新
        updates: list[tuple[str, str, float]] = []
        for u, v in action:
            for c in self.capabilities:
                au, av = self._acc[u][c], self._acc[v][c]
                if av > au:
                    updates.append((u, c, au + self.transfer_rate * (av - au)))
                elif au > av:
                    updates.append((v, c, av + self.transfer_rate * (au - av)))
        for n, c, val in updates:
            self._acc[n][c] = max(0.0, min(1.0, float(val)))

        round_before = self._round
        new_distinct = 0
        for key in action:
            if key in self._edges:
                self._edges[key]["used_count"] += 1
                self._edges[key]["last_used_round"] = round_before
            else:
                self._edges[key] = {"last_used_round": round_before, "used_count": 1}
                new_distinct += 1
        self.executed_edges += len(action)
        nodes_in = {x for e in action for x in e}
        self._recent = nodes_in
        self._ever |= nodes_in
        self._round += 1
        self.done = self._round >= self.rounds

        obj_now = self._objective()
        gain = obj_now - getattr(self, "_last_objective", self._initial_objective)
        self._last_objective = obj_now
        cost_units = len(action) if self.cost_mode == "executed" else new_distinct
        step_reward = gain - self.edge_cost * cost_units
        self._cum_reward += step_reward
        return self._info(step_reward=step_reward, matching=action, step=True)

    def run_plan(self, plan: Sequence[Any]) -> dict[str, Any]:
        if self._round != 0:
            raise RuntimeError("run_plan 需要刚 reset 的环境（请先 reset()）")
        plan = list(plan)
        if len(plan) != self.rounds:
            raise ValueError(f"plan 长度 {len(plan)} != rounds {self.rounds}")
        info: dict[str, Any] | None = None
        for m in plan:
            info = self.step(m)
        assert info is not None
        return info

    def final_evaluate(self) -> dict[str, Any]:
        return {
            "done": bool(self.done),
            "round": int(self._round),
            "rounds": int(self.rounds),
            "capability_accuracy": self._capability_accuracy(),
            "node_capability_accuracy": {n: dict(self._acc[n]) for n in self.nodes},
            "coverage": self._coverage(),
            "objective": self._objective(),
            "initial_objective": self._initial_objective,
            "terminal_reward": float(self._cum_reward) if self.done else None,
            "cumulative_reward": float(self._cum_reward),
            "distinct_edges": [list(e) for e in sorted(self._edges)],
            "executed_edges_total": int(self.executed_edges),
            "budget_remaining": int(self.budget - len(self._edges)),
        }

    # 兼容属性：E4 适配层/测试读取
    @property
    def round(self) -> int:
        return int(self._round)

    def plan_edges(self, plan: Sequence[Any]) -> list[list[tuple[str, str]]]:
        return [[edge_key(u, v) for (u, v) in normalize_action(m)] for m in plan]


__all__ = [
    "DEFAULT_NODES",
    "MAX_NODES",
    "ToyTopologyEnv",
    "enumerate_matchings",
    "native_capability_for",
]
