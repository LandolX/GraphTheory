"""V1 single-target structural environment (ideal capability propagation).

This is the *ideal structural layer* of docs/22/23, not real KD:
  - selected nodes each start with their native capability;
  - a directed edge u -> v means u teaches v;
  - one round is a directed matching (each node at most one incident edge);
  - the target cannot have outgoing edges;
  - each round propagates the teacher's round-start knowledge only
    (no same-round relay);
  - cumulative directed edges are bounded by B (distinct directed edges);
  - reuse is allowed (and costs another execution);
  - target success is R(t) subset K_target;
  - per-round graphs must remain acyclic;
  - final plan additionally requires every selected node to reach the target.

The real KD transition is intentionally not implemented here. A later module can
swap this structural transition for the real accuracy/KD environment while
keeping the selection/target/action contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from ..labels import CAPABILITIES
from .pool import Expert
from .selection import Selection, ordered_capabilities, required_groups

DirectedEdge = tuple[str, str]
Matching = tuple[DirectedEdge, ...]
Plan = tuple[Matching, ...]


class IllegalAction(ValueError):
    """The matching is not a legal action in the current state."""


class StateError(ValueError):
    """Invalid construction/plan state."""


def normalize_edge(edge) -> DirectedEdge:
    if not isinstance(edge, (tuple, list)) or len(edge) != 2:
        raise ValueError(f"有向边必须为 (u,v) 二元组，收到 {edge!r}")
    u, v = str(edge[0]), str(edge[1])
    if not u or not v:
        raise ValueError(f"边的端点不能为空: {edge!r}")
    if u == v:
        raise ValueError(f"不允许自环: {u}")
    return (u, v)


def normalize_matching(matching) -> Matching:
    """Normalize a directed matching; direction is significant."""
    if matching is None:
        return ()
    if isinstance(matching, (str, bytes, Mapping)):
        raise ValueError(f"matching 必须是边的序列，收到 {type(matching).__name__}")
    edges: list[DirectedEdge] = []
    used: set[str] = set()
    seen: set[DirectedEdge] = set()
    for raw in matching:
        edge = normalize_edge(raw)
        if edge in seen:
            raise ValueError(f"matching 中有重复有向边: {edge}")
        u, v = edge
        if u in used or v in used:
            raise ValueError(f"matching 违反一对一；节点 {u if u in used else v} 出现多次")
        used.update((u, v))
        seen.add(edge)
        edges.append(edge)
    return tuple(sorted(edges))


def normalize_plan(plan) -> Plan:
    if plan is None:
        return ()
    if isinstance(plan, (str, bytes, Mapping)):
        raise ValueError(f"plan 必须是 matching 的序列，收到 {type(plan).__name__}")
    return tuple(normalize_matching(m) for m in plan)


def enumerate_directed_matchings(
    nodes: Sequence[str],
    *,
    target: str | None = None,
    target_no_outgoing: bool = True,
) -> list[Matching]:
    """Enumerate all directed matchings (including the empty one).

    For n=4 without a target restriction this is 25; with one target that may
    not teach, 16. The base v1 pool has at most four selected nodes.
    """
    names = tuple(str(n) for n in nodes)
    if len(set(names)) != len(names):
        raise ValueError(f"nodes 有重复: {names}")
    if target is not None and target not in names:
        raise ValueError(f"target {target!r} 不在 nodes 中")
    out: set[Matching] = set()
    used = [False] * len(names)

    def rec(i: int, cur: list[DirectedEdge]) -> None:
        if i >= len(names):
            out.add(tuple(sorted(cur)))
            return
        if used[i]:
            rec(i + 1, cur)
            return
        # Leave names[i] unmatched in this round.
        rec(i + 1, cur)
        used[i] = True
        for j in range(i + 1, len(names)):
            if used[j]:
                continue
            u, v = names[i], names[j]
            used[j] = True
            # Orientation u -> v.
            if not (
                target_no_outgoing and target is not None and u == target
            ):
                cur.append((u, v))
                rec(i + 1, cur)
                cur.pop()
            # Orientation v -> u.
            if not (
                target_no_outgoing and target is not None and v == target
            ):
                cur.append((v, u))
                rec(i + 1, cur)
                cur.pop()
            used[j] = False
        used[i] = False

    rec(0, [])
    return sorted(out, key=lambda m: (len(m), m))


def is_acyclic(nodes: Sequence[str], edges: Iterable[DirectedEdge]) -> bool:
    """Kahn topological sort on the cumulative directed graph."""
    ns = tuple(str(n) for n in nodes)
    node_set = set(ns)
    adj: dict[str, list[str]] = {n: [] for n in ns}
    indeg: dict[str, int] = {n: 0 for n in ns}
    for u, v in edges:
        if u not in node_set or v not in node_set:
            return False
        adj[u].append(v)
        indeg[v] += 1
    queue = [n for n in ns if indeg[n] == 0]
    seen = 0
    while queue:
        u = queue.pop()
        seen += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    return seen == len(ns)


def all_nodes_reach_target(
    nodes: Sequence[str], edges: Iterable[DirectedEdge], target: str
) -> bool:
    """Every node has a directed path to target (target itself uses length 0)."""
    reverse: dict[str, list[str]] = {str(n): [] for n in nodes}
    for u, v in edges:
        if u not in reverse or v not in reverse:
            return False
        reverse[v].append(u)
    stack = [str(target)]
    seen = {str(target)}
    while stack:
        v = stack.pop()
        for u in reverse[v]:
            if u not in seen:
                seen.add(u)
                stack.append(u)
    return all(str(n) in seen for n in nodes)


@dataclass(frozen=True)
class StepInfo:
    rounds_done: int
    action: Matching
    knowledge: dict[str, frozenset[str]]
    target_success: bool
    all_nodes_reach_target: bool
    terminal_valid: bool
    used_edges: tuple[DirectedEdge, ...]
    execution_cost: int


@dataclass(frozen=True)
class PlanInfo:
    plan: Plan
    rounds_used: int
    knowledge: dict[str, frozenset[str]]
    target_success: bool
    all_nodes_reach_target: bool
    valid: bool
    used_edges: tuple[DirectedEdge, ...]
    execution_cost: int


class SingleTargetEnv:
    """Ideal structural environment for one fixed selection and target."""

    def __init__(
        self,
        nodes: Sequence[str],
        target: str,
        required_capabilities: Sequence[str],
        *,
        budget: int,
        rounds: int,
        native_capability: Mapping[str, str] | None = None,
        reuse_allowed: bool = True,
    ) -> None:
        self.nodes: tuple[str, ...] = tuple(str(n) for n in nodes)
        if not self.nodes:
            raise StateError("nodes 不能为空")
        if len(set(self.nodes)) != len(self.nodes):
            raise StateError(f"nodes 有重复: {self.nodes}")
        self.target = str(target)
        if self.target not in self.nodes:
            raise StateError(f"target {self.target!r} 不在 nodes 中")
        self.required_capabilities = ordered_capabilities(required_capabilities)
        self.budget = int(budget)
        self.rounds = int(rounds)
        if self.budget < 0 or self.rounds < 0:
            raise StateError("budget/rounds 不能为负")
        self.reuse_allowed = bool(reuse_allowed)

        # Native capability of each node. In the v1 base pool one node is
        # selected from each required group, so this set equals R(t).
        native = dict(native_capability or {})
        resolved: dict[str, str] = {}
        for node in self.nodes:
            if node in native:
                resolved[node] = str(native[node])
            else:
                resolved[node] = Expert.from_node_id(node).native_capability
        unknown = [c for c in resolved.values() if c not in CAPABILITIES]
        if unknown:
            raise StateError(f"未知 native capability: {unknown}")
        if set(resolved.values()) != set(self.required_capabilities):
            raise StateError(
                "原生能力集合必须等于 R(t)；"
                f"nodes native={sorted(set(resolved.values()))}, R={self.required_capabilities}"
            )
        self.native_capability = resolved

        # Validate that nodes correspond one-to-one to required groups.
        node_groups = {Expert.from_node_id(n).group for n in self.nodes}
        if node_groups != set(required_groups(self.required_capabilities)):
            raise StateError(
                f"选中节点的组 {sorted(node_groups)} 与必需组 "
                f"{required_groups(self.required_capabilities)} 不一致"
            )

        self._base_knowledge: dict[str, frozenset[str]] = {
            n: frozenset({resolved[n]}) for n in self.nodes
        }
        self.reset()

    # -- construction helpers -------------------------------------------------
    @classmethod
    def from_selection(
        cls,
        selection: Selection,
        *,
        budget: int,
        rounds: int,
        reuse_allowed: bool = True,
    ) -> "SingleTargetEnv":
        return cls(
            selection.nodes,
            selection.target,
            selection.required_capabilities,
            budget=budget,
            rounds=rounds,
            reuse_allowed=reuse_allowed,
        )

    # -- state ----------------------------------------------------------------
    def reset(self) -> "SingleTargetEnv":
        self._knowledge: dict[str, frozenset[str]] = dict(self._base_knowledge)
        self._used_edges: set[DirectedEdge] = set()
        self._executed_edges: list[Matching] = []
        self._rounds_done = 0
        self._execution_cost = 0
        return self

    def clone(self) -> "SingleTargetEnv":
        obj = object.__new__(type(self))
        obj.__dict__ = self.__dict__.copy()
        obj._knowledge = dict(self._knowledge)
        obj._used_edges = set(self._used_edges)
        obj._executed_edges = list(self._executed_edges)
        return obj

    @property
    def knowledge(self) -> dict[str, frozenset[str]]:
        return dict(self._knowledge)

    def knows(self, node: str, capability: str) -> bool:
        return capability in self._knowledge[str(node)]

    @property
    def B(self) -> int:
        """Alias used by the project's budget notation."""
        return self.budget

    @property
    def T(self) -> int:
        """Alias used by the project's rounds notation."""
        return self.rounds

    @property
    def rounds_done(self) -> int:
        return self._rounds_done

    @property
    def remaining_rounds(self) -> int:
        return self.rounds - self._rounds_done

    @property
    def used_edges(self) -> tuple[DirectedEdge, ...]:
        return tuple(sorted(self._used_edges))

    @property
    def cumulative_edges(self) -> tuple[DirectedEdge, ...]:
        return self.used_edges

    @property
    def executed_edges(self) -> tuple[Matching, ...]:
        return tuple(self._executed_edges)

    @property
    def execution_cost(self) -> int:
        return self._execution_cost

    @property
    def target_success(self) -> bool:
        return set(self.required_capabilities).issubset(self._knowledge[self.target])

    @property
    def all_nodes_reach_target(self) -> bool:
        return all_nodes_reach_target(self.nodes, self._used_edges, self.target)

    @property
    def terminal_valid(self) -> bool:
        return self.target_success and self.all_nodes_reach_target

    @property
    def target_mastery_fraction(self) -> float:
        return len(
            set(self.required_capabilities).intersection(self._knowledge[self.target])
        ) / len(self.required_capabilities)

    # -- actions --------------------------------------------------------------
    def legal_actions(self) -> list[Matching]:
        """Immediate legal matchings; final reachability is checked at termination."""
        if self._rounds_done >= self.rounds:
            return []
        actions: list[Matching] = []
        for action in enumerate_directed_matchings(self.nodes, target=self.target):
            if not self.reuse_allowed and any(e in self._used_edges for e in action):
                continue
            after = self._used_edges | set(action)
            if len(after) > self.budget:
                continue
            if not is_acyclic(self.nodes, after):
                continue
            actions.append(action)
        return actions

    def is_legal(self, action) -> bool:
        try:
            normalized = normalize_matching(action)
        except ValueError:
            return False
        return normalized in self.legal_actions()

    def _check_action(self, action) -> Matching:
        if self._rounds_done >= self.rounds:
            raise IllegalAction("已达到最大轮数 T")
        normalized = normalize_matching(action)
        if normalized not in self.legal_actions():
            raise IllegalAction(
                f"非法动作 {normalized}；检查 target 不能教、匹配、预算 B、"
                "复用策略和累计图无环约束"
            )
        return normalized

    def step(self, action) -> StepInfo:
        normalized = self._check_action(action)
        # Snapshot the round-start knowledge to make no-same-round-relay explicit.
        start_knowledge = self._knowledge
        new_knowledge = {n: set(start_knowledge[n]) for n in self.nodes}
        for u, v in normalized:
            new_knowledge[v].update(start_knowledge[u])
        self._knowledge = {n: frozenset(v) for n, v in new_knowledge.items()}
        self._used_edges.update(normalized)
        self._executed_edges.append(normalized)
        self._execution_cost += len(normalized)
        self._rounds_done += 1
        return StepInfo(
            rounds_done=self._rounds_done,
            action=normalized,
            knowledge=dict(self._knowledge),
            target_success=self.target_success,
            all_nodes_reach_target=self.all_nodes_reach_target,
            terminal_valid=self.terminal_valid,
            used_edges=self.used_edges,
            execution_cost=self._execution_cost,
        )

    def run_plan(self, plan: Plan | Sequence, *, reset: bool = True) -> PlanInfo:
        if reset:
            self.reset()
        normalized = normalize_plan(plan)
        if len(normalized) > self.rounds:
            raise StateError(f"plan 长度 {len(normalized)} 超过 T={self.rounds}")
        for action in normalized:
            if self._rounds_done >= self.rounds:
                break
            self.step(action)
        return PlanInfo(
            plan=normalized,
            rounds_used=self._rounds_done,
            knowledge=dict(self._knowledge),
            target_success=self.target_success,
            all_nodes_reach_target=self.all_nodes_reach_target,
            valid=self.terminal_valid,
            used_edges=self.used_edges,
            execution_cost=self._execution_cost,
        )

    def check_plan(self, plan: Plan | Sequence) -> tuple[bool, list[str]]:
        """Check a whole plan and return (valid, errors)."""
        errors: list[str] = []
        try:
            normalized = normalize_plan(plan)
        except ValueError as exc:
            return False, [str(exc)]
        if len(normalized) > self.rounds:
            errors.append(f"plan 长度 {len(normalized)} > T={self.rounds}")
        env = self.clone()
        env.reset()
        for i, action in enumerate(normalized):
            if i >= self.rounds:
                break
            try:
                env.step(action)
            except (IllegalAction, ValueError) as exc:
                errors.append(f"round {i + 1}: {exc}")
                break
        if not errors and not env.terminal_valid:
            if not env.target_success:
                errors.append(
                    "目标未掌握全部 R(t); knowledge="
                    + str({n: sorted(env.knowledge[n]) for n in env.nodes})
                )
            if not env.all_nodes_reach_target:
                errors.append("存在选中节点无法沿有向路径到达目标")
        return (not errors), errors


__all__ = [
    "DirectedEdge",
    "IllegalAction",
    "Matching",
    "Plan",
    "PlanInfo",
    "StateError",
    "StepInfo",
    "SingleTargetEnv",
    "all_nodes_reach_target",
    "enumerate_directed_matchings",
    "is_acyclic",
    "normalize_edge",
    "normalize_matching",
    "normalize_plan",
]
