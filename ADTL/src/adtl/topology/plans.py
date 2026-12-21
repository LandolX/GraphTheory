"""E3 静态拓扑：计划表示、约束校验、匹配枚举、可行性与静态 baseline 生成。

语义（docs/02 §2.3–§3、docs/10）：
  - 边无向；一“轮”执行边集是匹配（每节点至多一条边）；累计图 E_{≤r} 为累计不同边；
  - 边预算 B 计累计不同边；旧边复用不新增预算（`reuse_allowed=False` 时禁止复用）；
  - 连通性约束作用于固定专家集合 S = nodes（默认要求最终连通；`connectivity_required=False` 关闭）；
  - complete 基线的 unbounded 版本不受 B 限制（显式标记）。

本模块不依赖 torch；只做计划/约束数学，可被 env / 脚本 / E4 复用。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

Edge = tuple[str, str]
Matching = tuple[Edge, ...]
Plan = tuple[Matching, ...]

CAPABILITY_ORDER = ("color", "shape", "spatial", "count")
STATIC_KINDS = ("path", "star", "chain", "cycle", "random", "complete", "none")


class PlanError(ValueError):
    """计划/动作不合法；errors 为可读错误列表。"""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


# --------------------------------------------------------------------------- #
# 规范化
# --------------------------------------------------------------------------- #
def canonical_edge(u, v) -> Edge:
    if u == v:
        raise ValueError(f"自环边不允许: ({u}, {v})")
    return (u, v) if u <= v else (v, u)


def normalize_edge(edge) -> Edge:
    if not isinstance(edge, (tuple, list)) or len(edge) != 2:
        raise ValueError(f"边必须是 (u,v) 二元组，实际 {edge!r}")
    u, v = edge
    if u is None or v is None:
        raise ValueError(f"边端点不能为空: {edge!r}")
    return canonical_edge(str(u) if not isinstance(u, str) else u, str(v) if not isinstance(v, str) else v)


def normalize_matching(matching) -> Matching:
    """规范化一个 matching：无向边 (u<v 字典序)、pairs 排序；拒绝自环/重复边/节点度>1。"""
    if matching is None:
        return ()
    if isinstance(matching, (str, bytes)) or isinstance(matching, Mapping):
        raise ValueError(f"matching 应为边的序列，实际 {type(matching).__name__}")
    edges: list[Edge] = []
    seen_edges: set[Edge] = set()
    used_nodes: set[str] = set()
    for raw in matching:
        e = normalize_edge(raw)
        if e in seen_edges:
            raise ValueError(f"matching 中重复边: {e}")
        u, v = e
        if u in used_nodes or v in used_nodes:
            raise ValueError(f"matching 违反一对一：节点 {u if u in used_nodes else v} 出现在多条边")
        used_nodes.update((u, v))
        seen_edges.add(e)
        edges.append(e)
    return tuple(sorted(edges))


def normalize_plan(plan) -> Plan:
    if plan is None:
        return ()
    if isinstance(plan, (str, bytes, Mapping)):
        raise ValueError(f"plan 应为 matching 的序列，实际 {type(plan).__name__}")
    return tuple(normalize_matching(m) for m in plan)


def plan_to_lists(plan: Plan | Sequence) -> list[list[list[str]]]:
    return [[list(e) for e in m] for m in normalize_plan(plan)]


# --------------------------------------------------------------------------- #
# 图工具
# --------------------------------------------------------------------------- #
def cumulative_edges(plan: Plan | Sequence) -> list[Edge]:
    """累计不同边（按首次出现顺序；无向规范化）。"""
    out: list[Edge] = []
    seen: set[Edge] = set()
    for m in normalize_plan(plan):
        for e in m:
            if e not in seen:
                seen.add(e)
                out.append(e)
    return out


def edge_set(edges: Iterable) -> set[Edge]:
    return {normalize_edge(e) for e in edges}


def _union_find_components(nodes: Sequence[str], edges: Iterable[Edge]) -> list[list[str]]:
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for u, v in edges:
        if u in parent and v in parent:
            union(u, v)
    groups: dict[str, list[str]] = {}
    for n in nodes:
        groups.setdefault(find(n), []).append(n)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def components(nodes: Sequence[str], edges: Iterable[Edge]) -> list[list[str]]:
    return _union_find_components(list(nodes), list(edges))


def is_connected(edges: Iterable, nodes: Sequence[str]) -> bool:
    ns = list(nodes)
    if len(ns) <= 1:
        return True
    return len(_union_find_components(ns, list(edge_set(edges)))) == 1


def degree_map(nodes: Sequence[str], edges: Iterable[Edge]) -> dict[str, int]:
    deg = {n: 0 for n in nodes}
    for u, v in edge_set(edges):
        if u in deg:
            deg[u] += 1
        if v in deg:
            deg[v] += 1
    return deg


def can_complete_connectivity(
    nodes: Sequence[str],
    current_edges: Iterable[Edge],
    budget: int | None,
    remaining_rounds: int,
) -> bool:
    """在剩余轮次/预算内能否使 nodes 最终连通（硬可行性，不考虑复用禁用对“新边”的限制——
    因为新边总是可选择；禁用复用只禁止已执行过的旧边，不影响用全新边连接分量）。

    条件：当前分量数 k；需要 k-1 条新边；每轮匹配最多把分量数减半，故需 k ≤ 2^remaining_rounds。
    """
    if remaining_rounds < 0:
        return False
    k = len(_union_find_components(list(nodes), list(edge_set(current_edges))))
    if k <= 1:
        return True
    if (1 << int(remaining_rounds)) < k:
        return False
    if budget is not None:
        used = len(edge_set(current_edges))
        if int(budget) - used < k - 1:
            return False
    return True


# --------------------------------------------------------------------------- #
# 枚举 + 校验
# --------------------------------------------------------------------------- #
def enumerate_matchings(nodes: Sequence[str]) -> list[Matching]:
    """枚举 nodes 上所有匹配（含空 matching）。节点数 n 的匹配数为电话数：n=4→10, n=8→764, n=12→140152。"""
    ns = [str(n) for n in nodes]
    if len(set(ns)) != len(ns):
        raise ValueError(f"nodes 含重复节点: {ns}")

    def rec(rest: tuple[str, ...]) -> list[Matching]:
        if not rest:
            return [()]
        first = rest[0]
        tail = rest[1:]
        out: list[Matching] = list(rec(tail))  # first 未被匹配
        for i, other in enumerate(tail):
            e = canonical_edge(first, other)
            rem = tail[:i] + tail[i + 1 :]
            for m in rec(rem):
                out.append(tuple(sorted((e,) + m)))
        return out

    result = rec(tuple(ns))
    return sorted(result, key=lambda m: (len(m), m))


def validate_matching(matching, nodes: Sequence[str]) -> list[str]:
    """只检查单轮匹配约束（含节点存在性）；返回 errors。"""
    errors: list[str] = []
    try:
        m = normalize_matching(matching)
    except ValueError as exc:
        return [f"matching 不合法: {exc}"]
    node_set = set(str(n) for n in nodes)
    for e in m:
        for x in e:
            if x not in node_set:
                errors.append(f"边 {e} 含未知节点 {x!r}（nodes={nodes}）")
    return errors


def validate_matching_action(
    matching,
    nodes: Sequence[str],
    current_edges: Iterable,
    budget: int | None,
    round_index: int,
    rounds: int,
    *,
    connectivity_required: bool = True,
    reuse_allowed: bool = True,
) -> list[str]:
    """校验“当前轮（0-based round_index）执行 matching”是否合法（含预算/复用/终局连通可行性硬掩码）。"""
    errors = validate_matching(matching, nodes)
    if errors:
        return errors
    if round_index < 0:
        return [f"round_index 必须 ≥0，实际 {round_index}"]
    if round_index >= rounds:
        return [f"round_index={round_index} 不在 [0,{rounds}) 内"]
    m = normalize_matching(matching)
    current = edge_set(current_edges)
    if not reuse_allowed:
        reused = [e for e in m if e in current]
        if reused:
            errors.append(f"reuse=forbid：本轮复用已执行旧边 {reused}")
    after = current | set(m)
    if budget is not None and len(after) > int(budget):
        errors.append(f"预算超限：累计不同边 {len(after)} > B={budget}")
    remaining_rounds = int(rounds) - (int(round_index) + 1)
    if connectivity_required and not can_complete_connectivity(nodes, after, budget, remaining_rounds):
        comps = components(nodes, after)
        errors.append(
            f"终局连通不可完成：当前分量 {comps}（k={len(comps)}），剩余轮次 {remaining_rounds}，"
            f"累计不同边 {len(after)}，B={budget}（需要 k-1 条新边且 k≤2^剩余轮次）"
        )
    return errors


def legal_matchings(
    nodes: Sequence[str],
    current_edges: Iterable,
    round_index: int,
    rounds: int,
    budget: int | None = None,
    *,
    connectivity_required: bool = True,
    reuse_allowed: bool = True,
) -> list[Matching]:
    """当前轮所有合法 matching（硬掩码；含空 matching 若可行）。"""
    legal: list[Matching] = []
    for m in enumerate_matchings(nodes):
        if not validate_matching_action(
            m,
            nodes,
            current_edges,
            budget,
            round_index,
            rounds,
            connectivity_required=connectivity_required,
            reuse_allowed=reuse_allowed,
        ):
            legal.append(m)
    return legal


def validate_plan(
    plan: Plan | Sequence,
    nodes: Sequence[str],
    budget: int | None = None,
    rounds: int | None = None,
    *,
    require_connected: bool = True,
    reuse_allowed: bool = True,
    require_exact_rounds: bool = False,
) -> list[str]:
    """校验完整 plan；返回 errors 列表（空列表=合法）。

    - 每轮 matching；累计不同边 ≤ B；允许/禁止旧边复用；最终 nodes 连通（require_connected）。
    - rounds 给定时：len(plan) > rounds 报错；len(plan) < rounds 视为后面补空 matching（除 require_exact_rounds）。
    """
    errors: list[str] = []
    try:
        norm = normalize_plan(plan)
    except ValueError as exc:
        return [f"plan 不合法: {exc}"]
    if rounds is not None:
        if len(norm) > int(rounds):
            errors.append(f"plan 轮数 {len(norm)} > rounds={rounds}")
        elif require_exact_rounds and len(norm) != int(rounds):
            errors.append(f"plan 轮数 {len(norm)} != rounds={rounds}（require_exact_rounds=True）")
    node_set = set(str(n) for n in nodes)
    current: set[Edge] = set()
    for r, m in enumerate(norm):
        for e in m:
            for x in e:
                if x not in node_set:
                    errors.append(f"round {r}: 边 {e} 含未知节点 {x!r}")
        if not reuse_allowed:
            reused = [e for e in m if e in current]
            if reused:
                errors.append(f"round {r}: reuse=forbid 但复用旧边 {reused}")
        new_after = current | set(m)
        if budget is not None and len(new_after) > int(budget):
            errors.append(
                f"round {r}: 预算超限，累计不同边 {len(new_after)} > B={budget}（新增 {sorted(set(m) - current)}）"
            )
        current = new_after
    if require_connected and not is_connected(current, nodes):
        comps = components(nodes, current)
        errors.append(f"最终图不连通：components={comps}（nodes={list(nodes)}，累计不同边 {sorted(current)}）")
    return errors


def raise_for_plan(plan: Plan | Sequence, *args, **kwargs) -> None:
    errors = validate_plan(plan, *args, **kwargs)
    if errors:
        raise PlanError(errors)


def plan_summary(plan: Plan | Sequence, nodes: Sequence[str], budget: int | None = None) -> dict:
    norm = normalize_plan(plan)
    cum = cumulative_edges(norm)
    return {
        "n_rounds": len(norm),
        "n_executed_edges": int(sum(len(m) for m in norm)),
        "n_distinct_edges": len(cum),
        "distinct_edges": [list(e) for e in cum],
        "connected": is_connected(cum, nodes),
        "components": components(nodes, cum),
        "edges_per_round": [len(m) for m in norm],
        "budget": budget,
    }


# --------------------------------------------------------------------------- #
# 静态 baseline 生成
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StaticPlanResult:
    kind: str
    plan: Plan | None
    feasible: bool
    errors: tuple[str, ...] = ()
    unbounded: bool = False
    notes: tuple[str, ...] = ()
    target_edge_count: int = 0
    n_distinct_edges: int = 0

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "feasible": self.feasible,
            "unbounded": self.unbounded,
            "target_edge_count": self.target_edge_count,
            "n_distinct_edges": self.n_distinct_edges,
            "plan": plan_to_lists(self.plan) if self.plan is not None else None,
            "errors": list(self.errors),
            "notes": list(self.notes),
        }


def schedule_edges(edges: Sequence[Edge], rounds: int) -> tuple[Plan, list[Edge]]:
    """贪心 edge-coloring：把无向边集排进 ≤ rounds 个 matching；返回 (plan, 未能排入的边)。"""
    remaining = sorted(edge_set(edges))
    plan: list[Matching] = []
    for _ in range(max(int(rounds), 0)):
        used: set[str] = set()
        this: list[Edge] = []
        for e in remaining:
            u, v = e
            if u not in used and v not in used:
                this.append(e)
                used.update((u, v))
        if not this:
            break
        plan.append(tuple(sorted(this)))
        picked = set(this)
        remaining = [e for e in remaining if e not in picked]
    while len(plan) < int(rounds):
        plan.append(())
    return tuple(plan), remaining


def _order_for(kind: str, nodes: Sequence[str], order: Sequence[str] | None, native_capabilities: Mapping[str, str] | None) -> list[str]:
    ns = [str(n) for n in nodes]
    if order is not None:
        order = [str(n) for n in order]
        if sorted(order) != sorted(ns):
            raise ValueError(f"order 必须恰好包含 nodes（顺序可不同）：nodes={ns}, order={order}")
        return order
    if kind == "chain" and native_capabilities:
        idx = {c: i for i, c in enumerate(CAPABILITY_ORDER)}
        return sorted(ns, key=lambda n: (idx.get(native_capabilities.get(n, ""), 99), ns.index(n)))
    return ns


def static_plan(
    kind: str,
    nodes: Sequence[str],
    budget: int | None = None,
    rounds: int = 0,
    *,
    seed: int = 0,
    order: Sequence[str] | None = None,
    hub: str | None = None,
    native_capabilities: Mapping[str, str] | None = None,
    connectivity_required: bool = True,
    reuse_allowed: bool = True,
) -> StaticPlanResult:
    """生成静态拓扑 baseline 的合法 plan；不可行返回 feasible=False + errors（不伪造）。"""
    kind = str(kind).lower()
    if kind not in STATIC_KINDS:
        raise ValueError(f"未知静态拓扑 {kind!r}；可选 {STATIC_KINDS}")
    ns = [str(n) for n in nodes]
    if len(set(ns)) != len(ns):
        raise ValueError(f"nodes 含重复节点: {ns}")
    rounds = int(rounds)
    notes: list[str] = []
    unbounded = False

    if kind == "none":
        # No-distillation 下界：T 轮空 matching；不要求连通、不消耗边预算、不训练
        plan = tuple(() for _ in range(rounds))
        errors = validate_plan(
            plan, ns, budget, rounds,
            require_connected=False, reuse_allowed=reuse_allowed,
        )
        notes.append("none：空 plan（T 轮空匹配）；不要求连通、不消耗边预算；不训练任何专家（No distillation 下界）")
        return StaticPlanResult(
            kind=kind, plan=plan if not errors else None, feasible=not errors,
            errors=tuple(errors), notes=tuple(notes), target_edge_count=0, n_distinct_edges=0,
        )

    if kind == "random":
        rng = random.Random(int(seed))
        current: set[Edge] = set()
        plan: list[Matching] = []
        for r in range(rounds):
            legal = legal_matchings(
                ns, current, r, rounds, budget,
                connectivity_required=connectivity_required,
                reuse_allowed=reuse_allowed,
            )
            if not legal:
                return StaticPlanResult(
                    kind=kind, plan=None, feasible=False,
                    errors=(f"random: 第 {r} 轮无合法动作（B={budget}, T={rounds}, connectivity={connectivity_required}, reuse={reuse_allowed}）",),
                    notes=tuple(notes), target_edge_count=0,
                )
            with_new = [m for m in legal if any(e not in current for e in m)]
            if with_new:
                chosen = rng.choice(with_new)
            else:
                nonempty = [m for m in legal if m]
                chosen = rng.choice(nonempty) if nonempty else ()
            plan.append(chosen)
            current |= set(chosen)
        norm = tuple(plan)
        errors = validate_plan(
            norm, ns, budget, rounds,
            require_connected=connectivity_required,
            reuse_allowed=reuse_allowed,
        )
        cum = cumulative_edges(norm)
        return StaticPlanResult(
            kind=kind, plan=norm if not errors else None, feasible=not errors,
            errors=tuple(errors), notes=tuple(notes),
            target_edge_count=len(cum), n_distinct_edges=len(cum),
        )

    # 结构化边集
    if kind == "complete":
        unbounded = True
        targets: list[Edge] = []
        for i in range(len(ns)):
            for j in range(i + 1, len(ns)):
                targets.append(canonical_edge(ns[i], ns[j]))
        notes.append("complete/unbounded：忽略边预算 B，作为 upper-bound 参考，不与同 B 结果直接比较")
    else:
        seq = _order_for(kind, ns, order, native_capabilities)
        if kind == "star":
            h = str(hub) if hub is not None else seq[0]
            if h not in ns:
                raise ValueError(f"star hub={h!r} 不在 nodes={ns}")
            targets = [canonical_edge(h, n) for n in ns if n != h]
        elif kind == "cycle":
            if len(seq) <= 1:
                targets = []
            elif len(seq) == 2:
                targets = [canonical_edge(seq[0], seq[1])]
            else:
                targets = [canonical_edge(seq[i], seq[(i + 1) % len(seq)]) for i in range(len(seq))]
                targets = list(dict.fromkeys(targets))
        else:  # path / chain
            targets = [canonical_edge(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]

    plan, unscheduled = schedule_edges(targets, rounds)
    errors: list[str] = []
    if unscheduled:
        errors.append(
            f"{kind}: 贪心 edge-coloring 在 {rounds} 轮内无法排入 {len(targets)} 条边；"
            f"未排入 {len(unscheduled)} 条 {sorted(unscheduled)[:6]}（需要更多轮次或更小拓扑）"
        )
    if not errors:
        effective_budget = None if kind == "complete" else budget
        errors = validate_plan(
            plan, ns, effective_budget, rounds,
            require_connected=connectivity_required,
            reuse_allowed=reuse_allowed,
        )
        if kind == "complete" and budget is not None:
            notes.append(f"configured B={budget} 被忽略（complete/unbounded）")
    cum = cumulative_edges(plan) if not errors else []
    return StaticPlanResult(
        kind=kind, plan=plan if not errors else None, feasible=not errors,
        errors=tuple(errors), unbounded=unbounded, notes=tuple(notes),
        target_edge_count=len(edge_set(targets)), n_distinct_edges=len(cum),
    )


def baseline_feasibility(
    nodes: Sequence[str],
    budget: int | None,
    rounds: int,
    *,
    seed: int = 0,
    connectivity_required: bool = True,
    reuse_allowed: bool = True,
    native_capabilities: Mapping[str, str] | None = None,
    hub: str | None = None,
    order: Sequence[str] | None = None,
) -> dict[str, dict]:
    """返回六种静态 baseline 的可行性/plan 摘要（不执行训练）。"""
    out: dict[str, dict] = {}
    for kind in STATIC_KINDS:
        out[kind] = static_plan(
            kind, nodes, budget, rounds,
            seed=seed, order=order, hub=hub, native_capabilities=native_capabilities,
            connectivity_required=connectivity_required, reuse_allowed=reuse_allowed,
        ).to_dict()
    return out


# --------------------------------------------------------------------------- #
# plan-file 解析（E4 → E3）
# --------------------------------------------------------------------------- #
def _extract_node_ids(nodes_field) -> list[str]:
    out: list[str] = []
    for item in nodes_field:
        if isinstance(item, Mapping):
            nid = item.get("id", item.get("node"))
            if nid is None:
                raise ValueError(f"plan nodes 元素缺少 id/node: {item!r}")
            out.append(str(nid))
        else:
            out.append(str(item))
    return out


def plan_from_payload(payload, default_nodes: Sequence[str] | None = None) -> tuple[list[str], Plan]:
    """解析 plan JSON（E4 导出格式）。

    支持：
      {"nodes": ["A",...], "rounds": [[["A","B"],...], ...]}
      {"nodes": [...], "plan": [[...], ...]}
      或直接 [[["A","B"],...], ...]（需 default_nodes 供索引映射）。
    端点可为节点 id 字符串；或整数下标（映射到 nodes 列表）。nodes 字段若给出则以其为列表；
    未给出时用 default_nodes。返回 (nodes_used, normalized plan)。
    """
    if isinstance(payload, Mapping):
        nodes_field = payload.get("nodes", payload.get("node_ids"))
        plan_field = payload.get("rounds", payload.get("plan", payload.get("matchings")))
        if plan_field is None:
            raise ValueError("plan 文件缺少 rounds/plan/matchings 字段")
        if nodes_field is not None:
            nodes_used = _extract_node_ids(nodes_field)
        elif default_nodes is not None:
            nodes_used = [str(n) for n in default_nodes]
        else:
            raise ValueError("plan 文件没有 nodes 字段，且调用方未提供 default_nodes")
    else:
        plan_field = payload
        if default_nodes is None:
            raise ValueError("直接 plan 列表需要 default_nodes 才能解析整数节点下标")
        nodes_used = [str(n) for n in default_nodes]

    if not isinstance(plan_field, (list, tuple)):
        raise ValueError(f"plan 应为 list，实际 {type(plan_field).__name__}")
    rounds_raw: list[list[Edge]] = []
    for r, m in enumerate(plan_field):
        if not isinstance(m, (list, tuple)):
            raise ValueError(f"round {r}: matching 应为 list，实际 {type(m).__name__}")
        edges: list[Edge] = []
        for raw in m:
            if isinstance(raw, (list, tuple)) and len(raw) == 2:
                u, v = raw
            elif isinstance(raw, Mapping) and "u" in raw and "v" in raw:
                u, v = raw["u"], raw["v"]
            else:
                raise ValueError(f"round {r}: 边格式应为 [u,v]，实际 {raw!r}")
            if isinstance(u, int) and not isinstance(u, bool):
                if u < 0 or u >= len(nodes_used):
                    raise ValueError(f"round {r}: 节点下标 {u} 越界（nodes 长度 {len(nodes_used)}）")
                u = nodes_used[u]
            if isinstance(v, int) and not isinstance(v, bool):
                if v < 0 or v >= len(nodes_used):
                    raise ValueError(f"round {r}: 节点下标 {v} 越界（nodes 长度 {len(nodes_used)}）")
                v = nodes_used[v]
            if not isinstance(u, str) or not isinstance(v, str):
                raise ValueError(f"round {r}: 边端点应为字符串或整数下标，实际 {raw!r}")
            edges.append(canonical_edge(u, v))
        rounds_raw.append(edges)
    return nodes_used, normalize_plan(rounds_raw)
