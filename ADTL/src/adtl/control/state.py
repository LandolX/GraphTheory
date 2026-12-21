"""E4 控制器状态快照与图特征构造（纯 torch，无 torch_geometric 依赖）。

设计目标：
- 对 E3 `TopologyEnv`（task-10 契约）与本地 toy env 使用同一套快照/特征/动作接口；
- 控制器只从 `env.state()`（或 `env.snapshot()`）读状态，从 `env.legal_actions()` 读动作掩码；
  动作本身是"匹配 tuple"（undirected pairs），与 E3 `plans.Matching` 的 tuple 等价形式对齐。

快照约定（`env.state()` 返回 dict；容忍常见别名）：
  nodes: list[str]                    节点 id（顺序固定，动作里的 pair 用 node id）
  capabilities: list[str]             能力名（默认 adtl.labels.CAPABILITIES = color/shape/spatial/count）
  cap_accuracy: {node: {cap: float}}  或 {cap: {node: float}}（任意一方向；本模块归一为 node->cap）
  known: {node: [cap, ...]}           可选；缺省由 cap_accuracy >= known_threshold 推导
  native_capability: {node: cap}      可选；缺省由节点名/对角准确率猜（toy 显式给）
  scale: {node: float}                初始化/当前参数量（相对值即可）
  degree: {node: int}                 累计不同边度数；缺省由 edges 推
  recent_involved: {node: bool}       上一轮是否参与匹配（"近期学生/被涉及"）
  ever_involved: {node: bool}
  edges: [(u, v, last_used_round, used_count?)] 或 {(u,v): {...}} 或 [(u,v)]  累计不同边
  required: [cap, ...]                本 episode 的 R(t)
  budget: int; budget_remaining: int; round: int（已执行轮数，0-based）; rounds: int

特征向量（固定顺序，GNN / MLP 共用，保证对照公平）：
  node:   [acc(c)*n_caps, known(c), native(c), scale_norm, degree_norm, recent, ever]
  global: [required one-hot, round/rounds, remaining_rounds/rounds, budget_remaining/budget,
           distinct/budget, N/12, best_acc(c)*n_caps, mean_best_over_required, coverage]
  pair:   [exists, last_used_round/rounds, used_count/rounds, same_native, |log_scale diff|,
           known_jaccard, gap_u_to_v(c)*n_caps, gap_v_to_u(c)*n_caps]
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import torch

from ..labels import CAPABILITIES

PAIR_INDEX: dict[tuple[str, str], int] = {}


def edge_key(u: Any, v: Any) -> tuple[str, str]:
    """无向边规范键：按字符串排序。"""
    su, sv = str(u), str(v)
    return (su, sv) if su <= sv else (sv, su)


def normalize_action(action: Any) -> tuple[tuple[str, str], ...]:
    """把 matching 归一为 ((u,v), ...)（pairs 内部排序、pairs 之间排序）。

    兼容输入：tuple/list of pairs；带 `.edges` 属性的对象（E3 plans.Matching）；
    空匹配返回 ()。
    """
    if action is None:
        return ()
    edges = getattr(action, "edges", action)
    if isinstance(edges, Mapping):
        edges = list(edges.keys())
    pairs = [edge_key(e[0], e[1]) for e in edges]
    pairs = sorted(set(pairs))
    return tuple(pairs)


@dataclass
class StateSnapshot:
    nodes: list[str]
    capabilities: list[str]
    cap_accuracy: dict[str, dict[str, float]]
    native_capability: dict[str, str]
    scale: dict[str, float]
    degree: dict[str, int]
    recent_involved: dict[str, bool]
    ever_involved: dict[str, bool]
    edges: dict[tuple[str, str], dict[str, float]]
    required: list[str]
    budget: int
    budget_remaining: int
    round: int
    rounds: int
    known: dict[str, list[str]] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- 便于测试/调试 ----
    def acc(self, node: str, cap: str) -> float:
        return float(self.cap_accuracy.get(node, {}).get(cap, 0.0))

    def best_accuracy(self, cap: str) -> float:
        return max((self.acc(n, cap) for n in self.nodes), default=0.0)

    def coverage(self, threshold: float = 0.6) -> float:
        if not self.required:
            return 0.0
        return sum(1 for c in self.required if self.best_accuracy(c) >= threshold) / len(self.required)


# --------------------------------------------------------------------------- #
# 快照构造（从 env）
# --------------------------------------------------------------------------- #
def _call_state(env: Any) -> Any:
    for name in ("state", "snapshot", "get_state", "observe"):
        fn = getattr(env, name, None)
        if callable(fn):
            try:
                return fn()
            except TypeError:
                continue
    return None


def _normalize_accuracy(raw: Any, nodes: Sequence[str], caps: Sequence[str]) -> dict[str, dict[str, float]]:
    """把 {node:{cap:acc}} 或 {cap:{node:acc}} 归一为 node->cap->float。"""
    out: dict[str, dict[str, float]] = {n: {c: 0.0 for c in caps} for n in nodes}
    if not isinstance(raw, Mapping) or not raw:
        return out
    node_first = any(isinstance(v, Mapping) and all(c in v for c in caps) for v in raw.values())
    if node_first:
        for n in nodes:
            row = raw.get(n)
            if isinstance(row, Mapping):
                for c in caps:
                    try:
                        out[n][c] = float(row.get(c, 0.0))
                    except (TypeError, ValueError):
                        out[n][c] = 0.0
    else:
        for c in caps:
            row = raw.get(c)
            if isinstance(row, Mapping):
                for n in nodes:
                    try:
                        out[n][c] = float(row.get(n, 0.0))
                    except (TypeError, ValueError):
                        out[n][c] = 0.0
    return out


def _normalize_edges(raw: Any, nodes: Sequence[str]) -> dict[tuple[str, str], dict[str, float]]:
    edges: dict[tuple[str, str], dict[str, float]] = {}
    node_set = set(nodes)
    if raw is None:
        return edges
    items: Iterable = []
    if isinstance(raw, Mapping):
        items = raw.items()
    else:
        items = [(e, None) for e in raw]
    for item, value in items:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            u, v = str(item[0]), str(item[1])
            last = value
            used = None
            if isinstance(value, Mapping):
                last = value.get("last_used_round", value.get("last_round", 0))
                used = value.get("used_count", value.get("count"))
            elif isinstance(item, (tuple, list)):
                if len(item) >= 3:
                    last = item[2]
                if len(item) >= 4:
                    used = item[3]
        elif isinstance(item, Mapping):
            u, v = str(item.get("u")), str(item.get("v"))
            last = item.get("last_used_round", item.get("last_round", 0))
            used = item.get("used_count", item.get("count"))
        else:
            continue
        if u not in node_set or v not in node_set or u == v:
            continue
        edges[edge_key(u, v)] = {
            "last_used_round": float(last or 0),
            "used_count": float(used if used is not None else 1),
        }
    return edges


def _infer_native(nodes: Sequence[str], caps: Sequence[str], acc: Mapping[str, Mapping[str, float]]) -> dict[str, str]:
    """尽力推断 native capability（E3 env 若提供 native 元数据会覆盖这里）。"""
    out: dict[str, str] = {}
    for n in nodes:
        low = str(n).lower()
        found = next((c for c in caps if c in low), None)
        if found is None:
            # 取初始/当前最高准确率能力（近似；E3 应显式给 native_capability）
            found = max(caps, key=lambda c: acc.get(n, {}).get(c, 0.0))
        out[n] = found
    return out


def snapshot_from_dict(data: Mapping[str, Any], *, env: Any = None, last_info: Mapping[str, Any] | None = None) -> StateSnapshot:
    env = env
    last_info = last_info or {}
    nodes = list(data.get("nodes") or getattr(env, "nodes", None) or getattr(env, "node_ids", None) or [])
    if not nodes:
        raise ValueError("无法确定 nodes：env.state() 与 env.nodes 都没有给出节点列表")
    nodes = [str(n) for n in nodes]
    caps = list(data.get("capabilities") or getattr(env, "capabilities", None) or CAPABILITIES)
    raw_acc = data.get("cap_accuracy", data.get("capability_accuracy"))
    if raw_acc is None:
        raw_acc = data.get("accuracies")
    if raw_acc is None:
        raw_acc = last_info.get("node_capability_accuracy", last_info.get("capability_accuracy"))
    acc = _normalize_accuracy(raw_acc, nodes, caps)

    raw_edges = data.get("edges")
    if raw_edges is None:
        raw_edges = data.get("distinct_edges")
    if raw_edges is None:
        raw_edges = getattr(env, "used_edges", None) or last_info.get("distinct_edges")
    edges = _normalize_edges(raw_edges, nodes)

    known = data.get("known") or data.get("known_capabilities")
    threshold = 0.6
    if not known:
        raw_thr = data.get("known_threshold", getattr(env, "known_threshold", 0.6))
        if isinstance(raw_thr, Mapping):
            raw_thr = raw_thr.get("default", 0.6)
        try:
            threshold = float(raw_thr)
        except (TypeError, ValueError):
            threshold = 0.6
        known = {n: [c for c in caps if acc[n][c] >= threshold] for n in nodes}
    else:
        known = {n: list(known.get(n, [])) for n in nodes}

    native = data.get("native_capability") or data.get("native_capabilities")
    if not native:
        native = getattr(env, "native_capability", None) or getattr(env, "native_capabilities", None)
    if not native:
        native = _infer_native(nodes, caps, acc)
    native = {n: str(native.get(n, _infer_native([n], caps, acc)[n])) for n in nodes}

    scale = data.get("scale") or data.get("scales") or data.get("node_scale") or getattr(env, "node_scale", None) or getattr(env, "scales", None) or {}
    scale = {n: float(scale.get(n, 0.0)) for n in nodes}

    degree_raw = data.get("degree") or data.get("degrees")
    if not degree_raw:
        deg = {n: 0 for n in nodes}
        for (u, v) in edges:
            deg[u] += 1
            deg[v] += 1
        degree_raw = deg
    degree = {n: int(degree_raw.get(n, 0)) for n in nodes}

    recent_raw = data.get("recent_involved") or data.get("recent_student") or data.get("involved") or {}
    ever_raw = data.get("ever_involved") or data.get("involved") or recent_raw
    recent_involved = {n: bool(recent_raw.get(n, False)) for n in nodes}
    ever_involved = {n: bool(ever_raw.get(n, recent_involved[n])) for n in nodes}

    required = data.get("required") or data.get("required_capabilities") or last_info.get("required_capabilities") or getattr(env, "required_capabilities", None) or list(caps)
    required = [str(c) for c in required]
    budget = data.get("budget", getattr(env, "budget", None))
    if budget is None:
        budget = max(1, len(edges))
    budget = int(budget)
    budget_remaining = data.get("budget_remaining")
    if budget_remaining is None:
        budget_remaining = budget - len(edges)
    rnd = data.get("round")
    if rnd is None:
        rnd = getattr(env, "round", getattr(env, "current_round", 0))
    rounds = data.get("rounds", getattr(env, "rounds", None))
    if rounds is None:
        rounds = getattr(env, "T", None)
    if rounds is None:
        rounds = max(int(rnd) + 1, 1)
    return StateSnapshot(
        nodes=nodes,
        capabilities=caps,
        cap_accuracy=acc,
        native_capability=native,
        scale=scale,
        degree=degree,
        recent_involved=recent_involved,
        ever_involved=ever_involved,
        edges=edges,
        known=known,
        required=required,
        budget=budget,
        budget_remaining=int(budget_remaining),
        round=int(rnd),
        rounds=int(rounds),
        extra={"source": "env.state" if data else "fallback", "env": type(env).__name__ if env is not None else None},
    )


def snapshot_from_env(env: Any, last_info: Mapping[str, Any] | None = None) -> StateSnapshot:
    raw = _call_state(env)
    if isinstance(raw, StateSnapshot):
        return raw
    if isinstance(raw, Mapping):
        return snapshot_from_dict(raw, env=env, last_info=last_info)
    # 无 state()：从 env 属性 + last_info 尽力构造（适配未知 env；E3 建议实现 state()）
    data: dict[str, Any] = {}
    for key in ("nodes", "capabilities", "required_capabilities", "budget", "rounds", "round", "capability_accuracy", "used_edges", "degree", "scale"):
        val = getattr(env, key, None)
        if val is not None and not callable(val):
            data[key] = val
    if "nodes" not in data and getattr(env, "node_ids", None) is not None:
        data["nodes"] = env.node_ids
    if "cap_accuracy" not in data and last_info.get("capability_accuracy") is not None:
        data["cap_accuracy"] = last_info["capability_accuracy"]
    if "cap_accuracy" not in data and data.get("capability_accuracy") is not None:
        data["cap_accuracy"] = data.pop("capability_accuracy")
    return snapshot_from_dict(data, env=env, last_info=last_info)


# --------------------------------------------------------------------------- #
# 特征
# --------------------------------------------------------------------------- #
def feature_dims(n_caps: int = 4) -> dict[str, int]:
    return {
        "node": 3 * n_caps + 4,   # acc, known, native, scale, degree, recent, ever
        "global": 2 * n_caps + 7,  # required, round, remaining, budget_rem, distinct_ratio, N, best acc, mean best req, coverage
        "pair": 6 + 2 * n_caps,
    }


def build_features(snap: StateSnapshot, *, known_threshold: float = 0.6) -> dict[str, Any]:
    """构造 node/global/pair 特征张量与 pair 索引。全部 float32 CPU 张量。"""
    nodes = list(snap.nodes)
    caps = list(snap.capabilities)
    n, nc = len(nodes), len(caps)
    idx = {name: i for i, name in enumerate(nodes)}
    cap_idx = {c: i for i, c in enumerate(caps)}
    known_threshold = float(known_threshold)

    # ---- node ----
    node_feats = torch.zeros(n, feature_dims(nc)["node"], dtype=torch.float32)
    max_scale = max([float(snap.scale.get(x, 0.0)) for x in nodes] + [1.0])
    for i, name in enumerate(nodes):
        k = 0
        for c in caps:
            node_feats[i, k] = snap.acc(name, c)
            k += 1
        for c in caps:
            node_feats[i, k] = 1.0 if c in snap.known.get(name, []) else 0.0
            k += 1
        for c in caps:
            node_feats[i, k] = 1.0 if snap.native_capability.get(name) == c else 0.0
            k += 1
        node_feats[i, k] = float(torch.log1p(torch.tensor(max(float(snap.scale.get(name, 0.0)), 0.0)))) / float(torch.log1p(torch.tensor(max_scale)))
        node_feats[i, k + 1] = float(snap.degree.get(name, 0)) / max(1, n - 1)
        node_feats[i, k + 2] = 1.0 if snap.recent_involved.get(name, False) else 0.0
        node_feats[i, k + 3] = 1.0 if snap.ever_involved.get(name, False) else 0.0

    # ---- global ----
    g = torch.zeros(feature_dims(nc)["global"], dtype=torch.float32)
    k = 0
    for c in caps:
        g[k] = 1.0 if c in snap.required else 0.0
        k += 1
    rounds = max(1, int(snap.rounds))
    g[k] = float(snap.round) / rounds
    g[k + 1] = float(max(0, rounds - snap.round)) / rounds
    g[k + 2] = float(snap.budget_remaining) / max(1, snap.budget)
    g[k + 3] = float(len(snap.edges)) / max(1, snap.budget)
    g[k + 4] = float(n) / 12.0
    k += 5
    best = [snap.best_accuracy(c) for c in caps]
    for j, c in enumerate(caps):
        g[k + j] = best[j]
    k += nc
    req_idx = [cap_idx[c] for c in snap.required if c in cap_idx]
    g[k] = sum(best[j] for j in req_idx) / max(1, len(req_idx))
    g[k + 1] = sum(1.0 for j in req_idx if best[j] >= known_threshold) / max(1, len(req_idx))

    # ---- pairs（所有 i<j；特征对顺序对称）----
    pairs: list[tuple[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((nodes[i], nodes[j]))
    pair_feats = torch.zeros(len(pairs), feature_dims(nc)["pair"], dtype=torch.float32)
    pair_index: dict[tuple[str, str], int] = {}
    for p, (u, v) in enumerate(pairs):
        key = edge_key(u, v)
        pair_index[key] = p
        info = snap.edges.get(key, {})
        exists = 1.0 if key in snap.edges else 0.0
        last = float(info.get("last_used_round", 0)) / max(1, int(snap.rounds))
        used = float(info.get("used_count", 0)) / max(1, int(snap.rounds))
        same_native = 1.0 if snap.native_capability.get(u) == snap.native_capability.get(v) else 0.0
        lu = float(torch.log1p(torch.tensor(max(float(snap.scale.get(u, 0.0)), 0.0))).item())
        lv = float(torch.log1p(torch.tensor(max(float(snap.scale.get(v, 0.0)), 0.0))).item())
        scale_diff = abs(lu - lv)
        ku, kv = set(snap.known.get(u, [])), set(snap.known.get(v, []))
        jac = len(ku & kv) / max(1, len(ku | kv))
        vals = [exists, last, used, same_native, scale_diff, jac]
        for c in caps:
            vals.append(max(0.0, snap.acc(u, c) - snap.acc(v, c)))
        for c in caps:
            vals.append(max(0.0, snap.acc(v, c) - snap.acc(u, c)))
        pair_feats[p] = torch.tensor(vals, dtype=torch.float32)

    # ---- 当前图（累计边）的 edge_index / edge_attr（用于 GNN 消息传递；双向）----
    src: list[int] = []
    dst: list[int] = []
    eattr: list[int] = []
    for key in snap.edges:
        if key not in pair_index:
            continue
        u, v = key
        iu, iv = idx[u], idx[v]
        src += [iu, iv]
        dst += [iv, iu]
        eattr += [pair_index[key], pair_index[key]]
    edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros(2, 0, dtype=torch.long)
    edge_attr = pair_feats[torch.tensor(eattr, dtype=torch.long)] if eattr else torch.zeros(0, feature_dims(nc)["pair"], dtype=torch.float32)

    return {
        "node": node_feats,
        "global": g,
        "pair": pair_feats,
        "pair_keys": pairs,
        "pair_index": pair_index,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "nodes": nodes,
        "caps": caps,
    }


def action_pair_keys(action: Any) -> list[tuple[str, str]]:
    return [edge_key(u, v) for (u, v) in normalize_action(action)]


__all__ = [
    "StateSnapshot",
    "build_features",
    "edge_key",
    "feature_dims",
    "normalize_action",
    "snapshot_from_env",
    "snapshot_from_dict",
    "action_pair_keys",
]
