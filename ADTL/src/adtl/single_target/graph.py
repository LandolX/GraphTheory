"""Graph-theoretic building blocks for the v1 single-target model.

The frozen v1 model (docs/24) asks for a directed, acyclic teaching graph that
converges to one explicitly chosen target.  When the distinct-edge budget is
minimal, ``B = r - 1``, every feasible cumulative graph is a target-rooted
in-arborescence; an in-arborescence uses arcs pointing from a source toward the
target (root).  This module provides the graph primitives used by the
baselines:

* maximum-weight in-arborescence (reverse the arcs and use Edmonds/Chu-Liu via
  networkx);
* enumerate target-rooted in-arborescences for small selected sets;
* schedule a tree into rounds under the round-matching/no-same-round-relay
  rules;
* a maximum-weight directed matching decoder (used as a per-round action
  decoder, avoiding the invalid "a node is both teacher and student" mistake).

These routines are pure graph utilities.  They do not model KD and do not
consume labels; weights are supplied by a baseline or by measured KD gains.
"""
from __future__ import annotations

from itertools import product
from typing import Iterable, Mapping, Sequence

import networkx as nx

from .env import (
    DirectedEdge,
    Matching,
    Plan,
    all_nodes_reach_target,
    is_acyclic,
    normalize_edge,
    normalize_matching,
)

EdgeWeights = Mapping[tuple[str, str], float]


class GraphError(ValueError):
    """The graph request is malformed or has no requested structure."""


def _normalize_nodes(nodes: Sequence[str], target: str) -> tuple[str, ...]:
    ns = tuple(str(n) for n in nodes)
    if not ns:
        raise GraphError("nodes 不能为空")
    if len(set(ns)) != len(ns):
        raise GraphError(f"nodes 有重复: {ns}")
    if str(target) not in ns:
        raise GraphError(f"target {target!r} 不在 nodes 中")
    return ns


def _as_plan(assignments: Sequence[tuple[int, DirectedEdge]]) -> Plan:
    by_round: dict[int, list[DirectedEdge]] = {}
    for rnd, edge in assignments:
        by_round.setdefault(int(rnd), []).append(tuple(edge))
    return tuple(
        normalize_matching(tuple(by_round[r])) for r in sorted(by_round)
    )


def max_weight_in_arborescence(
    nodes: Sequence[str],
    target: str,
    edge_weights: EdgeWeights,
) -> tuple[DirectedEdge, ...]:
    """Return a maximum-weight target-rooted in-arborescence.

    ``edge_weights[(u, v)]`` is the reward of the teaching arc ``u -> v``.
    The target may not teach, so arcs leaving ``target`` are ignored.  The
    graph is reversed and solved as an out-arborescence rooted at ``target``
    with Edmonds' maximum branching algorithm (networkx).  Missing arcs make
    the problem infeasible and raise :class:`GraphError`.

    For ``B = r - 1`` the returned tree is a feasible final structural graph
    (subject to a separate temporal schedule).  For ``B > r - 1`` it is only a
    tree backbone; extra edges are a separate design choice.
    """
    ns = _normalize_nodes(nodes, target)
    if len(ns) == 1:
        return ()
    tgt = str(target)
    g = nx.DiGraph()
    g.add_nodes_from(ns)
    for (raw_u, raw_v), weight in edge_weights.items():
        u, v = str(raw_u), str(raw_v)
        # A full-pool weight matrix is allowed; restrict it to this selection.
        if u not in ns or v not in ns:
            continue
        if u == v:
            continue
        if u == tgt:
            # The target may not teach (A5); ignore such candidate arcs.
            continue
        # Original u -> v becomes reversed v -> u.
        g.add_edge(v, u, weight=float(weight))

    # A target-rooted in-arborescence has no arc leaving the target.  After
    # reversal, the target has no incoming arcs, so it is the branching root.
    try:
        arbo = nx.maximum_spanning_arborescence(g, attr="weight")
    except (nx.NetworkXException, ValueError) as exc:
        raise GraphError(f"不存在 target={tgt} 的汇聚树: {exc}") from exc
    if arbo.number_of_nodes() != len(ns) or arbo.number_of_edges() != len(ns) - 1:
        raise GraphError("Edmonds 未返回生成汇聚树")
    edges = tuple(sorted((str(v), str(u)) for u, v in arbo.edges()))
    if not is_acyclic(ns, edges) or not all_nodes_reach_target(ns, edges, tgt):
        raise GraphError("Edmonds 结果不满足汇聚树约束")
    return edges


def enumerate_in_arborescences(
    nodes: Sequence[str],
    target: str,
    *,
    max_nodes: int = 6,
) -> Iterable[tuple[DirectedEdge, ...]]:
    """Yield all target-rooted in-arborescences for a small node set.

    Every non-target node chooses one outgoing teaching arc (its parent on the
    path to the target).  The enumeration is exact and is intended for the
    current v1 scale (at most four selected nodes); the default guard prevents
    accidental factorial blow-up on larger pools.
    """
    ns = _normalize_nodes(nodes, target)
    if len(ns) > int(max_nodes):
        raise GraphError(
            f"枚举汇聚树仅支持 n<={max_nodes}；当前 n={len(ns)}，请用 Edmonds 或约束求解器"
        )
    tgt = str(target)
    others = [n for n in ns if n != tgt]
    if not others:
        yield ()
        return
    choices = [[p for p in ns if p != n] for n in others]
    for parents in product(*choices):
        edges = tuple(sorted((u, p) for u, p in zip(others, parents)))
        # A functional graph whose nodes all reach the target has no cycle.
        if all_nodes_reach_target(ns, edges, tgt) and is_acyclic(ns, edges):
            yield edges


def _distances_to_target(
    nodes: Sequence[str],
    target: str,
    edges: Sequence[DirectedEdge],
) -> dict[str, int]:
    reverse: dict[str, list[str]] = {n: [] for n in nodes}
    for u, v in edges:
        reverse[v].append(u)
    dist = {str(target): 0}
    queue = [str(target)]
    for v in queue:  # BFS with list-as-queue is fine for the small v1 sets
        for u in reverse[v]:
            if u not in dist:
                dist[u] = dist[v] + 1
                queue.append(u)
    return dist


def _validate_tree(
    nodes: Sequence[str],
    target: str,
    tree_edges: Sequence[DirectedEdge],
) -> tuple[DirectedEdge, ...]:
    ns = _normalize_nodes(nodes, target)
    normalized = [normalize_edge(edge) for edge in tree_edges]
    if len(set(normalized)) != len(normalized):
        raise GraphError("汇聚树边有重复")
    edges = tuple(sorted(normalized))
    if len(ns) == 1:
        if edges:
            raise GraphError("单节点汇聚树不能有边")
        return edges
    if len(edges) != len(ns) - 1:
        raise GraphError(
            f"汇聚树应有 n-1={len(ns) - 1} 条边，收到 {len(edges)}"
        )
    if any(u == str(target) for u, _v in edges):
        raise GraphError("target 不能有出边")
    if not is_acyclic(ns, edges) or not all_nodes_reach_target(ns, edges, str(target)):
        raise GraphError("传入的边不是 target 根的汇聚树")
    return edges


def schedule_arborescence(
    nodes: Sequence[str],
    target: str,
    tree_edges: Sequence[DirectedEdge],
    *,
    rounds: int,
    budget: int | None = None,
) -> Plan | None:
    """Schedule a target-rooted tree under round-matching semantics.

    Every tree edge is executed exactly once.  For a non-target node ``v``,
    all incoming child edges must be scheduled strictly before ``v`` teaches
    its parent (otherwise the tree has no second path to deliver the late
    child's capability), and one node cannot be incident to two edges in the
    same round.  A leaf can teach immediately.  The target itself has no
    outgoing edge.

    Returns a plan with no empty rounds, or ``None`` if no assignment fits in
    ``rounds``.  This is a *structural* scheduler; it does not use KD weights.
    """
    ns = _normalize_nodes(nodes, target)
    edges = _validate_tree(ns, target, tree_edges)
    if int(rounds) < 0:
        raise GraphError("rounds 不能为负")
    if budget is not None and len(edges) > int(budget):
        raise GraphError("树边数超过预算 B")
    if not edges:
        return () if int(rounds) >= 0 else None

    tgt = str(target)
    outgoing: dict[str, DirectedEdge | None] = {n: None for n in ns}
    for u, v in edges:
        outgoing[u] = (u, v)
    if outgoing.get(tgt) is not None:
        raise GraphError("target 不能有出边")
    child_depth = _distances_to_target(ns, tgt, edges)
    # A child must be processed before its parent's outgoing edge.  Descending
    # child depth gives that order (every child is one level below its parent).
    ordered_edges = tuple(
        sorted(edges, key=lambda e: (-child_depth.get(e[0], 0), e))
    )

    incident_rounds: dict[str, set[int]] = {n: set() for n in ns}
    assigned: list[tuple[int, DirectedEdge] | None] = [None] * len(ordered_edges)
    outgoing_round: dict[str, int | None] = {n: None for n in ns}

    def assign(i: int) -> bool:
        if i == len(ordered_edges):
            return True
        u, v = ordered_edges[i]
        for rnd in range(1, int(rounds) + 1):
            if rnd in incident_rounds[u] or rnd in incident_rounds[v]:
                continue
            # u leads with all of its own subtree: all incoming child edges
            # must already be scheduled (the depth order guarantees they have
            # been visited) and must be strictly earlier than this one.
            if any(
                assigned[k] is None
                or assigned[k][0] >= rnd
                for k, (cu, _cv) in enumerate(ordered_edges)
                if _cv == u
            ):
                continue
            # If v already teaches its parent, it must receive this new edge
            # strictly before that parent round.
            if outgoing_round[v] is not None and int(outgoing_round[v]) <= rnd:
                continue
            incident_rounds[u].add(rnd)
            incident_rounds[v].add(rnd)
            assigned[i] = (rnd, (u, v))
            outgoing_round[u] = rnd
            if assign(i + 1):
                return True
            outgoing_round[u] = None
            assigned[i] = None
            incident_rounds[u].remove(rnd)
            incident_rounds[v].remove(rnd)
        return False

    if not assign(0):
        return None
    plan = _as_plan([a for a in assigned if a is not None])
    # Defensive validation of the emitted plan.
    if len(plan) > int(rounds):
        raise GraphError("内部错误：调度超过 T")
    return plan


def weighted_directed_matching(
    nodes: Sequence[str],
    edge_weights: EdgeWeights,
    *,
    target: str | None = None,
    allowed_edges: Iterable[tuple[str, str]] | None = None,
    min_weight: float = 0.0,
) -> Matching:
    """Return a maximum-weight directed matching.

    A round action is a set of vertex-disjoint directed arcs (a node cannot be
    both teacher and student in the same round).  The target, if given, may be
    a student but not a teacher.  For each unordered pair, the better allowed
    orientation is used; a general-graph maximum-weight matching then selects
    disjoint pairs (networkx blossom).  Negative/non-positive edges are
    skipped and the empty matching is allowed.

    This is an action *decoder*, not a full policy: it optimizes only the
    supplied per-edge scores for one round.
    """
    ns = tuple(str(n) for n in nodes)
    if len(set(ns)) != len(ns):
        raise GraphError(f"nodes 有重复: {ns}")
    if target is not None and str(target) not in ns:
        raise GraphError(f"target {target!r} 不在 nodes 中")
    allowed = None if allowed_edges is None else {
        (str(u), str(v)) for u, v in allowed_edges
    }
    tgt = None if target is None else str(target)

    g = nx.Graph()
    g.add_nodes_from(ns)
    orientation: dict[frozenset[str], DirectedEdge] = {}
    best_weight: dict[frozenset[str], float] = {}
    for (raw_u, raw_v), weight in edge_weights.items():
        u, v = str(raw_u), str(raw_v)
        if u == v or u not in ns or v not in ns:
            continue
        if tgt is not None and u == tgt:
            continue
        if allowed is not None and (u, v) not in allowed:
            continue
        w = float(weight)
        if w <= float(min_weight):
            continue
        key = frozenset((u, v))
        old = orientation.get(key)
        if old is None or w > best_weight[key] or (
            w == best_weight[key] and (u, v) < old
        ):
            orientation[key] = (u, v)
            best_weight[key] = w
    for key, (u, v) in orientation.items():
        g.add_edge(u, v, weight=best_weight[key])
    matches = nx.max_weight_matching(g, maxcardinality=False)
    out: list[DirectedEdge] = []
    for a, b in matches:
        key = frozenset((a, b))
        direction = orientation.get(key)
        if direction is None:
            continue
        out.append(direction)
    return tuple(sorted(out))


def best_schedulable_tree(
    nodes: Sequence[str],
    target: str,
    edge_weights: EdgeWeights,
    *,
    rounds: int,
) -> tuple[tuple[DirectedEdge, ...], Plan, float] | None:
    """Best schedulable target-rooted tree by additive edge weight.

    Exhaustive over target-rooted trees, hence intended for the current small
    v1 selected sets (n <= 6).  Ties are deterministic (tree lexicographic).
    Returns ``(tree_edges, plan, weight)`` or ``None`` if no tree fits ``T``.
    """
    ns = _normalize_nodes(nodes, target)
    best: tuple[tuple[DirectedEdge, ...], Plan, float] | None = None
    for tree in enumerate_in_arborescences(ns, target):
        try:
            score = float(sum(float(edge_weights[(u, v)]) for u, v in tree))
        except KeyError as exc:
            raise GraphError(f"缺少边权 {exc.args[0]}") from exc
        plan = schedule_arborescence(ns, target, tree, rounds=rounds)
        if plan is None:
            continue
        if best is None or (score, tree) > (best[2], best[0]):
            best = (tree, plan, score)
    return best


def best_edmonds_plan(
    nodes: Sequence[str],
    target: str,
    edge_weights: EdgeWeights,
    *,
    rounds: int,
) -> tuple[tuple[DirectedEdge, ...], Plan, float] | None:
    """Edmonds tree + temporal scheduler (unconstrained topology baseline)."""
    ns = _normalize_nodes(nodes, target)
    tree = max_weight_in_arborescence(ns, target, edge_weights)
    plan = schedule_arborescence(ns, target, tree, rounds=rounds)
    if plan is None:
        return None
    try:
        weight = float(sum(float(edge_weights[(u, v)]) for u, v in tree))
    except KeyError as exc:
        raise GraphError(f"缺少边权 {exc.args[0]}") from exc
    return tree, plan, weight


__all__ = [
    "EdgeWeights",
    "GraphError",
    "best_edmonds_plan",
    "best_schedulable_tree",
    "enumerate_in_arborescences",
    "max_weight_in_arborescence",
    "schedule_arborescence",
    "weighted_directed_matching",
]
