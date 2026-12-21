"""Exact graph solver and baselines for the Budgeted Evidence Tree pilot.

The exact solver enumerates all choices of one agent per required capability
and all labeled trees on those agents.  For |R| <= 4 this is tiny and exact.
The problem is a budgeted maximum-reliability group Steiner arborescence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .model import AGENTS, CAP_TO_AGENTS, Instance


# ---------------------------------------------------------------------------
# Tree enumeration (Pruefer codes)
# ---------------------------------------------------------------------------

def _prufer_to_edges(seq: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """Decode a Pruefer sequence on {0, ..., k-1} to undirected edges."""
    k = len(seq) + 2
    degree = [1] * k
    for x in seq:
        degree[x] += 1
    edges: List[Tuple[int, int]] = []
    for x in seq:
        leaf = next(i for i, d in enumerate(degree) if d == 1)
        edges.append((leaf, x))
        degree[leaf] -= 1
        degree[x] -= 1
    leaves = [i for i, d in enumerate(degree) if d == 1]
    if len(leaves) != 2:
        raise RuntimeError("invalid Pruefer sequence")
    edges.append((leaves[0], leaves[1]))
    return tuple(edges)


@lru_cache(maxsize=None)
def oriented_trees(k: int, root: int) -> Tuple[Tuple[Tuple[int, int], ...], ...]:
    """All labeled trees on k local nodes, oriented away from `root`.

    Edges are parent -> child.  Deterministic ordering (sorted).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if k == 1:
        return ((),)
    rooted: set[Tuple[Tuple[int, int], ...]] = set()
    for seq in product(range(k), repeat=k - 2):
        undirected = _prufer_to_edges(seq)
        adj: List[List[int]] = [[] for _ in range(k)]
        for u, v in undirected:
            adj[u].append(v)
            adj[v].append(u)
        # BFS from root; orient parent -> child.
        parent = {root: None}
        order = [root]
        q = deque([root])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v == parent[u]:
                    continue
                parent[v] = u
                order.append(v)
                q.append(v)
        if len(order) != k:
            raise RuntimeError("tree is not connected")
        rooted.add(tuple((parent[v], v) for v in order[1:]))
    return tuple(sorted(rooted))


def tree_shape(edges: Sequence[Tuple[int, int]], root: int, k: int) -> Tuple[bool, bool]:
    """Return (is_star, is_chain) for an oriented rooted tree."""
    if k == 1:
        return True, True
    outdeg = {i: 0 for i in range(k)}
    for u, _ in edges:
        outdeg[u] += 1
    is_star = all(u == root for u, _ in edges)
    is_chain = max(outdeg.values()) <= 1
    return is_star, is_chain


# ---------------------------------------------------------------------------
# Candidate banks (cached by task requirement + root capability)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateBank:
    required: Tuple[str, ...]
    root_capability: str
    node_ids: np.ndarray  # (n_candidates, k) global agent indices, one per capability
    edges: np.ndarray  # (n_candidates, k-1, 2) parent, child global indices
    root_ids: np.ndarray  # (n_candidates,)
    is_star: np.ndarray  # bool
    is_chain: np.ndarray  # bool

    @property
    def n(self) -> int:
        return int(self.node_ids.shape[0])

    @property
    def k(self) -> int:
        return int(self.node_ids.shape[1])


_BANK_CACHE: Dict[Tuple[Tuple[str, ...], str], CandidateBank] = {}


def get_candidate_bank(required: Sequence[str], root_capability: str) -> CandidateBank:
    key = (tuple(required), root_capability)
    if key in _BANK_CACHE:
        return _BANK_CACHE[key]
    required = tuple(required)
    if root_capability not in required:
        raise ValueError("root capability must be in required")
    k = len(required)
    if k < 1:
        raise ValueError("required must be non-empty")
    # Product of the 3 agents per required capability.
    choices = list(product(*(CAP_TO_AGENTS[c] for c in required)))
    root_local = required.index(root_capability)
    node_rows: List[Tuple[int, ...]] = []
    edge_rows: List[Tuple[Tuple[int, int], ...]] = []
    star_rows: List[bool] = []
    chain_rows: List[bool] = []
    for choice in choices:
        selected = tuple(int(x) for x in choice)
        for local_edges in oriented_trees(k, root_local):
            global_edges = tuple((selected[u], selected[v]) for u, v in local_edges)
            node_rows.append(selected)
            edge_rows.append(global_edges)
            is_star, is_chain = tree_shape(local_edges, root_local, k)
            star_rows.append(is_star)
            chain_rows.append(is_chain)
    if k == 1:
        edge_arr = np.zeros((len(node_rows), 0, 2), dtype=np.int16)
    else:
        edge_arr = np.asarray(edge_rows, dtype=np.int16)
    bank = CandidateBank(
        required=required,
        root_capability=root_capability,
        node_ids=np.asarray(node_rows, dtype=np.int16),
        edges=edge_arr,
        root_ids=np.asarray([row[root_local] for row in node_rows], dtype=np.int16),
        is_star=np.asarray(star_rows, dtype=bool),
        is_chain=np.asarray(chain_rows, dtype=bool),
    )
    _BANK_CACHE[key] = bank
    return bank


# ---------------------------------------------------------------------------
# Evaluation of candidates
# ---------------------------------------------------------------------------

def candidate_cost_reliability(
    instance: Instance, bank: Optional[CandidateBank] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized cost and reliability for every candidate in the bank."""
    if bank is None:
        bank = get_candidate_bank(instance.required, instance.root_capability)
    node_cost = instance.node_cost[bank.node_ids].sum(axis=1)
    if bank.edges.shape[1] == 0:
        edge_cost = np.zeros(bank.n, dtype=np.float64)
        edge_q_prod = np.ones(bank.n, dtype=np.float64)
    else:
        parents = bank.edges[:, :, 0]
        children = bank.edges[:, :, 1]
        edge_cost = instance.edge_cost[parents, children].sum(axis=1)
        edge_q_prod = instance.edge_q[parents, children].prod(axis=1)
    cost = node_cost + edge_cost
    rel = instance.p[bank.node_ids].prod(axis=1) * edge_q_prod
    return cost, rel


@dataclass
class Solution:
    bank: CandidateBank
    candidate_index: int
    reliability: float
    cost: float
    selected: Tuple[int, ...]
    edges: Tuple[Tuple[int, int], ...]
    root: int
    is_star: bool
    is_chain: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "candidate_index": self.candidate_index,
            "reliability": float(self.reliability),
            "cost": float(self.cost),
            "selected": list(self.selected),
            "edges": [list(e) for e in self.edges],
            "root": int(self.root),
            "is_star": bool(self.is_star),
            "is_chain": bool(self.is_chain),
        }


def _make_solution(
    bank: CandidateBank, idx: int, cost: float, rel: float
) -> Solution:
    return Solution(
        bank=bank,
        candidate_index=int(idx),
        reliability=float(rel),
        cost=float(cost),
        selected=tuple(int(x) for x in bank.node_ids[idx]),
        edges=tuple(
            (int(p), int(c)) for p, c in bank.edges[idx].tolist()
        ),
        root=int(bank.root_ids[idx]),
        is_star=bool(bank.is_star[idx]),
        is_chain=bool(bank.is_chain[idx]),
    )


def exact_solve(
    instance: Instance, topology: str = "any"
) -> Optional[Solution]:
    """Exact best feasible tree, optionally restricted to star/chain.

    topology in {"any", "star", "chain"}.
    """
    bank = get_candidate_bank(instance.required, instance.root_capability)
    cost, rel = candidate_cost_reliability(instance, bank)
    feasible = cost <= float(instance.budget) + 1e-9
    if topology == "star":
        feasible = feasible & bank.is_star
    elif topology == "chain":
        feasible = feasible & bank.is_chain
    elif topology != "any":
        raise ValueError(f"unknown topology filter: {topology}")
    idxs = np.flatnonzero(feasible)
    if idxs.size == 0:
        return None
    # Primary: max reliability. Secondary: lower cost. Deterministic.
    order = np.lexsort((cost[idxs], -rel[idxs]))
    best = int(idxs[order[0]])
    return _make_solution(bank, best, cost[best], rel[best])


def random_feasible_stats(instance: Instance) -> Optional[Dict[str, float]]:
    """Uniform-average over all feasible candidate trees (random baseline)."""
    bank = get_candidate_bank(instance.required, instance.root_capability)
    cost, rel = candidate_cost_reliability(instance, bank)
    feasible = cost <= float(instance.budget) + 1e-9
    if not np.any(feasible):
        return None
    r = rel[feasible]
    c = cost[feasible]
    return {
        "n_feasible": int(feasible.sum()),
        "mean_reliability": float(r.mean()),
        "median_reliability": float(np.median(r)),
        "mean_cost": float(c.mean()),
    }


def score_candidates(
    node_logits: np.ndarray,
    edge_logits: np.ndarray,
    bank: CandidateBank,
) -> np.ndarray:
    """Score every candidate tree with GNN node/edge logits."""
    node_scores = node_logits[bank.node_ids].sum(axis=1)
    if bank.edges.shape[1] == 0:
        edge_scores = np.zeros(bank.n, dtype=np.float64)
    else:
        edge_scores = edge_logits[
            bank.edges[:, :, 0], bank.edges[:, :, 1]
        ].sum(axis=1)
    return node_scores + edge_scores


def decode_gnn(
    instance: Instance,
    node_logits: np.ndarray,
    edge_logits: np.ndarray,
    topology: str = "any",
) -> Optional[Solution]:
    """Decode a feasible tree by maximizing GNN candidate score."""
    bank = get_candidate_bank(instance.required, instance.root_capability)
    cost, rel = candidate_cost_reliability(instance, bank)
    feasible = cost <= float(instance.budget) + 1e-9
    if topology == "star":
        feasible = feasible & bank.is_star
    elif topology == "chain":
        feasible = feasible & bank.is_chain
    elif topology != "any":
        raise ValueError(f"unknown topology filter: {topology}")
    idxs = np.flatnonzero(feasible)
    if idxs.size == 0:
        return None
    scores = score_candidates(node_logits, edge_logits, bank)
    order = np.lexsort((cost[idxs], -scores[idxs]))
    best = int(idxs[order[0]])
    return _make_solution(bank, best, cost[best], rel[best])
