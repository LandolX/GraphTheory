"""Tests for the Budgeted Evidence Tree model and exact solver."""
from __future__ import annotations

import numpy as np
import pytest

from adtl.peer_tree.model import AGENTS, CAP_TO_AGENTS, CAPABILITIES, Instance
from adtl.peer_tree.solver import (
    candidate_cost_reliability,
    decode_gnn,
    exact_solve,
    get_candidate_bank,
    oriented_trees,
    random_feasible_stats,
    score_candidates,
)


def make_instance(R=("color", "shape", "spatial"), root="color", p=0.9, node_cost=1.0,
                  edge_cost=1.0, q=1.0, budget=100.0):
    n = len(AGENTS)
    return Instance(
        task_id="t",
        required=tuple(R),
        root_capability=root,
        budget=budget,
        p=np.full(n, p, dtype=np.float64),
        node_cost=np.full(n, node_cost, dtype=np.float64),
        edge_cost=np.full((n, n), edge_cost, dtype=np.float64),
        edge_q=np.full((n, n), q, dtype=np.float64),
    )


def test_agent_layout():
    assert len(AGENTS) == 12
    for cap in CAPABILITIES:
        assert len(CAP_TO_AGENTS[cap]) == 3
        assert all(AGENTS[i].capability == cap for i in CAP_TO_AGENTS[cap])
    assert len({a.name for a in AGENTS}) == 12


def test_oriented_tree_counts_and_edges():
    assert len(oriented_trees(2, 0)) == 1
    assert len(oriented_trees(3, 0)) == 3
    assert len(oriented_trees(4, 0)) == 16
    for edges in oriented_trees(4, 1):
        assert len(edges) == 3
        indeg = {i: 0 for i in range(4)}
        outdeg = {i: 0 for i in range(4)}
        for u, v in edges:
            outdeg[u] += 1
            indeg[v] += 1
        assert indeg[1] == 0
        assert all(indeg[i] == 1 for i in range(4) if i != 1)
        assert sum(outdeg.values()) == 3


def test_candidate_bank_size_and_structure():
    bank = get_candidate_bank(("color", "shape", "spatial", "count"), "count")
    assert bank.n == 81 * 16
    # one agent per required capability
    for row in bank.node_ids:
        caps = {AGENTS[int(i)].capability for i in row}
        assert caps == {"color", "shape", "spatial", "count"}
    # every candidate is a rooted tree; root has the root capability
    for row, root in zip(bank.node_ids, bank.root_ids):
        assert AGENTS[int(root)].capability == "count"
        assert int(root) in [int(x) for x in row]
    # star/chain counts for fixed root and fixed selection are 1 / 6
    assert bank.is_star.sum() == 81
    assert bank.is_chain.sum() == 81 * 6


def test_exact_solver_feasible_and_optimal():
    inst = make_instance(R=("color", "shape", "spatial", "count"), root="count",
                         p=0.9, node_cost=1.0, edge_cost=1.0, q=1.0, budget=7.0)
    sol = exact_solve(inst, "any")
    assert sol is not None
    assert sol.cost <= 7.0 + 1e-9
    assert abs(sol.reliability - 0.9 ** 4) < 1e-9
    assert exact_solve(inst, "star") is not None
    assert exact_solve(inst, "chain") is not None
    # no tree fits a zero budget
    tiny = make_instance(R=("color", "shape"), root="color", budget=0.0)
    assert exact_solve(tiny, "any") is None


def test_exact_dominates_restricted_topologies_when_feasible():
    rng = np.random.default_rng(0)
    for _ in range(10):
        R = tuple(rng.choice(CAPABILITIES, size=3, replace=False).tolist())
        root = R[0]
        inst = make_instance(R=R, root=root, p=0.9, node_cost=1.0, edge_cost=1.0, q=1.0, budget=100.0)
        inst.edge_cost = rng.uniform(1, 3, size=(12, 12))
        inst.edge_q = rng.uniform(0.9, 0.999, size=(12, 12))
        ex = exact_solve(inst, "any")
        st = exact_solve(inst, "star")
        ch = exact_solve(inst, "chain")
        assert ex is not None and st is not None and ch is not None
        assert ex.reliability >= st.reliability - 1e-12
        assert ex.reliability >= ch.reliability - 1e-12
    st = random_feasible_stats(inst)
    assert st is not None and st["n_feasible"] > 0


def test_decode_with_zero_logits_is_feasible():
    inst = make_instance(R=("color", "shape"), root="shape", p=0.9, budget=100.0)
    sol = decode_gnn(inst, np.zeros(12), np.zeros((12, 12)), "any")
    assert sol is not None and sol.cost <= 100.0
    bank = get_candidate_bank(inst.required, inst.root_capability)
    scores = score_candidates(np.zeros(12), np.zeros((12, 12)), bank)
    assert scores.shape == (bank.n,)
