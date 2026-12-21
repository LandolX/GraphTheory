"""Core data structures for the Budgeted Evidence Tree (BET) pilot.

The model is deliberately small: 12 agents = 4 capabilities x 3 scales.
A task requires a set of capabilities; agents collaborate through a rooted
query tree.  Every selected agent contributes its own answer, every tree edge
transmits one answer, and all contributions must be correct for the root's
final answer to be correct.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# Two capability sets share the same 12-agent geometry.  The default remains
# the archived count pilot; the existence pivot sets
# ADTL_PEER_TREE_CAPSET=exist before importing the package (or uses
# scripts/run_peer_tree_exist_pilot.py).
CAPABILITY_SETS: Dict[str, Tuple[str, ...]] = {
    "count": ("color", "shape", "spatial", "count"),
    "exist": ("color", "shape", "spatial", "exist"),
}


def active_capability_set() -> str:
    name = os.environ.get("ADTL_PEER_TREE_CAPSET", "count").strip().lower()
    if name not in CAPABILITY_SETS:
        raise ValueError(f"unknown ADTL_PEER_TREE_CAPSET={name!r}")
    return name


CAPSET_NAME: str = active_capability_set()
CAPABILITIES: Tuple[str, ...] = CAPABILITY_SETS[CAPSET_NAME]
SCALES: Tuple[str, ...] = ("small", "medium", "large")


@dataclass(frozen=True)
class AgentSpec:
    idx: int
    capability: str
    scale: str

    @property
    def name(self) -> str:
        return f"{self.capability}-{self.scale}"


# Deterministic order: capabilities outer, scales inner.
AGENTS: Tuple[AgentSpec, ...] = tuple(
    AgentSpec(idx=idx, capability=cap, scale=scale)
    for idx, (cap, scale) in enumerate(
        (cap, scale) for cap in CAPABILITIES for scale in SCALES
    )
)
CAP_TO_AGENTS: Dict[str, Tuple[int, ...]] = {
    cap: tuple(a.idx for a in AGENTS if a.capability == cap) for cap in CAPABILITIES
}
CAP_TO_AGENTS_LOCAL = {
    cap: tuple(
        i for i, a in enumerate(AGENTS) if a.capability == cap
    )
    for cap in CAPABILITIES
}
AGENT_INDEX = {(a.capability, a.scale): a.idx for a in AGENTS}
SCALE_COST = {"small": 1.0, "medium": 2.0, "large": 3.0}


@dataclass
class Instance:
    """One task instance: requirement + reliability/cost realization + budget."""

    task_id: str
    required: Tuple[str, ...]
    root_capability: str
    budget: float
    p: np.ndarray  # (n_agents,)
    node_cost: np.ndarray  # (n_agents,)
    edge_cost: np.ndarray  # (n_agents, n_agents)
    edge_q: np.ndarray  # (n_agents, n_agents)

    def __post_init__(self) -> None:
        n = len(AGENTS)
        self.p = np.asarray(self.p, dtype=np.float64)
        self.node_cost = np.asarray(self.node_cost, dtype=np.float64)
        self.edge_cost = np.asarray(self.edge_cost, dtype=np.float64)
        self.edge_q = np.asarray(self.edge_q, dtype=np.float64)
        if self.p.shape != (n,):
            raise ValueError(f"p shape {self.p.shape}, expected {(n,)}")
        if self.node_cost.shape != (n,):
            raise ValueError(f"node_cost shape {self.node_cost.shape}")
        if self.edge_cost.shape != (n, n):
            raise ValueError(f"edge_cost shape {self.edge_cost.shape}")
        if self.edge_q.shape != (n, n):
            raise ValueError(f"edge_q shape {self.edge_q.shape}")
        if self.root_capability not in self.required:
            raise ValueError("root_capability must be part of required capabilities")
        if len(set(self.required)) != len(self.required):
            raise ValueError("required capabilities must be unique")
        if len(self.required) < 2:
            raise ValueError("a collaboration task needs at least two capabilities")
