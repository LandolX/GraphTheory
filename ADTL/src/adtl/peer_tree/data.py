"""Controlled pilot data for the Budgeted Evidence Tree.

This is intentionally a *mechanism pilot*: task requirements (R and answer
owner capability) are sampled from real CLEVR val-dev questions, while agent
reliabilities / costs / edge costs are controlled synthetic parameters.  This
lets us test whether the graph problem is well-posed and whether exact graph
search and a GNN can find useful collaboration trees before we spend GPU time
on real model predictions.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .model import AGENTS, CAPABILITIES, CAPSET_NAME, Instance, SCALE_COST, SCALES
from .solver import candidate_cost_reliability, get_candidate_bank

# Base reliability table: capability x scale.  The count profile is retained
# for the archived count pilot.  The existence profile is the current pivot.
BASE_RELIABILITY: Dict[str, Dict[str, float]] = {
    "color": {"small": 0.86, "medium": 0.91, "large": 0.95},
    "shape": {"small": 0.85, "medium": 0.90, "large": 0.94},
    "spatial": {"small": 0.82, "medium": 0.88, "large": 0.92},
    "count": {"small": 0.70, "medium": 0.66, "large": 0.68},
}

# Existence controlled profile: synthetic, used only to study the graph
# mechanism.  The absolute numbers must come from `exist_measured` below.
BASE_RELIABILITY_EXIST: Dict[str, Dict[str, float]] = {
    "color": {"small": 0.86, "medium": 0.91, "large": 0.95},
    "shape": {"small": 0.85, "medium": 0.90, "large": 0.94},
    "spatial": {"small": 0.82, "medium": 0.88, "large": 0.92},
    "exist": {"small": 0.84, "medium": 0.80, "large": 0.86},
}

# E1-calibrated capability accuracies (native, docs/13).  For existence these
# are the E1 D exist-head accuracies on val-dev native exist (n=61); they are
# NOT all4-conditional existence accuracy.  `exist_measured` overrides the
# existence p with the measured per-|R| accuracy below.
E1_RELIABILITY: Dict[str, Dict[str, float]] = {
    "color": {"small": 1.0000, "medium": 1.0000, "large": 0.9995},
    "shape": {"small": 1.0000, "medium": 1.0000, "large": 0.9985},
    "spatial": {"small": 0.9993, "medium": 0.9993, "large": 0.9993},
    "count": {"small": 0.6250, "medium": 0.5341, "large": 0.5909},
}
E1_RELIABILITY_EXIST: Dict[str, Dict[str, float]] = {
    "color": {"small": 1.0000, "medium": 1.0000, "large": 0.9995},
    "shape": {"small": 1.0000, "medium": 1.0000, "large": 0.9985},
    "spatial": {"small": 0.9993, "medium": 0.9993, "large": 0.9993},
    "exist": {"small": 0.9016, "medium": 0.8197, "large": 0.9180},
}

# Measured val-dev existence accuracy by task size |R|.  R=2/3 are the E5
# hybrid (set execution + D-head fallback; A06 target) values; R=4 uses the
# D-v2 teacher's all4 exist head.  Mixed calibration is explicitly recorded
# here; revisit when a single existence model is settled.  This is task-level
# calibration, not a new per-question model result.
EXIST_BY_REQUIRED_SIZE: Dict[int, float] = {2: 0.966, 3: 0.902, 4: 0.678}

if CAPSET_NAME == "exist":
    RELIABILITY_PROFILES = {
        "controlled": BASE_RELIABILITY_EXIST,
        "e1": E1_RELIABILITY_EXIST,
        "exist_measured": E1_RELIABILITY_EXIST,
    }
    ANSWER_TO_ROOT = {"boolean": "exist"}
else:
    RELIABILITY_PROFILES = {"controlled": BASE_RELIABILITY, "e1": E1_RELIABILITY}
    ANSWER_TO_ROOT = {"color": "color", "shape": "shape", "number": "count"}


def load_task_specs(
    qa_path: str | Path,
    limit: int | None = None,
    seed: int = 0,
) -> List[Tuple[Tuple[str, ...], str, str]]:
    """Sample (required, root_capability, source_id) from CLEVR val-dev.

    Count mode: use answer_type ∈ {color, shape, number} questions whose root
    capability is in R.  Existence mode: use questions whose final program
    function is ``exist``, replace the old ``count`` capability with ``exist``
    and set the answer owner (root) to ``exist``.  In both modes |R| must be
    2–4.  No val-test data is read.
    """
    qa_path = Path(qa_path)
    rng = np.random.default_rng(seed)
    rows = []
    with qa_path.open() as f:
        for line in f:
            row = json.loads(line)
            if CAPSET_NAME == "exist":
                program = row.get("program") or []
                if not program or program[-1].get("function") != "exist":
                    continue
                root = "exist"
                raw_R = row.get("R", ())
                R = tuple("exist" if c == "count" else c for c in raw_R)
            else:
                ans = row.get("answer_type")
                if ans not in ANSWER_TO_ROOT:
                    continue
                root = ANSWER_TO_ROOT[ans]
                R = tuple(row.get("R", ()))
            if root not in R:
                continue
            if len(set(R)) != len(R):
                continue
            if not (2 <= len(R) <= 4):
                continue
            rows.append((R, root, str(row.get("id", ""))))
    if limit is not None and limit < len(rows):
        idx = rng.choice(len(rows), size=limit, replace=False)
        rows = [rows[int(i)] for i in idx]
    return rows


def _sample_agent_reliability(
    rng: np.random.Generator, noise: float, table: Dict[str, Dict[str, float]]
) -> np.ndarray:
    vals = []
    for agent in AGENTS:
        base = table[agent.capability][agent.scale]
        vals.append(float(np.clip(base + rng.normal(0.0, noise), 0.40, 0.9999)))
    return np.asarray(vals, dtype=np.float64)


def make_instance(
    task_id: str,
    required: Sequence[str],
    root_capability: str,
    rng: np.random.Generator,
    *,
    reliability_noise: float = 0.025,
    budget_slack: Tuple[float, float] = (0.0, 2.0),
    reliability_profile: str = "controlled",
) -> Instance:
    """Create one controlled instance, including a tight feasible budget."""
    if reliability_profile not in RELIABILITY_PROFILES:
        raise ValueError(f"unknown reliability profile {reliability_profile!r}")
    n = len(AGENTS)
    p = _sample_agent_reliability(
        rng, reliability_noise, RELIABILITY_PROFILES[reliability_profile]
    )
    if reliability_profile == "exist_measured":
        target = EXIST_BY_REQUIRED_SIZE.get(len(required))
        if target is None:
            raise ValueError(f"no measured existence p for |R|={len(required)}")
        for i, agent in enumerate(AGENTS):
            if agent.capability == "exist":
                p[i] = float(target)
    node_cost = np.asarray(
        [SCALE_COST[a.scale] for a in AGENTS], dtype=np.float64
    )
    # Communication cost / reliability: symmetric pair parameters.
    upper_cost = rng.uniform(1.0, 3.0, size=(n, n))
    edge_cost = np.triu(upper_cost, 1)
    edge_cost = edge_cost + edge_cost.T
    np.fill_diagonal(edge_cost, 0.0)
    upper_q = rng.uniform(0.90, 0.995, size=(n, n))
    edge_q = np.triu(upper_q, 1)
    edge_q = edge_q + edge_q.T
    # diagonal q is irrelevant; fill with 1 so indexing is safe.
    np.fill_diagonal(edge_q, 1.0)
    if reliability_profile == "exist_measured":
        # E5 existence accuracy is measured end-to-end and already includes
        # whatever real message/aggregation noise exists.  To compare the
        # expected reliability directly with that measured accuracy, this
        # calibration profile treats messages as noiseless.  The controlled
        # and e1 profiles retain random edge q for the mechanism study.
        edge_q = np.ones_like(edge_q)

    instance = Instance(
        task_id=task_id,
        required=tuple(required),
        root_capability=root_capability,
        budget=0.0,
        p=p,
        node_cost=node_cost,
        edge_cost=edge_cost,
        edge_q=edge_q,
    )
    # Determine the minimum possible cost over all candidate trees.  Then make
    # the budget tight but always feasible.  This is the construction that
    # creates a meaningful node-selection + topology trade-off.
    bank = get_candidate_bank(required, root_capability)
    cost, _ = candidate_cost_reliability(instance, bank)
    min_cost = float(cost.min())
    slack = float(rng.uniform(*budget_slack))
    instance.budget = float(min_cost + slack)
    return instance


def generate_instances(
    qa_path: str | Path,
    n: int,
    seed: int = 0,
    *,
    reliability_noise: float = 0.025,
    budget_slack: Tuple[float, float] = (0.0, 2.0),
    reliability_profile: str = "controlled",
) -> List[Instance]:
    specs = load_task_specs(qa_path, limit=n, seed=seed)
    if len(specs) < n:
        raise ValueError(f"only {len(specs)} usable task specs, requested {n}")
    rng = np.random.default_rng(seed + 10_000)
    instances: List[Instance] = []
    for idx, (required, root, source_id) in enumerate(specs):
        inst = make_instance(
            task_id=f"{source_id}#{idx}",
            required=required,
            root_capability=root,
            rng=rng,
            reliability_noise=reliability_noise,
            budget_slack=budget_slack,
            reliability_profile=reliability_profile,
        )
        instances.append(inst)
    return instances
