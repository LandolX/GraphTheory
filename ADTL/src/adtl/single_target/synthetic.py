"""Synthetic heterogeneous-transfer environment for v1 baseline tests.

This is a *mechanism test*, not evidence about real CLEVR KD.  It supplies the
v1 action structure with heterogeneous continuous capability strengths so that
target choices, member choices, and edge orders can be distinguished.  Real KD
must be evaluated with ``real_kd.py`` once checkpoints are available.

Model (deliberately simple and fully deterministic given a model):
  * a selected expert v starts with native strength a_v[g(v)] and 0 elsewhere;
  * an expert u may teach any required capability whose current strength is
    at least ``threshold``;
  * after one round of matching, for each edge u -> v and such capability c:
        q[v, c] <- max(q[v, c], q[u, c] * gain[u, v, c]);
  * all edges in a round use the round-start state (no same-round relay);
  * target success iff every required target strength is >= ``threshold``;
  * target utility is the mean target strength over R(t).

The model is a static weighted generalization of the ideal set propagation in
``env.py``; it is not a substitute for KD.  It is useful for unit tests and
for checking that the graph baselines behave sensibly before spending GPU
time.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .env import Plan, SingleTargetEnv, normalize_plan
from .graph import enumerate_in_arborescences, schedule_arborescence
from .pool import Expert, ExpertPool
from .selection import (
    Selection,
    enumerate_target_first,
    ordered_capabilities,
    required_groups,
)


class SyntheticModelError(ValueError):
    """Malformed synthetic transfer model."""


@dataclass(frozen=True)
class SyntheticTransferModel:
    required_capabilities: tuple[str, ...]
    native_accuracy: Mapping[str, float]
    gains: Mapping[tuple[str, str, str], float]
    threshold: float = 0.5

    def __post_init__(self) -> None:
        caps = ordered_capabilities(self.required_capabilities)
        if tuple(self.required_capabilities) != caps:
            object.__setattr__(self, "required_capabilities", caps)
        if not (0.0 < float(self.threshold) <= 1.0):
            raise SyntheticModelError("threshold 必须在 (0, 1]")
        for node, acc in self.native_accuracy.items():
            if not (0.0 <= float(acc) <= 1.0):
                raise SyntheticModelError(f"native accuracy 越界: {node}={acc}")
        for key, gain in self.gains.items():
            if len(key) != 3:
                raise SyntheticModelError(f"gain 键必须是 (u, v, c): {key!r}")
            if not (0.0 < float(gain) <= 1.0):
                raise SyntheticModelError(f"gain 必须在 (0,1]: {key}={gain}")

    @property
    def caps(self) -> tuple[str, ...]:
        return tuple(self.required_capabilities)

    def initial_state(self, nodes: Sequence[str]) -> dict[str, dict[str, float]]:
        q: dict[str, dict[str, float]] = {}
        for node in nodes:
            native = Expert.from_node_id(node).native_capability
            if node not in self.native_accuracy:
                raise SyntheticModelError(f"缺少 native_accuracy[{node!r}]")
            q[node] = {
                c: (float(self.native_accuracy[node]) if c == native else 0.0)
                for c in self.caps
            }
        return q

    def target_accuracy(self, state: Mapping[str, Mapping[str, float]], target: str) -> dict[str, float]:
        return {c: float(state[target][c]) for c in self.caps}


@dataclass(frozen=True)
class SyntheticPlanMetrics:
    target_accuracy: dict[str, float]
    target_utility: float
    target_success: bool
    target_mastery_fraction: float
    execution_cost: int
    rounds_used: int


def evaluate_synthetic_plan(
    selection: Selection,
    plan: Plan | Sequence,
    model: SyntheticTransferModel,
    *,
    budget: int,
    rounds: int,
) -> SyntheticPlanMetrics:
    """Evaluate a structurally legal plan under the synthetic transfer model."""
    caps = ordered_capabilities(selection.required_capabilities)
    if tuple(model.required_capabilities) != caps:
        raise SyntheticModelError(
            f"model caps {tuple(model.required_capabilities)} 与 selection {caps} 不一致"
        )
    normalized = normalize_plan(plan)
    env = SingleTargetEnv.from_selection(selection, budget=budget, rounds=rounds)
    ok, errors = env.check_plan(normalized)
    if not ok:
        raise SyntheticModelError(f"计划未通过 v1 结构检查: {errors}")
    info = env.run_plan(normalized)

    nodes = selection.nodes
    state = model.initial_state(nodes)
    for matching in normalized:
        start = {n: dict(state[n]) for n in nodes}
        for u, v in matching:
            for c in caps:
                if start[u][c] < float(model.threshold):
                    continue
                key = (u, v, c)
                if key not in model.gains:
                    raise SyntheticModelError(f"缺少 gain {key!r}")
                transfer = float(start[u][c]) * float(model.gains[key])
                if transfer > state[v][c]:
                    state[v][c] = float(min(1.0, transfer))
    target_acc = model.target_accuracy(state, selection.target)
    utility = sum(target_acc.values()) / len(target_acc)
    mastery = sum(
        1 for c in caps if target_acc[c] >= float(model.threshold)
    ) / len(caps)
    return SyntheticPlanMetrics(
        target_accuracy=target_acc,
        target_utility=float(utility),
        target_success=all(
            target_acc[c] >= float(model.threshold) for c in caps
        ),
        target_mastery_fraction=float(mastery),
        execution_cost=info.execution_cost,
        rounds_used=info.rounds_used,
    )


def random_synthetic_model(
    pool: ExpertPool,
    capabilities: Sequence[str],
    *,
    seed: int,
    native_low: float = 0.70,
    native_high: float = 0.96,
    gain_low: float = 0.60,
    gain_high: float = 0.99,
    threshold: float = 0.5,
) -> SyntheticTransferModel:
    """Create a deterministic random heterogeneous transfer instance.

    The distribution is intentionally artificial; do not report these numbers
    as real KD results.  It is designed so that sources, targets, and edges
    differ enough for smoke tests of the graph algorithms.
    """
    caps = ordered_capabilities(capabilities)
    nodes = tuple(pool.nodes())
    if not (0.0 <= native_low <= native_high <= 1.0):
        raise SyntheticModelError("native range 非法")
    if not (0.0 < gain_low <= gain_high <= 1.0):
        raise SyntheticModelError("gain range 非法")
    rng = random.Random(int(seed))
    native = {
        n: rng.uniform(float(native_low), float(native_high)) for n in nodes
    }
    gains: dict[tuple[str, str, str], float] = {}
    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            for c in caps:
                gains[(u, v, c)] = rng.uniform(float(gain_low), float(gain_high))
    return SyntheticTransferModel(
        required_capabilities=caps,
        native_accuracy=native,
        gains=gains,
        threshold=threshold,
    )


def static_synthetic_graph_weights(
    model: SyntheticTransferModel,
    pool: ExpertPool,
) -> tuple[dict[tuple[str, str], float], dict[str, float]]:
    """Additive graph surrogate from a synthetic model.

    Edge utility is the mean log transfer gain over all required capabilities.
    Node utility is the log of the native accuracy.  Both are logs so that the
    additive tree score is a first-order surrogate for a multiplicative
    transfer path.  This is the static weighting used by the graph baseline;
    the synthetic oracle evaluates the actual nested max-propagation.
    """
    caps = tuple(model.required_capabilities)
    nodes = tuple(pool.nodes())
    edge_weights: dict[tuple[str, str], float] = {}
    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            values = [
                float(model.gains[(u, v, c)]) for c in caps
            ]
            edge_weights[(u, v)] = sum(math.log(max(x, 1e-12)) for x in values) / len(values)
    node_weights = {
        n: math.log(max(float(model.native_accuracy[n]), 1e-12))
        for n in nodes
    }
    return edge_weights, node_weights


@dataclass(frozen=True)
class SyntheticOracleOutcome:
    selection: Selection
    plan: Plan
    tree_edges: tuple[tuple[str, str], ...]
    metrics: SyntheticPlanMetrics


def synthetic_oracle(
    pool: ExpertPool,
    capabilities: Sequence[str],
    *,
    budget: int,
    rounds: int,
    model: SyntheticTransferModel,
) -> SyntheticOracleOutcome | None:
    """Exact best tree plan under the synthetic model for B = r - 1.

    The oracle enumerates target-first selections, all target-rooted
    in-arborescences, and their feasible schedules.  It is exact for the
    synthetic model when ``B = r - 1`` (the final graph must be a tree).  For
    larger B it is only an oracle over the tree-only subset and should not be
    described as exact.
    """
    caps = ordered_capabilities(capabilities)
    if tuple(model.required_capabilities) != caps:
        raise SyntheticModelError("model caps 与任务 caps 不一致")
    r = len(required_groups(caps))
    if int(budget) != r - 1:
        raise SyntheticModelError(
            "synthetic_oracle 只覆盖 B=r-1 的树结构；当前 B="
            f"{budget}, r={r}"
        )
    best: SyntheticOracleOutcome | None = None
    for selection in enumerate_target_first(pool, caps):
        for tree in enumerate_in_arborescences(selection.nodes, selection.target):
            plan = schedule_arborescence(
                selection.nodes,
                selection.target,
                tree,
                rounds=rounds,
                budget=budget,
            )
            if plan is None:
                continue
            metrics = evaluate_synthetic_plan(
                selection,
                plan,
                model,
                budget=budget,
                rounds=rounds,
            )
            key = (
                bool(metrics.target_success),
                float(metrics.target_utility),
                float(metrics.target_mastery_fraction),
            )
            if best is None or key > (
                bool(best.metrics.target_success),
                float(best.metrics.target_utility),
                float(best.metrics.target_mastery_fraction),
            ):
                best = SyntheticOracleOutcome(
                    selection=selection,
                    plan=plan,
                    tree_edges=tree,
                    metrics=metrics,
                )
    return best


__all__ = [
    "SyntheticModelError",
    "SyntheticOracleOutcome",
    "SyntheticPlanMetrics",
    "SyntheticTransferModel",
    "evaluate_synthetic_plan",
    "random_synthetic_model",
    "static_synthetic_graph_weights",
    "synthetic_oracle",
]
