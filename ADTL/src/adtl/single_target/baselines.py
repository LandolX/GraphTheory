"""Graph-theoretic selection/topology baselines for the v1 model.

The baseline separates two layers:

1. **Selection / group Steiner layer.**  Enumerate the target-first selections
   of the frozen 12-node pool: one expert per required group, an explicitly
   chosen target.  This is exact at the current scale (<= 324 selections).
2. **Topology layer.**  For a fixed selection and a supplied additive edge
   utility, find a target-rooted in-arborescence.  With ``B = r - 1`` and a
   temporal schedule under the round-matching rules, the tree is a feasible
   v1 plan.

The additive graph objective is a *surrogate*.  It is not the real KD reward;
the purpose of this module is to provide a strong, interpretable baseline and
a decoder/feasibility layer that can also be used with GNN edge scores.  The
real KD evaluation must use an actual environment (see ``real_kd.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from .env import Plan, SingleTargetEnv
from .graph import (
    GraphError,
    best_edmonds_plan,
    best_schedulable_tree,
)
from .pool import ExpertPool
from .selection import Selection, enumerate_target_first, ordered_capabilities


@dataclass(frozen=True)
class GraphBaselineOutcome:
    selection: Selection
    plan: Plan
    tree_edges: tuple[tuple[str, str], ...]
    tree_weight: float
    node_weight: float
    objective: float
    solver: str
    n_candidate_selections: int


def graph_baseline(
    pool: ExpertPool,
    capabilities: Sequence[str],
    *,
    budget: int,
    rounds: int,
    edge_weights: Mapping[tuple[str, str], float],
    node_weights: Mapping[str, float] | None = None,
    solver: str = "exact_schedulable",
) -> GraphBaselineOutcome | None:
    """Find the best target-first selection + weighted in-arborescence.

    ``solver``:
      * ``"exact_schedulable"`` - enumerate target-rooted trees, schedule each
        under the matching/no-relay constraints, and take the best additive
        edge score that fits in ``rounds``.  Exact for the additive surrogate
        at current scale (n <= 6) and the strongest graph baseline here.
      * ``"edmonds"`` - take the unconstrained maximum-weight arborescence and
        keep it only if it is schedulable within ``rounds``.  This exposes the
        gap between static topology optimization and temporal feasibility.

    The returned tree uses ``r - 1`` edges.  If ``budget > r - 1`` the plan is
    still legal but this baseline deliberately does not add redundant edges;
    extra edges are a separate robustness design.

    ``node_weights`` are optional additive node priors; every selected node
    contributes once.  They are useful for e.g. E1 native accuracy priors.
    """
    caps = ordered_capabilities(capabilities)
    if solver not in ("exact_schedulable", "edmonds"):
        raise ValueError(
            f"未知 solver {solver!r}；允许 exact_schedulable / edmonds"
        )
    if int(rounds) < 0:
        raise ValueError("rounds 不能为负")
    node_w = dict(node_weights or {})
    best: GraphBaselineOutcome | None = None
    n_candidates = 0
    for selection in enumerate_target_first(pool, caps):
        n_candidates += 1
        if int(budget) < selection.n - 1:
            continue
        if solver == "exact_schedulable":
            found = best_schedulable_tree(
                selection.nodes,
                selection.target,
                edge_weights,
                rounds=rounds,
            )
        else:
            found = best_edmonds_plan(
                selection.nodes,
                selection.target,
                edge_weights,
                rounds=rounds,
            )
        if found is None:
            continue
        tree, plan, tree_weight = found
        node_weight = float(sum(float(node_w.get(n, 0.0)) for n in selection.nodes))
        objective = float(tree_weight + node_weight)
        candidate = GraphBaselineOutcome(
            selection=selection,
            plan=plan,
            tree_edges=tree,
            tree_weight=float(tree_weight),
            node_weight=node_weight,
            objective=objective,
            solver=solver,
            n_candidate_selections=n_candidates,
        )
        if best is None or (candidate.objective, candidate.tree_edges) > (
            best.objective,
            best.tree_edges,
        ):
            best = candidate
    if best is not None:
        # Defensive structural check with the frozen env contract.
        env = SingleTargetEnv.from_selection(
            best.selection, budget=budget, rounds=rounds
        )
        ok, errors = env.check_plan(best.plan)
        if not ok:
            raise GraphError(f"图基线计划未通过 v1 结构检查: {errors}")
        best = replace(best, n_candidate_selections=n_candidates)
    return best


__all__ = ["GraphBaselineOutcome", "graph_baseline"]
