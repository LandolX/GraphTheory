"""Exhaustive v1 structural search baseline.

Given the frozen pool and a task capability set R(t), this module enumerates
target-first selections and then searches for a legal directed plan under B/T.
It is an oracle / strong baseline over the **ideal structural layer**. It is
not a GNN policy and does not use real KD accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .env import (
    Matching,
    Plan,
    SingleTargetEnv,
)
from .pool import ExpertPool, GROUP_ORDER
from .selection import (
    Selection,
    enumerate_target_first,
    ordered_capabilities,
    selection_from_nodes,
)


@dataclass(frozen=True)
class SearchOutcome:
    selection: Selection
    plan: Plan
    valid: bool
    rounds_used: int
    target_success: bool
    all_nodes_reach_target: bool
    execution_cost: int
    used_edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SearchSummary:
    required_capabilities: tuple[str, ...]
    budget: int
    rounds: int
    n_selections: int
    n_feasible: int
    n_by_target_group: dict[str, int]
    n_feasible_by_target_group: dict[str, int]
    first_feasible_by_target_group: dict[str, SearchOutcome]


def _ordered_actions(env: SingleTargetEnv) -> list[Matching]:
    """Prefer informative, larger matchings; empty action last."""
    actions = env.legal_actions()
    return sorted(actions, key=lambda a: (len(a) == 0, -len(a), a))


def find_plan(env: SingleTargetEnv) -> Plan | None:
    """DFS over the ideal environment; returns the first valid plan, or None."""
    # Early terminal check allows shorter plans (<= T) and the trivial r=1 case.
    if env.terminal_valid:
        return ()
    if env.remaining_rounds <= 0:
        return None

    def dfs(state: SingleTargetEnv, prefix: tuple[Matching, ...]) -> Plan | None:
        if state.terminal_valid:
            return prefix
        if state.remaining_rounds <= 0:
            return None
        for action in _ordered_actions(state):
            nxt = state.clone()
            nxt.step(action)
            found = dfs(nxt, prefix + (action,))
            if found is not None:
                return found
        return None

    return dfs(env.clone(), ())


def search_selection(
    selection: Selection,
    *,
    budget: int,
    rounds: int,
) -> SearchOutcome | None:
    env = SingleTargetEnv.from_selection(selection, budget=budget, rounds=rounds)
    plan = find_plan(env)
    if plan is None:
        return None
    info = env.run_plan(plan)
    if not info.valid:
        return None
    return SearchOutcome(
        selection=selection,
        plan=plan,
        valid=info.valid,
        rounds_used=info.rounds_used,
        target_success=info.target_success,
        all_nodes_reach_target=info.all_nodes_reach_target,
        execution_cost=info.execution_cost,
        used_edges=info.used_edges,
    )


def find_plan_for_nodes(
    pool: ExpertPool,
    capabilities: Sequence[str],
    nodes: Sequence[str],
    target: str,
    *,
    budget: int,
    rounds: int,
) -> SearchOutcome | None:
    selection = selection_from_nodes(pool, capabilities, nodes, target)
    return search_selection(selection, budget=budget, rounds=rounds)


def summarize_search(
    pool: ExpertPool,
    capabilities: Sequence[str],
    *,
    budget: int,
    rounds: int,
) -> SearchSummary:
    """Run the exhaustive search over all target-first selections."""
    caps = ordered_capabilities(capabilities)
    n_selections = 0
    n_feasible = 0
    n_by_target_group = {g: 0 for g in GROUP_ORDER}
    feasible_by_group = {g: 0 for g in GROUP_ORDER}
    first_by_group: dict[str, SearchOutcome] = {}

    for selection in enumerate_target_first(pool, capabilities):
        n_selections += 1
        group = selection.target_group
        n_by_target_group[group] += 1
        outcome = search_selection(selection, budget=budget, rounds=rounds)
        if outcome is not None:
            n_feasible += 1
            feasible_by_group[group] += 1
            first_by_group.setdefault(group, outcome)

    return SearchSummary(
        required_capabilities=caps,
        budget=int(budget),
        rounds=int(rounds),
        n_selections=n_selections,
        n_feasible=n_feasible,
        n_by_target_group=n_by_target_group,
        n_feasible_by_target_group=feasible_by_group,
        first_feasible_by_target_group=first_by_group,
    )


__all__ = [
    "SearchOutcome",
    "SearchSummary",
    "find_plan",
    "find_plan_for_nodes",
    "search_selection",
    "summarize_search",
]
