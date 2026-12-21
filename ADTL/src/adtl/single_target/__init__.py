"""V1 single-target model (target-first selection + directed convergence).

Frozen route and assumptions: docs/24 (and docs/22/23).
"""
from .baselines import GraphBaselineOutcome, graph_baseline
from .env import (
    DirectedEdge,
    IllegalAction,
    Matching,
    Plan,
    PlanInfo,
    SingleTargetEnv,
    StateError,
    StepInfo,
)
from .graph import (
    GraphError,
    best_edmonds_plan,
    best_schedulable_tree,
    enumerate_in_arborescences,
    max_weight_in_arborescence,
    schedule_arborescence,
    weighted_directed_matching,
)
from .pool import Expert, ExpertPool, GROUP_ORDER, GROUP_TO_CAPABILITY
from .search import SearchOutcome, SearchSummary, find_plan_for_nodes, summarize_search
from .selection import (
    Selection,
    SelectionError,
    enumerate_target_first,
    selection_from_nodes,
)
from .synthetic import (
    SyntheticModelError,
    SyntheticOracleOutcome,
    SyntheticPlanMetrics,
    SyntheticTransferModel,
    evaluate_synthetic_plan,
    random_synthetic_model,
    static_synthetic_graph_weights,
    synthetic_oracle,
)

__all__ = [
    "DirectedEdge",
    "Expert",
    "ExpertPool",
    "GROUP_ORDER",
    "GROUP_TO_CAPABILITY",
    "GraphBaselineOutcome",
    "GraphError",
    "IllegalAction",
    "Matching",
    "Plan",
    "PlanInfo",
    "SearchOutcome",
    "SearchSummary",
    "Selection",
    "SelectionError",
    "SingleTargetEnv",
    "StateError",
    "StepInfo",
    "SyntheticModelError",
    "SyntheticOracleOutcome",
    "SyntheticPlanMetrics",
    "SyntheticTransferModel",
    "best_edmonds_plan",
    "best_schedulable_tree",
    "enumerate_in_arborescences",
    "enumerate_target_first",
    "evaluate_synthetic_plan",
    "find_plan_for_nodes",
    "graph_baseline",
    "max_weight_in_arborescence",
    "random_synthetic_model",
    "schedule_arborescence",
    "selection_from_nodes",
    "static_synthetic_graph_weights",
    "summarize_search",
    "synthetic_oracle",
    "weighted_directed_matching",
]
