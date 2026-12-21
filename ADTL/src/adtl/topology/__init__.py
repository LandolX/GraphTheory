"""ADTL E3：静态拓扑蒸馏（plans / probe / ops / env / export）。

与 E1/E2 共用 CapabilityExpert 统一四头接口与 KD 损失；E4 控制器直接使用 TopologyEnv；
E5 使用 train_distill 导出的 expert-pool manifest 做 P-A/P-B。
"""
from .env import DEFAULT_NODES, TopologyEnv
from .export import save_experts
from .ops import kd_transfer
from .plans import (
    PlanError,
    baseline_feasibility,
    cumulative_edges,
    enumerate_matchings,
    is_connected,
    legal_matchings,
    normalize_matching,
    normalize_plan,
    plan_from_payload,
    plan_to_lists,
    static_plan,
    validate_plan,
)
from .probe import build_probe_samples, load_labeled_samples, load_probe_objects

__all__ = [
    "TopologyEnv",
    "DEFAULT_NODES",
    "save_experts",
    "kd_transfer",
    "PlanError",
    "baseline_feasibility",
    "cumulative_edges",
    "enumerate_matchings",
    "is_connected",
    "legal_matchings",
    "normalize_matching",
    "normalize_plan",
    "plan_from_payload",
    "plan_to_lists",
    "static_plan",
    "validate_plan",
    "build_probe_samples",
    "load_labeled_samples",
    "load_probe_objects",
]
