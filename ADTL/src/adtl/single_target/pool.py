"""V1 single-target model: frozen expert pool definition.

The v1 route is frozen in docs/24. This module deliberately only defines the
12-node pool and its group/capability mapping; it does not read datasets,
checkpoints, or model registry.

Node ids follow the project convention::

    {group}-{capability}-{scale}
    e.g. A-color-small, B-shape-medium, C-spatial-large

Twelve experts = four groups (A/B/C/D) x three scales (small/medium/large).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..labels import CAPABILITIES

GROUP_ORDER = ("A", "B", "C", "D")
SCALE_ORDER = ("small", "medium", "large")
GROUP_TO_CAPABILITY = {
    "A": "color",
    "B": "shape",
    "C": "spatial",
    "D": "count",
}
CAPABILITY_TO_GROUP = {v: k for k, v in GROUP_TO_CAPABILITY.items()}


class PoolError(ValueError):
    """Invalid expert id/pool definition."""


@dataclass(frozen=True)
class Expert:
    node: str
    group: str
    capability: str
    scale: str

    @classmethod
    def from_node_id(cls, node_id: str) -> "Expert":
        parts = str(node_id).split("-")
        if len(parts) != 3:
            raise PoolError(
                f"node id 必须形如 {{A-D}}-{{capability}}-{{small|medium|large}}，收到 {node_id!r}"
            )
        group, capability, scale = parts
        if group not in GROUP_ORDER:
            raise PoolError(f"未知组 {group!r}；允许 {GROUP_ORDER}")
        expected_cap = GROUP_TO_CAPABILITY[group]
        if capability != expected_cap:
            raise PoolError(
                f"组 {group} 的 capability 必须是 {expected_cap!r}，收到 {capability!r}"
            )
        if capability not in CAPABILITIES:
            raise PoolError(f"未知能力 {capability!r}")
        if scale not in SCALE_ORDER:
            raise PoolError(f"未知档位 {scale!r}；允许 {SCALE_ORDER}")
        return cls(node=str(node_id), group=group, capability=capability, scale=scale)

    @property
    def native_capability(self) -> str:
        return self.capability


class ExpertPool:
    """A set of experts, normally the frozen 4 groups x 3 scales pool."""

    def __init__(self, experts: Iterable[Expert]):
        items = tuple(experts)
        if not items:
            raise PoolError("专家池为空")
        by_node: dict[str, Expert] = {}
        by_group: dict[str, list[Expert]] = {g: [] for g in GROUP_ORDER}
        for expert in items:
            if expert.node in by_node:
                raise PoolError(f"节点重复: {expert.node}")
            parsed = Expert.from_node_id(expert.node)
            if (parsed.group, parsed.capability, parsed.scale) != (
                expert.group,
                expert.capability,
                expert.scale,
            ):
                raise PoolError(f"专家字段与 node id 不一致: {expert}")
            by_node[expert.node] = expert
            by_group[expert.group].append(expert)
        self.experts: tuple[Expert, ...] = tuple(
            sorted(items, key=lambda e: (GROUP_ORDER.index(e.group), SCALE_ORDER.index(e.scale)))
        )
        self.by_node = by_node
        self.by_group = {
            g: tuple(sorted(v, key=lambda e: SCALE_ORDER.index(e.scale)))
            for g, v in by_group.items()
            if v
        }

    @classmethod
    def default(cls) -> "ExpertPool":
        """The frozen 12-node pool: 4 groups x 3 scales."""
        return cls(
            Expert.from_node_id(f"{group}-{GROUP_TO_CAPABILITY[group]}-{scale}")
            for group in GROUP_ORDER
            for scale in SCALE_ORDER
        )

    def expert(self, node: str) -> Expert:
        try:
            return self.by_node[str(node)]
        except KeyError as exc:
            raise PoolError(f"未知专家节点 {node!r}") from exc

    def nodes(self, groups: Iterable[str] | None = None) -> tuple[str, ...]:
        if groups is None:
            return tuple(e.node for e in self.experts)
        wanted = tuple(groups)
        unknown = [g for g in wanted if g not in self.by_group]
        if unknown:
            raise PoolError(f"未知/空组: {unknown}")
        return tuple(e.node for g in wanted for e in self.by_group[g])

    def candidates(self, groups: Iterable[str]) -> tuple[Expert, ...]:
        wanted = tuple(groups)
        unknown = [g for g in wanted if g not in self.by_group]
        if unknown:
            raise PoolError(f"未知/空组: {unknown}")
        return tuple(e for g in wanted for e in self.by_group[g])


def native_capability(node: str) -> str:
    return Expert.from_node_id(node).native_capability


__all__ = [
    "CAPABILITY_TO_GROUP",
    "Expert",
    "ExpertPool",
    "GROUP_ORDER",
    "GROUP_TO_CAPABILITY",
    "PoolError",
    "SCALE_ORDER",
    "native_capability",
]
