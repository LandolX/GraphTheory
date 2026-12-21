"""V1 target-first selection over the frozen expert pool.

Frozen rules:
  - a task requires a capability set R(t);
  - one participant is selected from each required capability group;
  - the target v* is selected first from all candidates in required groups;
  - the target's own group uses v*; every other required group selects one.

The order below is a target-first enumeration. It produces exactly the same
legal sets as "choose one per group, then choose a target in the set", but
groups candidates by target first. For R(t)=all four capabilities this is
12 * 3^3 = 324 combinations.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterator, Sequence

from ..labels import CAPABILITIES
from .pool import (
    CAPABILITY_TO_GROUP,
    Expert,
    ExpertPool,
    GROUP_ORDER,
    GROUP_TO_CAPABILITY,
)


class SelectionError(ValueError):
    """Invalid capability set or participant selection."""


def required_groups(capabilities: Sequence[str]) -> tuple[str, ...]:
    caps = tuple(dict.fromkeys(str(c) for c in capabilities))
    unknown = [c for c in caps if c not in CAPABILITIES]
    if unknown:
        raise SelectionError(f"未知能力 {unknown}；允许 {CAPABILITIES}")
    if not caps:
        raise SelectionError("R(t) 不能为空")
    wanted = set(caps)
    return tuple(g for g in GROUP_ORDER if GROUP_TO_CAPABILITY[g] in wanted)


def ordered_capabilities(capabilities: Sequence[str]) -> tuple[str, ...]:
    groups = required_groups(capabilities)
    return tuple(GROUP_TO_CAPABILITY[g] for g in groups)


@dataclass(frozen=True)
class Selection:
    """A target and one selected expert per required capability group."""

    target: str
    target_group: str
    members: tuple[tuple[str, str], ...]  # ((group, node), ...), group order
    required_capabilities: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.target:
            raise SelectionError("必须指定 target")
        if not self.members:
            raise SelectionError("members 不能为空")
        if not self.required_capabilities:
            raise SelectionError("required_capabilities 不能为空")

        expected_groups = required_groups(self.required_capabilities)
        if tuple(self.required_capabilities) != ordered_capabilities(
            self.required_capabilities
        ):
            raise SelectionError(
                "required_capabilities 必须按组序 A/B/C/D 排列且不重复"
            )
        if self.target_group not in expected_groups:
            raise SelectionError(
                f"target_group={self.target_group!r} 不在必需组 {expected_groups}"
            )
        groups = tuple(g for g, _ in self.members)
        if groups != expected_groups:
            raise SelectionError(
                f"必须每个必需组恰选 1 人且按组序排列；期望 {expected_groups}，实际 {groups}"
            )
        selected_nodes = [node for _, node in self.members]
        if len(set(selected_nodes)) != len(selected_nodes):
            raise SelectionError("同一节点不能在多个组出现")
        target_members = [node for g, node in self.members if g == self.target_group]
        if target_members != [self.target]:
            raise SelectionError(
                f"目标组 {self.target_group} 的参与者必须是 target={self.target!r}，"
                f"实际 {target_members}"
            )
        for group, node in self.members:
            try:
                expert = Expert.from_node_id(node)
            except ValueError as exc:
                raise SelectionError(str(exc)) from exc
            if expert.group != group:
                raise SelectionError(f"节点 {node!r} 实际属于 {expert.group} 组")

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(node for _, node in self.members)

    @property
    def group_map(self) -> dict[str, str]:
        return dict(self.members)

    @property
    def n(self) -> int:
        return len(self.members)

    def __str__(self) -> str:
        return (
            f"target={self.target}; members="
            + ", ".join(f"{g}:{n}" for g, n in self.members)
        )


def target_candidates(pool: ExpertPool, capabilities: Sequence[str]) -> tuple[Expert, ...]:
    """All experts in the required groups, in target-head order."""
    groups = required_groups(capabilities)
    out: list[Expert] = []
    for group in groups:
        out.extend(pool.by_group[group])
    return tuple(out)


def enumerate_target_first(
    pool: ExpertPool, capabilities: Sequence[str]
) -> Iterator[Selection]:
    """Enumerate target-first selections.

    For a task with r required groups the count is r * 3^r (base pool):
      r=1 -> 3; r=2 -> 18; r=3 -> 81; r=4 -> 324.
    """
    groups = required_groups(capabilities)
    caps = ordered_capabilities(capabilities)
    for target_group in groups:
        other_groups = tuple(g for g in groups if g != target_group)
        for target_expert in pool.by_group[target_group]:
            choices = [pool.by_group[g] for g in other_groups]
            for others in product(*choices):
                group_members: dict[str, str] = {target_group: target_expert.node}
                for expert in others:
                    group_members[expert.group] = expert.node
                members = tuple((g, group_members[g]) for g in groups)
                yield Selection(
                    target=target_expert.node,
                    target_group=target_group,
                    members=members,
                    required_capabilities=caps,
                )


def selection_count(pool: ExpertPool, capabilities: Sequence[str]) -> int:
    return sum(1 for _ in enumerate_target_first(pool, capabilities))


def selection_from_nodes(
    pool: ExpertPool,
    capabilities: Sequence[str],
    nodes: Sequence[str],
    target: str,
) -> Selection:
    """Build and validate a given selection (useful for the 4-node examples)."""
    groups = required_groups(capabilities)
    caps = ordered_capabilities(capabilities)
    by_group: dict[str, str] = {}
    for node in nodes:
        expert = pool.expert(node)
        if expert.group not in groups:
            raise SelectionError(f"节点 {node!r} 不属于必需组 {groups}")
        if expert.group in by_group:
            raise SelectionError(f"组 {expert.group} 被选中多人; 收到 {nodes}")
        by_group[expert.group] = node
    missing = [g for g in groups if g not in by_group]
    if missing:
        raise SelectionError(f"缺少必需组 {missing} 的参与者")
    target_expert = pool.expert(target)
    if target_expert.group not in by_group:
        raise SelectionError(f"target {target!r} 不在选中集合")
    if by_group[target_expert.group] != target:
        raise SelectionError(f"target {target!r} 不是其组的参与者")
    return Selection(
        target=target,
        target_group=target_expert.group,
        members=tuple((g, by_group[g]) for g in groups),
        required_capabilities=caps,
    )


__all__ = [
    "CAPABILITY_TO_GROUP",
    "Selection",
    "SelectionError",
    "enumerate_target_first",
    "ordered_capabilities",
    "required_groups",
    "selection_count",
    "selection_from_nodes",
    "target_candidates",
]
