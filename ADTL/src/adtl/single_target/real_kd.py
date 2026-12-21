"""Real-KD adapter for the frozen v1 single-target model.

This module implements the *same structural action contract* as
``SingleTargetEnv`` (docs/24 A1-A7) but replaces ideal capability-set
propagation with actual teacher->student KD on selected experts:

  * target-first partner selection remains in ``selection.py``;
  * a round action is a directed matching; the target has no outgoing edge;
  * teacher knowledge is snapshotted at round start, so there is no
    same-round relay;
  * every edge transmits **all required capabilities currently known by the
    teacher** (known is tracked by a threshold on measured accuracy);
  * KD uses ``adtl.topology.ops.kd_transfer`` (real output-distribution KD and
    optional K-shot support for non-native capabilities);
  * target success in this adapter is the capability-level proxy: all
    required capabilities on the target have measured accuracy at least
    ``target_threshold``.  This is **not** the final CLEVR composite-task
    accuracy; final task evaluation must still go through E5 after a separate
    gate.

No network, GPU, or val-test access is performed by construction.  The
caller supplies already-loaded experts and sample dictionaries; local tests
use mock backbones and meta-train samples.  The environment takes ownership
of the supplied expert objects (it mutates them during KD and restores them
on reset); do not share one expert object between two active environments.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ..topology.evaluation import evaluate_samples
from ..topology.ops import kd_transfer
from .env import (
    DirectedEdge,
    IllegalAction,
    Matching,
    Plan,
    all_nodes_reach_target,
    enumerate_directed_matchings,
    is_acyclic,
    normalize_matching,
    normalize_plan,
)
from .pool import Expert
from .selection import Selection, ordered_capabilities


@dataclass(frozen=True)
class RealKDStepInfo:
    rounds_done: int
    action: Matching
    target_accuracy: dict[str, float]
    target_success: bool
    all_nodes_reach_target: bool
    terminal_valid: bool
    knowledge: dict[str, frozenset[str]]
    accuracy: dict[str, dict[str, float]]
    used_edges: tuple[DirectedEdge, ...]
    execution_cost: int
    transfer_results: tuple[dict, ...]
    elapsed_seconds: float


@dataclass(frozen=True)
class RealKDPlanInfo:
    plan: Plan
    rounds_used: int
    target_accuracy: dict[str, float]
    target_success: bool
    all_nodes_reach_target: bool
    terminal_valid: bool
    knowledge: dict[str, frozenset[str]]
    accuracy: dict[str, dict[str, float]]
    used_edges: tuple[DirectedEdge, ...]
    execution_cost: int
    transfer_results: tuple[dict, ...]


def _threshold_map(value: float | Mapping[str, float], capabilities: Sequence[str]) -> dict[str, float]:
    if isinstance(value, Mapping):
        default = float(value.get("default", 0.5))
        return {
            c: float(value.get(c, default)) for c in capabilities
        }
    return {c: float(value) for c in capabilities}


class RealKDSingleTargetEnv:
    """V1 action environment with real KD transitions.

    Parameters
    ----------
    selection:
        Frozen target-first selection (one expert per required group).
    experts:
        Mapping node id -> loaded expert object.  Must cover ``selection.nodes``.
    state_samples:
        Mapping capability -> labeled samples used to measure current accuracy.
        Only meta-train/val-dev samples should be supplied; val-test is never
        read here.
    probe_samples, support_samples:
        Unlabeled KD probe and optional K-shot support samples, keyed by
        capability.  Support is only used for non-native capabilities, as in
        the existing E3 KD operator.
    """

    def __init__(
        self,
        selection: Selection,
        experts: Mapping[str, Any],
        *,
        state_samples: Mapping[str, Sequence],
        probe_samples: Mapping[str, Sequence] | None = None,
        support_samples: Mapping[str, Sequence] | None = None,
        budget: int,
        rounds: int,
        kd_weight: float = 1.0,
        support_weight: float = 1.0,
        kd_steps: int = 1,
        probe_batch_size: int = 4,
        support_batch_size: int = 0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        temperature: float = 2.0,
        grad_clip: float = 1.0,
        scope: str = "head",
        device: str | torch.device = "cpu",
        seed: int = 0,
        known_threshold: float | Mapping[str, float] = 0.5,
        target_threshold: float | Mapping[str, float] = 0.5,
        reuse_allowed: bool = True,
    ) -> None:
        self.selection = selection
        self.nodes: tuple[str, ...] = selection.nodes
        self.target = selection.target
        self.required_capabilities = ordered_capabilities(
            selection.required_capabilities
        )
        if self.target not in self.nodes:
            raise ValueError("target 不在 selected nodes 中")
        self.budget = int(budget)
        self.rounds = int(rounds)
        if self.budget < 0 or self.rounds < 0:
            raise ValueError("budget/rounds 不能为负")
        self.reuse_allowed = bool(reuse_allowed)
        self.kd_weight = float(kd_weight)
        self.support_weight = float(support_weight)
        self.kd_steps = int(kd_steps)
        self.probe_batch_size = int(probe_batch_size)
        self.support_batch_size = int(support_batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.temperature = float(temperature)
        self.grad_clip = float(grad_clip)
        self.scope = str(scope)
        if self.scope not in ("head", "adapter", "full"):
            raise ValueError("scope 必须是 head|adapter|full")
        self.device = torch.device(device)
        self.seed = int(seed)
        self.known_threshold = _threshold_map(
            known_threshold, self.required_capabilities
        )
        self.target_threshold = _threshold_map(
            target_threshold, self.required_capabilities
        )
        self.native_capability = {
            n: Expert.from_node_id(n).native_capability for n in self.nodes
        }

        missing = [n for n in self.nodes if n not in experts]
        if missing:
            raise ValueError(f"experts 缺少节点: {missing}")
        self.experts = {n: experts[n] for n in self.nodes}
        for n, expert in self.experts.items():
            expert.to(self.device)
            expert.eval()
        self._initial_state = {
            n: {
                k: v.detach().cpu().clone()
                for k, v in self.experts[n].state_dict().items()
            }
            for n in self.nodes
        }

        # Samples are copied shallowly; callers must not mutate them.
        self.state_samples = {
            c: list(state_samples[c]) for c in self.required_capabilities
        }
        for c, samples in self.state_samples.items():
            if not samples:
                raise ValueError(f"state_samples[{c!r}] 为空")
            if any(getattr(s, "label", None) is None for s in samples):
                raise ValueError(f"state_samples[{c!r}] 必须是带标签样本")
        self.probe_samples = {
            c: list((probe_samples or {}).get(c, []))
            for c in self.required_capabilities
        }
        self.support_samples = {
            c: list((support_samples or {}).get(c, []))
            for c in self.required_capabilities
        }
        if self.kd_weight > 0:
            for c, samples in self.probe_samples.items():
                if not samples:
                    raise ValueError(f"kd_weight>0 但 probe_samples[{c!r}] 为空")
                if any(getattr(s, "label", None) is not None for s in samples):
                    raise ValueError(f"probe_samples[{c!r}] 必须无标签")
        if self.support_weight > 0 and self.support_batch_size:
            if self.support_batch_size < 0:
                raise ValueError("support_batch_size 不能为负")

        self._initial_q = self._measure_all()
        self.reset()

    # ------------------------------------------------------------------ #
    # state / reset
    # ------------------------------------------------------------------ #
    def _measure_all(self) -> dict[str, dict[str, float]]:
        q: dict[str, dict[str, float]] = {n: {} for n in self.nodes}
        for n in self.nodes:
            for c in self.required_capabilities:
                res = evaluate_samples(
                    self.experts[n],
                    c,
                    self.state_samples[c],
                    batch_size=self.probe_batch_size,
                    device=self.device,
                )
                q[n][c] = float(res["accuracy"])
        return q

    def reset(self) -> "RealKDSingleTargetEnv":
        for n in self.nodes:
            self.experts[n].load_state_dict(self._initial_state[n])
            self.experts[n].eval()
        self._q = {n: dict(self._initial_q[n]) for n in self.nodes}
        self._known = {
            n: {self.native_capability[n]} for n in self.nodes
        }
        self._used_edges: set[DirectedEdge] = set()
        self._executed_edges: list[Matching] = []
        self._rounds_done = 0
        self._execution_cost = 0
        self._last_transfer_results: list[dict] = []
        self._all_transfer_results: list[dict] = []
        return self

    @property
    def q(self) -> dict[str, dict[str, float]]:
        return {n: dict(v) for n, v in self._q.items()}

    @property
    def accuracy(self) -> dict[str, dict[str, float]]:
        return self.q

    @property
    def knowledge(self) -> dict[str, frozenset[str]]:
        return {n: frozenset(self._known[n]) for n in self.nodes}

    def knows(self, node: str, capability: str) -> bool:
        return capability in self._known[str(node)]

    @property
    def target_accuracy(self) -> dict[str, float]:
        return dict(self._q[self.target])

    @property
    def target_mastery_fraction(self) -> float:
        return sum(
            1
            for c in self.required_capabilities
            if self._q[self.target][c] >= self.target_threshold[c]
        ) / len(self.required_capabilities)

    @property
    def target_success(self) -> bool:
        return all(
            self._q[self.target][c] >= self.target_threshold[c]
            for c in self.required_capabilities
        )

    @property
    def all_nodes_reach_target(self) -> bool:
        return all_nodes_reach_target(self.nodes, self._used_edges, self.target)

    @property
    def terminal_valid(self) -> bool:
        return self.target_success and self.all_nodes_reach_target

    @property
    def rounds_done(self) -> int:
        return self._rounds_done

    @property
    def remaining_rounds(self) -> int:
        return self.rounds - self._rounds_done

    @property
    def B(self) -> int:
        return self.budget

    @property
    def T(self) -> int:
        return self.rounds

    @property
    def used_edges(self) -> tuple[DirectedEdge, ...]:
        return tuple(sorted(self._used_edges))

    @property
    def executed_edges(self) -> tuple[Matching, ...]:
        return tuple(self._executed_edges)

    @property
    def execution_cost(self) -> int:
        return self._execution_cost

    def state(self) -> dict:
        return {
            "rounds_done": self._rounds_done,
            "B": self.budget,
            "T": self.rounds,
            "remaining_rounds": self.remaining_rounds,
            "target": self.target,
            "target_accuracy": self.target_accuracy,
            "target_success": self.target_success,
            "target_mastery_fraction": self.target_mastery_fraction,
            "knowledge": {
                n: sorted(self._known[n]) for n in self.nodes
            },
            "accuracy": self.q,
            "used_edges": [list(e) for e in self.used_edges],
            "execution_cost": self.execution_cost,
            "all_nodes_reach_target": self.all_nodes_reach_target,
            "terminal_valid": self.terminal_valid,
        }

    # ------------------------------------------------------------------ #
    # actions
    # ------------------------------------------------------------------ #
    def legal_actions(self) -> list[Matching]:
        if self._rounds_done >= self.rounds:
            return []
        out: list[Matching] = []
        for action in enumerate_directed_matchings(self.nodes, target=self.target):
            if not self.reuse_allowed and any(e in self._used_edges for e in action):
                continue
            after = self._used_edges | set(action)
            if len(after) > self.budget:
                continue
            if not is_acyclic(self.nodes, after):
                continue
            out.append(action)
        return out

    def is_legal(self, action) -> bool:
        try:
            normalized = normalize_matching(action)
        except ValueError:
            return False
        return normalized in self.legal_actions()

    def _check_action(self, action) -> Matching:
        if self._rounds_done >= self.rounds:
            raise IllegalAction("已达到最大轮数 T")
        normalized = normalize_matching(action)
        if normalized not in self.legal_actions():
            raise IllegalAction(
                f"非法动作 {normalized}；检查 target 不能教、匹配、预算 B、"
                "复用策略和累计图无环约束"
            )
        return normalized

    def step(self, action) -> RealKDStepInfo:
        t0 = time.perf_counter()
        normalized = self._check_action(action)
        round_no = self._rounds_done + 1
        start_known = {n: set(self._known[n]) for n in self.nodes}

        # Execute all transfers using the round-start known sets.  Since a
        # directed matching makes each node incident to at most one edge, no
        # node is both teacher and student in this round; the snapshot rule
        # nevertheless keeps the no-same-round-relay contract explicit.
        transfer_results: list[dict] = []
        affected: dict[str, set[str]] = {}
        for u, v in normalized:
            target_caps = [
                c for c in self.required_capabilities if c in start_known[u]
            ]
            for c in target_caps:
                support = (
                    self.support_samples.get(c, [])
                    if c != self.native_capability[v]
                    else []
                )
                res = kd_transfer(
                    self.experts[u],
                    self.experts[v],
                    c,
                    self.probe_samples.get(c, []) if self.kd_weight > 0 else [],
                    support,
                    teacher_id=u,
                    student_id=v,
                    kd_weight=self.kd_weight,
                    support_weight=self.support_weight,
                    kd_steps=self.kd_steps,
                    probe_batch_size=self.probe_batch_size,
                    support_batch_size=self.support_batch_size,
                    lr=self.lr,
                    weight_decay=self.weight_decay,
                    temperature=self.temperature,
                    scope=self.scope,
                    device=self.device,
                    seed=self.seed + 100003 * round_no + 7919 * len(transfer_results),
                    grad_clip=self.grad_clip,
                )
                transfer_results.append(res)
                if int(res.get("steps", 0)) > 0:
                    affected.setdefault(v, set()).add(c)

        # Measure affected students.  Head scope only changes the trained
        # capability heads; adapter/full may affect other capabilities too.
        for n, trained in affected.items():
            eval_caps = (
                trained
                if self.scope == "head"
                else set(self.required_capabilities)
            )
            for c in eval_caps:
                res = evaluate_samples(
                    self.experts[n],
                    c,
                    self.state_samples[c],
                    batch_size=self.probe_batch_size,
                    device=self.device,
                )
                self._q[n][c] = float(res["accuracy"])
                if self._q[n][c] >= self.known_threshold[c]:
                    self._known[n].add(c)
                else:
                    self._known[n].discard(c)

        self._used_edges.update(normalized)
        self._executed_edges.append(normalized)
        self._execution_cost += len(normalized)
        self._rounds_done += 1
        self._last_transfer_results = transfer_results
        self._all_transfer_results.extend(transfer_results)
        info = RealKDStepInfo(
            rounds_done=self._rounds_done,
            action=normalized,
            target_accuracy=self.target_accuracy,
            target_success=self.target_success,
            all_nodes_reach_target=self.all_nodes_reach_target,
            terminal_valid=self.terminal_valid,
            knowledge=self.knowledge,
            accuracy=self.q,
            used_edges=self.used_edges,
            execution_cost=self.execution_cost,
            transfer_results=tuple(transfer_results),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
        )
        return info

    def run_plan(self, plan: Plan | Sequence, *, reset: bool = True) -> RealKDPlanInfo:
        if reset:
            self.reset()
        normalized = normalize_plan(plan)
        if len(normalized) > self.rounds:
            raise ValueError(f"plan 长度 {len(normalized)} 超过 T={self.rounds}")
        for action in normalized:
            self.step(action)
        return RealKDPlanInfo(
            plan=normalized,
            rounds_used=self._rounds_done,
            target_accuracy=self.target_accuracy,
            target_success=self.target_success,
            all_nodes_reach_target=self.all_nodes_reach_target,
            terminal_valid=self.terminal_valid,
            knowledge=self.knowledge,
            accuracy=self.q,
            used_edges=self.used_edges,
            execution_cost=self.execution_cost,
            transfer_results=tuple(self._all_transfer_results),
        )


def save_adapted_target(
    env: RealKDSingleTargetEnv,
    save_dir: str | Path,
    *,
    meta: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Save the final adapted target as a standard ``CapabilityExpert`` checkpoint.

    Layout: ``<save_dir>/<target>/model.pt`` + ``meta.json`` (via
    ``adtl.model.save_checkpoint``).  The target is ``env.experts[env.target]``
    **after** the plan has been executed; nothing in the KD environment is
    modified.  Every required traceability field is written explicitly:

    * ``node`` / ``target``: the target node id (e.g. ``D-count-large``);
    * ``run`` / ``run_id``: caller-supplied run identifier;
    * ``seed``: training seed used by the KD environment;
    * ``state_partition`` (+ limits/seeds): where the state q was measured;
    * ``final_target_q``: final target capability accuracies (capability proxy);
    * ``initial_target_q`` / ``target_success`` / ``plan`` / ``sources`` /
      ``kd`` / ``mock_backbone``: provenance from the gate.

    ``meta`` must contain ``run_id`` (or ``run``) and ``state_partition``; the
    env-derived fields overwrite any conflicting values.  Existing checkpoints
    are never overwritten unless ``overwrite=True`` (the gate exposes
    ``--overwrite-target``).
    """
    from ..model import save_checkpoint
    from ..pool import sha256_file

    target = env.target
    target_dir = Path(save_dir) / target
    ckpt_path = target_dir / "model.pt"
    if ckpt_path.exists() and not overwrite:
        raise FileExistsError(
            f"adapted target checkpoint 已存在: {ckpt_path}；如确认覆盖请传 overwrite=True / --overwrite-target"
        )

    meta_out = dict(meta or {})
    run_id = meta_out.get("run_id") or meta_out.get("run")
    if not run_id:
        raise ValueError(
            "save_adapted_target 需要 meta['run_id']（或 meta['run']）用于追溯"
        )
    if "state_partition" not in meta_out:
        raise ValueError("save_adapted_target 需要 meta['state_partition']")
    expert_model = env.experts[target]
    model_cfg = getattr(expert_model, "model_cfg", {}) or {}
    meta_out.update(
        {
            "schema_version": int(meta_out.get("schema_version", 1)),
            "phase": "v1_real_kd_adapted_target",
            "checkpoint_role": "v1_adapted_target",
            "node": target,
            "target": target,
            "native_capability": env.native_capability[target],
            "run_id": str(run_id),
            "run": str(run_id),
            "seed": int(env.seed),
            "required_capabilities": list(env.required_capabilities),
            "selected_nodes": list(env.nodes),
            "target_threshold": {c: float(v) for c, v in env.target_threshold.items()},
            "known_threshold": {c: float(v) for c, v in env.known_threshold.items()},
            "final_target_q": {c: float(v) for c, v in env.target_accuracy.items()},
            "final_target_accuracy": {
                c: float(v) for c, v in env.target_accuracy.items()
            },
            "target_success": bool(env.target_success),
            "terminal_valid": bool(env.terminal_valid),
            "all_nodes_reach_target": bool(env.all_nodes_reach_target),
            "final_known": {n: sorted(env.knowledge[n]) for n in env.nodes},
            "mock_backbone": bool(
                meta_out.get(
                    "mock_backbone", bool(model_cfg.get("mock_backbone", False))
                )
            ),
            "created_at": meta_out.get("created_at")
            or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": (
                "Adapted target from a v1 real-KD plan (standard four-head "
                "CapabilityExpert). Capability-level proxy only; E5 composite-task "
                "evaluation is a separate step. No val-test; derived boxes and "
                "size/material are oracle context as in E5."
            ),
        }
    )
    for key in (
        "node",
        "target",
        "run",
        "run_id",
        "seed",
        "state_partition",
        "final_target_q",
    ):
        if key not in meta_out:
            raise ValueError(f"save_adapted_target meta 缺少必需字段 {key!r}")

    saved_path = save_checkpoint(ckpt_path, expert_model, meta_out)
    sha = sha256_file(saved_path)
    meta_path = saved_path.with_name("meta.json")
    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    saved_meta["checkpoint"] = str(saved_path)
    saved_meta["checkpoint_sha256"] = sha
    saved_meta["checkpoint_bytes"] = saved_path.stat().st_size
    meta_path.write_text(
        json.dumps(saved_meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "enabled": True,
        "node": target,
        "checkpoint": str(saved_path),
        "meta": str(meta_path),
        "dir": str(target_dir),
        "checkpoint_sha256": sha,
        "checkpoint_bytes": saved_path.stat().st_size,
        "final_target_q": dict(saved_meta["final_target_q"]),
        "target_success": bool(saved_meta["target_success"]),
    }


def prepare_real_kd_samples(
    required_capabilities: Sequence[str],
    *,
    probe_limit: int = 8,
    state_limit: int = 8,
    support_k: int = 0,
    episode_seed: int = 0,
    probe_seed: int = 0,
    state_partition: str = "meta-train",
) -> dict[str, dict[str, list]]:
    """Load local meta-train/probe/support samples for the real-KD adapter.

    Only meta-train or val-dev is allowed for labeled samples; val-test/test is
    never loaded.  Support K>0 reads the frozen K-shot episodes (support split).
    """
    from ..data import load_k_shot_episode
    from ..topology.probe import build_probe_samples, load_labeled_samples

    caps = ordered_capabilities(required_capabilities)
    if state_partition not in ("meta-train", "val-dev"):
        raise ValueError(
            "state_partition 只允许 meta-train/val-dev；不允许 val-test/test"
        )
    state = {
        c: load_labeled_samples(
            c,
            state_partition,
            limit=state_limit,
            seed=episode_seed,
        )
        for c in caps
    }
    probe = {
        c: build_probe_samples(
            c,
            limit=probe_limit,
            seed=probe_seed,
        )
        for c in caps
    }
    support: dict[str, list] = {}
    if support_k > 0:
        for c in caps:
            _meta, samples = load_k_shot_episode(
                capability=c,
                K=support_k,
                seed=episode_seed,
            )
            support[c] = list(samples)
    return {"state": state, "probe": probe, "support": support}


__all__ = [
    "RealKDPlanInfo",
    "RealKDStepInfo",
    "RealKDSingleTargetEnv",
    "prepare_real_kd_samples",
    "save_adapted_target",
]
