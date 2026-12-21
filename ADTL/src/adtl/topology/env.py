"""E3 静态拓扑蒸馏环境（TopologyEnv）与静态 baseline 执行接口。

公开契约（也见 docs/16；E4 控制器直接使用）：
    env = TopologyEnv.from_expert_pool(pool_manifest, nodes=[...], budget=3, rounds=2,
                                       state_samples=..., final_eval_samples=...)
或  env = TopologyEnv(nodes=[{"id": "A-color-small", "checkpoint": "..."} | {"id": "...", "mock": True}, ...], ...)
    env.reset() -> state/info dict
    env.legal_actions() -> list[matching]，matching = tuple of undirected pairs ((u,v),...)
    env.step(matching) -> info
    env.run_plan(plan, reset=True, evaluate_final=False) -> info
    env.final_evaluate() -> dict
    env.state() / env.snapshot()

语义：
  - 固定专家集合 S = env.nodes；required_capabilities 决定 KD/奖励/覆盖口径（默认四能力全要）。
  - 每轮 action 是匹配；累计不同边 ≤ B（budget=None 时 unbounded，仅用于 complete 上界）；
    connectivity_required=True 时终局 S 必须连通；legal_actions 是硬掩码（含终局可完成性）。
  - 边无向互学；teacher 只教自己 known 的能力。初始 known 仅各节点 native 能力；
    学生经边训练后在 state_samples 上达到 known_threshold 才被标记 known（避免随机头乱教）。
  - 每条有向能力迁移 u→v（c∈known[u]）执行：
        loss = kd_weight * 输出分布KD(c, teacher u -> student v, 无标注 probe)
             + support_weight * K-shot support 监督(c, student v 的 support 标签)
    support 仅用于非本域能力（c != student.native）；support_k=0 或 support_weight=0 为纯 probe KD；
    kd_weight=0 且 support_k>0 为 K-shot-only（无 teacher 前向；边仍决定哪些能力可迁移）。
    **无 edge 时学生不获得/不训练任何非本域能力**。
  - state 指标来源默认 meta-train（带标签）；final_evaluate 默认 val-dev；不使用 val-test/test。
    E4 可传 state_samples/final_eval_samples（如 meta-train 内部图像区间划分）。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from ..config import ADTL_ROOT, CHECKPOINTS_E1, get_node_config, rel_to_root, resolve_path
from ..data import Sample
from ..labels import CAPABILITIES, DOMAIN_TO_CAPABILITY
from ..model import build_expert_from_node, load_checkpoint
from ..pool import load_pool_manifest
from .evaluation import evaluate_samples, metric_accuracy
from .ops import kd_transfer
from .plans import (
    PlanError,
    cumulative_edges,
    degree_map,
    is_connected,
    legal_matchings,
    normalize_matching,
    normalize_plan,
    plan_to_lists,
    validate_matching_action,
    validate_plan,
)
from .probe import build_probe_samples, load_labeled_samples

DEFAULT_NODES = ["A-color-medium", "B-shape-medium", "C-spatial-medium", "D-count-medium"]


def _parse_scale_tier(node_id: str) -> str:
    for tier in ("small", "medium", "large"):
        if str(node_id).endswith("-" + tier) or str(node_id).endswith("_" + tier):
            return tier
    return "unknown"


def _node_spec_id(spec: Any) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, Mapping):
        nid = spec.get("id", spec.get("node"))
        if nid is None:
            raise ValueError(f"node spec 缺少 id: {spec!r}")
        return str(nid)
    raise ValueError(f"node spec 应为 str 或 dict，实际 {spec!r}")


class TopologyEnv:
    def __init__(
        self,
        nodes: Sequence[Any],
        required_capabilities: Sequence[str] = CAPABILITIES,
        budget: int | None = 3,
        rounds: int = 2,
        *,
        state_samples: Mapping[str, Sequence[Sample]] | None = None,
        final_eval_samples: Mapping[str, Sequence[Sample]] | None = None,
        probe_samples: Mapping[str, Sequence[Sample]] | None = None,
        support_samples: Mapping[str, Sequence[Sample]] | None = None,
        kd_scope: str = "head",
        kd_weight: float = 1.0,
        support_weight: float = 1.0,
        support_k: int = 4,
        episode_seed: int = 0,
        kd_steps: int = 1,
        batch_size: int = 4,
        support_batch_size: int = 0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        temperature: float = 2.0,
        grad_clip: float = 1.0,
        probe_limit: int = 8,
        state_limit: int = 8,
        final_limit: int = 16,
        state_partition: str = "meta-train",
        final_partition: str = "val-dev",
        known_threshold: float | Mapping[str, float] = 0.5,
        retrain_known: bool = True,
        retrain_margin: float = 0.0,
        connectivity_required: bool = True,
        reuse_allowed: bool = True,
        reward_mode: str = "accuracy_delta",
        edge_cost: float = 0.0,
        device: str | torch.device = "cpu",
        seed: int = 0,
        compute_initial_final_eval: bool = False,
        final_eval_batch_size: int = 8,
        log: Callable[[str], None] | None = None,
        verbose: bool = False,
        node_sources: Mapping[str, dict] | None = None,
    ):
        self.required_capabilities = list(required_capabilities)
        if not self.required_capabilities or any(c not in CAPABILITIES for c in self.required_capabilities):
            raise ValueError(f"required_capabilities 必须是 {CAPABILITIES} 的非空子集，实际 {required_capabilities}")
        if len(set(self.required_capabilities)) != len(self.required_capabilities):
            raise ValueError("required_capabilities 含重复")
        if kd_scope not in ("head", "adapter", "full"):
            raise ValueError(f"kd_scope 必须是 head|adapter|full，实际 {kd_scope!r}")
        if budget is not None and int(budget) < 0:
            raise ValueError("budget 必须 ≥0 或 None")
        if int(rounds) < 0:
            raise ValueError("rounds 必须 ≥0")
        if reward_mode not in ("accuracy_delta", "accuracy", "coverage_delta", "coverage", "composite", "terminal"):
            raise ValueError(f"未知 reward_mode {reward_mode!r}")
        if support_k not in (0, 1, 2, 4, 8, 16):
            raise ValueError(f"support_k 必须是 0|1|2|4|8|16（0=纯 probe KD），实际 {support_k}")
        self.budget = None if budget is None else int(budget)
        self.rounds = int(rounds)
        self.kd_scope = kd_scope
        self.kd_weight = float(kd_weight)
        self.support_weight = float(support_weight)
        self.support_k = int(support_k)
        self.episode_seed = int(episode_seed)
        self.kd_steps = int(kd_steps)
        self.batch_size = int(batch_size)
        self.support_batch_size = int(support_batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.temperature = float(temperature)
        self.grad_clip = float(grad_clip)
        self.probe_limit = int(probe_limit)
        self.state_limit = int(state_limit)
        self.final_limit = int(final_limit)
        self.state_partition = state_partition
        self.final_partition = final_partition
        if isinstance(known_threshold, Mapping):
            self.threshold_by_cap = {c: float(known_threshold.get(c, known_threshold.get("default", 0.5))) for c in CAPABILITIES}
        else:
            self.threshold_by_cap = {c: float(known_threshold) for c in CAPABILITIES}
        self.retrain_known = bool(retrain_known)
        self.retrain_margin = float(retrain_margin)
        self.connectivity_required = bool(connectivity_required)
        self.reuse_allowed = bool(reuse_allowed)
        self.reward_mode = reward_mode
        self.edge_cost = float(edge_cost)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.compute_initial_final_eval = bool(compute_initial_final_eval)
        self.final_eval_batch_size = int(final_eval_batch_size)
        self._log = log or (lambda s: None)
        self.verbose = bool(verbose)

        # ---------- 加载节点（checkpoint / mock init） ----------
        self.node_meta: dict[str, dict] = {}
        self.experts: dict[str, Any] = {}
        node_specs = list(nodes)
        if not node_specs:
            raise ValueError("nodes 不能为空")
        self.nodes = [_node_spec_id(s) for s in node_specs]
        if len(set(self.nodes)) != len(self.nodes):
            raise ValueError(f"nodes 含重复 id: {self.nodes}")
        for spec_idx, spec in enumerate(node_specs):
            nid = _node_spec_id(spec)
            spec_d = spec if isinstance(spec, Mapping) else {"id": nid}
            ckpt = spec_d.get("checkpoint")
            mock = bool(spec_d.get("mock", False))
            source = "mock_init" if mock and not ckpt else "checkpoint"
            if ckpt is None and not mock:
                # 默认 e1-smoke checkpoint（若存在）
                cand = CHECKPOINTS_E1 / nid / "model.pt"
                if cand.is_file():
                    ckpt = cand
                else:
                    source = "init"
            if ckpt is not None:
                # checkpoint 优先；即使该 checkpoint 是 mock-backbone 训练得到的（如 C mock），
                # 也应加载它的权重，而不是重新随机初始化。
                ckpt_path = resolve_path(ckpt)
                expert, payload = load_checkpoint(ckpt_path, device=str(self.device))
                meta = payload.get("meta") or {}
                native = expert.native_capability or meta.get("native_capability")
                node_mock = bool(meta.get("mock_backbone", False) or getattr(expert.backbone, "is_mock", False))
                src = {"source": "checkpoint", "checkpoint": rel_to_root(ckpt_path), "mock_backbone": node_mock}
            else:
                # mock / init：按 nodes.yaml 构建
                node_cfg = get_node_config(nid)
                # 不同节点用不同种子初始化（否则 mock 节点权重相同，KD teacher/student 差异会退化）
                torch.manual_seed(int(self.seed) + 1009 * (spec_idx + 1))
                expert, model_cfg = build_expert_from_node(node_cfg, mock_backbone=bool(mock))
                native = node_cfg["capability"]
                node_mock = bool(getattr(expert.backbone, "is_mock", False))
                src = {"source": "mock_init" if mock else "init", "checkpoint": None, "mock_backbone": node_mock}
            expert.eval()
            expert.to(self.device)
            self.experts[nid] = expert
            source = dict(node_sources.get(nid, {})) if node_sources else {}
            source.update(src)
            self.node_meta[nid] = {
                "id": nid,
                "native_capability": native,
                "mock_backbone": node_mock,
                "scale_tier": _parse_scale_tier(nid),
                "total_params": int(sum(p.numel() for p in expert.parameters())),
                "backbone": expert.backbone.describe(),
                **source,
            }
        self.native_capability = {n: self.node_meta[n]["native_capability"] for n in self.nodes}
        self.mock_backbone_nodes = [n for n in self.nodes if self.node_meta[n]["mock_backbone"]]
        self.contains_mock = bool(self.mock_backbone_nodes)
        self.mode = "mock" if len(self.mock_backbone_nodes) == len(self.nodes) else ("mixed_mock_real" if self.mock_backbone_nodes else "real")

        # ---------- 初始权重快照 ----------
        self._initial_state = {
            n: {k: v.detach().cpu().clone() for k, v in self.experts[n].state_dict().items()} for n in self.nodes
        }

        # ---------- state / final / probe / support 样本 ----------
        self.state_samples: dict[str, list] = self._prepare_state_samples(state_samples)
        self._final_eval_samples: dict[str, list] | None = (
            {str(k): list(v) for k, v in final_eval_samples.items()} if final_eval_samples is not None else None
        )
        self.probe_samples: dict[str, list] = self._prepare_probe_samples(probe_samples)
        self.support_samples: dict[str, list] = self._prepare_support_samples(support_samples)
        self._state_eval_caps = [c for c in CAPABILITIES if c in self.state_samples]

        # ---------- 初始准确率（state）+ 初始 known ----------
        t0 = time.time()
        self._initial_cap_accuracy: dict[str, dict[str, float | None]] = self._evaluate_state_all()
        self._initial_known: dict[str, dict[str, bool]] = {
            n: {c: (c == self.native_capability[n]) for c in CAPABILITIES} for n in self.nodes
        }
        self._initial_coverage, self._initial_coverage_by_cap = self._coverage_from(self._initial_known)
        self._initial_mean_accuracy = self._mean_required_accuracy(self._initial_cap_accuracy)
        self._log(
            f"[env] init {self.nodes} required={self.required_capabilities} B={self.budget} T={self.rounds} "
            f"mode={self.mode} state_eval_caps={self._state_eval_caps} initial_state_eval={time.time()-t0:.2f}s"
        )
        self.initial_final_eval: dict | None = None
        if self.compute_initial_final_eval:
            self._log("[env] computing initial final (val-dev) evaluation ...")
            self.initial_final_eval = self._evaluate_final_impl()
            self._log(
                f"      initial final mean_accuracy={self.initial_final_eval['mean_accuracy']:.4f} "
                f"coverage={self.initial_final_eval['coverage']:.4f} ({self.initial_final_eval['seconds']}s)"
            )
        self._init_runtime_state()

    # ------------------------------------------------------------------ #
    # 样本准备
    # ------------------------------------------------------------------ #
    def _prepare_state_samples(self, external) -> dict[str, list]:
        if external is not None:
            out = {str(k): list(v) for k, v in external.items()}
            for c in self.required_capabilities:
                if not out.get(c):
                    raise ValueError(f"state_samples 缺少 required capability {c!r} 的样本")
        else:
            out = {}
            for c in self.required_capabilities:
                out[c] = load_labeled_samples(c, self.state_partition, limit=self.state_limit, shuffle=True, seed=self.seed)
                if not out[c]:
                    raise ValueError(f"state_samples[{c!r}] 为空（partition={self.state_partition}, limit={self.state_limit}）")
        for c, ss in out.items():
            if any(s.label is None for s in ss):
                raise ValueError(f"state_samples[{c!r}] 必须为带标签样本")
            # 保证 state_samples 的 capability 与键一致
            for s in ss:
                if s.capability not in (c,):
                    raise ValueError(f"state_samples[{c!r}] 含 capability={s.capability!r} 的样本")
        return out

    def _ensure_final_samples(self) -> dict[str, list]:
        if self._final_eval_samples is None:
            out = {}
            for c in CAPABILITIES:
                out[c] = load_labeled_samples(c, self.final_partition, limit=self.final_limit, shuffle=False, seed=self.seed)
            self._final_eval_samples = out
        for c in self.required_capabilities:
            if not self._final_eval_samples.get(c):
                raise ValueError(
                    f"final_eval_samples 缺少 required capability {c!r}（当前 keys={list(self._final_eval_samples)}）"
                )
        return self._final_eval_samples

    def _prepare_probe_samples(self, external) -> dict[str, list]:
        if self.kd_weight <= 0:
            # K-shot-only / no-op：不需要无标注 probe（即使调用方传了外部 probe 也不保留，避免误以为走了 KD）
            return {}
        if external is not None:
            out = {str(k): list(v) for k, v in external.items()}
        else:
            out = {}
            for c in self.required_capabilities:
                out[c] = build_probe_samples(c, limit=self.probe_limit, seed=self.seed)
        for c in self.required_capabilities:
            if not out.get(c):
                raise ValueError(f"probe_samples 缺少 required capability {c!r} 的样本（kd_weight={self.kd_weight}）")
        for c, ss in out.items():
            if any(s.label is not None for s in ss):
                raise ValueError(f"probe_samples[{c!r}] 必须为无标注样本（label 应全为 None）")
        return out

    def _prepare_support_samples(self, external) -> dict[str, list]:
        if self.support_k <= 0 or self.support_weight <= 0:
            return {}
        if external is not None:
            return {str(k): list(v) for k, v in external.items()}
        from ..data import load_k_shot_episode

        out = {}
        for c in self.required_capabilities:
            _meta, samples = load_k_shot_episode(capability=c, K=self.support_k, seed=self.episode_seed)
            out[c] = list(samples)
        return out

    # ------------------------------------------------------------------ #
    # 评测辅助
    # ------------------------------------------------------------------ #
    def _evaluate_state_all(self) -> dict[str, dict[str, float | None]]:
        acc: dict[str, dict[str, float | None]] = {}
        for n in self.nodes:
            acc[n] = {}
            for c in self._state_eval_caps:
                res = evaluate_samples(
                    self.experts[n], c, self.state_samples[c],
                    batch_size=self.final_eval_batch_size, device=self.device,
                )
                acc[n][c] = float(res["accuracy"])
            for c in CAPABILITIES:
                acc[n].setdefault(c, None)
        return acc

    def _coverage_from(self, known_map: Mapping[str, Mapping[str, bool]]) -> tuple[float, dict[str, float]]:
        req = self.required_capabilities
        per_node = {}
        by_cap = {}
        for n in self.nodes:
            per_node[n] = sum(1 for c in req if known_map[n].get(c, False)) / len(req)
        for c in req:
            by_cap[c] = sum(1 for n in self.nodes if known_map[n].get(c, False)) / len(self.nodes)
        return (sum(per_node.values()) / len(self.nodes)), by_cap

    def _mean_required_accuracy(self, acc: Mapping[str, Mapping[str, float | None]]) -> float:
        vals = []
        for c in self.required_capabilities:
            cs = [acc[n].get(c) for n in self.nodes if acc[n].get(c) is not None]
            if cs:
                vals.append(sum(cs) / len(cs))
        return sum(vals) / len(vals) if vals else 0.0

    def _cap_accuracy_mean(self, acc: Mapping[str, Mapping[str, float | None]]) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for c in CAPABILITIES:
            vals = [acc[n].get(c) for n in self.nodes if acc[n].get(c) is not None]
            out[c] = (sum(vals) / len(vals)) if vals else None
        return out

    def _evaluate_final_impl(self) -> dict:
        t0 = time.time()
        samples = self._ensure_final_samples()
        eval_caps = [c for c in CAPABILITIES if samples.get(c)]
        by_node: dict[str, dict[str, dict]] = {}
        cap_acc: dict[str, dict[str, float | None]] = {n: {} for n in self.nodes}
        for n in self.nodes:
            by_node[n] = {}
            for c in eval_caps:
                res = evaluate_samples(
                    self.experts[n], c, samples[c],
                    batch_size=self.final_eval_batch_size, device=self.device,
                )
                by_node[n][c] = {"n": res["n"], "accuracy": res["accuracy"], "metrics": res["metrics"]}
                cap_acc[n][c] = res["accuracy"]
            for c in CAPABILITIES:
                cap_acc[n].setdefault(c, None)
        cap_mean = self._cap_accuracy_mean(cap_acc)
        # 最终 coverage：按 final_eval accuracy 是否达到（每能力）阈值
        req = self.required_capabilities
        per_node_cov = {}
        for n in self.nodes:
            per_node_cov[n] = sum(
                1 for c in req if cap_acc[n].get(c) is not None and cap_acc[n][c] >= self.threshold_by_cap[c]
            ) / len(req)
        cov_by_cap = {
            c: sum(1 for n in self.nodes if cap_acc[n].get(c) is not None and cap_acc[n][c] >= self.threshold_by_cap[c]) / len(self.nodes)
            for c in req
        }
        mean_acc = 0.0
        vals = []
        for c in req:
            cs = [cap_acc[n].get(c) for n in self.nodes if cap_acc[n].get(c) is not None]
            if cs:
                vals.append(sum(cs) / len(cs))
        if vals:
            mean_acc = sum(vals) / len(vals)
        out = {
            "partition": self.final_partition,
            "capabilities": eval_caps,
            "by_node": by_node,
            "cap_accuracy": cap_acc,
            "cap_accuracy_mean": cap_mean,
            "capability_accuracy": {c: cap_mean.get(c) for c in eval_caps},
            "per_node_capability": {n: {c: cap_acc[n].get(c) for c in eval_caps} for n in self.nodes},
            "coverage": sum(per_node_cov.values()) / len(self.nodes),
            "coverage_by_capability": cov_by_cap,
            "coverage_per_node": per_node_cov,
            "mean_accuracy": mean_acc,
            "threshold_by_capability": dict(self.threshold_by_cap),
            "required_capabilities": list(req),
            "n": {c: int(sum(by_node[n][c]["n"] for n in self.nodes if c in by_node[n])) for c in eval_caps},
            "seconds": round(time.time() - t0, 3),
            "mock_backbone": self.contains_mock,
        }
        return out

    # ------------------------------------------------------------------ #
    # 运行时状态
    # ------------------------------------------------------------------ #
    def _init_runtime_state(self) -> None:
        self._round = 0
        self._done = self.rounds == 0
        self._known = {n: dict(self._initial_known[n]) for n in self.nodes}
        self._cap_accuracy = {n: dict(self._initial_cap_accuracy[n]) for n in self.nodes}
        self._coverage, self._coverage_by_cap = self._initial_coverage, dict(self._initial_coverage_by_cap)
        self._mean_accuracy = self._initial_mean_accuracy
        self._last_potential = self._initial_mean_accuracy
        self._last_coverage = self._initial_coverage
        self._edges_meta: dict[tuple[str, str], dict] = {}
        self._edge_order: list[tuple[str, str]] = []
        self._last_used_round_node: dict[str, int] = {n: 0 for n in self.nodes}
        self._recent_involved: set[str] = set()
        self._recent_student: set[str] = set()
        self._last_action: tuple = ()
        self._last_transfers: list[dict] = []
        self._reward_last = 0.0
        self._history: list[dict] = []
        self._total_executed_edges = 0
        self._total_train_seconds = 0.0
        self._total_eval_seconds = 0.0

    @property
    def round(self) -> int:
        return self._round

    @property
    def done(self) -> bool:
        return self._done

    @property
    def edges(self) -> list[tuple[str, str]]:
        return [e for e in self._edge_order if e in self._edges_meta]

    def _current_edges(self) -> set[tuple[str, str]]:
        return set(self._edges_meta.keys())

    def _threshold(self, capability: str) -> float:
        return float(self.threshold_by_cap.get(capability, 0.5))

    # ------------------------------------------------------------------ #
    # reset / state / legal_actions
    # ------------------------------------------------------------------ #
    def reset(self, **kwargs) -> dict:
        """恢复初始权重与状态；可选传入 state_samples / final_eval_samples / probe_samples 覆盖。"""
        allowed = {"state_samples", "final_eval_samples", "probe_samples"}
        unknown = set(kwargs) - allowed
        if unknown:
            raise TypeError(f"TopologyEnv.reset() 不支持参数 {sorted(unknown)}；允许 {sorted(allowed)}")
        for n in self.nodes:
            self.experts[n].load_state_dict(self._initial_state[n])
            for p in self.experts[n].parameters():
                p.requires_grad_(True)
            self.experts[n].eval()
            self.experts[n].to(self.device)
        if kwargs.get("state_samples") is not None:
            self.state_samples = self._prepare_state_samples(kwargs["state_samples"])
            self._state_eval_caps = [c for c in CAPABILITIES if c in self.state_samples]
            self._initial_cap_accuracy = self._evaluate_state_all()
            self._initial_coverage, self._initial_coverage_by_cap = self._coverage_from(self._initial_known)
            self._initial_mean_accuracy = self._mean_required_accuracy(self._initial_cap_accuracy)
        if "final_eval_samples" in kwargs:
            fv = kwargs["final_eval_samples"]
            self._final_eval_samples = None if fv is None else {str(k): list(v) for k, v in fv.items()}
            if self.compute_initial_final_eval and self._final_eval_samples is not None:
                self.initial_final_eval = self._evaluate_final_impl()
            else:
                self.initial_final_eval = None
        if "probe_samples" in kwargs:
            self.probe_samples = self._prepare_probe_samples(kwargs["probe_samples"])
        self._init_runtime_state()
        return self.state()

    def state(self) -> dict:
        degree = degree_map(self.nodes, self._current_edges())
        edges = []
        for e in self._edge_order:
            if e not in self._edges_meta:
                continue
            m = self._edges_meta[e]
            edges.append(
                {
                    "u": e[0],
                    "v": e[1],
                    "first_used_round": m.get("first_used_round"),
                    "last_used_round": m.get("last_used_round"),
                    "used_count": m.get("used_count", 0),
                }
            )
        acc_node = {n: {c: self._cap_accuracy[n].get(c) for c in CAPABILITIES} for n in self.nodes}
        known_lists = {n: [c for c in CAPABILITIES if self._known[n].get(c, False)] for n in self.nodes}
        state = {
            "nodes": list(self.nodes),
            "capabilities": list(CAPABILITIES),
            "required_capabilities": list(self.required_capabilities),
            "cap_accuracy": acc_node,
            "capability_accuracy": acc_node,  # 别名
            "cap_accuracy_mean": self._cap_accuracy_mean(self._cap_accuracy),
            "known": known_lists,
            "known_map": {n: {c: bool(self._known[n].get(c, False)) for c in CAPABILITIES} for n in self.nodes},
            "native_capability": dict(self.native_capability),
            "scale": {n: float(self.node_meta[n]["total_params"]) for n in self.nodes},
            "scale_tier": {n: self.node_meta[n]["scale_tier"] for n in self.nodes},
            "degree": degree,
            "involved": {n: degree.get(n, 0) > 0 for n in self.nodes},
            "recent_involved": {n: n in self._recent_involved for n in self.nodes},
            "recent_student": {n: n in self._recent_student for n in self.nodes},
            "last_used_round": {n: int(self._last_used_round_node.get(n, 0)) for n in self.nodes},
            "edges": edges,
            "edge_list": [[e[0], e[1]] for e in self._edge_order if e in self._edges_meta],
            "budget": self.budget,
            "budget_remaining": None if self.budget is None else max(0, int(self.budget) - len(self._edges_meta)),
            "round": int(self._round),
            "rounds": int(self.rounds),
            "done": bool(self._done),
            "coverage": float(self._coverage),
            "coverage_by_capability": dict(self._coverage_by_cap),
            "mean_accuracy": float(self._mean_accuracy),
            "reward_last": float(self._reward_last),
            "connectivity_required": bool(self.connectivity_required),
            "reuse_allowed": bool(self.reuse_allowed),
            "kd_scope": self.kd_scope,
            "kd_weight": self.kd_weight,
            "support_k": self.support_k,
            "support_weight": self.support_weight,
            "episode_seed": self.episode_seed,
            "mock_backbone": bool(self.contains_mock),
            "node_mock": {n: bool(self.node_meta[n]["mock_backbone"]) for n in self.nodes},
            "mode": self.mode,
            "state_partition": self.state_partition,
            "final_partition": self.final_partition,
            "known_threshold": dict(self.threshold_by_cap),
        }
        return state

    def snapshot(self) -> dict:
        return self.state()

    def legal_actions(self) -> list:
        if self._done:
            return []
        return legal_matchings(
            self.nodes,
            self._current_edges(),
            self._round,
            self.rounds,
            self.budget,
            connectivity_required=self.connectivity_required,
            reuse_allowed=self.reuse_allowed,
        )

    # ------------------------------------------------------------------ #
    # step / run_plan / final_evaluate
    # ------------------------------------------------------------------ #
    def _transfers_for(self, matching) -> list[tuple[str, str, str]]:
        transfers: list[tuple[str, str, str]] = []
        for e in matching:
            u, v = e
            for c in self.required_capabilities:
                ku = bool(self._known[u].get(c, False))
                kv = bool(self._known[v].get(c, False))
                au = self._cap_accuracy[u].get(c)
                av = self._cap_accuracy[v].get(c)
                can_uv = ku and (
                    not kv or (self.retrain_known and au is not None and av is not None and au > av + self.retrain_margin)
                )
                can_vu = kv and (
                    not ku or (self.retrain_known and av is not None and au is not None and av > au + self.retrain_margin)
                )
                if can_uv:
                    transfers.append((u, v, c))
                if can_vu:
                    transfers.append((v, u, c))
        return transfers

    def step(self, matching) -> dict:
        if self._done:
            raise RuntimeError("episode 已结束（done=True）；请先 reset()")
        try:
            m = normalize_matching(matching)
        except ValueError as exc:
            raise PlanError([f"matching 不合法: {exc}"]) from exc
        errors = validate_matching_action(
            m,
            self.nodes,
            self._current_edges(),
            self.budget,
            self._round,
            self.rounds,
            connectivity_required=self.connectivity_required,
            reuse_allowed=self.reuse_allowed,
        )
        if errors:
            raise PlanError(errors)
        t_round = time.perf_counter()
        round_no = self._round + 1
        new_edges = [e for e in m if e not in self._edges_meta]
        # 记录本轮执行边（即使没有能力迁移，也消耗预算/算作执行；执行旧边只增加 used_count）
        for e in m:
            if e not in self._edges_meta:
                self._edges_meta[e] = {
                    "first_used_round": round_no,
                    "last_used_round": round_no,
                    "used_count": 0,
                }
                self._edge_order.append(e)
            self._edges_meta[e]["last_used_round"] = round_no
            self._edges_meta[e]["used_count"] += 1
            self._last_used_round_node[e[0]] = round_no
            self._last_used_round_node[e[1]] = round_no
        self._total_executed_edges += len(m)

        transfers = self._transfers_for(m)
        transfer_results: list[dict] = []
        train_seconds = 0.0
        affected: dict[str, set[str]] = {}
        if self.verbose:
            self._log(f"  [round {round_no}] action={plan_to_lists((m,))[0]} transfers={len(transfers)}")
        for ti, (u, v, c) in enumerate(transfers):
            sup = list(self.support_samples.get(c, [])) if c != self.native_capability[v] else []
            t0 = time.perf_counter()
            res = kd_transfer(
                self.experts[u],
                self.experts[v],
                c,
                self.probe_samples.get(c, []) if self.kd_weight > 0 else [],
                sup,
                teacher_id=u,
                student_id=v,
                kd_weight=self.kd_weight,
                support_weight=self.support_weight,
                kd_steps=self.kd_steps,
                probe_batch_size=self.batch_size,
                support_batch_size=self.support_batch_size,
                lr=self.lr,
                weight_decay=self.weight_decay,
                temperature=self.temperature,
                scope=self.kd_scope,
                device=self.device,
                seed=self.seed + 100003 * round_no + 7919 * ti + 17,
                grad_clip=self.grad_clip,
                log=self._log if self.verbose else None,
            )
            res["seconds"] = round(time.perf_counter() - t0, 3)
            transfer_results.append(res)
            train_seconds += res["seconds"]
            # 只有真正执行了优化步（kd_weight/support 有信号且样本可用）才更新学生状态/known；
            # 无训练信号的 no-op 转移不得把随机头“标记为 known”。
            if int(res.get("steps", 0)) > 0:
                affected.setdefault(v, set()).add(c)
        # 更新学生 accuracy / known（head scope 只需重评被训练能力；adapter/full 可能影响其它头）
        eval_seconds = 0.0
        if affected:
            t0 = time.perf_counter()
            for n, caps_trained in affected.items():
                caps_eval = caps_trained if self.kd_scope == "head" else set(self.required_capabilities)
                for c in caps_eval:
                    res = evaluate_samples(
                        self.experts[n], c, self.state_samples[c],
                        batch_size=self.final_eval_batch_size, device=self.device,
                    )
                    self._cap_accuracy[n][c] = float(res["accuracy"])
                    if not self._known[n].get(c, False) and res["accuracy"] >= self._threshold(c):
                        self._known[n][c] = True
            eval_seconds = time.perf_counter() - t0
            self._total_eval_seconds += eval_seconds

        self._recent_involved = set()
        for e in m:
            self._recent_involved.update(e)
        self._recent_student = set(affected.keys())
        self._last_action = m
        self._last_transfers = transfer_results
        self._round = round_no
        self._done = self._round >= self.rounds
        # 状态指标
        self._coverage, self._coverage_by_cap = self._coverage_from(self._known)
        self._mean_accuracy = self._mean_required_accuracy(self._cap_accuracy)
        before_potential, before_cov = self._last_potential, self._last_coverage
        after_potential, after_cov = self._mean_accuracy, self._coverage
        if self.reward_mode == "accuracy_delta":
            reward = after_potential - before_potential
        elif self.reward_mode == "accuracy":
            reward = after_potential
        elif self.reward_mode == "coverage_delta":
            reward = after_cov - before_cov
        elif self.reward_mode == "coverage":
            reward = after_cov
        elif self.reward_mode == "composite":
            reward = 0.5 * (after_potential - before_potential) + 0.5 * (after_cov - before_cov)
        else:  # terminal
            reward = after_potential if self._done else 0.0
        reward -= self.edge_cost * len(new_edges)
        self._reward_last = float(reward)
        self._last_potential, self._last_coverage = after_potential, after_cov
        self._total_train_seconds += train_seconds

        info = self.state()
        info.update(
            {
                "action": [list(e) for e in m],
                "used_edges": [list(e) for e in m],
                "distinct_edges": [list(e) for e in self._edge_order if e in self._edges_meta],
                "new_edges": [list(e) for e in new_edges],
                "n_distinct_edges": len(self._edges_meta),
                "n_executed_edges_total": int(self._total_executed_edges),
                "reward": float(reward),
                "terminal_reward": float(reward if self._done else 0.0),
                "potential_before": float(before_potential),
                "potential_after": float(after_potential),
                "coverage_before": float(before_cov),
                "coverage_after": float(after_cov),
                "kd_transfers": transfer_results,
                "n_transfers": len(transfer_results),
                "elapsed_seconds": round(time.perf_counter() - t_round, 3),
                "train_seconds": round(train_seconds, 3),
                "state_eval_seconds": round(eval_seconds, 3),
            }
        )
        self._history.append(info)
        return info

    def run_plan(self, plan, *, reset: bool = True, evaluate_final: bool = False, pad_to_rounds: bool = True) -> dict:
        t0 = time.perf_counter()
        if reset:
            self.reset()
        try:
            norm = normalize_plan(plan)
        except ValueError as exc:
            raise PlanError([f"plan 不合法: {exc}"]) from exc
        if reset:
            errors = validate_plan(
                norm,
                self.nodes,
                self.budget,
                self.rounds,
                require_connected=self.connectivity_required,
                reuse_allowed=self.reuse_allowed,
            )
            if errors:
                raise PlanError(errors)
        matchings = list(norm)
        if pad_to_rounds:
            remaining = int(self.rounds) - len(matchings)
            matchings.extend([()] * max(0, remaining))
        step_infos: list[dict] = []
        for m in matchings:
            if self._done:
                break
            step_infos.append(self.step(m))
        if len(matchings) > int(self.rounds):
            raise PlanError([f"plan 轮数 {len(matchings)} > rounds={self.rounds}"])
        if not self._done:
            raise PlanError([f"plan 只执行了 {self._round}/{self.rounds} 轮；done=False（请补齐到 T 轮或 pad_to_rounds=True）"])
        final_eval = self.final_evaluate() if evaluate_final else None
        final_state = self.state()
        out = dict(final_state)
        out.update(
            {
                "ok": True,
                "feasible": True,
                "errors": [],
                "plan": plan_to_lists(norm),
                "round_infos": step_infos,
                "final_eval": final_eval,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "n_executed_edges_total": int(self._total_executed_edges),
            }
        )
        return out

    def final_evaluate(self) -> dict:
        res = self._evaluate_final_impl()
        self._total_eval_seconds += res.get("seconds", 0.0)
        return res

    # ------------------------------------------------------------------ #
    # 对外辅助
    # ------------------------------------------------------------------ #
    def edge_counts(self) -> dict:
        executed: list[list[str]] = []
        for h in self._history:
            for e in h.get("used_edges", []):
                executed.append([str(e[0]), str(e[1])])
        return {
            "distinct_edges": len(self._edges_meta),
            "executed_edges": int(self._total_executed_edges),
            "distinct_edge_list": [list(e) for e in self._edge_order if e in self._edges_meta],
            "executed_edge_list": executed,
        }

    @classmethod
    def from_expert_pool(cls, pool_manifest: str | Path, nodes: Sequence[str] | None = None, **kwargs) -> "TopologyEnv":
        manifest = load_pool_manifest(pool_manifest)
        entries = manifest["nodes"]
        selected = list(nodes) if nodes is not None else list(entries.keys())
        specs = []
        for nid in selected:
            if nid not in entries:
                raise KeyError(f"expert pool 无节点 {nid!r}；可选 {list(entries.keys())}")
            e = entries[nid]
            ckpt = e.get("checkpoint")
            # 注意：不要因为 checkpoint 是 mock-backbone 训练的就跳过它；env 会加载该 checkpoint 并在 meta 中保留 mock 标记
            specs.append({"id": nid, "checkpoint": ckpt})
        return cls(specs, **kwargs)


__all__ = ["TopologyEnv", "DEFAULT_NODES"]
