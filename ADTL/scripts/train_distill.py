#!/usr/bin/env python3
"""E3 静态拓扑蒸馏 CLI（本地 CPU 冒烟；租卡前）。

功能:
  - 静态 baseline: path / star / chain / cycle / random / complete(unbounded) / none(No-distillation)
  - 支持 --plan-file 执行 E4 导出的 plan（nodes + rounds 格式）
  - 支持 --expert-pool（Lead 的 checkpoints/expert_pool/<pool>/manifest.json，优先）
    或 --checkpoints-dir / --node-checkpoint / 配置 nodes / 无池 init（--mock-backbone 强制 mock）
  - 蒸馏算子: 每条边上的有向能力迁移 u→v 同时支持
        (a) 无标注 probe 输出分布 KD（--kd-weight）
        (b) 可选 K-shot support 监督（--support-k，默认 4，capability 全局同一 episode；--support-weight）
    边是**非本域能力学习入口**：无 edge 学生不获得非本域能力；teacher 只教 known 能力。
  - 每次运行默认保存最终专家到 <output-dir>/checkpoints/<node>/model.pt + meta.json，并用
    src/adtl/pool.py 生成 <output-dir>/expert_pool/manifest.json（E5 用）；--no-save-checkpoints 可关闭。
  - metrics.json 顶层最小块对齐 E6：experiment="E3", method, variant, seed, budget, rounds, nodes,
    required_capabilities, mock_backbone, partition, edges, cost, metrics。
  - 训练只用 probe/support；state 默认 meta-train；final 默认 val-dev；**不使用 val-test/test**。
  - 不实现 --direction/--matching（无向互学 + 匹配约束固定；docs/16 标 pending）。

示例:
  .venv/bin/python scripts/train_distill.py --config configs/train/e3_smoke_mock.yaml --method path
  .venv/bin/python scripts/train_distill.py --config configs/train/e3_smoke_real.yaml \
      --expert-pool checkpoints/e3-smoke-pool/manifest.json --nodes A-color-small,B-shape-small,C-spatial-small,D-count-small \
      --method path --support-k 4 --kd-weight 1.0 --support-weight 1.0 --scope head \
      --probe-limit 4 --state-limit 4 --eval-limit 8 --output-dir results/e3-smoke/real-head-path
  .venv/bin/python scripts/train_distill.py --config configs/train/e3_smoke_mock.yaml --plan-file plan.json --variant e4-plan
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

import yaml

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.backbone import CBackboneUnavailableError  # noqa: E402
from adtl.config import (  # noqa: E402
    CHECKPOINTS_E1,
    ADTL_ROOT as ROOT,
    get_node_config,
    rel_to_root,
    resolve_path,
)
from adtl.labels import CAPABILITIES  # noqa: E402
from adtl.pool import load_pool_manifest  # noqa: E402
from adtl.topology import (  # noqa: E402
    PlanError,
    TopologyEnv,
    baseline_feasibility,
    plan_from_payload,
    plan_to_lists,
    save_experts,
    static_plan,
    validate_plan,
)
from adtl.topology.env import DEFAULT_NODES  # noqa: E402
from adtl.topology.plans import STATIC_KINDS, plan_summary  # noqa: E402
from adtl.train import env_info, now_iso, resolve_device, set_seed, version_info  # noqa: E402

RESULTS_E3 = ROOT / "results/e3-smoke"


# --------------------------------------------------------------------------- #
# 参数与配置
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ADTL E3 静态拓扑蒸馏（CPU 冒烟/GPU 可迁移）")
    ap.add_argument("--config", default=None, help="configs/train/e3_*.yaml")
    ap.add_argument("--method", "--topology", dest="method", default=None,
                    choices=list(STATIC_KINDS) + ["plan_file"],
                    help="静态 baseline 或 plan_file；plan-file 时强制 method=plan_file")
    ap.add_argument("--variant", default=None, help="E6 变体标签（默认由 method/connectedness/reuse/scope 生成）")
    ap.add_argument("--plan-file", default=None, help="E4 导出的 plan JSON（nodes + rounds）")
    ap.add_argument("--expert-pool", default=None, help="expert pool manifest（优先于 checkpoints/config nodes）")
    ap.add_argument("--nodes", default=None, help="逗号分隔节点 id；覆盖 config/pool 节点集合")
    ap.add_argument("--checkpoints-dir", default=None, help="<dir>/<node>/model.pt 目录")
    ap.add_argument("--node-checkpoint", action="append", default=[], metavar="NODE=MODEL.pt")
    ap.add_argument("--mock-backbone", action="store_true", help="仅 init 模式：按 nodes.yaml 构建 mock backbone（显式标记）")
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--required-capabilities", default=None, help="逗号分隔；默认全部四能力")
    ap.add_argument("--connectivity", choices=["required", "none"], default=None)
    ap.add_argument("--reuse", choices=["allow", "forbid"], default=None)
    ap.add_argument("--support-k", type=int, default=None, help="K-shot support 的 K；0=纯 probe KD（默认 4）")
    ap.add_argument("--support-weight", type=float, default=None)
    ap.add_argument("--kd-weight", type=float, default=None)
    ap.add_argument("--kd-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None, help="probe batch size")
    ap.add_argument("--support-batch-size", type=int, default=None, help="0/默认=每次用完整 support episode")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--grad-clip", type=float, default=None)
    ap.add_argument("--scope", choices=["head", "adapter", "full"], default=None, help="学生可训练范围（默认 head）")
    ap.add_argument("--probe-limit", type=int, default=None)
    ap.add_argument("--state-limit", type=int, default=None)
    ap.add_argument("--eval-limit", type=int, default=None, help="final val-dev 前 N 条；0=全部")
    ap.add_argument("--episode-seed", type=int, default=None)
    ap.add_argument("--known-threshold", type=float, default=None)
    ap.add_argument("--retrain-known", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--retrain-margin", type=float, default=None)
    ap.add_argument("--reward-mode", default=None,
                    choices=["accuracy_delta", "accuracy", "coverage_delta", "coverage", "composite", "terminal"])
    ap.add_argument("--edge-cost", type=float, default=None)
    ap.add_argument("--before-eval", action=argparse.BooleanOptionalAction, default=None,
                    help="是否在初始化时额外跑 val-dev before 评测（默认 True）")
    ap.add_argument("--save-checkpoints", action=argparse.BooleanOptionalAction, default=None,
                    help="默认保存 <output-dir>/checkpoints 与 expert_pool manifest")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--num-threads", type=int, default=None)
    return ap.parse_args(argv)


def _csv(s: str | None) -> list[str] | None:
    if s is None:
        return None
    out = [x.strip() for x in str(s).split(",") if x.strip()]
    return out or None


def _native_from_meta(node_id: str, checkpoint: str | Path | None) -> str:
    if checkpoint is not None:
        p = resolve_path(checkpoint)
        mp = p.with_name("meta.json") if p is not None else None
        if mp is not None and mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                native = meta.get("native_capability") or meta.get("capability")
                if native in CAPABILITIES:
                    return str(native)
            except Exception:  # noqa: BLE001
                pass
    return str(get_node_config(node_id)["capability"])


def resolve_experiment_nodes(args, cfg: dict) -> tuple[list[dict], dict[str, str], dict]:
    """解析节点来源：expert-pool > checkpoints > config nodes > init（mock/真实初始化）。"""
    pool_path = args.expert_pool or cfg.get("expert_pool")
    cfg_nodes = cfg.get("nodes") or []
    cfg_specs: dict[str, dict] = {}
    for item in cfg_nodes:
        if isinstance(item, str):
            cfg_specs[item] = {"id": item}
        else:
            d = dict(item)
            nid = d.get("id", d.get("node"))
            if nid is None:
                raise ValueError(f"config.nodes 元素缺 id: {item!r}")
            d["id"] = str(nid)
            cfg_specs[str(nid)] = d
    cli_nodes = _csv(args.nodes)
    node_ckpt: dict[str, str] = {}
    for item in args.node_checkpoint or []:
        if "=" not in item:
            raise ValueError(f"--node-checkpoint 需 NODE=MODEL.pt，实际 {item!r}")
        k, v = item.split("=", 1)
        node_ckpt[k.strip()] = v.strip()
    if args.mock_backbone:
        has_ckpt = bool(pool_path or args.checkpoints_dir or node_ckpt or any(s.get("checkpoint") for s in cfg_specs.values()))
        if has_ckpt:
            raise ValueError("--mock-backbone 只用于无池/无 checkpoint 的 init 模式，不能与 pool/checkpoint 来源混用")
    sources: dict[str, Any] = {
        "expert_pool": rel_to_root(resolve_path(pool_path)) if pool_path else None,
        "checkpoints_dir": rel_to_root(resolve_path(args.checkpoints_dir)) if args.checkpoints_dir else None,
        "node_checkpoint": node_ckpt,
        "mock_backbone_cli": bool(args.mock_backbone),
        "config": rel_to_root(resolve_path(args.config)) if args.config else None,
    }
    native: dict[str, str] = {}
    if pool_path:
        manifest = load_pool_manifest(pool_path)
        entries = manifest.get("nodes", {})
        selected = cli_nodes or (list(cfg_specs.keys()) if cfg_specs else list(entries.keys()))
        specs = []
        for nid in selected:
            if nid not in entries:
                raise KeyError(f"expert pool 无节点 {nid!r}；可选 {list(entries.keys())}")
            e = entries[nid]
            ckpt = e.get("checkpoint")
            if ckpt is None:
                raise ValueError(f"expert pool 节点 {nid} 缺 checkpoint 路径")
            specs.append({"id": nid, "checkpoint": str(ckpt)})
            native[nid] = str(e.get("native_capability") or e.get("capability") or _native_from_meta(nid, ckpt))
        sources.update({"pool_id": manifest.get("pool_id"), "pool_complete": manifest.get("complete"),
                        "pool_contains_mock": manifest.get("contains_mock"), "pool_missing": manifest.get("missing_nodes")})
        return specs, native, sources

    selected = cli_nodes or list(cfg_specs.keys()) or (list(node_ckpt.keys()) if node_ckpt else None) or list(DEFAULT_NODES)
    specs = []
    for nid in selected:
        s = dict(cfg_specs.get(nid, {"id": nid}))
        s["id"] = nid
        mock_flag = bool(args.mock_backbone or s.get("mock", False))
        ckpt = None
        if not mock_flag:
            if nid in node_ckpt:
                ckpt = node_ckpt[nid]
            elif args.checkpoints_dir:
                ckpt = str(resolve_path(args.checkpoints_dir) / nid / "model.pt")
                if not Path(ckpt).is_file():
                    raise FileNotFoundError(f"--checkpoints-dir 下缺少 {nid}/model.pt: {ckpt}")
            elif s.get("checkpoint"):
                ckpt = str(s["checkpoint"])
            elif (CHECKPOINTS_E1 / nid / "model.pt").is_file():
                ckpt = str(CHECKPOINTS_E1 / nid / "model.pt")
        if mock_flag:
            specs.append({"id": nid, "mock": True})
            native[nid] = str(get_node_config(nid)["capability"])
        elif ckpt:
            specs.append({"id": nid, "checkpoint": str(resolve_path(ckpt)), "mock": False})
            native[nid] = _native_from_meta(nid, ckpt)
        else:
            specs.append({"id": nid, "mock": False})
            native[nid] = str(get_node_config(nid)["capability"])
    return specs, native, sources


def _get(cfg_value, arg_value, default):
    return arg_value if arg_value is not None else (cfg_value if cfg_value is not None else default)


def _write_infeasible(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "infeasible.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    if args.num_threads:
        import torch

        torch.set_num_threads(args.num_threads)
    cfg: dict = {}
    if args.config:
        cfg = yaml.safe_load(Path(resolve_path(args.config)).read_text(encoding="utf-8")) or {}
    kd = cfg.get("kd") or {}
    try:
        node_specs, native_caps, sources = resolve_experiment_nodes(args, cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: 节点来源解析失败: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 2
    node_ids = [str(s["id"]) for s in node_specs]
    if not node_ids:
        print("ERROR: 没有可运行的节点")
        return 2
    required_caps = _csv(args.required_capabilities) or list(cfg.get("required_capabilities") or CAPABILITIES)
    if any(c not in CAPABILITIES for c in required_caps):
        print(f"ERROR: required_capabilities 非法: {required_caps}")
        return 2
    budget_cfg = int(_get(cfg.get("budget"), args.budget, 3))
    rounds = int(_get(cfg.get("rounds"), args.rounds, 2))
    connectivity_cfg = str(_get(cfg.get("connectivity"), args.connectivity, "required")).lower()
    conn_required = connectivity_cfg == "required"
    reuse_cfg = str(_get(cfg.get("reuse"), args.reuse, "allow")).lower()
    reuse_allowed = reuse_cfg == "allow"
    seed = int(_get(cfg.get("seed"), args.seed, 0))
    kd_scope = str(_get(kd.get("scope"), args.scope, "head"))
    kd_weight = float(_get(kd.get("kd_weight"), args.kd_weight, 1.0))
    support_weight = float(_get(kd.get("support_weight"), args.support_weight, 1.0))
    support_k = int(_get(kd.get("support_k"), args.support_k, 4))
    episode_seed = int(_get(kd.get("episode_seed"), args.episode_seed, 0))
    kd_steps = int(_get(kd.get("kd_steps"), args.kd_steps, 1))
    batch_size = int(_get(kd.get("batch_size"), args.batch_size, 4))
    support_batch_size = int(_get(kd.get("support_batch_size"), args.support_batch_size, 0))
    lr = float(_get(kd.get("lr"), args.lr, 1e-3))
    weight_decay = float(_get(kd.get("weight_decay"), args.weight_decay, 1e-4))
    temperature = float(_get(kd.get("temperature"), args.temperature, 2.0))
    grad_clip = float(_get(kd.get("grad_clip"), args.grad_clip, 1.0))
    probe_limit = int(_get(kd.get("probe_limit"), args.probe_limit, 8))
    state_limit = int(_get(kd.get("state_limit"), args.state_limit, 8))
    eval_limit = int(_get(kd.get("eval_limit"), args.eval_limit, 16))
    known_threshold = _get(kd.get("known_threshold"), args.known_threshold, 0.5)
    retrain_known = bool(_get(kd.get("retrain_known"), args.retrain_known, True))
    retrain_margin = float(_get(kd.get("retrain_margin"), args.retrain_margin, 0.0))
    reward_mode = str(_get(kd.get("reward_mode"), args.reward_mode, "accuracy_delta"))
    edge_cost = float(_get(kd.get("edge_cost"), args.edge_cost, 0.0))
    before_eval = bool(_get(cfg.get("before_eval"), args.before_eval, True))
    save_checkpoints = bool(_get(cfg.get("save_checkpoints"), args.save_checkpoints, True))
    final_eval_batch_size = int(_get(kd.get("final_eval_batch_size"), None, 8))
    try:
        device = resolve_device(args.device)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: device 不可用: {exc}")
        return 2
    set_seed(seed)

    # 方法解析
    if args.plan_file:
        method = "plan_file"
    else:
        method = str(args.method or cfg.get("method") or "path").lower()
        if method not in STATIC_KINDS:
            print(f"ERROR: 未知 method {method!r}；可选 {STATIC_KINDS} 或提供 --plan-file")
            return 2
    env_connectivity = conn_required
    if method == "none":
        env_connectivity = False  # No-distillation：空 plan，不要求连通（Lead 约定）
    env_budget = None if method == "complete" else budget_cfg
    variant = args.variant or cfg.get("variant") or (
        f"{method};connectivity={connectivity_cfg};reuse={reuse_cfg};scope={kd_scope};"
        f"support_k={support_k};kd_weight={kd_weight};support_weight={support_weight}"
    )
    name = str(cfg.get("name") or "e3-run")
    output_dir = resolve_path(args.output_dir) if args.output_dir else (RESULTS_E3 / f"{name}__{method}")
    run_id = f"e3:{name}:{method}:seed{seed}"

    print("=" * 78)
    print(f"[ADTL E3] method={method} variant={variant} run_id={run_id}")
    print(f"  nodes={node_ids} native={native_caps}")
    print(f"  required={required_caps} B={budget_cfg} (effective env budget={env_budget}) T={rounds} "
          f"connectivity={connectivity_cfg} (env={env_connectivity}) reuse={reuse_cfg}")
    print(f"  kd: scope={kd_scope} kd_weight={kd_weight} support_k={support_k} support_weight={support_weight} "
          f"episode_seed={episode_seed} kd_steps={kd_steps} probe_batch={batch_size} support_batch={support_batch_size} "
          f"probe_limit={probe_limit} state_limit={state_limit} eval_limit={eval_limit} seed={seed}")
    print(f"  sources={json.dumps(sources, ensure_ascii=False)}")
    print(f"  output_dir={rel_to_root(output_dir)} mock_cli={args.mock_backbone}")
    print(f"  env={json.dumps(env_info(device), ensure_ascii=False)}")

    # 静态 baseline 可行性表（全部 7 种；供 E6 参考，不伪造不可行计划）
    baselines = baseline_feasibility(
        node_ids, budget_cfg, rounds, seed=seed, connectivity_required=conn_required,
        reuse_allowed=reuse_allowed, native_capabilities=native_caps,
        hub=cfg.get("hub"), order=cfg.get("order"),
    )

    plan_file_meta = None
    if method == "plan_file":
        pf = resolve_path(args.plan_file)
        if pf is None or not pf.is_file():
            print(f"ERROR: plan-file 不存在: {args.plan_file}")
            return 2
        payload = json.loads(pf.read_text(encoding="utf-8"))
        try:
            nodes_used, plan = plan_from_payload(payload, default_nodes=node_ids)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: plan-file 解析失败: {type(exc).__name__}: {exc}")
            return 2
        if set(nodes_used) != set(node_ids):
            print(f"ERROR: plan-file nodes={nodes_used} 与运行节点 nodes={node_ids} 不一致")
            return 2
        errors = validate_plan(plan, node_ids, budget_cfg, rounds,
                               require_connected=env_connectivity, reuse_allowed=reuse_allowed)
        plan_source = f"plan_file:{rel_to_root(pf)}"
        plan_file_meta = {"path": rel_to_root(pf), "nodes": nodes_used, "rounds": len(plan)}
    elif method == "complete":
        sp = static_plan("complete", node_ids, budget_cfg, rounds, seed=seed, native_capabilities=native_caps,
                         connectivity_required=conn_required, reuse_allowed=reuse_allowed,
                         hub=cfg.get("hub"), order=cfg.get("order"))
        plan = sp.plan
        errors = list(sp.errors)
        plan_source = "static:complete(unbounded)"
    elif method == "none":
        sp = static_plan("none", node_ids, budget_cfg, rounds, seed=seed, connectivity_required=False,
                         reuse_allowed=reuse_allowed)
        plan = sp.plan
        errors = list(sp.errors)
        plan_source = "static:none"
    else:
        sp = static_plan(method, node_ids, budget_cfg, rounds, seed=seed, native_capabilities=native_caps,
                         connectivity_required=conn_required, reuse_allowed=reuse_allowed,
                         hub=cfg.get("hub"), order=cfg.get("order"))
        plan = sp.plan
        errors = list(sp.errors)
        plan_source = f"static:{method}"

    if errors or plan is None:
        print("\n[INFEASIBLE] 计划不可行（不执行、不保存 checkpoint、不伪造结果）：")
        for e in errors:
            print("  -", e)
        _write_infeasible(output_dir, {
            "schema_version": 1, "experiment": "E3", "feasible": False, "method": method, "variant": variant,
            "nodes": node_ids, "required_capabilities": required_caps, "budget": budget_cfg, "rounds": rounds,
            "connectivity": connectivity_cfg, "reuse": reuse_cfg, "errors": errors,
            "static_baselines": baselines, "created_at": now_iso(),
            "notes": ["infeasible plan: 未训练、未保存模型；请调整 B/T/拓扑或检查 plan-file"],
        })
        print(f"  wrote {rel_to_root(output_dir / 'infeasible.json')}")
        return 2
    print(f"  plan_source={plan_source} plan={plan_to_lists(plan)}")
    print(f"  plan_summary={plan_summary(plan, node_ids, env_budget)}")

    # 构建环境并运行
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        env = TopologyEnv(
            node_specs,
            required_capabilities=required_caps,
            budget=env_budget,
            rounds=rounds,
            kd_scope=kd_scope,
            kd_weight=kd_weight,
            support_weight=support_weight,
            support_k=support_k,
            episode_seed=episode_seed,
            kd_steps=kd_steps,
            batch_size=batch_size,
            support_batch_size=support_batch_size,
            lr=lr,
            weight_decay=weight_decay,
            temperature=temperature,
            grad_clip=grad_clip,
            probe_limit=probe_limit,
            state_limit=state_limit,
            final_limit=eval_limit,
            known_threshold=known_threshold,
            retrain_known=retrain_known,
            retrain_margin=retrain_margin,
            connectivity_required=env_connectivity,
            reuse_allowed=reuse_allowed,
            reward_mode=reward_mode,
            edge_cost=edge_cost,
            device=device,
            seed=seed,
            compute_initial_final_eval=before_eval,
            final_eval_batch_size=final_eval_batch_size,
            log=print,
            verbose=args.verbose,
        )
    except CBackboneUnavailableError as exc:
        print(f"\n[C 真实加载不可用] {exc}")
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    before_state = env.state()
    before_final = env.initial_final_eval
    print(f"\n--- running plan ({rounds} rounds; state_samples=meta-train limit={state_limit}; final=val-dev limit={eval_limit})")
    try:
        run_info = env.run_plan(plan, reset=True, evaluate_final=True)
    except PlanError as exc:
        print(f"\n[INVALID PLAN] {exc}")
        _write_infeasible(output_dir, {"schema_version": 1, "experiment": "E3", "feasible": False,
                                       "method": method, "variant": variant, "errors": exc.errors,
                                       "notes": ["plan 执行时被拒绝（合法性/连通/预算）"]})
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    after_state = env.state()
    final_eval = run_info["final_eval"]
    round_infos = run_info["round_infos"]
    edges = env.edge_counts()
    print("\n--- per-round summary")
    for h in round_infos:
        print(f"  round {h['round']}: action={h['action']} transfers={h['n_transfers']} "
              f"mean_acc={h['mean_accuracy']:.4f} coverage={h['coverage']:.4f} reward={h['reward']:.6f} "
              f"distinct_edges={h['n_distinct_edges']} train={h['train_seconds']}s")
    print(f"--- final val-dev mean_accuracy={final_eval['mean_accuracy']:.4f} coverage={final_eval['coverage']:.4f} "
          f"capability_accuracy={json.dumps(final_eval['capability_accuracy'], ensure_ascii=False)}")

    # 保存最终专家 & pool
    distill_meta = {
        "method": method, "variant": variant, "plan_source": plan_source,
        "budget_configured": budget_cfg, "budget_effective": env_budget, "rounds": rounds,
        "required_capabilities": required_caps, "connectivity": connectivity_cfg, "reuse": reuse_cfg,
        "plan": plan_to_lists(plan), "kd_scope": kd_scope, "kd_weight": kd_weight,
        "support_k": support_k, "support_weight": support_weight, "episode_seed": episode_seed,
        "seed": seed, "final_partition": "val-dev", "state_partition": "meta-train",
    }
    save_info = save_experts(
        env, output_dir, run_id=run_id, distill_meta=distill_meta, pool_id=run_id, save=save_checkpoints,
    )
    if save_info.get("saved"):
        print(f"--- saved {len(save_info['checkpoints'])} checkpoints; pool={save_info['pool_manifest']}")
    else:
        print("--- checkpoints not saved (--no-save-checkpoints)")

    total_transfers = int(sum(h["n_transfers"] for h in round_infos))
    kd_steps_total = int(sum(t.get("steps", 0) for h in round_infos for t in h["kd_transfers"]))
    after_summary = {
        "partition": "val-dev",
        "capability_accuracy": final_eval.get("capability_accuracy"),
        "per_node_capability": final_eval.get("per_node_capability"),
        "coverage": final_eval.get("coverage"),
        "mean_accuracy": final_eval.get("mean_accuracy"),
    }
    before_summary = None
    if before_final is not None:
        before_summary = {
            "partition": "val-dev",
            "capability_accuracy": before_final.get("capability_accuracy"),
            "per_node_capability": before_final.get("per_node_capability"),
            "coverage": before_final.get("coverage"),
            "mean_accuracy": before_final.get("mean_accuracy"),
        }
    else:
        before_summary = {
            "partition": "meta-train",
            "capability_accuracy": {c: v for c, v in before_state["cap_accuracy_mean"].items() if v is not None},
            "per_node_capability": before_state["cap_accuracy"],
            "coverage": before_state["coverage"],
            "mean_accuracy": before_state["mean_accuracy"],
        }
    delta = None
    try:
        ba = before_summary["capability_accuracy"] or {}
        aa = after_summary["capability_accuracy"] or {}
        delta = {
            "mean_accuracy": float(after_summary["mean_accuracy"] - before_summary["mean_accuracy"]),
            "coverage": float(after_summary["coverage"] - before_summary["coverage"]),
            "capability_accuracy": {c: float(aa[c] - ba[c]) for c in aa if c in ba and aa[c] is not None and ba[c] is not None},
        }
    except Exception:  # noqa: BLE001
        delta = None
    metrics_block = {
        "capability_accuracy": final_eval.get("capability_accuracy"),
        "per_node_capability": final_eval.get("per_node_capability"),
        "coverage": final_eval.get("coverage"),
        "mean_accuracy": final_eval.get("mean_accuracy"),
        "before": before_summary,
        "after": after_summary,
        "before_state": {
            "partition": "meta-train",
            "capability_accuracy": {c: v for c, v in before_state["cap_accuracy_mean"].items() if v is not None},
            "coverage": before_state["coverage"],
            "mean_accuracy": before_state["mean_accuracy"],
        },
        "after_state": {
            "partition": "meta-train",
            "capability_accuracy": {c: v for c, v in after_state["cap_accuracy_mean"].items() if v is not None},
            "coverage": after_state["coverage"],
            "mean_accuracy": after_state["mean_accuracy"],
        },
        "delta": delta,
    }
    elapsed = round(time.time() - t_start, 3)
    metrics = {
        "schema_version": 1,
        "experiment": "E3",
        "method": method,
        "variant": variant,
        "seed": seed,
        "budget": env_budget,
        "budget_configured": budget_cfg,
        "unbounded": method == "complete",
        "rounds": rounds,
        "nodes": node_ids,
        "required_capabilities": required_caps,
        "mock_backbone": bool(env.contains_mock),
        "contains_mock": bool(env.contains_mock),
        "mode": env.mode,
        "node_mock": {n: bool(env.node_meta[n]["mock_backbone"]) for n in env.nodes},
        "partition": "val-dev",
        "state_partition": "meta-train",
        "edges": edges,
        "cost": {
            "elapsed_seconds": elapsed,
            "gpu_seconds": None,
            "train_seconds": round(env._total_train_seconds, 3),
            "state_eval_seconds": round(env._total_eval_seconds, 3),
            "final_eval_seconds": final_eval.get("seconds"),
            "kd_steps_total": kd_steps_total,
            "transfers": total_transfers,
            "device": str(device),
        },
        "metrics": metrics_block,
        "plan": plan_to_lists(plan),
        "plan_source": plan_source,
        "plan_file": plan_file_meta,
        "round_infos": round_infos,
        "final_eval": final_eval,
        "checkpoints": save_info,
        "static_baselines_feasible": {k: bool(v["feasible"]) for k, v in baselines.items()},
        "environment": env_info(device),
        "versions": version_info(),
        "created_at": now_iso(),
        "notes": [
            "本地/云端 E3 静态拓扑蒸馏结果；CPU 冒烟不是 GPU/完整训练结论",
            "state 准确率来自 meta-train 带标签样本；final 指标来自 val-dev；未使用 val-test/test",
            "probe KD 只用无标注 probe；support 只用 support episodes（默认 K=4）；edge 是非本域能力学习入口",
            "无向互学；--direction/--matching 未实现（pending）；complete=unbounded 显式忽略 B",
            "--method none: 空 plan（T 轮空匹配），不要求连通、不训练，作为 No-distillation 下界",
            "kd_weight=0 & support_k>0: K-shot-only（无 teacher 前向；教师 known 仅决定哪些能力可迁移）",
            "mock_backbone=true 时必须按 mock 结果解读；C 真实加载/GPU 未验证",
        ],
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (output_dir / "plan.json").write_text(
        json.dumps({"format": "E4-compatible", "nodes": node_ids, "rounds": plan_to_lists(plan),
                    "method": method, "variant": variant}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "baselines.json").write_text(
        json.dumps({"nodes": node_ids, "budget": budget_cfg, "rounds": rounds,
                    "connectivity": connectivity_cfg, "reuse": reuse_cfg,
                    "native_capabilities": native_caps, "baselines": baselines}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    run_manifest = {
        "schema_version": 1,
        "experiment": "E3",
        "run_id": run_id,
        "name": name,
        "method": method,
        "variant": variant,
        "created_at": now_iso(),
        "argv": sys.argv,
        "config_path": sources.get("config"),
        "config_snapshot": cfg,
        "cli_effective": {
            "budget_configured": budget_cfg, "budget_effective": env_budget, "rounds": rounds,
            "required_capabilities": required_caps, "connectivity": connectivity_cfg,
            "reuse": reuse_cfg, "seed": seed, "kd_scope": kd_scope, "kd_weight": kd_weight,
            "support_k": support_k, "support_weight": support_weight, "episode_seed": episode_seed,
            "kd_steps": kd_steps, "batch_size": batch_size, "support_batch_size": support_batch_size,
            "lr": lr, "weight_decay": weight_decay, "temperature": temperature, "grad_clip": grad_clip,
            "probe_limit": probe_limit, "state_limit": state_limit, "eval_limit": eval_limit,
            "known_threshold": known_threshold, "retrain_known": retrain_known,
            "before_eval": before_eval, "save_checkpoints": save_checkpoints,
            "connectivity_env": env_connectivity, "device": str(device),
        },
        "sources": sources,
        "nodes": node_ids,
        "native_capabilities": native_caps,
        "node_sources": {
            n: {
                "checkpoint": env.node_meta[n].get("checkpoint"),
                "source": env.node_meta[n].get("source"),
                "mock_backbone": bool(env.node_meta[n]["mock_backbone"]),
                "native_capability": env.native_capability[n],
                "total_params": int(env.node_meta[n]["total_params"]),
                "backbone": env.node_meta[n].get("backbone"),
            }
            for n in env.nodes
        },
        "data": {
            "state": {"partition": "meta-train", "limit": state_limit, "source": "datasets/derived/clevr_capability/native_*.jsonl"},
            "final": {"partition": "val-dev", "limit": eval_limit, "source": "datasets/derived/clevr_capability/native_*.jsonl"},
            "probe": {"source": "probe_images/derived_boxes(part=probe)+probe_queries_unalabeled", "limit": probe_limit,
                      "unlabeled": True, "note": "只取框与 program；不取 color/shape/spatial/count 标签或 answer"},
            "support": {"source": "k_shot_episodes.jsonl (support)", "K": support_k, "episode_seed": episode_seed,
                        "note": "仅用于边上非本域能力；每 capability 全局同一 episode"},
            "val_test_used": False,
        },
        "plan": {"source": plan_source, "file": plan_file_meta, "plan": plan_to_lists(plan)},
        "checkpoints": save_info,
        "environment": env_info(device),
        "versions": version_info(),
        "total_seconds": elapsed,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"--- wrote {rel_to_root(output_dir / 'metrics.json')}, run_manifest.json, plan.json, baselines.json")
    print("[ADTL E3] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
