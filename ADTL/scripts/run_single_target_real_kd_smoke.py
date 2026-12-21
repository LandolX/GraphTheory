#!/usr/bin/env python3
"""Run one v1 target-first plan with the real-KD adapter (no hidden GPU work).

This is intended for a short feasibility gate after local mock tests:
  * load four selected E1 experts (or explicitly labelled mock experts);
  * build a structurally legal target-first plan (or read a JSON plan);
  * run real KD on meta-train/probe/support samples;
  * report target per-capability accuracy and KD logs.

It does NOT train a GNN, does NOT search all 324 selections, does NOT read
val-test, and does NOT imply final composite-task success.  Target success in
this script is the capability-level threshold proxy; final CLEVR execution is
still E5.

Local mock dry run (no E1 weights/GPU):
  .venv/bin/python scripts/run_single_target_real_kd_smoke.py --mock-backbone \
      --nodes A-color-small,B-shape-small,C-spatial-small,D-count-small \
      --target B-shape-small --state-limit 2 --probe-limit 2 --support-k 0 \
      --output-dir results/v1-real-kd-mock-smoke

Cloud pilot (after explicit user approval; checkpoints must exist):
  .venv-train/bin/python scripts/run_single_target_real_kd_smoke.py \
      --checkpoints-dir checkpoints/e1/seed0 \
      --nodes A-color-large,B-shape-medium,C-spatial-large,D-count-large \
      --target B-shape-medium --support-k 4 --state-limit 8 --probe-limit 8
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adtl.config import get_node_config  # noqa: E402
from adtl.model import build_expert_from_node, load_checkpoint  # noqa: E402
from adtl.single_target.env import SingleTargetEnv  # noqa: E402
from adtl.single_target.pool import ExpertPool  # noqa: E402
from adtl.single_target.real_kd import (  # noqa: E402
    RealKDSingleTargetEnv,
    prepare_real_kd_samples,
    save_adapted_target,
)
from adtl.single_target.search import find_plan_for_nodes  # noqa: E402


def _csv(value: str | None) -> list[str]:
    return [x.strip() for x in str(value or "").split(",") if x.strip()]


def _load_plan(path: Path) -> tuple[tuple[tuple[tuple[str, str], ...], ...], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("plan")
    if not isinstance(payload, list):
        raise ValueError("plan JSON 必须是匹配列表，或包含 plan 字段的 dict")
    plan = tuple(
        tuple((str(e[0]), str(e[1])) for e in matching)
        for matching in payload
    )
    return plan, f"file:{path}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", required=True, help="逗号分隔，每个必需组恰一人")
    ap.add_argument("--target", required=True, help="显式目标 v*")
    ap.add_argument("--capabilities", default="color,shape,spatial,count")
    ap.add_argument("--budget", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--plan-file", default=None, help="可选；否则用 v1 理想搜索生成一个合法计划")
    ap.add_argument("--checkpoints-dir", default=None, help="<dir>/<node>/model.pt")
    ap.add_argument("--node-checkpoint", action="append", default=[], metavar="NODE=MODEL.pt")
    ap.add_argument("--mock-backbone", action="store_true", help="本地 dry run：mock 骨干，不冒充真实 E1")
    ap.add_argument("--state-partition", default="meta-train", choices=["meta-train", "val-dev"])
    ap.add_argument("--state-limit", type=int, default=8)
    ap.add_argument("--probe-limit", type=int, default=8)
    ap.add_argument("--support-k", type=int, default=0)
    ap.add_argument("--episode-seed", type=int, default=0)
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--support-weight", type=float, default=1.0)
    ap.add_argument("--kd-steps", type=int, default=1)
    ap.add_argument("--probe-batch-size", type=int, default=4)
    ap.add_argument("--support-batch-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--scope", default="head", choices=["head", "adapter", "full"])
    ap.add_argument("--known-threshold", type=float, default=0.5)
    ap.add_argument("--target-threshold", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=str(ROOT / "results" / "v1-real-kd-mock-smoke"))
    ap.add_argument(
        "--save-target-dir",
        default=None,
        help="保存最终 adapted target 到 <dir>/<target>/model.pt + meta.json（标准 CapabilityExpert checkpoint）",
    )
    ap.add_argument(
        "--overwrite-target",
        action="store_true",
        help="允许覆盖 --save-target-dir 下已存在的 target checkpoint（默认拒绝，避免覆盖已有产物）",
    )
    ap.add_argument(
        "--run-id",
        default=None,
        help="写入 checkpoint meta 的 run 标识（默认 v1-real-kd:<target>:seed<seed>:<output-dir basename>）",
    )
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    run_id = args.run_id or f"v1-real-kd:{args.target}:seed{args.seed}:{out_dir.name}"
    nodes = _csv(args.nodes)
    caps = tuple(_csv(args.capabilities))
    pool = ExpertPool.default()
    from adtl.single_target.selection import selection_from_nodes

    selection = selection_from_nodes(pool, caps, nodes, args.target)

    t_start = time.perf_counter()
    # Plan first (fast, structural) so a bad checkpoint cannot hide an
    # infeasible plan.
    if args.plan_file:
        plan, plan_source = _load_plan(Path(args.plan_file))
    else:
        outcome = find_plan_for_nodes(
            pool, caps, nodes, args.target, budget=args.budget, rounds=args.rounds
        )
        if outcome is None:
            raise SystemExit("找不到该 selection/target 的合法 v1 计划；检查 B/T/nodes")
        plan = outcome.plan
        plan_source = "v1_ideal_search"
    env_check = SingleTargetEnv.from_selection(
        selection, budget=args.budget, rounds=args.rounds
    )
    ok, errors = env_check.check_plan(plan)
    if not ok:
        raise SystemExit(f"计划未通过 v1 结构检查: {errors}")

    if args.save_target_dir:
        existing_target = Path(args.save_target_dir) / args.target / "model.pt"
        if existing_target.exists() and not args.overwrite_target:
            raise SystemExit(
                f"adapted target checkpoint 已存在: {existing_target}；"
                "如确认覆盖请加 --overwrite-target（请不要覆盖已有结果/checkpoint 产物）"
            )

    checkpoints: dict[str, str] = {}
    for item in args.node_checkpoint:
        if "=" not in item:
            raise SystemExit(f"--node-checkpoint 需要 NODE=PATH，收到 {item!r}")
        name, path = item.split("=", 1)
        checkpoints[name.strip()] = path.strip()
    experts = {}
    sources = {}
    for i, node in enumerate(nodes):
        if args.mock_backbone:
            import torch

            torch.manual_seed(int(args.seed) + 1009 * (i + 1))
            model, _cfg = build_expert_from_node(
                get_node_config(node), mock_backbone=True
            )
            experts[node] = model
            sources[node] = {"source": "mock_backbone", "checkpoint": None}
        else:
            path = checkpoints.get(node)
            if path is None and args.checkpoints_dir:
                path = str(Path(args.checkpoints_dir) / node / "model.pt")
            if path is None:
                raise SystemExit(
                    f"{node} 没有 checkpoint；请给 --checkpoints-dir 或 --node-checkpoint，"
                    "或明确使用 --mock-backbone"
                )
            if not Path(path).is_file():
                raise SystemExit(f"checkpoint 不存在: {path}")
            model, payload = load_checkpoint(path, device="cpu")
            meta = payload.get("meta") or {}
            experts[node] = model
            sources[node] = {
                "source": "checkpoint",
                "checkpoint": str(path),
                "mock_backbone": bool(meta.get("mock_backbone", False)),
            }

    data = prepare_real_kd_samples(
        caps,
        probe_limit=args.probe_limit,
        state_limit=args.state_limit,
        support_k=args.support_k,
        episode_seed=args.episode_seed,
        probe_seed=args.probe_seed,
        state_partition=args.state_partition,
    )
    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    env = RealKDSingleTargetEnv(
        selection,
        experts,
        state_samples=data["state"],
        probe_samples=data["probe"],
        support_samples=data["support"],
        budget=args.budget,
        rounds=args.rounds,
        kd_weight=args.kd_weight,
        support_weight=args.support_weight,
        kd_steps=args.kd_steps,
        probe_batch_size=args.probe_batch_size,
        support_batch_size=args.support_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        scope=args.scope,
        device=device,
        seed=args.seed,
        known_threshold=args.known_threshold,
        target_threshold=args.target_threshold,
    )
    initial_target = env.target_accuracy
    initial_accuracy = env.q
    native_accuracy = {
        n: float(initial_accuracy[n][env.native_capability[n]]) for n in nodes
    }
    target_native_cap = env.native_capability[args.target]
    target_native_acc = native_accuracy[args.target]
    warnings: list[str] = []
    for n in nodes:
        if native_accuracy[n] < float(args.known_threshold):
            warnings.append(
                f"{n} 的 native capability {env.native_capability[n]!r} 初始准确率 "
                f"{native_accuracy[n]:.4f} < known_threshold {args.known_threshold}; "
                "v1 初始 known 仍按 native 处理，但这条边可能不会带来有效迁移。"
            )
    if target_native_acc < float(args.target_threshold):
        warnings.append(
            f"target 的 native capability {target_native_cap!r} 初始准确率 "
            f"{target_native_acc:.4f} < target_threshold {args.target_threshold}; "
            "target 不能教，初始 known=native 下没有其他节点能提供该能力的教学，"
            "因此该 native 准确率不会变化，该目标在能力口径下无法成功。"
        )
    t0 = time.perf_counter()
    info = env.run_plan(plan, reset=True)
    seconds = time.perf_counter() - t0

    mock = bool(args.mock_backbone) or any(
        s.get("mock_backbone") for s in sources.values()
    )
    created_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    saved_target = None
    if args.save_target_dir:
        target_meta = {
            "schema_version": 1,
            "label": "v1-real-kd-smoke",
            "route": "docs/24 v1 (frozen 2026-12-19)",
            "run": run_id,
            "run_id": run_id,
            "seed": args.seed,
            "state_partition": args.state_partition,
            "state_limit": args.state_limit,
            "probe_limit": args.probe_limit,
            "support_k": args.support_k,
            "episode_seed": args.episode_seed,
            "probe_seed": args.probe_seed,
            "required_capabilities": list(caps),
            "selected_nodes": list(nodes),
            "target": args.target,
            "plan": [[list(e) for e in m] for m in plan],
            "plan_source": plan_source,
            "sources": sources,
            "mock_backbone": mock,
            "kd": {
                "kd_weight": args.kd_weight,
                "support_weight": args.support_weight,
                "kd_steps": args.kd_steps,
                "scope": args.scope,
                "lr": args.lr,
                "temperature": args.temperature,
                "weight_decay": args.weight_decay,
                "device": str(device),
            },
            "initial_target_q": dict(initial_target),
            "final_target_accuracy": dict(info.target_accuracy),
            "target_success": bool(info.target_success),
            "rounds_used": int(info.rounds_used),
            "execution_cost": int(info.execution_cost),
            "transfer_count": len(info.transfer_results),
            "output_dir": str(out_dir),
            "created_at": created_at,
            "notes": [
                "Standard four-head CapabilityExpert checkpoint of the final adapted target.",
                "Capability-level proxy only; E5 composite-task evaluation is separate.",
                "No val-test; derived boxes and size/material are oracle context as in E5.",
            ],
        }
        saved_target = save_adapted_target(
            env,
            args.save_target_dir,
            meta=target_meta,
            overwrite=args.overwrite_target,
        )

    payload = {
        "schema_version": 1,
        "created_at": created_at,
        "label": "v1-real-kd-smoke",
        "scope": "mock local smoke" if mock else "real-KD pilot",
        "route": "docs/24 v1 (frozen 2026-12-19)",
        "mock": mock,
        "run_id": run_id,
        "seed": args.seed,
        "saved_target": saved_target,
        "note": (
            "Capability-level target proxy only; not final CLEVR/E5 composite-task "
            "accuracy. No GNN and no val-test. Synthetic/mock rows are not paper results."
        ),
        "task": {
            "required_capabilities": list(caps),
            "nodes": list(nodes),
            "target": args.target,
            "budget": args.budget,
            "rounds": args.rounds,
            "target_first": True,
        },
        "plan": [[list(e) for e in m] for m in plan],
        "plan_source": plan_source,
        "sources": sources,
        "data": {
            "state_partition": args.state_partition,
            "state_limit": args.state_limit,
            "probe_limit": args.probe_limit,
            "support_k": args.support_k,
            "episode_seed": args.episode_seed,
            "probe_seed": args.probe_seed,
        },
        "kd": {
            "kd_weight": args.kd_weight,
            "support_weight": args.support_weight,
            "kd_steps": args.kd_steps,
            "scope": args.scope,
            "lr": args.lr,
            "device": str(device),
        },
        "initial_target_accuracy": initial_target,
        "native_accuracy_initial": native_accuracy,
        "target_native_capability": target_native_cap,
        "target_native_accuracy_initial": target_native_acc,
        "warnings": warnings,
        "final_target_accuracy": info.target_accuracy,
        "target_success": info.target_success,
        "terminal_valid": info.terminal_valid,
        "all_nodes_reach_target": info.all_nodes_reach_target,
        "rounds_used": info.rounds_used,
        "execution_cost": info.execution_cost,
        "transfer_count": len(info.transfer_results),
        "transfers": [
            {
                "teacher": r.get("teacher"),
                "student": r.get("student"),
                "capability": r.get("capability"),
                "steps": r.get("steps"),
                "kd_loss": r.get("kd_loss"),
                "support_loss": r.get("support_loss"),
                "total_loss": r.get("total_loss"),
                "seconds": r.get("seconds"),
            }
            for r in info.transfer_results
        ],
        "elapsed_seconds": round(seconds, 3),
        "total_script_seconds": round(time.perf_counter() - t_start, 3),
        "final_state": env.state(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# V1 real-KD adapter smoke",
        "",
        f"- created: {payload['created_at']}",
        f"- run id: {run_id}",
        f"- scope: **{payload['scope']}**",
        f"- mock: {mock}",
        f"- task: {', '.join(caps)}; nodes={', '.join(nodes)}; target={args.target}; "
        f"B={args.budget}, T={args.rounds}",
        f"- plan source: {plan_source}",
        f"- state partition: {args.state_partition}; state_limit={args.state_limit}; "
        f"probe_limit={args.probe_limit}; support_k={args.support_k}",
        "",
        "## Saved target",
        "",
        *(
            [
                f"- checkpoint: `{saved_target['checkpoint']}`",
                f"- meta: `{saved_target['meta']}`",
                f"- sha256: `{saved_target['checkpoint_sha256']}`",
                f"- final target q: {saved_target['final_target_q']}",
                f"- target_success: {saved_target['target_success']}",
            ]
            if saved_target
            else ["- not requested (`--save-target-dir` not set)"]
        ),
        "",
        "## Result",
        "",
        "| metric | value |",
        "|---|---|",
        f"| initial target accuracy | {initial_target} |",
        f"| native accuracy of selected nodes | {native_accuracy} |",
        f"| target native capability / initial accuracy | {target_native_cap} / {target_native_acc} |",
        f"| final target accuracy | {info.target_accuracy} |",
        f"| target success (capability proxy) | {info.target_success} |",
        f"| terminal valid (target-caps + all reach target) | {info.terminal_valid} |",
        f"| rounds used | {info.rounds_used} |",
        f"| execution cost | {info.execution_cost} |",
        f"| KD transfers | {len(info.transfer_results)} |",
        f"| KD wall seconds | {round(seconds, 3)} |",
        "",
        "## Boundary",
        "",
        "- This is the capability-level proxy; final CLEVR composite-task accuracy must use E5.",
        "- No GNN, no val-test. Mock rows are local interface smoke only.",
        *([f"- WARNING: {w}" for w in warnings] or []),
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out_dir / 'summary.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    print(json.dumps(
        {
            "mock": mock,
            "run_id": run_id,
            "saved_target": saved_target["checkpoint"] if saved_target else None,
            "target_accuracy": info.target_accuracy,
            "target_success": info.target_success,
            "rounds_used": info.rounds_used,
            "transfers": len(info.transfer_results),
            "seconds": round(seconds, 3),
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
