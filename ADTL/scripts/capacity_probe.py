#!/usr/bin/env python3
"""E2 同域容量探针（gate）：teacher -> student（同 native capability）纯 probe 输出分布 KD。

docs/10 §3.4 要求 E2 先做同域容量探针（如 A-large→A-small、D-large→D-small；head/adapter/full），
现有 scripts/train_adapt.py 只支持“非本域 capability + K-shot support”，会拒绝同域目标；本脚本复用 E3
topology 的 KD 算子（输出分布 KD；teacher no_grad/eval；学生 head/adapter/full）做这个 gate。

CLI:
  --teacher-checkpoint / --student-checkpoint，或 --expert-pool <manifest> + --teacher-node/--student-node
  --student-scope head|adapter|full
  --probe-limit / --kd-steps / --batch-size / --eval-limit
  --kd-weight（默认 1.0）；--support-k 默认 0（纯 probe KD；同域可选 support>0 仅作额外消融）
评测：val-dev 上 student 的 native capability，before/after/delta（不评测 test/val-test）。
输出：<output-dir>/metrics.json（experiment="E2_capacity_probe"）+ run_manifest.json。
本地 CPU 冒烟：B-medium→B-small 真实权重（1 步 E1 checkpoint，极小 probe/eval）；或 mock 检查点。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.backbone import CBackboneUnavailableError  # noqa: E402
from adtl.config import ADTL_ROOT as ROOT, rel_to_root, resolve_path  # noqa: E402
from adtl.data import load_k_shot_episode  # noqa: E402
from adtl.model import load_checkpoint  # noqa: E402
from adtl.pool import load_pool_manifest, sha256_file  # noqa: E402
from adtl.topology import build_probe_samples, kd_transfer  # noqa: E402
from adtl.train import (  # noqa: E402
    env_info,
    evaluate_capability,
    now_iso,
    resolve_device,
    set_seed,
    version_info,
)

RESULTS_CAP = ROOT / "results/e3-smoke/capacity"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ADTL E2 同域容量探针（teacher→student probe KD）")
    ap.add_argument("--teacher-checkpoint", default=None)
    ap.add_argument("--student-checkpoint", default=None)
    ap.add_argument("--expert-pool", default=None, help="可选：pool manifest；配合 --teacher-node/--student-node")
    ap.add_argument("--teacher-node", default=None)
    ap.add_argument("--student-node", default=None)
    ap.add_argument("--student-scope", choices=["head", "adapter", "full"], default="head")
    ap.add_argument("--probe-limit", type=int, default=8)
    ap.add_argument("--kd-steps", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4, help="probe batch size")
    ap.add_argument("--support-batch-size", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=16, help="val-dev 前 N 条；0=全部")
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--support-k", type=int, default=0, help="默认 0=纯 probe KD；同域可选 >0 仅作额外消融")
    ap.add_argument("--support-weight", type=float, default=1.0)
    ap.add_argument("--episode-seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--num-threads", type=int, default=None)
    return ap.parse_args(argv)


def _resolve_endpoint(args, role: str) -> tuple[Path, str | None]:
    ckpt = getattr(args, f"{role}_checkpoint")
    node = getattr(args, f"{role}_node")
    if ckpt:
        return resolve_path(ckpt), node
    if args.expert_pool and node:
        manifest = load_pool_manifest(args.expert_pool)
        entries = manifest.get("nodes", {})
        if node not in entries:
            raise KeyError(f"expert pool 无节点 {node!r}；可选 {list(entries)}")
        p = entries[node].get("checkpoint")
        if not p:
            raise ValueError(f"pool 节点 {node} 缺 checkpoint")
        return resolve_path(p), node
    raise ValueError(f"需要 --{role}-checkpoint，或 --expert-pool + --{role}-node")


def _primary(capability: str, metrics: dict) -> dict:
    if capability in ("color", "shape"):
        return {"accuracy": metrics.get("accuracy", 0.0), "macro_f1": metrics.get("macro_f1", 0.0)}
    if capability == "spatial":
        return {
            "bit_accuracy": metrics.get("bit_accuracy", 0.0),
            "macro_f1": metrics.get("macro_f1", 0.0),
            "exact_match": metrics.get("exact_match", 0.0),
        }
    c = metrics.get("count", {})
    e = metrics.get("exist", {})
    return {
        "count_accuracy": c.get("accuracy", 0.0),
        "count_mae": c.get("mae", 0.0),
        "exist_accuracy": e.get("accuracy", 0.0),
        "exist_macro_f1": e.get("macro_f1", 0.0),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    if args.num_threads:
        import torch

        torch.set_num_threads(args.num_threads)
    if args.kd_weight <= 0 and args.support_k <= 0:
        print("ERROR: kd_weight<=0 且 support_k<=0：没有训练信号")
        return 2
    try:
        device = resolve_device(args.device)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: device 不可用: {exc}")
        return 2
    set_seed(args.seed)
    try:
        teacher_ckpt, teacher_arg_node = _resolve_endpoint(args, "teacher")
        student_ckpt, student_arg_node = _resolve_endpoint(args, "student")
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: teacher/student 解析失败: {type(exc).__name__}: {exc}")
        return 2
    teacher_ckpt = Path(teacher_ckpt)
    student_ckpt = Path(student_ckpt)
    for label, p in (("teacher", teacher_ckpt), ("student", student_ckpt)):
        if not p.is_file():
            print(f"ERROR: {label} checkpoint 不存在: {p}")
            return 2
    try:
        teacher, t_payload = load_checkpoint(teacher_ckpt, device=str(device))
        student, s_payload = load_checkpoint(student_ckpt, device=str(device))
    except CBackboneUnavailableError as exc:
        print(f"[C 真实加载不可用] {exc}")
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    t_meta = t_payload.get("meta") or {}
    s_meta = s_payload.get("meta") or {}
    t_node = t_meta.get("node") or teacher_arg_node or teacher_ckpt.parent.name
    s_node = s_meta.get("node") or student_arg_node or student_ckpt.parent.name
    native_t = teacher.native_capability
    native_s = student.native_capability
    if native_t != native_s:
        print(f"ERROR: 容量探针要求同 native capability；teacher={native_t} student={native_s}（跨能力请用 train_adapt.py）")
        return 2
    cap = native_t
    teacher_mock = bool(t_meta.get("mock_backbone", False) or getattr(teacher.backbone, "is_mock", False))
    student_mock = bool(s_meta.get("mock_backbone", False) or getattr(student.backbone, "is_mock", False))
    any_mock = teacher_mock or student_mock
    print("=" * 78)
    print(f"[ADTL E2 capacity_probe] capability={cap} teacher={t_node}({rel_to_root(teacher_ckpt)}) -> "
          f"student={s_node}({rel_to_root(student_ckpt)}) scope={args.student_scope}")
    print(f"  probe_limit={args.probe_limit} kd_steps={args.kd_steps} batch_size={args.batch_size} "
          f"kd_weight={args.kd_weight} support_k={args.support_k} eval_limit={args.eval_limit} seed={args.seed} device={device}")
    print(f"  mock: teacher={teacher_mock} student={student_mock} -> any_mock={any_mock}")
    print(f"  env={json.dumps(env_info(device), ensure_ascii=False)}")
    if any_mock:
        print("  NOTE: 至少一侧 checkpoint 标 mock_backbone=true；结果只证明管线，不代表真实模型容量")

    # probe（无标注；默认同域纯 probe KD）
    probe_samples = build_probe_samples(cap, limit=args.probe_limit, seed=args.seed)
    support_samples: list = []
    support_meta = {"k": args.support_k, "n": 0, "episode_seed": args.episode_seed, "enabled": False}
    if args.support_k > 0:
        ep_meta, support_samples = load_k_shot_episode(capability=cap, K=args.support_k, seed=args.episode_seed)
        support_meta = {
            "k": args.support_k,
            "n": len(support_samples),
            "episode_seed": args.episode_seed,
            "enabled": True,
            "episode_id": ep_meta.get("episode_id"),
            "note": "同域 capacity probe 的 support 是可选额外消融；默认 support_k=0 纯 probe KD（docs/10 K-shot 只用于非本域）",
        }
    print(f"  probe samples={len(probe_samples)} (unlabeled probe pool); support={support_meta}")

    print("\n--- before: val-dev (student / teacher)")
    before_eval = evaluate_capability(student, cap, limit=args.eval_limit, batch_size=args.eval_batch_size, device=device, log=print)
    teacher_eval = evaluate_capability(teacher, cap, limit=args.eval_limit, batch_size=args.eval_batch_size, device=device, log=print)

    print(f"\n--- KD: teacher(no_grad/eval) -> student(scope={args.student_scope})")
    kd_info = kd_transfer(
        teacher,
        student,
        cap,
        probe_samples,
        support_samples,
        teacher_id=t_node,
        student_id=s_node,
        kd_weight=args.kd_weight,
        support_weight=args.support_weight if args.support_k > 0 else 0.0,
        kd_steps=args.kd_steps,
        probe_batch_size=args.batch_size,
        support_batch_size=args.support_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        scope=args.student_scope,
        device=device,
        seed=args.seed,
        grad_clip=args.grad_clip,
        log=print,
    )
    print(f"  kd steps={kd_info['steps']} kd_loss={kd_info['kd_loss']} support_loss={kd_info['support_loss']} "
          f"trainable_params={kd_info['trainable_params']} ({kd_info['seconds']}s)")

    print("\n--- after: val-dev (student)")
    after_eval = evaluate_capability(student, cap, limit=args.eval_limit, batch_size=args.eval_batch_size, device=device, log=print)
    b_primary = _primary(cap, before_eval["metrics"])
    a_primary = _primary(cap, after_eval["metrics"])
    delta = {k: float(a_primary[k] - b_primary[k]) for k in a_primary if k in b_primary}

    elapsed = round(time.time() - t_start, 3)
    output_dir = resolve_path(args.output_dir) if args.output_dir else (RESULTS_CAP / f"{t_node}__to__{s_node}__{args.student_scope}")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "schema_version": 1,
        "experiment": "E2_capacity_probe",
        "method": "capacity_probe",
        "variant": f"{t_node}->{s_node}:{args.student_scope}:support_k={args.support_k}",
        "created_at": now_iso(),
        "seed": args.seed,
        "budget": None,
        "rounds": 0,
        "nodes": [t_node, s_node],
        "required_capabilities": [cap],
        "capability": cap,
        "student_scope": args.student_scope,
        "mock_backbone": any_mock,
        "node_mock": {t_node: teacher_mock, s_node: student_mock},
        "partition": "val-dev",
        "state_partition": None,
        "teacher": {
            "node": t_node,
            "checkpoint": rel_to_root(teacher_ckpt),
            "native_capability": native_t,
            "mock_backbone": teacher_mock,
            "eval": teacher_eval,
        },
        "student": {
            "node": s_node,
            "checkpoint": rel_to_root(student_ckpt),
            "native_capability": native_s,
            "mock_backbone": student_mock,
            "student_scope": args.student_scope,
            "before": before_eval,
            "after": after_eval,
        },
        "probe": {"limit": args.probe_limit, "n": len(probe_samples), "unlabeled": True,
                  "source": "adtl.topology.probe.build_probe_samples (probe unlabeled pool)"},
        "support": support_meta,
        "before": before_eval,
        "after": after_eval,
        "delta": delta,
        "metrics": {
            "before": before_eval["metrics"],
            "after": after_eval["metrics"],
            "teacher": teacher_eval["metrics"],
            "delta": delta,
            "before_primary": b_primary,
            "after_primary": a_primary,
        },
        "kd": kd_info,
        "steps": kd_info["steps"],
        "episodes": {
            "n": 0,
            "support_episode_id": support_meta.get("episode_id"),
            "note": "capacity probe 不是 RL episode；仅 support_k>0 时加载 1 个 support episode（可选消融）",
        },
        "cost": {
            "elapsed_seconds": elapsed,
            "gpu_seconds": None,
            "train_seconds": kd_info["seconds"],
            "eval_seconds": round(before_eval["seconds"] + teacher_eval["seconds"] + after_eval["seconds"], 3),
            "kd_steps": kd_info["steps"],
            "transfers": 1 if kd_info["steps"] > 0 else 0,
            "device": str(device),
        },
        "environment": env_info(device),
        "versions": version_info(),
        "notes": [
            "E2 同域容量探针（gate）；默认纯 probe KD、同域；teacher no_grad/eval；学生 head/adapter/full",
            "本地 CPU 小样本冒烟；不是 GPU/完整训练/容量结论",
            "mock_backbone=true 时结果只证明管线；不得当作真实模型容量",
            "val-dev 评测；未使用 val-test/test",
        ],
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "experiment": "E2_capacity_probe",
        "argv": sys.argv,
        "created_at": now_iso(),
        "sources": {
            "teacher_checkpoint": {"path": rel_to_root(teacher_ckpt), "sha256": sha256_file(teacher_ckpt), "node": t_node, "mock_backbone": teacher_mock},
            "student_checkpoint": {"path": rel_to_root(student_ckpt), "sha256": sha256_file(student_ckpt), "node": s_node, "mock_backbone": student_mock},
        },
        "config": {
            "capability": cap, "student_scope": args.student_scope, "probe_limit": args.probe_limit,
            "kd_steps": args.kd_steps, "batch_size": args.batch_size, "support_batch_size": args.support_batch_size,
            "kd_weight": args.kd_weight, "support_k": args.support_k, "support_weight": args.support_weight,
            "episode_seed": args.episode_seed, "lr": args.lr, "weight_decay": args.weight_decay,
            "temperature": args.temperature, "grad_clip": args.grad_clip, "eval_limit": args.eval_limit,
            "eval_batch_size": args.eval_batch_size, "seed": args.seed, "device": str(device),
        },
        "environment": env_info(device),
        "versions": version_info(),
        "total_seconds": elapsed,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"--- wrote {rel_to_root(output_dir / 'metrics.json')} (delta={delta})")
    print("[ADTL E2 capacity_probe] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
