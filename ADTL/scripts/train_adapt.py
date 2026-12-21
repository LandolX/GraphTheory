#!/usr/bin/env python3
"""E2 K-shot 跨能力适配（支持 head|adapter|full 三种可训练范围；支持可选 teacher-KD）。

- 起点：E1 checkpoint（CapabilityExpert，统一四头）。
- 目标能力：必须是非本域能力（capability != checkpoint 的本域；例如 A-color-small -> shape）。
- 支持集：只用 support 的 k_shot_episodes.jsonl；--capability/--K/--episode-seed 选确定性 episode。
- 评估：只用 val-dev（适配前/后各一次；默认评测目标能力）。
- 核心已实现：监督 K-shot（CE/BCE）。
- 加分项已实现：--kd-teacher <checkpoint> 输出分布 KD（KL/soft-BCE；跨架构不需要特征同维）；
  本地只验证 KD 连接/反向传播，效果未验证；无 teacher 时纯监督。

示例（本地 CPU 冒烟）：
  .venv/bin/python scripts/train_adapt.py \
      --checkpoint checkpoints/e1-smoke/A-color-small/model.pt \
      --capability shape --K 2 --episode-seed 0 --train-scope head \
      --epochs 2 --max-steps 2 --batch-size 4 --eval-limit 16 --device cpu
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import traceback
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.config import (  # noqa: E402
    CHECKPOINTS_E1,
    DEFAULT_NODES_YAML,
    RESULTS_E1,
    load_nodes_config,
    rel_to_root,
    resolve_path,
)
from adtl.data import load_k_shot_episode, transform_from_model_config  # noqa: E402
from adtl.model import load_checkpoint, save_checkpoint  # noqa: E402
from adtl.train import (  # noqa: E402
    env_info,
    evaluate_capability,
    now_iso,
    resolve_device,
    run_training,
    set_seed,
    version_info,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ADTL E2 K-shot 跨能力适配（head|adapter|full）")
    ap.add_argument("--checkpoint", required=True, help="E1 checkpoint（model.pt）")
    ap.add_argument("--capability", choices=["color", "shape", "spatial", "count"], default=None,
                    help="目标能力（非本域）；可用 --episode-id 代替")
    ap.add_argument("--K", type=int, default=None, choices=[1, 2, 4, 8, 16])
    ap.add_argument("--episode-seed", type=int, default=None, choices=[0, 1, 2, 3, 4],
                    help="k_shot_episodes.jsonl 的 seed（不是优化随机种子；优化种子用 --train-seed）")
    ap.add_argument("--episode-id", default=None, help="直接指定 episode_id（如 shape:seed0:K2）")
    ap.add_argument("--train-scope", choices=["head", "adapter", "full"], default="head")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--grad-clip", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=0, help="优化/shuffle 随机种子")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval-limit", type=int, default=0, help="val-dev 评测前 N 条；0=全部")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--skip-before-eval", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--kd-teacher", default=None, help="可选：teacher checkpoint（输出分布 KD）")
    ap.add_argument("--kd-weight", type=float, default=None)
    ap.add_argument("--kd-temperature", type=float, default=None)
    ap.add_argument("--dump-predictions", default=None, help="可选：适配后 val-dev 逐样本 predictions JSONL")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--metrics-dir", default=None)
    ap.add_argument("--num-threads", type=int, default=None)
    return ap.parse_args(argv)


def _primary_metric(capability: str, metrics: dict) -> dict:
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
    if args.num_threads:
        import torch

        torch.set_num_threads(args.num_threads)
    if args.episode_id is None and (args.capability is None or args.K is None or args.episode_seed is None):
        print("ERROR: 需要 --capability + --K + --episode-seed，或直接给 --episode-id")
        return 2

    nodes_cfg = load_nodes_config(DEFAULT_NODES_YAML)
    e2_defaults = nodes_cfg.get("train", {}).get("e2", {})
    lr_by_scope = nodes_cfg.get("train", {}).get("lr_by_scope", {})
    epochs = int(args.epochs if args.epochs is not None else e2_defaults.get("epochs", 2))
    batch_size = int(args.batch_size if args.batch_size is not None else e2_defaults.get("batch_size", 8))
    lr = float(args.lr if args.lr is not None else lr_by_scope.get(args.train_scope, 1e-3))
    weight_decay = float(args.weight_decay if args.weight_decay is not None else e2_defaults.get("weight_decay", 1e-4))
    grad_clip = float(args.grad_clip if args.grad_clip is not None else e2_defaults.get("grad_clip", 1.0))
    kd_weight = float(args.kd_weight if args.kd_weight is not None else e2_defaults.get("kd_weight", 0.5))
    kd_temperature = float(args.kd_temperature if args.kd_temperature is not None else e2_defaults.get("kd_temperature", 2.0))
    device = resolve_device(args.device)
    set_seed(args.train_seed)

    ckpt = resolve_path(args.checkpoint)
    try:
        expert, payload = load_checkpoint(ckpt, device=str(device))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    meta0 = payload.get("meta") or {}
    node_id = meta0.get("node") or expert.node_id or ckpt.parent.name
    native_cap = expert.native_capability

    try:
        ep_meta, support_samples = load_k_shot_episode(
            capability=args.capability,
            K=args.K,
            seed=args.episode_seed,
            episode_id=args.episode_id,
        )
    except KeyError as exc:
        print(f"ERROR: {exc}")
        return 2
    target_cap = ep_meta["capability"]
    if target_cap == native_cap:
        print(
            f"ERROR: E2 目标能力必须是非本域能力：expert native={native_cap}, target={target_cap}。"
            "（K-shot 仅用于非本域能力；请换 capability）"
        )
        return 2

    episode_seed = ep_meta["seed"]
    run_id = args.episode_id or f"{node_id}__to_{target_cap}_K{ep_meta['K']}_seed{episode_seed}_{args.train_scope}"
    out_dir = resolve_path(args.out_dir) if args.out_dir else (CHECKPOINTS_E1 / "e2" / run_id)
    metrics_dir = resolve_path(args.metrics_dir) if args.metrics_dir else (RESULTS_E1 / "e2" / run_id)

    print("=" * 78)
    print(f"[ADTL E2] expert={node_id} native={native_cap} -> target={target_cap} scope={args.train_scope} device={device}")
    print(f"  checkpoint={rel_to_root(ckpt)}")
    print(f"  episode={ep_meta['episode_id']} K={ep_meta['K']} seed={episode_seed} n_samples={len(support_samples)} "
          f"classes={ep_meta['class_order']}")
    print(f"  epochs={epochs} batch_size={batch_size} lr={lr} wd={weight_decay} grad_clip={grad_clip} "
          f"max_steps={args.max_steps} train_seed={args.train_seed}")
    print(f"  out_dir={rel_to_root(out_dir)} metrics_dir={rel_to_root(metrics_dir)}")
    print(f"  env={json.dumps(env_info(device), ensure_ascii=False)}")
    if meta0.get("mock_backbone"):
        print("  NOTE: 该 checkpoint 的 backbone 是 MOCK（非真实 C/权重）；仅管线验证")

    teacher = None
    teacher_meta = None
    if args.kd_teacher:
        teacher_ckpt = resolve_path(args.kd_teacher)
        try:
            teacher, t_payload = load_checkpoint(teacher_ckpt, device=str(device))
            teacher_meta = {
                "checkpoint": rel_to_root(teacher_ckpt),
                "node": (t_payload.get("meta") or {}).get("node") or teacher.node_id,
                "native_capability": teacher.native_capability,
                "mock_backbone": bool((t_payload.get("meta") or {}).get("mock_backbone", False)),
                "trained_for_target_capability": teacher.native_capability == target_cap,
            }
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            print(f"  teacher-KD: {json.dumps(teacher_meta, ensure_ascii=False)} weight={kd_weight} T={kd_temperature}")
            if target_cap != teacher.native_capability:
                print("  WARN: teacher 本域 != 目标能力；KD 仅验证数据流，不代表有效教师信号")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return 1

    scope_summary = expert.set_train_scope(args.train_scope, target_cap)
    print("\n--- trainable summary")
    print(json.dumps(scope_summary, ensure_ascii=False, indent=2))
    transform = transform_from_model_config(expert.model_cfg)

    before = None
    if not args.skip_eval and not args.skip_before_eval:
        print(f"\n--- before adaptation: eval target capability={target_cap} on val-dev (limit={args.eval_limit})")
        before = evaluate_capability(
            expert, target_cap, limit=args.eval_limit, batch_size=args.eval_batch_size, device=device, log=print
        )

    print(f"\n--- K-shot training on support episode {ep_meta['episode_id']} ({len(support_samples)} samples, "
          f"target={target_cap}, scope={args.train_scope})")
    base_samples = list(support_samples)

    def epoch_iter(epoch: int):
        rng = random.Random(args.train_seed * 100003 + epoch * 7919)
        order = list(range(len(base_samples)))
        rng.shuffle(order)
        return [base_samples[i] for i in order]

    train_info = run_training(
        expert,
        target_cap,
        epoch_iter,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        max_steps=args.max_steps,
        device=device,
        transform=transform,
        teacher=teacher,
        kd_weight=kd_weight,
        kd_temperature=kd_temperature,
    )
    print(f"--- training done: steps={train_info['steps']} final_loss={train_info['final_loss']}")

    after = None
    if not args.skip_eval:
        print(f"\n--- after adaptation: eval target capability={target_cap} on val-dev (limit={args.eval_limit})")
        dump = resolve_path(args.dump_predictions) if args.dump_predictions else None
        after = evaluate_capability(
            expert,
            target_cap,
            limit=args.eval_limit,
            batch_size=args.eval_batch_size,
            device=device,
            log=print,
            dump_predictions=dump,
        )

    delta = None
    if before is not None and after is not None:
        b = _primary_metric(target_cap, before["metrics"])
        a = _primary_metric(target_cap, after["metrics"])
        delta = {k: (a[k] - b[k]) for k in a if k in b}

    meta = {
        "schema_version": 1,
        "phase": "E2_k_shot",
        "run_id": run_id,
        "created_at": now_iso(),
        "node": node_id,
        "native_capability": native_cap,
        "target_capability": target_cap,
        "train_scope": args.train_scope,
        "mock_backbone": bool(meta0.get("mock_backbone", False)),
        "base_checkpoint": rel_to_root(ckpt),
        "backbone": expert.backbone.describe(),
        "adapters": expert.adapter_sites_info,
        "train_scope_summary": scope_summary,
        "episode": ep_meta,
        "support": {
            "source": "datasets/derived/clevr_capability/k_shot_episodes.jsonl",
            "partition": "support",
            "episode_id": ep_meta["episode_id"],
            "n_samples": len(support_samples),
            "n_classes": ep_meta.get("n_classes"),
            "K": ep_meta.get("K"),
            "seed": episode_seed,
        },
        "kd": {
            "enabled": teacher is not None,
            "weight": kd_weight if teacher is not None else 0.0,
            "temperature": kd_temperature if teacher is not None else None,
            "teacher": teacher_meta,
            "local_note": "仅本地冒烟 KD 数据流/反向传播；效果未验证" if teacher is not None else None,
        },
        "training": {
            "epochs_requested": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "max_steps": args.max_steps,
            "train_seed": args.train_seed,
            "device": str(device),
            "steps": train_info["steps"],
            "final_loss": train_info["final_loss"],
            "history": train_info["history"],
        },
        "eval": {
            "partition": "val-dev",
            "limit": args.eval_limit,
            "before": before,
            "after": after,
            "delta": delta,
            "test_used": False,
        },
        "model_config": expert.model_cfg,
        "env": env_info(device),
        "versions": version_info(),
        "notes": [
            "本地 CPU K-shot 小样本冒烟；不是 GPU/完整训练结果",
            "target 为非本域能力；K-shot 只用 support episodes；评估只用 val-dev",
            "head=目标能力 head package；adapter=+残差 adapter；full=+backbone 全参",
            "四头接口/256-d embedding 与 E1 相同；可被后续 E3 蒸馏复用",
        ],
    }
    ckpt_path = out_dir / "model.pt"
    save_checkpoint(ckpt_path, expert, meta)
    print(f"\n--- saved adapted checkpoint: {rel_to_root(ckpt_path)}")

    if before is not None or after is not None:
        metrics_dir.mkdir(parents=True, exist_ok=True)
        out = {
            "schema_version": 1,
            "created_at": now_iso(),
            "phase": "E2_k_shot_eval",
            "run_id": run_id,
            "node": node_id,
            "native_capability": native_cap,
            "target_capability": target_cap,
            "train_scope": args.train_scope,
            "checkpoint": rel_to_root(ckpt_path),
            "base_checkpoint": rel_to_root(ckpt),
            "mock_backbone": bool(meta0.get("mock_backbone", False)),
            "device": str(device),
            "partition": "val-dev",
            "limit": args.eval_limit,
            "before": before,
            "after": after,
            "delta": delta,
            "support": meta["support"],
            "kd": meta["kd"],
            "env": env_info(device),
            "versions": version_info(),
        }
        p = metrics_dir / "metrics.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"--- wrote {rel_to_root(p)}")
    print("[ADTL E2] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
