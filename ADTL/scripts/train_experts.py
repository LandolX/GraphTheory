#!/usr/bin/env python3
"""E1 本域训练：统一 CapabilityExpert（A=color / B=shape / C=spatial / D=count+exist）。

- 训练数据：只用 datasets/derived/clevr_capability/native_* 的 partition=native-train。
- 评估数据：只用 val-dev（绝不用 test/val-test）。
- 训练范围：--train-scope full|head|adapter（head=只训目标能力 head package；adapter=+残差 adapter；full=+backbone）。
- 输出：checkpoint（model.pt + meta.json）与 val-dev 指标（train_eval_metrics.json）；默认路径在
  checkpoints/e1-smoke/<node>/ 与 results/e1-smoke/<node>/（task-8 写范围内）。

本地 CPU 冒烟示例：
  .venv/bin/python scripts/train_experts.py --node A-color-small --train-scope full \
      --max-samples 8 --max-steps 1 --batch-size 4 --epochs 1 --eval-limit 16 --device cpu
C 本地无法真实加载（需要云 .venv-train transformers 5.x）；本地仅允许 --mock-backbone 做管线冒烟。
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.backbone import CBackboneUnavailableError  # noqa: E402
from adtl.config import (  # noqa: E402
    ADTL_ROOT as ROOT,
    CHECKPOINTS_E1,
    DEFAULT_NODES_YAML,
    RESULTS_E1,
    get_node_config,
    rel_to_root,
    resolve_path,
)
from adtl.data import NativeGroupedSource, NativeSampleSource, transform_from_model_config  # noqa: E402
from adtl.model import build_expert_from_node, save_checkpoint  # noqa: E402
from adtl.train import (  # noqa: E402
    env_info,
    evaluate_capability,
    now_iso,
    resolve_device,
    run_grouped_training,
    run_training,
    set_seed,
    version_info,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ADTL E1 本域训练（统一四头 CapabilityExpert）")
    ap.add_argument("--node", required=True, help="12 节点 ID，例如 A-color-small / B-shape-small / D-count-small")
    ap.add_argument("--config", default=str(DEFAULT_NODES_YAML), help="nodes.yaml 路径")
    ap.add_argument("--train-scope", choices=["full", "head", "adapter"], default="full")
    ap.add_argument("--train-mode", choices=["sample", "grouped"], default="sample",
                    help="sample=原逐对象/逐对训练；grouped=按图像分组、一次 forward 全部对象/对（仅 color/shape/spatial；batch-size 此时为图像数）")
    ap.add_argument("--epochs", type=int, default=None, help="默认取 nodes.yaml train.defaults.epochs")
    ap.add_argument("--batch-size", type=int, default=None, help="sample 模式=对象/对数；grouped 模式=图像数")
    ap.add_argument("--lr", type=float, default=None, help="默认取 nodes.yaml train.lr_by_scope[scope]")
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--grad-clip", type=float, default=None)
    ap.add_argument("--max-samples", "--limit", dest="max_samples", type=int, default=0,
                    help="sample 模式=最多样本数；grouped 模式=最多图像数；0=全量（--limit 为别名）")
    ap.add_argument("--max-steps", type=int, default=0, help="优化步上限；0=不限制（冒烟用 1）")
    ap.add_argument("--shuffle-buffer", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda（本地无 GPU 时为 cpu）")
    ap.add_argument("--image-size", type=int, default=None, help="覆盖 nodes.yaml 的 image_size（默认 224）")
    ap.add_argument("--eval-limit", type=int, default=0, help="val-dev 评测前 N 条；0=全部（冒烟用 16 左右）")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--mock-backbone", action="store_true", help="仅本地 C 管线冒烟：随机假 backbone，结果明确标记 mock")
    ap.add_argument("--out-dir", default=None, help="默认 checkpoints/e1-smoke/<node>")
    ap.add_argument("--eval-out-dir", default=None, help="默认 results/e1-smoke/<node>")
    ap.add_argument("--num-threads", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.num_threads:
        import torch

        torch.set_num_threads(args.num_threads)
    node_cfg = get_node_config(args.node, args.config)
    node_id = node_cfg["id"]
    capability = node_cfg["capability"]
    train_defaults = node_cfg.get("train_defaults", {}).get("defaults", {})
    lr_by_scope = node_cfg.get("train_defaults", {}).get("lr_by_scope", {})
    epochs = int(args.epochs if args.epochs is not None else train_defaults.get("epochs", 1))
    batch_size = int(args.batch_size if args.batch_size is not None else train_defaults.get("batch_size", 8))
    lr = float(args.lr if args.lr is not None else lr_by_scope.get(args.train_scope, train_defaults.get("lr", 1e-4)))
    weight_decay = float(args.weight_decay if args.weight_decay is not None else train_defaults.get("weight_decay", 1e-4))
    grad_clip = float(args.grad_clip if args.grad_clip is not None else train_defaults.get("grad_clip", 1.0))
    shuffle_buffer = int(args.shuffle_buffer if args.shuffle_buffer is not None else train_defaults.get("shuffle_buffer", 4096))
    seed = int(args.seed if args.seed is not None else train_defaults.get("seed", 0))
    out_dir = resolve_path(args.out_dir) if args.out_dir else (CHECKPOINTS_E1 / node_id)
    eval_out_dir = resolve_path(args.eval_out_dir) if args.eval_out_dir else (RESULTS_E1 / node_id)
    device = resolve_device(args.device)
    set_seed(seed)

    print("=" * 78)
    print(f"[ADTL E1] node={node_id} capability={capability} scope={args.train_scope} device={device}")
    print(f"  nodes.yaml={rel_to_root(resolve_path(args.config))}")
    print(f"  epochs={epochs} batch_size={batch_size} lr={lr} wd={weight_decay} grad_clip={grad_clip} "
          f"max_samples={args.max_samples} max_steps={args.max_steps} seed={seed}")
    print(f"  out_dir={rel_to_root(out_dir)} eval_out_dir={rel_to_root(eval_out_dir)}")
    print(f"  env={json.dumps(env_info(device), ensure_ascii=False)}")

    try:
        expert, model_cfg = build_expert_from_node(
            node_cfg, mock_backbone=args.mock_backbone, image_size=args.image_size
        )
    except CBackboneUnavailableError as exc:
        print(f"\n[C 真实加载不可用] {exc}")
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1

    print(f"\n--- backbone ({'MOCK' if expert.backbone.is_mock else 'REAL'})")
    print(json.dumps(expert.backbone.describe(), ensure_ascii=False, indent=2))
    print(f"--- adapters: {expert.adapters and len(expert.adapters) or 0} 个，站点={expert.adapter_sites_info}")
    scope_summary = expert.set_train_scope(args.train_scope, capability)
    print("--- trainable summary")
    print(json.dumps(scope_summary, ensure_ascii=False, indent=2))

    transform = transform_from_model_config(model_cfg)
    grouped_mode = args.train_mode == "grouped"
    if grouped_mode and capability == "count":
        print("ERROR: --train-mode grouped 只支持 color/shape/spatial；D-count 请用 sample", file=sys.stderr)
        return 2

    if grouped_mode:
        # 按图像分组：native_color/shape 每图 1 次 forward 覆盖全部对象；native_spatial 每图 1 次 forward
        # 覆盖全部有序对。只改 batch 组织方式，使用全部 native-train 标签，不改切分/评测。
        gsource = NativeGroupedSource(
            capability, "native-train", seed=seed, max_images=args.max_samples
        )
        n_train_labels = sum(
            (len(g["pairs"]) if capability == "spatial" else len(g["labels"]))
            for g in gsource.groups
        )
        print(f"\n--- data: capability={capability} partition=native-train train_mode=grouped "
              f"images={len(gsource)} labels={n_train_labels} (max_images={args.max_samples}; batch=images)")
        train_info = run_grouped_training(
            expert,
            capability,
            lambda epoch: gsource.iter_batches(epoch=epoch, batch_size=batch_size, transform=transform),
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            max_steps=args.max_steps,
            device=device,
        )
        train_stats = {
            "train_images": len(gsource),
            "train_labels_total": int(n_train_labels),
            "train_max_images": args.max_samples,
        }
    else:
        source = NativeSampleSource(
            capability,
            "native-train",
            max_samples=args.max_samples,
            shuffle_buffer=shuffle_buffer,
            seed=seed,
        )
        print(f"\n--- data: capability={capability} partition=native-train train_mode=sample total_rows={source._count} "
              f"effective_this_run={len(source)} (max_samples={args.max_samples})")
        train_info = run_training(
            expert,
            capability,
            lambda epoch: source.iter_samples(epoch=epoch),
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            max_steps=args.max_steps,
            device=device,
            transform=transform,
        )
        train_stats = {
            "train_images": None,
            "train_labels_total": None,
            "train_max_images": None,
            "train_total_rows_in_partition": source._count,
            "train_shuffle_buffer": shuffle_buffer,
        }
    print(f"--- training done: steps={train_info['steps']} final_loss={train_info['final_loss']} mode={train_info.get('train_mode', 'sample')}")

    eval_result = None
    if not args.skip_eval:
        print(f"\n--- train-time eval on val-dev (limit={args.eval_limit})")
        eval_result = evaluate_capability(
            expert,
            capability,
            limit=args.eval_limit,
            batch_size=args.eval_batch_size,
            device=device,
            transform=transform,
            log=print,
        )

    meta = {
        "schema_version": 1,
        "phase": "E1_native",
        "run_id": f"e1:{node_id}:{args.train_scope}:seed{seed}",
        "created_at": now_iso(),
        "node": node_id,
        "native_capability": capability,
        "train_scope": args.train_scope,
        "mock_backbone": bool(args.mock_backbone),
        "backbone": expert.backbone.describe(),
        "adapters": expert.adapter_sites_info,
        "train_scope_summary": scope_summary,
        "data": {
            "train_partition": "native-train",
            "eval_partition": "val-dev",
            "train_mode": args.train_mode,
            "train_file": f"datasets/derived/clevr_capability/native_{capability}.jsonl",
            "train_total_rows_in_partition": train_stats.get("train_total_rows_in_partition"),
            "train_images": train_stats.get("train_images"),
            "train_labels_total": train_stats.get("train_labels_total"),
            "train_max_samples": args.max_samples,
            "train_max_images": train_stats.get("train_max_images"),
            "train_shuffle_buffer": shuffle_buffer,
            "eval_limit": args.eval_limit,
            "test_used": False,
        },
        "training": {
            "epochs_requested": epochs,
            "train_mode": args.train_mode,
            "batch_size": batch_size,
            "batch_size_unit": "images" if grouped_mode else "objects_or_pairs",
            "lr": lr,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "max_steps": args.max_steps,
            "seed": seed,
            "device": str(device),
            "steps": train_info["steps"],
            "final_loss": train_info["final_loss"],
            "history": train_info["history"],
        },
        "train_time_eval": eval_result,
        "model_config": model_cfg,
        "env": env_info(device),
        "versions": version_info(),
        "notes": [
            "本地 CPU 小样本冒烟；不是 GPU/完整训练结果",
            "grouped 模式按图像合并对象/对：一次 forward 覆盖一张图的全部对象与全部 N×N 有序对；只改 batch 组织，不改切分/标签/评测",
            "head=目标能力 head package（含其输入投影/query program encoder），backbone 冻结",
            "mock_backbone=True 时 backbone 为随机假网络，不代表真实 C/DINOv3",
            "derived boxes 为近似框（非 GT bbox）；标签来自锁定派生数据",
        ],
    }
    ckpt_path = out_dir / "model.pt"
    save_checkpoint(ckpt_path, expert, meta)
    print(f"\n--- saved checkpoint: {rel_to_root(ckpt_path)} (meta: {rel_to_root(ckpt_path.with_name('meta.json'))})")

    if eval_result is not None:
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        out_json = {
            "schema_version": 1,
            "created_at": now_iso(),
            "phase": "E1_train_time_eval",
            "checkpoint": rel_to_root(ckpt_path),
            "node": node_id,
            "native_capability": capability,
            "mock_backbone": bool(args.mock_backbone),
            "device": str(device),
            "partition": "val-dev",
            "limit": args.eval_limit,
            "result": eval_result,
            "env": env_info(device),
            "versions": version_info(),
        }
        p = eval_out_dir / "train_eval_metrics.json"
        p.write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"--- wrote {rel_to_root(p)}")
    print("[ADTL E1] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
