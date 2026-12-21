#!/usr/bin/env python3
"""E1 原生评测（加载 checkpoint 重载后评测；只用 val-dev，绝不用 test/val-test）。

默认评测 checkpoint 的本域能力；--capability 可指定任一能力（非本域头为未训练=零样本诊断），
--capability all 依次评测 color/shape/spatial/count 四能力，用于检查统一四头接口与输出。

指标：
  color/shape: accuracy、macro-F1、逐类 P/R/F1、混淆矩阵
  spatial    : 4 谓词 per-predicate accuracy/P/R/F1、macro-F1、bit accuracy、exact match
  count-exist: count accuracy/MAE/RMSE、exist accuracy/macro-F1
输出：<out-dir>/metrics.json（默认 results/e1-smoke/<checkpoint 相对目录>/）。

示例：
  .venv/bin/python scripts/eval_zeroshot.py \
      --checkpoint checkpoints/e1-smoke/A-color-small/model.pt --limit 16 --device cpu
  .venv/bin/python scripts/eval_zeroshot.py --checkpoint ... --capability all --limit 8
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.config import CHECKPOINTS_E1, RESULTS_E1, rel_to_root, resolve_path  # noqa: E402
from adtl.model import load_checkpoint  # noqa: E402
from adtl.train import (  # noqa: E402
    env_info,
    evaluate_all_capabilities,
    evaluate_capability,
    now_iso,
    resolve_device,
    version_info,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ADTL E1 原生评测（val-dev）")
    ap.add_argument("--checkpoint", required=True, help="model.pt 路径")
    ap.add_argument("--capability", default="native", choices=["native", "all", "color", "shape", "spatial", "count"])
    ap.add_argument("--limit", type=int, default=0, help="val-dev 前 N 条；0=全部（CPU 冒烟用 16 左右）")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--json-name", default="metrics.json")
    ap.add_argument("--dump-predictions", default=None, help="可选：逐样本 predictions JSONL（仅单 capability）")
    ap.add_argument("--num-threads", type=int, default=None)
    return ap.parse_args(argv)


def default_out_dir(ckpt: Path, node_id: str) -> Path:
    try:
        rel = ckpt.resolve().relative_to(CHECKPOINTS_E1.resolve())
        return RESULTS_E1 / rel.parent
    except ValueError:
        return RESULTS_E1 / node_id


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.num_threads:
        import torch

        torch.set_num_threads(args.num_threads)
    ckpt = resolve_path(args.checkpoint)
    device = resolve_device(args.device)
    try:
        expert, payload = load_checkpoint(ckpt, device=str(device))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    meta = payload.get("meta") or {}
    node_id = meta.get("node") or expert.node_id or ckpt.parent.name
    native_cap = expert.native_capability
    capability = native_cap if args.capability == "native" else args.capability
    out_dir = resolve_path(args.out_dir) if args.out_dir else default_out_dir(ckpt, node_id)

    print("=" * 78)
    print(f"[ADTL E1 eval] checkpoint={rel_to_root(ckpt)} node={node_id} native={native_cap} capability={capability}")
    print(f"  device={device} limit={args.limit} batch_size={args.batch_size} partition=val-dev (test 不使用)")
    print(f"  env={json.dumps(env_info(device), ensure_ascii=False)}")
    if meta.get("mock_backbone"):
        print("  NOTE: 该 checkpoint 的 backbone 是 MOCK（非真实 C/权重）；仅管线验证")

    if capability == "all":
        if args.dump_predictions:
            print("ERROR: --dump-predictions 仅支持单一 capability")
            return 2
        result = evaluate_all_capabilities(
            expert, limit=args.limit, batch_size=args.batch_size, device=device, log=print
        )
        metrics_obj = {"capability": "all", "partition": "val-dev", "limit": args.limit, "by_capability": result["by_capability"]}
    else:
        dump = resolve_path(args.dump_predictions) if args.dump_predictions else None
        res = evaluate_capability(
            expert,
            capability,
            limit=args.limit,
            batch_size=args.batch_size,
            device=device,
            log=print,
            dump_predictions=dump,
        )
        metrics_obj = res

    out = {
        "schema_version": 1,
        "created_at": now_iso(),
        "phase": "E1_eval",
        "checkpoint": rel_to_root(ckpt),
        "node": node_id,
        "native_capability": native_cap,
        "requested_capability": args.capability,
        "capability": capability,
        "partition": "val-dev",
        "test_used": False,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "device": str(device),
        "mock_backbone": bool(meta.get("mock_backbone", False)),
        "checkpoint_meta": {
            "created_at": meta.get("created_at"),
            "phase": meta.get("phase"),
            "train_scope": meta.get("train_scope"),
            "data": meta.get("data"),
            "mock_backbone": meta.get("mock_backbone"),
        },
        "metrics": metrics_obj,
        "env": env_info(device),
        "versions": version_info(),
        "note": "E1 原生评测；深度/完整训练结果需 GPU 阶段，本文件不代表 GPU 性能",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / args.json_name
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"--- wrote {rel_to_root(p)}")
    print("[ADTL E1 eval] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
