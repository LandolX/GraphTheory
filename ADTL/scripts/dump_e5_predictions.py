#!/usr/bin/env python3
"""E5 真实 checkpoint 预测表落盘（val-dev 开发；val-test 仅 --final）。

对 QA 枚举所需的图像与 count/exist 节点（用公开 `build_query_spec`）：

* 图像级：每图像一次前向（N 个 derived boxes）→ color/shape/spatial 标签；
  spatial 为 4 个独立谓词（sigmoid>0.5 ⇒ logit>0），不做 softmax；
* 查询级：count/exist 节点 = `condition_program + op`，喂给 D 头（全图特征 +
  program encoder），按图分组、批量前向；默认复用同一图像的全图 backbone 特征。

输出（E5 adapters 现有两级预测表格式 + manifest）::

    <output-dir>/image_predictions.jsonl
    <output-dir>/query_predictions.jsonl
    <output-dir>/manifest.json

预测严格来自 checkpoint 模型；不使用 GT 能力补洞。size/material 与 derived boxes
是允许的 oracle 上下文/定位输入。本地 CPU 只做小样本管线冒烟；C 真权重仅云上。

示例（本地 CPU smoke；不是模型性能）::

    .venv/bin/python scripts/dump_e5_predictions.py \
      --checkpoint checkpoints/e1-smoke/A-color-small/model.pt \
      --split val-dev --limit-questions 8 --device cpu --smoke \
      --output-dir results/e5-smoke/pipeline/A-color-small

    # 专家池（Lead 的 scripts/make_expert_pool.py 生成的 manifest）
    .venv/bin/python scripts/dump_e5_predictions.py \
      --expert-pool temp_work/e5-pool/manifest.json --expert A-color-medium \
      --split val-dev --device cuda --output-dir results/e5-predictions/A-color-medium
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adtl.config import resolve_path  # noqa: E402
from adtl.e5.checkpoint_provider import (  # noqa: E402
    dump_e5_predictions,
    resolve_checkpoint_from_pool,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="E5 checkpoint → prediction tables (dump)")
    ap.add_argument("--checkpoint", default=None, help="E1/E2 model.pt")
    ap.add_argument("--expert-pool", default=None, help="专家池 manifest（src/adtl/pool.py 格式）")
    ap.add_argument("--expert", default=None, help="专家节点 id（配合 --expert-pool；或作为输出标签）")
    ap.add_argument("--split", choices=("val-dev", "val-test"), default="val-dev")
    ap.add_argument("--qa-file", default=None, help="仅允许对应 split 的 qa_val_dev/qa_val_test")
    ap.add_argument("--derived-boxes", default=None)
    ap.add_argument("--limit-questions", type=int, default=None)
    ap.add_argument("--limit-images", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--query-batch-size", type=int, default=16)
    ap.add_argument("--no-reuse-image-features", action="store_true")
    ap.add_argument("--final", action="store_true", help="仅最终评测：允许 val-test（val-dev 也可标 final）")
    ap.add_argument("--smoke", action="store_true", help="标记 pipeline smoke（非模型性能）")
    ap.add_argument("--run-label", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # --- 守卫：val-test 仅 --final；QA 文件名必须与 split 一致 ---
    if args.split == "val-test" and not args.final:
        print(
            "ERROR: --split val-test 仅允许在显式 --final（最终评测）时使用；"
            "开发请用 --split val-dev。本命令未读取任何 val-test 数据。",
            file=sys.stderr,
        )
        return 2
    expected_qa = "qa_val_dev.jsonl" if args.split == "val-dev" else "qa_val_test.jsonl"
    qa_file_resolved = None
    if args.qa_file:
        qa_path = resolve_path(args.qa_file)
        if qa_path is None or qa_path.name != expected_qa:
            print(
                f"ERROR: --split {args.split} 只允许 {expected_qa}，收到 {Path(args.qa_file).name}；"
                "val-test 仅 --final 最终评测。",
                file=sys.stderr,
            )
            return 2
        qa_file_resolved = str(qa_path)

    if bool(args.checkpoint) == bool(args.expert_pool):
        print("ERROR: 必须且只能给 --checkpoint 或 --expert-pool 之一。", file=sys.stderr)
        return 2
    pool_info = None
    if args.expert_pool:
        if not args.expert:
            print("ERROR: --expert-pool 需要同时给 --expert <node_id>。", file=sys.stderr)
            return 2
        try:
            checkpoint, pool_info = resolve_checkpoint_from_pool(args.expert_pool, args.expert)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: 解析专家池失败: {exc}", file=sys.stderr)
            return 2
    else:
        checkpoint = resolve_path(args.checkpoint)
        if checkpoint is None or not checkpoint.is_file():
            print(f"ERROR: checkpoint 不存在: {args.checkpoint}", file=sys.stderr)
            return 2

    expert_id = args.expert or checkpoint.parent.name
    if args.output_dir:
        out_dir = resolve_path(args.output_dir)
    else:
        out_dir = resolve_path(f"results/e5-predictions/{expert_id}")
    if out_dir is None:  # pragma: no cover
        print("ERROR: 无法解析 --output-dir", file=sys.stderr)
        return 2

    import torch

    from adtl.train import resolve_device

    if args.num_threads:
        torch.set_num_threads(int(args.num_threads))
    try:
        device = resolve_device(args.device)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: 解析 device 失败: {exc}", file=sys.stderr)
        return 2
    try:
        manifest = dump_e5_predictions(
            checkpoint,
            split=args.split,
            qa_file=qa_file_resolved,
            derived_path=(
                str(resolve_path(args.derived_boxes))
                if args.derived_boxes
                else str(ROOT / "datasets/derived/clevr_capability/derived_boxes.jsonl")
            ),
            limit_questions=args.limit_questions,
            limit_images=args.limit_images,
            output_dir=out_dir,
            device=str(device),
            batch_size=args.batch_size,
            query_batch_size=args.query_batch_size,
            reuse_image_features=not args.no_reuse_image_features,
            final=args.final,
            smoke=args.smoke,
            run_label=args.run_label,
            expert_id=expert_id,
            pool_info=pool_info,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: dump 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        "[e5-dump] expert={expert} split={split} n_questions={nq} n_images={ni} "
        "n_query_qa_rows={nqr} n_count_queries={ncc} n_exist_queries={nex} "
        "smoke={smoke} mock_backbone={mock} final={final} elapsed={elapsed}s".format(
            expert=manifest.get("expert"),
            split=manifest.get("split"),
            nq=manifest.get("n_questions"),
            ni=manifest.get("n_images"),
            nqr=manifest.get("n_query_qa_rows"),
            ncc=manifest.get("n_count_queries"),
            nex=manifest.get("n_exist_queries"),
            smoke=manifest.get("smoke"),
            mock=manifest.get("mock_backbone"),
            final=manifest.get("final"),
            elapsed=manifest.get("elapsed_seconds"),
        )
    )
    print(
        f"[e5-dump] checkpoint_sha256={manifest.get('checkpoint_sha256')} "
        f"out={manifest.get('output_dir')}"
    )
    if manifest.get("smoke"):
        print("[e5-dump] NOTE: pipeline smoke（小样本/1 步 checkpoint 等），不是模型性能结论。")
    if manifest.get("mock_backbone"):
        print("[e5-dump] NOTE: mock_backbone=true，backbone 为随机小网络，不代表真实 C/DINOv3。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
