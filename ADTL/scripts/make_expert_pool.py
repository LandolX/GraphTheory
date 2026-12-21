#!/usr/bin/env python3
"""构建/校验 E1 专家池 manifest，供 E3/E4/E5 使用。

示例（本地冒烟池；含 mock C，显式允许）::

    .venv/bin/python scripts/make_expert_pool.py \
      --node-checkpoint A-color-small=checkpoints/e1-smoke/A-color-small/model.pt \
      --node-checkpoint B-shape-small=checkpoints/e1-smoke/B-shape-small/model.pt \
      --node-checkpoint C-spatial-small=checkpoints/e1-smoke/C-spatial-small__mock/model.pt \
      --node-checkpoint D-count-small=checkpoints/e1-smoke/D-count-small/model.pt \
      --pool-id e3-smoke-4 --allow-partial --allow-mock \
      --out checkpoints/expert_pool/e3-smoke-4/manifest.json

正式 12 节点池（GPU 阶段）::

    .venv/bin/python scripts/make_expert_pool.py \
      --checkpoints-dir checkpoints/e1-seed0 --pool-id e1-seed0 \
      --out checkpoints/expert_pool/e1-seed0/manifest.json

校验已有 manifest::

    .venv/bin/python scripts/make_expert_pool.py --verify manigest.json

不复制/移动/修改任何 checkpoint；不下载。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adtl.config import list_nodes  # noqa: E402
from adtl.pool import build_pool_manifest, verify_pool_manifest  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ADTL 专家池 manifest 构建/校验")
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument(
        "--checkpoints-dir",
        default=None,
        help="含 <node>/model.pt 的目录（如 checkpoints/e1-seed0）",
    )
    src.add_argument(
        "--verify",
        default=None,
        metavar="MANIFEST.json",
        help="只校验已有 manifest（不构建）",
    )
    ap.add_argument(
        "--node-checkpoint",
        action="append",
        default=[],
        metavar="NODE=MODEL.pt",
        help="显式节点→checkpoint；可重复；与 --checkpoints-dir 合并",
    )
    ap.add_argument("--nodes", default=None, help="逗号分隔的期望节点；默认 nodes.yaml 全 12 个")
    ap.add_argument("--pool-id", default=None)
    ap.add_argument("--out", default=None, help="输出 manifest 路径")
    ap.add_argument("--allow-partial", action="store_true", help="允许缺节点（冒烟）")
    ap.add_argument("--allow-mock", action="store_true", help="允许含 mock backbone（冒烟）")
    ap.add_argument("--no-sha", action="store_true", help="不计算 checkpoint sha256（不推荐）")
    ap.add_argument("--force", action="store_true", help="覆盖已有 manifest")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify:
        result = verify_pool_manifest(args.verify)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 1

    expected = [n.strip() for n in args.nodes.split(",") if n.strip()] if args.nodes else list_nodes()
    node_paths: dict[str, str] = {}
    if args.checkpoints_dir:
        base = Path(args.checkpoints_dir)
        base = base if base.is_absolute() else (ROOT / base)
        for node in expected:
            ckpt = base / node / "model.pt"
            if ckpt.is_file():
                node_paths[node] = str(ckpt)
    for spec in args.node_checkpoint:
        if "=" not in spec:
            print(f"ERROR: --node-checkpoint 需 NODE=PATH，收到 {spec!r}", file=sys.stderr)
            return 2
        node, path = spec.split("=", 1)
        node_paths[node.strip()] = path.strip()
    if not node_paths:
        print("ERROR: 没有发现任何 checkpoint；请给 --checkpoints-dir 或 --node-checkpoint", file=sys.stderr)
        return 2

    pool_id = args.pool_id or (
        Path(args.checkpoints_dir).name if args.checkpoints_dir else "expert-pool"
    )
    out = args.out
    if out is None:
        out = f"checkpoints/expert_pool/{pool_id}/manifest.json"
    out_path = Path(out)
    out_path = out_path if out_path.is_absolute() else (ROOT / out_path)
    if out_path.exists() and not args.force:
        print(f"ERROR: {out_path} 已存在；如确认覆盖请加 --force", file=sys.stderr)
        return 2
    try:
        manifest = build_pool_manifest(
            node_paths,
            pool_id=pool_id,
            out_path=out_path,
            expected_nodes=expected,
            allow_partial=args.allow_partial,
            allow_mock=args.allow_mock,
            verify_sha=not args.no_sha,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"[expert-pool] pool_id={manifest['pool_id']} nodes={len(manifest['nodes'])}/{len(expected)} "
        f"complete={manifest['complete']} contains_mock={manifest['contains_mock']} -> {out_path}"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "nodes"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
