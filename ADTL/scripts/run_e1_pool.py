#!/usr/bin/env python3
"""E1 12 节点专家池构建（GPU 阶段 runbook 用；本地只能 dry-run 或 mock）。

按 `configs/train/e1_pool.yaml` 依次调用 `scripts/train_experts.py`，每个 seed×node
产出：

  checkpoints/e1/seed<seed>/<node>/{model.pt,meta.json}
  results/e1/seed<seed>/<node>/train_eval_metrics.json
  logs/e1/seed<seed>/<node>.log

并用 `src/adtl/pool.py` 生成 `checkpoints/expert_pool/e1-seed<seed>/manifest.json`。
默认跳过已完成节点（可续跑）；`--force` 重跑；`--dry-run` 只打印。

示例::

  # 本地/云端先 dry-run 看命令
  .venv-train/bin/python scripts/run_e1_pool.py --seeds 0 --dry-run
  # GPU 上正式跑（12 节点；C 需要 .venv-train 的 transformers 5.x）
  .venv-train/bin/python scripts/run_e1_pool.py --seeds 0 --device cuda
  # 只重跑某几个节点
  .venv-train/bin/python scripts/run_e1_pool.py --seeds 0 --nodes A-color-medium,D-count-small --force
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adtl.config import ADTL_ROOT, list_nodes, load_yaml, resolve_path  # noqa: E402
from adtl.pool import build_pool_manifest, now_iso  # noqa: E402


def _abs(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ADTL_ROOT / p)


def _node_settings(config: dict, node: str) -> dict:
    defaults = dict(config.get("defaults") or {})
    settings = dict(defaults)
    settings.update((config.get("nodes") or {}).get(node) or {})
    return settings


def build_node_command(
    *,
    python: str,
    config: dict,
    node: str,
    seed: int,
    device: str,
    out_root: str,
    results_root: str,
    cfg_path: str,
    allow_mock: bool = False,
) -> list[str]:
    s = _node_settings(config, node)
    out_dir = _abs(out_root) / f"seed{seed}" / node
    eval_dir = _abs(results_root) / f"seed{seed}" / node
    cmd = [
        python,
        str(ROOT / "scripts/train_experts.py"),
        "--node", node,
        "--train-scope", str(s.get("scope", "full")),
        "--train-mode", str(s.get("train_mode", "sample")),
        "--epochs", str(int(s.get("epochs", 1))),
        "--batch-size", str(int(s.get("batch_size", 8))),
        "--lr", str(float(s.get("lr", 1e-4))),
        "--seed", str(int(seed)),
        "--device", str(device),
        "--eval-limit", str(int(s.get("eval_limit", 2048))),
        "--eval-batch-size", str(int(s.get("eval_batch_size", 64))),
        "--out-dir", str(out_dir),
        "--eval-out-dir", str(eval_dir),
    ]
    max_samples = int(s.get("max_samples", 0) or 0)
    if max_samples:
        cmd += ["--max-samples", str(max_samples)]
    if s.get("num_threads"):
        cmd += ["--num-threads", str(int(s["num_threads"]))]
    if allow_mock:
        cmd += ["--mock-backbone"]
    return cmd


def _already_done(out_dir: Path, eval_dir: Path) -> bool:
    # train_experts.py 写 train_eval_metrics.json（metrics.json 是 eval_zeroshot 的输出）
    return (out_dir / "model.pt").is_file() and (eval_dir / "train_eval_metrics.json").is_file()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="E1 12 节点专家池批量训练（可续跑）")
    ap.add_argument("--config", default=str(ROOT / "configs/train/e1_pool.yaml"))
    ap.add_argument("--seeds", default="0", help="逗号分隔 seed，如 0 或 0,1,2")
    ap.add_argument("--nodes", default=None, help="逗号分隔节点；默认全部 12 个")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--python", default=sys.executable, help="调用 train_experts.py 的解释器（默认当前）")
    ap.add_argument("--out-root", default="checkpoints/e1")
    ap.add_argument("--results-root", default="results/e1")
    ap.add_argument("--pool-root", default="checkpoints/expert_pool")
    ap.add_argument("--log-root", default="logs/e1")
    ap.add_argument("--force", action="store_true", help="已存在也重跑")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--allow-mock", action="store_true", help="把 --mock-backbone 传给 train_experts（仅调试）")
    ap.add_argument("--allow-partial", action="store_true", help="允许 pool 缺节点（仅调试）")
    ap.add_argument("--skip-pool", action="store_true", help="不生成 expert-pool manifest")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config_path = _abs(args.config)
    config = load_yaml(config_path)
    expected_nodes = list_nodes()
    if args.nodes:
        nodes = [n.strip() for n in args.nodes.split(",") if n.strip()]
        unknown = [n for n in nodes if n not in expected_nodes]
        if unknown:
            print(f"ERROR: 未知节点 {unknown}", file=sys.stderr)
            return 2
    else:
        nodes = expected_nodes
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    summary: dict[str, Any] = {
        "schema_version": 1,
        "tool": "scripts/run_e1_pool.py",
        "started_at": now_iso(),
        "config": str(config_path),
        "seeds": seeds,
        "nodes": nodes,
        "device": args.device,
        "dry_run": bool(args.dry_run),
        "jobs": [],
        "pools": [],
    }
    log_root = _abs(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        for node in nodes:
            s = _node_settings(config, node)
            out_dir = _abs(args.out_root) / f"seed{seed}" / node
            eval_dir = _abs(args.results_root) / f"seed{seed}" / node
            cmd = build_node_command(
                python=args.python,
                config=config,
                node=node,
                seed=seed,
                device=args.device,
                out_root=args.out_root,
                results_root=args.results_root,
                cfg_path=str(config_path),
                allow_mock=args.allow_mock,
            )
            record: dict[str, Any] = {
                "seed": seed,
                "node": node,
                "scope": s.get("scope"),
                "out_dir": str(out_dir),
                "eval_dir": str(eval_dir),
                "command": cmd,
            }
            if not args.force and _already_done(out_dir, eval_dir):
                record["status"] = "skipped_existing"
                print(f"[skip] seed={seed} node={node} (checkpoint + metrics 已存在；--force 重跑)")
                summary["jobs"].append(record)
                continue
            if args.dry_run:
                record["status"] = "dry_run"
                print("[dry-run] " + " ".join(cmd))
                summary["jobs"].append(record)
                continue

            log_path = log_root / f"seed{seed}" / f"{node}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[run] seed={seed} node={node} scope={s.get('scope')} -> {log_path}")
            started = time.time()
            with open(log_path, "w", encoding="utf-8") as log_handle:
                proc = subprocess.run(cmd, cwd=str(ROOT), stdout=log_handle, stderr=subprocess.STDOUT)
            elapsed = round(time.time() - started, 2)
            record.update({"status": "ok" if proc.returncode == 0 else "failed",
                           "returncode": proc.returncode, "elapsed_seconds": elapsed,
                           "log": str(log_path)})
            print(f"[{'ok' if proc.returncode == 0 else 'FAIL'}] seed={seed} node={node} "
                  f"rc={proc.returncode} elapsed={elapsed}s")
            summary["jobs"].append(record)
            if proc.returncode != 0 and not args.continue_on_error:
                summary["finished_at"] = now_iso()
                _write_summary(args, seeds, summary)
                return proc.returncode or 1

        if not args.dry_run and not args.skip_pool:
            node_paths: dict[str, str] = {}
            for node in expected_nodes:
                ckpt = _abs(args.out_root) / f"seed{seed}" / node / "model.pt"
                if ckpt.is_file():
                    node_paths[node] = str(ckpt)
            pool_out = _abs(args.pool_root) / f"e1-seed{seed}" / "manifest.json"
            try:
                manifest = build_pool_manifest(
                    node_paths,
                    pool_id=f"e1-seed{seed}",
                    out_path=pool_out,
                    allow_partial=args.allow_partial,
                    allow_mock=args.allow_mock,
                )
                summary["pools"].append(
                    {"seed": seed, "manifest": str(pool_out), "nodes": len(manifest["nodes"]),
                     "complete": manifest["complete"]}
                )
                print(f"[pool] seed={seed} nodes={len(manifest['nodes'])}/12 complete={manifest['complete']} -> {pool_out}")
            except (ValueError, FileNotFoundError) as exc:
                print(f"ERROR: pool manifest 未生成（seed={seed}）: {exc}", file=sys.stderr)
                summary["finished_at"] = now_iso()
                _write_summary(args, seeds, summary)
                return 2

    summary["finished_at"] = now_iso()
    _write_summary(args, seeds, summary)
    failed = [j for j in summary["jobs"] if j.get("status") == "failed"]
    return 1 if failed else 0


def _write_summary(args, seeds, summary) -> None:
    if args.dry_run:
        return
    path = _abs(args.results_root) / "pool_run_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
