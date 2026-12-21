#!/usr/bin/env python3
"""E4 plan → E3 最终蒸馏 → E5 main 专家池（E5 主结果用）。

GPU runbook 中，E4 的预注册 ours（默认 PPO）在每个 seed 导出
`results/e4/seed<S>/ppo/plan.json`。本脚本对每个 seed：

  1. 调用 `scripts/train_distill.py --plan-file <plan>`，用 E1 专家池执行最终
     蒸馏，默认输出到 `results/e3/seed<S>/final-<algo>`（E3 会保存蒸馏后的
     checkpoints 与 `<output>/expert_pool/manifest.json`）；
  2. 把 E3 的 pool manifest 复制到 `<pool-out>/manifest.json`
     （默认 `checkpoints/expert_pool/e5-main-seed<S>/manifest.json`，E5
     评测与 E6 ablation matrix 使用该路径）；
  3. 用 `src/adtl/pool.py::verify_pool_manifest` 校验，并写一个来源记录。

只做编排，不训练控制器、不读 val-test。默认 main profile 的全量 flags 与
E6 ablation/main matrix 一致；`--probe-limit/--kd-steps/...` 可覆盖（GPU pilot
校准时用）。可续跑：pool 校验通过且 E3 metrics 存在则跳过。

示例（GPU main）::

  .venv-train/bin/python scripts/finalize_main_pool.py --seeds 0,1,2 --algo ppo --device cuda

本地冒烟（small pool + 现成 E4 plan）::

  .venv/bin/python scripts/finalize_main_pool.py --expert-pool checkpoints/expert_pool/e3-smoke-4/manifest.json \
    --seeds 0 --algo smoke --plan-template results/e4-smoke/topology/plan.json \
    --e3-out-template temp_work/lead-finalize/e3-{seed} --pool-out-template temp_work/lead-finalize/pool-{seed} \
    --budget 3 --rounds 2 --probe-limit 2 --state-limit 2 --eval-limit 4 --kd-steps 1 --batch-size 2 --support-k 0 --scope head \
    --device cpu
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adtl.config import ADTL_ROOT, rel_to_root, resolve_path  # noqa: E402
from adtl.pool import now_iso, verify_pool_manifest  # noqa: E402


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ADTL_ROOT / p)


def _render(template: str, seed: int, algo: str) -> str:
    return template.format(seed=seed, algo=algo)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="E4 plan → E3 最终蒸馏 → E5 main pool")
    ap.add_argument("--expert-pool", default="checkpoints/expert_pool/e1-seed0/manifest.json",
                    help="E1 12 节点专家池 manifest（E3 初始专家）")
    ap.add_argument("--seeds", default="0", help="逗号分隔 seed")
    ap.add_argument("--algo", default="ppo", help="E4 预注册 ours 方法（用于 plan/输出命名；默认 ppo）")
    ap.add_argument("--plan-template", default="results/e4/seed{seed}/{algo}/plan.json",
                    help="E4 导出的 plan 路径模板；支持 {seed}/{algo}")
    ap.add_argument("--e3-out-template", default="results/e3/seed{seed}/final-{algo}",
                    help="E3 最终蒸馏输出目录模板")
    ap.add_argument("--pool-out-template", default="checkpoints/expert_pool/e5-main-seed{seed}",
                    help="E5 main 专家池目录模板（写 manifest.json）")
    ap.add_argument("--budget", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=None, help="默认从 plan 的 rounds 数推断")
    ap.add_argument("--support-k", type=int, default=4)
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--support-weight", type=float, default=1.0)
    ap.add_argument("--scope", default="head", choices=["head", "adapter", "full"])
    ap.add_argument("--probe-limit", type=int, default=256)
    ap.add_argument("--state-limit", type=int, default=128)
    ap.add_argument("--kd-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-limit", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--log-root", default="logs/finalize-main")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        print("ERROR: --seeds 为空", file=sys.stderr)
        return 2
    pool_path = _abs(args.expert_pool)
    if not pool_path.is_file():
        print(f"ERROR: E1 expert pool 不存在: {pool_path}", file=sys.stderr)
        return 2
    log_root = _abs(args.log_root)
    log_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema_version": 1, "tool": "scripts/finalize_main_pool.py",
        "started_at": now_iso(), "expert_pool": rel_to_root(pool_path),
        "algo": args.algo, "seeds": seeds, "jobs": [],
    }
    for seed in seeds:
        plan_path = _abs(_render(args.plan_template, seed, args.algo))
        out_dir = _abs(_render(args.e3_out_template, seed, args.algo))
        pool_out_dir = _abs(_render(args.pool_out_template, seed, args.algo))
        pool_out = pool_out_dir / "manifest.json"
        job: dict[str, Any] = {
            "seed": seed, "algo": args.algo, "plan": str(plan_path),
            "e3_output_dir": str(out_dir), "pool_out": str(pool_out),
        }
        if not plan_path.is_file():
            print(f"ERROR: seed={seed} 缺少 E4 plan: {plan_path}（先运行 train_controller --export-plan 或 E6 E4-{args.algo}-s{seed}）",
                  file=sys.stderr)
            return 2
        try:
            plan_payload = json.loads(plan_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"ERROR: plan 非合法 JSON: {plan_path}: {exc}", file=sys.stderr)
            return 2
        rounds = int(args.rounds) if args.rounds is not None else len(plan_payload.get("rounds") or [])
        nodes = plan_payload.get("nodes") or []
        if not nodes or not rounds:
            print(f"ERROR: plan 缺 nodes/rounds: {plan_path}", file=sys.stderr)
            return 2
        job["rounds"] = rounds
        job["nodes"] = nodes

        existing = None
        if pool_out.is_file() and not args.force:
            try:
                existing = verify_pool_manifest(pool_out)
            except Exception:  # noqa: BLE001
                existing = None
        need_run = not (existing and existing.get("ok") and (out_dir / "metrics.json").is_file())
        if not need_run:
            job.update({"status": "skipped_existing", "pool_verify": existing})
            print(f"[skip] seed={seed} pool 已存在且校验通过 -> {pool_out}")
            summary["jobs"].append(job)
            continue
        if args.dry_run:
            job["status"] = "dry_run"
            print(f"[dry-run] seed={seed} E3 plan distill {plan_path} -> {out_dir}; pool -> {pool_out}")
            summary["jobs"].append(job)
            continue

        cmd = [
            args.python, str(ROOT / "scripts/train_distill.py"),
            "--expert-pool", str(pool_path),
            "--nodes", ",".join(str(n) for n in nodes),
            "--plan-file", str(plan_path),
            "--variant", f"e4-{args.algo}-plan",
            "--budget", str(int(args.budget)),
            "--rounds", str(rounds),
            "--required-capabilities", "color,shape,spatial,count",
            "--connectivity", "required", "--reuse", "allow",
            "--support-k", str(int(args.support_k)),
            "--support-weight", str(float(args.support_weight)),
            "--kd-weight", str(float(args.kd_weight)),
            "--scope", args.scope,
            "--probe-limit", str(int(args.probe_limit)),
            "--state-limit", str(int(args.state_limit)),
            "--kd-steps", str(int(args.kd_steps)),
            "--batch-size", str(int(args.batch_size)),
            "--eval-limit", str(int(args.eval_limit)),
            "--episode-seed", str(seed), "--seed", str(seed),
            "--device", args.device,
            "--output-dir", str(out_dir),
        ]
        log_path = log_root / f"seed{seed}-{args.algo}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[run] seed={seed} plan={plan_path} -> {out_dir} (log {log_path})")
        started = time.time()
        with open(log_path, "w", encoding="utf-8") as handle:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
        elapsed = round(time.time() - started, 2)
        if proc.returncode != 0:
            job.update({"status": "failed", "returncode": proc.returncode, "log": str(log_path),
                        "elapsed_seconds": elapsed})
            summary["jobs"].append(job)
            summary["finished_at"] = now_iso()
            _write_summary(summary)
            print(f"ERROR: seed={seed} E3 蒸馏失败 rc={proc.returncode}; 日志 {log_path}", file=sys.stderr)
            return proc.returncode or 1

        e3_pool = out_dir / "expert_pool" / "manifest.json"
        if not e3_pool.is_file():
            print(f"ERROR: E3 未生成 pool manifest: {e3_pool}", file=sys.stderr)
            return 2
        pool_out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(e3_pool, pool_out)
        verify = verify_pool_manifest(pool_out)
        if not verify.get("ok"):
            print(f"ERROR: 复制后的 E5 pool 校验失败: {json.dumps(verify, ensure_ascii=False)}", file=sys.stderr)
            return 2
        meta = {
            "schema_version": 1,
            "pool_id": f"e5-main-seed{seed}",
            "derived_from": {"e3_output": rel_to_root(out_dir), "e3_pool": rel_to_root(e3_pool)},
            "e4_algo": args.algo,
            "e4_plan": rel_to_root(plan_path),
            "seed": seed,
            "created_at": now_iso(),
            "note": "E5 main pool：E3 用 E4 预注册 ours plan 最终蒸馏后的专家；由 scripts/finalize_main_pool.py 生成。",
        }
        (pool_out_dir / "source.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        job.update({"status": "ok", "returncode": 0, "log": str(log_path), "elapsed_seconds": elapsed,
                    "pool_verify": verify, "source": rel_to_root(pool_out_dir / "source.json")})
        summary["jobs"].append(job)
        print(f"[ok] seed={seed} pool={pool_out} nodes={verify['n_nodes']} ok={verify['ok']} elapsed={elapsed}s")

    summary["finished_at"] = now_iso()
    _write_summary(summary)
    return 0


def _write_summary(summary: dict) -> None:
    path = resolve_path("results/finalize-main")
    assert path is not None
    try:
        path.mkdir(parents=True, exist_ok=True)
        (path / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(main())
