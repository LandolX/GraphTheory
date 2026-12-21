"""E1/E2 本地 CPU 小样本冒烟编排器（task-8）。

用法（在 ADTL 根）：
  .venv/bin/python src/adtl/smoke.py --config configs/train/smoke_e1e2.yaml
  .venv/bin/python src/adtl/smoke.py --dry-run        # 只打印命令
  .venv/bin/python src/adtl/smoke.py --skip-pytest --skip-c-static

流程：E1 训练（真实 A-small/B-small/D-small + head/adapter + B-medium 可选 + C mock）
      -> eval_zeroshot 重载评测
      -> E2 K-shot（head/adapter/full、count/spatial/color 目标、teacher-KD、C mock）
      -> C 静态检查 -> pytest。
所有子进程命令、退出码、耗时与日志路径写入 logs/train-smoke/smoke_summary.json
（同时复制到 results/e1-smoke/smoke_summary.json）。
注意：只验证管线可运行，不代表训练收敛/GPU 性能/真实 C。
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[2]
if str(ADTL_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.config import (  # noqa: E402
    DEFAULT_SMOKE_YAML,
    LOGS_ROOT,
    load_yaml,
    rel_to_root,
    resolve_path,
)


def _c_static() -> tuple[int, dict]:
    import transformers

    from adtl.backbone import CBackboneUnavailableError, c_ckpt_static_report, load_backbone
    from adtl.config import get_node_config

    reports = {}
    ok = True
    for tier in ("small", "medium", "large"):
        node = get_node_config(f"C-spatial-{tier}")
        rep = c_ckpt_static_report(node["backbone"]["ckpt"])
        rep["expected_model_type"] = node["backbone"]["expect_model_type"]
        rep["model_type_match"] = rep["backbone_config"].get("model_type") == node["backbone"]["expect_model_type"]
        reports[tier] = rep
        if not rep["model_type_match"]:
            ok = False
    major = int(str(transformers.__version__).split(".")[0])
    real_status: object
    if major < 5:
        try:
            load_backbone(get_node_config("C-spatial-small")["backbone"], feature_dim=384)
            real_status = "unexpected_success"
            ok = False
        except CBackboneUnavailableError as exc:
            real_status = {"status": "unavailable_as_expected", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            real_status = {"status": "unexpected_error", "error": f"{type(exc).__name__}: {exc}"}
            ok = False
    else:
        real_status = {
            "status": "not_exercised",
            "note": "transformers>=5 环境；真实 C 加载/前向请走 cloud 的 scripts/env/verify_train_env.py --load-models",
        }
    return (0 if ok else 1), {
        "schema_version": 1,
        "transformers": transformers.__version__,
        "reports": reports,
        "real_load": real_status,
        "note": "C 只在本地做静态核对 + mock 管线；未声称真实 C 已加载/前向",
    }


def run_cmd(kind: str, name: str, cmd: list[str], log_path: Path, *, dry_run: bool = False) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    print(f"\n$ {cmd_str}\n  (log -> {rel_to_root(log_path)})")
    if dry_run:
        return {"kind": kind, "name": name, "cmd": cmd, "rc": None, "seconds": 0.0, "log": rel_to_root(log_path)}
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"$ {cmd_str}\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ADTL_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    secs = round(time.time() - t0, 2)
    print(f"  -> rc={rc} ({secs}s)")
    return {"kind": kind, "name": name, "cmd": cmd, "rc": rc, "seconds": secs, "log": rel_to_root(log_path)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ADTL E1/E2 本地 CPU 冒烟编排器")
    ap.add_argument("--config", default=str(DEFAULT_SMOKE_YAML))
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--skip-c-static", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_yaml(resolve_path(args.config))
    py = sys.executable
    adtl_root = ADTL_ROOT
    logs = LOGS_ROOT
    results: list[dict] = []
    t_start = time.time()

    # ---------------- E1 training ----------------
    for run in cfg.get("e1", []):
        artifact = run["artifact"]
        ckpt_dir = adtl_root / "checkpoints/e1-smoke" / artifact
        res_dir = adtl_root / "results/e1-smoke" / artifact
        cmd = [
            py,
            str(adtl_root / "scripts/train_experts.py"),
            "--node",
            run["node"],
            "--train-scope",
            run.get("train_scope", "full"),
            "--epochs",
            str(run.get("epochs", 1)),
            "--max-samples",
            str(run.get("max_samples", 0)),
            "--max-steps",
            str(run.get("max_steps", 0)),
            "--batch-size",
            str(run.get("batch_size", 4)),
            "--shuffle-buffer",
            str(run.get("shuffle_buffer", 8)),
            "--eval-limit",
            str(run.get("eval_limit", 16)),
            "--eval-batch-size",
            "16",
            "--seed",
            str(run.get("seed", 0)),
            "--device",
            "cpu",
            "--out-dir",
            str(ckpt_dir),
            "--eval-out-dir",
            str(res_dir),
        ]
        if run.get("mock_backbone"):
            cmd.append("--mock-backbone")
        if run.get("lr") is not None:
            cmd += ["--lr", str(run["lr"])]
        results.append(
            run_cmd("e1", artifact, cmd, logs / "train-smoke" / f"train_e1_{artifact}.log", dry_run=args.dry_run)
        )

    # ---------------- E1 reload eval ----------------
    for run in cfg.get("eval", []):
        name = run["name"]
        out_dir = resolve_path(run.get("out_dir")) or (adtl_root / "results/e1-smoke" / name)
        ckpt = resolve_path(run["checkpoint"])
        cmd = [
            py,
            str(adtl_root / "scripts/eval_zeroshot.py"),
            "--checkpoint",
            str(ckpt),
            "--capability",
            run.get("capability", "native"),
            "--limit",
            str(run.get("limit", 16)),
            "--batch-size",
            str(run.get("batch_size", 16)),
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
            "--json-name",
            run.get("json_name", "metrics.json"),
        ]
        results.append(run_cmd("eval", name, cmd, logs / "e1-smoke" / f"eval_{name}.log", dry_run=args.dry_run))

    # ---------------- E2 K-shot adaptation ----------------
    for run in cfg.get("e2", []):
        run_id = run["run_id"]
        ckpt_dir = adtl_root / "checkpoints/e1-smoke/e2" / run_id
        metrics_dir = adtl_root / "results/e1-smoke/e2" / run_id
        ckpt = resolve_path(run["checkpoint"])
        cmd = [
            py,
            str(adtl_root / "scripts/train_adapt.py"),
            "--checkpoint",
            str(ckpt),
            "--capability",
            run["capability"],
            "--K",
            str(run["K"]),
            "--episode-seed",
            str(run["episode_seed"]),
            "--train-scope",
            run.get("train_scope", "head"),
            "--epochs",
            str(run.get("epochs", 2)),
            "--max-steps",
            str(run.get("max_steps", 2)),
            "--batch-size",
            str(run.get("batch_size", 4)),
            "--eval-limit",
            str(run.get("eval_limit", 16)),
            "--eval-batch-size",
            "16",
            "--train-seed",
            str(run.get("train_seed", 0)),
            "--device",
            "cpu",
            "--out-dir",
            str(ckpt_dir),
            "--metrics-dir",
            str(metrics_dir),
        ]
        if run.get("lr") is not None:
            cmd += ["--lr", str(run["lr"])]
        if run.get("kd_teacher"):
            cmd += ["--kd-teacher", str(resolve_path(run["kd_teacher"]))]
            if run.get("kd_weight") is not None:
                cmd += ["--kd-weight", str(run["kd_weight"])]
        results.append(run_cmd("e2", run_id, cmd, logs / "e2-smoke" / f"adapt_{run_id}.log", dry_run=args.dry_run))

    # ---------------- C static check ----------------
    c_static = None
    if not args.skip_c_static:
        if args.dry_run:
            print("\n(dry-run) C static check skipped")
        else:
            print("\n=== C static check (不加载真实 C 模型) ===")
            t0 = time.time()
            try:
                rc, c_static = _c_static()
                c_static["seconds"] = round(time.time() - t0, 2)
                c_static["log"] = "logs/train-smoke/c_static.json"
                (logs / "train-smoke").mkdir(parents=True, exist_ok=True)
                (logs / "train-smoke" / "c_static.json").write_text(
                    json.dumps(c_static, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"  C static rc={rc}; report -> logs/train-smoke/c_static.json")
                for tier, rep in c_static["reports"].items():
                    print(
                        f"  C-{tier}: {rep['ckpt']} model_type={rep['backbone_config'].get('model_type')} "
                        f"match={rep['model_type_match']} tensors={rep['backbone_tensors']} "
                        f"bias(q/v/k)={rep['bias_key_counts']}"
                    )
                print(f"  real_load={c_static['real_load']}")
            except Exception as exc:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                rc, c_static = 1, {"error": f"{type(exc).__name__}: {exc}"}
            results.append(
                {
                    "kind": "c_static",
                    "name": "c_static",
                    "rc": rc,
                    "seconds": c_static.get("seconds", 0),
                    "log": "logs/train-smoke/c_static.json",
                }
            )

    # ---------------- pytest ----------------
    if not args.skip_pytest:
        files = [str(adtl_root / f) for f in cfg.get("pytest", {}).get("files", [])]
        cmd = [py, "-m", "pytest", "-q", *files]
        results.append(run_cmd("pytest", "pytest", cmd, logs / "train-smoke" / "pytest.log", dry_run=args.dry_run))

    ok = all(r.get("rc") == 0 for r in results) if not args.dry_run else True
    summary = {
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "config": rel_to_root(resolve_path(args.config)),
        "device": "cpu",
        "python": sys.executable,
        "total_seconds": round(time.time() - t_start, 2),
        "ok": ok,
        "results": results,
        "c_static": c_static,
        "note": "本地 CPU 小样本冒烟；不是 GPU/完整训练结果；C 为 mock+静态核对",
    }
    if not args.dry_run:
        (logs / "train-smoke").mkdir(parents=True, exist_ok=True)
        (logs / "train-smoke" / "smoke_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (adtl_root / "results/e1-smoke").mkdir(parents=True, exist_ok=True)
        (adtl_root / "results/e1-smoke" / "smoke_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("\n" + "=" * 78)
    print("SMOKE SUMMARY")
    for r in results:
        print(f"  {r['kind']:8s} {r['name']:55s} rc={r.get('rc')} {r.get('seconds', 0)}s  log={r.get('log')}")
    print(f"  ok={ok} total={round(time.time() - t_start, 1)}s")
    if not args.dry_run:
        print("  summary: logs/train-smoke/smoke_summary.json")
    print("  NOTE: local CPU smoke only; C real load unverified locally; no GPU claims")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
