"""Pipeline 配置的轻量校验：能被 run_pipeline 展开、ID 唯一、dry-run 可读。

不执行任何训练；不应要求 .venv-train 存在（dry-run 不启动子进程）。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "config,min_jobs",
    [
        ("configs/pipeline/gpu_mvp.yaml", 100),
        ("configs/pipeline/gpu_final.yaml", 10),
    ],
)
def test_pipeline_config_dry_run(config, min_jobs):
    proc = subprocess.run(
        # --force：dry-run 默认会跳过已完成 outputs；配置校验应渲染全部 job，
        # 否则云端跑完 E1/E2/E3 后本测试会因“剩余 job 数”变少而失败（2026-12-19 实测踩过）。
        [sys.executable, str(ROOT / "scripts/run_pipeline.py"),
         "--config", str(ROOT / config), "--dry-run", "--force"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("[dry-run]")]
    assert len(lines) >= min_jobs
    # 每条命令都被渲染（{python}/{seed}/{...} 不应残留）
    assert all("{" not in ln and "}" not in ln for ln in lines)


def test_pipeline_config_ids_unique_and_required_jobs_present():
    sys.path.insert(0, str(ROOT / "src"))
    import yaml

    for config in ("configs/pipeline/gpu_mvp.yaml", "configs/pipeline/gpu_final.yaml"):
        data = yaml.safe_load((ROOT / config).read_text(encoding="utf-8"))
        ids = []
        for raw in data["jobs"]:
            if "for_each" in raw:
                import itertools

                keys = list(raw["for_each"].keys())
                for combo in itertools.product(*(raw["for_each"][k] for k in keys)):
                    mapping = dict(zip(keys, combo))
                    ids.append((raw.get("id_template") or "-".join(f"{{{k}}}" for k in keys)).format(**mapping))
            else:
                ids.append(raw["id"])
        assert len(ids) == len(set(ids)), f"{config}: duplicate job ids"
    mvp = yaml.safe_load((ROOT / "configs/pipeline/gpu_mvp.yaml").read_text(encoding="utf-8"))
    mvp_ids = {
        (raw.get("id_template") or raw.get("id")) for raw in mvp["jobs"]
    }
    assert "E1-pool" in mvp_ids
    assert "Finalize-main-pools" in mvp_ids
    assert "E4-{algo}-s{seed}" in mvp_ids
    # val-test 不应出现在 main pipeline
    assert "E5-final-main" not in mvp_ids
    assert "Dump-valtest-main-{expert}" not in mvp_ids
