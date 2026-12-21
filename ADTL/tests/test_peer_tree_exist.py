"""Existence-mode tests for the Budgeted Evidence Tree pivot.

The capability set is selected at import time; each test runs in a subprocess
so the archived count-mode modules in the main test process are untouched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["ADTL_PEER_TREE_CAPSET"] = "exist"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def test_existence_task_specs_and_profile():
    code = r'''
import json, sys
sys.path.insert(0, "src")
from adtl.peer_tree.model import CAPABILITIES, CAPSET_NAME
from adtl.peer_tree.data import generate_instances, load_task_specs
specs = load_task_specs("datasets/derived/clevr_capability/qa_val_dev.jsonl", limit=None, seed=0)
insts = generate_instances("datasets/derived/clevr_capability/qa_val_dev.jsonl", 80, seed=0, reliability_profile="exist_measured")
out = {
  "capset": CAPSET_NAME,
  "caps": list(CAPABILITIES),
  "n_specs": len(specs),
  "roots": sorted({r for _, r, _ in specs}),
  "sizes": sorted({len(r) for r, _, _ in specs}),
  "p_exist": sorted({round(float(i.p[9]), 4) for i in insts}),
  "req": sorted({tuple(i.required) for i in insts})[:3],
}
print(json.dumps(out))
'''
    proc = _run(code)
    out = json.loads(proc.stdout)
    assert out["capset"] == "exist"
    assert out["caps"] == ["color", "shape", "spatial", "exist"]
    assert out["n_specs"] == 6664
    assert out["roots"] == ["exist"]
    assert out["sizes"] == [2, 3, 4]
    assert out["p_exist"] == [0.678, 0.902, 0.966]


def test_existence_pilot_small(tmp_path):
    out_dir = tmp_path / "exist-smoke"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_peer_tree_exist_pilot.py",
            "--n-tasks", "40",
            "--seed", "0",
            "--no-gnn",
            "--out", str(out_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    m = json.loads((out_dir / "metrics.json").read_text())
    assert m["config"]["capability_set"] == "exist"
    assert m["config"]["reliability_profile"] == "exist_measured"
    assert m["test_baselines"]["n"] > 0
    assert 0.0 < m["test_baselines"]["exact_mean"] <= 1.0
    assert "gnn" not in m
