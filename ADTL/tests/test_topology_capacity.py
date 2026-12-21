"""E3 引擎复用：E2 同域容量探针（scripts/capacity_probe.py）与 KD 一步改变学生参数。"""
from __future__ import annotations

import importlib.util
import json

import pytest

from adtl.config import ADTL_ROOT, get_node_config
from adtl.model import build_expert_from_node, load_checkpoint, save_checkpoint
from adtl.topology import build_probe_samples, kd_transfer

TMP = ADTL_ROOT / "temp_work/e3-test/capacity"


def _load_script():
    spec = importlib.util.spec_from_file_location("capacity_probe_test", ADTL_ROOT / "scripts/capacity_probe.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_mock_checkpoint(node_id: str, path):
    expert, _cfg = build_expert_from_node(get_node_config(node_id), mock_backbone=True)
    meta = {
        "schema_version": 1,
        "phase": "test_mock_E1",
        "node": node_id,
        "native_capability": get_node_config(node_id)["capability"],
        "mock_backbone": True,
        "created_at": "test",
    }
    save_checkpoint(path, expert, meta)
    return path


@pytest.fixture(scope="module")
def checkpoints():
    TMP.mkdir(parents=True, exist_ok=True)
    paths = {
        "teacher": _make_mock_checkpoint("A-color-small", TMP / "ckpt_teacher" / "model.pt"),
        "student": _make_mock_checkpoint("A-color-medium", TMP / "ckpt_student" / "model.pt"),
        "other_cap": _make_mock_checkpoint("B-shape-small", TMP / "ckpt_other" / "model.pt"),
    }
    return paths


def _checksum(model) -> float:
    return float(sum(float(v.double().sum()) for v in model.state_dict().values() if v.is_floating_point()))


def test_kd_transfer_updates_student_only_and_is_finite(checkpoints):
    teacher, _ = load_checkpoint(checkpoints["teacher"], device="cpu")
    student, _ = load_checkpoint(checkpoints["student"], device="cpu")
    probe = build_probe_samples("color", limit=2, seed=0)
    assert all(s.label is None for s in probe)
    t0, s0 = _checksum(teacher), _checksum(student)
    res = kd_transfer(
        teacher, student, "color", probe, [],
        teacher_id="A-color-small", student_id="A-color-medium",
        kd_weight=1.0, support_weight=0.0, kd_steps=1, probe_batch_size=2,
        lr=1e-3, scope="head", device="cpu", seed=0,
    )
    assert res["steps"] == 1 and res["kd_enabled"] is True and res["support_enabled"] is False
    assert res["kd_loss"] is not None and res["kd_loss"] == res["kd_loss"]
    assert abs(_checksum(teacher) - t0) < 1e-6, "teacher 应保持 no_grad/不变"
    assert abs(_checksum(student) - s0) > 1e-9, "student head 应发生变化"


@pytest.mark.parametrize("scope", ["head", "adapter", "full"])
def test_capacity_probe_cli_mock_all_scopes(checkpoints, scope):
    mod = _load_script()
    out = TMP / f"probe_{scope}"
    rc = mod.main([
        "--teacher-checkpoint", str(checkpoints["teacher"]),
        "--student-checkpoint", str(checkpoints["student"]),
        "--student-scope", scope,
        "--probe-limit", "2",
        "--kd-steps", "1",
        "--batch-size", "2",
        "--eval-limit", "2",
        "--eval-batch-size", "2",
        "--support-k", "0",
        "--kd-weight", "1.0",
        "--device", "cpu",
        "--seed", "0",
        "--output-dir", str(out),
    ])
    assert rc == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["experiment"] == "E2_capacity_probe"
    assert m["capability"] == "color"
    assert m["student_scope"] == scope
    assert m["teacher"]["node"] == "A-color-small"
    assert m["student"]["node"] == "A-color-medium"
    assert m["mock_backbone"] is True
    assert m["partition"] == "val-dev"
    assert m["before"]["partition"] == "val-dev" and m["after"]["partition"] == "val-dev"
    assert m["before"]["n"] == 2 and m["after"]["n"] == 2
    assert m["steps"] == 1 and m["kd"]["steps"] == 1
    assert set(m["delta"]) == {"accuracy", "macro_f1"}
    assert (out / "run_manifest.json").is_file()


def test_capacity_probe_rejects_cross_capability(checkpoints):
    mod = _load_script()
    out = TMP / "probe_mismatch"
    rc = mod.main([
        "--teacher-checkpoint", str(checkpoints["teacher"]),
        "--student-checkpoint", str(checkpoints["other_cap"]),
        "--student-scope", "head",
        "--probe-limit", "1", "--kd-steps", "1", "--eval-limit", "1",
        "--device", "cpu", "--output-dir", str(out),
    ])
    assert rc == 2
