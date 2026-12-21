"""v1 real-KD adapted target: checkpoint saving + E5 single-target path tests.

Scope: mock backbones / small limits / val-dev only.  No val-test is read.
Covers:
  * save_adapted_target -> standard CapabilityExpert checkpoint + traceable meta;
  * overwrite / missing-meta guards;
  * gate script --save-target-dir end-to-end (mock backbone);
  * saved target -> dump_e5_predictions -> E5 P-A/P-B with the same target as
    color/shape/spatial/count representative.

Run: `.venv/bin/python -m pytest tests/test_e5_target_checkpoint.py -q`
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adtl.config import get_node_config  # noqa: E402
from adtl.e5.checkpoint_provider import dump_e5_predictions  # noqa: E402
from adtl.e5.pa_pb import run_pa_pb  # noqa: E402
from adtl.model import build_expert_from_node, load_checkpoint  # noqa: E402
from adtl.pool import sha256_file  # noqa: E402
from adtl.single_target.real_kd import save_adapted_target  # noqa: E402

QA_VAL_DEV = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"


def _fake_env(target="D-count-small"):
    model, _cfg = build_expert_from_node(get_node_config(target), mock_backbone=True)
    nodes = ("A-color-small", "B-shape-small", "C-spatial-small", "D-count-small")
    return SimpleNamespace(
        target=target,
        nodes=nodes,
        experts={target: model},
        native_capability={n: {"A-color-small": "color", "B-shape-small": "shape",
                               "C-spatial-small": "spatial", "D-count-small": "count"}[n]
                           for n in nodes},
        seed=7,
        required_capabilities=("color", "shape", "spatial", "count"),
        target_threshold={c: 0.5 for c in ("color", "shape", "spatial", "count")},
        known_threshold={c: 0.5 for c in ("color", "shape", "spatial", "count")},
        target_accuracy={"color": 0.25, "shape": 0.5, "spatial": 0.75, "count": 1.0},
        target_success=False,
        terminal_valid=False,
        all_nodes_reach_target=True,
        knowledge={n: frozenset({target}) for n in nodes},
    )


def test_save_adapted_target_roundtrip_meta_and_guards(tmp_path):
    env = _fake_env()
    save_dir = tmp_path / "targets"
    info = save_adapted_target(
        env,
        save_dir,
        meta={
            "run_id": "unit-run",
            "state_partition": "val-dev",
            "mock_backbone": True,
            "plan_source": "unit-test",
        },
    )
    ckpt = Path(info["checkpoint"])
    assert ckpt == save_dir / "D-count-small" / "model.pt"
    assert ckpt.is_file() and Path(info["meta"]).is_file()
    assert info["checkpoint_sha256"] == sha256_file(ckpt)
    assert info["final_target_q"] == env.target_accuracy
    meta = json.loads(Path(info["meta"]).read_text(encoding="utf-8"))
    # Lead-required traceability: node / target / run / seed / state partition / final target q
    assert meta["node"] == "D-count-small"
    assert meta["target"] == "D-count-small"
    assert meta["run"] == "unit-run" and meta["run_id"] == "unit-run"
    assert meta["seed"] == 7
    assert meta["state_partition"] == "val-dev"
    assert meta["final_target_q"] == env.target_accuracy
    assert meta["final_target_accuracy"] == env.target_accuracy
    assert meta["checkpoint_role"] == "v1_adapted_target"
    assert meta["native_capability"] == "count"
    assert meta["mock_backbone"] is True
    assert meta["target_success"] is False
    assert meta["terminal_valid"] is False
    assert meta["all_nodes_reach_target"] is True
    assert meta["required_capabilities"] == ["color", "shape", "spatial", "count"]
    assert meta["selected_nodes"] == list(env.nodes)
    assert meta["checkpoint"] == str(ckpt)
    assert meta["checkpoint_sha256"] == info["checkpoint_sha256"]
    assert meta["checkpoint_bytes"] == ckpt.stat().st_size
    # standard CapabilityExpert checkpoint can be reloaded; weights are the env target's
    reloaded, payload = load_checkpoint(ckpt, device="cpu")
    assert payload["model_config"]["node_id"] == env.experts["D-count-small"].model_cfg["node_id"]
    before = env.experts["D-count-small"].state_dict()
    after = reloaded.state_dict()
    assert set(before) == set(after)
    for key in before:
        assert before[key].shape == after[key].shape
    # overwrite guard: existing target is never silently replaced
    with pytest.raises(FileExistsError):
        save_adapted_target(
            env, save_dir, meta={"run_id": "again", "state_partition": "val-dev"}
        )
    info2 = save_adapted_target(
        env,
        save_dir,
        meta={"run_id": "unit-run-2", "state_partition": "val-dev"},
        overwrite=True,
    )
    assert info2["checkpoint"] == info["checkpoint"]
    meta2 = json.loads(Path(info2["meta"]).read_text(encoding="utf-8"))
    assert meta2["run_id"] == "unit-run-2"
    # missing required caller metadata must fail instead of writing ambiguous meta
    with pytest.raises(ValueError, match="run_id"):
        save_adapted_target(
            env, tmp_path / "x", meta={"state_partition": "val-dev"}
        )
    with pytest.raises(ValueError, match="state_partition"):
        save_adapted_target(env, tmp_path / "y", meta={"run_id": "r"})


def test_gate_save_target_then_e5_single_target_smoke(tmp_path):
    """Mock-backbone gate -> saved target -> dump -> P-A/P-B (val-dev small limit)."""
    run_dir = tmp_path / "gate_run"
    target_dir = tmp_path / "gate_target"
    cmd = [
        sys.executable,
        str(ROOT / "scripts/run_single_target_real_kd_smoke.py"),
        "--mock-backbone",
        "--nodes", "A-color-small,B-shape-small,C-spatial-small,D-count-small",
        "--target", "D-count-small",
        "--budget", "3", "--rounds", "2",
        "--state-partition", "meta-train",
        "--state-limit", "1", "--probe-limit", "1",
        "--support-k", "0", "--kd-weight", "1.0", "--kd-steps", "1",
        "--probe-batch-size", "1", "--device", "cpu", "--seed", "0",
        "--output-dir", str(run_dir),
        "--save-target-dir", str(target_dir),
        "--run-id", "unit-gate-e5",
    ]
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    ckpt = target_dir / "D-count-small" / "model.pt"
    assert ckpt.is_file()
    meta = json.loads((ckpt.with_name("meta.json")).read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert meta["node"] == "D-count-small" and meta["target"] == "D-count-small"
    assert meta["run_id"] == "unit-gate-e5" and meta["seed"] == 0
    assert meta["state_partition"] == "meta-train"
    assert meta["final_target_q"] == summary["final_target_accuracy"]
    assert meta["mock_backbone"] is True and summary["mock"] is True
    assert summary["run_id"] == "unit-gate-e5"
    assert summary["saved_target"]["checkpoint"] == str(ckpt)
    assert summary["saved_target"]["checkpoint_sha256"] == sha256_file(ckpt)
    assert (run_dir / "summary.md").read_text(encoding="utf-8").find("## Saved target") >= 0

    # --- E5: dump predictions from the saved target, then eval with the same
    # target as all four capability representatives (single-target P-A/P-B).
    dump_dir = tmp_path / "e5_dump"
    manifest = dump_e5_predictions(
        ckpt,
        split="val-dev",
        limit_questions=4,
        output_dir=dump_dir,
        device="cpu",
        batch_size=2,
        query_batch_size=2,
        smoke=True,
        run_label="unit-target-e5",
        expert_id="D-count-small",
    )
    assert manifest["node"] == "D-count-small"
    assert manifest["expert"] == "D-count-small"
    assert manifest["mock_backbone"] is True and manifest["smoke"] is True
    assert manifest["n_questions"] == 4 and manifest["n_images"] == 1
    assert (dump_dir / "image_predictions.jsonl").is_file()
    assert (dump_dir / "query_predictions.jsonl").is_file()
    assert manifest["checkpoint_sha256"] == sha256_file(ckpt)

    eval_dir = tmp_path / "e5_eval"
    reps = "color=D-count-small,shape=D-count-small,spatial=D-count-small,count=D-count-small"
    metrics, failures = run_pa_pb(
        QA_VAL_DEV,
        [dump_dir],
        representatives=reps,
        cluster_map=reps,
        limit=4,
        output_dir=eval_dir,
        smoke=True,
        run_label="unit-target-e5",
        dump_per_question=True,
    )
    assert metrics["experiment"] == "E5"
    assert metrics["result_kind"] == "model_result"
    assert metrics["oracle_diagnostic"] is False
    assert metrics["smoke"] is True
    assert metrics["n_total"] == 4
    assert metrics["representatives"] == {
        "color": "D-count-small", "shape": "D-count-small",
        "spatial": "D-count-small", "count": "D-count-small",
    }
    assert metrics["cluster_map"] == metrics["representatives"]
    assert set(metrics["per_expert"]) == {"D-count-small"}
    # With S(t) = {the single target} for every task, P-A composite == the target's accuracy.
    assert metrics["per_expert_composite"] == pytest.approx(
        metrics["per_expert"]["D-count-small"]["exact_match"]
    )
    assert metrics["exact_match"] == pytest.approx(metrics["per_expert_composite"])
    assert metrics["exact_match_provider"] == "per-expert-composite"
    # P-B cluster uses the same target for all four heads -> same accuracy.
    assert metrics["cluster_accuracy"] == pytest.approx(
        metrics["per_expert"]["D-count-small"]["exact_match"]
    )
    assert (eval_dir / "metrics.json").is_file()
    assert (eval_dir / "per_question_pa.jsonl").is_file()
    assert (eval_dir / "per_question.jsonl").is_file()
    pa_rows = [
        json.loads(line)
        for line in (eval_dir / "per_question_pa.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pa_rows) == 4
    assert all(row["n_involved"] == 1 for row in pa_rows)
    assert all(row["S"] == ["D-count-small"] for row in pa_rows)
    cluster_rows = [
        json.loads(line)
        for line in (eval_dir / "per_question.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cluster_rows) == 4
    assert all(row["provider"] == "cluster" for row in cluster_rows)
