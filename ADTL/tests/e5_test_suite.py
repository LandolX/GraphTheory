"""E5 P-A/P-B、SLM R 来源、per-question 落盘与 val-test 守卫单元测试（toy 数据，快）。

不加载任何模型/图像；使用合成预测表与 toy QA。真实 checkpoint 往返见
``tests/e5_test_checkpoint_provider.py``；端到端 CPU smoke 见 docs/14。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adtl.e5.adapters import (  # noqa: E402
    ImagePrediction,
    PredictionTableProvider,
    QueryPrediction,
    write_prediction_tables,
)
from adtl.e5.evaluate import evaluate_qa, per_question_row_from_outcome  # noqa: E402
from adtl.e5.pa_pb import (  # noqa: E402
    DEFAULT_REPRESENTATIVES,
    evaluate_expert_suite,
    parse_capability_map,
    run_cluster,
    run_pa_pb,
)
from adtl.e5.protocols import ImageEvidence  # noqa: E402
from adtl.e5.r_sources import build_r_lookup, effective_R  # noqa: E402

COLOR = ("red", "blue", "red")
SHAPE = ("cube", "sphere", "sphere")
SIZE = ("large", "small", "large")
MATERIAL = ("metal", "rubber", "metal")
POSITIONS = ((100, 100), (300, 300), (500, 200))
BOXES = ((90.0, 90.0, 110.0, 110.0), (290.0, 290.0, 310.0, 310.0), (490.0, 190.0, 510.0, 210.0))


def toy_spatial():
    out = []
    for i in range(3):
        row = []
        xi, yi = POSITIONS[i]
        for j in range(3):
            if i == j:
                row.append((0, 0, 0, 0))
                continue
            xj, yj = POSITIONS[j]
            row.append((int(xj < xi), int(xj > xi), int(yj > yi), int(yj < yi)))
        out.append(tuple(row))
    return tuple(out)


def node(function, inputs=(), values=()):
    return {"function": function, "inputs": list(inputs), "value_inputs": list(values)}


def toy_qa():
    return [
        {
            "id": "t:count-red",
            "image_index": 0,
            "question": "How many red objects are there?",
            "answer": "2",
            "answer_type": "number",
            "R": ["color", "count"],
            "program": [node("scene"), node("filter_color", (0,), ("red",)), node("count", (1,))],
        },
        {
            "id": "t:exist-sphere",
            "image_index": 0,
            "question": "Are there any spheres?",
            "answer": "yes",
            "answer_type": "boolean",
            "R": ["shape", "count"],
            "program": [node("scene"), node("filter_shape", (0,), ("sphere",)), node("exist", (1,))],
        },
        {
            "id": "t:shape-blue",
            "image_index": 0,
            "question": "What shape is the blue thing?",
            "answer": "sphere",
            "answer_type": "shape",
            "R": ["color", "shape"],
            "program": [
                node("scene"),
                node("filter_color", (0,), ("blue",)),
                node("unique", (1,)),
                node("query_shape", (2,)),
            ],
        },
        {
            "id": "t:cube-right",
            "image_index": 0,
            "question": "How many objects are to the right of the cube?",
            "answer": "2",
            "answer_type": "number",
            "R": ["shape", "spatial", "count"],
            "program": [
                node("scene"),
                node("filter_shape", (0,), ("cube",)),
                node("unique", (1,)),
                node("relate", (2,), ("right",)),
                node("count", (3,)),
            ],
        },
    ]


def toy_evidence():
    return ImageEvidence(image_index=0, boxes=BOXES, sizes=SIZE, materials=MATERIAL)


def make_expert(name, *, shapes=None, counts=None, exists=None):
    image = ImagePrediction(
        image_index=0,
        color=COLOR,
        shape=SHAPE if shapes is None else tuple(shapes),
        spatial=toy_spatial(),
    )
    queries = {
        "t:count-red": QueryPrediction(
            qa_id="t:count-red", counts={2: 2 if counts is None else int(counts)}
        ),
        "t:exist-sphere": QueryPrediction(
            qa_id="t:exist-sphere", exists={2: True if exists is None else bool(exists)}
        ),
        "t:cube-right": QueryPrediction(
            qa_id="t:cube-right", counts={4: 2 if counts is None else int(counts)}
        ),
    }
    return PredictionTableProvider({0: image}, queries, name=name)


def toy_providers():
    return {
        "exp-color": make_expert("exp-color"),
        "exp-shape": make_expert("exp-shape", shapes=("cylinder", "cylinder", "cylinder")),
        "exp-spatial": make_expert("exp-spatial"),
        "exp-count": make_expert("exp-count", counts=0, exists=False),
    }


REPS = {
    "color": "exp-color",
    "shape": "exp-shape",
    "spatial": "exp-spatial",
    "count": "exp-count",
}


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# 映射解析
# ---------------------------------------------------------------------------
def test_parse_capability_map_rules():
    experts = ["e1", "e2"]
    full = "color=e1,shape=e2,spatial=e1,count=e2"
    parsed = parse_capability_map(full, valid_experts=experts)
    assert parsed == {"color": "e1", "shape": "e2", "spatial": "e1", "count": "e2"}
    with pytest.raises(ValueError, match="缺能力"):
        parse_capability_map("color=e1,shape=e2", valid_experts=experts)
    with pytest.raises(ValueError, match="未知能力"):
        parse_capability_map("color=e1,shape=e2,spatial=e1,count=e2,foo=e1", valid_experts=experts)
    with pytest.raises(ValueError, match="未加载"):
        parse_capability_map(full, valid_experts=["e1"])
    with pytest.raises(ValueError, match="未加载"):
        parse_capability_map(None, default=DEFAULT_REPRESENTATIVES, valid_experts=experts)
    # 默认 medium S=4
    default = parse_capability_map(None, default=DEFAULT_REPRESENTATIVES)
    assert default == DEFAULT_REPRESENTATIVES
    assert default["color"] == "A-color-medium" and default["count"] == "D-count-medium"


# ---------------------------------------------------------------------------
# P-A / P-B 数学与产物
# ---------------------------------------------------------------------------
def test_pa_pb_suite_metrics_and_per_question(tmp_path):
    qa = toy_qa()
    providers = toy_providers()
    out = tmp_path / "suite"
    metrics, failures = evaluate_expert_suite(
        qa,
        providers,
        {0: toy_evidence()},
        representatives=REPS,
        cluster_map=REPS,
        partition="val-dev",
        r_source="oracle",
        output_dir=out,
        dump_per_question=True,
        smoke=True,
        final=False,
        qa_file="toy-qa.jsonl",
        limit=None,
        write=True,
    )
    # per-expert 准确率
    assert metrics["experiment"] == "E5"
    assert metrics["evaluation_mode"] == "pa_pb_suite"
    assert metrics["result_kind"] == "model_result"
    assert metrics["oracle_diagnostic"] is False
    assert metrics["smoke"] is True
    assert metrics["final"] is False
    assert metrics["run_label"] == "pipeline_smoke"
    assert metrics["n_total"] == 4
    assert metrics["n_questions_with_R"] == 4 and metrics["n_questions_no_R"] == 0
    per = metrics["per_expert"]
    assert per["exp-color"]["exact_match"] == pytest.approx(1.0)
    assert per["exp-shape"]["exact_match"] == pytest.approx(0.75)
    assert per["exp-spatial"]["exact_match"] == pytest.approx(1.0)
    assert per["exp-count"]["exact_match"] == pytest.approx(0.25)

    # P-A composite = (0.5 + 0.5 + 0.5 + 2/3) / 4 = 13/24
    expected_pa = (0.5 + 0.5 + 0.5 + (2.0 / 3.0)) / 4.0
    assert metrics["per_expert_composite"] == pytest.approx(expected_pa)
    assert metrics["exact_match"] == pytest.approx(expected_pa)
    assert metrics["exact_match_provider"] == "per-expert-composite"
    details = metrics["per_expert_composite_details"]
    assert details["n"] == 4 and details["n_no_R"] == 0
    assert details["score"] == pytest.approx(expected_pa)
    assert details["n_with_any_execution_failure"] == 0
    assert details["failure_categories"] == {}
    assert details["by_R"]["color+count"]["exact_match"] == pytest.approx(0.5)
    assert details["by_R"]["shape+count"]["exact_match"] == pytest.approx(0.5)
    assert details["by_R"]["color+shape"]["exact_match"] == pytest.approx(0.5)
    assert details["by_R"]["shape+spatial+count"]["exact_match"] == pytest.approx(2.0 / 3.0)
    assert details["by_R_size"]["pair"]["n"] == 3
    assert details["by_R_size"]["triple"]["n"] == 1
    assert details["by_R"]["shape+spatial+count"]["n_all_correct"] == 0
    assert details["S_histogram"] == {
        "exp-color|exp-count": 1,
        "exp-color|exp-shape": 1,
        "exp-shape|exp-count": 1,
        "exp-shape|exp-spatial|exp-count": 1,
    }
    assert metrics["by_R"] == details["by_R"]
    assert metrics["by_answer_type"]["number"]["n"] == 2
    assert metrics["by_answer_type"]["number"]["exact_match"] == pytest.approx((0.5 + 2.0 / 3.0) / 2.0)

    # P-B cluster：color=exp-color(GT), shape=exp-shape(全错), spatial=exp-spatial(GT), count=exp-count(全错)
    cluster = metrics["cluster"]
    assert cluster["exact_match"] == pytest.approx(0.0)
    assert metrics["cluster_accuracy"] == pytest.approx(0.0)
    assert cluster["n_total"] == 4 and cluster["n_executed"] == 4
    assert cluster["n_wrong_answers"] == 4 and cluster["n_execution_failures"] == 0
    assert metrics["cluster_map"] == REPS
    assert metrics["representatives"] == REPS

    # failures 日志：exp-shape 1 wrong + exp-count 3 wrong + cluster 4 wrong = 8
    assert len(failures) == 8
    assert metrics["n_failures_logged"] == 8
    assert all(row["category"] == "wrong_answer" for row in failures)
    assert {row["provider"] for row in failures} == {"exp-shape", "exp-count", "cluster"}
    assert {row["mode"] for row in failures} == {"expert", "cluster"}

    # 产物
    assert (out / "metrics.json").is_file() and (out / "failures.jsonl").is_file()
    files = metrics["per_question_files"]
    assert files["pa"] == "per_question_pa.jsonl"
    assert files["cluster"] == "per_question.jsonl"
    assert set(files["per_expert"]) == set(providers)
    for filename in [files["pa"], files["cluster"], *files["per_expert"].values()]:
        assert (out / filename).is_file()
    pa_rows = _read_jsonl(out / "per_question_pa.jsonl")
    assert len(pa_rows) == 4
    assert [r["correct"] for r in pa_rows] == pytest.approx([0.5, 0.5, 0.5, 2.0 / 3.0])
    assert [r["n_involved"] for r in pa_rows] == [2, 2, 2, 3]
    assert [r["n_correct_experts"] for r in pa_rows] == [1, 1, 1, 2]
    assert all(r["provider"] == "per-expert-composite" and r["mode"] == "PA" for r in pa_rows)
    assert all(r["no_R"] is False for r in pa_rows)
    assert [r["R"] for r in pa_rows] == [r["R"] for r in qa]
    cluster_rows = _read_jsonl(out / "per_question.jsonl")
    assert len(cluster_rows) == 4
    assert all(r["provider"] == "cluster" and r["mode"] == "PB" for r in cluster_rows)
    assert all(r["correct"] is False and r["execution_failed"] is False for r in cluster_rows)
    for name in providers:
        rows = _read_jsonl(out / files["per_expert"][name])
        assert len(rows) == 4
        assert all(r["provider"] == name and r["mode"] == "expert" for r in rows)
        assert sum(bool(r["correct"]) for r in rows) == round(per[name]["exact_match"] * 4)

    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert saved["per_expert_composite"] == pytest.approx(expected_pa)
    assert saved["cluster_accuracy"] == pytest.approx(0.0)


def test_default_medium_representatives_rule():
    qa = toy_qa()
    providers = {
        "A-color-medium": make_expert("A-color-medium"),
        "B-shape-medium": make_expert("B-shape-medium"),
        "C-spatial-medium": make_expert("C-spatial-medium"),
        "D-count-medium": make_expert("D-count-medium"),
    }
    metrics, failures = evaluate_expert_suite(
        qa,
        providers,
        {0: toy_evidence()},
        output_dir=None,
        write=False,
        smoke=False,
    )
    assert failures == []
    assert metrics["representatives"] == DEFAULT_REPRESENTATIVES
    assert metrics["cluster_map"] == DEFAULT_REPRESENTATIVES
    assert metrics["per_expert_composite"] == pytest.approx(1.0)
    assert metrics["cluster_accuracy"] == pytest.approx(1.0)
    assert metrics["smoke"] is False
    assert metrics["per_question_files"] == {}


# ---------------------------------------------------------------------------
# SLM R 来源
# ---------------------------------------------------------------------------
def _write_slm_cache(path: Path):
    rows = [
        {
            "id": "t:count-red",
            "parsed": {"required_capabilities": ["color", "count"], "steps": [], "answer_type": "existence"},
            "json_parsed": True,
            "contract_valid": True,
            "validation_errors": [],
            "pred_caps": ["color", "count"],
        },
        {
            "id": "t:exist-sphere",
            "parsed": {"required_capabilities": ["shape", "count"], "steps": [], "answer_type": "exists"},
            "json_parsed": True,
            "contract_valid": False,
            "validation_errors": ["answer_type invalid"],
            "pred_caps": ["shape", "count"],
        },
        # t:shape-blue deliberately missing from cache
        {
            "id": "t:cube-right",
            "parsed": {"required_capabilities": ["shape", "spatial", "count"], "steps": [], "answer_type": "existence"},
            "json_parsed": True,
            "contract_valid": True,
            "validation_errors": [],
            "pred_caps": ["shape", "spatial", "count"],
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_slm_r_source_stats_and_no_r_handling(tmp_path):
    qa = toy_qa()
    cache_path = tmp_path / "parse.jsonl"
    _write_slm_cache(cache_path)
    r_map, stats = build_r_lookup(qa, "slm", cache_path)
    assert stats["source"] == "slm"
    assert stats["cache_rows"] == 3
    assert stats["n_matched"] == 3
    assert stats["n_missing_id"] == 1
    assert stats["n_contract_invalid"] == 1
    assert stats["n_used"] == 2
    assert stats["n_no_R"] == 2
    assert stats["n_r_mismatch_vs_oracle"] == 0
    assert r_map["t:count-red"] == ["color", "count"]
    assert r_map["t:exist-sphere"] is None
    assert r_map["t:shape-blue"] is None
    assert r_map["t:cube-right"] == ["shape", "spatial", "count"]
    assert effective_R(qa[1], "slm", r_map) is None

    out = tmp_path / "slm-suite"
    metrics, failures = evaluate_expert_suite(
        qa,
        toy_providers(),
        {0: toy_evidence()},
        representatives=REPS,
        cluster_map=REPS,
        r_source="slm",
        r_map=r_map,
        r_source_stats=stats,
        output_dir=out,
        dump_per_question=True,
        smoke=True,
        write=True,
    )
    # P-A 只用有 R 的两题：t:count-red(0.5) 与 t:cube-right(2/3)
    expected = (0.5 + 2.0 / 3.0) / 2.0
    assert metrics["r_source"] == "slm"
    assert metrics["r_source_stats"]["n_used"] == 2
    assert metrics["n_questions_with_R"] == 2
    assert metrics["n_questions_no_R"] == 2
    assert metrics["per_expert_composite"] == pytest.approx(expected)
    assert metrics["per_expert_composite_details"]["n"] == 2
    assert metrics["per_expert_composite_details"]["n_no_R"] == 2
    assert set(metrics["by_R"]) == {"color+count", "shape+spatial+count"}
    # per-expert/cluster 仍执行全部 4 题（无 R 的题归入 <no-R>），总体准确率不变
    assert metrics["per_expert"]["exp-color"]["exact_match"] == pytest.approx(1.0)
    assert metrics["cluster_accuracy"] == pytest.approx(0.0)
    assert "<no-R>" in metrics["cluster"]["by_R"]
    assert metrics["cluster"]["by_R"]["<no-R>"]["n"] == 2
    # per-expert 指标的 R-vs-program 检查在 slm 下跳过
    assert metrics["per_expert"]["exp-color"]["R_vs_program_capabilities"]["skipped"] is True
    pa_rows = _read_jsonl(out / "per_question_pa.jsonl")
    by_id = {r["id"]: r for r in pa_rows}
    assert by_id["t:count-red"]["correct"] == pytest.approx(0.5)
    assert by_id["t:cube-right"]["correct"] == pytest.approx(2.0 / 3.0)
    assert by_id["t:exist-sphere"]["no_R"] is True and by_id["t:exist-sphere"]["correct"] is None
    assert by_id["t:shape-blue"]["no_R"] is True and by_id["t:shape-blue"]["n_involved"] == 0
    assert by_id["t:exist-sphere"]["R"] == [] and by_id["t:exist-sphere"]["R_source"] == "slm"
    assert metrics["per_expert"]["exp-color"]["by_R"]["<no-R>"]["n"] == 2


# ---------------------------------------------------------------------------
# 预测目录 + QA/derived 胶水 + P-B only
# ---------------------------------------------------------------------------
def _write_tables_for_dirs(root: Path, providers):
    dirs = []
    for name, provider in providers.items():
        directory = root / name
        paths = write_prediction_tables(
            provider.image_predictions, provider.query_predictions, directory
        )
        manifest = {
            "schema_version": 1,
            "node": name,
            "expert": name,
            "split": "val-dev",
            "final": False,
            "smoke": True,
            "mock_backbone": False,
            "checkpoint": f"fake/{name}/model.pt",
        }
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        dirs.append(directory)
        assert Path(paths["image_predictions"]).is_file()
    return dirs


def _write_qa_and_derived(directory: Path):
    qa_path = directory / "qa_val_dev.jsonl"
    derived_path = directory / "derived_boxes.jsonl"
    qa_path.write_text(
        "\n".join(json.dumps(r) for r in toy_qa()) + "\n", encoding="utf-8"
    )
    record = {
        "partition": "val-dev",
        "image_index": 0,
        "objects": [
            {
                "object_index": i,
                "box": list(BOXES[i]),
                "size": SIZE[i],
                "material": MATERIAL[i],
            }
            for i in range(3)
        ],
    }
    derived_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return qa_path, derived_path


def test_run_pa_pb_and_run_cluster_glue(tmp_path):
    providers = toy_providers()
    dirs = _write_tables_for_dirs(tmp_path / "preds", providers)
    qa_path, derived_path = _write_qa_and_derived(tmp_path)
    out = tmp_path / "pa_pb"
    metrics, failures = run_pa_pb(
        qa_path,
        dirs,
        representatives=REPS,
        cluster_map=REPS,
        derived_path=derived_path,
        partition="val-dev",
        output_dir=out,
        smoke=False,  # manifests smoke=true → 自动标记
        dump_per_question=True,
    )
    assert metrics["smoke"] is True
    assert metrics["run_label"] == "pipeline_smoke"
    assert metrics["per_expert_composite"] == pytest.approx((0.5 + 0.5 + 0.5 + 2.0 / 3.0) / 4.0)
    assert metrics["cluster_accuracy"] == pytest.approx(0.0)
    assert set(metrics["expert_sources"]) == set(providers)
    assert metrics["expert_sources"]["exp-color"]["manifest_node"] == "exp-color"
    assert (out / "metrics.json").is_file()
    assert (out / "per_question_pa.jsonl").is_file()
    assert (out / "per_question.jsonl").is_file()
    for name in providers:
        assert (out / f"per_question_{name}.jsonl").is_file()
    assert len(failures) == 8

    out2 = tmp_path / "cluster_only"
    metrics2, failures2 = run_cluster(
        qa_path,
        dirs,
        cluster_map=REPS,
        derived_path=derived_path,
        partition="val-dev",
        output_dir=out2,
        smoke=False,
        dump_per_question=True,
    )
    assert metrics2["provider_kind"] == "cluster"
    assert metrics2["evaluation_mode"] == "cluster_only"
    assert metrics2["cluster_accuracy"] == pytest.approx(0.0)
    assert metrics2["exact_match"] == pytest.approx(0.0)
    assert metrics2["exact_match_provider"] == "cluster"
    assert metrics2["smoke"] is True
    assert metrics2["cluster_map"] == REPS
    assert failures2 and all(f["provider"] == "cluster" for f in failures2)
    rows = _read_jsonl(out2 / "per_question.jsonl")
    assert len(rows) == 4 and all(r["provider"] == "cluster" for r in rows)
    assert (out2 / "metrics.json").is_file()


# ---------------------------------------------------------------------------
# val-test 守卫（不读取/不运行 val-test）
# ---------------------------------------------------------------------------
def test_eval_cli_rejects_val_test_without_final():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/eval_composite.py"),
            "--qa-file",
            "datasets/derived/clevr_capability/qa_val_test.jsonl",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "final" in result.stderr
    assert "val-test" in result.stderr


def test_dump_cli_rejects_val_test_without_final():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/dump_e5_predictions.py"),
            "--checkpoint",
            "checkpoints/e1-smoke/A-color-small/model.pt",
            "--split",
            "val-test",
            "--limit-questions",
            "1",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "final" in result.stderr
    assert "val-test" in result.stderr
