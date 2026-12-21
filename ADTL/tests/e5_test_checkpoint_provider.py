"""E5 真实 checkpoint provider 单元测试（mock backbone；小样本真实 QA 路径）。

覆盖：
* CheckpointPredictor 图像级/查询级预测形状、标签口径、cache 与完整前向一致；
* build_query_spec 的公开复用（condition_program + op）；
* dump_e5_predictions 两级预测表 + manifest 往返；
* val-test 守卫（不读取数据）；
* 专家池 manifest 解析（成功 / sha 不符）。

运行：``.venv/bin/python -m pytest tests/e5_test_checkpoint_provider.py -q``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adtl.config import get_node_config  # noqa: E402
from adtl.model import build_expert_from_node, save_checkpoint  # noqa: E402

from adtl.e5.adapters import (  # noqa: E402
    PredictionTableProvider,
    load_image_predictions,
    load_query_predictions,
)
from adtl.e5.checkpoint_provider import (  # noqa: E402
    CheckpointPredictor,
    dump_e5_predictions,
    query_program_for_spec,
    resolve_checkpoint_from_pool,
    sha256_file,
)
from adtl.e5.evaluate import load_qa  # noqa: E402
from adtl.e5.program_executor import (  # noqa: E402
    ExecutionError,
    ProgramExecutor,
    build_query_spec,
    validate_program,
)
from adtl.e5.protocols import COLORS, SHAPES, ImageEvidence  # noqa: E402

QA_PATH = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
VAL_IMAGE = "datasets/clevr/CLEVR_v1.0/images/val/CLEVR_val_000000.png"


@pytest.fixture(scope="module")
def mock_checkpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("e5_mock_ckpt")
    model, _ = build_expert_from_node(get_node_config("A-color-small"), mock_backbone=True)
    meta = {
        "schema_version": 1,
        "phase": "test",
        "node": "A-color-small",
        "native_capability": "color",
        "train_scope": "head",
        "mock_backbone": True,
        "run_id": "e5-unit-test",
        "created_at": "test",
    }
    return save_checkpoint(directory / "model.pt", model, meta)


def _evidence() -> ImageEvidence:
    return ImageEvidence(
        image_index=0,
        boxes=((100.0, 100.0, 200.0, 200.0), (250.0, 150.0, 350.0, 250.0), (300.0, 50.0, 400.0, 200.0)),
        sizes=("large", "small", "large"),
        materials=("metal", "rubber", "metal"),
        image_path=VAL_IMAGE,
        image_filename="CLEVR_val_000000.png",
    )


def _qa_and_specs(limit: int = 5):
    qa = load_qa(QA_PATH, limit=limit)
    specs_by_image: dict[int, list] = {}
    for rec in qa:
        validate_program(rec["program"])
        for i, step in enumerate(rec["program"]):
            if step["function"] in ("count", "exist"):
                spec = build_query_spec(rec["program"], rec["id"], step["function"], i)
                specs_by_image.setdefault(int(rec["image_index"]), []).append(spec)
    return qa, specs_by_image


def test_public_build_query_spec_is_used(mock_checkpoint):
    qa, specs_by_image = _qa_and_specs(5)
    specs = specs_by_image[0]
    assert specs, "前 5 条 QA 应包含 count/exist 节点"
    for spec in specs:
        program = query_program_for_spec(spec)
        assert program[-1]["function"] == spec.op
        assert program[-1]["inputs"] == [spec.condition_root]
        assert len(program) == len(spec.condition_program) + 1
        types = validate_program(program)
        assert types[-1] == ("int" if spec.op == "count" else "bool")
    expected_ids = {
        rec["id"]
        for rec in qa
        if any(step["function"] in ("count", "exist") for step in rec["program"])
    }
    assert {spec.qa_id for spec in specs} == expected_ids


def test_predictor_shapes_and_cached_forward_equivalence(mock_checkpoint):
    ev = _evidence()
    _, specs_by_image = _qa_and_specs(5)
    p_cached = CheckpointPredictor(
        mock_checkpoint, device="cpu", batch_size=2, query_batch_size=2, reuse_image_features=True
    )
    images = p_cached.predict_images([ev])
    pred = images[0]
    assert pred.image_index == 0
    assert len(pred.color) == 3 and set(pred.color) <= set(COLORS)
    assert len(pred.shape) == 3 and set(pred.shape) <= set(SHAPES)
    assert len(pred.spatial) == 3
    for i in range(3):
        assert len(pred.spatial[i]) == 3
        for j in range(3):
            assert len(pred.spatial[i][j]) == 4
            assert all(b in (0, 1) for b in pred.spatial[i][j])
        assert pred.spatial[i][i] == (0, 0, 0, 0)  # 模型 mask 对角

    q_cached = p_cached.predict_queries_grouped({0: ev}, specs_by_image)
    p_full = CheckpointPredictor(
        mock_checkpoint, device="cpu", batch_size=1, query_batch_size=1, reuse_image_features=False
    )
    q_full = p_full.predict_queries_grouped({0: ev}, specs_by_image)
    # 复用全图特征路径必须与 CapabilityExpert 的 N=0 完整前向一致
    assert set(q_cached) == set(q_full)
    for qa_id in q_cached:
        assert q_cached[qa_id].counts == q_full[qa_id].counts
        assert q_cached[qa_id].exists == q_full[qa_id].exists
    # 每个 count/exist 节点都应有预测；节点下标与 program 中一致
    for spec in specs_by_image[0]:
        if spec.op == "count":
            assert spec.node_index in q_cached[spec.qa_id].counts
            assert 0 <= q_cached[spec.qa_id].counts[spec.node_index] <= 10
        else:
            assert spec.node_index in q_cached[spec.qa_id].exists
            assert isinstance(q_cached[spec.qa_id].exists[spec.node_index], bool)


def test_dump_roundtrip_and_manifest(mock_checkpoint, tmp_path):
    out_dir = tmp_path / "dump"
    manifest = dump_e5_predictions(
        mock_checkpoint,
        split="val-dev",
        limit_questions=5,
        output_dir=out_dir,
        device="cpu",
        batch_size=4,
        query_batch_size=4,
        smoke=True,
        expert_id="A-color-small",
    )
    assert manifest["schema_version"] == 1
    assert manifest["split"] == "val-dev"
    assert manifest["partition"] == "val-dev"
    assert manifest["limit_questions"] == 5
    assert manifest["n_questions"] == 5
    assert manifest["n_images"] == 1
    assert manifest["n_count_queries"] == 1
    assert manifest["n_exist_queries"] == 3
    assert manifest["n_query_qa_rows"] == 4
    assert manifest["smoke"] is True
    assert manifest["final"] is False
    assert manifest["mock_backbone"] is True
    assert manifest["run_label"] == "pipeline_smoke"
    assert manifest["checkpoint_sha256"] == sha256_file(mock_checkpoint)
    assert manifest["expert"] == "A-color-small"
    assert manifest["node"] == "A-color-small"
    assert (out_dir / "manifest.json").is_file()
    assert manifest["image_predictions_sha256"] == sha256_file(out_dir / "image_predictions.jsonl")
    assert manifest["query_predictions_sha256"] == sha256_file(out_dir / "query_predictions.jsonl")

    images = load_image_predictions(out_dir / "image_predictions.jsonl")
    queries = load_query_predictions(out_dir / "query_predictions.jsonl")
    assert set(images) == {0}
    assert len(images[0].color) == 5  # derived_boxes val image 0 has 5 objects
    assert len(images[0].shape) == 5
    assert len(images[0].spatial) == 5
    # 查询表覆盖前 5 题中的 4 个 count/exist 节点（2 count + 3 exist 分属 4 个 QA）
    assert set(queries) == {"val:0", "val:1", "val:3", "val:5"}
    assert queries["val:0"].exists and 5 in queries["val:0"].exists
    assert queries["val:5"].counts and 5 in queries["val:5"].counts

    # 用 dump 出的表构造 provider，执行 QA（head 模式只看 D 头预测）
    provider = PredictionTableProvider(images, queries, name="dump-test")
    qa = load_qa(QA_PATH, limit=1)[0]
    ev = ImageEvidence(
        image_index=0,
        boxes=tuple((float(10 * k), float(10 * k), float(10 * k + 50), float(10 * k + 50)) for k in range(5)),
        sizes=("large", "small", "large", "small", "large"),
        materials=("metal", "rubber", "metal", "rubber", "metal"),
    )
    result = ProgramExecutor(provider, count_source="head").execute(
        qa["program"], ev, qa_id=qa["id"]
    )
    assert result.answer in ("yes", "no")


def test_dump_guards_and_pool_resolution(mock_checkpoint, tmp_path):
    with pytest.raises(ValueError, match="val-test"):
        dump_e5_predictions(
            mock_checkpoint, split="val-test", limit_questions=1, output_dir=tmp_path / "x"
        )
    with pytest.raises(ValueError, match="val-test"):
        dump_e5_predictions(
            mock_checkpoint,
            split="val-dev",
            qa_file=QA_PATH.with_name("qa_val_test.jsonl"),
            limit_questions=1,
            output_dir=tmp_path / "y",
        )
    with pytest.raises(ValueError):
        dump_e5_predictions(
            mock_checkpoint,
            split="val-test",
            final=True,
            qa_file=QA_PATH,
            limit_questions=1,
            output_dir=tmp_path / "z",
        )

    ckpt_sha = sha256_file(mock_checkpoint)
    pool_path = tmp_path / "pool.json"
    pool = {
        "schema_version": 1,
        "pool_id": "unit-pool",
        "nodes": {
            "A-color-small": {
                "checkpoint": str(mock_checkpoint),
                "checkpoint_sha256": ckpt_sha,
                "checkpoint_bytes": mock_checkpoint.stat().st_size,
            }
        },
    }
    pool_path.write_text(json.dumps(pool), encoding="utf-8")
    checkpoint, info = resolve_checkpoint_from_pool(pool_path, "A-color-small")
    assert checkpoint.resolve() == mock_checkpoint.resolve()
    assert info["pool_id"] == "unit-pool"
    assert info["pool_node"] == "A-color-small"
    assert info["pool_checkpoint_sha256"] == ckpt_sha
    with pytest.raises(ValueError):
        resolve_checkpoint_from_pool(pool_path, "B-shape-small")
    pool["nodes"]["A-color-small"]["checkpoint_sha256"] = "0" * 64
    pool_path.write_text(json.dumps(pool), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        resolve_checkpoint_from_pool(pool_path, "A-color-small")
