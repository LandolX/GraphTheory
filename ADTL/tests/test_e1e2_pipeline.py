""""E1/E2 管线单元测试（mock backbone；真实权重加载由 smoke 的 train_experts/eval 日志证明）。"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from adtl.config import ADTL_ROOT, DERIVED_DIR, get_node_config
from adtl.data import (
    Sample,
    load_k_shot_episode,
    load_native_samples,
    transform_from_model_config,
)
from adtl.labels import NUM_COLOR, NUM_COUNT, NUM_EXIST, NUM_SHAPE, NUM_SPATIAL
from adtl.metrics import classification_metrics, count_metrics, spatial_metrics
from adtl.model import CapabilityExpert, build_expert_from_node, load_checkpoint, save_checkpoint
from adtl.program import ProgramTokenizer
from adtl.train import evaluate_capability, run_training

TMP = ADTL_ROOT / "temp_work/train-cache/pytest"
IMG = "datasets/clevr/CLEVR_v1.0/images/train/CLEVR_train_000000.png"
BOX1 = [227.49, 46.49, 310.51, 129.51]
BOX2 = [53.71, 68.71, 132.29, 147.29]
BOX3 = [292.84, 135.84, 345.16, 188.16]


def _mock_expert(node_id: str = "A-color-small"):
    model, cfg = build_expert_from_node(get_node_config(node_id), mock_backbone=True)
    return model, cfg


def _load_script(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, ADTL_ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _samples_for(capability: str):
    if capability == "color":
        return [Sample("color", IMG, [BOX1], label=0, meta={}), Sample("color", IMG, [BOX2], label=2, meta={})]
    if capability == "shape":
        return [Sample("shape", IMG, [BOX1], label=0, meta={}), Sample("shape", IMG, [BOX2], label=1, meta={})]
    if capability == "spatial":
        return [
            Sample("spatial", IMG, [BOX1, BOX2], label=[1, 0, 1, 0], meta={}),
            Sample("spatial", IMG, [BOX1, BOX3], label=[0, 1, 0, 1], meta={}),
        ]
    if capability == "count":
        prog_count = [
            {"function": "scene", "inputs": [], "value_inputs": []},
            {"function": "count", "inputs": [0], "value_inputs": []},
        ]
        prog_exist = [
            {"function": "scene", "inputs": [], "value_inputs": []},
            {"function": "filter_size", "inputs": [0], "value_inputs": ["small"]},
            {"function": "exist", "inputs": [1], "value_inputs": []},
        ]
        return [
            Sample("count", IMG, [], label=2, answer_type="count", program=prog_count, meta={}),
            Sample("count", IMG, [], label=0, answer_type="exist", program=prog_exist, meta={}),
        ]
    raise ValueError(capability)


def test_unified_forward_shapes_all_capabilities():
    model, cfg = _mock_expert("A-color-small")
    model.eval()
    tok = ProgramTokenizer(max_len=cfg["program"]["max_len"])
    tokens = tok.encode([_samples_for("count")[0].program, _samples_for("count")[1].program])
    images = torch.zeros(2, 3, 320, 480)

    with torch.no_grad():
        # N=1（对象级）
        boxes1 = torch.tensor([[BOX1], [BOX2]])
        mask1 = torch.ones(2, 1, dtype=torch.bool)
        out1 = model(images, boxes1, mask1, capability="color")
        assert out1["color_logits"].shape == (2, 1, NUM_COLOR)
        assert out1["shape_logits"].shape == (2, 1, NUM_SHAPE)
        assert out1["spatial_logits"].shape == (2, 1, 1, NUM_SPATIAL)
        assert out1["count_logits"].shape == (2, NUM_COUNT)
        assert out1["exist_logits"].shape == (2, NUM_EXIST)
        assert out1["embedding"].shape == (2, 256)
        assert set(out1["head_embeddings"].keys()) == {"color", "shape", "spatial", "count", "exist"}

        # N=2（pair 级）
        boxes2 = torch.tensor([[BOX1, BOX2], [BOX1, BOX3]])
        mask2 = torch.ones(2, 2, dtype=torch.bool)
        out2 = model(images, boxes2, mask2, capability="spatial")
        assert out2["spatial_logits"].shape == (2, 2, 2, NUM_SPATIAL)
        assert out2["color_logits"].shape == (2, 2, NUM_COLOR)
        assert out2["embedding"].shape == (2, 256)
        # 对角 pair 被 mask 为 0
        assert out2["spatial_logits"][:, 0, 0, :].abs().sum().item() == 0
        assert out2["spatial_logits"][:, 1, 1, :].abs().sum().item() == 0

        # N=0（D 的 count/exist；用 program 条件）
        boxes0 = torch.zeros(2, 0, 4)
        mask0 = torch.zeros(2, 0, dtype=torch.bool)
        out3 = model(
            images,
            boxes0,
            mask0,
            tokens["func_ids"],
            tokens["value_ids"],
            tokens["mask"],
            capability="count",
        )
        assert out3["color_logits"].shape == (2, 0, NUM_COLOR)
        assert out3["spatial_logits"].shape == (2, 0, 0, NUM_SPATIAL)
        assert out3["count_logits"].shape == (2, 11)
        assert out3["exist_logits"].shape == (2, 2)
        assert out3["embedding"].shape == (2, 256)
        assert torch.isfinite(out3["count_logits"]).all()


def test_pair_geometry_is_ordered_and_diagonal_zero():
    from adtl.model import pair_geometry

    boxes = torch.tensor([[[0.0, 0.0, 100.0, 100.0], [200.0, 100.0, 300.0, 200.0]]])
    g = pair_geometry(boxes, height=200, width=400)
    assert g.shape == (1, 2, 2, 16)
    assert g[0, 0, 0].abs().sum().item() == 0 and g[0, 1, 1].abs().sum().item() == 0
    # ref0 center (0.125,0.25), tgt1 center (0.625,0.75) -> dx=0.5, dy=0.5
    assert math.isclose(g[0, 0, 1, 8].item(), 0.5, rel_tol=1e-5)
    assert math.isclose(g[0, 0, 1, 9].item(), 0.5, rel_tol=1e-5)
    # 反向 pair 的 dx/dy 取反
    assert math.isclose(g[0, 1, 0, 8].item(), -0.5, rel_tol=1e-5)
    assert math.isclose(g[0, 1, 0, 9].item(), -0.5, rel_tol=1e-5)


def test_train_scopes_freeze_non_target_and_backbone():
    model, _ = _mock_expert("A-color-small")
    counts = {}
    for scope in ("head", "adapter", "full"):
        s = model.set_train_scope(scope, "spatial")
        counts[scope] = s["trainable_params"]
        assert s["breakdown"]["spatial_head"]["params"] > 0
        assert s["breakdown"]["spatial_head"]["trainable"] == s["breakdown"]["spatial_head"]["params"]
        if scope in ("head", "adapter"):
            assert s["breakdown"]["backbone"]["trainable"] == 0
        else:
            assert s["breakdown"]["backbone"]["trainable"] == s["breakdown"]["backbone"]["params"]
        # 非目标能力头始终冻结
        assert s["breakdown"]["color_head"]["trainable"] == 0
        assert s["breakdown"]["shape_head"]["trainable"] == 0
        if scope == "head":
            assert s["breakdown"]["adapters"]["trainable"] == 0
        else:
            assert s["breakdown"]["adapters"]["trainable"] == s["breakdown"]["adapters"]["params"]
    assert counts["head"] < counts["adapter"] < counts["full"]

    # backbone 冻结时 train() 后 backbone 仍为 eval；adapter/full 正常
    model.set_train_scope("head", "color")
    model.train()
    assert model.backbone.training is False
    model.set_train_scope("full", "color")
    model.train()
    assert model.backbone.training is True


@pytest.mark.parametrize("capability", ["color", "shape", "spatial", "count"])
def test_one_optimizer_step_each_capability_mock(capability):
    model, cfg = _mock_expert("A-color-small")
    model.set_train_scope("full", capability)
    transform = transform_from_model_config(cfg)
    samples = _samples_for(capability)
    info = run_training(
        model,
        capability,
        lambda epoch: samples,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        weight_decay=1e-4,
        grad_clip=1.0,
        max_steps=1,
        device=torch.device("cpu"),
        transform=transform,
        log=lambda s: None,
    )
    assert info["steps"] == 1
    assert info["final_loss"] is not None and math.isfinite(info["final_loss"])
    assert len(info["history"]) == 1


def test_checkpoint_roundtrip_and_eval_val_dev():
    TMP.mkdir(parents=True, exist_ok=True)
    model, cfg = _mock_expert("A-color-small")
    model.set_train_scope("full", "color")
    transform = transform_from_model_config(cfg)
    samples = _samples_for("color")
    run_training(
        model,
        "color",
        lambda epoch: samples,
        epochs=1,
        batch_size=2,
        lr=1e-3,
        weight_decay=1e-4,
        grad_clip=1.0,
        max_steps=1,
        device=torch.device("cpu"),
        transform=transform,
        log=lambda s: None,
    )
    ckpt = TMP / "roundtrip/model.pt"
    meta = {"schema_version": 1, "phase": "test", "node": "A-color-small", "mock_backbone": True, "created_at": "test"}
    save_checkpoint(ckpt, model, meta)
    assert (TMP / "roundtrip/meta.json").is_file()
    loaded, payload = load_checkpoint(ckpt, device="cpu")
    assert payload["meta"]["mock_backbone"] is True
    # state_dict 完全一致
    for k, v in model.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k]), k
    # 前向数值一致
    model.eval()
    tok = ProgramTokenizer(max_len=cfg["program"]["max_len"])
    images = torch.zeros(1, 3, 320, 480)
    boxes = torch.tensor([[BOX1]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    empty = tok.encode([None])
    with torch.no_grad():
        a = model(images, boxes, mask, empty["func_ids"], empty["value_ids"], empty["mask"], capability="color")
        b = loaded(images, boxes, mask, empty["func_ids"], empty["value_ids"], empty["mask"], capability="color")
    assert torch.allclose(a["color_logits"], b["color_logits"], atol=1e-6)

    # 重载后在 val-dev 评测（只读 val-dev；limit=2）
    res = evaluate_capability(loaded, "color", limit=2, batch_size=2, device="cpu", log=lambda s: None)
    assert res["partition"] == "val-dev"
    assert res["n"] == 2
    assert "accuracy" in res["metrics"] and "macro_f1" in res["metrics"]
    # 其它头也都能在 val-dev 上运行（接口验证；随机头，不解读数字）
    for cap in ("shape", "spatial", "count"):
        r = evaluate_capability(loaded, cap, limit=2, batch_size=2, device="cpu", log=lambda s: None)
        assert r["partition"] == "val-dev" and r["n"] == 2
        assert r["metrics"]


def test_k_shot_episode_structure_and_non_native_target_guard():
    meta, samples = load_k_shot_episode(capability="shape", K=2, seed=0)
    assert meta["episode_id"] == "shape:seed0:K2"
    assert len(samples) == 6
    assert sorted(s.label for s in samples) == [0, 0, 1, 1, 2, 2]
    assert all(s.capability == "shape" and len(s.boxes) == 1 for s in samples)

    _, sp = load_k_shot_episode(capability="spatial", K=2, seed=0)
    assert len(sp) == 8
    assert all(len(s.boxes) == 2 and sum(s.label) == 2 for s in sp)

    _, ct = load_k_shot_episode(capability="count", K=2, seed=0)
    assert len(ct) == 26
    assert {s.answer_type for s in ct} == {"count", "exist"}
    assert all(s.program and s.boxes == [] for s in ct)

    _, col = load_k_shot_episode(capability="color", K=2, seed=0)
    assert len(col) == 16
    assert all(isinstance(s.label, int) for s in col)

    # 训练数据 native-train / 评测数据 val-dev 的 partition 标记
    train_s = load_native_samples("color", "native-train", limit=1)[0]
    val_s = load_native_samples("count", "val-dev", limit=1)[0]
    assert train_s.meta["partition"] == "native-train"
    assert val_s.meta["partition"] == "val-dev"
    assert "/images/test/" not in train_s.image_path and "/images/test/" not in val_s.image_path

    # E2 目标必须是非本域：A-color 专家 -> color 应被拒绝（返回码 2）
    TMP.mkdir(parents=True, exist_ok=True)
    model, _ = _mock_expert("A-color-small")
    ckpt = TMP / "guard/model.pt"
    save_checkpoint(
        ckpt,
        model,
        {"schema_version": 1, "phase": "test", "node": "A-color-small", "mock_backbone": True, "created_at": "test"},
    )
    train_adapt = _load_script("train_adapt_test", "scripts/train_adapt.py")
    rc = train_adapt.main(
        [
            "--checkpoint",
            str(ckpt),
            "--capability",
            "color",
            "--K",
            "2",
            "--episode-seed",
            "0",
            "--train-scope",
            "head",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--eval-limit",
            "2",
            "--device",
            "cpu",
            "--out-dir",
            str(TMP / "guard/out"),
            "--metrics-dir",
            str(TMP / "guard/out"),
        ]
    )
    assert rc == 2


def test_e2_script_end_to_end_mock_head():
    """A-color(mock) -> shape K=2 head，2 步 + 前后 val-dev 评测；验证脚本闭环。"""
    TMP.mkdir(parents=True, exist_ok=True)
    model, _ = _mock_expert("A-color-small")
    ckpt = TMP / "e2base/model.pt"
    save_checkpoint(
        ckpt,
        model,
        {"schema_version": 1, "phase": "test", "node": "A-color-small", "mock_backbone": True, "created_at": "test"},
    )
    train_adapt = _load_script("train_adapt_e2_test", "scripts/train_adapt.py")
    out = TMP / "e2run"
    rc = train_adapt.main(
        [
            "--checkpoint",
            str(ckpt),
            "--capability",
            "shape",
            "--K",
            "2",
            "--episode-seed",
            "0",
            "--train-scope",
            "head",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--batch-size",
            "4",
            "--eval-limit",
            "2",
            "--device",
            "cpu",
            "--out-dir",
            str(out / "ckpt"),
            "--metrics-dir",
            str(out),
        ]
    )
    assert rc == 0
    assert (out / "ckpt/model.pt").is_file()
    assert (out / "ckpt/meta.json").is_file()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["target_capability"] == "shape"
    assert metrics["before"]["partition"] == "val-dev"
    assert metrics["after"]["partition"] == "val-dev"
    assert metrics["after"]["n"] == 2
    assert "accuracy" in metrics["after"]["metrics"]
    meta = json.loads((out / "ckpt/meta.json").read_text())
    assert meta["phase"] == "E2_k_shot" and meta["target_capability"] == "shape"
    assert meta["episode"]["episode_id"] == "shape:seed0:K2"
    assert meta["kd"]["enabled"] is False


def test_metric_functions_basic():
    cm = classification_metrics([0, 1, 2, 2], [0, 2, 2, 1], ["a", "b", "c"])
    assert cm["accuracy"] == pytest.approx(0.5)
    assert cm["per_class"]["a"]["f1"] == pytest.approx(1.0)
    assert cm["macro_f1"] == pytest.approx((1.0 + 0.0 + 0.5) / 3, rel=1e-6)

    sm = spatial_metrics([[1, 0, 1, 0], [0, 1, 0, 1]], [[1, 0, 1, 0], [0, 1, 1, 0]])
    assert sm["n"] == 2 and sm["exact_match"] == pytest.approx(0.5)
    assert sm["bit_accuracy"] == pytest.approx(6 / 8)
    assert set(sm["per_predicate"].keys()) == {"left", "right", "front", "behind"}

    ct = count_metrics([0, 2, 2], [1, 2, 3])
    assert ct["mae"] == pytest.approx(2 / 3)
    assert ct["accuracy"] == pytest.approx(1 / 3)
