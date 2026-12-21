"""按图像分组的 E1 训练路径（2026-12-18 云端吞吐修正）的 CPU 单元测试。

用临时合成数据覆盖：color 的对象级分组 + padding mask、spatial 的全 N×N 对分组、
grouped loss 以及 run_grouped_training 的一步真实前向/反向（mock backbone，CPU）。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from adtl.config import get_node_config
from adtl.data import ImageTransform, NativeGroupedSource
from adtl.model import build_expert_from_node
from adtl.train import compute_grouped_supervised_loss, run_grouped_training


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _make_img(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (224, 224), (120, 80, 40)).save(path)
    return str(path)


def _base(i: int, img: str) -> dict:
    return {
        "image_index": i,
        "image_filename": f"img_{i}.png",
        "clevr_split": "train",
        "partition": "native-train",
        "image_path": img,
    }


def test_grouped_color_batches_and_mask(tmp_path):
    data = tmp_path / "derived"
    data.mkdir()
    img0 = _make_img(tmp_path / "images/0.png")
    img1 = _make_img(tmp_path / "images/1.png")
    rows = [
        {**_base(0, img0), "object_index": 0, "box": [10, 10, 50, 50], "color": "red"},
        {**_base(0, img0), "object_index": 1, "box": [60, 60, 100, 100], "color": "blue"},
        {**_base(1, img1), "object_index": 0, "box": [20, 20, 80, 80], "color": "green"},
    ]
    _write_jsonl(data / "native_color.jsonl", rows)
    src = NativeGroupedSource("color", data_dir=data, cache_dir=tmp_path / "cache", seed=0)
    assert len(src) == 2
    batches = list(src.iter_batches(epoch=0, batch_size=2, transform=ImageTransform([0.5] * 3, [0.5] * 3)))
    assert len(batches) == 1
    b = batches[0]
    assert b["images"].shape == (2, 3, 224, 224)
    assert b["boxes"].shape == (2, 2, 4)
    assert b["target_mask"].tolist() == [[True, True], [True, False]]
    assert b["targets"][1, 1].item() == 0  # padded 对象不参与 loss
    loss, parts = compute_grouped_supervised_loss(
        {"color_logits": torch.zeros(2, 2, 8, requires_grad=True), "shape_logits": torch.zeros(2, 2, 3)},
        b,
    )
    loss.backward()
    assert torch.isfinite(loss) and "ce" in parts


def test_grouped_spatial_pairs_and_mask(tmp_path):
    data = tmp_path / "derived"
    data.mkdir()
    img = _make_img(tmp_path / "images/0.png")
    pairs = [([1, 0, 1, 0], 0, 1), ([0, 1, 0, 1], 1, 0)]
    rows = []
    for labels, ref, tgt in pairs:
        rows.append(
            {
                **_base(0, img),
                "reference_index": ref,
                "target_index": tgt,
                "reference_box": [10, 10, 50, 50] if ref == 0 else [60, 60, 100, 100],
                "target_box": [60, 60, 100, 100] if tgt == 1 else [10, 10, 50, 50],
                "labels": labels,
            }
        )
    _write_jsonl(data / "native_spatial.jsonl", rows)
    src = NativeGroupedSource("spatial", data_dir=data, cache_dir=tmp_path / "cache", seed=0)
    b = next(src.iter_batches(epoch=0, batch_size=1, transform=ImageTransform([0.5] * 3, [0.5] * 3)))
    assert b["boxes"].shape == (1, 2, 4)
    assert b["targets"].shape == (1, 2, 2, 4)
    mask = b["target_mask"][0]
    assert bool(mask[0, 1]) and bool(mask[1, 0])
    assert not bool(mask[0, 0]) and not bool(mask[1, 1])
    assert b["targets"][0, 0, 1].tolist() == [1.0, 0.0, 1.0, 0.0]
    loss, _ = compute_grouped_supervised_loss(
        {"spatial_logits": torch.zeros(1, 2, 2, 4, requires_grad=True)}, b
    )
    loss.backward()
    assert torch.isfinite(loss)


def test_run_grouped_training_one_cpu_step(tmp_path):
    data = tmp_path / "derived"
    data.mkdir()
    img = _make_img(tmp_path / "images/0.png")
    rows = [
        {**_base(0, img), "object_index": 0, "box": [10, 10, 50, 50], "color": "red"},
        {**_base(0, img), "object_index": 1, "box": [60, 60, 100, 100], "color": "blue"},
    ]
    _write_jsonl(data / "native_color.jsonl", rows)
    src = NativeGroupedSource("color", data_dir=data, cache_dir=tmp_path / "cache", seed=0)
    transform = ImageTransform([0.5] * 3, [0.5] * 3)
    model, cfg = build_expert_from_node(get_node_config("A-color-small"), mock_backbone=True)
    model.set_train_scope("full", "color")
    info = run_grouped_training(
        model,
        "color",
        lambda epoch: src.iter_batches(epoch=epoch, batch_size=1, transform=transform),
        epochs=1,
        batch_size=1,
        lr=1e-4,
        weight_decay=0.0,
        grad_clip=1.0,
        max_steps=1,
        device="cpu",
        log=lambda *_: None,
    )
    assert info["steps"] == 1
    assert info["train_mode"] == "grouped"
    assert info["final_loss"] is not None and torch.isfinite(torch.tensor(info["final_loss"]))
