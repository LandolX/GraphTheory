import json
from pathlib import Path

import torch

from scripts.count_v2_fuse_features import fuse


def _store(path: Path, dim: int, values: list[float], n_objects: int = 2):
    images = {
        "native-train:0": {
            "feats": torch.full((n_objects, dim), values[0], dtype=torch.float16),
            "boxes": torch.zeros(n_objects, 4),
            "n_objects": n_objects,
            "image_index": 0,
        },
        "native-train:1": {
            "feats": torch.full((n_objects, dim), values[1], dtype=torch.float16),
            "boxes": torch.ones(n_objects, 4),
            "n_objects": n_objects,
            "image_index": 1,
        },
    }
    torch.save({"feature_dim": dim, "partition": "native-train", "images": images}, path)


def test_fuse_concatenates_features_and_preserves_boxes(tmp_path):
    a = tmp_path / "a.pt"
    b = tmp_path / "b.pt"
    _store(a, 2, [1.0, 2.0])
    _store(b, 3, [4.0, 5.0])
    out = tmp_path / "fused.pt"
    meta = fuse([torch.load(a, weights_only=False), torch.load(b, weights_only=False)], out)
    assert meta["feature_dim"] == 5
    payload = torch.load(out, weights_only=False)
    assert payload["images"]["native-train:0"]["feats"].shape == (2, 5)
    assert float(payload["images"]["native-train:0"]["feats"][0, 0]) == 1.0
    assert float(payload["images"]["native-train:0"]["feats"][0, -1]) == 4.0
    assert torch.equal(payload["images"]["native-train:1"]["boxes"], torch.ones(2, 4))


def test_fuse_limit_filters_by_image_index(tmp_path):
    a = tmp_path / "a.pt"
    _store(a, 1, [1.0, 2.0])
    out = tmp_path / "fused.pt"
    meta = fuse([torch.load(a, weights_only=False)], out, limit=1)
    assert meta["image_count"] == 1
    assert "native-train:0" in torch.load(out, weights_only=False)["images"]
