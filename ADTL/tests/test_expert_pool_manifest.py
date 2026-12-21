"""专家池 manifest 构建/校验的单元测试（不依赖真实权重）。"""
from __future__ import annotations

import json

import pytest

from adtl.pool import (
    build_pool_manifest,
    load_pool_manifest,
    sha256_file,
    verify_pool_manifest,
)


def _make_checkpoint(root, node: str, *, mock: bool = False, capability: str = "color"):
    d = root / node
    d.mkdir(parents=True)
    ckpt = d / "model.pt"
    ckpt.write_bytes(("weights:" + node).encode())
    (d / "meta.json").write_text(
        json.dumps(
            {
                "node": node,
                "native_capability": capability,
                "phase": "E1_native",
                "run_id": f"e1:{node}:full:seed0",
                "train_scope": "full",
                "mock_backbone": mock,
            }
        ),
        encoding="utf-8",
    )
    return ckpt


def test_build_and_verify_complete_pool(tmp_path):
    nodes = ["A-color-small", "B-shape-small"]
    node_paths = {
        "A-color-small": _make_checkpoint(tmp_path, "A-color-small", capability="color"),
        "B-shape-small": _make_checkpoint(tmp_path, "B-shape-small", capability="shape"),
    }
    manifest = build_pool_manifest(
        node_paths,
        pool_id="unit",
        expected_nodes=nodes,
        out_path=tmp_path / "manifest.json",
    )
    assert manifest["complete"] is True
    assert manifest["contains_mock"] is False
    assert set(manifest["nodes"]) == set(nodes)
    spec = manifest["nodes"]["A-color-small"]
    assert spec["capability"] == "color"
    assert spec["checkpoint_bytes"] == len("weights:A-color-small")
    assert spec["checkpoint_sha256"] == sha256_file(node_paths["A-color-small"])

    loaded = load_pool_manifest(tmp_path / "manifest.json")
    assert loaded["pool_id"] == "unit"
    result = verify_pool_manifest(tmp_path / "manifest.json")
    assert result["ok"] is True
    assert result["n_checked"] == 2


def test_manifest_detects_tampering(tmp_path):
    nodes = ["A-color-small"]
    ckpt = _make_checkpoint(tmp_path, "A-color-small")
    manifest = build_pool_manifest(
        {"A-color-small": ckpt}, pool_id="unit", expected_nodes=nodes,
        out_path=tmp_path / "manifest.json",
    )
    ckpt.write_bytes(b"tampered")
    result = verify_pool_manifest(tmp_path / "manifest.json")
    assert result["ok"] is False
    assert any("sha256" in e for e in result["errors"])
    assert manifest["nodes"]["A-color-small"]["checkpoint_sha256"]


def test_partial_and_mock_require_explicit_flags(tmp_path):
    nodes = ["A-color-small", "B-shape-small"]
    ckpt = _make_checkpoint(tmp_path, "A-color-small", mock=True)
    with pytest.raises(ValueError):
        build_pool_manifest({"A-color-small": ckpt}, pool_id="u", expected_nodes=nodes)
    with pytest.raises(ValueError):
        build_pool_manifest(
            {"A-color-small": ckpt}, pool_id="u", expected_nodes=nodes, allow_partial=True
        )
    manifest = build_pool_manifest(
        {"A-color-small": ckpt},
        pool_id="u",
        expected_nodes=nodes,
        allow_partial=True,
        allow_mock=True,
    )
    assert manifest["complete"] is False
    assert manifest["missing_nodes"] == ["B-shape-small"]
    assert manifest["contains_mock"] is True


def test_unknown_node_rejected(tmp_path):
    ckpt = _make_checkpoint(tmp_path, "X", capability="color")
    with pytest.raises(ValueError):
        build_pool_manifest({"X": ckpt}, pool_id="u", expected_nodes=["A-color-small"])
