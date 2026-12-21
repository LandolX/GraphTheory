"""Adapter discovery and legacy-checkpoint compatibility tests.

Regression context (2026-12-19): transformers 5.x HF ViT keeps layers at
``model.layers`` (no ``model.encoder.layer``). The HFAutoBackbone adapter-site
fallback missed that attribute, so A/B/D ViT-large models silently had zero
adapters and ``scope=adapter`` KD was head-only. Existing large checkpoints
therefore also need to load into a model that now installs zero-init adapters.
"""
from __future__ import annotations

import torch
import pytest
from torch import nn

from adtl.config import get_node_config
from adtl.model import build_expert_from_node, load_checkpoint
from adtl.backbone import _find_module_list


def test_find_module_list_supports_direct_layers_attribute():
    class FakeBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(2, 2) for _ in range(3)])

    model = FakeBackbone()
    sites = _find_module_list(model, [("encoder", "layer"), ("layer",), ("layers",)])
    assert len(sites) == 3
    assert sites[0] is model.layers[0]


def _mock_expert():
    expert, _cfg = build_expert_from_node(get_node_config("A-color-small"), mock_backbone=True)
    return expert


def test_legacy_checkpoint_without_adapters_loads_with_zero_identity(tmp_path):
    expert = _mock_expert()
    assert len(expert.adapters) > 0
    # Residual adapters are identity when the last projection is zero; legacy
    # checkpoints were saved before those tensors existed.
    for a in expert.adapters:
        assert torch.count_nonzero(a.net[-1].weight) == 0
        assert torch.count_nonzero(a.net[-1].bias) == 0
    ckpt = tmp_path / "legacy/model.pt"
    ckpt.parent.mkdir(parents=True)
    payload = {
        "schema_version": 1,
        "model_config": expert.model_cfg,
        "state_dict": {
            k: v for k, v in expert.state_dict().items() if not k.startswith("adapters.")
        },
        "meta": {"schema_version": 1, "phase": "legacy_test"},
    }
    torch.save(payload, str(ckpt))
    loaded, got = load_checkpoint(ckpt, device="cpu")
    assert got["meta"]["phase"] == "legacy_test"
    assert len(loaded.adapters) == len(expert.adapters)
    for a in loaded.adapters:
        assert torch.count_nonzero(a.net[-1].weight) == 0
        assert torch.count_nonzero(a.net[-1].bias) == 0
    # Base weights are unchanged; zero-last-layer adapters preserve the forward
    # identity while restoring the adapter parameters for future training.
    for k, v in expert.state_dict().items():
        if not k.startswith("adapters."):
            assert torch.equal(v, loaded.state_dict()[k]), k


def test_partial_adapter_checkpoint_is_rejected(tmp_path):
    expert = _mock_expert()
    adapter_keys = sorted(k for k in expert.state_dict() if k.startswith("adapters."))
    assert adapter_keys
    ckpt = tmp_path / "partial/model.pt"
    ckpt.parent.mkdir(parents=True)
    payload = {
        "schema_version": 1,
        "model_config": expert.model_cfg,
        "state_dict": {
            k: v
            for k, v in expert.state_dict().items()
            if not k.startswith("adapters.") or k == adapter_keys[0]
        },
        "meta": {"schema_version": 1, "phase": "partial_test"},
    }
    torch.save(payload, str(ckpt))
    with pytest.raises(RuntimeError, match="状态字典不匹配"):
        load_checkpoint(ckpt, device="cpu")


def test_missing_non_adapter_key_is_still_rejected(tmp_path):
    expert = _mock_expert()
    first_key = next(k for k in expert.state_dict() if not k.startswith("adapters."))
    ckpt = tmp_path / "missing/model.pt"
    ckpt.parent.mkdir(parents=True)
    payload = {
        "schema_version": 1,
        "model_config": expert.model_cfg,
        "state_dict": {
            k: v for k, v in expert.state_dict().items() if k != first_key
        },
        "meta": {"schema_version": 1, "phase": "missing_test"},
    }
    torch.save(payload, str(ckpt))
    with pytest.raises(RuntimeError, match="状态字典不匹配"):
        load_checkpoint(ckpt, device="cpu")
