"""C 视觉 backbone 的静态核对（本地 transformers 4.49 无法构造 DINOv3 模型；不做真实加载声明）。"""
from __future__ import annotations

import pytest

from adtl.backbone import CBackboneUnavailableError, c_ckpt_static_report, load_backbone
from adtl.config import get_node_config


def test_c_node_to_ckpt_mapping_and_static_report():
    expected = {
        "small": ("models/agents/C-spatial/medium/model.pth", "dinov3_vit", 384),
        "medium": ("models/agents/C-spatial/small/model.pth", "dinov3_convnext", 768),
        "large": ("models/agents/C-spatial/large/model.pth", "dinov3_vit", 768),
    }
    for tier, (ckpt, model_type, feature_dim) in expected.items():
        node = get_node_config(f"C-spatial-{tier}")
        assert node["backbone"]["ckpt"] == ckpt
        assert node["backbone"]["expect_model_type"] == model_type
        assert node["feature_dim"] == feature_dim
        rep = c_ckpt_static_report(ckpt)
        assert rep["backbone_config"]["model_type"] == model_type
        assert rep["backbone_tensors"] > 0
        assert rep["ckpt_bytes"] > 100_000_000


def test_c_vit_bias_facts_vs_convnext():
    """静态事实（来自 checkpoint）：ViT q/v bias 存在、k bias 不存在；ConvNeXt 无 ViT bias。"""
    vit = c_ckpt_static_report("models/agents/C-spatial/medium/model.pth")
    bc = vit["backbone_config"]
    assert bc["model_type"] == "dinov3_vit"
    assert bc["query_bias"] is True and bc["value_bias"] is True and bc["key_bias"] is False
    assert vit["bias_key_counts"]["q_proj_bias"] > 0
    assert vit["bias_key_counts"]["v_proj_bias"] > 0
    assert vit["bias_key_counts"]["k_proj_bias"] == 0
    assert bc["transformers_version"].startswith("5.16")

    conv = c_ckpt_static_report("models/agents/C-spatial/small/model.pth")
    cbc = conv["backbone_config"]
    assert cbc["model_type"] == "dinov3_convnext"
    assert cbc["hidden_sizes"] == [96, 192, 384, 768]
    assert conv["bias_key_counts"]["q_proj_bias"] == 0
    # 旧 config 版本（未验证；云上需确认）
    assert cbc["transformers_version"] == "4.56.0.dev0"


def test_c_real_load_is_unavailable_on_local_transformers_4x():
    import transformers

    if int(str(transformers.__version__).split(".")[0]) >= 5:
        pytest.skip("transformers>=5 环境，C 真实加载应在云端由 scripts/env/verify_train_env.py --load-models 验证")
    node = get_node_config("C-spatial-small")
    with pytest.raises(CBackboneUnavailableError) as ei:
        load_backbone(node["backbone"], feature_dim=node["feature_dim"])
    msg = str(ei.value)
    assert "DINOv3" in msg and ("mock" in msg or "verify_train_env" in msg)
