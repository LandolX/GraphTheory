"""本地 backbone 加载（不下载任何东西；只读 models/ 下已校验权重）。

支持四类实现：
  - timm_cnn   : timm resnet18 / resnet50（A/B/D-small 初始化、A-medium/D-medium）
  - hf_auto    : transformers AutoModel 基座（A-large/D-large ViT-B；B-medium ResNet-50；B-large ViT-B）
  - c_dinov3   : C 的 relsgg 视觉 backbone（仅 transformers 5.x 云环境；本地明确报错）
  - mock       : 仅用于 C 在本地无 DINOv3 时的管线冒烟（显式标记 mock，不冒充真实 C）

统一 forward: (B,3,H,W) -> (B, feature_dim) 池化特征。
adapter_sites(): 返回可挂残差 adapter 的中间层模块列表（供 model.py 插入 adapter）。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ADTL_ROOT, rel_to_root, resolve_path

_CACHE = ADTL_ROOT / ".cache"


def set_offline_env() -> None:
    """与 scripts/env/smoke_*.py 相同的离线/缓存设置；禁止把缓存写进 home。"""
    os.environ.setdefault("HF_HOME", str(_CACHE / "hf"))
    os.environ.setdefault("HF_HUB_CACHE", str(_CACHE / "hf" / "hub"))
    os.environ.setdefault("MODELSCOPE_CACHE", str(_CACHE / "modelscope"))
    os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE / "xdg"))
    os.environ.setdefault("TORCH_HOME", str(_CACHE / "torch"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


class BackboneUnavailableError(RuntimeError):
    pass


class CBackboneUnavailableError(BackboneUnavailableError):
    pass


class BaseBackbone(nn.Module):
    kind = "base"
    is_mock = False

    def __init__(self, feature_dim: int, image_size: int = 224):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.image_size = int(image_size)
        self.load_info: dict = {}

    def adapter_sites(self) -> list[nn.Module]:
        return []

    def describe(self) -> dict:
        info = {
            "kind": self.kind,
            "feature_dim": self.feature_dim,
            "image_size": self.image_size,
            "is_mock": self.is_mock,
            "backbone_params": int(sum(p.numel() for p in self.parameters())),
        }
        info.update(self.load_info)
        return info


def _pool_feature(feat: torch.Tensor, feature_dim: int, where: str) -> torch.Tensor:
    """把 backbone 输出池化成 (B, feature_dim)；兼容 CNN map 与 token 序列。"""
    if feat.dim() == 4:
        # (B,C,H,W)；少数模型会给 (B,H,W,C)，按 hidden 维判断后转置
        if feat.shape[1] != feature_dim and feat.shape[-1] == feature_dim:
            feat = feat.permute(0, 3, 1, 2).contiguous()
        feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
    elif feat.dim() == 3:
        feat = feat.mean(dim=1)
    elif feat.dim() != 2:
        raise RuntimeError(f"{where}: 无法池化 backbone 输出形状 {tuple(feat.shape)}")
    if feat.shape[1] != feature_dim:
        raise RuntimeError(
            f"{where}: pooled 特征维 {feat.shape[1]} != 配置 feature_dim {feature_dim}；请检查 nodes.yaml"
        )
    return feat


def _find_module_list(root: nn.Module, attr_paths: list[tuple[str, ...]], expected_len: int | None = None):
    for path in attr_paths:
        obj = root
        ok = True
        for a in path:
            obj = getattr(obj, a, None)
            if obj is None:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
            if expected_len is None or len(obj) == expected_len:
                return list(obj)
    return []


class TimmCNNBackbone(BaseBackbone):
    kind = "timm_cnn"

    def __init__(self, cfg: dict):
        set_offline_env()
        import timm
        from safetensors.torch import load_file

        self.cfg = cfg
        model_dir = resolve_path(cfg["dir"])
        weights = model_dir / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"缺少 {weights}（timm 权重未下载/路径错）")
        local_cfg = json.loads((model_dir / "config.json").read_text())
        arch = local_cfg["architecture"]
        num_classes = int(local_cfg.get("num_classes", 1000))
        model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
        sd = load_file(str(weights))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"timm {arch} 权重未严格匹配: missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        n_file = len(sd)
        # 去掉分类头：统一接口自带四头；分类头不参与本域训练
        model.reset_classifier(0)
        super().__init__(feature_dim=int(cfg["feature_dim"]), image_size=int(cfg.get("image_size", 224)))
        self.model = model
        self._sites = [getattr(model, f"layer{i}") for i in range(1, 5) if hasattr(model, f"layer{i}")]
        if not self._sites and hasattr(model, "blocks"):
            self._sites = list(model.blocks)
        self.meta = {"architecture": arch, "num_classes": num_classes}
        self.load_info = {
            "weights": rel_to_root(weights),
            "strict_load": True,
            "file_tensors": n_file,
            "classifier_removed": True,
            "note": "timm created pretrained=False + safetensors strict load; classifier head reset",
        }
        self.model.eval()

    def adapter_sites(self) -> list[nn.Module]:
        return list(self._sites)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model.forward_features(x)
        return _pool_feature(feat, self.feature_dim, f"timm_cnn:{self.meta.get('architecture')}")


class HFAutoBackbone(BaseBackbone):
    kind = "hf_auto"

    def __init__(self, cfg: dict):
        set_offline_env()
        from safetensors.torch import load_file
        from transformers import AutoModel

        self.cfg = cfg
        model_dir = resolve_path(cfg["dir"])
        if not model_dir.is_dir():
            raise FileNotFoundError(f"缺少 HF 模型目录 {model_dir}")
        model = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        expected = cfg.get("expected_model_type")
        actual = getattr(model.config, "model_type", None)
        if expected and actual != expected:
            raise RuntimeError(f"模型 model_type={actual}，期望 {expected}（{model_dir}）")
        model.eval()
        super().__init__(feature_dim=int(cfg["feature_dim"]), image_size=int(cfg.get("image_size", 224)))
        self.model = model

        # 记录权重覆盖：ckpt 文件键去掉 base_model_prefix 后与 base model state_dict 对比
        load_info: dict = {
            "dir": rel_to_root(model_dir),
            "model_type": actual,
            "architectures": list(getattr(model.config, "architectures", []) or []),
        }
        weights = model_dir / "model.safetensors"
        if weights.is_file():
            file_keys = set(load_file(str(weights)).keys())
            prefix = (getattr(model, "base_model_prefix", "") or "") + "."
            norm_file = {k[len(prefix):] if prefix != "." and k.startswith(prefix) else k for k in file_keys}
            model_keys = set(model.state_dict().keys())
            missing = sorted(model_keys - norm_file)
            extra = sorted(norm_file - model_keys)
            load_info.update(
                {
                    "weights": rel_to_root(weights),
                    "file_tensors": len(file_keys),
                    "base_model_prefix": prefix.rstrip("."),
                    "matched_tensors": len(model_keys & norm_file),
                    "newly_initialized_not_in_ckpt": missing,
                    "ckpt_tensors_not_used": extra,
                    "note": (
                        "AutoModel base 加载（分类头未使用）；"
                        "newly_initialized 多为 pooler 等本接口不用的模块，ckpt_tensors_not_used 为原分类头"
                    ),
                }
            )
        self.load_info = load_info

        sites: list[nn.Module] = []
        enc = getattr(model, "encoder", None)
        if enc is not None:
            if hasattr(enc, "stages") and isinstance(enc.stages, (nn.ModuleList, list, tuple)):
                sites = list(enc.stages)
            elif hasattr(enc, "layer") and isinstance(enc.layer, (nn.ModuleList, list, tuple)):
                sites = list(enc.layer)
            elif hasattr(enc, "layers") and isinstance(enc.layers, (nn.ModuleList, list, tuple)):
                sites = list(enc.layers)
        if not sites:
            sites = _find_module_list(
                model,
                [("encoder", "layer"), ("encoder", "stages"), ("blocks",), ("layer",), ("layers",)],
            )
        self._sites = sites

    def adapter_sites(self) -> list[nn.Module]:
        return list(self._sites)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=x)
        feat = getattr(out, "last_hidden_state", None)
        if feat is None:
            if isinstance(out, (tuple, list)):
                feat = out[0]
            elif isinstance(out, torch.Tensor):
                feat = out
            else:
                raise RuntimeError(f"hf_auto 输出缺少 last_hidden_state: {type(out)}")
        return _pool_feature(feat, self.feature_dim, f"hf_auto:{getattr(self.model.config, 'model_type', '?')}")


def extract_c_backbone_state_dict(ckpt: dict, prefix: str = "backbone.model.") -> tuple[dict, list[str], dict]:
    """从 relsgg checkpoint 抽出视觉 backbone state_dict（与 scripts/env/verify_train_env.py::c_backbone_probe 同口径）。"""
    model = ckpt.get("model")
    if not isinstance(model, dict):
        raise RuntimeError("C checkpoint 缺少 model state_dict")
    sd = {k[len(prefix):]: v for k, v in model.items() if k.startswith(prefix)}
    dropped = sorted(k for k in model if k.startswith("backbone.") and not k.startswith(prefix))
    bc = ckpt.get("backbone_config")
    if not isinstance(bc, dict):
        raise RuntimeError("C checkpoint 缺少 backbone_config")
    return sd, dropped, bc


def c_ckpt_static_report(ckpt_path: str | Path) -> dict:
    """不构造模型，只读 checkpoint 做静态核对（本地可用；用于 C 加载路径检查）。"""
    ckpt_path = resolve_path(ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd, dropped, bc = extract_c_backbone_state_dict(ckpt)
    bias_keys = {
        "q_proj_bias": sorted(k for k in sd if k.endswith("attention.q_proj.bias")),
        "v_proj_bias": sorted(k for k in sd if k.endswith("attention.v_proj.bias")),
        "k_proj_bias": sorted(k for k in sd if k.endswith("attention.k_proj.bias")),
    }
    return {
        "ckpt": rel_to_root(ckpt_path),
        "ckpt_bytes": ckpt_path.stat().st_size,
        "backbone_config": {
            k: bc.get(k)
            for k in (
                "model_type",
                "transformers_version",
                "image_size",
                "hidden_size",
                "num_hidden_layers",
                "patch_size",
                "query_bias",
                "key_bias",
                "value_bias",
                "proj_bias",
                "depths",
                "hidden_sizes",
            )
            if k in bc
        },
        "backbone_tensors": len(sd),
        "dropped_relsgg_tensors": len(dropped),
        "bias_key_counts": {k: len(v) for k, v in bias_keys.items()},
    }


class CDinoBackbone(BaseBackbone):
    kind = "c_dinov3"

    def __init__(self, cfg: dict):
        set_offline_env()
        self.cfg = cfg
        ckpt_path = resolve_path(cfg["ckpt"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"缺少 C checkpoint {ckpt_path}")
        try:
            from transformers import AutoConfig
            from transformers.models.dinov3_convnext.modeling_dinov3_convnext import DINOv3ConvNextModel
            from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel
        except Exception as exc:  # noqa: BLE001
            raise CBackboneUnavailableError(
                "本环境没有 transformers 的 DINOv3ViT/ConvNext（需要云 .venv-train 的 transformers 5.x，"
                "本地 .venv 为 transformers 4.49）。C 真实加载/前向未在本地验证；"
                "本地冒烟请显式 --mock-backbone（结果会标记 mock），"
                "或上云后先跑 scripts/env/verify_train_env.py --load-models。"
            ) from exc

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd, dropped, bc = extract_c_backbone_state_dict(ckpt)
        expect = cfg.get("expect_model_type")
        if expect and bc.get("model_type") != expect:
            raise RuntimeError(f"C backbone_config.model_type={bc.get('model_type')}，期望 {expect}")
        model_type = bc.get("model_type")
        cls = {"dinov3_vit": DINOv3ViTModel, "dinov3_convnext": DINOv3ConvNextModel}.get(model_type)
        if cls is None:
            raise RuntimeError(f"不支持的 C backbone model_type={model_type}")

        tmp_root = ADTL_ROOT / "temp_work/train-cache/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
            (Path(td) / "config.json").write_text(json.dumps(bc))
            cfg_hf = AutoConfig.from_pretrained(td)
        model = cls(cfg_hf)
        model.eval()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"C backbone 未完全加载: missing={list(missing)[:6]} unexpected={list(unexpected)[:6]}"
            )
        super().__init__(feature_dim=int(cfg["feature_dim"]), image_size=int(cfg.get("image_size", 224)))
        self.model = model
        self.load_info = {
            "ckpt": rel_to_root(ckpt_path),
            "backbone_config_model_type": model_type,
            "backbone_tensors": len(sd),
            "dropped_relsgg_tensors": len(dropped),
            "missing": 0,
            "unexpected": 0,
            "note": "云 .venv-train (transformers 5.x) 忠实加载路径；本地未验证",
        }
        # 找 adapter sites：ViT: model.layer / model.model.layer；ConvNext: model.stages / model.model.stages
        sites: list[nn.Module] = []
        for path in (
            ("layer",),
            ("model", "layer"),
            ("model", "stages"),
            ("stages",),
            ("encoder", "layer"),
            ("encoder", "stages"),
        ):
            obj = model
            ok = True
            for a in path:
                obj = getattr(obj, a, None)
                if obj is None:
                    ok = False
                    break
            if ok and isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
                sites = list(obj)
                break
        self._sites = sites

    def adapter_sites(self) -> list[nn.Module]:
        return list(self._sites)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=x)
        feat = getattr(out, "last_hidden_state", None)
        if feat is None:
            if isinstance(out, (tuple, list)):
                feat = out[0]
            elif isinstance(out, torch.Tensor):
                feat = out
            else:
                raise RuntimeError(f"C backbone 输出缺少 last_hidden_state: {type(out)}")
        return _pool_feature(feat, self.feature_dim, f"c_dinov3:{self.cfg.get('expect_model_type')}")


class MockBackbone(BaseBackbone):
    """极小的随机卷积 backbone，仅用于无 DINOv3 的本地管线冒烟；绝不代表真实 C。"""

    kind = "mock"
    is_mock = True

    def __init__(self, feature_dim: int, image_size: int = 224, width: int = 32):
        super().__init__(feature_dim=feature_dim, image_size=image_size)
        self.feature_extractor = nn.Sequential(nn.Conv2d(3, width, kernel_size=8, stride=8), nn.GELU())
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, int(feature_dim)),
        )
        self.load_info = {"note": "MOCK backbone: random tiny CNN; NOT a real C/DINOv3 model"}

    def adapter_sites(self) -> list[nn.Module]:
        return [self.feature_extractor[0]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.feature_extractor(x))


def load_backbone(backbone_cfg: dict, *, mock: bool = False, feature_dim: int | None = None) -> BaseBackbone:
    """按 nodes.yaml 的 backbone 配置加载本地权重（mock=True 时用随机小熊模型）。"""
    if mock:
        return MockBackbone(
            feature_dim=int(feature_dim if feature_dim is not None else backbone_cfg.get("feature_dim", 384)),
            image_size=int(backbone_cfg.get("image_size", 224)),
        )
    kind = backbone_cfg.get("kind")
    if kind == "timm_cnn":
        return TimmCNNBackbone(backbone_cfg)
    if kind == "hf_auto":
        return HFAutoBackbone(backbone_cfg)
    if kind == "c_dinov3":
        return CDinoBackbone(backbone_cfg)
    raise ValueError(f"未知 backbone kind: {kind!r}")
