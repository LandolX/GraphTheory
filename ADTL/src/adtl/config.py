"""路径、节点配置（configs/train/nodes.yaml）读取。

节点初始化映射遵循 configs/model_registry.yaml（不改 registry）：
  A-small/B-small/D-small -> models/initializers/timm-resnet18.a1_in1k (timm resnet18)
  A-medium -> models/agents/A-color/medium (timm resnet50)
  A-large  -> models/agents/A-color/large  (HF ViT-B/16)
  B-medium -> models/agents/B-shape/medium (0-ma HF ResNet-50)
  B-large  -> models/agents/B-shape/large  (0-ma HF ViT-B)
  D-medium/large -> A-medium/large 的权重
  C-small  -> models/agents/C-spatial/medium/model.pth (原 ViT-S/16+，dinov3_vit)
  C-medium -> models/agents/C-spatial/small/model.pth  (原 ConvNeXt-Tiny，dinov3_convnext)
  C-large  -> models/agents/C-spatial/large/model.pth  (ViT-B，dinov3_vit)
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ADTL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NODES_YAML = ADTL_ROOT / "configs/train/nodes.yaml"
DEFAULT_SMOKE_YAML = ADTL_ROOT / "configs/train/smoke_e1e2.yaml"

DERIVED_DIR = ADTL_ROOT / "datasets/derived/clevr_capability"
IMAGES_ROOT = ADTL_ROOT / "datasets/clevr/CLEVR_v1.0/images"
DATA_CACHE_DIR = ADTL_ROOT / "temp_work/train-cache"
DEFAULT_TRAIN_CACHE = DATA_CACHE_DIR / "indices"

# 输出目录（本地冒烟；均在 task-8 写范围内）
CHECKPOINTS_E1 = ADTL_ROOT / "checkpoints/e1-smoke"
RESULTS_E1 = ADTL_ROOT / "results/e1-smoke"
LOGS_ROOT = ADTL_ROOT / "logs"


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(p: str | Path | None) -> Path | None:
    """相对路径按 ADTL 根解析；绝对路径原样返回。"""
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else (ADTL_ROOT / p)


def rel_to_root(p: str | Path) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ADTL_ROOT.resolve()))
    except ValueError:
        return str(p)


def load_nodes_config(path: str | Path | None = None) -> dict:
    return load_yaml(resolve_path(path) or DEFAULT_NODES_YAML)


def list_nodes(path: str | Path | None = None) -> list[str]:
    return list(load_nodes_config(path)["nodes"].keys())


def get_node_config(node_id: str, path: str | Path | None = None) -> dict:
    cfg = load_nodes_config(path)
    if node_id not in cfg["nodes"]:
        raise KeyError(
            f"未知节点 {node_id!r}；可选：{list(cfg['nodes'].keys())}（配置 {path or DEFAULT_NODES_YAML}）"
        )
    node = copy.deepcopy(cfg["nodes"][node_id])
    node["id"] = node_id
    defaults = cfg.get("defaults", {})
    for k, v in defaults.items():
        node.setdefault(k, copy.deepcopy(v))
    node.setdefault("train_defaults", cfg.get("train", {}))
    return node


def build_model_config(node_cfg: dict, *, mock_backbone: bool = False, image_size: int | None = None) -> dict:
    """把节点配置转成可随 checkpoint 保存的 self-contained model config。"""
    from .labels import PAIR_GEOMETRY_DIM, PROGRAM_FUNCTIONS, PROGRAM_VALUES

    bb = copy.deepcopy(node_cfg["backbone"])
    bb["feature_dim"] = int(node_cfg["feature_dim"])
    if mock_backbone:
        bb["mock_backbone"] = True
    if image_size is not None:
        bb["image_size"] = int(image_size)
    bb.setdefault("image_size", 224)
    program = copy.deepcopy(node_cfg.get("program", {}))
    model_cfg = {
        "schema_version": 1,
        "node_id": node_cfg.get("id"),
        "capability": node_cfg["capability"],
        "backbone": bb,
        "feature_dim": int(node_cfg["feature_dim"]),
        "embed_dim": int(node_cfg.get("embed_dim", 256)),
        "head_hidden_dim": int(node_cfg.get("head_hidden_dim", 256)),
        "dropout": float(node_cfg.get("dropout", 0.0)),
        "image_size": int(bb["image_size"]),
        "geometry_dim": int(PAIR_GEOMETRY_DIM),
        "adapter": {
            "sites": int(node_cfg.get("adapter_sites", 4)),
            "bottleneck": int(node_cfg.get("adapter_bottleneck", 4)),
        },
        "program": {
            "max_len": int(program.get("max_len", 32)),
            "dim": int(program.get("dim", 256)),
            "hidden": int(program.get("hidden", 128)),
            "layers": int(program.get("layers", 2)),
            "heads": int(program.get("heads", 4)),
            "functions": list(PROGRAM_FUNCTIONS),
            "values": list(PROGRAM_VALUES),
        },
        "mock_backbone": bool(mock_backbone),
    }
    return model_cfg
