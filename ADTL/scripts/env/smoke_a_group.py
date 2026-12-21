#!/usr/bin/env python3
"""ADTL 本地 A 组（颜色识别，通用骨干初始化）CPU 前向冒烟。

A 组三档是"通用视觉骨干"（不是颜色专家，需要后续在颜色数据上微调）：
  A small  models/agents/A-color/small   timm mobilenetv3_small_100（1000 类）
  A medium models/agents/A-color/medium  timm resnet50（1000 类）
  A large  models/agents/A-color/large   transformers ViTForImageClassification（1000 类）

本脚本只验证"权重能严格加载 + CPU 前向能跑"，**不评估颜色分类准确率**（这些权重是 ImageNet 预训练骨干）。
只读本地权重（local_files_only + HF_HUB_OFFLINE），不下载、不写 home。

用法：ADTL/.venv/bin/python ADTL/scripts/env/smoke_a_group.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[2]
_CACHE = ADTL_ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE / "hf"))
os.environ.setdefault("HF_HUB_CACHE", str(_CACHE / "hf" / "hub"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE / "xdg"))
os.environ.setdefault("TORCH_HOME", str(_CACHE / "torch"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def make_image():
    from PIL import Image

    img = Image.new("RGB", (224, 224), (240, 240, 240))
    px = img.load()
    for y in range(60, 160):
        for x in range(60, 160):
            px[x, y] = (200, 40, 40)
    return img


def main() -> int:
    import numpy as np
    import timm
    import torch
    from safetensors.torch import load_file

    group_dir = ADTL_ROOT / "models/agents/A-color"
    img = make_image()
    arr = np.asarray(img, dtype="float32") / 255.0
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    print("torch:", torch.__version__)

    for tier in ("small", "medium"):
        d = group_dir / tier
        if not (d / "model.safetensors").is_file():
            print(f"A/{tier}: SKIP 缺 model.safetensors")
            return 1
        cfg = json.loads((d / "config.json").read_text())
        t0 = time.time()
        model = timm.create_model(cfg["architecture"], pretrained=False, num_classes=cfg.get("num_classes", 1000))
        sd = load_file(str(d / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        model.eval()
        with torch.no_grad():
            logits = model(x)
        print(
            f"A/{tier}: timm arch={cfg['architecture']} strict_load=OK input={tuple(x.shape)} "
            f"logits={tuple(logits.shape)} top1={int(logits.argmax(-1))} t={time.time()-t0:.1f}s"
        )

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    d = group_dir / "large"
    if not (d / "model.safetensors").is_file():
        print("A/large: SKIP 缺 model.safetensors")
        return 1
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(str(d), local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(str(d), local_files_only=True)
    model.eval()
    inputs = proc(images=img, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    print(
        f"A/large: transformers arch={model.config.architectures} input={tuple(inputs['pixel_values'].shape)} "
        f"logits={tuple(logits.shape)} top1={int(logits.argmax(-1))} t={time.time()-t0:.1f}s"
    )
    print("A-GROUP SMOKE OK (forward only; A 组为通用骨干初始化，未评估颜色准确率)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
