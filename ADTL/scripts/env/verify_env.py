#!/usr/bin/env python3
"""ADTL 环境冒烟验证脚本。

用法：
  # 1) 仅 import + 版本/设备信息（很快，不联网）
  ADTL/.venv/bin/python ADTL/scripts/env/verify_env.py

  # 2) 加真实模型实测：Qwen tokenizer + 0-ma 形状模型 CPU 前向
  ADTL/.venv/bin/python ADTL/scripts/env/verify_env.py --models

  # 自定义路径
  ADTL/.venv/bin/python ADTL/scripts/env/verify_env.py --models \
      --shape-model ADTL/models/agents/B-shape/small \
      --slm-dir ADTL/models/slm/Qwen2.5-0.5B-Instruct

脚本只读模型目录（local_files_only=True），不下载权重、不写 home。
退出码：0 = 全部通过；1 = 有 import/实测失败（输出会说明）。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import sys
import traceback
from pathlib import Path

# 沙箱/云端统一：缓存指向 ADTL/.cache（若 env.sh 已 source 则尊重之）
ADTL_ROOT = Path(__file__).resolve().parents[2]
_CACHE = ADTL_ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE / "hf"))
os.environ.setdefault("HF_HUB_CACHE", str(_CACHE / "hf" / "hub"))
os.environ.setdefault("MODELSCOPE_CACHE", str(_CACHE / "modelscope"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE / "xdg"))
os.environ.setdefault("TORCH_HOME", str(_CACHE / "torch"))


def _ver(mod) -> str:
    return getattr(mod, "__version__", "?")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_imports() -> list[str]:
    """返回失败项列表。"""
    failures: list[str] = []
    section("Python / 平台")
    print("python:", sys.version.replace("\n", " "))
    print("executable:", sys.executable)
    print("platform:", platform.platform(), "|", platform.machine())
    print("cpu_count:", os.cpu_count())

    section("核心栈 import（必须全部通过）")
    core = [
        "torch",
        "torchvision",
        "transformers",
        "timm",
        "numpy",
        "safetensors",
        "tokenizers",
        "huggingface_hub",
        "accelerate",
        "datasets",
        "PIL",
        "scipy",
        "yaml",
        "tqdm",
        "pytest",
        "networkx",
        "einops",
        "addict",
        "yapf",
        "termcolor",
        "cv2",
        "pycocotools",
    ]
    for name in core:
        try:
            mod = __import__(name)
            print(f"OK  {name:20s} {_ver(mod)}")
        except Exception as exc:  # noqa: BLE001
            failures.append(name)
            print(f"FAIL {name:20s} {type(exc).__name__}: {exc}")

    section("可选/研究栈 import（失败仅记录）")
    optional = [
        "peft",
        "trl",
        "torch_geometric",
        "gymnasium",
        "stable_baselines3",
        "onnx",
        "onnxruntime",
    ]
    for name in optional:
        try:
            mod = __import__(name)
            print(f"OK  {name:20s} {_ver(mod)}")
        except Exception as exc:  # noqa: BLE001
            print(f"WARN {name:19s} {type(exc).__name__}: {exc}")

    section("torch 运行环境")
    try:
        import torch

        print("torch:", torch.__version__)
        print("torch.version.cuda:", torch.version.cuda)
        print("torch.backends.mps.is_available:", torch.backends.mps.is_available())
        print("torch.cuda.is_available:", torch.cuda.is_available())
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print("selected device:", dev)
        a = torch.randn(4, 4)
        b = torch.randn(4, 4)
        c = (a @ b).sum().item()
        print("matmul smoke:", round(c, 4), "| dtype:", a.dtype, "| threads:", torch.get_num_threads())
        if torch.cuda.is_available():
            print("cuda device 0:", torch.cuda.get_device_name(0))
    except Exception:
        failures.append("torch-runtime")
        traceback.print_exc()

    section("transformers 可用性（避免 5.x 的 'PyTorch was not found'）")
    try:
        import torch
        import transformers
        from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoTokenizer
        from transformers.utils import is_torch_available

        print("transformers:", transformers.__version__)
        print("transformers.utils.is_torch_available():", is_torch_available())
        print("Auto* classes importable:", all(x is not None for x in (AutoImageProcessor, AutoModelForImageClassification, AutoTokenizer)))
        if not is_torch_available():
            failures.append("transformers.is_torch_available")
            print("FAIL transformers 认为 torch 不可用；请检查 torch/transformers 版本组合")
    except Exception:
        failures.append("transformers")
        traceback.print_exc()
    return failures


def check_models(shape_model_dir: Path, slm_dir: Path) -> list[str]:
    failures: list[str] = []
    import torch

    section(f"SLM tokenizer: {slm_dir}")
    if not slm_dir.is_dir():
        failures.append(f"slm-dir missing: {slm_dir}")
        print(f"SKIP 目录不存在：{slm_dir}")
    else:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(slm_dir), local_files_only=True)
            prompt = "请把“红色圆形在蓝色方形左边”拆解为形状/颜色/空间关系三个子任务。"
            enc = tok(prompt, return_tensors="pt", add_special_tokens=True)
            ids = enc["input_ids"]
            print("tokenizer class:", type(tok).__name__)
            print("vocab_size:", tok.vocab_size, "| input_ids shape:", tuple(ids.shape))
            print("decoded:", tok.decode(ids[0], skip_special_tokens=True))
            print("chat_template present:", bool(getattr(tok, "chat_template", None)))
        except Exception:
            failures.append("qwen-tokenizer")
            traceback.print_exc()

    section(f"形状模型 CPU 前向: {shape_model_dir}")
    if not shape_model_dir.is_dir():
        failures.append(f"shape-model-dir missing: {shape_model_dir}")
        print(f"SKIP 目录不存在：{shape_model_dir}")
    else:
        try:
            files = sorted(p.name for p in shape_model_dir.iterdir() if p.is_file())
            print("files:", files)
            cfg_path = shape_model_dir / "config.json"
            cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
            print("config.model_type:", cfg.get("model_type"), "| architectures:", cfg.get("architectures"))

            from PIL import Image

            # 合成确定性输入，避免依赖额外图片文件
            img = Image.new("RGB", (224, 224), color=(120, 40, 30))
            # 画个方块，避免纯色太退化
            for x in range(64, 160):
                for y in range(64, 160):
                    img.putpixel((x, y), (240, 240, 240))

            import torch.nn.functional as F

            model = None
            proc = None
            load_mode = None
            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification

                proc = AutoImageProcessor.from_pretrained(str(shape_model_dir), local_files_only=True)
                model = AutoModelForImageClassification.from_pretrained(str(shape_model_dir), local_files_only=True)
                load_mode = "transformers.AutoModelForImageClassification"
            except Exception as exc:  # fallback: timm 加载（部分 0-ma 权重是 timm 格式）
                print("transformers AutoModel 加载失败，尝试 timm:", type(exc).__name__, str(exc)[:200])
                import timm

                model_type = cfg.get("model_type") or cfg.get("architecture")
                name = cfg.get("model_name") or cfg.get("timm_model_name") or "mit_b0"
                num_classes = cfg.get("num_classes") or cfg.get("label2id") and len(cfg["label2id"]) or 4
                if isinstance(cfg.get("pretrained_cfg"), dict):
                    name = cfg["pretrained_cfg"].get("architecture", name)
                model = timm.create_model(name, pretrained=False, num_classes=int(num_classes))
                sd = torch.load(shape_model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
                missing, unexpected = model.load_state_dict(sd, strict=False)
                print("timm load missing/unexpected:", len(missing), len(unexpected))
                load_mode = f"timm.create_model({name})"

            model.eval()
            print("load mode:", load_mode)
            if proc is not None:
                inputs = proc(images=img, return_tensors="pt")
                pixel_values = inputs["pixel_values"]
            else:
                import numpy as np

                arr = np.asarray(img, dtype="float32") / 255.0
                arr = (arr - np.array([0.485, 0.456, 0.406], dtype="float32")) / np.array([0.229, 0.224, 0.225], dtype="float32")
                pixel_values = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
            print("input shape:", tuple(pixel_values.shape))
            with torch.no_grad():
                out = model(pixel_values=pixel_values) if "timm" not in (load_mode or "") else model(pixel_values)
            logits = out.logits if hasattr(out, "logits") else out
            probs = F.softmax(logits.float(), dim=-1)
            top = probs.argmax(dim=-1).tolist()
            print("logits shape:", tuple(logits.shape))
            print("softmax sum:", round(float(probs.sum().item()), 6), "| top1:", top)
            if cfg.get("id2label"):
                label = cfg["id2label"].get(str(top[0]))
                print("top1 label:", label)
            print("CPU forward: OK")
        except Exception:
            failures.append("shape-forward")
            traceback.print_exc()
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true", help="同时跑 Qwen tokenizer 与 0-ma CPU 前向")
    ap.add_argument("--shape-model", default=str(ADTL_ROOT / "models/agents/B-shape/small"))
    ap.add_argument("--slm-dir", default=str(ADTL_ROOT / "models/slm/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--json", default="", help="把结果摘要写入该 JSON 文件")
    args = ap.parse_args()

    failures = check_imports()
    if args.models:
        failures += check_models(Path(args.shape_model), Path(args.slm_dir))

    section("结论")
    if failures:
        print("FAILURES:", failures)
        rc = 1
    else:
        print("ALL CHECKS PASSED")
        rc = 0
    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {
                    "python": sys.version.split()[0],
                    "platform": platform.platform(),
                    "models_checked": bool(args.models),
                    "failures": failures,
                    "ok": not failures,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return rc


if __name__ == "__main__":
    sys.exit(main())
