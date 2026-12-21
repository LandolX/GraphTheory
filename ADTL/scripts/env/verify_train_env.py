#!/usr/bin/env python3
"""ADTL 新 12 节点训练环境（.venv-train）自检 + 模型加载路径探针。

⚠️ 状态（2026-12-17 晚）：本脚本只在 Intel mac 上做过 `py_compile`；本机无法安装 transformers 5.16.1 + torch 2.13
（Intel mac 最高 torch 2.2.2，transformers 5.x 要求 torch>=2.4），因此**没有在 .venv-train 里实跑过**。
上云装完 `bash env/setup_cloud.sh --target train` 后，第一件事运行：

    .venv-train/bin/python scripts/env/verify_train_env.py --load-models
    .venv-train/bin/python scripts/env/verify_train_env.py --load-models --load-slm

它检查：
  1) 训练栈 import 与版本：transformers 5.16.x（必须 >=5.6 以满足 peft 0.22 的版本门）、DINOv3ViT/ConvNext、
     ResNet/ViT 分类模型、Qwen2ForCausalLM、timm/peft/trl/accelerate/datasets/torch-geometric/gymnasium/SB3/tensorboard 等；
     另检查 ijson（2026-12-18 补入 cloud-train，数据校验/verify_datasets.py 用；不参与训练）；
  2) （--load-models）A/B/D 初始化与可复用权重的加载路径：
       - timm ResNet-18 初始化（models/initializers/timm-resnet18.a1_in1k）与 A-medium ResNet-50；
       - transformers 加载 A-large ViT-B/16（models/agents/A-color/large）；
       - transformers 加载 B-medium ResNet-50 / B-large ViT-B（0-ma，6 类头）；
       - C 三个视觉 backbone：从 relsgg 旧 checkpoint 的 `backbone_config` + `model`（去掉 `backbone.model.` 前缀）
         忠实加载进 transformers 的 DINOv3ViTModel / DINOv3ConvNextModel，要求 missing/unexpected 均为 0，
         ViT 的 q_proj.bias / v_proj.bias 保留（config.query_bias/value_bias=True），并做一次 CPU 前向；
       - Qwen2.5 tokenizer（AutoTokenizer；5.x 返回 Qwen2Tokenizer，不再是 Qwen2TokenizerFast）。
  3) （--load-slm）可选：用 transformers 5.16 加载 Qwen2.5-0.5B-Instruct（默认 fp32 CPU/GPU）并贪心生成 8 tokens。

只读本地权重（local_files_only / HF_HUB_OFFLINE），不下载；不写 models/（只用 torch.load 读 .pth，不 import 仓库代码）。
退出码：0 = 全部通过（含 SKIP 的缺失权重）；1 = 有失败。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[2]
_CACHE = ADTL_ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE / "hf"))
os.environ.setdefault("HF_HUB_CACHE", str(_CACHE / "hf" / "hub"))
os.environ.setdefault("MODELSCOPE_CACHE", str(_CACHE / "modelscope"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE / "xdg"))
os.environ.setdefault("TORCH_HOME", str(_CACHE / "torch"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
sys.dont_write_bytecode = True


def check_imports() -> list[str]:
    failures: list[str] = []
    print("=== [1] 训练栈 import / 版本 ===")
    import importlib

    from packaging.version import Version

    mods: dict[str, object] = {}
    names = [
        "torch", "torchvision", "transformers", "numpy", "timm", "accelerate", "datasets",
        "peft", "trl", "torch_geometric", "gymnasium", "stable_baselines3", "pyarrow",
        "pandas", "scipy", "sklearn", "tensorboard", "PIL", "ijson",
    ]
    for name in names:
        try:
            mods[name] = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"import {name}: {type(exc).__name__}: {exc}")
            print(f"FAIL import {name}: {type(exc).__name__}: {exc}")

    def ver(n: str) -> str:
        m = mods.get(n)
        return str(getattr(m, "__version__", "?"))

    torch = mods.get("torch")
    transformers = mods.get("transformers")
    if torch is not None:
        print(f"torch={ver('torch')} | torchvision={ver('torchvision')} | cuda={torch.version.cuda} | available={torch.cuda.is_available()}")
    if transformers is not None:
        print(f"transformers={ver('transformers')} | numpy={ver('numpy')} | timm={ver('timm')}")
        print(f"peft={ver('peft')} | trl={ver('trl')} | accelerate={ver('accelerate')} | datasets={ver('datasets')}")
        print(f"torch_geometric={ver('torch_geometric')} | gymnasium={ver('gymnasium')} | stable_baselines3={ver('stable_baselines3')} | tensorboard={ver('tensorboard')}")
        print(f"pyarrow={ver('pyarrow')} | pandas={ver('pandas')} | scipy={ver('scipy')} | scikit-learn={ver('sklearn')}")
        print(f"ijson={ver('ijson')}（数据校验用；scripts/verify_datasets.py 顶层 import）")
        if Version(transformers.__version__) < Version("5.6"):
            failures.append(f"transformers {transformers.__version__} < 5.6（peft 0.22 的版本门要求 >=5.6）")
        if not transformers.__version__.startswith("5.16."):
            print(f"WARN: transformers 预期 5.16.1（C 的 ViT backbone_config 记录的版本），当前 {transformers.__version__}")
    if torch is not None and not str(torch.__version__).startswith("2.13."):
        print(f"WARN: torch 预期 2.13.x（train 规格），当前 {torch.__version__}")

    try:
        from transformers.models.auto.modeling_auto import AutoModelForCausalLM, AutoModelForImageClassification  # noqa: F401
        from transformers.models.dinov3_convnext.modeling_dinov3_convnext import DINOv3ConvNextModel  # noqa: F401
        from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel  # noqa: F401
        from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM  # noqa: F401
        from transformers.models.resnet.modeling_resnet import ResNetForImageClassification  # noqa: F401
        from transformers.models.vit.modeling_vit import ViTForImageClassification  # noqa: F401

        print("classes: DINOv3ViTModel / DINOv3ConvNextModel / ResNetForImageClassification / ViTForImageClassification / Qwen2ForCausalLM / AutoModel*: OK")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"class imports: {type(exc).__name__}: {exc}")
        print(f"FAIL class imports: {type(exc).__name__}: {exc}")
    try:
        import bitsandbytes

        print(f"bitsandbytes={bitsandbytes.__version__}（QLoRA 可选；GPU 可用性未验证）")
    except Exception as exc:  # noqa: BLE001
        print(f"WARN bitsandbytes import: {type(exc).__name__}: {exc}（仅 24GB 卡 QLoRA 需要；不影响其余栈）")
    return failures


def _run_probe(name: str, fn, failures: list[str]) -> None:
    print(f"\n--- {name}")
    t0 = time.time()
    try:
        fn()
        print(f"OK ({time.time()-t0:.1f}s)")
    except FileNotFoundError as exc:
        print(f"SKIP 文件缺失: {exc}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAIL {type(exc).__name__}: {exc}")
        traceback.print_exc()


def _timm_load(path: Path, expected_num_classes: int):
    import json

    import timm
    import torch
    from safetensors.torch import load_file

    cfg = json.loads((path / "config.json").read_text())
    arch = cfg["architecture"]
    num_classes = int(cfg.get("num_classes", 1000))
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    sd = load_file(str(path / "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"timm arch={arch} num_classes={num_classes} | missing={len(missing)} unexpected={len(unexpected)}")
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
    if num_classes != expected_num_classes:
        print(f"WARN: num_classes={num_classes}，预期 {expected_num_classes}")
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 224, 224))
    print(f"forward (1,3,224,224) -> {tuple(out.shape)}")


def _hf_image_model(path: Path, expected_logits: int):
    from PIL import Image
    from transformers.models.auto.image_processing_auto import AutoImageProcessor
    from transformers.models.auto.modeling_auto import AutoModelForImageClassification

    proc = AutoImageProcessor.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(str(path), local_files_only=True)
    model.eval()
    img = Image.new("RGB", (224, 224), (200, 60, 40))
    inputs = proc(images=img, return_tensors="pt")
    import torch

    with torch.no_grad():
        logits = model(**inputs).logits
    print(f"arch={model.config.architectures} | input={tuple(inputs['pixel_values'].shape)} | logits={tuple(logits.shape)}")
    if int(logits.shape[-1]) != expected_logits:
        print(f"WARN: logits 最后一维 {int(logits.shape[-1])}，预期 {expected_logits}")


def c_backbone_probe(ckpt_path: Path, expect_model_type: str):
    """从 relsgg checkpoint 忠实重建 transformers DINOv3 backbone（仅视觉塔）。"""
    import torch
    from transformers import AutoConfig
    from transformers.models.dinov3_convnext.modeling_dinov3_convnext import DINOv3ConvNextModel
    from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    bc = ck["backbone_config"]
    print(f"backbone_config.model_type={bc.get('model_type')} | transformers_version={bc.get('transformers_version')}")
    if bc.get("model_type") != expect_model_type:
        raise RuntimeError(f"期望 model_type={expect_model_type}，实际 {bc.get('model_type')}")
    with tempfile.TemporaryDirectory(dir=str(_CACHE / "tmp")) as td:
        (Path(td) / "config.json").write_text(json.dumps(bc))
        cfg = AutoConfig.from_pretrained(td)
    cls = {"dinov3_vit": DINOv3ViTModel, "dinov3_convnext": DINOv3ConvNextModel}[cfg.model_type]
    model = cls(cfg)
    model.eval()

    sd = {k[len("backbone.model."):]: v for k, v in ck["model"].items() if k.startswith("backbone.model.")}
    dropped = sorted(k for k in ck["model"] if k.startswith("backbone.") and not k.startswith("backbone.model."))
    print(f"HF backbone tensors={len(sd)} | relsgg-specific dropped={dropped[:6]}{' ...' if len(dropped) > 6 else ''} (总 {len(dropped)})")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"missing={len(missing)} {missing[:4]} | unexpected={len(unexpected)} {unexpected[:4]}")
    if missing or unexpected:
        raise RuntimeError(f"backbone 未完全加载: missing={missing[:6]} unexpected={unexpected[:6]}")

    if cfg.model_type == "dinov3_vit":
        qb = [k for k in sd if k.endswith("attention.q_proj.bias")]
        vb = [k for k in sd if k.endswith("attention.v_proj.bias")]
        kb = [k for k in sd if k.endswith("attention.k_proj.bias")]
        print(f"ViT bias keys: q_proj.bias×{len(qb)} v_proj.bias×{len(vb)} k_proj.bias×{len(kb)} | config query/value/key bias={cfg.query_bias}/{cfg.value_bias}/{cfg.key_bias}")
        if not qb or not vb or kb:
            raise RuntimeError("q/v bias 保留检查失败（应 q=12、v=12、k=0）")

    size = int(cfg.image_size) if not isinstance(cfg.image_size, (list, tuple)) else int(cfg.image_size[0])
    with torch.no_grad():
        out = model(pixel_values=torch.zeros(1, 3, size, size))
    lhs = out.last_hidden_state
    print(f"forward (1,3,{size},{size}) -> last_hidden_state={tuple(lhs.shape)}")


def qwen_probe(slm_dir: Path, load_slm: bool):
    import torch
    from transformers import AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained(str(slm_dir), local_files_only=True)
    msgs = [{"role": "user", "content": "用一句话说明：红色圆形在蓝色方形左边。"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
    print(f"tokenizer class={type(tok).__name__} | vocab={tok.vocab_size} | input_ids={tuple(enc['input_ids'].shape)} | chat_template=yes")
    if type(tok).__name__ == "Qwen2TokenizerFast":
        print("NOTE: 当前不是 transformers 5.16（5.16.1 预期 Qwen2Tokenizer 统一后端，而不是 Qwen2TokenizerFast）")
    if not load_slm:
        print("（未加 --load-slm，跳过 Qwen 权重加载）")
        return
    t0 = time.time()
    model = Qwen2ForCausalLM.from_pretrained(str(slm_dir), local_files_only=True)
    model.eval()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id or tok.pad_token_id)
    text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Qwen load+generate(8 tok, fp32) {time.time()-t0:.1f}s -> {text!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="ADTL 新训练环境自检（未在 .venv-train 实跑；上云第一件事运行）")
    ap.add_argument("--load-models", action="store_true", help="加载路径探针：timm ResNet-18/50、HF ViT/ResNet、C 的 DINOv3 backbone、Qwen tokenizer")
    ap.add_argument("--load-slm", action="store_true", help="额外加载 Qwen2.5-0.5B 并生成 8 tokens（需 --load-models；fp32，CPU/GPU 均可）")
    ap.add_argument("--skip-imports", action="store_true")
    ap.add_argument("--json", default="", help="结果摘要 JSON 路径")
    args = ap.parse_args()

    import torch

    failures: list[str] = []
    if not args.skip_imports:
        failures += check_imports()
        print(f"\nCUDA: available={torch.cuda.is_available()} | device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    if args.load_models:
        print("\n=== [2] 模型加载路径探针（CPU；GPU 上会更慢/更快不同，未实测）===")
        init = ADTL_ROOT / "models/initializers/timm-resnet18.a1_in1k"
        _run_probe("timm ResNet-18 初始化（A/B/D-small 的 imagenet 初始化）",
                   lambda: _timm_load(init, 1000), failures)
        _run_probe("timm ResNet-50（A-medium / D-medium 初始化）",
                   lambda: _timm_load(ADTL_ROOT / "models/agents/A-color/medium", 1000), failures)
        _run_probe("transformers ViT-B/16（A-large / D-large 初始化）",
                   lambda: _hf_image_model(ADTL_ROOT / "models/agents/A-color/large", 1000), failures)
        _run_probe("transformers ResNet-50（B-medium，0-ma 6 类头）",
                   lambda: _hf_image_model(ADTL_ROOT / "models/agents/B-shape/medium", 6), failures)
        _run_probe("transformers ViT-B（B-large，0-ma 6 类头）",
                   lambda: _hf_image_model(ADTL_ROOT / "models/agents/B-shape/large", 6), failures)
        _run_probe("C-small backbone ← ref-C-spatial-medium（vits16plus, dinov3_vit）",
                   lambda: c_backbone_probe(ADTL_ROOT / "models/agents/C-spatial/medium/model.pth", "dinov3_vit"), failures)
        _run_probe("C-medium backbone ← ref-C-spatial-small（convnext-tiny, dinov3_convnext）",
                   lambda: c_backbone_probe(ADTL_ROOT / "models/agents/C-spatial/small/model.pth", "dinov3_convnext"), failures)
        _run_probe("C-large backbone ← ref-C-spatial-large（vitb16, dinov3_vit）",
                   lambda: c_backbone_probe(ADTL_ROOT / "models/agents/C-spatial/large/model.pth", "dinov3_vit"), failures)
        gc.collect()
        _run_probe("Qwen2.5 tokenizer（0.5B）", lambda: qwen_probe(ADTL_ROOT / "models/slm/Qwen2.5-0.5B-Instruct", args.load_slm or False), failures)

    print("\n=== 结论 ===")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        rc = 1
    else:
        print("ALL TRAIN-ENV CHECKS PASSED（注意：本机未实跑；这是云端输出）")
        rc = 0
    if args.json:
        Path(args.json).write_text(json.dumps({"ok": rc == 0, "failures": failures, "load_models": args.load_models, "load_slm": args.load_slm}, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
