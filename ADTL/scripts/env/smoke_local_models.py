#!/usr/bin/env python3
"""ADTL 本地（CPU）真实模型冒烟：B 组三档形状分类 + Qwen2.5 tokenizer（+ 可选 0.5B 生成）。

只读本地权重（local_files_only=True），不下载、不写 home。
用法：
  ADTL/.venv/bin/python ADTL/scripts/env/smoke_local_models.py
  ADTL/.venv/bin/python ADTL/scripts/env/smoke_local_models.py --generate   # 额外跑 Qwen2.5-0.5B 贪心生成
  ADTL/.venv/bin/python ADTL/scripts/env/smoke_local_models.py --countgd    # 若 CountGD++ 权重已就绪则跑前向
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# 不要把 __pycache__ 写进只读权重目录（CountGD++ 的代码就在 models/agents/D-count/medium 里）
sys.dont_write_bytecode = True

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

# B 组 README 的标签顺序（0..5）；注意 config.json 的 id2label 是 "1".."6" 的错位映射，不能用。
B_LABELS = ["None", "Circle", "Triangle", "Square", "Pentagon", "Hexagon"]


def make_test_image():
    from PIL import Image

    # 白底 + 黑边圆形（合成图，仅验证前向通路；不评估准确率）
    img = Image.new("RGB", (512, 512), color=(245, 245, 245))
    px = img.load()
    cx = cy = 256
    r = 150
    for y in range(512):
        for x in range(512):
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            if r - 8 <= d2 ** 0.5 <= r:
                px[x, y] = (20, 20, 20)
            elif d2 ** 0.5 < r - 8:
                px[x, y] = (200, 60, 40)
    return img


def smoke_b(group_dir: Path, failures: list[str]) -> None:
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    img = make_test_image()
    for tier in ("small", "medium", "large"):
        d = group_dir / tier
        print(f"\n--- B-shape/{tier}: {d}")
        if not (d / "model.safetensors").is_file():
            failures.append(f"B/{tier}")
            print("SKIP 权重不完整（缺 model.safetensors）")
            continue
        t0 = time.time()
        try:
            proc = AutoImageProcessor.from_pretrained(str(d), local_files_only=True)
            model = AutoModelForImageClassification.from_pretrained(str(d), local_files_only=True)
            model.eval()
            inputs = proc(images=img, return_tensors="pt")
            with torch.no_grad():
                logits = model(**inputs).logits
            probs = torch.softmax(logits.float(), dim=-1)
            top1 = int(probs.argmax(dim=-1)[0])
            print(
                f"arch={model.config.architectures} | input={tuple(inputs['pixel_values'].shape)} "
                f"| logits={tuple(logits.shape)} | top1={top1} ({B_LABELS[top1] if top1 < len(B_LABELS) else '?'}) "
                f"| t={time.time()-t0:.1f}s"
            )
            print("OK CPU forward")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"B/{tier}")
            print(f"FAIL {type(exc).__name__}: {exc}")


def smoke_slm(slm_root: Path, failures: list[str], generate: bool, tier: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for name in ("Qwen2.5-1.5B-Instruct", "Qwen2.5-0.5B-Instruct"):
        d = slm_root / name
        print(f"\n--- SLM tokenizer: {d}")
        if not (d / "tokenizer.json").is_file():
            print("SKIP tokenizer.json 不完整")
            if name.endswith(tier):
                failures.append(f"tok/{name}")
            continue
        try:
            tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True)
            msgs = [{"role": "user", "content": "用一句话说明：红色圆形在蓝色方形左边。"}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
            print(
                f"class={type(tok).__name__} | vocab={tok.vocab_size} | input_ids={tuple(enc['input_ids'].shape)} "
                f"| chat_template=yes"
            )
            if generate and name == tier:
                t0 = time.time()
                model = AutoModelForCausalLM.from_pretrained(str(d), local_files_only=True, torch_dtype=torch.float32)
                model.eval()
                with torch.no_grad():
                    out = model.generate(
                        **enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id or tok.pad_token_id
                    )
                text = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                print(f"greedy generate (max_new_tokens=24, fp32 CPU, {time.time()-t0:.1f}s): {text!r}")
                del model
            print("OK")
        except Exception as exc:  # noqa: BLE001
            if name.endswith(tier):
                failures.append(f"slm/{name}")
            print(f"FAIL {type(exc).__name__}: {exc}")


def smoke_countgd(failures: list[str]) -> None:
    """CountGD++ 前向；权重/代码若未就绪则 SKIP。加载方式见 third_party/LOADING.md。"""
    import torch
    from PIL import Image

    repo = ADTL_ROOT / "models/agents/D-count/medium"
    bert = ADTL_ROOT / "models/deps/bert-base-uncased"
    print(f"\n--- CountGD++: {repo}")
    if (
        not (repo / "config.json").is_file()
        or not (repo / "model.safetensors").is_file()
        or not (repo / "util" / "slconfig.py").is_file()
        or not (repo / "models" / "GroundingDINO" / "groundingdino.py").is_file()
    ):
        print("SKIP 权重/代码未就绪（需要 model.safetensors + 完整仓库代码：util/、models/GroundingDINO/ 等）")
        return
    if not (bert / "config.json").is_file():
        print("SKIP BERT 未就绪")
        return
    try:
        # 按 third_party/LOADING.md §4.3 的实测加载片段：
        #   1) sys.path 加入 HF 仓库目录（代码不 pip 安装）
        #   2) cfg["text_encoder_type"] 改成 BERT 本地绝对路径（default_config 硬写 "bert-base-uncased"）
        #   3) count(model, image, text, negative_texts=...) 返回 {"count","boxes","scores"}
        sys.path.insert(0, str(repo))
        from countgdpp import CountGDPlusPlus, count, default_config

        cfg = default_config()
        cfg["text_encoder_type"] = str(bert)
        t0 = time.time()
        model = CountGDPlusPlus.from_pretrained(str(repo), config=cfg)
        model.eval()
        print(f"loaded in {time.time()-t0:.1f}s")
        image = Image.open(repo / "img" / "336.jpg").convert("RGB")
        t0 = time.time()
        res = count(model, image, "strawberry", negative_texts=["blueberry"])
        print(
            f"count={res['count']} | boxes={tuple(res['boxes'].shape)} | scores={tuple(res['scores'].shape)} "
            f"| forward t={time.time()-t0:.1f}s"
        )
        print("CPU forward: OK")
    except Exception as exc:  # noqa: BLE001
        failures.append("countgdpp")
        print(f"FAIL {type(exc).__name__}: {exc}")
        traceback.print_exc()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true", help="额外跑 Qwen2.5-0.5B 贪心生成")
    ap.add_argument("--generate-tier", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--countgd", action="store_true")
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--skip-slm", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    import torch

    print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(), "| threads:", torch.get_num_threads())
    failures: list[str] = []
    if not args.skip_b:
        smoke_b(ADTL_ROOT / "models/agents/B-shape", failures)
    if not args.skip_slm:
        smoke_slm(ADTL_ROOT / "models/slm", failures, args.generate, args.generate_tier)
    if args.countgd:
        smoke_countgd(failures)

    print("\n=== 结论 ===")
    if failures:
        print("FAILURES:", failures)
        return 1
    print("ALL LOCAL MODEL SMOKES PASSED")
    if args.json:
        Path(args.json).write_text(json.dumps({"ok": True, "failures": failures}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
