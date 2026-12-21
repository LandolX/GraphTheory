#!/usr/bin/env python3
"""ADTL SLM 任务语义提取冒烟（本地 CPU）。

用本地 Qwen2.5-Instruct 按 configs/slm_task_extraction_prompt.md 的 v0 契约解析任务，
输出原始文本 + JSON 解析结果。它在本地只做**冒烟/可运行性验证**，不是 E1 的
准确率评测（没有 oracle 对照，样本也很少）。能力集合/计划的最终口径见 docs/02/04。

用法（在 ADTL/ 下）：
  source scripts/env/env.sh
  .venv/bin/python scripts/slm_parse_demo.py                 # 默认 0.5B，2 条示例任务
  .venv/bin/python scripts/slm_parse_demo.py --model-dir models/slm/Qwen2.5-1.5B-Instruct
  .venv/bin/python scripts/slm_parse_demo.py --task "How many blue spheres are to the left of the red cube?"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_cache = ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(_cache / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DEFAULT_TASKS = [
    "How many green spheres are behind the red cylinder?",
    "What color is the blue sphere to the left of the red cube?",
]

SYSTEM_PROMPT = """你是具身空间理解任务的语义解析器。给定一条关于图像的自然语言任务，你要抽取完成它所需的最小能力集合，并给出顺序执行计划。
可用能力仅限：color（颜色）、shape（形状）、spatial（空间关系）、count（计数/存在性）。
可用算子：filter_color(color)、filter_shape(shape)、relate(relation, reference)、count()、exist()、query_color()、query_shape()、query_spatial()、and()、or()、unique()、scene()。
空间关系用：left_of、right_of、in_front_of、behind、above、below。
只输出合法 JSON 对象，字段为 required_capabilities、steps、answer_type。

示例 1：
任务：How many red cubes are left of the blue sphere?
输出：{"required_capabilities":["color","shape","spatial","count"],"steps":[{"capability":"color","op":"filter_color","args":["red"]},{"capability":"shape","op":"filter_shape","args":["cube"]},{"capability":"spatial","op":"relate","args":["left_of","blue sphere"]},{"capability":"count","op":"count","args":[]}],"answer_type":"count"}

示例 2：
任务：What shape is the red object to the right of the small cube?
输出：{"required_capabilities":["color","spatial","shape"],"steps":[{"capability":"color","op":"filter_color","args":["red"]},{"capability":"spatial","op":"relate","args":["right_of","the small cube"]},{"capability":"shape","op":"query_shape","args":[]}],"answer_type":"shape"}
"""


def extract_json(text: str):
    """Best-effort extraction of the first JSON object from model output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return None


def validate(obj) -> list[str]:
    errs = []
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    caps = obj.get("required_capabilities")
    allowed = {"color", "shape", "spatial", "count"}
    if not isinstance(caps, list) or not caps or any(c not in allowed for c in caps):
        errs.append("required_capabilities missing/invalid")
    if not isinstance(obj.get("steps"), list):
        errs.append("steps missing/not list")
    if obj.get("answer_type") not in {"count", "color", "shape", "spatial", "existence", "other"}:
        errs.append("answer_type invalid")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models/slm/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--task", action="append", default=[])
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--json", default=str(ROOT / "logs/slm_parse_demo.json"))
    args = ap.parse_args()
    tasks = args.task or DEFAULT_TASKS

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=torch.float32
    ).eval()
    load_s = time.time() - t0
    print(f"model={args.model_dir} loaded in {load_s:.1f}s (CPU fp32)", flush=True)

    results = []
    for task in tasks:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"任务：{task}"},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id or tok.pad_token_id,
            )
        raw = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        obj = extract_json(raw)
        errs = validate(obj) if obj is not None else ["no JSON object found"]
        rec = {
            "task": task,
            "raw": raw,
            "parsed": obj,
            "validation_errors": errs,
            "elapsed_s": round(time.time() - t0, 2),
        }
        results.append(rec)
        print("\n=== task:", task)
        print("elapsed:", rec["elapsed_s"], "s | valid:", obj is not None and not errs, "| errors:", errs)
        print("raw:", raw[:600])
        if obj is not None:
            print("caps:", obj.get("required_capabilities"), "| answer_type:", obj.get("answer_type"))

    payload = {
        "model_dir": args.model_dir,
        "load_s": round(load_s, 2),
        "prompt_file": "configs/slm_task_extraction_prompt.md",
        "note": "local smoke only; not an E1 accuracy evaluation",
        "results": results,
    }
    outp = Path(args.json)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
