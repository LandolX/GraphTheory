#!/usr/bin/env python3
"""GPU SLM task parser for the current four-capability set.

Runs a Qwen model on a single QA row (by id) or a literal task string, using
the current capability set color / shape / spatial / exist.  The raw model R
is reported separately from the R actually used by the planner.  If the
model's ``required_capabilities`` omits a capability that appears in its own
``steps``, the runner can reconcile R as the union of step capabilities; the
reconciliation is recorded explicitly (never silent).

This script is intended for the cloud GPU (``--device cuda``).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = ROOT / "configs/slm_task_extraction_prompt_exist.txt"
QA_FILE = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
ALLOWED_CAPS = ("color", "shape", "spatial", "exist")
ALLOWED_ANSWER_TYPES = ("color", "shape", "spatial", "existence", "other")
# Some zero-shot outputs put operator names in the `capability` field.  Repair
# those from the op field when possible; this is deterministic normalization,
# not use of the gold answer.
OP_TO_CAP = {
    "filter_color": "color", "query_color": "color", "same_color": "color", "equal_color": "color",
    "filter_shape": "shape", "query_shape": "shape", "same_shape": "shape", "equal_shape": "shape",
    "relate": "spatial",
    "exist": "exist", "count": "exist",
}


def extract_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None


def validate(obj: Any) -> list[str]:
    errs = []
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    caps = obj.get("required_capabilities")
    if not isinstance(caps, list) or not caps or any(c not in ALLOWED_CAPS for c in caps):
        errs.append("required_capabilities missing/invalid")
    if not isinstance(obj.get("steps"), list):
        errs.append("steps missing/not list")
    else:
        for i, step in enumerate(obj["steps"]):
            if not isinstance(step, dict):
                errs.append(f"step {i} not object")
                continue
            if step.get("capability") not in ALLOWED_CAPS:
                errs.append(f"step {i} capability invalid")
            if not isinstance(step.get("op"), str):
                errs.append(f"step {i} op missing")
    if obj.get("answer_type") not in ALLOWED_ANSWER_TYPES:
        errs.append("answer_type invalid")
    return errs


def step_capabilities(obj: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """Capabilities used by the model's own steps, repairing op-name mistakes."""
    if not isinstance(obj, dict) or not isinstance(obj.get("steps"), list):
        return [], []
    out = []
    repairs = []
    for i, step in enumerate(obj["steps"]):
        if not isinstance(step, dict):
            continue
        cap = step.get("capability")
        if cap in ALLOWED_CAPS:
            chosen = str(cap)
        else:
            mapped = OP_TO_CAP.get(str(step.get("op")))
            if mapped not in ALLOWED_CAPS:
                continue
            chosen = mapped
            repairs.append({"step": i, "raw_capability": cap, "op": step.get("op"), "mapped_to": chosen})
        if chosen not in out:
            out.append(chosen)
    return out, repairs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Current-capability SLM parser (GPU)")
    ap.add_argument("--qa", default=str(QA_FILE))
    ap.add_argument("--task-id", default="val:4563")
    ap.add_argument("--task", default=None, help="literal question; overrides --task-id")
    ap.add_argument("--model-dir", default=str(ROOT / "models/slm/Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--prompt-file", default=str(DEFAULT_PROMPT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--out", default="results/slm-parse/current-val4563.json")
    args = ap.parse_args(argv)

    rec: dict[str, Any] = {}
    if args.task is not None:
        rec = {"id": args.task_id, "question": args.task, "R": None, "answer": None}
    else:
        with Path(args.qa).open() as f:
            for line in f:
                row = json.loads(line)
                if str(row.get("id")) == args.task_id:
                    rec = row
                    break
        if not rec:
            raise SystemExit(f"task {args.task_id!r} not found in {args.qa}")

    prompt = Path(args.prompt_file).read_text(encoding="utf-8")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        dtype = torch.float16 if device == "cuda" else torch.float32
    else:
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=dtype
    ).eval().to(device)
    print(f"[slm] loaded {args.model_dir} on {device} ({dtype}) in {time.time()-t0:.1f}s", flush=True)

    msgs = [{"role": "system", "content": prompt}, {"role": "user", "content": f"任务：{rec['question']}"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id or tok.pad_token_id,
        )
    raw = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
    obj = extract_json(raw)
    errs = validate(obj) if obj is not None else ["no JSON object found"]
    raw_caps = [c for c in (obj.get("required_capabilities") or []) if c in ALLOWED_CAPS] if isinstance(obj, dict) else []
    step_caps, repairs = step_capabilities(obj)
    union = [c for c in ALLOWED_CAPS if c in set(raw_caps) | set(step_caps)]
    # Conservative provenance: use the union of the model's own declared R and
    # its own step capabilities; report whether this needed reconciliation.
    r_used = union if union else raw_caps
    r_source = "slm_steps_union" if set(r_used) != set(raw_caps) else "slm_required"

    payload = {
        "task_id": rec.get("id"),
        "question": rec.get("question"),
        "gold_R": rec.get("R"),
        "gold_answer": rec.get("answer"),
        "model_dir": args.model_dir,
        "prompt_file": str(args.prompt_file),
        "device": device,
        "dtype": str(dtype),
        "raw": raw,
        "parsed": obj,
        "validation_errors": errs,
        "contract_valid": bool(obj is not None and not errs),
        "raw_required_capabilities": raw_caps,
        "step_capabilities": step_caps,
        "step_repairs": repairs,
        "required_capabilities": r_used,
        "r_source": r_source,
        "r_reconciled": bool(set(r_used) != set(raw_caps)),
        "answer_type": obj.get("answer_type") if isinstance(obj, dict) else None,
        "R_exact_match": bool(rec.get("R") is not None and set(r_used) == set(rec.get("R") or [])),
        "elapsed_s": round(time.time() - t1, 2),
    }
    outp = Path(args.out)
    if not outp.is_absolute():
        outp = ROOT / outp
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in (
        "task_id", "raw_required_capabilities", "step_capabilities", "required_capabilities",
        "r_source", "r_reconciled", "R_exact_match", "contract_valid", "answer_type"
    )}, ensure_ascii=False, indent=2))
    print(f"[slm] wrote {outp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
