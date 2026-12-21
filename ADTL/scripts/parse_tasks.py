#!/usr/bin/env python3
"""Batch SLM task parsing with a resumable cache and oracle-capability metrics.

This is the non-demo counterpart of ``slm_parse_demo.py``: it parses a QA JSONL
file (question + oracle ``R``) into the v0 JSON contract and reports
JSON-validity / capability exact-match / capability P-R-F1 against the CLEVR
program oracle.  It does not train or fine-tune the SLM and it does not claim
that the parser is accurate; see docs/08 for the known v0 failure modes.

Examples (from ADTL/):
  .venv/bin/python scripts/parse_tasks.py --input datasets/derived/clevr_capability/qa_val_dev.jsonl \
      --model-dir models/slm/Qwen2.5-0.5B-Instruct --limit 8 --batch-size 2 \
      --out results/slm-parse/qwen0.5b-val-dev/parse.jsonl
  # GPU later: add --device cuda --dtype auto --batch-size 16
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from slm_parse_demo import SYSTEM_PROMPT, extract_json, validate  # noqa: E402

CACHE = ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

CAPS = ["color", "shape", "spatial", "count"]


def iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def cap_metrics(records: list[dict]) -> dict:
    """Compute JSON validity and capability set metrics against the oracle R."""
    n = len(records)
    parsed = sum(1 for r in records if r.get("parsed") is not None)
    valid = sum(1 for r in records if r.get("parsed") is not None and not r.get("validation_errors"))
    exact = sum(1 for r in records if r.get("cap_exact") is True)
    tp = collections.Counter()
    fp = collections.Counter()
    fn = collections.Counter()
    for r in records:
        pred = set(r.get("pred_caps") or [])
        gold = set(r.get("R") or [])
        for c in CAPS:
            if c in pred and c in gold:
                tp[c] += 1
            elif c in pred and c not in gold:
                fp[c] += 1
            elif c not in pred and c in gold:
                fn[c] += 1
    per = {}
    for c in CAPS:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
        per[c] = {"precision": round(p, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                  "tp": tp[c], "fp": fp[c], "fn": fn[c]}
    P = sum(tp.values()) / (sum(tp.values()) + sum(fp.values())) if sum(tp.values()) + sum(fp.values()) else 0.0
    R = sum(tp.values()) / (sum(tp.values()) + sum(fn.values())) if sum(tp.values()) + sum(fn.values()) else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return {
        "n": n,
        "json_parse_rate": round(parsed / n, 4) if n else 0.0,
        "contract_valid_rate": round(valid / n, 4) if n else 0.0,
        "capability_exact_match": round(exact / n, 4) if n else 0.0,
        "capability_micro_precision": round(P, 4),
        "capability_micro_recall": round(R, 4),
        "capability_micro_f1": round(F1, 4),
        "per_capability": per,
        "note": "oracle R is the CLEVR program capability set; json_parse_rate = a JSON object was extracted; contract_valid_rate = parsed + v0 schema-valid; capability_exact_match is conservative (requires schema validity)",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="ADTL SLM task parser with resumable cache")
    ap.add_argument("--input", default=str(ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/slm-parse/parse.jsonl"))
    ap.add_argument("--metrics-out", default=None)
    ap.add_argument("--model-dir", default=str(ROOT / "models/slm/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--limit", type=int, default=0, help="parse at most N rows (0 = all)")
    ap.add_argument("--start", type=int, default=0, help="skip the first N rows before limit")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    ap.add_argument("--resume", action="store_true", default=True, help="skip ids already in --out (default on)")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--max-rows", type=int, default=0, help="safety cap when parsing a huge file (0 = unlimited)")
    args = ap.parse_args()

    inp = Path(args.input)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    metrics_out = Path(args.metrics_out) if args.metrics_out else outp.with_name("metrics.json")

    rows = list(iter_jsonl(inp))
    if args.start:
        rows = rows[args.start:]
    if args.limit:
        rows = rows[: args.limit]
    if args.max_rows:
        rows = rows[: args.max_rows]

    done: dict[str, dict] = {}
    if args.resume and outp.exists():
        for r in iter_jsonl(outp):
            done[str(r.get("id"))] = r
    todo = [r for r in rows if str(r.get("id")) not in done]
    print(f"[parse] input={inp} rows={len(rows)} cached={len(done)} todo={len(todo)} model={args.model_dir}", flush=True)
    if todo:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
        if args.dtype == "auto":
            dtype = torch.float16 if device == "cuda" else torch.float32
        else:
            dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True, torch_dtype=dtype).eval().to(device)
        print(f"[parse] loaded model in {time.time()-t0:.1f}s device={device} dtype={dtype}", flush=True)

        with open(outp, "a", encoding="utf-8") as fh:
            for start in range(0, len(todo), args.batch_size):
                chunk = todo[start:start + args.batch_size]
                prompts = []
                for r in chunk:
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"任务：{r.get('question', '')}"},
                    ]
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                t1 = time.time()
                with torch.no_grad():
                    out = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id or tok.pad_token_id,
                    )
                gen = out[:, enc["input_ids"].shape[1]:]
                for i, r in enumerate(chunk):
                    raw = tok.decode(gen[i], skip_special_tokens=True)
                    obj = extract_json(raw)
                    errs = validate(obj) if obj is not None else ["no JSON object found"]
                    pred_caps = obj.get("required_capabilities") if isinstance(obj, dict) else None
                    pred_caps = [c for c in pred_caps if c in CAPS] if isinstance(pred_caps, list) else []
                    gold = [c for c in (r.get("R") or []) if c in CAPS]
                    rec = {
                        "id": r.get("id"),
                        "image_index": r.get("image_index"),
                        "question": r.get("question"),
                        "R": gold,
                        "answer_type": r.get("answer_type"),
                        "raw": raw,
                        "parsed": obj,
                        "json_parsed": obj is not None,
                        "contract_valid": bool(obj is not None and not errs),
                        "validation_errors": errs,
                        "pred_caps": pred_caps,
                        "pred_answer_type": obj.get("answer_type") if isinstance(obj, dict) else None,
                        "cap_exact": set(pred_caps) == set(gold) and bool(obj is not None and not errs),
                        "elapsed_s": round(time.time() - t1, 2),
                    }
                    done[str(rec["id"])] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if (start // max(1, args.batch_size) + 1) % 5 == 0:
                    print(f"[parse] {min(start + args.batch_size, len(todo))}/{len(todo)}", flush=True)

    # Metrics over the requested rows (uses cache where available).
    stats_rows = [done[str(r.get("id"))] for r in rows if str(r.get("id")) in done]
    payload = {
        "model_dir": args.model_dir,
        "input": str(inp),
        "out": str(outp),
        "prompt_file": "configs/slm_task_extraction_prompt.md",
        "note": "SLM v0 parse cache; metrics compare required_capabilities with CLEVR oracle R; not a final model evaluation.",
        "metrics": cap_metrics(stats_rows),
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["metrics"], ensure_ascii=False, indent=2), flush=True)
    print(f"[parse] wrote {outp} and {metrics_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
