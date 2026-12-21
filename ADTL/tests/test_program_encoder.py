""""E1/E2 管线单元测试：结构化 program 词表覆盖 + ProgramEncoder 形状/空 program。"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from adtl.config import ADTL_ROOT, DERIVED_DIR
from adtl.labels import (
    PROGRAM_FUNCTIONS,
    PROGRAM_VALUES,
)
from adtl.program import ProgramEncoder, ProgramTokenizer


def _iter_records(name: str, limit: int = 0):
    p = DERIVED_DIR / name
    with open(p, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            yield json.loads(line)


def test_program_vocab_covers_observed_ops():
    """qa_val_dev + native_count + probe_queries 中出现的 function/value 必须在固定词表内。"""
    funcs = set()
    vals = set()
    for name, limit in (("qa_val_dev.jsonl", 0), ("native_count.jsonl", 0), ("probe_queries_unalabeled.jsonl", 0)):
        for rec in _iter_records(name, limit=limit):
            for op in rec.get("program") or []:
                funcs.add(op.get("function"))
                vals.update(str(v) for v in op.get("value_inputs", []))
    assert funcs <= set(PROGRAM_FUNCTIONS), f"缺 function: {sorted(funcs - set(PROGRAM_FUNCTIONS))}"
    assert vals <= set(PROGRAM_VALUES), f"缺 value: {sorted(vals - set(PROGRAM_VALUES))}"
    # native_count 的 D 程序只用结构化 op；不应出现 question 文本字段依赖
    assert "count" in funcs and "exist" in funcs
    assert {"scene", "filter_size", "filter_material"} <= funcs


def test_tokenizer_and_encoder_shapes_and_empty_programs():
    tok = ProgramTokenizer(max_len=32)
    progs = [
        [{"function": "scene", "inputs": [], "value_inputs": []}, {"function": "count", "inputs": [0], "value_inputs": []}],
        None,
        [{"function": "filter_size", "inputs": [0], "value_inputs": ["small"]}] * 40,  # 超长截断
    ]
    enc = tok.encode(progs)
    assert enc["func_ids"].shape == (3, 32)
    assert enc["mask"].dtype == torch.bool
    assert enc["lengths"].tolist() == [2, 0, 32]
    assert enc["mask"][1].sum().item() == 0

    torch.manual_seed(0)
    model = ProgramEncoder(dim=256, hidden=64, layers=1, heads=4, max_len=32).eval()
    with torch.no_grad():
        out = model(enc["func_ids"], enc["value_ids"], enc["mask"])
    assert out.shape == (3, 256)
    assert torch.isfinite(out).all()
    # 空 program 走 null_program（可学习向量）；与正常 program 输出不同
    assert not torch.allclose(out[1], out[0])
    # 不同 program 应得到不同表示
    assert not torch.allclose(out[0], out[2])


def test_program_encoder_unknown_and_missing_values():
    tok = ProgramTokenizer(max_len=8)
    progs = [
        [{"function": "not_a_real_function", "inputs": [], "value_inputs": []}],
        [{"function": "filter_color", "inputs": [0], "value_inputs": ["magenta"]}],
    ]
    enc = tok.encode(progs)
    assert enc["func_ids"][0, 0].item() == 1  # UNK id
    assert enc["value_ids"][1, 0].item() == 1
    model = ProgramEncoder(dim=64, hidden=32, layers=1, heads=2, max_len=8)
    out = model(enc["func_ids"], enc["value_ids"], enc["mask"])
    assert out.shape == (2, 64) and torch.isfinite(out).all()
