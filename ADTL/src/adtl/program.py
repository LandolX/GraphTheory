"""结构化 CLEVR program 编码器（只用 program 的 function/value_inputs，不用问题文本）。

每个 program 是 op 列表：[{"function": ..., "inputs": [...], "value_inputs": [...]}, ...]。
编码方式：
  token_t = Embed(function_t) + Embed(value_t) + PosEmbed(t)   (value 取 value_inputs[0] 或 PAD)
  -> 轻量 TransformerEncoder（2 层）-> mask 平均池化 -> Linear(hidden, program_dim)
  空 program（非 D 能力的 batch 或缺失）用可学习的 null_program 向量。
该模块是 D 能力 head package 的一部分；参数随 checkpoint 保存/重载。
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .labels import (
    PROGRAM_FUNC_TO_ID,
    PROGRAM_FUNC_VOCAB_SIZE,
    PROGRAM_PAD_ID,
    PROGRAM_UNK_ID,
    PROGRAM_VALUE_TO_ID,
    PROGRAM_VALUE_VOCAB_SIZE,
)


class ProgramTokenizer:
    """确定性 program -> token ids（无参数、可复现）。"""

    def __init__(self, max_len: int = 32):
        self.max_len = int(max_len)

    def encode(self, programs: Sequence[Sequence[dict] | None]) -> dict:
        """programs: B 个 program（None 表示无 program）。

        返回 dict: func_ids [B,L] long, value_ids [B,L] long, mask [B,L] bool, lengths [B] long。
        """
        b = len(programs)
        max_len = self.max_len
        func_ids = torch.full((b, max_len), PROGRAM_PAD_ID, dtype=torch.long)
        value_ids = torch.full((b, max_len), PROGRAM_PAD_ID, dtype=torch.long)
        mask = torch.zeros((b, max_len), dtype=torch.bool)
        lengths = torch.zeros(b, dtype=torch.long)
        for i, prog in enumerate(programs):
            if not prog:
                continue
            ops = list(prog)[:max_len]
            for t, op in enumerate(ops):
                func = op.get("function") if isinstance(op, dict) else None
                func_ids[i, t] = PROGRAM_FUNC_TO_ID.get(func, PROGRAM_UNK_ID)
                vals = op.get("value_inputs", []) if isinstance(op, dict) else []
                if vals:
                    value_ids[i, t] = PROGRAM_VALUE_TO_ID.get(str(vals[0]), PROGRAM_UNK_ID)
                else:
                    value_ids[i, t] = PROGRAM_PAD_ID
                mask[i, t] = True
            lengths[i] = len(ops)
        return {"func_ids": func_ids, "value_ids": value_ids, "mask": mask, "lengths": lengths}


class ProgramEncoder(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        hidden: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.0,
        max_len: int = 32,
    ):
        super().__init__()
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.max_len = int(max_len)
        self.func_emb = nn.Embedding(PROGRAM_FUNC_VOCAB_SIZE, hidden, padding_idx=PROGRAM_PAD_ID)
        self.value_emb = nn.Embedding(PROGRAM_VALUE_VOCAB_SIZE, hidden, padding_idx=PROGRAM_PAD_ID)
        self.pos_emb = nn.Embedding(max_len, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=max(hidden * 2, 64),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim)
        self.null_program = nn.Parameter(torch.zeros(dim))

    def forward(self, func_ids: torch.Tensor, value_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """func_ids/value_ids [B,L] long, mask [B,L] bool -> [B,dim]."""
        device = self.null_program.device
        func_ids = func_ids.to(device)
        value_ids = value_ids.to(device)
        mask = mask.to(device)
        b, seq_len = func_ids.shape
        if seq_len > self.max_len:
            func_ids = func_ids[:, : self.max_len]
            value_ids = value_ids[:, : self.max_len]
            mask = mask[:, : self.max_len]
            seq_len = self.max_len
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, -1)
        tok = self.func_emb(func_ids) + self.value_emb(value_ids) + self.pos_emb(pos)
        empty = ~mask.any(dim=1)
        safe_mask = mask.clone()
        if empty.any():
            safe_mask[empty, 0] = True  # 保证至少一个有效 token，避免 attention 全 -inf
        key_padding_mask = ~safe_mask
        h = self.encoder(tok, src_key_padding_mask=key_padding_mask)
        h = self.norm(h)
        denom = safe_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        pooled = (h * safe_mask.unsqueeze(-1).to(h.dtype)).sum(dim=1) / denom
        out = self.out_proj(pooled)
        if empty.any():
            out = out.clone()
            out[empty] = self.null_program.to(out.dtype)
        return out
