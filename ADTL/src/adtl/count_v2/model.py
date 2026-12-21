"""Object-token + program-conditioned count reader (D-v2 Phase 0).

Input:
  - per-object features from a frozen E1 backbone (N objects, feature_dim)
  - normalized derived boxes (N, 4) in [0, 1]^2
  - structured condition_program + op tokens (same tokenizer as CapabilityExpert)

The reader deliberately differs from the old D head:
    old: cat(global_image_feature, pooled_program) -> 11-way classifier
    v2 : object tokens + program tokens -> query token reads both -> 11/2-way
No image-level global feature is used for count/exist here.  Derived boxes are
oracle context in E5; count is therefore defined over the provided object set.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from ..program import ProgramTokenizer

OP_TO_ID = {"count": 0, "exist": 1}
ID_TO_OP = {0: "count", 1: "exist"}


@dataclass
class CountReaderConfig:
    feature_dim: int = 512
    d_model: int = 256
    nhead: int = 4
    object_layers: int = 2
    program_layers: int = 2
    decoder_layers: int = 2
    dropout: float = 0.1
    max_program_len: int = 32
    num_count_classes: int = 11
    num_exist_classes: int = 2
    # D-v3: predict per-object membership and derive count by summing; the
    # classification heads remain for auxiliary/backward compatibility.
    membership_head: bool = False
    # Optional object-level geometry (e.g. derived-box depth/centre/scale).
    # 0 keeps the original boxes-only behavior.
    geom_dim: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CountReaderConfig":
        allowed = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**allowed)


class ProgramTokenEncoder(nn.Module):
    """Same program vocabulary as ProgramEncoder, but exposes token states."""

    def __init__(self, d_model: int, nhead: int, layers: int, dropout: float, max_len: int):
        super().__init__()
        from ..labels import (
            PROGRAM_FUNC_VOCAB_SIZE,
            PROGRAM_PAD_ID,
            PROGRAM_VALUE_VOCAB_SIZE,
        )

        self.pad_id = int(PROGRAM_PAD_ID)
        self.func_emb = nn.Embedding(PROGRAM_FUNC_VOCAB_SIZE, d_model, padding_idx=PROGRAM_PAD_ID)
        self.value_emb = nn.Embedding(PROGRAM_VALUE_VOCAB_SIZE, d_model, padding_idx=PROGRAM_PAD_ID)
        self.pos_emb = nn.Embedding(int(max_len), d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=max(d_model * 2, 64),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.null_token = nn.Parameter(torch.zeros(d_model))

    def forward(self, func_ids: torch.Tensor, value_ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, seq_len = func_ids.shape
        seq_len = min(int(seq_len), int(self.pos_emb.num_embeddings))
        func_ids = func_ids[:, :seq_len]
        value_ids = value_ids[:, :seq_len]
        mask = mask[:, :seq_len].bool()
        pos = torch.arange(seq_len, device=func_ids.device).unsqueeze(0).expand(b, -1)
        tok = self.func_emb(func_ids) + self.value_emb(value_ids) + self.pos_emb(pos)
        empty = ~mask.any(dim=1)
        if bool(empty.any()):
            tok = tok.clone()
            tok[empty, 0] = self.null_token.to(tok.dtype)
            mask = mask.clone()
            mask[empty, 0] = True
        h = self.encoder(tok, src_key_padding_mask=~mask)
        return self.norm(h), mask


class ObjectTokenEncoder(nn.Module):
    """Per-object crop features + box geometry -> object tokens."""

    def __init__(self, feature_dim: int, d_model: int, nhead: int, layers: int, dropout: float, geom_dim: int = 0):
        super().__init__()
        self.geom_dim = int(geom_dim)
        if self.geom_dim > 0:
            self.geom_proj = nn.Sequential(
                nn.Linear(self.geom_dim, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            self.geom_proj = None
        self.feat_proj = nn.Sequential(
            nn.Linear(int(feature_dim), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # normalized box [x1,y1,x2,y2,cx,cy,w,h]
        self.box_proj = nn.Sequential(
            nn.Linear(8, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=max(d_model * 2, 64),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    @staticmethod
    def box_features(boxes: torch.Tensor) -> torch.Tensor:
        """boxes [B,N,4] normalized x1,y1,x2,y2 -> [B,N,8]."""
        x1, y1, x2, y2 = boxes.unbind(-1)
        w = (x2 - x1).clamp(min=1e-4)
        h = (y2 - y1).clamp(min=1e-4)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        return torch.stack([x1, y1, x2, y2, cx, cy, w, h], dim=-1)

    def forward(
        self,
        feats: torch.Tensor,
        boxes: torch.Tensor,
        box_mask: torch.Tensor,
        geom: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # feats [B,N,D], boxes [B,N,4] normalized, optional geom [B,N,G]
        x = self.feat_proj(feats.to(torch.float32))
        geo = self.box_features(boxes.to(torch.float32))
        x = x + self.box_proj(geo)
        if self.geom_proj is not None:
            if geom is None:
                raise ValueError("geom is required when CountReaderConfig.geom_dim > 0")
            x = x + self.geom_proj(geom.to(torch.float32))
        h = self.encoder(x, src_key_padding_mask=~box_mask.bool())
        return self.norm(h)


class CountReader(nn.Module):
    """Query token reads program tokens + object tokens; outputs count/exist logits."""

    def __init__(self, config: CountReaderConfig):
        super().__init__()
        self.config = config
        self.d_model = int(config.d_model)
        self.op_emb = nn.Embedding(2, self.d_model)
        self.tokenizer = ProgramTokenizer(max_len=int(config.max_program_len))
        self.object_encoder = ObjectTokenEncoder(
            feature_dim=config.feature_dim,
            d_model=self.d_model,
            nhead=config.nhead,
            layers=config.object_layers,
            dropout=config.dropout,
            geom_dim=config.geom_dim,
        )
        self.program_encoder = ProgramTokenEncoder(
            d_model=self.d_model,
            nhead=config.nhead,
            layers=config.program_layers,
            dropout=config.dropout,
            max_len=config.max_program_len,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=config.nhead,
            dim_feedforward=max(self.d_model * 2, 64),
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=int(config.decoder_layers))
        self.query_norm = nn.LayerNorm(self.d_model)
        self.head_norm = nn.LayerNorm(self.d_model)
        self.count_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, int(config.num_count_classes)),
        )
        self.exist_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, int(config.num_exist_classes)),
        )
        self.membership_mlp = None
        if config.membership_head:
            self.membership_mlp = nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, 1),
            )

    def forward(
        self,
        feats: torch.Tensor,
        boxes: torch.Tensor,
        box_mask: torch.Tensor,
        program_func: torch.Tensor,
        program_val: torch.Tensor,
        program_mask: torch.Tensor,
        op: torch.Tensor | None = None,
        geom: torch.Tensor | None = None,
    ) -> dict:
        bsz = feats.shape[0]
        if op is None:
            # default count op for diagnostics
            op = torch.zeros(bsz, dtype=torch.long, device=feats.device)
        op = op.to(feats.device).long()
        obj_tokens = self.object_encoder(feats, boxes, box_mask.bool(), geom=geom)
        prog_tokens, prog_mask = self.program_encoder(program_func, program_val, program_mask)
        memory = torch.cat([obj_tokens, prog_tokens], dim=1)
        memory_mask = torch.cat([~box_mask.bool(), ~prog_mask.bool()], dim=1)
        # If every position is masked (should not happen: empty program gets a null token),
        # leave one safe position.
        all_masked = memory_mask.all(dim=1)
        if bool(all_masked.any()):
            memory_mask = memory_mask.clone()
            memory_mask[all_masked, 0] = False
        prog_pool = (prog_tokens * prog_mask.unsqueeze(-1).to(prog_tokens.dtype)).sum(dim=1)
        prog_pool = prog_pool / prog_mask.sum(dim=1, keepdim=True).clamp(min=1).to(prog_pool.dtype)
        q = (self.op_emb(op) + prog_pool).unsqueeze(1)  # [B,1,D]
        q = self.decoder(q, memory, memory_key_padding_mask=memory_mask)
        q = self.query_norm(q).squeeze(1)
        q = self.head_norm(q)
        result = {
            "count_logits": self.count_head(q),
            "exist_logits": self.exist_head(q),
            "query_embedding": q,
            "op": op,
        }
        if self.membership_mlp is not None:
            n_obj = int(obj_tokens.shape[1])
            q_exp = q.unsqueeze(1).expand(-1, n_obj, -1)
            mem_in = torch.cat([obj_tokens, q_exp], dim=-1)
            result["membership_logits"] = self.membership_mlp(mem_in).squeeze(-1)
        return result

    def save(self, path: str) -> None:
        torch.save(
            {
                "schema_version": 1,
                "config": self.config.to_dict(),
                "state_dict": self.state_dict(),
            },
            str(path),
        )

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu") -> "CountReader":
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        model = cls(CountReaderConfig.from_dict(payload["config"]))
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(torch.device(device))
        return model
