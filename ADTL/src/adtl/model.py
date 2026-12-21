"""统一 CapabilityExpert：一根 backbone + 四能力独立头 + 256-d embedding + 可切换训练范围。

输出统一 dict（与 docs/10、docs/13 对齐）：
  color_logits   [B,N,8]    对象级颜色
  shape_logits   [B,N,3]    对象级形状
  spatial_logits [B,N,N,4]  有序对 4 个独立二值谓词（sigmoid）；本管线 pair 样本用 [:,0,1,:]
  count_logits   [B,11]     0..10
  exist_logits   [B,2]      no/yes
  embedding      [B,256]    active capability 的 256-d 语义投影
  head_embeddings {color,shape,spatial,count,exist} 各头 256-d 投影（供后续特征 KD）
  n_objects, capability

输入：
  images (B,3,H,W) 归一化完整 CLEVR 图像（模型内部按 box 裁剪并 resize 到 image_size）
  boxes (B,N,4) 原始像素坐标 [x1,y1,x2,y2]；N=0 表示无对象（D 的 count/exist 用全图）
  box_mask (B,N) bool
  program_func/program_val/program_mask：结构化 program token（无 program 时为空 mask）
  capability：决定 embedding 取哪个头的 256-d 投影（'count' 取 count/exist 的均值）

“四头”：color / shape / spatial / count-exist。五个输出头用同一 CapabilityHead 骨架
（proj: Linear->LN->GELU 到 256-d；scorer: Linear(256->hidden)->LN->GELU->Linear->out），
参数完全独立；D 的 count/exist 共享一个结构化 program encoder（query 编码器，不是 backbone）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import BaseBackbone, load_backbone
from .config import build_model_config
from .labels import (
    NUM_COLOR,
    NUM_COUNT,
    NUM_EXIST,
    NUM_SHAPE,
    NUM_SPATIAL,
    PAIR_GEOMETRY_DIM,
)
from .program import ProgramEncoder, ProgramTokenizer


class CapabilityHead(nn.Module):
    """同构能力头骨架；输入投影到 256-d embedding，再由同一个 MLP 打分。"""

    def __init__(self, input_dim: int, out_dim: int, embed_dim: int = 256, hidden_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.input_dim = int(input_dim)
        self.out_dim = int(out_dim)
        self.embed_dim = int(embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
        )
        self.scorer = nn.Sequential(
            nn.Linear(self.embed_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), self.out_dim),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.proj(x)
        return self.scorer(emb), emb


class ConvResidualAdapter(nn.Module):
    """CNN 特征图上的残差瓶颈 adapter（1x1 conv -> GELU -> 1x1 conv；零初始化恒等）。"""

    def __init__(self, channels: int, bottleneck: int = 4):
        super().__init__()
        mid = max(int(channels) // max(int(bottleneck), 1), 4)
        self.net = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(mid, channels, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TokenResidualAdapter(nn.Module):
    """ViT token 上的残差瓶颈 adapter（Linear -> GELU -> Linear；零初始化恒等）。"""

    def __init__(self, channels: int, bottleneck: int = 4):
        super().__init__()
        mid = max(int(channels) // max(int(bottleneck), 1), 4)
        self.net = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def pair_geometry(boxes: torch.Tensor, height: int, width: int, eps: float = 1e-6) -> torch.Tensor:
    """有序对 (reference i, target j) 的几何特征 [B,N,N,16]。

    仅用 derived box 坐标（像素）与图像尺寸；不含任何 GT 属性/深度。
    16 维：[ref cx,cy,w,h, tgt cx,cy,w,h, dx,dy,|dx|,|dy|,dist, area_ratio, ref_aspect, tgt_aspect]
    对角 i==j 置零。
    """
    if boxes.dim() != 3 or boxes.shape[-1] != 4:
        raise ValueError(f"boxes 应为 [B,N,4]，实际 {tuple(boxes.shape)}")
    b, n, _ = boxes.shape
    x1, y1, x2, y2 = boxes.unbind(-1)
    w_px = (x2 - x1).clamp(min=eps)
    h_px = (y2 - y1).clamp(min=eps)
    cx = ((x1 + x2) * 0.5) / float(width)
    cy = ((y1 + y2) * 0.5) / float(height)
    w = w_px / float(width)
    h = h_px / float(height)
    stats = torch.stack([cx, cy, w, h], dim=-1)  # (...,4)
    ref = stats.unsqueeze(2).expand(b, n, n, 4)  # B,N,N,4（reference i）
    tgt = stats.unsqueeze(1).expand(b, n, n, 4)  # B,N,N,4（target j）
    dx = tgt[..., 0] - ref[..., 0]
    dy = tgt[..., 1] - ref[..., 1]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
    area_ref = (ref[..., 2] * ref[..., 3]).clamp(min=eps)
    area_tgt = tgt[..., 2] * tgt[..., 3]
    area_ratio = (area_tgt / area_ref).clamp(max=100.0)
    aspect_ref = (ref[..., 2] / ref[..., 3]).clamp(min=eps, max=100.0)
    aspect_tgt = (tgt[..., 2] / tgt[..., 3]).clamp(min=eps, max=100.0)
    geom = torch.stack(
        [
            ref[..., 0],
            ref[..., 1],
            ref[..., 2],
            ref[..., 3],
            tgt[..., 0],
            tgt[..., 1],
            tgt[..., 2],
            tgt[..., 3],
            dx,
            dy,
            dx.abs(),
            dy.abs(),
            dist,
            area_ratio,
            aspect_ref,
            aspect_tgt,
        ],
        dim=-1,
    )
    if n > 1:
        eye = torch.eye(n, dtype=torch.bool, device=boxes.device).view(1, n, n, 1)
        geom = geom.masked_fill(eye, 0.0)
    return geom


def _crop_boxes(images: torch.Tensor, boxes: torch.Tensor, box_mask: torch.Tensor, size: int) -> torch.Tensor:
    """从归一化整图按 box（像素坐标）裁剪并 resize 成 (size,size) 的列表。

    返回 (crops [M,3,size,size], flat_b_idx, flat_n_idx, flat_ref_idx)；
    只包含 valid 的 box。flat_ref_idx 指向 Batch 内的行号（这里等于 flat_b_idx）。
    """
    b, _, h, w = images.shape
    crops = []
    idxs = []
    for bi in range(b):
        for ni in range(boxes.shape[1]):
            if not bool(box_mask[bi, ni]):
                continue
            x1, y1, x2, y2 = [float(v) for v in boxes[bi, ni].tolist()]
            x1i = int(math.floor(max(0.0, min(x1, w - 1.0))))
            y1i = int(math.floor(max(0.0, min(y1, h - 1.0))))
            x2i = int(math.ceil(min(float(w), max(x1i + 1.0, x2))))
            y2i = int(math.ceil(min(float(h), max(y1i + 1.0, y2))))
            crop = images[bi, :, y1i:y2i, x1i:x2i].unsqueeze(0)
            crop = F.interpolate(crop, size=(size, size), mode="bilinear", align_corners=False)
            crops.append(crop.squeeze(0))
            idxs.append((bi, ni))
    if not crops:
        return images.new_zeros((0, 3, size, size)), None, None
    return torch.stack(crops, dim=0), [i[0] for i in idxs], [i[1] for i in idxs]


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x [B,N,C], mask [B,N] -> [B,C]（无有效元素时返回 0，梯度安全）。"""
    m = mask.to(x.dtype).unsqueeze(-1)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class CapabilityExpert(nn.Module):
    def __init__(self, model_cfg: dict, backbone: BaseBackbone | None = None):
        super().__init__()
        self.model_cfg = model_cfg
        self.node_id = model_cfg.get("node_id")
        self.native_capability = model_cfg["capability"]
        self.feature_dim = int(model_cfg["feature_dim"])
        self.embed_dim = int(model_cfg.get("embed_dim", 256))
        self.head_hidden_dim = int(model_cfg.get("head_hidden_dim", 256))
        self.dropout = float(model_cfg.get("dropout", 0.0))
        self.geometry_dim = int(model_cfg.get("geometry_dim", PAIR_GEOMETRY_DIM))
        self.image_size = int(model_cfg.get("image_size", 224))
        if backbone is None:
            backbone = load_backbone(
                model_cfg["backbone"],
                mock=bool(model_cfg.get("mock_backbone", False)),
                feature_dim=self.feature_dim,
            )
        self.backbone = backbone
        pcfg = model_cfg.get("program", {})
        self.program_tokenizer = ProgramTokenizer(max_len=int(pcfg.get("max_len", 32)))
        self.program_encoder = ProgramEncoder(
            dim=self.embed_dim,
            hidden=int(pcfg.get("hidden", 128)),
            layers=int(pcfg.get("layers", 2)),
            heads=int(pcfg.get("heads", 4)),
            dropout=self.dropout,
            max_len=int(pcfg.get("max_len", 32)),
        )
        self.color_head = CapabilityHead(self.feature_dim, NUM_COLOR, self.embed_dim, self.head_hidden_dim, self.dropout)
        self.shape_head = CapabilityHead(self.feature_dim, NUM_SHAPE, self.embed_dim, self.head_hidden_dim, self.dropout)
        self.spatial_head = CapabilityHead(
            2 * self.feature_dim + self.geometry_dim, NUM_SPATIAL, self.embed_dim, self.head_hidden_dim, self.dropout
        )
        query_dim = self.feature_dim + self.embed_dim
        self.count_head = CapabilityHead(query_dim, NUM_COUNT, self.embed_dim, self.head_hidden_dim, self.dropout)
        self.exist_head = CapabilityHead(query_dim, NUM_EXIST, self.embed_dim, self.head_hidden_dim, self.dropout)

        acfg = model_cfg.get("adapter", {})
        self.adapters = nn.ModuleList()
        self._adapter_hooks: list = []
        self.adapter_sites_info: list[dict] = []
        self._install_adapters(int(acfg.get("sites", 4)), int(acfg.get("bottleneck", 4)))
        self._scope: str | None = None
        self._active_capability: str = self.native_capability
        self._backbone_no_grad = False

    # ----------------------------- adapters -----------------------------
    def _install_adapters(self, sites: int, bottleneck: int) -> None:
        site_modules = list(self.backbone.adapter_sites())
        if sites <= 0 or not site_modules:
            return
        if len(site_modules) > sites:
            site_modules = site_modules[-sites:]
        captured: dict[int, tuple] = {}

        def make_probe(i: int):
            def hook(module, inputs, output):
                t = output[0] if isinstance(output, (tuple, list)) else output
                if isinstance(t, torch.Tensor):
                    captured[i] = tuple(t.shape)

            return hook

        handles = [m.register_forward_hook(make_probe(i)) for i, m in enumerate(site_modules)]
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            with torch.no_grad():
                self.backbone(torch.zeros(1, 3, self.image_size, self.image_size))
        finally:
            for h in handles:
                h.remove()
            self.backbone.train(was_training)

        for i, module in enumerate(site_modules):
            shape = captured.get(i)
            if shape is None:
                continue
            if len(shape) == 4:
                adapter = ConvResidualAdapter(int(shape[1]), bottleneck)
                kind = "conv1x1"
            elif len(shape) == 3:
                adapter = TokenResidualAdapter(int(shape[-1]), bottleneck)
                kind = "token_mlp"
            else:
                continue
            self.adapters.append(adapter)
            self._adapter_hooks.append(module.register_forward_hook(self._make_adapter_hook(adapter)))
            self.adapter_sites_info.append(
                {"site_index": i, "output_shape": list(shape), "kind": kind, "params": int(sum(p.numel() for p in adapter.parameters()))}
            )

    @staticmethod
    def _make_adapter_hook(adapter: nn.Module):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                return (adapter(output[0]),) + output[1:]
            if isinstance(output, list):
                out = list(output)
                out[0] = adapter(out[0])
                return out
            return adapter(output)

        return hook

    # ----------------------------- scopes -----------------------------
    def _capability_modules(self, capability: str) -> list[nn.Module]:
        if capability == "color":
            return [self.color_head]
        if capability == "shape":
            return [self.shape_head]
        if capability == "spatial":
            return [self.spatial_head]
        if capability == "count":
            return [self.count_head, self.exist_head, self.program_encoder]
        raise ValueError(f"未知 capability: {capability!r}")

    def set_train_scope(self, scope: str, capability: str | None = None) -> dict:
        """设置可训练范围：head | adapter | full。

        - head   : 只训练目标能力 head package（color/shape/spatial 为一个头；
                   count 为 count_head + exist_head + program_encoder）；backbone 冻结。
        - adapter: head package + 残差 adapter；backbone 冻结（BN 用 running stats）。
        - full   : head package + adapter + backbone 全参。
        非目标能力头始终冻结（保持“只有本域头有效”的接口语义）。
        """
        scope = str(scope).lower()
        if scope not in ("head", "adapter", "full"):
            raise ValueError(f"train scope 必须是 head|adapter|full，实际 {scope!r}")
        capability = capability or self.native_capability
        for p in self.parameters():
            p.requires_grad_(False)
        for m in self._capability_modules(capability):
            for p in m.parameters():
                p.requires_grad_(True)
        if scope in ("adapter", "full"):
            for a in self.adapters:
                for p in a.parameters():
                    p.requires_grad_(True)
        if scope == "full":
            for p in self.backbone.parameters():
                p.requires_grad_(True)
        self._scope = scope
        self._active_capability = capability
        self._backbone_no_grad = scope == "head"
        summary = self.trainable_summary()
        summary.update({"scope": scope, "capability": capability, "backbone_no_grad": self._backbone_no_grad})
        return summary

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._scope in ("head", "adapter"):
            # 冻结 backbone 时不更新 BN running stats、不启用 dropout
            self.backbone.eval()
        return self

    def trainable_summary(self) -> dict:
        groups = {
            "backbone": self.backbone,
            "adapters": self.adapters,
            "color_head": self.color_head,
            "shape_head": self.shape_head,
            "spatial_head": self.spatial_head,
            "count_head": self.count_head,
            "exist_head": self.exist_head,
            "program_encoder": self.program_encoder,
        }
        breakdown = {}
        total = trainable = 0
        for name, mod in groups.items():
            t = sum(p.numel() for p in mod.parameters())
            tr = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            breakdown[name] = {"params": int(t), "trainable": int(tr)}
            total += t
            trainable += tr
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_fraction": (float(trainable) / total) if total else 0.0,
            "breakdown": breakdown,
        }

    # ----------------------------- forward -----------------------------
    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        if self._backbone_no_grad:
            with torch.no_grad():
                return self.backbone(x)
        return self.backbone(x)

    def forward(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor | None = None,
        box_mask: torch.Tensor | None = None,
        program_func: torch.Tensor | None = None,
        program_val: torch.Tensor | None = None,
        program_mask: torch.Tensor | None = None,
        capability: str | None = None,
    ) -> dict:
        device = images.device
        bsz = images.shape[0]
        height, width = int(images.shape[-2]), int(images.shape[-1])
        if boxes is None:
            boxes = images.new_zeros((bsz, 0, 4))
        if box_mask is None:
            box_mask = torch.ones((bsz, boxes.shape[1]), dtype=torch.bool, device=device)
        boxes = boxes.to(device)
        box_mask = box_mask.to(device).bool()
        n_obj = int(boxes.shape[1])

        # 1) 对象特征（框裁剪 -> backbone）
        obj_feats = images.new_zeros((bsz, n_obj, self.feature_dim))
        if n_obj > 0 and bool(box_mask.any()):
            crops, b_idx, n_idx = _crop_boxes(images, boxes, box_mask, self.image_size)
            feats = self._run_backbone(crops)
            obj_feats = obj_feats.index_put(
                (torch.tensor(b_idx, dtype=torch.long, device=device), torch.tensor(n_idx, dtype=torch.long, device=device)),
                feats,
            )

        # 2) 全局特征：D（N=0）用整图；对象类 batch 用有效对象特征均值（供其它头输出统一 dict）
        if n_obj > 0 and bool(box_mask.any()):
            global_feat = _masked_mean(obj_feats, box_mask)
        else:
            resized = F.interpolate(images, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            global_feat = self._run_backbone(resized)

        # 3) 结构化 program 编码
        if program_func is None:
            program_func = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            program_val = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            program_mask = torch.zeros((bsz, 1), dtype=torch.bool, device=device)
        else:
            program_func = program_func.to(device)
            program_val = program_val.to(device)
            program_mask = program_mask.to(device).bool()
        prog_emb = self.program_encoder(program_func, program_val, program_mask)

        # 4) 各能力头（参数独立；同一 batch 也可拿到全部输出）
        if n_obj > 0:
            color_logits, color_emb = self.color_head(obj_feats)
            shape_logits, shape_emb = self.shape_head(obj_feats)
        else:
            color_logits = images.new_zeros((bsz, 0, NUM_COLOR))
            shape_logits = images.new_zeros((bsz, 0, NUM_SHAPE))
            color_emb = images.new_zeros((bsz, 0, self.embed_dim))
            shape_emb = images.new_zeros((bsz, 0, self.embed_dim))

        if n_obj >= 2:
            geom = pair_geometry(boxes, height, width)  # B,N,N,16
            ref_feats = obj_feats.unsqueeze(2).expand(bsz, n_obj, n_obj, self.feature_dim)
            tgt_feats = obj_feats.unsqueeze(1).expand(bsz, n_obj, n_obj, self.feature_dim)
            pair_in = torch.cat([ref_feats, tgt_feats, geom.to(obj_feats.dtype)], dim=-1)
            spatial_logits, spatial_emb = self.spatial_head(pair_in)
            eye = torch.eye(n_obj, dtype=torch.bool, device=device).view(1, n_obj, n_obj, 1)
            pair_valid = (box_mask.unsqueeze(2) & box_mask.unsqueeze(1) & ~eye.squeeze(-1)).unsqueeze(-1)
            spatial_logits = spatial_logits * pair_valid.to(spatial_logits.dtype)
            spatial_emb = spatial_emb * pair_valid.to(spatial_emb.dtype)
        else:
            spatial_logits = images.new_zeros((bsz, n_obj, n_obj, NUM_SPATIAL))
            spatial_emb = images.new_zeros((bsz, n_obj, n_obj, self.embed_dim))

        query_in = torch.cat([global_feat, prog_emb], dim=-1)
        count_logits, count_emb = self.count_head(query_in)
        exist_logits, exist_emb = self.exist_head(query_in)

        # 5) 每个头的 256-d 语义投影池化
        zero_emb = images.new_zeros((bsz, self.embed_dim))
        if n_obj > 0:
            color_emb_mean = _masked_mean(color_emb, box_mask)
            shape_emb_mean = _masked_mean(shape_emb, box_mask)
        else:
            color_emb_mean = zero_emb
            shape_emb_mean = zero_emb
        if n_obj >= 2:
            m = (box_mask.unsqueeze(2) & box_mask.unsqueeze(1) & ~eye.squeeze(-1)).to(spatial_emb.dtype).unsqueeze(-1)
            spatial_emb_mean = (spatial_emb * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1.0)
        else:
            spatial_emb_mean = zero_emb

        head_embeddings = {
            "color": color_emb_mean,
            "shape": shape_emb_mean,
            "spatial": spatial_emb_mean,
            "count": count_emb,
            "exist": exist_emb,
        }
        cap = capability or self._active_capability or self.native_capability
        if cap == "color":
            embedding = color_emb_mean
        elif cap == "shape":
            embedding = shape_emb_mean
        elif cap == "spatial":
            embedding = spatial_emb_mean
        elif cap == "count":
            embedding = 0.5 * (count_emb + exist_emb)
        else:
            raise ValueError(f"未知 capability: {cap!r}")

        return {
            "color_logits": color_logits,
            "shape_logits": shape_logits,
            "spatial_logits": spatial_logits,
            "count_logits": count_logits,
            "exist_logits": exist_logits,
            "embedding": embedding,
            "head_embeddings": head_embeddings,
            "n_objects": n_obj,
            "capability": cap,
        }


# ----------------------------- build / checkpoint -----------------------------
def build_expert_from_node(node_cfg: dict, *, mock_backbone: bool = False, image_size: int | None = None) -> tuple[CapabilityExpert, dict]:
    model_cfg = build_model_config(node_cfg, mock_backbone=mock_backbone, image_size=image_size)
    model = CapabilityExpert(model_cfg)
    return model, model_cfg


def save_checkpoint(path: str | Path, expert: CapabilityExpert, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "model_config": expert.model_cfg,
        "state_dict": expert.state_dict(),
        "meta": meta,
    }
    torch.save(payload, str(path))
    meta = dict(meta)
    meta["checkpoint"] = str(path)
    path.with_name("meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_checkpoint(path: str | Path, *, device: str = "cpu") -> tuple[CapabilityExpert, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if "model_config" not in payload or "state_dict" not in payload:
        raise RuntimeError(f"checkpoint 格式不符（缺 model_config/state_dict）: {path}")
    expert = CapabilityExpert(payload["model_config"])
    state_dict = payload["state_dict"]
    # Some legacy checkpoints (notably HF ViT-large trained before adapter
    # site discovery covered ``model.layers``) contain no adapter tensors.
    # Adapters are zero-initialised identity maps, so loading such a
    # checkpoint into a model with adapters is exact; accept only this
    # all-or-nothing missing case and keep other missing/unexpected keys fatal.
    ckpt_has_adapters = any(k.startswith("adapters.") for k in state_dict)
    missing, unexpected = expert.load_state_dict(state_dict, strict=False)
    missing_adapters = [k for k in missing if k.startswith("adapters.")]
    missing_other = [k for k in missing if not k.startswith("adapters.")]
    if unexpected or missing_other or (missing_adapters and ckpt_has_adapters):
        raise RuntimeError(f"checkpoint 状态字典不匹配: missing={missing[:4]} unexpected={unexpected[:4]}")
    expert.to(torch.device(device))
    expert.eval()
    return expert, payload
