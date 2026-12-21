"""Precompute object features for a frozen E1 checkpoint and derived boxes.

This does not train anything.  It reads the existing derived boxes as oracle
context and stores per-object backbone features (float16) for a split.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from ..config import ADTL_ROOT, rel_to_root, resolve_path
from ..data import ImageTransform, transform_from_model_config
from ..e5.oracle import load_derived_records
from ..model import _crop_boxes, load_checkpoint

PARTITIONS = ("native-train", "val-dev", "probe")
PROBE_START = 45000


def _select_records(records: dict, partition: str, limit: int | None) -> list[dict]:
    rows = sorted(records.values(), key=lambda r: int(r["image_index"]))
    if not limit:
        return rows
    limit = int(limit)
    if partition == "probe":
        rows = [r for r in rows if int(r["image_index"]) < PROBE_START + limit]
    else:
        rows = [r for r in rows if int(r["image_index"]) < limit]
    return rows


def extract_partition(
    checkpoint: str | Path,
    partition: str,
    out_dir: str | Path,
    *,
    limit: int | None = None,
    batch_size: int = 8,
    device: str = "cpu",
    derived_boxes: str | Path | None = None,
    max_objects: int = 32,
    feature_dtype: str = "float16",
) -> dict:
    """Extract per-image object features and normalized boxes for one partition."""
    ckpt = Path(checkpoint)
    expert, payload = load_checkpoint(ckpt, device=device)
    expert.eval()
    model_cfg = payload["model_config"]
    transform = transform_from_model_config(model_cfg)
    derived_path = Path(derived_boxes) if derived_boxes else (ADTL_ROOT / "datasets" / "derived" / "clevr_capability" / "derived_boxes.jsonl")
    records = _select_records(load_derived_records(derived_path, partition=partition), partition, limit)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if feature_dtype == "float16" else torch.float32
    images_out: dict[str, dict] = {}
    total = len(records)
    with torch.no_grad():
        for start in range(0, total, int(batch_size)):
            chunk = records[start : start + int(batch_size)]
            n_max = min(max(len(r.get("objects") or []) for r in chunk), int(max_objects))
            bsz = len(chunk)
            img_tensors = []
            boxes = torch.zeros((bsz, max(n_max, 1), 4), dtype=torch.float32)
            box_mask = torch.zeros((bsz, max(n_max, 1)), dtype=torch.bool)
            for bi, rec in enumerate(chunk):
                img_tensors.append(transform.load(rec["image_path"]))
                objs = (rec.get("objects") or [])[:n_max]
                for oi, obj in enumerate(objs):
                    boxes[bi, oi] = torch.tensor(obj["box"], dtype=torch.float32)
                    box_mask[bi, oi] = True
            images = torch.stack(img_tensors, dim=0).to(device)
            boxes = boxes.to(device)
            box_mask = box_mask.to(device)
            d = images.shape[1]
            # Images are 480x320 in CLEVR; use record image_size when present.
            # All images in a chunk share CLEVR dimensions; normalize per-image.
            n_obj = int(boxes.shape[1])
            obj_feats = images.new_zeros((bsz, n_obj, expert.feature_dim), dtype=dtype)
            if bool(box_mask.any()):
                crops, b_idx, n_idx = _crop_boxes(images, boxes, box_mask, expert.image_size)
                feats = expert._run_backbone(crops).to(dtype)
                obj_feats = obj_feats.index_put(
                    (torch.tensor(b_idx, dtype=torch.long, device=obj_feats.device),
                     torch.tensor(n_idx, dtype=torch.long, device=obj_feats.device)),
                    feats,
                )
            for bi, rec in enumerate(chunk):
                objs = (rec.get("objects") or [])[:n_max]
                n = len(objs)
                if n == 0:
                    boxes_norm = torch.zeros((0, 4), dtype=torch.float32)
                else:
                    wh = rec.get("image_size") or [480, 320]
                    w, h = float(wh[0]), float(wh[1])
                    raw = torch.tensor([obj["box"] for obj in objs], dtype=torch.float32)
                    raw[:, [0, 2]] /= w
                    raw[:, [1, 3]] /= h
                    boxes_norm = raw.clamp(0.0, 1.0)
                key = f"{partition}:{int(rec['image_index'])}"
                images_out[key] = {
                    "feats": obj_feats[bi, :n].contiguous().to(dtype),
                    "boxes": boxes_norm.to(torch.float32),
                    "n_objects": int(n),
                    "image_index": int(rec["image_index"]),
                    "image_path": rec.get("image_path"),
                }
            if (start // max(int(batch_size), 1)) % 20 == 0:
                print(f"[features] {partition} {min(start + int(batch_size), total)}/{total}", flush=True)
    payload_out = {
        "schema_version": 1,
        "checkpoint": str(ckpt),
        "feature_dim": int(expert.feature_dim),
        "partition": partition,
        "limit": limit,
        "image_count": len(images_out),
        "feature_dtype": feature_dtype,
        "note": "object features from frozen E1 backbone; boxes are normalized derived boxes (oracle context)",
        "images": images_out,
    }
    out_path = out_dir / f"{partition}.pt"
    torch.save(payload_out, str(out_path))
    meta = {
        "partition": partition,
        "image_count": len(images_out),
        "feature_dim": int(expert.feature_dim),
        "feature_dtype": feature_dtype,
        "out": rel_to_root(out_path),
        "checkpoint": rel_to_root(ckpt),
        "limit": limit,
    }
    (out_dir / f"{partition}.manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extract object features from frozen E1 checkpoint (D-v2 Phase 0)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--partitions", default="native-train,val-dev,probe")
    ap.add_argument("--train-limit", type=int, default=0, help="仅前 N 张 native-train 图（0=全部）")
    ap.add_argument("--val-limit", type=int, default=0, help="仅前 N 张 val-dev 图（0=全部）")
    ap.add_argument("--probe-limit", type=int, default=0, help="仅前 N 张 probe 图（0=全部）")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--derived-boxes", default=None)
    args = ap.parse_args(argv)
    for part in [p.strip() for p in args.partitions.split(",") if p.strip()]:
        limit = {"native-train": args.train_limit, "val-dev": args.val_limit, "probe": args.probe_limit}.get(part, 0)
        meta = extract_partition(
            args.checkpoint, part, args.out_dir, limit=limit or None,
            batch_size=args.batch_size, device=args.device, derived_boxes=args.derived_boxes,
        )
        print(json.dumps(meta, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
