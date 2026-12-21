#!/usr/bin/env python3
"""Fuse per-object feature caches from multiple frozen E1 backbones.

Used by the count-reader study: D's object features are weak on colour/shape
conditions, so we test whether giving the count reader object features from
other E1 backbones (A/B/C) improves conditional.count. This is feature-level
fusion only; the reader still receives the condition program and must predict
the count. No target/student distillation and no raw attributes/labels are
added at inference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))


def fuse(payloads: list[dict], out_path: Path, *, limit: int | None = None) -> dict:
    base = payloads[0]
    keys = list(base["images"].keys())
    if limit:
        # native-train keys are ordered by image_index; slice by numeric suffix.
        def _idx(key: str) -> int:
            try:
                return int(key.split(":")[-1])
            except ValueError:
                return 0
        keys = [k for k in keys if _idx(k) < int(limit)]
    for p in payloads:
        missing = [k for k in keys if k not in p["images"]]
        if missing:
            raise KeyError(f"feature store missing {len(missing)} image keys, e.g. {missing[:3]}")
    images = {}
    for k in keys:
        entries = [p["images"][k] for p in payloads]
        n = len(entries[0]["boxes"])
        for e in entries:
            if len(e["boxes"]) != n:
                raise ValueError(f"object-count mismatch at {k}")
        feats = torch.cat([e["feats"].to(torch.float16) for e in entries], dim=1)
        item = {
            "feats": feats,
            "boxes": entries[0]["boxes"].to(torch.float32),
            "n_objects": int(n),
            "image_index": entries[0].get("image_index"),
            "image_path": entries[0].get("image_path"),
        }
        if entries[0].get("geom") is not None:
            item["geom"] = entries[0]["geom"].to(torch.float32)
        images[k] = item
    payload = {
        "schema_version": 1,
        "feature_dim": int(sum(int(p["feature_dim"]) for p in payloads)),
        "partition": base.get("partition", ""),
        "image_count": len(images),
        "feature_dtype": "float16",
        "sources": [str(p.get("checkpoint", "")) for p in payloads],
        "note": "concatenated frozen E1 object features; boxes unchanged; boxes are derived/oracle",
        "images": images,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    meta = {k: v for k, v in payload.items() if k != "images"}
    (out_path.with_suffix(".manifest.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fuse object feature caches (same images, same boxes)")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    payloads = [torch.load(p, map_location="cpu", weights_only=False) for p in args.inputs]
    # Only fuse images present in every store.
    common = set(payloads[0]["images"])
    for p in payloads[1:]:
        common &= set(p["images"])
    payloads = [
        {**p, "images": {k: v for k, v in p["images"].items() if k in common}}
        for p in payloads
    ]
    meta = fuse(payloads, Path(args.out), limit=args.limit or None)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
