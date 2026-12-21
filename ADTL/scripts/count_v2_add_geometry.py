#!/usr/bin/env python3
"""Attach derived-box geometry (depth, image centre, scale) to count-reader features.

The original reader saw only box corners.  CLEVR spatial conditions depend on
depth/3D arrangement, which is available in the same allowed derived-box oracle
context (not a label or scene-graph attribute added at inference).  This script
adds a small geometry vector per object without recomputing backbone features.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))


def geometry_for(record: dict) -> torch.Tensor:
    objs = record.get("objects") or []
    w, h = (record.get("image_size") or [480, 320])[:2]
    rows = []
    for obj in objs:
        cx, cy = obj["center_px"]
        rows.append([
            float(obj["depth"]) / 20.0,
            float(cx) / float(w),
            float(cy) / float(h),
            float(obj.get("scale", 0.0)) / 0.7,
        ])
    return torch.tensor(rows, dtype=torch.float32).reshape(len(objs), 4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Attach depth/centre/scale geometry to feature cache")
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--derived-boxes", default=str(ADTL_ROOT / "datasets" / "derived" / "clevr_capability" / "derived_boxes.jsonl"))
    args = ap.parse_args(argv)
    payload = torch.load(args.features, map_location="cpu", weights_only=False)
    partition = payload.get("partition")
    records = {}
    with open(args.derived_boxes, "r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if partition and rec.get("partition") != partition:
                continue
            records[f"{rec.get('partition')}:{int(rec['image_index'])}"] = rec
    missing = 0
    for key, entry in payload["images"].items():
        rec = records.get(key)
        if rec is None:
            missing += 1
            continue
        geom = geometry_for(rec)
        if geom.shape[0] != int(entry["feats"].shape[0]):
            raise ValueError(f"object count mismatch at {key}: geom={geom.shape[0]} feats={entry['feats'].shape[0]}")
        entry["geom"] = geom
    if missing:
        raise KeyError(f"missing derived-box records for {missing} images")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out))
    meta = {
        "feature_dim": int(payload["feature_dim"]),
        "partition": partition,
        "images": len(payload["images"]),
        "geom_dim": 4,
        "geom": ["depth/20", "center_x/width", "center_y/height", "scale/0.7"],
        "note": "derived-box oracle context; no labels or raw attributes",
    }
    (out.with_suffix(".manifest.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
