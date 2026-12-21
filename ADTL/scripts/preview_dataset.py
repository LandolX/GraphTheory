#!/usr/bin/env python3
"""Draw derived approximate boxes on CLEVR images and produce preview artifacts.

Everything drawn here is a *derived* box from scene-graph metadata (pixel
center, depth, size, shape) and is explicitly labelled as NOT a GT bbox.
The script also writes preview/box_check.json with programmatic checks
(box bounds, object-center inclusion, selected images).

Run after the official CLEVR images are extracted:
  .venv/bin/python scripts/preview_dataset.py
  .venv/bin/python scripts/preview_dataset.py --manual-note "12 images inspected; ..."
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from prepare_datasets import (
    BOX_GLOBAL_MARGIN,
    FOCAL_PX,
    IMAGE_H,
    IMAGE_W,
    MIN_HALF_PX,
    SHAPE_HALF_FACTOR,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "datasets/derived/clevr_capability"
DEFAULT_IMAGES = PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0/images"

# Number of preview images per partition (12 total).
SELECT = {
    "native-train": 3,
    "support": 1,
    "meta-train": 1,
    "probe": 1,
    "val-dev": 3,
    "val-test": 3,
}
ORDER = ["native-train", "support", "meta-train", "probe", "val-dev", "val-test"]
FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def font(size: int):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_boxes(path: Path) -> dict:
    by_part = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_part[r["partition"]][r["image_index"]] = r
    return by_part


def choose(by_part: dict, seed: int, image_root: Path | None = None, only_available: bool = False) -> list[dict]:
    rng = random.Random(seed)
    selected = []
    for part in ORDER:
        rows = by_part.get(part, {})
        if not rows:
            continue
        n = SELECT[part]
        keys = sorted(rows.keys())
        if only_available and image_root is not None:
            keys = [i for i in keys if (image_root / rows[i]["clevr_split"] / rows[i]["image_filename"]).exists()]
        if not keys:
            continue
        # Prefer a deterministic sample; take the densest scenes so the preview
        # actually stresses box coverage (many/small objects).
        pool = rng.sample(keys, min(len(keys), 256))
        pool.sort(key=lambda i: (-len(rows[i]["objects"]), i))
        chosen = pool[:n]
        if part == "native-train" and 0 in rows and 0 in keys and 0 not in chosen:
            chosen[-1] = 0
        for i in chosen:
            selected.append(rows[i])
    return selected


def draw_cell(row: dict, image_root: Path, scale: int = 2) -> tuple[Image.Image, dict]:
    img_path = image_root / row["clevr_split"] / row["image_filename"]
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        orig_size = im.size
        W, H = im.size[0] * scale, im.size[1] * scale
        im = im.resize((W, H), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (W, H), (18, 18, 18))
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    f = font(max(12, int(15 * scale / 2)))
    for o in row["objects"]:
        x1, y1, x2, y2 = [v * scale for v in o["box"]]
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 255), width=max(2, scale + 1))
        label = f"{o['object_index']}:{o['color']}-{o['shape']}-{o['size']}"
        tw = d.textlength(label, font=f)
        tx = min(max(0, x1), max(0, W - tw - 4))
        ty = y1 - (14 * scale // 2 + 4)
        if ty < 0:
            ty = min(H - (14 * scale // 2 + 4), y1 + 2)
        d.rectangle([tx, ty, tx + tw + 4, ty + 14 * scale // 2 + 3], fill=(0, 0, 0))
        d.text((tx + 2, ty + 1), label, fill=(255, 255, 0), font=f)
    # header bar
    header_h = 30 * scale // 2
    cell = Image.new("RGB", (W, H + header_h), (32, 32, 32))
    cell.paste(canvas, (0, header_h))
    dh = ImageDraw.Draw(cell)
    hf = font(max(11, int(13 * scale / 2)))
    title = f"{row['partition']} | {row['image_filename']} | {len(row['objects'])} objects"
    dh.text((6, 5), title, fill=(235, 235, 235), font=hf)
    return cell, {"orig_size": list(orig_size), "n_objects": len(row["objects"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--preview-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--only-available", action="store_true",
                    help="choose preview images only among files present under --image-root (for early calibration)")
    ap.add_argument("--manual-note", default=None,
                    help="only update preview/box_check.json with a manual visual inspection note")
    ap.add_argument("--confirm-full-extraction", action="store_true",
                    help="only confirm that all 12 preview source images exist under --image-root (full extraction)")
    args = ap.parse_args()
    pdir = args.preview_dir or (args.out / "preview")
    pdir.mkdir(parents=True, exist_ok=True)
    check_path = pdir / "box_check.json"

    def relpath(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(PROJECT_ROOT))
        except Exception:
            return str(p)

    if args.confirm_full_extraction:
        if not check_path.exists():
            print(f"missing {check_path}; generate previews first", file=sys.stderr)
            return 1
        bc = json.loads(check_path.read_text())
        missing = []
        for r in bc.get("images", []):
            p = args.image_root / r["clevr_split"] / r["image_filename"]
            if not p.exists():
                missing.append(str(p))
        if missing:
            print("full extraction does not contain all preview source images:\n  " + "\n  ".join(missing[:10]), file=sys.stderr)
            return 1
        generation_root_rel = bc.get("preview_generation_image_root") or bc.get("image_root")
        gen_root = PROJECT_ROOT / generation_root_rel if generation_root_rel else None
        hash_checked = 0
        hash_mismatch = []
        if gen_root is not None and gen_root.exists():
            for r in bc.get("images", []):
                sp = gen_root / r["clevr_split"] / r["image_filename"]
                fp = args.image_root / r["clevr_split"] / r["image_filename"]
                if sp.exists():
                    hash_checked += 1
                    if sha256_file(sp) != sha256_file(fp):
                        hash_mismatch.append(r["image_filename"])
        if hash_mismatch:
            print(f"source-image sha256 mismatch between preview generation root and full extraction: {hash_mismatch[:10]}", file=sys.stderr)
            return 1
        if bc.get("image_root") and bc.get("image_root") != relpath(args.image_root):
            bc.setdefault("preview_generation_image_root", bc.get("image_root"))
        bc["image_root"] = relpath(args.image_root)
        bc["full_extraction_verified"] = True
        bc["full_image_root"] = relpath(args.image_root)
        bc["full_extraction_checked_at"] = now_iso()
        bc["preview_source_hash_checked"] = hash_checked
        bc["preview_source_hash_match"] = (hash_mismatch == [] and hash_checked == len(bc.get("images", [])))
        check_path.write_text(json.dumps(bc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"confirmed all {len(bc.get('images', []))} preview source images under {relpath(args.image_root)}; hash_checked={hash_checked} match={bc['preview_source_hash_match']}")
        return 0

    if args.manual_note:
        if not check_path.exists():
            print(f"missing {check_path}; generate previews first", file=sys.stderr)
            return 1
        bc = json.loads(check_path.read_text())
        bc["manual_visual_check"] = "performed"
        bc["manual_notes"] = args.manual_note
        bc["manual_checked_at"] = now_iso()
        check_path.write_text(json.dumps(bc, ensure_ascii=False, indent=2), encoding="utf-8")
        # Keep the derivation record consistent with the manual calibration.
        bd_path = args.out / "box_derivation.json"
        if bd_path.exists():
            bd = json.loads(bd_path.read_text())
            bd["calibration"] = "visual check performed; see preview/box_check.json"
            bd["manual_visual_check"] = "performed"
            bd["manual_notes"] = args.manual_note
            bd["manual_checked_at"] = bc["manual_checked_at"]
            bd_path.write_text(json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"updated {check_path} and {bd_path}")
        return 0

    boxes = load_boxes(args.out / "derived_boxes.jsonl")
    selected = choose(boxes, args.seed, args.image_root, args.only_available)
    if len(selected) < 8:
        print(f"not enough selected images ({len(selected)})", file=sys.stderr)
        return 1

    missing = []
    for row in selected:
        p = args.image_root / row["clevr_split"] / row["image_filename"]
        if not p.exists():
            missing.append(str(p))
    if missing:
        print("missing images:\n  " + "\n  ".join(missing[:10]), file=sys.stderr)
        return 1

    cells = []
    info = []
    all_in_bounds = True
    all_centers_in = True
    for row in selected:
        cell, meta = draw_cell(row, args.image_root, args.scale)
        cells.append(cell)
        for o in row["objects"]:
            b = o["box"]
            x1, y1, x2, y2 = b
            if not (0 <= x1 <= x2 <= 480 and 0 <= y1 <= y2 <= 320):
                all_in_bounds = False
            cx, cy = o["center_px"]
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                all_centers_in = False
        # individual preview (same rendering as contact sheet cell)
        outp = pdir / f"boxes_{row['partition']}_{row['image_index']:06d}.png"
        cell.save(outp)
        info.append({
            "partition": row["partition"],
            "clevr_split": row["clevr_split"],
            "image_index": row["image_index"],
            "image_filename": row["image_filename"],
            "n_objects": len(row["objects"]),
            "orig_size": meta["orig_size"],
            "preview_file": str(outp.relative_to(PROJECT_ROOT)),
        })

    # contact sheet 3 columns
    cols = 3
    rows_n = math.ceil(len(cells) / cols)
    cw, ch = cells[0].size
    gap = 10
    banner_h = 96
    footer_h = 34
    sheet = Image.new("RGB", (cols * cw + (cols + 1) * gap, banner_h + rows_n * ch + (rows_n - 1) * gap + footer_h),
                      (24, 24, 24))
    ds = ImageDraw.Draw(sheet)
    bf = font(26)
    sf = font(16)
    ds.text((gap, 14), "DERIVED BOXES (NOT ground-truth bboxes)", fill=(255, 255, 255), font=bf)
    ds.text((gap, 52), "Estimated from CLEVR scene-graph centers/depth/size; formula: half=f*s*h/depth, s=size_scale, h=shape factor, d=depth. Magenta boxes; labels = idx:color-shape-size.",
            fill=(220, 220, 220), font=sf)
    for ci, cell in enumerate(cells):
        r, c = divmod(ci, cols)
        x = gap + c * (cw + gap)
        y = banner_h + r * (ch + gap)
        sheet.paste(cell, (x, y))
    ds.text((gap, banner_h + rows_n * ch + (rows_n - 1) * gap + 10),
            f"{len(cells)} images; all boxes in bounds={all_in_bounds}; all object centers in derived boxes={all_centers_in}; preview scale={args.scale}x",
            fill=(220, 220, 220), font=sf)
    sheet_path = pdir / "derived_boxes_contact_sheet.png"
    sheet.save(sheet_path)

    check = {
        "generated_at": now_iso(),
        "n_images": len(cells),
        "image_size": [IMAGE_W, IMAGE_H],
        "preview_scale": args.scale,
        "box_params": {
            "focal_px": FOCAL_PX,
            "shape_half_factor": SHAPE_HALF_FACTOR,
            "global_margin": BOX_GLOBAL_MARGIN,
            "min_half_px": MIN_HALF_PX,
            "note": "derived approximate boxes; NOT GT bboxes",
        },
        "all_boxes_in_bounds": all_in_bounds,
        "all_centers_in_boxes": all_centers_in,
        "image_root": relpath(args.image_root),
        "full_extraction_verified": False,
        "manual_visual_check": "pending",
        "manual_notes": "",
        "contact_sheet": str(sheet_path.relative_to(PROJECT_ROOT)),
        "images": info,
    }
    check_path.write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {sheet_path} ({sheet.size[0]}x{sheet.size[1]}), {len(info)} individual previews, {check_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
