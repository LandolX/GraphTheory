#!/usr/bin/env python3
"""Build ADTL's CLEVR-derived capability dataset from official CLEVR v1.0 metadata.

This script is intentionally limited to the data layer: it never trains models
and never edits model registries.  It consumes the official no-image metadata
(`questions/`, `scenes/`) and, for the final manifest, the extracted official
images.  All boxes it emits are *derived approximate boxes* derived from scene
graph object centers, depths and sizes; they are NOT official/GT bounding boxes.

Outputs (default: datasets/derived/clevr_capability/):
  splits.json
  qa_train.jsonl, qa_val.jsonl
  qa_native_train.jsonl, qa_support.jsonl, qa_meta_train.jsonl,
  qa_val_dev.jsonl, qa_val_test.jsonl
  probe_images.jsonl, probe_queries_unalabeled.jsonl
  native_color.jsonl, native_shape.jsonl, native_spatial.jsonl, native_count.jsonl
  derived_boxes.jsonl
  stats.json, box_derivation.json

Run:
  .venv/bin/python scripts/prepare_datasets.py --no-manifest
  # after CLEVR image extraction and preview:
  .venv/bin/python scripts/prepare_datasets.py --skip-data --write-manifest
  .venv/bin/python scripts/prepare_datasets.py --skip-data --write-report

Design:
- R(t) mapping is the one confirmed in docs/10:
    color={filter_color,query_color,same_color,equal_color}
    shape={filter_shape,query_shape,same_shape,equal_shape}
    spatial={relate}
    count={count,exist}
  Answers that are size/material words (small/large/rubber/metal) are dropped.
  Size/material remain non-target attributes usable as oracle context.
- Spatial labels are 4 independent binary predicates per ordered object pair
  (reference i, target j): target j is left/right/front/behind reference i.
  Every ordered pair has exactly 2 true bits in CLEVR v1.0 (verified).
- Native labels are emitted for all CLEVR train/val images with a
  `partition` field; training scripts must filter to `native-train` for
  self-training, `support` for K-shot, and use val-* only for evaluation.
  Probe images carry labels in QA (they are official CLEVR questions), but
  the protocol treats the probe pool as unlabelled; use probe_images.jsonl /
  probe_queries_unalabeled.jsonl for distillation.
- D augmentation uses only global/size/material conditions, never
  color/shape/spatial, and only for native-train images (2 queries/image).
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import random
import sys
import time
from pathlib import Path

try:
    import ijson
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "ijson is required. Use the project environment: .venv/bin/python scripts/prepare_datasets.py"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_META = PROJECT_ROOT / "datasets/clevr_no_images/CLEVR_v1.0"
DEFAULT_IMAGES = PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0/images"
DEFAULT_OUT = PROJECT_ROOT / "datasets/derived/clevr_capability"
DEFAULT_MANIFEST = PROJECT_ROOT / "manifests/datasets/dataset_manifest.json"
DEFAULT_REPORT = PROJECT_ROOT / "docs/11_数据集准备与确认.md"
DEFAULT_CONFIRMATION = PROJECT_ROOT / "manifests/datasets/user_confirmation.json"

# ---------------------------------------------------------------------------
# Confirmed schema / split policy (docs/10)
# ---------------------------------------------------------------------------
CAP_ORDER = ["color", "shape", "spatial", "count"]
CAP_MODULES = {
    "color": {"filter_color", "query_color", "same_color", "equal_color"},
    "shape": {"filter_shape", "query_shape", "same_shape", "equal_shape"},
    "spatial": {"relate"},
    "count": {"count", "exist"},
}
BAD_ANSWERS = {"small", "large", "rubber", "metal"}
COLOR_ORDER = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
SHAPE_ORDER = ["cube", "sphere", "cylinder"]
RELATION_ORDER = ["left", "right", "front", "behind"]
COUNT_RANGE = list(range(11))
EXISTENCE_ORDER = ["no", "yes"]
ALLOWED_ANSWERS = set(COLOR_ORDER) | set(SHAPE_ORDER) | {str(i) for i in COUNT_RANGE} | set(EXISTENCE_ORDER)

# name, CLEVR split, [start, end) on image_index
SPLIT_POLICY = [
    ("native-train", "train", 0, 40000),
    ("support", "train", 40000, 45000),
    ("probe", "train", 45000, 46024),
    ("meta-train", "train", 46024, 70000),
    ("val-dev", "val", 0, 5000),
    ("val-test", "val", 5000, 15000),
]
SPLIT_BY_SPLIT = {
    "train": [("native-train", 0, 40000), ("support", 40000, 45000), ("probe", 45000, 46024), ("meta-train", 46024, 70000)],
    "val": [("val-dev", 0, 5000), ("val-test", 5000, 15000)],
}
VAL_SPLIT_NAMES = {"val-dev", "val-test"}

# Deterministic K-shot support protocol (added for GPU readiness; support split only).
KSHOT_K_VALUES = [1, 2, 4, 8, 16]
KSHOT_SEEDS = [0, 1, 2, 3, 4]
KSHOT_KMAX = 16
SPATIAL_PATTERNS = [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)]  # right+behind, right+front, left+behind, left+front
SPATIAL_CLASSES = ["+".join(r for r, b in zip(RELATION_ORDER, p) if b) for p in SPATIAL_PATTERNS]
COUNT_EXIST_CLASSES = [f"count:{i}" for i in COUNT_RANGE] + [f"exist:{a}" for a in EXISTENCE_ORDER]

# Derived-box parameters.  These are deliberately conservative and are
# visually checked with scripts/preview_dataset.py.  The focal length follows
# the official CLEVR base_scene camera assumption (Blender 2.77 default lens
# 35 mm / sensor 32 mm, image 480x320 -> 480*35/32 = 525 px).  It is not parsed
# from the .blend by this script; the visual check is the calibration step.
IMAGE_W = 480
IMAGE_H = 320
FOCAL_PX = 525.0
PRINCIPAL_POINT = [IMAGE_W / 2.0, IMAGE_H / 2.0]
# size factor by shape, then a global safety margin for rotation/perspective.
SHAPE_HALF_FACTOR = {"cube": 1.30, "sphere": 1.05, "cylinder": 1.12}
BOX_GLOBAL_MARGIN = 1.10
MIN_HALF_PX = 3.0
SIZE_SCALE = {"small": 0.35, "large": 0.70}


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def partition_of(split: str, image_index: int) -> str:
    for name, lo, hi in SPLIT_BY_SPLIT[split]:
        if lo <= image_index < hi:
            return name
    raise ValueError(f"image_index {image_index} outside CLEVR {split} image range")


def image_relpath(split: str, filename: str) -> str:
    return f"datasets/clevr/CLEVR_v1.0/images/{split}/{filename}"


def answer_type(answer: str) -> str:
    if answer in COLOR_ORDER:
        return "color"
    if answer in SHAPE_ORDER:
        return "shape"
    if answer in EXISTENCE_ORDER:
        return "boolean"
    if answer.isdigit():
        return "number"
    return "other"


def answer_id(answer: str) -> int:
    if answer in COLOR_ORDER:
        return COLOR_ORDER.index(answer)
    if answer in SHAPE_ORDER:
        return SHAPE_ORDER.index(answer)
    if answer in EXISTENCE_ORDER:
        return EXISTENCE_ORDER.index(answer)
    if answer.isdigit():
        return int(answer)
    return -1


def count_exist_type(program: list[dict], answer: str) -> str | None:
    """Return 'count' or 'exist' for a D-domain R(t)={count} question, else None.

    R(t)={count} also contains count COMPARISON questions (e.g. "Are there more
    X than Y?", answer yes/no, program uses count/greater_than but no exist).
    They are valid QA items for the E5 program executor, but they are neither a
    count 0-10 label nor an existence label and must not enter native_count /
    count-exist K-shot classes.
    """
    funcs = {step["function"] for step in program}
    if "exist" in funcs and answer in EXISTENCE_ORDER:
        return "exist"
    if "count" in funcs and answer.isdigit():
        return "count"
    return None


def capabilities_of(program: list[dict]) -> list[str]:
    funcs = {step["function"] for step in program}
    return [c for c in CAP_ORDER if funcs & CAP_MODULES[c]]


def r_key(caps: list[str] | tuple[str, ...]) -> str:
    return "+".join(caps) if caps else "none"


def derive_box(obj: dict) -> list[float]:
    px, py, depth = (float(obj["pixel_coords"][0]), float(obj["pixel_coords"][1]), float(obj["pixel_coords"][2]))
    scale = SIZE_SCALE[obj["size"]]
    factor = SHAPE_HALF_FACTOR[obj["shape"]] * BOX_GLOBAL_MARGIN
    half = FOCAL_PX * scale * factor / depth
    half = max(half, MIN_HALF_PX)
    x1 = max(0.0, px - half)
    x2 = min(float(IMAGE_W), px + half)
    y1 = max(0.0, py - half)
    y2 = min(float(IMAGE_H), py + half)
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def object_label_row(scene: dict, split: str, partition: str, idx: int, obj: dict, box: list[float]) -> dict:
    return {
        "image_index": scene["image_index"],
        "image_filename": scene["image_filename"],
        "clevr_split": split,
        "partition": partition,
        "object_index": idx,
        "box": box,
        "size": obj["size"],
        "material": obj["material"],
    }


def spatial_label_row(scene: dict, split: str, partition: str, i: int, j: int, rel: dict, boxes: list[list[float]]) -> dict:
    bits = [1 if j in rel[r][i] else 0 for r in RELATION_ORDER]
    # CLEVR v1.0 guarantees exactly one left/right and one front/behind bit.
    assert sum(bits) == 2, (scene["image_index"], i, j, bits)
    return {
        "image_index": scene["image_index"],
        "image_filename": scene["image_filename"],
        "clevr_split": split,
        "partition": partition,
        "reference_index": i,
        "target_index": j,
        "reference_box": boxes[i],
        "target_box": boxes[j],
        "labels": bits,
    }


def d_question(op: str, filters: dict[str, str]) -> str:
    if op == "exist":
        parts = [filters.get("size"), filters.get("material"), "objects"]
        words = " ".join(x for x in parts if x)
        return f"Are there any {words}?"
    parts = [filters.get("size"), filters.get("material"), "objects"]
    words = " ".join(x for x in parts if x)
    return f"How many {words} are there?"


def d_program(op: str, filters: dict[str, str]) -> list[dict]:
    prog = [{"function": "scene", "inputs": [], "value_inputs": []}]
    last = 0
    if "size" in filters:
        prog.append({"function": "filter_size", "inputs": [last], "value_inputs": [filters["size"]]})
        last = len(prog) - 1
    if "material" in filters:
        prog.append({"function": "filter_material", "inputs": [last], "value_inputs": [filters["material"]]})
        last = len(prog) - 1
    prog.append({"function": op, "inputs": [last], "value_inputs": []})
    return prog


def count_from_filters(objects: list[dict], filters: dict[str, str]) -> int:
    n = 0
    for o in objects:
        if all(o[k] == v for k, v in filters.items()):
            n += 1
    return n


def write_jsonl_line(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_pool_class(row: dict) -> str:
    if row.get("answer_type") == "count":
        return f"count:{row.get('answer')}"
    return f"exist:{row.get('answer')}"


def spatial_class(labels: list[int]) -> str:
    return "+".join(r for r, b in zip(RELATION_ORDER, labels) if b)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_stats(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "files": 0, "bytes": 0}
    files = [p for p in path.rglob("*") if p.is_file()]
    return {"exists": True, "files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def parse_sha_file(path: Path) -> str | None:
    if not path.exists():
        return None
    text = path.read_text().strip().split()
    return text[0] if text else None


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------
def build(args: argparse.Namespace) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = args.metadata_root
    t0 = time.time()
    print(f"[prepare] metadata={meta}\n[prepare] out={out}", flush=True)

    label_space = {
        "colors": COLOR_ORDER,
        "shapes": SHAPE_ORDER,
        "spatial_order": RELATION_ORDER,
        "count_range": COUNT_RANGE,
        "existence": EXISTENCE_ORDER,
    }
    stats: dict = {
        "schema_version": 1,
        "generated_at": now_iso(),
        "source": {
            "dataset": "CLEVR v1.0",
            "license": "CC BY 4.0",
            "metadata_root": str(meta.relative_to(PROJECT_ROOT)) if str(meta).startswith(str(PROJECT_ROOT)) else str(meta),
            "images_root": "datasets/clevr/CLEVR_v1.0/images",
            "metadata_url": "https://cs.stanford.edu/people/jcjohns/clevr/",
        },
        "label_space": label_space,
        "split_policy": [
            {"name": n, "clevr_split": s, "start": lo, "end": hi, "n_images": hi - lo}
            for n, s, lo, hi in SPLIT_POLICY
        ],
        "count_augmentation": {
            "seed": args.seed,
            "per_image_count": 2,
            "scope": "native-train only",
            "queries_per_image": "one count + one existence query",
            "conditions": "global/size/material only (no color/shape/spatial)",
        },
        "notes": [
            "All boxes are derived approximate boxes from scene-graph centers, depth and size; they are NOT GT bboxes.",
            "Spatial labels are 4 independent binary predicates per ordered pair (reference i, target j); each pair has exactly 2 true bits.",
            "It is a protocol rule (not enforced by file encryption) that probe images are used as unlabelled distillation inputs; use probe_images.jsonl / probe_queries_unalabeled.jsonl for that purpose.",
        ],
        "qa_filter": {},
        "splits": {},
        "native_labels": {"color": {}, "shape": {}, "spatial": {}},
        "native_count": {},
        "boxes": {},
        "probe": {},
    }

    # accumulators
    q_filter = {"train": collections.Counter(), "val": collections.Counter()}
    split_stats = {n: {
        "clevr_split": s, "start": lo, "end": hi,
        "n_images": 0, "n_objects": 0, "n_ordered_pairs": 0,
        "n_questions": 0, "R_counts": collections.Counter(),
        "answer_counts": collections.Counter(), "answer_type_counts": collections.Counter(),
        "probe_queries": 0,
    } for n, s, lo, hi in SPLIT_POLICY}
    image_lists = {n: [] for n, _, _, _ in SPLIT_POLICY}
    label_counts = {
        "color": collections.Counter(), "shape": collections.Counter(),
        "spatial_true": collections.Counter(), "spatial_partition_rows": collections.Counter(),
        "color_partition": collections.Counter(), "shape_partition": collections.Counter(),
    }
    objects_by_partition = collections.Counter()
    box_stats = {"total_objects": 0, "in_bounds": 0, "center_in_box": 0, "clipped": 0}
    count_existing = collections.Counter()
    count_existing_part = collections.Counter()
    count_comparison_by_part = collections.Counter()
    count_comparison_by_split = collections.Counter()
    count_aug = collections.Counter()
    count_aug_part = collections.Counter()
    count_aug_filter = collections.Counter()
    count_aug_op = collections.Counter()

    # open label/box files
    f_color = open(out / "native_color.jsonl", "w", encoding="utf-8")
    f_shape = open(out / "native_shape.jsonl", "w", encoding="utf-8")
    f_spatial = open(out / "native_spatial.jsonl", "w", encoding="utf-8")
    f_boxes = open(out / "derived_boxes.jsonl", "w", encoding="utf-8")
    f_probe = open(out / "probe_images.jsonl", "w", encoding="utf-8")
    f_probe_q = open(out / "probe_queries_unalabeled.jsonl", "w", encoding="utf-8")

    # ------------------------------------------------------------------
    # 1) Questions -> QA + native count existing rows
    # ------------------------------------------------------------------
    qa_handles: dict[str, object] = {}
    def qa_handle(name: str):
        if name not in qa_handles:
            qa_handles[name] = open(out / f"{name}.jsonl", "w", encoding="utf-8")
        return qa_handles[name]

    count_handle = open(out / "native_count.jsonl", "w", encoding="utf-8")
    for split in ("train", "val"):
        qpath = meta / "questions" / f"CLEVR_{split}_questions.json"
        print(f"[prepare] reading questions {split} ...", flush=True)
        with open(qpath, "rb") as f:
            for q in ijson.items(f, "questions.item"):
                q_filter[split]["original"] += 1
                ans = q["answer"]
                if ans in BAD_ANSWERS:
                    q_filter[split]["dropped_size_material_answer"] += 1
                    continue
                if ans not in ALLOWED_ANSWERS:
                    raise ValueError(f"unexpected answer {ans!r} in {split} q={q['question_index']}")
                q_filter[split]["kept"] += 1
                part = partition_of(split, q["image_index"])
                caps = capabilities_of(q["program"])
                atype = answer_type(ans)
                rec = {
                    "id": f"{split}:{q['question_index']}",
                    "split": split,
                    "partition": part,
                    "image_index": q["image_index"],
                    "image_filename": q["image_filename"],
                    "image_path": image_relpath(split, q["image_filename"]),
                    "question_index": q["question_index"],
                    "question_family_index": q.get("question_family_index"),
                    "question": q["question"],
                    "answer": ans,
                    "answer_type": atype,
                    "answer_id": answer_id(ans),
                    "program": q["program"],
                    "capabilities": caps,
                    "R": caps,
                }
                line = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
                qa_handle(f"qa_{split}").write(line + "\n")
                if part == "native-train":
                    qa_handle("qa_native_train").write(line + "\n")
                elif part == "support":
                    qa_handle("qa_support").write(line + "\n")
                elif part == "meta-train":
                    qa_handle("qa_meta_train").write(line + "\n")
                elif part == "val-dev":
                    qa_handle("qa_val_dev").write(line + "\n")
                elif part == "val-test":
                    qa_handle("qa_val_test").write(line + "\n")
                elif part == "probe":
                    f_probe_q.write(json.dumps({
                        k: v for k, v in rec.items() if k not in ("answer", "answer_type", "answer_id")
                    }, ensure_ascii=False, separators=(",", ":")) + "\n")
                split_stats[part]["n_questions"] += 1
                split_stats[part]["R_counts"][r_key(caps)] += 1
                split_stats[part]["answer_counts"][ans] += 1
                split_stats[part]["answer_type_counts"][atype] += 1
                if part == "probe":
                    split_stats[part]["probe_queries"] += 1
                # existing R={count} questions for D native count labels:
                # keep numeric count and true exist only; skip count comparisons.
                if caps == ["count"]:
                    etype = count_exist_type(q["program"], ans)
                    if etype is None:
                        # count-comparison question (boolean answer, no exist)
                        count_comparison_by_part[part] += 1
                        count_comparison_by_split[split] += 1
                        continue
                    oracle = sorted({a for a in ("size", "material") if any(a in s["function"] for s in q["program"])})
                    cr = dict(rec)
                    cr["source"] = "existing"
                    cr["answer_type"] = etype
                    cr["oracle_context"] = oracle
                    count_handle.write(json.dumps(cr, ensure_ascii=False, separators=(",", ":")) + "\n")
                    count_existing[etype] += 1
                    count_existing_part[part] += 1
    for h in qa_handles.values():
        h.close()
    count_handle.close()
    f_probe_q.close()
    print(f"[prepare] questions done in {time.time()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 2) Scenes -> boxes, native labels, D augmentation, image lists
    # ------------------------------------------------------------------
    count_handle = open(out / "native_count.jsonl", "a", encoding="utf-8")
    for split in ("train", "val"):
        spath = meta / "scenes" / f"CLEVR_{split}_scenes.json"
        print(f"[prepare] reading scenes {split} ...", flush=True)
        with open(spath, "rb") as f:
            for scene in ijson.items(f, "scenes.item"):
                idx = scene["image_index"]
                fname = scene["image_filename"]
                part = partition_of(split, idx)
                ss = split_stats[part]
                objs = scene["objects"]
                k = len(objs)
                image_lists[part].append(idx)
                ss["n_images"] += 1
                ss["n_objects"] += k
                ss["n_ordered_pairs"] += k * (k - 1)
                objects_by_partition[part] += k
                boxes = [derive_box(o) for o in objs]
                # boxes file row
                box_row = {
                    "clevr_split": split,
                    "partition": part,
                    "image_index": idx,
                    "image_filename": fname,
                    "image_path": image_relpath(split, fname),
                    "image_size": [IMAGE_W, IMAGE_H],
                    "objects": [
                        {
                            "object_index": oi,
                            "color": o["color"],
                            "shape": o["shape"],
                            "size": o["size"],
                            "material": o["material"],
                            "center_px": [int(o["pixel_coords"][0]), int(o["pixel_coords"][1])],
                            "depth": round(float(o["pixel_coords"][2]), 4),
                            "scale": SIZE_SCALE[o["size"]],
                            "box": boxes[oi],
                        }
                        for oi, o in enumerate(objs)
                    ],
                }
                f_boxes.write(json.dumps(box_row, ensure_ascii=False, separators=(",", ":")) + "\n")
                for oi, o in enumerate(objs):
                    base = object_label_row(scene, split, part, oi, o, boxes[oi])
                    crow = dict(base)
                    crow["color"] = o["color"]
                    f_color.write(json.dumps(crow, ensure_ascii=False, separators=(",", ":")) + "\n")
                    srow = dict(base)
                    srow["shape"] = o["shape"]
                    f_shape.write(json.dumps(srow, ensure_ascii=False, separators=(",", ":")) + "\n")
                    label_counts["color"][o["color"]] += 1
                    label_counts["shape"][o["shape"]] += 1
                    label_counts["color_partition"][part] += 1
                    label_counts["shape_partition"][part] += 1
                    # box sanity: center inside, clip status
                    x1, y1, x2, y2 = boxes[oi]
                    cx, cy = int(o["pixel_coords"][0]), int(o["pixel_coords"][1])
                    box_stats["total_objects"] += 1
                    if 0 <= x1 <= x2 <= IMAGE_W and 0 <= y1 <= y2 <= IMAGE_H:
                        box_stats["in_bounds"] += 1
                    if x1 <= cx <= x2 and y1 <= cy <= y2:
                        box_stats["center_in_box"] += 1
                    if x1 <= 0 or y1 <= 0 or x2 >= IMAGE_W or y2 >= IMAGE_H:
                        box_stats["clipped"] += 1
                rel = scene["relationships"]
                for i in range(k):
                    for j in range(k):
                        if i == j:
                            continue
                        row = spatial_label_row(scene, split, part, i, j, rel, boxes)
                        f_spatial.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                        for r, b in zip(RELATION_ORDER, row["labels"]):
                            if b:
                                label_counts["spatial_true"][r] += 1
                        label_counts["spatial_partition_rows"][part] += 1
                # D augmentation: native-train only, exactly 2 queries per image
                if part == "native-train":
                    rng = random.Random(args.seed * 1_000_003 + idx)
                    count_filters = [
                        {}, {"size": "small"}, {"size": "large"},
                        {"material": "rubber"}, {"material": "metal"},
                        {"size": "small", "material": "rubber"},
                        {"size": "small", "material": "metal"},
                        {"size": "large", "material": "rubber"},
                        {"size": "large", "material": "metal"},
                    ]
                    exist_filters = [f for f in count_filters if f]
                    for op, filters in (("count", rng.choice(count_filters)), ("exist", rng.choice(exist_filters))):
                        n_ans = count_from_filters(objs, filters)
                        ans = str(n_ans) if op == "count" else ("yes" if n_ans > 0 else "no")
                        rec = {
                            "id": f"train:aug:{idx:06d}:{op}",
                            "source": "augmented_scene_graph",
                            "split": "train",
                            "partition": part,
                            "image_index": idx,
                            "image_filename": fname,
                            "image_path": image_relpath(split, fname),
                            "question_index": None,
                            "question_family_index": None,
                            "question": d_question(op, filters),
                            "answer": ans,
                            "answer_type": op,
                            "answer_id": int(ans) if op == "count" else (1 if ans == "yes" else 0),
                            "program": d_program(op, filters),
                            "capabilities": ["count"],
                            "R": ["count"],
                            "oracle_context": sorted(filters),
                            "query": {"op": op, "filters": filters},
                        }
                        count_handle.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                        count_aug[op] += 1
                        count_aug_part[part] += 1
                        count_aug_op[op] += 1
                        count_aug_filter[json.dumps(filters, sort_keys=True, separators=(",", ":")) if filters else "global"] += 1
    f_color.close()
    f_shape.close()
    f_spatial.close()
    f_boxes.close()
    count_handle.close()
    print(f"[prepare] scenes done in {time.time()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 3) probe image list (no labels)
    # ------------------------------------------------------------------
    for idx in sorted(image_lists["probe"]):
        fname = f"CLEVR_train_{idx:06d}.png"
        f_probe.write(json.dumps({
            "image_index": idx,
            "image_filename": fname,
            "clevr_split": "train",
            "partition": "probe",
            "image_path": image_relpath("train", fname),
        }, ensure_ascii=False, separators=(",", ":")) + "\n")
    f_probe.close()

    # ------------------------------------------------------------------
    # 4) splits.json
    # ------------------------------------------------------------------
    print("[prepare] writing splits.json", flush=True)
    splits_out = {
        "schema_version": 1,
        "generated_at": stats["generated_at"],
        "dataset": "CLEVR v1.0",
        "license": "CC BY 4.0",
        "image_size": [IMAGE_W, IMAGE_H],
        "label_space": label_space,
        "split_policy": stats["split_policy"],
        "image_path_template": "datasets/clevr/CLEVR_v1.0/images/{clevr_split}/{image_filename}",
        "questions_paths": {
            "train": "datasets/clevr_no_images/CLEVR_v1.0/questions/CLEVR_train_questions.json",
            "val": "datasets/clevr_no_images/CLEVR_v1.0/questions/CLEVR_val_questions.json",
        },
        "scenes_paths": {
            "train": "datasets/clevr_no_images/CLEVR_v1.0/scenes/CLEVR_train_scenes.json",
            "val": "datasets/clevr_no_images/CLEVR_v1.0/scenes/CLEVR_val_scenes.json",
        },
        "splits": {},
    }
    for name, s, lo, hi in SPLIT_POLICY:
        ss = split_stats[name]
        idxs = sorted(image_lists[name])
        files = [f"CLEVR_{s}_{i:06d}.png" for i in idxs]
        splits_out["splits"][name] = {
            "clevr_split": s,
            "start": lo,
            "end": hi,
            "n_images": ss["n_images"],
            "image_indices": idxs,
            "image_filenames": files,
            "n_objects": ss["n_objects"],
            "n_ordered_pairs": ss["n_ordered_pairs"],
            "n_questions": ss["n_questions"],
            "R_counts": dict(ss["R_counts"]),
            "answer_counts": dict(ss["answer_counts"]),
            "answer_type_counts": dict(ss["answer_type_counts"]),
        }
        if ss["n_images"] != hi - lo:
            raise RuntimeError(f"{name}: expected {hi-lo} images, got {ss['n_images']}")
        if idxs != list(range(lo, hi)):
            raise RuntimeError(f"{name}: image indices are not exactly [{lo},{hi})")
    (out / "splits.json").write_text(json.dumps(splits_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 5) stats.json (all numbers from this run)
    # ------------------------------------------------------------------
    stats["qa_filter"] = {s: dict(c) for s, c in q_filter.items()}
    stats["splits"] = {
        name: {
            "clevr_split": ss["clevr_split"],
            "start": ss["start"],
            "end": ss["end"],
            "n_images": ss["n_images"],
            "n_objects": ss["n_objects"],
            "n_ordered_pairs": ss["n_ordered_pairs"],
            "n_questions": ss["n_questions"],
            "n_probe_queries_unalabeled": ss["probe_queries"],
            "R_counts": dict(ss["R_counts"]),
            "answer_counts": dict(ss["answer_counts"]),
            "answer_type_counts": dict(ss["answer_type_counts"]),
        }
        for name, ss in split_stats.items()
    }
    stats["native_labels"] = {
        "color": {
            "rows": sum(label_counts["color"].values()),
            "class_counts": dict(label_counts["color"]),
            "by_partition": dict(label_counts["color_partition"]),
        },
        "shape": {
            "rows": sum(label_counts["shape"].values()),
            "class_counts": dict(label_counts["shape"]),
            "by_partition": dict(label_counts["shape_partition"]),
        },
        "spatial": {
            "rows": sum(label_counts["spatial_partition_rows"].values()),
            "true_counts": dict(label_counts["spatial_true"]),
            "by_partition": dict(label_counts["spatial_partition_rows"]),
            "ordered_pair_property": "each ordered pair has exactly 2 true bits (asserted during generation)",
        },
    }
    stats["native_count"] = {
        "rows": sum(count_existing.values()) + sum(count_aug.values()),
        "existing": {
            "rows": sum(count_existing.values()),
            "by_answer_type": dict(count_existing),
            "by_partition": dict(count_existing_part),
            "excluded_count_comparisons": {
                "rows": sum(count_comparison_by_split.values()),
                "by_split": dict(count_comparison_by_split),
                "by_partition": dict(count_comparison_by_part),
                "note": "R(t)={count} count-comparison questions (boolean answers, count program without exist) remain in qa_* for the E5 program executor but are not count/exist labels.",
            },
        },
        "augmented": {"rows": sum(count_aug.values()), "by_answer_type": dict(count_aug), "by_partition": dict(count_aug_part), "by_filters": dict(count_aug_filter)},
    }
    stats["boxes"] = {
        "method": "derived approximate boxes from scene-graph centers/depth/size; NOT GT bbox",
        "total_objects": box_stats["total_objects"],
        "in_bounds": box_stats["in_bounds"],
        "center_in_box": box_stats["center_in_box"],
        "clipped_boxes": box_stats["clipped"],
        "objects_by_partition": dict(objects_by_partition),
        "derivation": {
            "image_size": [IMAGE_W, IMAGE_H],
            "focal_px": FOCAL_PX,
            "principal_point": PRINCIPAL_POINT,
            "shape_half_factor": SHAPE_HALF_FACTOR,
            "global_margin": BOX_GLOBAL_MARGIN,
            "min_half_px": MIN_HALF_PX,
            "formula": "half = focal_px * 0.35/0.70(size) * shape_half_factor * global_margin / depth",
        },
    }
    stats["probe"] = {
        "n_images": split_stats["probe"]["n_images"],
        "n_queries_unalabeled": split_stats["probe"]["probe_queries"],
    }
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "box_derivation.json").write_text(json.dumps({
        "method": "derived approximate boxes from CLEVR scene-graph metadata; NOT official GT bounding boxes",
        "image_size": [IMAGE_W, IMAGE_H],
        "focal_px": FOCAL_PX,
        "principal_point": PRINCIPAL_POINT,
        "formula": "half = focal_px * size_scale * shape_half_factor * global_margin / depth; box = clip([px-half, py-half, px+half, py+half], image)",
        "size_scale": SIZE_SCALE,
        "shape_half_factor": SHAPE_HALF_FACTOR,
        "global_margin": BOX_GLOBAL_MARGIN,
        "min_half_px": MIN_HALF_PX,
        "fields_used": ["pixel_coords[0] (center x)", "pixel_coords[1] (center y)", "pixel_coords[2] (camera-space depth)", "size", "shape"],
        "camera_assumption": "Blender 2.77 default camera lens 35 mm / sensor 32 mm at 480x320 -> focal 525 px; not parsed from .blend, checked visually by scripts/preview_dataset.py",
        "clipping": "boxes clipped to [0,480]x[0,320]",
        "calibration": "pending visual check by scripts/preview_dataset.py; see preview/box_check.json and docs/11",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[prepare] files written: {out}", flush=True)
    print(f"[prepare] objects={box_stats['total_objects']} pairs={sum(label_counts['spatial_partition_rows'].values())} "
          f"qa_train={stats['qa_filter']['train']['kept']} qa_val={stats['qa_filter']['val']['kept']} "
          f"aug={sum(count_aug.values())}", flush=True)
    # Build K-shot support pool + deterministic episodes as part of the standard
    # data build, so a clean reproduction contains them without extra flags.
    stats = generate_k_shot(args, stats)
    print(f"[prepare] eli={time.time()-t0:.1f}s", flush=True)

    if args.write_manifest:
        write_manifest(args, stats)
    if args.write_report:
        write_report(args, stats)
    print("[prepare] done", flush=True)


def generate_k_shot(args: argparse.Namespace, stats: dict) -> dict:
    """Build the K-shot support pool and deterministic episodes (support split only).

    The support split is unchanged.  No new images are downloaded.  The
    support_count_pool is a separate, K-shot-only count/exist candidate pool
    generated from support scene graphs with the same non-target templates as
    the native-train D augmentation; native_count is not altered.  Episodes
    are class-stratified, image-disjoint within an episode, and nested in K
    (K=1/2/4/8 are per-class prefixes of the seed's K=16 lists).
    """
    out = args.out
    t0 = time.time()
    print("[k-shot] building support_count_pool and episodes ...", flush=True)

    # ---- support scene-graph boxes (used for count augmentation) ----
    support_boxes = []
    with open(out / "derived_boxes.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("partition") == "support":
                support_boxes.append(r)
    if len(support_boxes) != 5000:
        raise RuntimeError(f"support images expected 5000, got {len(support_boxes)}")

    count_filters = [
        {}, {"size": "small"}, {"size": "large"},
        {"material": "rubber"}, {"material": "metal"},
        {"size": "small", "material": "rubber"},
        {"size": "small", "material": "metal"},
        {"size": "large", "material": "rubber"},
        {"size": "large", "material": "metal"},
    ]
    exist_filters = [f for f in count_filters if f]

    # ---- support_count_pool: existing support count/exist (proper count only) ----
    pool = []
    skipped_comparisons = 0
    for row in iter_jsonl(out / "qa_support.jsonl"):
        if row.get("R") != ["count"]:
            continue
        etype = count_exist_type(row.get("program", []), row.get("answer", ""))
        if etype is None:
            skipped_comparisons += 1
            continue
        rec = dict(row)
        rec["id"] = f"support:existing:{row.get('question_index')}"
        rec["source"] = "existing"
        rec["answer_type"] = etype
        rec["oracle_context"] = sorted({a for a in ("size", "material")
                                        if any(a in step["function"] for step in row.get("program", []))})
        pool.append(rec)
    existing_pool_rows = len(pool)

    # ---- support_count_pool: augmented support queries (1 count + 1 exist/image) ----
    for box in support_boxes:
        idx = box["image_index"]
        fname = box["image_filename"]
        rng = random.Random(args.seed * 1_000_003 + idx)
        for op, filters in (("count", rng.choice(count_filters)), ("exist", rng.choice(exist_filters))):
            n_ans = count_from_filters(box["objects"], filters)
            ans = str(n_ans) if op == "count" else ("yes" if n_ans > 0 else "no")
            rec = {
                "id": f"support:aug:{idx:06d}:{op}",
                "source": "augmented_support",
                "split": "train",
                "partition": "support",
                "image_index": idx,
                "image_filename": fname,
                "image_path": image_relpath("train", fname),
                "question_index": None,
                "question_family_index": None,
                "question": d_question(op, filters),
                "answer": ans,
                "answer_type": op,
                "answer_id": int(ans) if op == "count" else (1 if ans == "yes" else 0),
                "program": d_program(op, filters),
                "capabilities": ["count"],
                "R": ["count"],
                "oracle_context": sorted(filters),
                "query": {"op": op, "filters": filters},
            }
            pool.append(rec)
    augmented_pool_rows = len(pool) - existing_pool_rows
    pool_class_counts = collections.Counter(count_pool_class(r) for r in pool)

    with open(out / "support_count_pool.jsonl", "w", encoding="utf-8") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    # ---- K-shot candidate groups (support labels only) ----
    groups = {cap: collections.defaultdict(list) for cap in ("color", "shape", "spatial", "count")}
    for r in iter_jsonl(out / "native_color.jsonl"):
        if r.get("partition") != "support":
            continue
        s = dict(r)
        s["capability"] = "color"
        s["class"] = r["color"]
        s["image_path"] = image_relpath(r["clevr_split"], r["image_filename"])
        groups["color"][s["class"]].append(s)
    for r in iter_jsonl(out / "native_shape.jsonl"):
        if r.get("partition") != "support":
            continue
        s = dict(r)
        s["capability"] = "shape"
        s["class"] = r["shape"]
        s["image_path"] = image_relpath(r["clevr_split"], r["image_filename"])
        groups["shape"][s["class"]].append(s)
    for r in iter_jsonl(out / "native_spatial.jsonl"):
        if r.get("partition") != "support":
            continue
        s = dict(r)
        s["capability"] = "spatial"
        s["class"] = spatial_class(r["labels"])
        s["image_path"] = image_relpath(r["clevr_split"], r["image_filename"])
        groups["spatial"][s["class"]].append(s)
    for r in pool:
        s = dict(r)
        s["capability"] = "count"
        s["class"] = count_pool_class(r)
        groups["count"][s["class"]].append(s)

    cap_defs = {
        "color": {"classes": COLOR_ORDER, "unit": "object"},
        "shape": {"classes": SHAPE_ORDER, "unit": "object"},
        "spatial": {"classes": SPATIAL_CLASSES, "unit": "ordered_pair"},
        "count": {"classes": COUNT_EXIST_CLASSES, "unit": "question"},
    }
    for cap, d in cap_defs.items():
        missing = [c for c in d["classes"] if not groups[cap].get(c)]
        if missing:
            raise RuntimeError(f"K-shot support missing classes for {cap}: {missing}")
    class_availability = {
        cap: {cls: {"candidates": len(groups[cap][cls]),
                    "distinct_images": len({x["image_index"] for x in groups[cap][cls]})}
              for cls in d["classes"]}
        for cap, d in cap_defs.items()
    }

    def sort_key(cap: str, r: dict):
        if cap in ("color", "shape"):
            return (r["image_index"], r.get("object_index", -1))
        if cap == "spatial":
            return (r["image_index"], r.get("reference_index", -1), r.get("target_index", -1))
        return (r["image_index"], r.get("answer_type", ""), r.get("answer", ""), r.get("id", ""))

    def select_for_seed(cap: str, ep_seed: int) -> dict:
        classes = cap_defs[cap]["classes"]
        rng = random.Random(args.seed * 1_000_003 + 104_729 * ep_seed + 7_919 * ("color", "shape", "spatial", "count").index(cap))
        # Consume rarer classes first (fewer distinct images), deterministic tie by canonical order.
        order = sorted(classes, key=lambda c: (class_availability[cap][c]["distinct_images"], classes.index(c)))
        used_images = set()
        picked = {}
        for cls in order:
            cands = sorted(groups[cap][cls], key=lambda r: sort_key(cap, r))
            rng.shuffle(cands)
            taken = []
            for cand in cands:
                if len(taken) >= KSHOT_KMAX:
                    break
                if cand["image_index"] in used_images:
                    continue
                taken.append(cand)
                used_images.add(cand["image_index"])
            picked[cls] = taken
        # emit in canonical class order
        return {cls: picked.get(cls, []) for cls in classes}

    episodes = []
    shortfalls = []
    for ep_seed in KSHOT_SEEDS:
        for cap, d in cap_defs.items():
            selected = select_for_seed(cap, ep_seed)
            for K in KSHOT_K_VALUES:
                samples_by_class = {cls: selected[cls][:K] for cls in d["classes"]}
                n_by_class = {cls: len(v) for cls, v in samples_by_class.items()}
                bad_classes = {cls: n for cls, n in n_by_class.items() if n < K}
                n_samples = sum(n_by_class.values())
                row = {
                    "episode_id": f"{cap}:seed{ep_seed}:K{K}",
                    "capability": cap,
                    "seed": ep_seed,
                    "K": K,
                    "Kmax": KSHOT_KMAX,
                    "unit": d["unit"],
                    "n_classes": len(d["classes"]),
                    "n_samples": n_samples,
                    "image_disjoint_within_episode": True,
                    "nested_with_Kmax": True,
                    "shortfall_classes": bad_classes,
                    "samples_by_class": samples_by_class,
                }
                episodes.append(row)
                if bad_classes:
                    shortfalls.append({"episode_id": row["episode_id"], "classes": bad_classes})
    for ep in episodes:
        ids = [s["image_index"] for vs in ep["samples_by_class"].values() for s in vs]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"image reuse inside K-shot episode {ep['episode_id']}")
    with open(out / "k_shot_episodes.jsonl", "w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False, separators=(",", ":")) + "\n")

    # n_samples is identical across seeds for a given capability/K (assumed by
    # construction; record explicitly so verification can compare).
    ep_counts = {cap: {str(K): None for K in KSHOT_K_VALUES} for cap in cap_defs}
    for ep in episodes:
        cur = ep_counts[ep["capability"]][str(ep["K"])]
        if cur is None:
            ep_counts[ep["capability"]][str(ep["K"])] = ep["n_samples"]
        elif cur != ep["n_samples"]:
            raise RuntimeError(f"n_samples differs across seeds for {ep['capability']} K={ep['K']}: {cur} vs {ep['n_samples']}")

    protocol = {
        "schema_version": 1,
        "generated_at": now_iso(),
        "support_partition": "support",
        "support_image_index_range": [40000, 45000],
        "support_split_images": len(support_boxes),
        "K_values": KSHOT_K_VALUES,
        "Kmax": KSHOT_KMAX,
        "seeds": KSHOT_SEEDS,
        "nested": "K=1/2/4/8 lists are per-class prefixes of the same capability+seed K=16 lists",
        "zero_shot": "K=0 is the empty support set (no K-shot examples); not enumerated",
        "image_disjoint_within_episode": True,
        "class_definitions": {
            "color": COLOR_ORDER,
            "shape": SHAPE_ORDER,
            "spatial": {"classes": SPATIAL_CLASSES, "patterns": [list(p) for p in SPATIAL_PATTERNS]},
            "count": COUNT_EXIST_CLASSES,
        },
        "capabilities": {
            "color": {"unit": "object", "classes": COLOR_ORDER},
            "shape": {"unit": "object", "classes": SHAPE_ORDER},
            "spatial": {"unit": "ordered_pair", "classes": SPATIAL_CLASSES,
                         "pattern_order": RELATION_ORDER},
            "count": {"unit": "question", "classes": COUNT_EXIST_CLASSES,
                       "note": "D count/exist capability: count 0-10 plus existence yes/no; count-comparison questions are excluded"},
        },
        "support_count_pool": {
            "file": "support_count_pool.jsonl",
            "rows": len(pool),
            "existing": existing_pool_rows,
            "augmented": augmented_pool_rows,
            "skipped_count_comparisons": skipped_comparisons,
            "conditions": "global/size/material only (no color/shape/spatial)",
            "existing_scope": "R(t)={count} existing questions that are true numeric count or true exist",
            "class_counts": dict(pool_class_counts),
            "note": "Separate from native_count; generated only for K-shot support; does not change the split.",
        },
        "episode_file": "k_shot_episodes.jsonl",
        "n_episodes": len(episodes),
        "episode_sample_counts": ep_counts,
        "class_availability": class_availability,
        "sampling_algorithm": "For each capability and episode seed, candidate lists are sorted deterministically then shuffled with random.Random(base_seed*1000003 + 104729*episode_seed + 7919*capability_index); classes are visited rarest-distinct-image first, greedily selecting up to Kmax=16 samples per class with distinct image_index across the whole episode. K=1/2/4/8/16 episodes take per-class prefixes. No replication/oversampling: classes lacking capacity are reported in shortfall_classes.",
        "shortfalls": shortfalls,
        "notes": [
            "Only the existing support split is used; no new image or dataset download.",
            "Each sample belongs to a class; count capability classes are count:0..10 and exist:no/yes.",
            "The support_count_pool is K-shot-only; it is not the native-train D augmentation and does not alter native_count.",
            "support images in K-shot episodes are distinct within an episode; different seeds/capabilities may reuse images by design.",
        ],
    }
    (out / "k_shot_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = dict(stats)
    stats["k_shot"] = {
        "protocol_file": "k_shot_protocol.json",
        "episodes_file": "k_shot_episodes.jsonl",
        "support_count_pool_file": "support_count_pool.jsonl",
        "K_values": KSHOT_K_VALUES,
        "Kmax": KSHOT_KMAX,
        "seeds": KSHOT_SEEDS,
        "nested": True,
        "image_disjoint_within_episode": True,
        "n_episodes": len(episodes),
        "episode_sample_counts": ep_counts,
        "shortfalls": shortfalls,
        "support_count_pool": {
            "rows": len(pool),
            "existing": existing_pool_rows,
            "augmented": augmented_pool_rows,
            "skipped_count_comparisons": skipped_comparisons,
            "class_counts": dict(pool_class_counts),
        },
        "class_availability": {
            cap: {cls: v for cls, v in vals.items()} for cap, vals in class_availability.items()
        },
        "generated_at": now_iso(),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[k-shot] support_count_pool rows={len(pool)} existing={existing_pool_rows} augmented={augmented_pool_rows} "
          f"skipped_comparisons={skipped_comparisons} episodes={len(episodes)} shortfalls={len(shortfalls)} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    return stats


def write_manifest(args: argparse.Namespace, stats: dict) -> None:
    out = args.out
    manifest_path = args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    images_root = args.image_root
    sources = {
        "clevr_v1.0_full_zip": {
            "path": "datasets/clevr/CLEVR_v1.0.zip",
            "license": "CC BY 4.0",
            "url": "https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip",
            "bytes": (PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0.zip").stat().st_size if (PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0.zip").exists() else None,
            "sha256": parse_sha_file(PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0.zip.sha256"),
        },
        "clevr_v1.0_no_images_zip": {
            "path": "datasets/clevr/CLEVR_v1.0_no_images.zip",
            "license": "CC BY 4.0",
            "url": "https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0_no_images.zip",
            "bytes": (PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0_no_images.zip").stat().st_size if (PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0_no_images.zip").exists() else None,
            "sha256": sha256_file(PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0_no_images.zip") if (PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0_no_images.zip").exists() else None,
        },
        "clevr_cogent_v1.0_no_images_zip": {
            "path": "datasets/cogent/CLEVR_CoGenT_v1.0_no_images.zip",
            "license": "CC BY 4.0",
            "url": "https://dl.fbaipublicfiles.com/clevr/CLEVR_CoGenT_v1.0_no_images.zip",
            "bytes": (PROJECT_ROOT / "datasets/cogent/CLEVR_CoGenT_v1.0_no_images.zip").stat().st_size if (PROJECT_ROOT / "datasets/cogent/CLEVR_CoGenT_v1.0_no_images.zip").exists() else None,
            "sha256": parse_sha_file(PROJECT_ROOT / "datasets/cogent/CLEVR_CoGenT_v1.0_no_images.zip.sha256"),
            "role": "optional CoGenT annotations; images not downloaded; not part of the main benchmark",
        },
        "extracted_metadata": {
            "root": "datasets/clevr_no_images/CLEVR_v1.0",
            "dirs": {
                "questions": dir_stats(PROJECT_ROOT / "datasets/clevr_no_images/CLEVR_v1.0/questions"),
                "scenes": dir_stats(PROJECT_ROOT / "datasets/clevr_no_images/CLEVR_v1.0/scenes"),
            },
            "files": [],
            "license": "CC BY 4.0",
        },
        "extracted_images": {
            "root": str(images_root.relative_to(PROJECT_ROOT)) if str(images_root).startswith(str(PROJECT_ROOT)) else str(images_root),
            "train": dir_stats(images_root / "train"),
            "val": dir_stats(images_root / "val"),
            "license": "CC BY 4.0",
            "note": "official test images intentionally not extracted (no public answers); box coverage is required for train+val splits",
        },
        "0ma_geometric_shapes": {
            "path": "datasets/0-ma-geometric-shapes",
            "license": "MIT (dataset card)",
            "reference_manifest": "manifests/datasets/geometric_shapes_download.json",
            "role": "B native diagnostic only; not main-benchmark training",
            "stats": dir_stats(PROJECT_ROOT / "datasets/0-ma-geometric-shapes"),
        },
    }
    meta_root = PROJECT_ROOT / "datasets/clevr_no_images/CLEVR_v1.0"
    for rel in [
        "questions/CLEVR_train_questions.json", "questions/CLEVR_val_questions.json",
        "scenes/CLEVR_train_scenes.json", "scenes/CLEVR_val_scenes.json",
        "COPYRIGHT.txt", "LICENSE.txt", "README.txt",
    ]:
        p = meta_root / rel
        if p.exists():
            sources["extracted_metadata"]["files"].append({
                "path": str(p.relative_to(PROJECT_ROOT)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    derived = []
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "capability_stats.provisional.json":
            continue  # previous provisional analysis; superseded by stats.json
        rel = str(p.relative_to(PROJECT_ROOT))
        derived.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    manifest = {
        "schema_version": 1,
        "name": "ADTL CLEVR capability dataset",
        "generated_at": now_iso(),
        "description": "CLEVR v1.0 derived capability data for ADTL (R(t), native labels, D count augmentation, derived boxes).",
        "license": {
            "clevr": "CC BY 4.0",
            "0ma_geometric_shapes": "MIT",
            "derived": "derived from CLEVR v1.0; retain CLEVR attribution (CC BY 4.0)",
        },
        "source": "https://cs.stanford.edu/people/jcjohns/clevr/",
        "sources": sources,
        "derived_root": str(out.relative_to(PROJECT_ROOT)),
        "derived": derived,
        "derived_total_bytes": sum(d["bytes"] for d in derived),
        "key_stats": {
            "qa_train": stats["qa_filter"]["train"]["kept"],
            "qa_val": stats["qa_filter"]["val"]["kept"],
            "all4_train": stats["splits"]["native-train"]["R_counts"].get("color+shape+spatial+count", 0)
            + stats["splits"]["support"]["R_counts"].get("color+shape+spatial+count", 0)
            + stats["splits"]["probe"]["R_counts"].get("color+shape+spatial+count", 0)
            + stats["splits"]["meta-train"]["R_counts"].get("color+shape+spatial+count", 0),
            "all4_val": stats["splits"]["val-dev"]["R_counts"].get("color+shape+spatial+count", 0)
            + stats["splits"]["val-test"]["R_counts"].get("color+shape+spatial+count", 0),
            "objects": stats["boxes"]["total_objects"],
            "ordered_pairs": stats["native_labels"]["spatial"]["rows"],
            "d_augmented": stats["native_count"]["augmented"]["rows"],
            "probe_images": stats["probe"]["n_images"],
            "support_count_pool_rows": stats.get("k_shot", {}).get("support_count_pool", {}).get("rows"),
            "k_shot_episodes": stats.get("k_shot", {}).get("n_episodes"),
        },
        "notes": [
            "Boxes are derived approximate boxes from scene-graph centers/depth/size, not official GT bboxes.",
            "Spatial labels are 4 independent binary predicates per ordered pair.",
            "The official test split is not used; no test images were required.",
            "Size/material attributes are non-target oracle context; only size/material-answer questions were dropped.",
            "capability_stats.provisional.json is an earlier provisional file kept for provenance but excluded here.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[manifest] wrote {manifest_path} ({len(derived)} derived files)", flush=True)


def load_confirmation() -> dict | None:
    """Return the user-confirmation record if the dataset has been signed off."""
    p = DEFAULT_CONFIRMATION
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return d if d.get("confirmed") is True else None


def write_report(args: argparse.Namespace, stats: dict) -> None:
    """Generate the user-facing dataset report from stats (numbers are never hand-typed)."""
    out = args.out
    report = args.report
    report.parent.mkdir(parents=True, exist_ok=True)
    verify = None
    verify_path = PROJECT_ROOT / "logs/dataset_verify.json"
    if verify_path.exists():
        try:
            verify = json.loads(verify_path.read_text())
        except Exception:
            verify = None
    preview_dir = out / "preview"
    bc = None
    if (preview_dir / "box_check.json").exists():
        try:
            bc = json.loads((preview_dir / "box_check.json").read_text())
        except Exception:
            bc = None
    verify_checks = (verify or {}).get("checks", {})
    final_ready = bool(
        bc
        and bc.get("full_extraction_verified")
        and all(k in verify_checks for k in (
            "images_train_70k_val_15k", "manifest_derived_hashes",
            "preview_manual_visual_check", "preview_full_extraction_verified",
            "preview_source_hash_matches_full_extraction",
            "k_shot_episode_count", "k_shot_support_pool_rows", "k_shot_nested_prefix",
        ))
    )
    confirmation = load_confirmation()
    # We write a compact report draft with programmatic tables; the detailed
    # narrative is kept here so the report and the data are always regenerated
    # together by the same script.  Additional human notes go in manual edits
    # only after this generation.
    def pct(a, b):
        return f"{100.0*a/b:.2f}%" if b else "n/a"

    def r_rows(split_names):
        rows = []
        keys = sorted({k for n in split_names for k in stats["splits"][n]["R_counts"]})
        for k in keys:
            vals = [stats["splits"][n]["R_counts"].get(k, 0) for n in split_names]
            rows.append((k, vals))
        return rows

    train_names = ["native-train", "support", "probe", "meta-train"]
    val_names = ["val-dev", "val-test"]
    lines = []
    lines.append("# 11 数据集准备与确认（CLEVR capability benchmark）")
    lines.append("")
    if confirmation:
        lines.append(f"> 状态：**数据已确认并锁定（{confirmation.get('confirmed_at', '')}；用户回复“{confirmation.get('user_message', '')}”= 可以）**。本文件由 `scripts/prepare_datasets.py --write-report` 根据 `stats.json` 自动生成关键数字；不要手改数字，改脚本后重跑。")
    else:
        lines.append("> 状态：**数据已生成、待用户确认**。本文件由 `scripts/prepare_datasets.py --write-report` 根据 `stats.json` 自动生成关键数字；不要手改数字，改脚本后重跑。")
    lines.append(f"> 生成时间（UTC）：{stats['generated_at']}；数据源：CLEVR v1.0（CC BY 4.0）；当前阶段无 GPU 训练结果。")
    if not final_ready:
        lines.append("> ⚠️ **草稿状态**：全量图像解压/最终 manifest/完整校验尚未完成。当前 12 张 preview 由已抽取的真实 CLEVR train/val 图像生成，最终需在全量解压后确认这些来源图像存在并重跑校验；本文件所有数字将在最终校验后重写。")
    elif confirmation:
        lines.append("> ✅ 全量图像已解压（70,000 train / 15,000 val），`scripts/verify_datasets.py` 完整校验通过；**数据集已由用户确认并锁定（2026-12-18；确认记录 `manifests/datasets/user_confirmation.json`）**。")
    else:
        lines.append("> ✅ 全量图像已解压（70,000 train / 15,000 val），`scripts/verify_datasets.py` 完整校验通过；**数据集状态仍是“待用户确认”，不是已确认/已定稿**。")
    lines.append("")
    lines.append("## 0. 一页结论")
    lines.append("")
    lines.append(f"- 主基准：CLEVR v1.0 的 train/val；官方 test 无公开答案，**不用**。")
    lines.append(f"- 问题：train 保留 **{stats['qa_filter']['train']['kept']:,}** 题（原 {stats['qa_filter']['train']['original']:,}，剔除 size/material 答案 {stats['qa_filter']['train']['dropped_size_material_answer']:,}）；val 保留 **{stats['qa_filter']['val']['kept']:,}** 题（原 {stats['qa_filter']['val']['original']:,}，剔除 {stats['qa_filter']['val']['dropped_size_material_answer']:,}）。")
    lines.append(f"- 切分：native-train/support/probe/meta-train = 40,000/5,000/1,024/23,976 张 train 图像；val-dev/val-test = 5,000/10,000 张 val 图像，按 `image_index` 严格互斥。")
    lines.append(f"- 本域标签：颜色 {stats['native_labels']['color']['rows']:,} 物体；形状 {stats['native_labels']['shape']['rows']:,} 物体；空间 {stats['native_labels']['spatial']['rows']:,} 有序对（4 个独立二值谓词）；D count/exist 共 {stats['native_count']['rows']:,} 条（现有 {stats['native_count']['existing']['rows']:,} + 补生成 {stats['native_count']['augmented']['rows']:,}）。")
    lines.append(f"- 派生框：覆盖全部 train+val 图像的 **{stats['boxes']['total_objects']:,}** 个物体；裁剪后全部在图像范围内 {stats['boxes']['in_bounds']:,}，物体中心在框内 {stats['boxes']['center_in_box']:,}；其中 **{stats['boxes']['clipped_boxes']:,}** 个框被图像边界裁剪（物体/框超出画面后 clip 到 [0,480]×[0,320]，不是漏标）；**derived boxes 不是 GT bbox**。")
    lines.append(f"- probe：{stats['probe']['n_images']:,} 张图像，另提供 {stats['probe']['n_queries_unalabeled']:,} 条无答案查询；协议上按无标注池使用。")
    lines.append("- 空间-only 问题极少（见 R(t) 表），因此 C 的 E1 原生评测应使用 scene-graph pair-level 标签，而不是只依赖 spatial-only 问题。")
    lines.append(f"- D 本域标签只含数值 count 与真实 exist；R(t)={{count}} 的计数比较题 {stats['native_count']['existing']['excluded_count_comparisons']['rows']:,} 道仍保留在 QA，但不进 native_count/K-shot count-exist 类别（分 split 见 §5）。")
    ks = stats.get("k_shot")
    if ks:
        lines.append(f"- K-shot：仅 support split 新补可复现支持池 {ks['support_count_pool']['rows']:,} 条（existing {ks['support_count_pool']['existing']:,} + augmented {ks['support_count_pool']['augmented']:,}）；确定性 episodes {ks['n_episodes']} 个（4 能力 × {len(ks['seeds'])} seeds × {len(ks['K_values'])} K），K={ks['K_values']}、seeds={ks['seeds']}、K 嵌套、episode 内图像不重复、shortfall {len(ks['shortfalls'])} 个；不改 split，不改 native_count。")
    if confirmation:
        lines.append("- 当前数据确认状态：**已确认并锁定（2026-12-18；用户回复“ky”= 可以；记录 `manifests/datasets/user_confirmation.json`）**；不再切换数据口径。")
    else:
        lines.append("- 当前数据确认状态：**待用户确认**；确认前不把数据写成已定稿。")
    lines.append("")
    lines.append("## 1. 来源、许可与文件")
    lines.append("")
    lines.append("- CLEVR v1.0 官网：https://cs.stanford.edu/people/jcjohns/clevr/ ；许可 **CC BY 4.0**。")
    zip_path = PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0.zip"
    zip_sha = parse_sha_file(PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0.zip.sha256")
    if zip_path.exists() and zip_sha:
        lines.append(f"- 原始归档：`datasets/clevr/CLEVR_v1.0.zip`，**{zip_path.stat().st_size:,} B**，sha256=`{zip_sha}`；已解压 train/val = 70,000/15,000 张，官方 test 未解压。")
    lines.append("- 图像：`datasets/clevr/CLEVR_v1.0/images/{train,val}`；标注：`datasets/clevr_no_images/CLEVR_v1.0/{questions,scenes}`。")
    lines.append("- 0-ma geometric shapes：`datasets/0-ma-geometric-shapes`，MIT，仅 B 原生诊断，不进入主基准训练。")
    lines.append("- 详细文件字节与 sha256 见 `manifests/datasets/dataset_manifest.json`（由脚本生成）。")
    lines.append("")
    lines.append("## 2. 切分与题量")
    lines.append("")
    lines.append("| split | CLEVR split | image_index | 图像数 | 物体数 | 有序对数 | 题数 | 说明 |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
    desc = {"native-train": "本域自训", "support": "K-shot 支持池", "probe": "无标注蒸馏探针池", "meta-train": "控制器/元训练池", "val-dev": "模型选择", "val-test": "最终报告"}
    for n, s, lo, hi in SPLIT_POLICY:
        ss = stats["splits"][n]
        lines.append(f"| {n} | {s} | [{lo},{hi}) | {ss['n_images']:,} | {ss['n_objects']:,} | {ss['n_ordered_pairs']:,} | {ss['n_questions']:,} | {desc.get(n,'')} |")
    lines.append("")
    lines.append("## 3. R(t) 与答案分布（保留题）")
    lines.append("")
    lines.append("R(t) 映射：color={filter_color,query_color,same_color,equal_color}；shape={filter_shape,query_shape,same_shape,equal_shape}；spatial={relate}；count={count,exist}。size/material 不进入 R(t)，作为 oracle 上下文；只剔除答案为 small/large/rubber/metal 的题。")
    lines.append("")
    lines.append(f"注意：R(t)={{count}} 中包含计数比较题（如 “Are there more X than Y?”，答案 yes/no，程序含 count 比较但不含 exist），共 {stats['native_count']['existing']['excluded_count_comparisons']['rows']:,} 道。它们保留在全部 QA 文件中供 E5 程序执行器使用，但不进入 D 的 count/exist 本域标签，也不进入 K-shot count/exist 类别；下一节给出分 split 数量。")
    lines.append("")
    lines.append("| R(t) | train 合计 | val 合计 |")
    lines.append("| --- | ---: | ---: |")
    for k, vals in r_rows(train_names + val_names):
        tr = sum(stats["splits"][n]["R_counts"].get(k, 0) for n in train_names)
        va = sum(stats["splits"][n]["R_counts"].get(k, 0) for n in val_names)
        lines.append(f"| {k} | {tr:,} | {va:,} |")
    lines.append("")
    lines.append("答案类型计数：")
    lines.append("")
    lines.append("| split | color | shape | number | boolean |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for s in ("train", "val"):
        c = collections.Counter()
        for n in (train_names if s == "train" else val_names):
            c.update(stats["splits"][n]["answer_type_counts"])
        lines.append(f"| {s} | {c.get('color',0):,} | {c.get('shape',0):,} | {c.get('number',0):,} | {c.get('boolean',0):,} |")
    lines.append("")
    lines.append("答案词表计数（保留题）：")
    lines.append("")
    lines.append("| answer | train | val |")
    lines.append("| --- | ---: | ---: |")
    ans_order = COLOR_ORDER + SHAPE_ORDER + [str(i) for i in COUNT_RANGE] + EXISTENCE_ORDER
    ac_train = collections.Counter()
    ac_val = collections.Counter()
    for n in train_names:
        ac_train.update(stats["splits"][n]["answer_counts"])
    for n in val_names:
        ac_val.update(stats["splits"][n]["answer_counts"])
    for a in ans_order:
        if ac_train.get(a, 0) or ac_val.get(a, 0):
            lines.append(f"| {a} | {ac_train.get(a,0):,} | {ac_val.get(a,0):,} |")
    lines.append("")
    lines.append("## 4. 本域标签")
    lines.append("")
    lines.append(f"- 颜色：{stats['native_labels']['color']['rows']:,} 行；类别计数：`{json.dumps(stats['native_labels']['color']['class_counts'], ensure_ascii=False)}`。")
    lines.append(f"- 形状：{stats['native_labels']['shape']['rows']:,} 行；类别计数：`{json.dumps(stats['native_labels']['shape']['class_counts'], ensure_ascii=False)}`；形状顺序：{SHAPE_ORDER}。")
    lines.append(f"- 空间：{stats['native_labels']['spatial']['rows']:,} 行（有序对）；真值计数（left/right/front/behind）：`{json.dumps(stats['native_labels']['spatial']['true_counts'], ensure_ascii=False)}`；**每个有序对恰 2 个正例**（生成时逐对 assert）。")
    lines.append("- 颜色顺序：" + str(COLOR_ORDER) + "；空间谓词顺序：" + str(RELATION_ORDER) + "。")
    lines.append("- 标签按所有 train+val 图像生成并带 `partition` 字段：训练只用 `native-train`；K-shot 采样用 `support`；`probe` 在协议上只用无标注文件；`val-dev/val-test` 用于评测。")
    lines.append("- 使用提示：`native_color`/`native_shape`/`native_spatial` 行内已带 derived box（空间行是 `reference_box`/`target_box` 与 4-bit `labels`）；`native_count` 行不带 box，按 `(clevr_split,image_index)` 与 `derived_boxes.jsonl` join；`image_path` 为相对 ADTL 根的路径。")
    lines.append("")
    lines.append("| partition | color 行 | shape 行 | spatial 有序对 |")
    lines.append("| --- | ---: | ---: | ---: |")
    for part, _s, _lo, _hi in SPLIT_POLICY:
        lines.append(f"| {part} | {stats['native_labels']['color']['by_partition'].get(part,0):,} | {stats['native_labels']['shape']['by_partition'].get(part,0):,} | {stats['native_labels']['spatial']['by_partition'].get(part,0):,} |")
    lines.append("")
    lines.append("## 5. D 计数/存在增强")
    lines.append("")
    lines.append(f"- 现有 R(t)={{count}} 题：{stats['native_count']['existing']['rows']:,} 条（按答案类型：{json.dumps(stats['native_count']['existing']['by_answer_type'], ensure_ascii=False)}）；覆盖所有 train/val 分区，训练时用 `partition` 字段筛选。")
    exc = stats["native_count"]["existing"]["excluded_count_comparisons"]
    lines.append(f"- 剔除的计数比较题：{exc['rows']:,} 条（train/val = {exc['by_split'].get('train',0):,}/{exc['by_split'].get('val',0):,}；按分区：`{json.dumps(exc['by_partition'], ensure_ascii=False)}`）。它们只保留在 `qa_*` 中，供 E5 程序执行器使用；**不在 native_count、不在 K-shot count/exist 类别**。")
    lines.append(f"- 补生成：{stats['native_count']['augmented']['rows']:,} 条，native-train 每图恒 2 条（1 count + 1 exist），随机种子 {stats['count_augmentation']['seed']}；按 op：{json.dumps(stats['native_count']['augmented']['by_answer_type'], ensure_ascii=False)}。")
    lines.append("- 条件只允许 global / size / material（CLEVR 非目标属性），不含 color/shape/spatial；答案由 scene graph 精确计算。问题模板与逐条样例见 `native_count.jsonl`，条件/op 计数见 `stats.json`。")
    lines.append("- 断言：native_count 中不允许非 exist 的 boolean 答案；存在性行必须含 exist 程序，count 行必须是数字答案 + count 程序。该断言在 verify_datasets.py 中逐行检查。")
    lines.append("")
    if ks:
        lines.append("## 6. K-shot 支持集与确定性 episodes（仅 support split）")
        lines.append("")
        scp = ks["support_count_pool"]
        lines.append(f"- `support_count_pool.jsonl`：**{scp['rows']:,}** 条 = support 现有 count/exist **{scp['existing']:,}** 条 + 新补 **{scp['augmented']:,}** 条（每 support 图 1 count + 1 exist）。现有 count-only 中 support 的 {scp['skipped_count_comparisons']} 道计数比较题仍保留在 `qa_support.jsonl`，但不进入 count/exist 支持池。")
        lines.append("- 该支持池是**为 K-shot 单独补的可复现支持池**，与 native-train 的 D 增强（`native_count.jsonl`）分开计数、分开文件；不改 split、不改 native_count、不引入新图像下载。")
        lines.append("- 生成条件只允许 global / size / material（非目标属性），不含 color/shape/spatial 监督；现有行是真实数值 count 或真实 exist。")
        lines.append("")
        lines.append("| 能力 | 类别/单位 | 类别数 | K=1 | K=2 | K=4 | K=8 | K=16 |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        cap_desc = {
            "color": "8 色 / 物体",
            "shape": "3 形状 / 物体",
            "spatial": "4 个 2-bit 模式 / 有序对",
            "count": "count 0–10 + exist no/yes / 问题",
        }
        for cap in ("color", "shape", "spatial", "count"):
            ncls = len(ks["class_availability"][cap])
            counts = ks["episode_sample_counts"][cap]
            lines.append(f"| {cap} | {cap_desc[cap]} | {ncls} | " + " | ".join(f"{counts[str(K)]:,}" for K in ks["K_values"]) + " |")
        lines.append("")
        lines.append(f"- 文件：`k_shot_episodes.jsonl`（{ks['n_episodes']} 个 episode）、`k_shot_protocol.json`（协议/类别定义/采样算法/可用量）。")
        lines.append(f"- 协议：seeds={ks['seeds']}，K={ks['K_values']}，Kmax={ks['Kmax']}；每个 episode 按能力×类别分层、**每图至多一个样本**，K=1/2/4/8 是同一 capability+seed 的 K=16 按类前缀（嵌套）；没有静默过采样。")
        lines.append("- `k_shot_episodes.jsonl` 每行字段：`episode_id/capability/seed/K/Kmax/unit/n_classes/n_samples/nested_with_Kmax/shortfall_classes/samples_by_class`；样本含 image_index、box（color/shape）、ordered-pair boxes/labels（spatial）或 question/answer/program/query（count/exist）。")
        lines.append(f"- shortfall：{len(ks['shortfalls'])} 个（若某类不足，保留真实可用数并在协议中记录；当前为 {len(ks['shortfalls'])}）。")
        lines.append("- 空间类别的 4 个模式为 left/right × front/behind 各取一个（有效 4-bit 模式仅 4 个）；`count` 能力的 13 个类别是 count:0..10 与 exist:no/yes。")
        lines.append("- 使用边界：K-shot 仅用于**非本域能力**；support 与 native-train/probe/meta-train/val 按图像隔离。K=0 表示空支持集（zero-shot），不列 episode。")
    else:
        lines.append("## 6. K-shot 支持集与确定性 episodes（尚未生成）")
        lines.append("")
        lines.append("- K-shot 支持池/episodes 尚未生成；生成后本报告会更新。")
    lines.append("")
    lines.append("## 7. 派生近似框与预览")
    lines.append("")
    bd = stats["boxes"]["derivation"]
    lines.append("- 方法：由 CLEVR scene graph 的 `pixel_coords`（中心+深度）、`size`、`shape` 推导近似框；**derived boxes，非 GT bbox**。")
    lines.append(f"- 公式：`half = focal_px * size_scale * shape_half_factor * global_margin / depth`；box = 中心±half，裁剪到图像。focal_px={bd['focal_px']}，shape_half_factor={bd['shape_half_factor']}，global_margin={bd['global_margin']}，min_half_px={bd['min_half_px']}。")
    lines.append("- 相机内参：按官方 base_scene（Blender 2.77 默认 35mm 镜头 / 32mm 传感器，480×320）推 focal≈525 px；未从 .blend 直接解析，按 visual check 校准。")
    lines.append("- 覆盖：全部 train+val 图像；物体数、中心/范围检查见 `stats.json`。")
    clipped = stats["boxes"]["clipped_boxes"]
    total_objects = stats["boxes"]["total_objects"]
    lines.append(f"- 边界裁剪披露：{clipped:,} / {total_objects:,} 个物体框（约 {100.0*clipped/total_objects:.2f}%）被图像边界裁剪——物体/框超出画面时按 `[0,480]×[0,320]` clip，裁剪后框仍在界内；这不是漏标，也不是框心偏移。")
    lines.append("- 额外独立抽检（Lead，2026-12-17）：train 0/1/40000、val 5000 共 4 张，目视框能完整包住物体、无明显漏/偏（少量余量/背景）；Lead 侧样图在 `temp_work/clevr_samples/boxes_*.png`，不是本报告最终 12 张预览。")
    lines.append("- 预览图（相对本文件）：")
    prev_dir = preview_dir
    if prev_dir.exists():
        sheet = prev_dir / "derived_boxes_contact_sheet.png"
        if sheet.exists():
            lines.append("")
            lines.append(f"![derived boxes contact sheet（12 张图像；洋红框为 derived boxes，非 GT）](../{sheet.relative_to(PROJECT_ROOT)})")
            lines.append("")
        indiv = sorted(prev_dir.glob("boxes_*.png"))
        if indiv:
            lines.append("个别样例（嵌入；其余可点击查看）：")
            lines.append("")
            for p in indiv[:2]:
                lines.append(f"![{p.stem}](../{p.relative_to(PROJECT_ROOT)})")
                lines.append("")
        for p in sorted(prev_dir.glob("*.png")):
            lines.append(f"  - [{p.name}](../{p.relative_to(PROJECT_ROOT)})")
        if bc:
            lines.append("")
            lines.append(f"- 程序检查（box_check.json）：n_images={bc.get('n_images')}，all_boxes_in_bounds={bc.get('all_boxes_in_bounds')}，all_centers_in_boxes={bc.get('all_centers_in_boxes')}。")
            lines.append(f"- 人工核对：**{bc.get('manual_visual_check','pending')}**；记录：{bc.get('manual_notes') or '（尚未填写）'}")
            if bc.get("full_extraction_verified"):
                lines.append(f"- 全量解压确认：这 12 张源图均存在于 `{bc.get('full_image_root')}`（box_check.full_extraction_verified=true）。")
            if bc.get("preview_source_hash_match"):
                lines.append("- 源图一致性：这 12 张源图的 sha256 与全量解压目录中的对应文件一致（box_check.preview_source_hash_match=true）。")
            lines.append(f"- 详细：[preview/box_check.json](../{ (prev_dir / 'box_check.json').relative_to(PROJECT_ROOT) })")
    else:
        lines.append("  - 预览图尚未生成（等 CLEVR 图像解压后由 `scripts/preview_dataset.py` 生成）。")
    lines.append("")
    lines.append("## 8. 已知限制与需确认点")
    lines.append("")
    if bc and bc.get("manual_visual_check") == "performed":
        lines.append(f"1. **derived boxes 是近似框**，不是官方 GT；可能包含背景或轻微偏大/偏小。已对 {bc.get('n_images')} 张 train/val 图像做人工可视化核对（见预览、`preview/box_check.json` 与上方记录）。")
    else:
        lines.append("1. **derived boxes 是近似框**，不是官方 GT；可能包含背景或轻微偏大/偏小。人工核对尚未记录，不得声称已核对。")
    lines.append("2. **size/material 是 oracle 上下文**，不进入四能力分数；如果只保留四能力模块，样本过少（见 docs/10）。")
    lines.append("3. **spatial-only 问题极少**（train 24 / val 2）；C 的 E1 原生评测必须使用 scene-graph pair-level 标签，不能只看 spatial-only QA。")
    lines.append("4. probe 图像在 QA 文件中有官方答案，但按协议只作为无标注蒸馏池；提供 `probe_images.jsonl` 与无答案 `probe_queries_unalabeled.jsonl`。")
    lines.append("5. 不使用官方 test；CoGenT 图像未下载（OOD 后续）；CountBench/FSC-147/VG/PSG 未下载（外部效度后续）。")
    lines.append(f"6. 有 {stats['boxes']['clipped_boxes']:,} 个物体框被图像边界裁剪（物体/框越界后 clip），裁剪后仍在界内，不是漏标；下游使用框时应知道部分框只覆盖可见部分。")
    if confirmation:
        lines.append("7. 数据集已由用户确认并锁定（2026-12-18；记录 `manifests/datasets/user_confirmation.json`）；不再改数据口径。")
    else:
        lines.append("7. 数据集待用户确认；确认前不改数据口径。")
    lines.append("")
    lines.append("## 9. 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("cd ADTL")
    lines.append("# 1) 用已提取的标注生成全部派生数据（不等图像）")
    lines.append(".venv/bin/python scripts/prepare_datasets.py --no-manifest")
    lines.append("# K-shot 可从已生成派生数据单独重建（不改 split）")
    lines.append(".venv/bin/python scripts/prepare_datasets.py --k-shot-only")
    lines.append("# 2) 解压 CLEVR train/val 图像后，生成预览并人工检查")
    lines.append(".venv/bin/python scripts/preview_dataset.py")
    lines.append("# 3) 生成文件清单（含派生文件 sha256）")
    lines.append(".venv/bin/python scripts/prepare_datasets.py --skip-data --write-manifest")
    lines.append("# 4) 校验")
    lines.append(".venv/bin/python scripts/verify_datasets.py")
    lines.append("# 5) 用当前 stats/校验结果重写报告")
    lines.append(".venv/bin/python scripts/prepare_datasets.py --skip-data --write-report")
    lines.append("```")
    lines.append("")
    lines.append("## 10. 校验结果" if final_ready else "## 10. 校验结果（草稿：初步自检，非最终）")
    lines.append("")
    if verify:
        prefix = "" if final_ready else "初步自检（全量图像/manifest/preview 完整校验尚未运行）："
        lines.append(f"- {prefix}校验脚本：`scripts/verify_datasets.py`；exit code={verify.get('exit_code')}；生成时间={verify.get('generated_at')}。")
        lines.append("- 摘要：`" + json.dumps(verify.get("summary", {}), ensure_ascii=False) + "`。")
        for name, ok in verify.get("checks", {}).items():
            lines.append(f"  - {'PASS' if ok else 'FAIL'} `{name}`")
        if final_ready:
            lines.append("- 完整日志：`logs/dataset_verify.log`、`logs/dataset_verify.json`。")
        else:
            lines.append("- 初步自检日志：`logs/dataset_verify_prelim.log`、`logs/dataset_verify.json`；最终日志尚未生成。")
    else:
        lines.append("- **校验尚未运行**；最终以 `scripts/verify_datasets.py` 的 exit code 和 `logs/dataset_verify.json` 为准。")
    lines.append("")
    if confirmation:
        lines.append("## 11. 用户确认记录")
        lines.append("")
        lines.append(f"> **已确认并锁定**：2026-12-18，用户回复“{confirmation.get('user_message', '')}”（按上下文解释为“可以”），接受以下六点；记录见 `manifests/datasets/user_confirmation.json`。")
        lines.append("")
    else:
        lines.append("## 11. 需要用户确认")
        lines.append("")
    lines.append("1. **主基准**：使用 CLEVR v1.0 train/val（官方 test 无答案，不用）；只剔除 size/material 答案题，size/material 作为非目标 oracle 上下文、不进入四能力分数。")
    lines.append("2. **切分边界**：native-train/support/probe/meta-train 与 val-dev/val-test 的区间和互斥规则；本域自训只用 native-train，K-shot 用 support。")
    lines.append("3. **本域标签与 D 增强**：颜色/形状物体级、空间 4-bit 有序对、count/exist；native_count 仅数值 count + 真实 exist，计数比较题仅保留在 QA；D 增强每 native-train 图像 2 条（1 count + 1 exist），仅 size/material/global 条件。")
    lines.append("4. **K-shot**：接受独立 `support_count_pool` 与确定性 episodes（K=1/2/4/8/16、seeds 0–4、按类分层、episode 内图像不重复、K 嵌套、无 shortfall）；仅 support split、不改 split/native_count。")
    if final_ready:
        lines.append("5. **派生框**：接受 derived boxes（非 GT bbox）与 12 张预览；全量图像来源已核对（见 §7 与 §10 校验结果）。")
    else:
        lines.append("5. **派生框**：接受 derived boxes（非 GT bbox）与 12 张预览；全量图像来源尚未核对（当前为草稿状态）。")
    if confirmation:
        lines.append("6. **状态**：✅ **已确认并锁定**（2026-12-18，用户回复“ky”= 可以）；后续如需修改切分/标签，须用户再次确认。")
    else:
        lines.append("6. **状态**：以上确认前，数据集保持“待用户确认”，不切换数据口径。")
    lines.append("")
    lines.append("## 12. 文件清单")
    lines.append("")
    lines.append("关键文件（均在 `datasets/derived/clevr_capability/`）：")
    lines.append("")
    for fname, descrip in [
        ("splits.json", "split 图像索引/文件名/题量/R(t)"),
        ("qa_train.jsonl / qa_val.jsonl", "基准 QA（保留题，含 program/R/answer/partition）"),
        ("qa_native_train.jsonl / qa_support.jsonl / qa_meta_train.jsonl / qa_val_dev.jsonl / qa_val_test.jsonl", "按 split 的 QA 子集"),
        ("native_color.jsonl / native_shape.jsonl / native_spatial.jsonl", "本域物体/对级标签"),
        ("native_count.jsonl", "D count/exist 训练数据（现有+增强；不含计数比较题）"),
        ("support_count_pool.jsonl", "K-shot 专用 support count/exist 支持池（与 native_count 分开）"),
        ("k_shot_episodes.jsonl / k_shot_protocol.json", "K=1/2/4/8/16、seeds 0–4 的确定性分层嵌套 episodes 与协议"),
        ("derived_boxes.jsonl", "全部图像物体的 derived boxes 与属性"),
        ("probe_images.jsonl / probe_queries_unalabeled.jsonl", "probe 图像清单与无答案查询"),
        ("stats.json / box_derivation.json", "本次统计与框推导参数"),
        ("preview/", "框可视化与 box_check.json"),
    ]:
        lines.append(f"- `{fname}`：{descrip}。")
    lines.append("")
    lines.append("**关联文档** → [10_模型复用统一接口与数据方案.md](10_模型复用统一接口与数据方案.md)")
    lines.append("")
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {report}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata-root", type=Path, default=DEFAULT_META)
    ap.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--no-manifest", action="store_true", help="generate data only")
    ap.add_argument("--write-manifest", action="store_true", help="write manifest after data generation (default if not --no-manifest)")
    ap.add_argument("--skip-data", action="store_true", help="do not regenerate data; use existing stats.json")
    ap.add_argument("--k-shot-only", action="store_true", help="only (re)build support_count_pool + K-shot episodes from existing derived data")
    ap.add_argument("--write-report", action="store_true", help="write docs/11 from stats (and verify summary if present)")
    args = ap.parse_args()
    if args.k_shot_only:
        stats_path = args.out / "stats.json"
        if not stats_path.exists():
            raise SystemExit(f"missing {stats_path}; run without --k-shot-only first")
        stats = json.loads(stats_path.read_text())
        stats = generate_k_shot(args, stats)
        if args.write_manifest:
            write_manifest(args, stats)
        if args.write_report:
            write_report(args, stats)
        return 0
    if args.skip_data:
        stats_path = args.out / "stats.json"
        if not stats_path.exists():
            raise SystemExit(f"missing {stats_path}; run without --skip-data first")
        stats = json.loads(stats_path.read_text())
        if args.write_manifest:
            write_manifest(args, stats)
        if args.write_report:
            write_report(args, stats)
        return 0
    # write-manifest defaults to on for normal generation unless --no-manifest.
    if args.no_manifest:
        args.write_manifest = False
    else:
        # preserve explicit --write-manifest; default true
        args.write_manifest = True if not args.write_manifest else args.write_manifest
    build(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
