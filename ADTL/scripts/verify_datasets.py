#!/usr/bin/env python3
"""Verify ADTL CLEVR-derived datasets against official metadata and the manifest.

Exit code 0 means every check passed.  A machine-readable summary is written
to logs/dataset_verify.json; a human-readable log is written to
logs/dataset_verify.log by the caller (or by tee).

This script re-counts the critical quantities from the official CLEVR
questions/scenes (used as the authority), validates the derived files
structurally, checks derived-box coverage, checks D augmentation, checks that
extracted images are present, and verifies every manifest sha256.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import ijson

# Reuse only schema/policy constants from the generator.  All verification
# counting below is implemented independently from the official metadata.
from prepare_datasets import (
    ALLOWED_ANSWERS,
    BAD_ANSWERS,
    BOX_GLOBAL_MARGIN,
    CAP_MODULES,
    CAP_ORDER,
    COLOR_ORDER,
    COUNT_EXIST_CLASSES,
    EXISTENCE_ORDER,
    FOCAL_PX,
    IMAGE_H,
    IMAGE_W,
    KSHOT_KMAX,
    KSHOT_K_VALUES,
    KSHOT_SEEDS,
    RELATION_ORDER,
    SHAPE_HALF_FACTOR,
    SHAPE_ORDER,
    SPATIAL_CLASSES,
    SPLIT_BY_SPLIT,
    SPLIT_POLICY,
    answer_type,
    capabilities_of,
    count_exist_type,
    partition_of,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "datasets/derived/clevr_capability"
DEFAULT_MANIFEST = PROJECT_ROOT / "manifests/datasets/dataset_manifest.json"
DEFAULT_META = PROJECT_ROOT / "datasets/clevr_no_images/CLEVR_v1.0"
DEFAULT_IMAGES = PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0/images"
DEFAULT_LOG = PROJECT_ROOT / "logs/dataset_verify.json"

# The official v1.0 facts we are contracted to preserve after filtering.
EXPECTED_QUANTITIES = {
    "original": {"train": 699989, "val": 149991},
    "kept": {"train": 574230, "val": 123074},
    "all4": {"train": 110375, "val": 23888},
    "count_only": {"train": 2256, "val": 497},
    "spatial_only": {"train": 24, "val": 2},
    "count_comparison": {"train": 245, "val": 49},
}


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_lines(path: Path) -> int:
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def answer_id_check(ans: str) -> bool:
    if ans in COLOR_ORDER:
        return True
    if ans in SHAPE_ORDER:
        return True
    if ans in EXISTENCE_ORDER:
        return True
    if ans.isdigit() and 0 <= int(ans) <= 10:
        return True
    return False


class Verifier:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out = args.out
        self.checks: collections.OrderedDict[str, bool] = collections.OrderedDict()
        self.errors: list[str] = []
        self.summary: dict = {}
        self.stats = json.loads((self.out / "stats.json").read_text()) if (self.out / "stats.json").exists() else {}
        self.splits = json.loads((self.out / "splits.json").read_text()) if (self.out / "splits.json").exists() else {}

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks[name] = bool(ok)
        if not ok:
            self.errors.append(f"{name}: {detail}")
            print(f"FAIL {name}: {detail}", flush=True)
        else:
            print(f"PASS {name}", flush=True)
        return bool(ok)

    # ------------------------------------------------------------------
    def run(self) -> int:
        t0 = time.time()
        required = [
            "splits.json", "qa_train.jsonl", "qa_val.jsonl",
            "qa_native_train.jsonl", "qa_support.jsonl", "qa_meta_train.jsonl",
            "qa_val_dev.jsonl", "qa_val_test.jsonl",
            "probe_images.jsonl", "probe_queries_unalabeled.jsonl",
            "native_color.jsonl", "native_shape.jsonl",
            "native_spatial.jsonl", "native_count.jsonl",
            "derived_boxes.jsonl", "stats.json", "box_derivation.json",
            "support_count_pool.jsonl", "k_shot_episodes.jsonl", "k_shot_protocol.json",
        ]
        missing = [f for f in required if not (self.out / f).exists()]
        self.check("required_files_exist", not missing, f"missing={missing}")

        if missing:
            self.finish(t0)
            return 1

        self.verify_source_questions()
        self.verify_splits_and_scenes()
        self.verify_qa_files()
        self.verify_probe()
        self.verify_native_labels()
        self.verify_boxes_and_d_augmentation()
        self.verify_k_shot()
        if not self.args.skip_manifest:
            self.verify_manifest()
        if not self.args.skip_images:
            self.verify_images()
        if not self.args.skip_preview:
            self.verify_preview()
        self.verify_stats_consistency()
        self.finish(t0)
        return 0 if all(self.checks.values()) else 1

    # ------------------------------------------------------------------
    def verify_source_questions(self) -> None:
        print("[verify] recomputing QA counts from official questions ...", flush=True)
        exp = {
            s: {"original": 0, "kept": 0, "dropped": 0, "all4": 0, "count_only": 0, "spatial_only": 0,
                "empty_R": 0, "partitions": collections.Counter(), "R": collections.Counter(),
                "answer_types": collections.Counter(), "comparison": 0,
                "comparison_partitions": collections.Counter(),
                "count_exist_existing": collections.Counter(),
                "count_exist_existing_partitions": collections.Counter()}
            for s in ("train", "val")
        }
        for split in ("train", "val"):
            qpath = self.args.metadata_root / "questions" / f"CLEVR_{split}_questions.json"
            with open(qpath, "rb") as f:
                for q in ijson.items(f, "questions.item"):
                    d = exp[split]
                    d["original"] += 1
                    ans = q["answer"]
                    if ans in BAD_ANSWERS:
                        d["dropped"] += 1
                        continue
                    if not answer_id_check(ans):
                        raise RuntimeError(f"unexpected answer {ans!r}")
                    d["kept"] += 1
                    part = partition_of(split, q["image_index"])
                    d["partitions"][part] += 1
                    caps = capabilities_of(q["program"])
                    d["R"]["+".join(caps)] += 1
                    d["answer_types"][answer_type(ans)] += 1
                    if caps == ["color", "shape", "spatial", "count"]:
                        d["all4"] += 1
                    if caps == ["count"]:
                        d["count_only"] += 1
                        etype = count_exist_type(q["program"], ans)
                        if etype is None:
                            d["comparison"] += 1
                            d["comparison_partitions"][part] += 1
                        else:
                            d["count_exist_existing"][etype] += 1
                            d["count_exist_existing_partitions"][part] += 1
                    if caps == ["spatial"]:
                        d["spatial_only"] += 1
                    if not caps:
                        d["empty_R"] += 1
            self.check(f"source_{split}_facts", all([
                d["original"] == EXPECTED_QUANTITIES["original"][split],
                d["kept"] == EXPECTED_QUANTITIES["kept"][split],
                d["all4"] == EXPECTED_QUANTITIES["all4"][split],
                d["count_only"] == EXPECTED_QUANTITIES["count_only"][split],
                d["spatial_only"] == EXPECTED_QUANTITIES["spatial_only"][split],
                d["empty_R"] == 0,
                d["comparison"] == EXPECTED_QUANTITIES["count_comparison"][split],
            ]), f"got=({d['original']},{d['kept']},{d['all4']},{d['count_only']},{d['spatial_only']},{d['empty_R']},comparison={d['comparison']})")
        self.source_q = exp
        # compare generator stats
        stats = self.stats
        self.check("stats_qa_filter_matches_source", all(
            stats.get("qa_filter", {}).get(s, {}).get("original") == exp[s]["original"]
            and stats.get("qa_filter", {}).get(s, {}).get("kept") == exp[s]["kept"]
            and stats.get("qa_filter", {}).get(s, {}).get("dropped_size_material_answer") == exp[s]["dropped"]
            for s in ("train", "val")
        ), "stats.qa_filter differs")
        # stats splits per-partition questions
        ok = True
        details = []
        for part, _s, _lo, _hi in SPLIT_POLICY:
            want = exp["train" if _s == "train" else "val"]["partitions"].get(part, 0)
            got = stats.get("splits", {}).get(part, {}).get("n_questions")
            if want != got:
                ok = False
                details.append(f"{part}: want {want}, got {got}")
        self.check("stats_partition_question_counts", ok, "; ".join(details))
        # Native count/exist existing labels exclude count-comparison questions;
        # keep split/partition counts in sync with the generator stats.
        exp_existing_by_type = collections.Counter()
        exp_existing_by_part = collections.Counter()
        exp_comparison_by_part = collections.Counter()
        exp_comparison_by_split = collections.Counter()
        for s in ("train", "val"):
            exp_existing_by_type.update(exp[s]["count_exist_existing"])
            exp_existing_by_part.update(exp[s]["count_exist_existing_partitions"])
            exp_comparison_by_part.update(exp[s]["comparison_partitions"])
            exp_comparison_by_split[s] = exp[s]["comparison"]
        self.expected_native_existing = {
            "rows": sum(exp_existing_by_type.values()),
            "by_answer_type": dict(exp_existing_by_type),
            "by_partition": dict(exp_existing_by_part),
        }
        self.expected_comparison = {
            "rows": sum(exp_comparison_by_split.values()),
            "by_split": dict(exp_comparison_by_split),
            "by_partition": dict(exp_comparison_by_part),
        }
        sb = stats.get("native_count", {}).get("existing", {})
        self.check("stats_native_count_existing_matches_source",
                   sb.get("rows") == self.expected_native_existing["rows"]
                   and sb.get("by_answer_type") == self.expected_native_existing["by_answer_type"]
                   and sb.get("by_partition") == self.expected_native_existing["by_partition"],
                   f"stats={sb} expected={self.expected_native_existing}")
        se = sb.get("excluded_count_comparisons", {})
        self.check("stats_count_comparison_excluded_matches_source",
                   se.get("rows") == self.expected_comparison["rows"]
                   and se.get("by_split") == self.expected_comparison["by_split"]
                   and se.get("by_partition") == self.expected_comparison["by_partition"],
                   f"stats={se} expected={self.expected_comparison}")

    # ------------------------------------------------------------------
    def verify_splits_and_scenes(self) -> None:
        print("[verify] recomputing scene counts from official scenes ...", flush=True)
        exp_images = {name: [] for name, _s, _lo, _hi in SPLIT_POLICY}
        exp_nobjects = {}
        exp_objects = collections.Counter()
        exp_pairs = collections.Counter()
        exp_questions_by_split = collections.Counter()
        for split in ("train", "val"):
            spath = self.args.metadata_root / "scenes" / f"CLEVR_{split}_scenes.json"
            with open(spath, "rb") as f:
                for scene in ijson.items(f, "scenes.item"):
                    idx = scene["image_index"]
                    part = partition_of(split, idx)
                    k = len(scene["objects"])
                    exp_images[part].append(idx)
                    exp_nobjects[(split, idx)] = k
                    exp_objects[part] += k
                    exp_pairs[part] += k * (k - 1)
                    exp_questions_by_split[split] += 1
        for part, _s, lo, hi in SPLIT_POLICY:
            self.check(f"source_split_{part}", sorted(exp_images[part]) == list(range(lo, hi)),
                       f"expected [{lo},{hi}), got {len(exp_images[part])}")
        # disjoint
        self.check("source_images_unique", len(exp_nobjects) == len(set(exp_nobjects)) == 85000)
        # splits.json agrees with source
        ok = True
        det = []
        for part, s, lo, hi in SPLIT_POLICY:
            got = self.splits.get("splits", {}).get(part, {})
            if got.get("n_images") != hi - lo or got.get("n_objects") != exp_objects[part] or got.get("n_ordered_pairs") != exp_pairs[part]:
                ok = False
                det.append(f"{part}: images={got.get('n_images')} objects={got.get('n_objects')} pairs={got.get('n_ordered_pairs')}")
            if got.get("image_indices") != list(range(lo, hi)):
                ok = False
                det.append(f"{part}: image_indices not contiguous")
            want_files = [f"CLEVR_{s}_{i:06d}.png" for i in range(lo, hi)]
            if got.get("image_filenames") != want_files:
                ok = False
                det.append(f"{part}: filenames mismatch")
        self.check("splits_json_matches_source", ok, "; ".join(det))
        self.exp_images = exp_images
        self.exp_nobjects = exp_nobjects
        self.exp_objects = exp_objects
        self.exp_pairs = exp_pairs
        # object/pair stats files
        self.check("stats_scene_counts", all(
            self.stats.get("splits", {}).get(part, {}).get("n_objects") == exp_objects[part]
            and self.stats.get("splits", {}).get(part, {}).get("n_ordered_pairs") == exp_pairs[part]
            and self.stats.get("splits", {}).get(part, {}).get("n_images") == len(exp_images[part])
            for part, _s, _lo, _hi in SPLIT_POLICY
        ), "stats scene counts differ from source")

    # ------------------------------------------------------------------
    def verify_qa_files(self) -> None:
        print("[verify] validating QA JSONL files ...", flush=True)
        for split in ("train", "val"):
            path = self.out / f"qa_{split}.jsonl"
            seen_ids = set()
            counts = collections.Counter()
            rcounts = collections.Counter()
            atypes = collections.Counter()
            qa_comparisons = 0
            bad_rows = 0
            for row in iter_jsonl(path):
                if row.get("answer") in BAD_ANSWERS or not answer_id_check(row.get("answer", "")):
                    bad_rows += 1
                try:
                    part = partition_of(split, row["image_index"])
                except Exception:
                    bad_rows += 1
                    continue
                if row.get("partition") != part:
                    bad_rows += 1
                if row.get("id") in seen_ids:
                    bad_rows += 1
                seen_ids.add(row.get("id"))
                caps = capabilities_of(row.get("program", []))
                if row.get("R") != caps or row.get("capabilities") != caps:
                    bad_rows += 1
                if row.get("answer_type") != answer_type(row.get("answer", "")):
                    bad_rows += 1
                if caps == ["count"] and count_exist_type(row.get("program", []), row.get("answer", "")) is None:
                    qa_comparisons += 1
                if row.get("image_filename") != f"CLEVR_{split}_{row['image_index']:06d}.png":
                    bad_rows += 1
                counts[part] += 1
                rcounts["+".join(caps)] += 1
                atypes[row.get("answer_type")] += 1
            exp = self.source_q[split]
            self.check(f"qa_{split}_rows_and_ids", len(seen_ids) == sum(counts.values()) == exp["kept"] and bad_rows == 0,
                       f"rows={sum(counts.values())} unique_ids={len(seen_ids)} bad_rows={bad_rows} expected={exp['kept']}")
            self.check(f"qa_{split}_fact_breakdown", dict(counts) == dict(exp["partitions"]) and dict(rcounts) == dict(exp["R"]) and dict(atypes) == dict(exp["answer_types"]),
                       f"partitions/rcounts/atypes differ from source")
            self.check(f"qa_{split}_keeps_count_comparisons", qa_comparisons == self.expected_comparison["by_split"].get(split, 0),
                       f"qa_comparisons={qa_comparisons} expected={self.expected_comparison['by_split'].get(split, 0)}")
        # per-partition files exist and have the expected number of rows (QA subsets)
        expected_parts = {
            "qa_native_train": ("train", "native-train"),
            "qa_support": ("train", "support"),
            "qa_meta_train": ("train", "meta-train"),
            "qa_val_dev": ("val", "val-dev"),
            "qa_val_test": ("val", "val-test"),
        }
        ok = True
        det = []
        for fname, (split, part) in expected_parts.items():
            n = count_lines(self.out / f"{fname}.jsonl")
            want = self.source_q[split]["partitions"].get(part, 0)
            if n != want:
                ok = False
                det.append(f"{fname}: {n} != {want}")
        self.check("qa_partition_files_counts", ok, "; ".join(det))

    # ------------------------------------------------------------------
    def verify_probe(self) -> None:
        print("[verify] checking probe files ...", flush=True)
        probe = list(iter_jsonl(self.out / "probe_images.jsonl"))
        self.check("probe_images_count", len(probe) == 1024, f"got {len(probe)}")
        self.check("probe_images_range", all(45000 <= r.get("image_index", -1) < 46024 for r in probe)
                   and len({r["image_index"] for r in probe}) == 1024, "probe image indices invalid")
        self.check("probe_images_no_labels", all("color" not in r and "shape" not in r and "answer" not in r for r in probe))
        unlab = list(iter_jsonl(self.out / "probe_queries_unalabeled.jsonl"))
        want = self.source_q["train"]["partitions"].get("probe", 0)
        self.check("probe_queries_count", len(unlab) == want, f"got {len(unlab)} want {want}")
        self.check("probe_queries_no_answer", all("answer" not in r and "answer_type" not in r and "answer_id" not in r for r in unlab))
        self.check("probe_queries_partition", all(r.get("partition") == "probe" for r in unlab))

    # ------------------------------------------------------------------
    def verify_native_labels(self) -> None:
        print("[verify] validating native labels ...", flush=True)
        p = self.out / "native_color.jsonl"
        rows = collections.Counter()
        classes = collections.Counter()
        bad = 0
        for r in iter_jsonl(p):
            part = r.get("partition")
            rows[part] += 1
            k = self.exp_nobjects.get((r.get("clevr_split"), r.get("image_index")), -1)
            if r.get("color") not in COLOR_ORDER or not (0 <= r.get("object_index", -1) < k):
                bad += 1
            classes[r.get("color")] += 1
        exp_rows = {part: self.exp_objects[part] for part, _s, _lo, _hi in SPLIT_POLICY}
        self.check("native_color_rows", dict(rows) == exp_rows and bad == 0, f"rows={dict(rows)} bad={bad}")
        self.check("native_color_classes", dict(classes) == self.stats.get("native_labels", {}).get("color", {}).get("class_counts"),
                   f"classes={dict(classes)}")

        p = self.out / "native_shape.jsonl"
        rows = collections.Counter()
        classes = collections.Counter()
        bad = 0
        for r in iter_jsonl(p):
            part = r.get("partition")
            rows[part] += 1
            split = r.get("clevr_split")
            k = self.exp_nobjects.get((split, r.get("image_index")), -1)
            if r.get("shape") not in SHAPE_ORDER or not (0 <= r.get("object_index", -1) < k):
                bad += 1
            classes[r.get("shape")] += 1
        self.check("native_shape_rows", dict(rows) == exp_rows and bad == 0, f"rows={dict(rows)} bad={bad}")
        self.check("native_shape_classes", dict(classes) == self.stats.get("native_labels", {}).get("shape", {}).get("class_counts"),
                   f"classes={dict(classes)}")

        p = self.out / "native_spatial.jsonl"
        rows = collections.Counter()
        true_counts = collections.Counter()
        bad = 0
        for r in iter_jsonl(p):
            part = r.get("partition")
            rows[part] += 1
            labs = r.get("labels")
            split = r.get("clevr_split")
            k = self.exp_nobjects.get((split, r.get("image_index")), -1)
            if not isinstance(labs, list) or len(labs) != 4 or any(b not in (0, 1) for b in labs) or sum(labs) != 2:
                bad += 1
            else:
                for rel, b in zip(RELATION_ORDER, labs):
                    if b:
                        true_counts[rel] += 1
            ri, ti = r.get("reference_index"), r.get("target_index")
            if not (isinstance(ri, int) and isinstance(ti, int) and 0 <= ri < k and 0 <= ti < k and ri != ti):
                bad += 1
        exp_pairs_all = {part: self.exp_pairs[part] for part, _s, _lo, _hi in SPLIT_POLICY}
        self.check("native_spatial_rows_and_2bit", dict(rows) == exp_pairs_all and bad == 0, f"rows={dict(rows)} bad={bad}")
        self.check("native_spatial_true_counts", dict(true_counts) == self.stats.get("native_labels", {}).get("spatial", {}).get("true_counts"),
                   f"true_counts={dict(true_counts)}")

    # ------------------------------------------------------------------
    def verify_boxes_and_d_augmentation(self) -> None:
        print("[verify] validating derived boxes and D augmentation ...", flush=True)
        boxes_by_part = collections.Counter()
        objects_by_part = collections.Counter()
        seen_images = set()
        bad = 0
        in_bounds = 0
        center_in = 0
        clipped = 0
        total_objects = 0
        native_attrs = {}
        support_attrs = {}
        for row in iter_jsonl(self.out / "derived_boxes.jsonl"):
            split = row.get("clevr_split")
            idx = row.get("image_index")
            part = row.get("partition")
            objs = row.get("objects", [])
            boxes_by_part[part] += 1
            if (split, idx) in seen_images:
                bad += 1
            seen_images.add((split, idx))
            k = self.exp_nobjects.get((split, idx), -1)
            if len(objs) != k:
                bad += 1
            objects_by_part[part] += len(objs)
            total_objects += len(objs)
            if part == "native-train":
                native_attrs[idx] = [(o.get("size"), o.get("material")) for o in objs]
            elif part == "support":
                support_attrs[idx] = [(o.get("size"), o.get("material")) for o in objs]
            for oi, o in enumerate(objs):
                b = o.get("box")
                if oi != o.get("object_index"):
                    bad += 1
                if not (isinstance(b, list) and len(b) == 4):
                    bad += 1
                    continue
                x1, y1, x2, y2 = b
                if 0 <= x1 <= x2 <= IMAGE_W and 0 <= y1 <= y2 <= IMAGE_H:
                    in_bounds += 1
                else:
                    bad += 1
                cx, cy = o.get("center_px", [-1, -1])
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    center_in += 1
                if x1 <= 0 or y1 <= 0 or x2 >= IMAGE_W or y2 >= IMAGE_H:
                    clipped += 1
        self.check("derived_boxes_all_images", seen_images == set(self.exp_nobjects.keys()) and bad == 0,
                   f"seen={len(seen_images)} expected={len(self.exp_nobjects)} bad={bad}")
        self.check("derived_boxes_object_counts", dict(objects_by_part) == {part: self.exp_objects[part] for part, _s, _lo, _hi in SPLIT_POLICY},
                   f"objects={dict(objects_by_part)}")
        self.check("derived_boxes_in_bounds_and_center", in_bounds == total_objects and center_in == total_objects,
                   f"in_bounds={in_bounds} center_in={center_in} total={total_objects}")
        stats_b = self.stats.get("boxes", {})
        self.check("boxes_stats_consistency", stats_b.get("total_objects") == total_objects
                   and stats_b.get("in_bounds") == in_bounds and stats_b.get("center_in_box") == center_in
                   and stats_b.get("clipped_boxes") == clipped,
                   f"stats={stats_b} actual total={total_objects} in_bounds={in_bounds} center={center_in} clipped={clipped}")

        # D native count: existing + augmented
        rows = collections.Counter()
        augmented_by_op = collections.Counter()
        aug_per_image = collections.defaultdict(collections.Counter)
        existing_by_type = collections.Counter()
        existing_by_part = collections.Counter()
        bad = 0
        for r in iter_jsonl(self.out / "native_count.jsonl"):
            src = r.get("source")
            rows[src] += 1
            part = r.get("partition")
            if src == "existing":
                etype = count_exist_type(r.get("program", []), r.get("answer", ""))
                if etype is None or r.get("answer_type") != etype or r.get("R") != ["count"] or not r.get("image_filename"):
                    bad += 1
                if r.get("answer") in EXISTENCE_ORDER and etype != "exist":
                    bad += 1
                if r.get("answer") not in ALLOWED_ANSWERS:
                    bad += 1
                existing_by_type[etype] += 1
                existing_by_part[part] += 1
            elif src == "augmented_scene_graph":
                op = r.get("answer_type")
                if op not in ("count", "exist") or part != "native-train":
                    bad += 1
                q = r.get("query") or {}
                filters = q.get("filters", {})
                if op != q.get("op") or not isinstance(filters, dict) or any(k not in ("size", "material") for k in filters):
                    bad += 1
                if any(v not in ("small", "large", "rubber", "metal") for v in filters.values()):
                    bad += 1
                augmented_by_op[op] += 1
                aug_per_image[r.get("image_index")][op] += 1
                # answer must match scene graph objects (via derived boxes)
                attrs = native_attrs.get(r.get("image_index"))
                if attrs is None:
                    bad += 1
                else:
                    n = sum(1 for (sz, mat) in attrs if all((sz if k == "size" else mat) == v for k, v in filters.items()))
                    want = str(n) if op == "count" else ("yes" if n > 0 else "no")
                    if r.get("answer") != want:
                        bad += 1
            else:
                bad += 1
        self.check("native_count_existing_and_augmented", rows.get("existing", 0) == self.stats.get("native_count", {}).get("existing", {}).get("rows")
                   and rows.get("augmented_scene_graph", 0) == self.stats.get("native_count", {}).get("augmented", {}).get("rows")
                   and bad == 0,
                   f"rows={dict(rows)} bad={bad}")
        self.check("native_count_existing_types_and_partitions",
                   dict(existing_by_type) == self.stats.get("native_count", {}).get("existing", {}).get("by_answer_type")
                   and dict(existing_by_part) == self.stats.get("native_count", {}).get("existing", {}).get("by_partition"),
                   f"types={dict(existing_by_type)} parts={dict(existing_by_part)}")
        self.check("native_count_no_boolean_without_exist",
                   all(r.get("answer_type") == "exist" for r in iter_jsonl(self.out / "native_count.jsonl")
                       if r.get("answer") in EXISTENCE_ORDER),
                   "found yes/no answer whose answer_type is not exist")
        self.support_attrs = support_attrs
        self.support_comparisons_expected = self.expected_comparison["by_partition"].get("support", 0)
        self.check("native_count_aug_per_image", len(aug_per_image) == 40000
                   and all(c["count"] == 1 and c["exist"] == 1 for c in aug_per_image.values()),
                   f"images={len(aug_per_image)}")
        self.check("native_count_aug_op_counts", dict(augmented_by_op) == {"count": 40000, "exist": 40000},
                   f"ops={dict(augmented_by_op)}")

    # ------------------------------------------------------------------
    def verify_k_shot(self) -> None:
        print("[verify] checking K-shot support pool and episodes ...", flush=True)
        pool = list(iter_jsonl(self.out / "support_count_pool.jsonl"))
        existing = [r for r in pool if r.get("source") == "existing"]
        augmented = [r for r in pool if r.get("source") == "augmented_support"]
        bad = 0
        pool_class_counts = collections.Counter()
        existing_types = collections.Counter()
        aug_types = collections.Counter()
        for r in pool:
            part = r.get("partition")
            if part != "support" or not (40000 <= r.get("image_index", -1) < 45000):
                bad += 1
            if r.get("split") != "train" or r.get("R") != ["count"] or r.get("capabilities") != ["count"]:
                bad += 1
            etype = count_exist_type(r.get("program", []), r.get("answer", ""))
            if etype is None or r.get("answer_type") != etype:
                bad += 1
            src = r.get("source")
            if src == "existing":
                existing_types[etype] += 1
                if not str(r.get("id", "")).startswith("support:existing:"):
                    bad += 1
            elif src == "augmented_support":
                aug_types[etype] += 1
                q = r.get("query") or {}
                filters = q.get("filters", {})
                if q.get("op") != etype or not isinstance(filters, dict):
                    bad += 1
                if any(k not in ("size", "material") for k in filters):
                    bad += 1
                if any(v not in ("small", "large", "rubber", "metal") for v in filters.values()):
                    bad += 1
                attrs = self.support_attrs.get(r.get("image_index"))
                if attrs is None:
                    bad += 1
                else:
                    n = sum(1 for (sz, mat) in attrs if all((sz if k == "size" else mat) == v for k, v in filters.items()))
                    want = str(n) if etype == "count" else ("yes" if n > 0 else "no")
                    if r.get("answer") != want:
                        bad += 1
            else:
                bad += 1
            if etype and r.get("answer_type") == etype:
                pool_class_counts[f"{etype}:{r.get('answer')}"] += 1
        ks = self.stats.get("k_shot", {})
        scp = ks.get("support_count_pool", {})
        self.check("k_shot_support_pool_rows",
                   len(pool) == scp.get("rows") and len(existing) == scp.get("existing")
                   and len(augmented) == scp.get("augmented") and bad == 0,
                   f"rows={len(pool)} existing={len(existing)} augmented={len(augmented)} bad={bad} stats={scp}")
        self.check("k_shot_support_pool_types",
                   dict(existing_types) == {"exist": 64, "count": 80}
                   and dict(aug_types) == {"count": 5000, "exist": 5000},
                   f"existing={dict(existing_types)} augmented={dict(aug_types)}")
        self.check("k_shot_support_pool_class_counts",
                   dict(pool_class_counts) == scp.get("class_counts"),
                   f"actual={dict(pool_class_counts)} stats={scp.get('class_counts')}")
        self.check("k_shot_support_pool_comparison_exclusion",
                   scp.get("skipped_count_comparisons") == self.support_comparisons_expected,
                   f"skipped={scp.get('skipped_count_comparisons')} expected={self.support_comparisons_expected}")
        # comparison questions must still be present in qa_support
        qa_support_comparisons = 0
        for r in iter_jsonl(self.out / "qa_support.jsonl"):
            if r.get("R") == ["count"] and count_exist_type(r.get("program", []), r.get("answer", "")) is None:
                qa_support_comparisons += 1
        self.check("qa_support_keeps_count_comparisons",
                   qa_support_comparisons == self.support_comparisons_expected,
                   f"qa_support_comparisons={qa_support_comparisons} expected={self.support_comparisons_expected}")

        protocol = json.loads((self.out / "k_shot_protocol.json").read_text())
        episodes = list(iter_jsonl(self.out / "k_shot_episodes.jsonl"))
        expected_classes = {"color": COLOR_ORDER, "shape": SHAPE_ORDER,
                            "spatial": SPATIAL_CLASSES, "count": COUNT_EXIST_CLASSES}
        caps_expected = set(expected_classes)
        self.check("k_shot_episode_count",
                   len(episodes) == protocol.get("n_episodes") == ks.get("n_episodes") == 100,
                   f"episodes={len(episodes)} protocol={protocol.get('n_episodes')} stats={ks.get('n_episodes')}")
        self.check("k_shot_protocol_seeds_K",
                   protocol.get("seeds") == KSHOT_SEEDS and protocol.get("K_values") == KSHOT_K_VALUES
                   and protocol.get("Kmax") == KSHOT_KMAX,
                   f"seeds={protocol.get('seeds')} K={protocol.get('K_values')} Kmax={protocol.get('Kmax')}")
        # protocol class definitions agree with the schema constants
        cok = True
        for cap, classes in expected_classes.items():
            cok = cok and protocol.get("capabilities", {}).get(cap, {}).get("classes") == classes
        self.check("k_shot_protocol_classes", cok, "protocol capability classes differ from schema")
        eps_by_key = {(e.get("capability"), e.get("seed"), e.get("K")): e for e in episodes}
        all_combos = {(cap, seed, K) for cap in caps_expected for seed in KSHOT_SEEDS for K in KSHOT_K_VALUES}
        self.check("k_shot_episode_combos", set(eps_by_key) == all_combos and len(eps_by_key) == len(episodes),
                   f"missing={sorted(all_combos - set(eps_by_key))[:5]} extra={sorted(set(eps_by_key) - all_combos)[:5]}")
        shortfall_map = {}
        for s in protocol.get("shortfalls", []):
            for cls, n in s.get("classes", {}).items():
                shortfall_map[(s.get("episode_id"), cls)] = n
        actual_shortfalls = 0
        bad_samples = 0
        bad_episodes = 0
        actual_counts = {cap: {str(K): set() for K in KSHOT_K_VALUES} for cap in caps_expected}
        for ep in episodes:
            cap, seed, K = ep.get("capability"), ep.get("seed"), ep.get("K")
            classes = expected_classes.get(cap, [])
            sbc = ep.get("samples_by_class", {})
            if set(sbc) != set(classes):
                bad_episodes += 1
            for cls in classes:
                vs = sbc.get(cls, [])
                if len(vs) < K:
                    actual_shortfalls += 1
                    if (ep.get("episode_id"), cls) not in shortfall_map:
                        bad_episodes += 1
                elif len(vs) > K:
                    bad_episodes += 1
                for s in vs:
                    if s.get("capability") != cap or s.get("class") != cls or not (40000 <= s.get("image_index", -1) < 45000):
                        bad_samples += 1
                    if cap in ("color", "shape"):
                        label = s.get("color") if cap == "color" else s.get("shape")
                        if label != cls or label not in (COLOR_ORDER if cap == "color" else SHAPE_ORDER):
                            bad_samples += 1
                    elif cap == "spatial":
                        labs = s.get("labels")
                        if not isinstance(labs, list) or len(labs) != 4 or sum(labs) != 2:
                            bad_samples += 1
                        else:
                            cls2 = "+".join(r for r, b in zip(RELATION_ORDER, labs) if b)
                            if cls2 != cls:
                                bad_samples += 1
                    elif cap == "count":
                        at = s.get("answer_type")
                        ans = s.get("answer", "")
                        if at not in ("count", "exist") or count_exist_type(s.get("program", []), ans) != at:
                            bad_samples += 1
                        if cls != f"{at}:{ans}":
                            bad_samples += 1
            image_ids = [s.get("image_index") for vs in sbc.values() for s in vs]
            if len(image_ids) != len(set(image_ids)):
                bad_episodes += 1
            n_current = sum(len(v) for v in sbc.values())
            if n_current != ep.get("n_samples"):
                bad_episodes += 1
            actual_counts[cap][str(K)].add(n_current)
        self.check("k_shot_episode_and_sample_structure", bad_episodes == 0 and bad_samples == 0,
                   f"bad_episodes={bad_episodes} bad_samples={bad_samples}")
        self.check("k_shot_shortfalls_reported", actual_shortfalls == len(shortfall_map),
                   f"actual_shortfalls={actual_shortfalls} protocol_entries={len(shortfall_map)}")
        # per-class prefix nesting: K=1/2/4/8 lists are prefixes of K=16 lists
        nest_bad = 0
        for cap in caps_expected:
            for seed in KSHOT_SEEDS:
                big = eps_by_key.get((cap, seed, KSHOT_KMAX))
                if big is None:
                    nest_bad += 1
                    continue
                for K in KSHOT_K_VALUES:
                    if K == KSHOT_KMAX:
                        continue
                    small = eps_by_key.get((cap, seed, K))
                    if small is None:
                        nest_bad += 1
                        continue
                    for cls in expected_classes[cap]:
                        b = [s.get("image_index") for s in big.get("samples_by_class", {}).get(cls, [])][:K]
                        s = [x.get("image_index") for x in small.get("samples_by_class", {}).get(cls, [])]
                        if b != s:
                            nest_bad += 1
        self.check("k_shot_nested_prefix", nest_bad == 0, f"nest_bad={nest_bad}")
        # same K -> same n_samples across seeds, and matches stats/protocol
        count_ok = True
        det = []
        for cap in caps_expected:
            for K in KSHOT_K_VALUES:
                vals = actual_counts[cap][str(K)]
                if len(vals) != 1:
                    count_ok = False
                    det.append(f"{cap} K{K}: actual={sorted(vals)}")
                    continue
                want = next(iter(vals))
                if ks.get("episode_sample_counts", {}).get(cap, {}).get(str(K)) != want or protocol.get("episode_sample_counts", {}).get(cap, {}).get(str(K)) != want:
                    count_ok = False
                    det.append(f"{cap} K{K}: actual={want}")
        self.check("k_shot_episode_sample_counts", count_ok, "; ".join(det))
        # no support comparison or non-support images in episodes; pool class availability checked above
        self.check("k_shot_no_shortfall_claim",
                   protocol.get("shortfalls") == [] and ks.get("shortfalls") == [],
                   f"protocol_shortfalls={len(protocol.get('shortfalls', []))} stats_shortfalls={len(ks.get('shortfalls', []))}")
        # Summary additions
        self.k_shot_summary = {
            "support_count_pool_rows": len(pool),
            "support_count_pool_existing": len(existing),
            "support_count_pool_augmented": len(augmented),
            "support_count_pool_skipped_comparisons": scp.get("skipped_count_comparisons"),
            "k_shot_episodes": len(episodes),
            "k_shot_shortfalls": actual_shortfalls,
        }

    # ------------------------------------------------------------------
    def verify_manifest(self) -> None:
        print("[verify] checking manifest sha256 ...", flush=True)
        mp = self.args.manifest
        if not mp.exists():
            self.check("manifest_exists", False, f"missing {mp}")
            return
        manifest = json.loads(mp.read_text())
        entries = manifest.get("derived", [])
        listed = {e["path"]: e for e in entries}
        ok = True
        det = []
        for e in entries:
            p = PROJECT_ROOT / e["path"]
            if not p.exists():
                ok = False
                det.append(f"missing {e['path']}")
                continue
            if p.stat().st_size != e["bytes"]:
                ok = False
                det.append(f"size {e['path']}")
            if sha256_file(p) != e["sha256"]:
                ok = False
                det.append(f"sha {e['path']}")
        self.check("manifest_derived_hashes", ok, "; ".join(det[:10]) + (" ..." if len(det) > 10 else ""))
        expected = [
            "splits.json", "qa_train.jsonl", "qa_val.jsonl", "qa_native_train.jsonl",
            "qa_support.jsonl", "qa_meta_train.jsonl", "qa_val_dev.jsonl", "qa_val_test.jsonl",
            "probe_images.jsonl", "probe_queries_unalabeled.jsonl", "native_color.jsonl",
            "native_shape.jsonl", "native_spatial.jsonl", "native_count.jsonl",
            "derived_boxes.jsonl", "stats.json", "box_derivation.json",
            "support_count_pool.jsonl", "k_shot_episodes.jsonl", "k_shot_protocol.json",
        ]
        missing_expected = [f"{manifest.get('derived_root')}/{f}" for f in expected if f"{manifest.get('derived_root')}/{f}" not in listed]
        self.check("manifest_lists_required_derived", not missing_expected, f"missing={missing_expected}")
        # image counts in manifest
        sources = manifest.get("sources", {})
        ei = sources.get("extracted_images", {})
        self.check("manifest_images_70k_15k",
                   ei.get("train", {}).get("files") == 70000 and ei.get("val", {}).get("files") == 15000,
                   f"train={ei.get('train', {}).get('files')} val={ei.get('val', {}).get('files')}")
        # source full-zip pin is recorded by the fetcher; compare without
        # re-hashing the 19 GB archive.
        fz = sources.get("clevr_v1.0_full_zip", {})
        sha_pin = parse = None
        pin_path = PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0.zip.sha256"
        if pin_path.exists():
            sha_pin = pin_path.read_text().strip().split()[0]
        self.check("manifest_full_zip_sha_pin",
                   bool(fz.get("sha256")) and sha_pin is not None and fz.get("sha256") == sha_pin,
                   f"manifest={fz.get('sha256')} pin={sha_pin}")
        fz_path = PROJECT_ROOT / "datasets/clevr/CLEVR_v1.0.zip"
        self.check("manifest_full_zip_bytes",
                   fz_path.exists() and fz.get("bytes") == fz_path.stat().st_size,
                   f"manifest={fz.get('bytes')} actual={fz_path.stat().st_size if fz_path.exists() else None}")
        meta_files = sources.get("extracted_metadata", {}).get("files", [])
        mok = bool(meta_files)
        mdet = []
        for e in meta_files:
            p = PROJECT_ROOT / e["path"]
            if not p.exists() or p.stat().st_size != e["bytes"] or sha256_file(p) != e["sha256"]:
                mok = False
                mdet.append(e["path"])
        self.check("manifest_metadata_hashes", mok, f"files={len(meta_files)} bad={mdet[:5]}")
        ks = manifest.get("key_stats", {})
        self.check("manifest_key_stats", ks.get("qa_train") == self.stats.get("qa_filter", {}).get("train", {}).get("kept")
                   and ks.get("qa_val") == self.stats.get("qa_filter", {}).get("val", {}).get("kept")
                   and ks.get("objects") == self.stats.get("boxes", {}).get("total_objects")
                   and ks.get("ordered_pairs") == self.stats.get("native_labels", {}).get("spatial", {}).get("rows")
                   and ks.get("d_augmented") == self.stats.get("native_count", {}).get("augmented", {}).get("rows"),
                   f"key_stats={ks}")

    # ------------------------------------------------------------------
    def verify_images(self) -> None:
        print("[verify] checking extracted CLEVR images ...", flush=True)
        root = self.args.image_root
        counts = {}
        for split in ("train", "val"):
            d = root / split
            counts[split] = len(list(d.glob("*.png"))) if d.exists() else 0
        self.check("images_train_70k_val_15k", counts["train"] == 70000 and counts["val"] == 15000,
                   f"counts={counts}")
        # every split filename exists
        missing = 0
        for part, s, lo, hi in SPLIT_POLICY:
            d = root / s
            for i in range(lo, hi):
                if not (d / f"CLEVR_{s}_{i:06d}.png").exists():
                    missing += 1
        self.check("images_all_split_files_exist", missing == 0, f"missing={missing}")
        # one image dimension sanity check
        try:
            from PIL import Image
            p = root / "train" / "CLEVR_train_000000.png"
            with Image.open(p) as im:
                self.check("image_size_480x320", im.size == (IMAGE_W, IMAGE_H), f"got {im.size}")
        except Exception as e:  # noqa: BLE001
            self.check("image_size_480x320", False, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    def verify_preview(self) -> None:
        print("[verify] checking preview artifacts ...", flush=True)
        pdir = self.out / "preview"
        contact = pdir / "derived_boxes_contact_sheet.png"
        check = pdir / "box_check.json"
        self.check("preview_contact_sheet_exists", contact.exists() and contact.stat().st_size > 0, str(contact))
        self.check("preview_box_check_exists", check.exists(), str(check))
        if check.exists():
            try:
                bc = json.loads(check.read_text())
                self.check("preview_at_least_8_images", bc.get("n_images", 0) >= 8, f"n_images={bc.get('n_images')}")
                self.check("preview_box_check_all_in_bounds", bc.get("all_boxes_in_bounds") is True, f"all_boxes_in_bounds={bc.get('all_boxes_in_bounds')}")
                self.check("preview_manual_visual_check", bc.get("manual_visual_check") == "performed" and bool(bc.get("manual_notes")),
                           f"manual_visual_check={bc.get('manual_visual_check')!r} notes={bool(bc.get('manual_notes'))}")
                self.check("preview_full_extraction_verified", bc.get("full_extraction_verified") is True,
                           f"full_extraction_verified={bc.get('full_extraction_verified')}")
                self.check("preview_source_hash_matches_full_extraction",
                           bc.get("preview_source_hash_match") is True
                           and bc.get("preview_source_hash_checked") == bc.get("n_images"),
                           f"hash_match={bc.get('preview_source_hash_match')} checked={bc.get('preview_source_hash_checked')} n={bc.get('n_images')}")
            except Exception as e:  # noqa: BLE001
                self.check("preview_box_check_parse", False, f"{type(e).__name__}: {e}")
        pngs = sorted(pdir.glob("*.png"))
        self.check("preview_png_count", len(pngs) >= 9, f"png_files={len(pngs)}")  # contact + >=8 individual

    # ------------------------------------------------------------------
    def verify_stats_consistency(self) -> None:
        # Cross-check key derived numbers against source-derived calculations.
        # (K-shot summary is merged below once all checks have run.)
        ok = True
        det = []
        if self.stats.get("probe", {}).get("n_images") != 1024:
            ok = False
            det.append("probe images")
        if self.stats.get("native_labels", {}).get("color", {}).get("rows") != sum(self.exp_objects.values()):
            ok = False
            det.append("color rows vs objects")
        if self.stats.get("native_labels", {}).get("shape", {}).get("rows") != sum(self.exp_objects.values()):
            ok = False
            det.append("shape rows vs objects")
        if self.stats.get("native_labels", {}).get("spatial", {}).get("rows") != sum(self.exp_pairs.values()):
            ok = False
            det.append("spatial rows vs pairs")
        self.check("stats_derived_consistency", ok, "; ".join(det))
        self.summary = {
            "qa_train": self.stats.get("qa_filter", {}).get("train", {}).get("kept"),
            "qa_val": self.stats.get("qa_filter", {}).get("val", {}).get("kept"),
            "all4_train": sum(self.stats.get("splits", {}).get(n, {}).get("R_counts", {}).get("color+shape+spatial+count", 0) for n in ("native-train", "support", "probe", "meta-train")),
            "all4_val": sum(self.stats.get("splits", {}).get(n, {}).get("R_counts", {}).get("color+shape+spatial+count", 0) for n in ("val-dev", "val-test")),
            "count_only_train": sum(self.stats.get("splits", {}).get(n, {}).get("R_counts", {}).get("count", 0) for n in ("native-train", "support", "probe", "meta-train")),
            "count_only_val": sum(self.stats.get("splits", {}).get(n, {}).get("R_counts", {}).get("count", 0) for n in ("val-dev", "val-test")),
            "objects": sum(self.exp_objects.values()),
            "ordered_pairs": sum(self.exp_pairs.values()),
            "d_augmented": self.stats.get("native_count", {}).get("augmented", {}).get("rows"),
            "native_count_existing": self.stats.get("native_count", {}).get("existing", {}).get("rows"),
            "count_comparisons_kept_in_qa": self.stats.get("native_count", {}).get("existing", {}).get("excluded_count_comparisons", {}).get("rows"),
            "probe_images": self.stats.get("probe", {}).get("n_images"),
        }
        self.summary.update(getattr(self, "k_shot_summary", {}))

    # ------------------------------------------------------------------
    def finish(self, t0: float) -> None:
        self.args.log.parent.mkdir(parents=True, exist_ok=True)
        code = 0 if all(self.checks.values()) and self.checks else 1
        log = {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "exit_code": code,
            "elapsed_seconds": round(time.time() - t0, 1),
            "checks": dict(self.checks),
            "summary": self.summary,
            "errors": self.errors,
            "script": "scripts/verify_datasets.py",
        }
        self.args.log.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[verify] exit_code={code} checks={sum(self.checks.values())}/{len(self.checks)} "
              f"elapsed={time.time()-t0:.1f}s log={self.args.log}", flush=True)
        if self.errors:
            print("[verify] ERRORS:", flush=True)
            for e in self.errors:
                print("  -", e, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--metadata-root", type=Path, default=DEFAULT_META)
    ap.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--skip-preview", action="store_true")
    args = ap.parse_args()
    v = Verifier(args)
    return v.run()


if __name__ == "__main__":
    sys.exit(main())
