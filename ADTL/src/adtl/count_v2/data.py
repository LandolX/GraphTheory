"""Data helpers for D-v2 Phase 0 (conditional count queries + feature cache).

No dataset files are modified here.  The query builder only selects existing QA
rows (final count/exist) and probe count/exist nodes, and adds a stable image
key; boxes/features are loaded separately from derived_boxes.jsonl and the
frozen E1 backbones.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch

from ..e5.program_executor import build_query_spec
from ..program import ProgramTokenizer

ADTL_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = ADTL_ROOT / "datasets" / "derived" / "clevr_capability"
QA_TRAIN = DATASET_DIR / "qa_train.jsonl"
QA_VAL_DEV = DATASET_DIR / "qa_val_dev.jsonl"
NATIVE_COUNT = DATASET_DIR / "native_count.jsonl"
PROBE_QUERIES = DATASET_DIR / "probe_queries_unalabeled.jsonl"
DERIVED_BOXES = DATASET_DIR / "derived_boxes.jsonl"

OP_TO_ID = {"count": 0, "exist": 1}
ID_TO_OP = {0: "count", 1: "exist"}
_CS_FUNCS = {"filter_color", "filter_shape", "query_color", "query_shape", "same_color", "same_shape",
             "equal_color", "equal_shape", "relate"}
_SM_FUNCS = {"filter_size", "filter_material", "query_size", "query_material", "same_size", "same_material",
             "equal_size", "equal_material"}


def image_key(partition: str, image_index: int) -> str:
    return f"{partition}:{int(image_index)}"


def condition_flags(program: Sequence[Mapping]) -> dict:
    funcs = {str(step.get("function", "")) for step in program or []}
    has_cs = bool(funcs & _CS_FUNCS)
    has_sm = bool(funcs & _SM_FUNCS)
    # "only global" = no color/shape/spatial/size/material predicate at all.
    only_global = not has_cs and not has_sm
    return {
        "has_color_shape_spatial": has_cs,
        "has_size_material": has_sm,
        "only_global": only_global,
        "condition_class": "global" if only_global else ("color_shape_spatial" if has_cs else "size_material"),
    }


def _final_qa_records(path: Path, partition: str, image_limit: int | None = None) -> Iterable[dict]:
    limit = int(image_limit) if image_limit else None
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if rec.get("partition") != partition:
                continue
            if limit is not None and int(rec["image_index"]) >= limit:
                continue
            program = rec.get("program") or []
            if not program:
                continue
            fn = program[-1].get("function")
            if fn not in ("count", "exist"):
                continue
            yield {
                "qid": str(rec["id"]),
                "image_key": image_key(partition, int(rec["image_index"])),
                "partition": partition,
                "image_index": int(rec["image_index"]),
                "image_path": rec.get("image_path"),
                "program": program,
                "op": fn,
                "label": int(rec["answer_id"]),
                "answer_type": fn,
                "R": list(rec.get("R") or []),
                "final_function": fn,
                "source": f"qa_{partition}_final_count_exist",
                **condition_flags(program),
            }


def _augmented_records(partition: str = "native-train", image_limit: int | None = None) -> Iterable[dict]:
    limit = int(image_limit) if image_limit else None
    with open(NATIVE_COUNT, "r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if rec.get("partition") != partition or rec.get("source") != "augmented_scene_graph":
                continue
            if limit is not None and int(rec["image_index"]) >= limit:
                continue
            program = rec.get("program") or []
            if not program or program[-1].get("function") not in ("count", "exist"):
                continue
            yield {
                "qid": str(rec["id"]),
                "image_key": image_key(partition, int(rec["image_index"])),
                "partition": partition,
                "image_index": int(rec["image_index"]),
                "image_path": rec.get("image_path"),
                "program": program,
                "op": program[-1]["function"],
                "label": int(rec["answer_id"]),
                "answer_type": str(rec.get("answer_type")),
                "R": list(rec.get("R") or []),
                "final_function": program[-1]["function"],
                "source": "native_count_augmented",
                **condition_flags(program),
            }


def _probe_records(image_limit: int | None = None) -> Iterable[dict]:
    # probe image_index starts at 45000; CLI limits mean "first N probe images".
    limit_abs = 45000 + int(image_limit) if image_limit else None
    with open(PROBE_QUERIES, "r", encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if rec.get("partition") != "probe":
                continue
            if limit_abs is not None and int(rec["image_index"]) >= limit_abs:
                continue
            program = rec.get("program") or []
            qa_id = str(rec.get("id"))
            for node_index, node in enumerate(program):
                op = node.get("function")
                if op not in ("count", "exist"):
                    continue
                spec = build_query_spec(program, qa_id, op, node_index)
                query_program = list(spec.condition_program) + [
                    {"function": op, "inputs": [spec.condition_root], "value_inputs": []}
                ]
                yield {
                    "qid": f"{qa_id}#node{node_index}",
                    "image_key": image_key("probe", int(rec["image_index"])),
                    "partition": "probe",
                    "image_index": int(rec["image_index"]),
                    "image_path": rec.get("image_path"),
                    "program": query_program,
                    "op": op,
                    "label": None,
                    "answer_type": op,
                    "R": list(rec.get("R") or []),
                    "final_function": op,
                    "source": "probe_queries_unalabeled",
                    **condition_flags(query_program),
                }


def build_queries(
    *,
    train_image_limit: int | None = None,
    val_image_limit: int | None = None,
    probe_image_limit: int | None = None,
    include_augmented: bool = False,
) -> dict[str, list[dict]]:
    train = list(_final_qa_records(QA_TRAIN, "native-train", train_image_limit))
    if include_augmented:
        train.extend(_augmented_records("native-train", train_image_limit))
    val = list(_final_qa_records(QA_VAL_DEV, "val-dev", val_image_limit))
    probe = list(_probe_records(probe_image_limit))
    # Stable deterministic order; dedupe by qid (defensive; sources should be disjoint).
    for name, rows in (("train", train), ("val", val), ("probe", probe)):
        seen = set()
        out = []
        for row in rows:
            if row["qid"] in seen:
                continue
            seen.add(row["qid"])
            out.append(row)
        if name == "train":
            train = out
        elif name == "val":
            val = out
        else:
            probe = out
    return {"train": train, "val": val, "probe": probe}


def write_queries(out_dir: str | Path, *, include_augmented: bool = False, **kwargs) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    built = build_queries(include_augmented=include_augmented, **kwargs)
    counts = {}
    for name, rows in built.items():
        path = out / f"{name}_queries.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    meta = {
        "schema_version": 1,
        "source": "docs/31 D-v2 Phase 0; final count/exist QA (native-train) + probe count/exist nodes; augmented optional",
        "split_policy": "train=native-train; eval=val-dev; KD=probe; val-test never read",
        "labels": "existing QA labels only; probe records unlabeled",
        "include_augmented": bool(include_augmented),
        "counts": counts,
    }
    (out / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load_queries(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@dataclass
class FeatureStore:
    """Images -> object features + normalized boxes (float16 feature cache)."""

    images: dict
    feature_dim: int
    partition: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "FeatureStore":
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        return cls(images=payload["images"], feature_dim=int(payload["feature_dim"]), partition=payload.get("partition", ""))

    def __contains__(self, key: str) -> bool:
        return key in self.images

    def get(self, key: str) -> dict:
        return self.images[key]

    def __len__(self) -> int:
        return len(self.images)


class QueryCollator:
    def __init__(self, tokenizer: ProgramTokenizer | None = None):
        self.tokenizer = tokenizer or ProgramTokenizer(max_len=32)

    def collate(
        self,
        queries: Sequence[dict],
        stores: Mapping[str, FeatureStore] | FeatureStore,
    ) -> dict:
        if not queries:
            raise ValueError("empty batch")
        feats_list, boxes_list, masks = [], [], []
        for q in queries:
            store = stores[q["partition"]] if isinstance(stores, Mapping) else stores
            rec = store.get(q["image_key"])
            feats_list.append(rec["feats"].to(torch.float32))
            boxes_list.append(rec["boxes"].to(torch.float32))
            masks.append(torch.ones(len(rec["boxes"]), dtype=torch.bool))
        nmax = max(int(x.shape[0]) for x in feats_list)
        d = int(feats_list[0].shape[1])
        b = len(queries)
        feats = torch.zeros((b, nmax, d), dtype=torch.float32)
        boxes = torch.zeros((b, nmax, 4), dtype=torch.float32)
        box_mask = torch.zeros((b, nmax), dtype=torch.bool)
        geom_list = [stores[q["partition"]].get(q["image_key"]).get("geom") if isinstance(stores, Mapping) else stores.get(q["image_key"]).get("geom") for q in queries]
        has_geom = all(g is not None for g in geom_list)
        geom_dim = int(geom_list[0].shape[-1]) if has_geom else 0
        geom = torch.zeros((b, nmax, geom_dim), dtype=torch.float32) if has_geom else None
        membership = torch.zeros((b, nmax), dtype=torch.float32)
        membership_mask = torch.zeros((b, nmax), dtype=torch.bool)
        for i, (f, bx, m) in enumerate(zip(feats_list, boxes_list, masks)):
            n = int(f.shape[0])
            feats[i, :n] = f
            boxes[i, :n] = bx
            box_mask[i, :n] = m
            if geom is not None:
                geom[i, :n] = geom_list[i].to(torch.float32)
            bits = queries[i].get("membership")
            if bits is not None:
                if len(bits) != n:
                    raise ValueError(f"membership length {len(bits)} != n_objects {n} for {queries[i].get('qid')}")
                membership[i, :n] = torch.tensor(bits, dtype=torch.float32)
                membership_mask[i, :n] = True
        tok = self.tokenizer.encode([q["program"] for q in queries])
        op = torch.tensor([OP_TO_ID[q["op"]] for q in queries], dtype=torch.long)
        labels = torch.tensor(
            [int(q["label"]) if q.get("label") is not None else -100 for q in queries],
            dtype=torch.long,
        )
        out = {
            "feats": feats,
            "boxes": boxes,
            "box_mask": box_mask,
            "program_func": tok["func_ids"],
            "program_val": tok["value_ids"],
            "program_mask": tok["mask"],
            "op": op,
            "labels": labels,
            "membership": membership,
            "membership_mask": membership_mask,
            "queries": list(queries),
        }
        if geom is not None:
            out["geom"] = geom
        return out


def majority_constants(train_queries: Sequence[dict]) -> dict:
    """Learn count=1 / exist=no (or the actual train modes) without val labels."""
    from collections import Counter

    count = Counter(int(q["label"]) for q in train_queries if q["op"] == "count" and q.get("label") is not None)
    exist = Counter(int(q["label"]) for q in train_queries if q["op"] == "exist" and q.get("label") is not None)
    return {
        "count": int(count.most_common(1)[0][0]) if count else 1,
        "exist": int(exist.most_common(1)[0][0]) if exist else 0,
        "count_prior": {int(k): int(v) for k, v in sorted(count.items())},
        "exist_prior": {int(k): int(v) for k, v in sorted(exist.items())},
    }


def eval_subsets(queries: Sequence[dict]) -> dict[str, list[int]]:
    """Indices used by docs/31 evaluation (val-dev, final count/exist only)."""
    all4 = {i for i, q in enumerate(queries) if set(q.get("R") or []) == {"color", "shape", "spatial", "count"}}
    numeric = {i for i, q in enumerate(queries) if q["op"] == "count"}
    exist = {i for i, q in enumerate(queries) if q["op"] == "exist"}
    return {
        "all4_numeric_count": sorted(all4 & numeric),
        "all4_exist": sorted(all4 & exist),
        "all4_final_count_exist": sorted(all4),
        "count_included_final": sorted(numeric | exist),
        "all_final": sorted(numeric | exist),
        "numeric_count": sorted(numeric),
        "exist": sorted(exist),
        "color_shape_spatial": sorted(i for i, q in enumerate(queries) if q.get("has_color_shape_spatial")),
        "size_material_only": sorted(
            i for i, q in enumerate(queries)
            if q.get("has_size_material") and not q.get("has_color_shape_spatial")
        ),
        "global_only": sorted(i for i, q in enumerate(queries) if q.get("only_global")),
    }


def summarize_accuracy(
    queries: Sequence[dict],
    preds: Sequence[int],
    *,
    majority: Mapping[str, int] | None = None,
) -> dict:
    """Accuracy by docs/31 subsets; majority baseline uses train modes."""
    if len(queries) != len(preds):
        raise ValueError("queries/preds length mismatch")
    subsets = eval_subsets(queries)
    out = {"n": len(queries), "n_correct": 0, "accuracy": None, "subsets": {}}
    if not queries:
        return out
    correct_flags = [int(int(q["label"]) == int(p)) for q, p in zip(queries, preds)]
    out["n_correct"] = int(sum(correct_flags))
    out["accuracy"] = out["n_correct"] / len(queries)
    for name, idxs in subsets.items():
        if not idxs:
            continue
        n = len(idxs)
        c = sum(correct_flags[i] for i in idxs)
        item = {"n": n, "n_correct": int(c), "accuracy": c / n}
        if majority is not None:
            m = sum(int(int(queries[i]["label"]) == int(majority[queries[i]["op"]])) for i in idxs)
            item["majority_correct"] = int(m)
            item["majority_accuracy"] = m / n
        out["subsets"][name] = item
    return out
