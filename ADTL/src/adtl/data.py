"""CLEVR capability 派生数据读取（只读 datasets/derived/clevr_capability；不改数据）。

数据口径（docs/11 锁定）：
  - 本域训练只用 native-train；E1/E2 评测只用 val-dev；K-shot 只用 support 的 k_shot_episodes.jsonl。
  - 不使用官方 test / val-test。
  - 颜色/形状 object-level；空间 pair-level 4-bit；D count/exist 每条记录是一个 program query。
  - 图像 480x320；derived boxes 是近似框，不是 GT bbox。

大文件（native_spatial 3.49M 行 / 844MB）不整读：为每个 native_*.jsonl 在
temp_work/train-cache/indices/ 建分区行索引（字节区间 + 行数），按 partition 直接 seek。
索引由原始文件字节扫描生成，可随时删除重建；不改 datasets。
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from .config import ADTL_ROOT, DERIVED_DIR, IMAGES_ROOT, DATA_CACHE_DIR, DEFAULT_TRAIN_CACHE, resolve_path
from .labels import (
    COLOR_TO_ID,
    EXIST_TO_ID,
    SHAPE_TO_ID,
)
from .program import ProgramTokenizer

NATIVE_FILES = {
    "color": "native_color.jsonl",
    "shape": "native_shape.jsonl",
    "spatial": "native_spatial.jsonl",
    "count": "native_count.jsonl",
}
K_SHOT_FILE = "k_shot_episodes.jsonl"
PROBE_QUERIES_FILE = "probe_queries_unalabeled.jsonl"
VALID_IMAGE_SPLITS = {"train", "val"}  # 永不使用 test


def image_path_for(clevr_split: str, image_filename: str) -> str:
    if clevr_split not in VALID_IMAGE_SPLITS:
        raise ValueError(f"不允许的 clevr_split={clevr_split!r}（只允许 train/val，不使用 test）")
    return str((IMAGES_ROOT / clevr_split / image_filename).relative_to(ADTL_ROOT))


def _ensure_allowed_path(image_path: str) -> str:
    """禁止意外指向 test 目录；允许 train/val 派生数据里的相对路径。"""
    p = str(image_path)
    if "/images/test/" in p or p.endswith("/images/test"):
        raise ValueError(f"禁止使用 test 图像: {p}")
    return p


# --------------------------------------------------------------------------- #
# 样本
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    capability: str
    image_path: str
    boxes: list[list[float]] = field(default_factory=list)
    label: Optional[object] = None  # color/shape: int; spatial: list[int](4); count: int
    answer_type: Optional[str] = None  # D: 'count' | 'exist'
    program: Optional[list[dict]] = None
    meta: dict = field(default_factory=dict)


def record_to_sample(capability: str, rec: dict) -> Sample:
    img_path = rec.get("image_path") or image_path_for(rec["clevr_split"], rec["image_filename"])
    img_path = _ensure_allowed_path(img_path)
    meta = {
        "partition": rec.get("partition"),
        "image_index": rec.get("image_index"),
        "image_filename": rec.get("image_filename"),
        "clevr_split": rec.get("clevr_split"),
    }
    if capability == "color":
        color = rec["color"]
        if color not in COLOR_TO_ID:
            raise ValueError(f"未知颜色 {color!r}")
        meta["object_index"] = rec.get("object_index")
        return Sample(capability="color", image_path=img_path, boxes=[list(rec["box"])], label=COLOR_TO_ID[color], meta=meta)
    if capability == "shape":
        shape = rec["shape"]
        if shape not in SHAPE_TO_ID:
            raise ValueError(f"未知形状 {shape!r}")
        meta["object_index"] = rec.get("object_index")
        return Sample(capability="shape", image_path=img_path, boxes=[list(rec["box"])], label=SHAPE_TO_ID[shape], meta=meta)
    if capability == "spatial":
        labels = [int(x) for x in rec["labels"]]
        if len(labels) != 4 or any(x not in (0, 1) for x in labels):
            raise ValueError(f"spatial labels 应为 4-bit，实际 {labels}")
        meta.update({"reference_index": rec.get("reference_index"), "target_index": rec.get("target_index")})
        return Sample(
            capability="spatial",
            image_path=img_path,
            boxes=[list(rec["reference_box"]), list(rec["target_box"])],
            label=labels,
            meta=meta,
        )
    if capability == "count":
        answer_type = rec["answer_type"]
        if answer_type not in ("count", "exist"):
            raise ValueError(f"D 只接受 count/exist，实际 answer_type={answer_type!r}")
        label = int(rec["answer_id"])
        if answer_type == "count" and not (0 <= label <= 10):
            raise ValueError(f"count 标签越界: {label}")
        if answer_type == "exist" and label not in (0, 1):
            raise ValueError(f"exist 标签越界: {label}")
        meta.update({"id": rec.get("id"), "source": rec.get("source"), "question_index": rec.get("question_index")})
        return Sample(
            capability="count",
            image_path=img_path,
            boxes=[],
            label=label,
            answer_type=answer_type,
            program=rec.get("program"),
            meta=meta,
        )
    raise ValueError(f"未知 capability: {capability!r}")


# --------------------------------------------------------------------------- #
# 分区索引 + 流式读取
# --------------------------------------------------------------------------- #
class PartitionedJsonl:
    """为 JSONL 建立 partition -> 字节区间/行数 的索引；按 partition 直接 seek 读取。"""

    def __init__(self, path: str | Path, cache_dir: str | Path | None = None):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"缺少数据文件 {self.path}")
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_TRAIN_CACHE
        self.index_data = self._load_or_build()
        self.ranges: dict[str, list[list[int]]] = self.index_data["ranges"]

    def _cache_path(self) -> Path:
        return self.cache_dir / (self.path.name + ".index.json")

    def _load_or_build(self) -> dict:
        st = self.path.stat()
        cache = self._cache_path()
        if cache.is_file():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
                if data.get("size") == st.st_size and data.get("mtime_ns") == st.st_mtime_ns:
                    return data
            except Exception:  # noqa: BLE001
                pass
        data = self._build_index(st)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
        return data

    def _build_index(self, st) -> dict:
        ranges: dict[str, list[list[int]]] = {}
        cur: Optional[str] = None
        start = 0
        count = 0
        offset = 0
        with open(self.path, "rb") as f:
            for line in f:
                j = line.find(b'"partition":"')
                if j >= 0:
                    endq = line.find(b'"', j + 13)
                    part = line[j + 13 : endq].decode("utf-8")
                else:
                    part = str(json.loads(line).get("partition"))
                if part != cur:
                    if cur is not None:
                        ranges.setdefault(cur, []).append([start, offset, count])
                    cur = part
                    start = offset
                    count = 0
                count += 1
                offset += len(line)
        if cur is not None:
            ranges.setdefault(cur, []).append([start, offset, count])
        return {
            "schema_version": 1,
            "file": self.path.name,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "ranges": ranges,
        }

    def count(self, partition: str) -> int:
        return int(sum(r[2] for r in self.ranges.get(partition, [])))

    def partitions(self) -> list[str]:
        return list(self.ranges.keys())

    def iter_partition(self, partition: str, limit: int = 0, skip: int = 0) -> Iterator[dict]:
        """顺序产出某个 partition 的记录；limit=0 表示全部。只允许 known partition。"""
        if partition not in self.ranges:
            raise KeyError(f"partition {partition!r} 不存在；可选 {list(self.ranges)}")
        seen = 0
        yielded = 0
        for start, end, _cnt in self.ranges[partition]:
            with open(self.path, "rb") as f:
                f.seek(start)
                while f.tell() < end:
                    line = f.readline()
                    if not line:
                        break
                    seen += 1
                    if seen <= skip:
                        continue
                    yield json.loads(line)
                    yielded += 1
                    if limit and yielded >= limit:
                        return


class NativeSampleSource:
    """native_* 某个 partition 的样本流；支持 buffer shuffle 与 max_samples。"""

    def __init__(
        self,
        capability: str,
        partition: str = "native-train",
        *,
        max_samples: int = 0,
        shuffle_buffer: int = 4096,
        seed: int = 0,
        data_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
    ):
        if capability not in NATIVE_FILES:
            raise ValueError(f"未知 capability: {capability!r}")
        self.capability = capability
        self.partition = partition
        self.max_samples = int(max_samples or 0)
        self.shuffle_buffer = max(int(shuffle_buffer or 0), 1)
        self.seed = int(seed)
        base = Path(data_dir) if data_dir else DERIVED_DIR
        self.jsonl = PartitionedJsonl(base / NATIVE_FILES[capability], cache_dir=cache_dir)
        self._count = self.jsonl.count(partition)

    def __len__(self) -> int:
        return min(self._count, self.max_samples) if self.max_samples else self._count

    def iter_samples(self, epoch: int = 0) -> Iterator[Sample]:
        rng = random.Random(self.seed * 100003 + epoch * 7919)
        buf: list[dict] = []
        emitted = 0
        limit = self.max_samples
        for rec in self.jsonl.iter_partition(self.partition):
            buf.append(rec)
            if len(buf) >= self.shuffle_buffer:
                rng.shuffle(buf)
                for r in buf:
                    yield record_to_sample(self.capability, r)
                    emitted += 1
                    if limit and emitted >= limit:
                        return
                buf = []
            if limit and emitted + len(buf) >= limit and len(buf) < self.shuffle_buffer:
                # 已拿到足够样本：直接收尾
                break
        if buf:
            rng.shuffle(buf)
            for r in buf:
                if limit and emitted >= limit:
                    break
                yield record_to_sample(self.capability, r)
                emitted += 1


class NativeGroupedSource:
    """按图像分组训练源（color/shape/spatial）：一次 forward 处理一张图的全部对象/全部有序对。

    现有 `NativeSampleSource` 是 object-level（color/shape）或 pair-level（spatial），
    每行都会重新解码一遍完整图像并跑一次 backbone；native_spatial 的 1.63M 行其实只来自
    40k 张 native-train 图像（每图约 41 个有序对），object-level 也有约 6.5 行/图。
    `NativeGroupedSource` 把同一图像的 records 合并成一个样本：一个 batch 的 N 维 boxes
    与 `<capability>_logits` 一次性输出全部对象/全部 N×N 对，loss 在所有有效标签上取平均。
    数据划分/标签不变，仍只读 native-train；仅改变训练时 batch 的组织方式（更省图像解码与
    backbone 重复前向）。E1 的 `--train-mode grouped` 使用本类；默认 sample 模式保持原行为。

    输出 batch 格式与 `CapabilityExpert.forward` 兼容；loss 见 `adtl.train.compute_grouped_supervised_loss`。
    """

    def __init__(
        self,
        capability: str,
        partition: str = "native-train",
        *,
        seed: int = 0,
        data_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        max_images: int = 0,
    ):
        if capability not in ("color", "shape", "spatial"):
            raise ValueError(f"NativeGroupedSource 只支持 color/shape/spatial，实际 {capability!r}")
        self.capability = capability
        self.partition = partition
        self.seed = int(seed)
        self.max_images = int(max_images or 0)
        base = Path(data_dir) if data_dir else DERIVED_DIR
        jsonl = PartitionedJsonl(base / NATIVE_FILES[capability], cache_dir=cache_dir)
        groups: dict[int, dict] = {}
        for rec in jsonl.iter_partition(partition):
            idx = int(rec["image_index"])
            group = groups.get(idx)
            if group is None:
                img_path = rec.get("image_path") or image_path_for(rec["clevr_split"], rec["image_filename"])
                group = {
                    "image_index": idx,
                    "image_path": _ensure_allowed_path(img_path),
                    "boxes": {},
                    "labels": {},
                    "pairs": [],
                }
                groups[idx] = group
            if capability == "color":
                obj = int(rec["object_index"])
                label = rec["color"]
                if label not in COLOR_TO_ID:
                    raise ValueError(f"未知颜色 {label!r}")
                group["boxes"][obj] = list(rec["box"])
                group["labels"][obj] = COLOR_TO_ID[label]
            elif capability == "shape":
                obj = int(rec["object_index"])
                label = rec["shape"]
                if label not in SHAPE_TO_ID:
                    raise ValueError(f"未知形状 {label!r}")
                group["boxes"][obj] = list(rec["box"])
                group["labels"][obj] = SHAPE_TO_ID[label]
            else:  # spatial
                ref = int(rec["reference_index"])
                tgt = int(rec["target_index"])
                labels = [int(x) for x in rec["labels"]]
                if len(labels) != 4 or any(x not in (0, 1) for x in labels):
                    raise ValueError(f"spatial labels 应为 4-bit，实际 {labels}")
                group["boxes"][ref] = list(rec["reference_box"])
                group["boxes"][tgt] = list(rec["target_box"])
                group["pairs"].append((ref, tgt, labels))
        self.groups = list(groups.values())
        if self.max_images:
            self.groups = self.groups[: self.max_images]

    def __len__(self) -> int:
        return len(self.groups)

    def _batch(self, chunk: list[dict], transform: ImageTransform) -> dict:
        bsz = len(chunk)
        images = torch.stack([transform.load(g["image_path"]) for g in chunk], dim=0)
        # boxes 按 object_index 放进 N 个槽位；缺失对象/对由 mask 屏蔽。
        max_obj = max((max(g["boxes"]) + 1) if g["boxes"] else 0 for g in chunk)
        boxes = torch.zeros((bsz, max_obj, 4), dtype=torch.float32)
        box_mask = torch.zeros((bsz, max_obj), dtype=torch.bool)
        for b, g in enumerate(chunk):
            for obj, box in g["boxes"].items():
                boxes[b, obj] = torch.tensor(box, dtype=torch.float32)
                box_mask[b, obj] = True
        if self.capability in ("color", "shape"):
            targets = torch.zeros((bsz, max_obj), dtype=torch.long)
            for b, g in enumerate(chunk):
                for obj, label in g["labels"].items():
                    targets[b, obj] = int(label)
            target_mask = box_mask.clone()
            target_is_float = False
        else:
            targets = torch.zeros((bsz, max_obj, max_obj, 4), dtype=torch.float32)
            target_mask = torch.zeros((bsz, max_obj, max_obj), dtype=torch.bool)
            for b, g in enumerate(chunk):
                for ref, tgt, labels in g["pairs"]:
                    targets[b, ref, tgt] = torch.tensor(labels, dtype=torch.float32)
                    target_mask[b, ref, tgt] = True
            target_mask &= box_mask.unsqueeze(2) & box_mask.unsqueeze(1)
            target_mask[:, torch.arange(max_obj), torch.arange(max_obj)] = False
            target_is_float = True
        # 训练不查询 program；占位与 collate_samples 中 program=None 的语义一致。
        program_func = torch.zeros((bsz, 1), dtype=torch.long)
        program_val = torch.zeros((bsz, 1), dtype=torch.long)
        program_mask = torch.zeros((bsz, 1), dtype=torch.bool)
        return {
            "images": images,
            "boxes": boxes,
            "box_mask": box_mask,
            "program_func": program_func,
            "program_val": program_val,
            "program_mask": program_mask,
            "targets": targets,
            "target_mask": target_mask,
            "target_is_float": target_is_float,
            "answer_types": None,
            "capability": self.capability,
            "meta": [{"image_index": g["image_index"], "partition": self.partition} for g in chunk],
            "image_paths": [g["image_path"] for g in chunk],
        }

    def iter_batches(self, epoch: int = 0, batch_size: int = 8, transform: ImageTransform | None = None) -> Iterator[dict]:
        if transform is None:
            raise ValueError("NativeGroupedSource.iter_batches 需要 ImageTransform")
        if batch_size <= 0:
            raise ValueError("batch_size 必须 > 0（grouped 模式按图像数计）")
        order = list(range(len(self.groups)))
        random.Random(self.seed * 100003 + int(epoch) * 7919).shuffle(order)
        for start in range(0, len(order), int(batch_size)):
            chunk = [self.groups[i] for i in order[start : start + int(batch_size)]]
            yield self._batch(chunk, transform)


def load_native_samples(
    capability: str,
    partition: str = "native-train",
    *,
    limit: int = 0,
    skip: int = 0,
    shuffle: bool = False,
    seed: int = 0,
    data_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> list[Sample]:
    """小规模工具函数：把 partition 的（前 limit 条）记录读成 Sample 列表。"""
    base = Path(data_dir) if data_dir else DERIVED_DIR
    jsonl = PartitionedJsonl(base / NATIVE_FILES[capability], cache_dir=cache_dir)
    samples: list[Sample] = []
    for rec in jsonl.iter_partition(partition, limit=limit, skip=skip):
        samples.append(record_to_sample(capability, rec))
    if shuffle:
        random.Random(seed).shuffle(samples)
    return samples


# --------------------------------------------------------------------------- #
# K-shot episodes（support）
# --------------------------------------------------------------------------- #
def _episode_sample_to_sample(capability: str, s: dict) -> Sample:
    img_path = s.get("image_path") or image_path_for(s["clevr_split"], s["image_filename"])
    img_path = _ensure_allowed_path(img_path)
    meta = {
        "partition": s.get("partition"),
        "image_index": s.get("image_index"),
        "image_filename": s.get("image_filename"),
        "clevr_split": s.get("clevr_split"),
        "class": s.get("class"),
        "id": s.get("id"),
        "source": s.get("source"),
    }
    if capability == "color":
        label = COLOR_TO_ID[s["class"]]
        return Sample("color", img_path, [list(s["box"])], label=label, meta=meta)
    if capability == "shape":
        label = SHAPE_TO_ID[s["class"]]
        return Sample("shape", img_path, [list(s["box"])], label=label, meta=meta)
    if capability == "spatial":
        labels = [int(x) for x in s["labels"]]
        if len(labels) != 4:
            raise ValueError(f"spatial labels 应为 4-bit: {labels}")
        meta.update({"reference_index": s.get("reference_index"), "target_index": s.get("target_index")})
        return Sample("spatial", img_path, [list(s["reference_box"]), list(s["target_box"])], label=labels, meta=meta)
    if capability == "count":
        answer_type = s["answer_type"]
        if answer_type not in ("count", "exist"):
            raise ValueError(f"K-shot count 只接受 count/exist，实际 {answer_type!r}")
        label = int(s["answer_id"])
        meta.update({"question_index": s.get("question_index")})
        return Sample("count", img_path, [], label=label, answer_type=answer_type, program=s.get("program"), meta=meta)
    raise ValueError(f"未知 capability: {capability!r}")


def load_k_shot_episode(
    *,
    capability: str | None = None,
    K: int | None = None,
    seed: int | None = None,
    episode_id: str | None = None,
    data_dir: str | Path | None = None,
) -> tuple[dict, list[Sample]]:
    """读取一个确定性 K-shot episode（support split；只用 k_shot_episodes.jsonl）。"""
    base = Path(data_dir) if data_dir else DERIVED_DIR
    path = base / K_SHOT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}")
    hit = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            if episode_id is not None:
                if ep["episode_id"] == episode_id:
                    hit = ep
                    break
            else:
                if ep["capability"] == capability and int(ep["K"]) == int(K) and int(ep["seed"]) == int(seed):
                    hit = ep
                    break
    if hit is None:
        raise KeyError(
            f"未找到 K-shot episode: episode_id={episode_id} capability={capability} K={K} seed={seed}"
        )
    cap = hit["capability"]
    samples: list[Sample] = []
    for cls, items in hit["samples_by_class"].items():
        for s in items:
            samples.append(_episode_sample_to_sample(cap, s))
    episode_meta = {
        "episode_id": hit["episode_id"],
        "capability": cap,
        "seed": hit.get("seed"),
        "K": hit.get("K"),
        "Kmax": hit.get("Kmax"),
        "unit": hit.get("unit"),
        "n_classes": hit.get("n_classes"),
        "n_samples": hit.get("n_samples"),
        "class_order": list(hit["samples_by_class"].keys()),
        "nested_with_Kmax": hit.get("nested_with_Kmax"),
        "image_disjoint_within_episode": hit.get("image_disjoint_within_episode"),
        "shortfall_classes": hit.get("shortfall_classes"),
    }
    return episode_meta, samples


# --------------------------------------------------------------------------- #
# probe（无标注蒸馏池；为后续 E3 KD 预留）
# --------------------------------------------------------------------------- #
def load_probe_queries(limit: int = 0, *, data_dir: str | Path | None = None) -> list[Sample]:
    base = Path(data_dir) if data_dir else DERIVED_DIR
    path = base / PROBE_QUERIES_FILE
    samples: list[Sample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            img = _ensure_allowed_path(rec["image_path"])
            samples.append(
                Sample(
                    capability="count",
                    image_path=img,
                    boxes=[],
                    label=None,
                    answer_type=None,
                    program=rec.get("program"),
                    meta={"partition": rec.get("partition"), "id": rec.get("id"), "image_index": rec.get("image_index")},
                )
            )
            if limit and len(samples) >= limit:
                break
    return samples


# --------------------------------------------------------------------------- #
# 图像变换 + collate
# --------------------------------------------------------------------------- #
class ImageTransform:
    """加载完整图像并做 mean/std 归一化；box 裁剪/resize 在模型内部完成。"""

    def __init__(self, mean: Sequence[float], std: Sequence[float]):
        self.mean = torch.tensor(list(mean), dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(list(std), dtype=torch.float32).view(3, 1, 1)

    def load(self, image_path: str | Path) -> torch.Tensor:
        p = resolve_path(image_path)
        if p is None or not Path(p).is_file():
            raise FileNotFoundError(f"图像不存在: {image_path}")
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return (t - self.mean) / self.std


def transform_from_model_config(model_cfg: dict) -> ImageTransform:
    bb = model_cfg["backbone"]
    norm = bb.get("normalization") or {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    return ImageTransform(norm["mean"], norm["std"])


def collate_samples(
    samples: Sequence[Sample],
    transform: ImageTransform,
    tokenizer: ProgramTokenizer,
) -> dict:
    """一组 Sample -> 统一 batch（batch 内 capability 必须一致；D 可混合 count/exist 记录）。"""
    if not samples:
        raise ValueError("空 batch")
    caps = {s.capability for s in samples}
    if len(caps) != 1:
        raise ValueError(f"batch 内 capability 必须一致，实际 {caps}")
    capability = samples[0].capability
    bsz = len(samples)
    images = torch.stack([transform.load(s.image_path) for s in samples], dim=0)
    nmax = max(len(s.boxes) for s in samples)
    boxes = torch.zeros((bsz, nmax, 4), dtype=torch.float32)
    box_mask = torch.zeros((bsz, nmax), dtype=torch.bool)
    for i, s in enumerate(samples):
        if s.boxes:
            boxes[i, : len(s.boxes)] = torch.tensor(s.boxes, dtype=torch.float32)
            box_mask[i, : len(s.boxes)] = True
    tok = tokenizer.encode([s.program for s in samples])

    targets = None
    target_is_float = False
    answer_types = None
    if all(s.label is not None for s in samples):
        if capability in ("color", "shape", "count"):
            targets = torch.tensor([int(s.label) for s in samples], dtype=torch.long)
        elif capability == "spatial":
            targets = torch.tensor([list(s.label) for s in samples], dtype=torch.float32)
            target_is_float = True
        answer_types = [s.answer_type for s in samples]

    return {
        "images": images,
        "boxes": boxes,
        "box_mask": box_mask,
        "program_func": tok["func_ids"],
        "program_val": tok["value_ids"],
        "program_mask": tok["mask"],
        "targets": targets,
        "target_is_float": target_is_float,
        "answer_types": answer_types,
        "capability": capability,
        "meta": [s.meta for s in samples],
        "image_paths": [s.image_path for s in samples],
    }


def batch_to_device(batch: dict, device: torch.device | str) -> dict:
    out = dict(batch)
    for k in ("images", "boxes", "box_mask", "program_func", "program_val", "program_mask", "targets", "target_mask"):
        v = out.get(k)
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
    return out


def make_batches(iterable, batch_size: int) -> Iterator[list]:
    buf = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf
