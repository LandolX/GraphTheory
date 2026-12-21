"""E3 探针/状态数据构造。

两类数据严格分开：
  - 无标注 probe（KD 主通道）：只读 probe 图像/派生框与 `probe_queries_unalabeled.jsonl`；
    color/shape 用 probe 图像物体框（不取 color/shape 标签）；spatial 用 probe 图像有序对；
    count/exist 用 `build_query_spec`（E5 公开入口）取 condition_program + op 构造 D 查询 program。
    **probe 样本的 label 恒为 None，meta 不携带任何答案/颜色/形状/空间标签。**
  - 带标签的 state/final 样本：只允许 native_* 的 `meta-train`（E4 state 默认）与 `val-dev`
    （E3 final 默认）；不允许 val-test（也不允许 test）。支持 limit / image_range=[lo,hi) / seed。

E4 的 meta-train 内部划分示例：
  state: load_labeled_samples("color", "meta-train", image_range=(46024, 60000), limit=32, seed=0, shuffle=True)
  final: load_labeled_samples("color", "meta-train", image_range=(60000, 70000), limit=32, seed=0)
E3 默认：state = meta-train（前 state_limit 条），final = val-dev（前 final_limit 条）。
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Sequence

from ..config import ADTL_ROOT, DATA_CACHE_DIR, DERIVED_DIR, resolve_path
from ..data import NATIVE_FILES, PartitionedJsonl, image_path_for, record_to_sample
from ..labels import CAPABILITIES

PROBE_FILE = "probe_queries_unalabeled.jsonl"
DERIVED_BOXES_FILE = "derived_boxes.jsonl"

ALLOWED_LABELED_PARTITIONS = ("meta-train", "val-dev")

# module-level caches（同一进程多 episode 复用；不跨进程持久化）
_PROBE_OBJECTS_CACHE: dict[str, list[dict]] = {}
_PROBE_SAMPLES_CACHE: dict[tuple, list] = {}
_OFFSET_INDEX_CACHE: dict[str, dict] = {}
E3_CACHE_DIR = ADTL_ROOT / "temp_work/e3-cache"
IMAGE_INDEX_CACHE_DIR = E3_CACHE_DIR / "image_index"


def _ensure_allowed_partition(partition: str) -> None:
    if partition not in ALLOWED_LABELED_PARTITIONS:
        raise ValueError(
            f"E3 带标签样本只允许 partition ∈ {ALLOWED_LABELED_PARTITIONS}（不使用 val-test/test），实际 {partition!r}"
        )


def _ensure_train_image_path(image_path: str) -> str:
    if "/images/test/" in image_path or "/images/val/" in image_path and False:
        raise ValueError(f"禁止 test 图像: {image_path}")
    return image_path


# --------------------------------------------------------------------------- #
# probe 物体框（只取 box，不取属性标签）
# --------------------------------------------------------------------------- #
def load_probe_objects(data_dir: str | Path | None = None) -> list[dict]:
    """读取 probe 分区 derived boxes 的**仅框信息**：image_index/image_path/object_index/box。

    不返回也不保存 color/shape/size/material/depth 等场景图属性；供 probe 无标注样本使用。
    """
    base = Path(data_dir) if data_dir else DERIVED_DIR
    key = str(base.resolve())
    if key in _PROBE_OBJECTS_CACHE:
        return list(_PROBE_OBJECTS_CACHE[key])
    path = base / DERIVED_BOXES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"缺少 probe 物体框来源 {path}")
    out: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("partition") != "probe":
                continue
            image_path = rec.get("image_path") or image_path_for(rec["clevr_split"], rec["image_filename"])
            img_index = int(rec["image_index"])
            # 只保留框/顺序/图像路径；明确丢弃所有属性字段
            for obj in rec.get("objects", []):
                out.append(
                    {
                        "image_index": img_index,
                        "image_path": image_path,
                        "object_index": int(obj["object_index"]),
                        "box": [float(x) for x in obj["box"]],
                    }
                )
    out.sort(key=lambda r: (r["image_index"], r["object_index"]))
    if not out:
        raise RuntimeError(f"{path} 中没有 partition=probe 的物体框")
    _PROBE_OBJECTS_CACHE[key] = list(out)
    return out


def _group_probe_objects(objects: Sequence[dict]) -> dict[int, list[dict]]:
    groups: dict[int, list[dict]] = {}
    for o in objects:
        groups.setdefault(int(o["image_index"]), []).append(o)
    for imgs in groups.values():
        imgs.sort(key=lambda r: r["object_index"])
    return groups


def _probe_color_shape(capability: str, objects: Sequence[dict]) -> list:
    from ..data import Sample

    out = []
    for o in objects:
        out.append(
            Sample(
                capability=capability,
                image_path=o["image_path"],
                boxes=[list(o["box"])],
                label=None,
                answer_type=None,
                program=None,
                meta={
                    "partition": "probe",
                    "image_index": o["image_index"],
                    "object_index": o["object_index"],
                    "source": "probe_derived_boxes_boxes_only",
                },
            )
        )
    return out


def _probe_spatial(objects: Sequence[dict]) -> list:
    from ..data import Sample

    out = []
    groups = _group_probe_objects(objects)
    for img_index in sorted(groups):
        objs = groups[img_index]
        n = len(objs)
        if n < 2:
            continue
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                out.append(
                    Sample(
                        capability="spatial",
                        image_path=objs[i]["image_path"],
                        boxes=[list(objs[i]["box"]), list(objs[j]["box"])],
                        label=None,  # 无标注 probe：绝不附带 4-bit 标签
                        answer_type=None,
                        program=None,
                        meta={
                            "partition": "probe",
                            "image_index": img_index,
                            "reference_index": objs[i]["object_index"],
                            "target_index": objs[j]["object_index"],
                            "source": "probe_derived_boxes_boxes_only",
                        },
                    )
                )
    return out


def _probe_count_exist(data_dir: Path) -> list:
    """从 probe_queries_unalabeled 的 count/exist 节点构造 D 查询样本（用 build_query_spec）。"""
    from ..data import Sample
    from ..e5.program_executor import build_query_spec  # Lead 提供的公开入口

    path = data_dir / PROBE_FILE
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}")
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            program = rec.get("program") or []
            qa_id = str(rec.get("id"))
            image_path = rec.get("image_path") or image_path_for(rec["clevr_split"], rec["image_filename"])
            for node_index, node in enumerate(program):
                op = node.get("function")
                if op not in ("count", "exist"):
                    continue
                spec = build_query_spec(program, qa_id, op, node_index)
                query_program = list(spec.condition_program) + [
                    {"function": spec.op, "inputs": [spec.condition_root], "value_inputs": []}
                ]
                out.append(
                    Sample(
                        capability="count",
                        image_path=image_path,
                        boxes=[],
                        label=None,  # 无标注：不取 QA answer
                        answer_type=op,
                        program=query_program,
                        meta={
                            "partition": "probe",
                            "qa_id": qa_id,
                            "id": qa_id,
                            "image_index": rec.get("image_index"),
                            "node_index": node_index,
                            "op": op,
                            "source": "probe_queries_unalabeled",
                        },
                    )
                )
    return out


def build_probe_samples(
    capability: str,
    *,
    limit: int = 0,
    seed: int = 0,
    data_dir: str | Path | None = None,
) -> list:
    """构造某能力的无标注 probe 样本；limit>0 时用 seed 无放回抽样。"""
    if capability not in CAPABILITIES:
        raise ValueError(f"未知 capability {capability!r}；可选 {CAPABILITIES}")
    base = Path(data_dir) if data_dir else DERIVED_DIR
    cache_key = (capability, str(base.resolve()))
    if cache_key not in _PROBE_SAMPLES_CACHE:
        if capability in ("color", "shape"):
            samples = _probe_color_shape(capability, load_probe_objects(base))
        elif capability == "spatial":
            samples = _probe_spatial(load_probe_objects(base))
        else:
            samples = _probe_count_exist(base)
        _PROBE_SAMPLES_CACHE[cache_key] = samples
    all_samples = _PROBE_SAMPLES_CACHE[cache_key]
    n = len(all_samples)
    if limit and int(limit) >= 0:
        k = min(int(limit), n)
        if k < n:
            return random.Random(int(seed)).sample(list(all_samples), k)
        return list(all_samples)
    return list(all_samples)


def load_probe_samples_for_capabilities(
    capabilities: Iterable[str],
    *,
    limit: int = 0,
    seed: int = 0,
    data_dir: str | Path | None = None,
) -> dict[str, list]:
    return {c: build_probe_samples(c, limit=limit, seed=seed, data_dir=data_dir) for c in capabilities}


# --------------------------------------------------------------------------- #
# 带标签样本（meta-train / val-dev；支持 image_range、limit、seed）
# --------------------------------------------------------------------------- #
def _extract_image_index(line: bytes) -> int:
    key = b'"image_index":'
    j = line.find(key)
    if j < 0:
        return int(json.loads(line).get("image_index"))
    k = j + len(key)
    while k < len(line) and line[k : k + 1] in (b" ", b"\t"):
        k += 1
    e = k
    while e < len(line) and (line[e : e + 1].isdigit() or line[e : e + 1] == b"-"):
        e += 1
    return int(line[k:e])


def _load_offset_index(capability: str, partition: str) -> dict | None:
    """为单 range partition 建 image_index -> 字节偏移 索引（缓存 temp_work/e3-cache/image_index）。

    返回 {"images": [[image_index, offset], ...], "end": offset, "partitions": {...}} 或 None（多 range）。
    """
    path = DERIVED_DIR / NATIVE_FILES[capability]
    st = path.stat()
    cache_key = f"{path.name}:{partition}"
    if cache_key in _OFFSET_INDEX_CACHE:
        data = _OFFSET_INDEX_CACHE[cache_key]
        if data.get("_size") == st.st_size and data.get("_mtime_ns") == st.st_mtime_ns:
            return data
    cache_dir = IMAGE_INDEX_CACHE_DIR
    cache_file = cache_dir / f"{path.name}.{partition}.offset.json"
    if cache_file.is_file():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            if data.get("size") == st.st_size and data.get("mtime_ns") == st.st_mtime_ns:
                data["_size"] = st.st_size
                data["_mtime_ns"] = st.st_mtime_ns
                _OFFSET_INDEX_CACHE[cache_key] = data
                return data
        except Exception:  # noqa: BLE001
            pass
    jsonl = PartitionedJsonl(path)
    ranges = jsonl.ranges.get(partition, [])
    if len(ranges) != 1:
        return None
    start, end, _count = ranges[0]
    images: list[list[int]] = []
    prev = None
    offset = start
    with open(path, "rb") as f:
        f.seek(start)
        while offset < end:
            line = f.readline()
            if not line:
                break
            idx = _extract_image_index(line)
            if idx != prev:
                images.append([idx, offset])
                prev = idx
            offset += len(line)
    data = {
        "file": path.name,
        "partition": partition,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "images": images,
        "end": offset,
    }
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass  # 缓存写失败不影响读取
    data["_size"] = st.st_size
    data["_mtime_ns"] = st.st_mtime_ns
    _OFFSET_INDEX_CACHE[cache_key] = data
    return data


def _iter_partition_range(capability: str, partition: str, image_range: tuple[int, int] | None):
    """产出 partition 中 image_index ∈ [lo,hi) 的原始记录（若索引可用则直接 seek）。"""
    path = DERIVED_DIR / NATIVE_FILES[capability]
    if image_range is not None:
        lo, hi = int(image_range[0]), int(image_range[1])
        if hi < lo:
            raise ValueError(f"image_range 非法: {(lo, hi)}")
        idx = _load_offset_index(capability, partition)
        if idx is not None:
            images = idx["images"]
            # 第一个 image_index >= lo；第一个 image_index >= hi
            start_off = None
            end_off = idx["end"]
            for image_index, off in images:
                if image_index >= lo and start_off is None:
                    start_off = off
                if image_index >= hi:
                    end_off = off
                    break
            if start_off is None:
                return
            with open(path, "rb") as f:
                f.seek(start_off)
                while f.tell() < end_off:
                    line = f.readline()
                    if not line:
                        break
                    yield json.loads(line)
            return
    # fallback：顺序流（或 image_range 过滤）
    jsonl = PartitionedJsonl(path)
    for rec in jsonl.iter_partition(partition):
        if image_range is not None:
            ii = int(rec.get("image_index", -10**18))
            if ii < int(image_range[0]):
                continue
            if ii >= int(image_range[1]):
                # 分区通常按 image_index 递增；为一般性继续扫描（不假定有序）
                continue
        yield rec


def load_labeled_samples(
    capability: str,
    partition: str = "meta-train",
    *,
    limit: int = 0,
    image_range: Sequence[int] | None = None,
    seed: int = 0,
    shuffle: bool = False,
    data_dir: str | Path | None = None,
) -> list:
    """读取 native_* 的 meta-train / val-dev 带标签样本（禁止 val-test/test）。

    image_range=[lo,hi) 为 image_index 半开区间；limit=0 表示范围内全部。
    shuffle=False：取范围起点起前 limit 条；shuffle=True：在范围内前 ~4×limit 条候选池中用 seed
    无放回抽样（流式近似，非全范围均匀；候选池不足则取实际可用数）。不改变 datasets。
    """
    _ensure_allowed_partition(partition)
    if capability not in CAPABILITIES:
        raise ValueError(f"未知 capability {capability!r}")
    if data_dir is not None:
        # 允许测试提供自定义数据目录；与 DERIVED_DIR 不同时仍走顺序流（避免索引路径混用）
        base = Path(data_dir)
        rng_arg = list(image_range) if image_range is not None else None
        jsonl = PartitionedJsonl(base / NATIVE_FILES[capability])
        samples = []
        for rec in jsonl.iter_partition(partition):
            if rng_arg is not None:
                ii = int(rec.get("image_index", -10**18))
                if ii < int(rng_arg[0]) or ii >= int(rng_arg[1]):
                    continue
            samples.append(record_to_sample(capability, rec))
            if limit and not shuffle and len(samples) >= int(limit):
                break
            if shuffle and limit and len(samples) >= int(limit) * 4:
                break
        if shuffle and limit and len(samples) > int(limit):
            samples = random.Random(int(seed)).sample(samples, int(limit))
        elif limit:
            samples = samples[: int(limit)]
        return samples

    rng = None if image_range is None else (int(image_range[0]), int(image_range[1]))
    pool_size = int(limit) * 4 if (shuffle and limit) else (int(limit) if limit else 0)
    samples = []
    for rec in _iter_partition_range(capability, partition, rng):
        samples.append(record_to_sample(capability, rec))
        if pool_size and len(samples) >= pool_size:
            break
    if shuffle and limit and len(samples) > int(limit):
        samples = random.Random(int(seed)).sample(samples, int(limit))
    elif limit and len(samples) > int(limit):
        samples = samples[: int(limit)]
    return samples


__all__ = [
    "build_probe_samples",
    "load_probe_objects",
    "load_probe_samples_for_capabilities",
    "load_labeled_samples",
    "ALLOWED_LABELED_PARTITIONS",
]
