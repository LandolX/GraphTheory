"""GT oracle provider（仅用于诊断/自验）与数据加载、空间语义核对。

GT 来源
-------
* 物体属性（color/shape/size/material）与 derived boxes：
  ``datasets/derived/clevr_capability/derived_boxes.jsonl``，按 ``partition``
  过滤（注意 train 与 val 的 ``image_index`` 会重叠，**必须**同时按 partition
  过滤）。color/shape 值已与 ``native_color.jsonl`` / ``native_shape.jsonl``
  逐行核对一致（见 docs/14 与 ``audit_native_label_files``）。
* 空间 4-bit 标签：``native_spatial.jsonl``，按有序对
  ``(image_index, reference_index, target_index)`` 取 ``labels``，顺序为
  ``left/right/front/behind``；语义是“**目标**相对**参照**”：
  ``labels[k] == 1`` ⇔ target 在 reference 的关系 k 上（例如 target 在
  reference 左边 ⇒ labels[0]=1）。每对恰 2 个正例。已用 CLEVR val 场景图
  ``relationships`` 对 val-dev 全量核对，0 mismatch（见 ``audit_spatial``）。
* 来源：CLEVR v1.0 场景图没有 GT bbox；derived boxes 是推导近似框。

这不是模型：用 GT oracle 得到的 exact-match 是**执行器诊断上界**，不能当作
模型/专家集群成绩。真实 provider 必须从可替换的四能力头输出预测。
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .program_executor import ExecutionError, ProgramExecutor
from .protocols import (
    COLORS,
    MATERIALS,
    SHAPES,
    SIZES,
    SPATIAL_RELATIONS,
    ImageEvidence,
    QuerySpec,
)

DEFAULT_DERIVED_DIR = "datasets/derived/clevr_capability"
DEFAULT_SCENES_ZIP = "datasets/clevr/CLEVR_v1.0_no_images.zip"
VAL_SCENES_MEMBER = "CLEVR_v1.0/scenes/CLEVR_val_scenes.json"


@dataclass
class GTTables:
    """某个 partition 的 GT 属性与空间标签（按 image_index 索引）。"""

    partition: str = "val-dev"
    n_objects: dict[int, int] = field(default_factory=dict)
    colors: dict[int, tuple[str, ...]] = field(default_factory=dict)
    shapes: dict[int, tuple[str, ...]] = field(default_factory=dict)
    spatial: dict[int, tuple[tuple[tuple[int, ...], ...], ...]] = field(default_factory=dict)


def objects_by_index(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """按 ``object_index`` 0..N-1 返回物体（derived_boxes 行内顺序）。"""
    objs = sorted(record["objects"], key=lambda o: o["object_index"])
    indices = [o["object_index"] for o in objs]
    if indices != list(range(len(objs))):
        raise ValueError(
            f"image_index {record.get('image_index')}: object_index not contiguous: {indices}"
        )
    return objs


def evidence_from_record(record: Mapping[str, Any]) -> ImageEvidence:
    """从 derived_boxes 记录构造感知输入。

    只传递：derived boxes（定位输入）+ size/material oracle 上下文；
    **不**传递 GT color/shape/spatial。
    """
    objs = objects_by_index(record)
    return ImageEvidence(
        image_index=int(record["image_index"]),
        boxes=tuple(tuple(float(x) for x in o["box"]) for o in objs),
        sizes=tuple(str(o["size"]) for o in objs),
        materials=tuple(str(o["material"]) for o in objs),
        image_path=record.get("image_path"),
        image_filename=record.get("image_filename"),
    )


def load_derived_records(
    path: str | Path,
    partition: str = "val-dev",
    image_indices: Iterable[int] | None = None,
) -> dict[int, dict[str, Any]]:
    """流式读取 ``derived_boxes.jsonl``，按 partition（可选 image_index）过滤。"""
    wanted = None if image_indices is None else set(int(i) for i in image_indices)
    records: dict[int, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            # 快速预筛：绝大多数行属于其他 partition，避免对全部行做 JSON 解析
            if partition not in line:
                continue
            row = json.loads(line)
            if row.get("partition") != partition:
                continue
            idx = int(row["image_index"])
            if wanted is not None and idx not in wanted:
                continue
            records[idx] = row
    return records


def load_native_count_records(
    path: str | Path, partition: str = "val-dev"
) -> dict[str, dict[str, Any]]:
    """读取 ``native_count.jsonl`` 中指定 partition 的行（按 QA id 索引）。

    E5 GT oracle 的 count/exist 预测由条件程序 + GT 属性/空间标签精确计算，
    不直接读这些行；本函数留给后续与 D 专家对齐/核对使用。
    """
    out: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if partition not in line:
                continue
            row = json.loads(line)
            if row.get("partition") != partition:
                continue
            out[str(row["id"])] = row
    return out


def gt_tables_from_records(
    records: Mapping[int, Mapping[str, Any]], partition: str = "val-dev"
) -> GTTables:
    """从 derived_boxes 记录构造 GT color/shape 表（不含空间标签）。"""
    tables = GTTables(partition=partition)
    for idx, record in records.items():
        objs = objects_by_index(record)
        tables.n_objects[int(idx)] = len(objs)
        tables.colors[int(idx)] = tuple(str(o["color"]) for o in objs)
        tables.shapes[int(idx)] = tuple(str(o["shape"]) for o in objs)
    return tables


def load_spatial_into(
    tables: GTTables,
    path: str | Path,
    partition: str = "val-dev",
    image_indices: Iterable[int] | None = None,
    require_two_positives: bool = True,
) -> None:
    """读取 ``native_spatial.jsonl`` 填充 ``tables.spatial``。

    要求：每个图像的有序对（i≠j）恰好覆盖一次；labels 为 4 个 0/1；
    默认还要求每对恰 2 个正例（数据口径，docs/11 §4）。
    """
    wanted = None if image_indices is None else set(int(i) for i in image_indices)
    nested: dict[int, list[list[list[int]]]] = {}
    seen: dict[int, int] = {}
    for idx, n in tables.n_objects.items():
        if wanted is not None and idx not in wanted:
            continue
        nested[idx] = [[[0, 0, 0, 0] for _ in range(n)] for _ in range(n)]
        seen[idx] = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if partition not in line:
                continue
            row = json.loads(line)
            if row.get("partition") != partition:
                continue
            idx = int(row["image_index"])
            if idx not in nested:
                continue
            ref = int(row["reference_index"])
            tgt = int(row["target_index"])
            labels = row["labels"]
            n = tables.n_objects[idx]
            if not (0 <= ref < n and 0 <= tgt < n) or ref == tgt:
                raise ValueError(f"image {idx}: invalid spatial pair ({ref},{tgt}) for N={n}")
            if len(labels) != 4 or any(int(b) not in (0, 1) for b in labels):
                raise ValueError(f"image {idx} pair ({ref},{tgt}): invalid labels {labels!r}")
            if require_two_positives and sum(int(b) for b in labels) != 2:
                raise ValueError(
                    f"image {idx} pair ({ref},{tgt}): expected 2 positives, got {labels!r}"
                )
            nested[idx][ref][tgt] = [int(b) for b in labels]
            seen[idx] += 1
    for idx, matrix in nested.items():
        n = tables.n_objects[idx]
        expected = n * (n - 1)
        if seen[idx] != expected:
            raise ValueError(
                f"image {idx}: expected {expected} ordered pairs of spatial labels, got {seen[idx]}"
            )
        tables.spatial[idx] = tuple(
            tuple(tuple(bits) for bits in row) for row in matrix
        )


def load_gt_tables(
    derived_path: str | Path,
    spatial_path: str | Path,
    partition: str = "val-dev",
    image_indices: Iterable[int] | None = None,
) -> tuple[GTTables, dict[int, dict[str, Any]]]:
    """一次性加载 derived 记录 + GT color/shape/spatial 表。"""
    records = load_derived_records(derived_path, partition=partition, image_indices=image_indices)
    tables = gt_tables_from_records(records, partition=partition)
    load_spatial_into(tables, spatial_path, partition=partition, image_indices=image_indices)
    return tables, records


class GTOracleProvider:
    """用 GT 标签实现的 ``CapabilityProvider``（诊断/自验专用）。

    * color/shape：GT 标签（derived_boxes 里的场景图属性）。
    * spatial：GT 4-bit 有序对标签（native_spatial，已与场景图核对）。
    * count/exist：在 GT 标签上用 ``ProgramExecutor(count_source="set")``
      对条件子程序求集合长度/非空，等价于“完美的查询条件化 D 头”。
    """

    name = "gt-oracle-diagnostic"

    def __init__(self, tables: GTTables):
        self.gt = tables

    def _check(self, evidence: ImageEvidence) -> int:
        idx = evidence.image_index
        if idx not in self.gt.n_objects:
            raise ExecutionError(
                "missing_gt", f"no GT tables for image_index {idx} (partition={self.gt.partition})"
            )
        n = self.gt.n_objects[idx]
        if evidence.n_objects != n:
            raise ExecutionError(
                "missing_gt",
                f"image_index {idx}: evidence has {evidence.n_objects} objects, GT has {n}",
            )
        return idx

    def color_labels(self, evidence: ImageEvidence) -> tuple[str, ...]:
        idx = self._check(evidence)
        labels = self.gt.colors.get(idx)
        if labels is None:
            raise ExecutionError("missing_gt", f"no GT colors for image_index {idx}")
        return labels

    def shape_labels(self, evidence: ImageEvidence) -> tuple[str, ...]:
        idx = self._check(evidence)
        labels = self.gt.shapes.get(idx)
        if labels is None:
            raise ExecutionError("missing_gt", f"no GT shapes for image_index {idx}")
        return labels

    def spatial_labels(self, evidence: ImageEvidence):
        idx = self._check(evidence)
        spatial = self.gt.spatial.get(idx)
        if spatial is None:
            raise ExecutionError("missing_gt", f"no GT spatial labels for image_index {idx}")
        return spatial

    def _evaluate_condition(self, evidence: ImageEvidence, query: QuerySpec, op: str):
        if query.op != op:
            raise ExecutionError(
                "provider_error", f"GT oracle asked {op} head with {query.op!r} query"
            )
        program = list(query.condition_program) + [
            {"function": op, "inputs": [query.condition_root], "value_inputs": []}
        ]
        executor = ProgramExecutor(self, count_source="set")
        result = executor.execute(program, evidence, qa_id=query.qa_id)
        return result.raw_value

    def predict_count(self, evidence: ImageEvidence, query: QuerySpec) -> int:
        value = self._evaluate_condition(evidence, query, "count")
        if isinstance(value, bool) or not isinstance(value, int):
            raise ExecutionError("provider_error", f"GT count produced non-int {value!r}")
        return value

    def predict_exist(self, evidence: ImageEvidence, query: QuerySpec) -> bool:
        value = self._evaluate_condition(evidence, query, "exist")
        if not isinstance(value, bool):
            raise ExecutionError("provider_error", f"GT exist produced non-bool {value!r}")
        return value


# ---------------------------------------------------------------------------
# 审计：GT 标签 vs CLEVR 场景图 / native 标签
# ---------------------------------------------------------------------------
def load_val_scenes_from_zip(
    zip_path: str | Path = DEFAULT_SCENES_ZIP, member: str = VAL_SCENES_MEMBER
) -> list[dict[str, Any]]:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as handle:
            data = json.load(handle)
    return data["scenes"]


def audit_spatial(
    scenes: Sequence[Mapping[str, Any]],
    records: Mapping[int, Mapping[str, Any]],
    tables: GTTables,
    partition: str = "val-dev",
) -> dict[str, Any]:
    """用 CLEVR 场景图核对 derived boxes 对齐、GT 属性、空间方向/2-bit 语义。

    核对项：
    1. 物体数/顺序与场景图一致；
    2. derived_boxes.color/shape/size/material 与场景图逐物体一致；
    3. derived center_px 与场景图 pixel_coords 中心一致；
    4. 对所有有序对 (i,j), i≠j：``native_spatial.labels[k] == 1`` ⇔
       ``j in scene.relationships[rel_k][i]``（即 target j 相对 reference i）；
    5. 每对恰 2 个正例；每图像覆盖全部 n(n-1) 有序对；
    6. 记录“按像素 2D 坐标直推左右/前后”与 GT 标签不一致的比例，说明为什么
       必须用场景图/标签而不是 2D 框几何猜空间关系。
    """
    n_images = 0
    n_objects = 0
    n_pairs = 0
    attr_mismatch = 0
    center_mismatch = 0
    spatial_mismatch = 0
    positive_hist: dict[str, int] = {}
    seen_pairs = 0
    # 2D 启发式与 GT 的对比（仅统计，不作为执行依据）
    left_pairs = 0
    left_px_disagree = 0
    front_pairs = 0
    front_py_disagree = 0
    rel_order = list(SPATIAL_RELATIONS)
    for scene in scenes:
        idx = int(scene["image_index"])
        if idx not in records:
            continue
        if int(scene.get("image_index", -1)) != idx:
            continue
        record = records[idx]
        derived_objs = objects_by_index(record)
        scene_objs = scene["objects"]
        n_images += 1
        if len(derived_objs) != len(scene_objs):
            attr_mismatch += 1
            continue
        n = len(scene_objs)
        n_objects += n
        for obj, sobj in zip(derived_objs, scene_objs):
            for key in ("color", "shape", "size", "material"):
                if str(obj[key]) != str(sobj[key]):
                    attr_mismatch += 1
            center = sobj["pixel_coords"][:2]
            if tuple(round(float(x), 6) for x in obj["center_px"]) != tuple(
                round(float(x), 6) for x in center
            ):
                center_mismatch += 1
        # 有序对核对
        if tables.spatial.get(idx) is None:
            spatial_mismatch += n * (n - 1)
            continue
        relationships = scene["relationships"]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                n_pairs += 1
                seen_pairs += 1
                expected = tuple(
                    1 if j in relationships[rel_order[k]][i] else 0 for k in range(4)
                )
                got = tuple(tables.spatial[idx][i][j])
                positive_hist[str(sum(got))] = positive_hist.get(str(sum(got)), 0) + 1
                if got != expected:
                    spatial_mismatch += 1
                if got[0] == 1:  # left
                    left_pairs += 1
                    if float(derived_objs[j]["center_px"][0]) >= float(
                        derived_objs[i]["center_px"][0]
                    ):
                        left_px_disagree += 1
                if got[2] == 1:  # front
                    front_pairs += 1
                    if float(derived_objs[j]["center_px"][1]) <= float(
                        derived_objs[i]["center_px"][1]
                    ):
                        front_py_disagree += 1
    result: dict[str, Any] = {
        "partition": partition,
        "n_images": n_images,
        "n_objects": n_objects,
        "n_ordered_pairs": n_pairs,
        "object_count_and_attribute_mismatches": attr_mismatch,
        "pixel_center_mismatches": center_mismatch,
        "spatial_label_mismatches_vs_scene_relationships": spatial_mismatch,
        "positive_count_histogram": positive_hist,
        "gt_signature": {
            "spatial_label_order": rel_order,
            "semantics": "labels[k]==1 iff target j stands in relation k to reference i (matches scene.relationships[k][i])",
            "pairs_covered": seen_pairs,
        },
        "pixel_2d_heuristic_vs_gt": {
            "left_pairs": left_pairs,
            "left_gt_but_pixel_x_not_smaller": left_px_disagree,
            "front_pairs": front_pairs,
            "front_gt_but_pixel_y_not_larger": front_py_disagree,
            "note": "2D pixel heuristics are not equivalent to CLEVR 3D camera-frame relations; spatial must come from the provider, not box geometry.",
        },
    }
    result["pass"] = (
        attr_mismatch == 0
        and center_mismatch == 0
        and spatial_mismatch == 0
        and set(positive_hist.keys()) == {"2"}
    )
    return result


def audit_native_label_files(
    records: Mapping[int, Mapping[str, Any]],
    partition: str = "val-dev",
    native_color_path: str | Path = f"{DEFAULT_DERIVED_DIR}/native_color.jsonl",
    native_shape_path: str | Path = f"{DEFAULT_DERIVED_DIR}/native_shape.jsonl",
) -> dict[str, Any]:
    """核对 native_color / native_shape 与 derived_boxes（color/shape/box）一致。"""
    out: dict[str, Any] = {}
    for attr, path in (("color", native_color_path), ("shape", native_shape_path)):
        rows = 0
        value_mismatch = 0
        box_mismatch = 0
        missing = 0
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if partition not in line:
                    continue
                row = json.loads(line)
                if row.get("partition") != partition:
                    continue
                rows += 1
                idx = int(row["image_index"])
                record = records.get(idx)
                if record is None:
                    missing += 1
                    continue
                objs = objects_by_index(record)
                oi = int(row["object_index"])
                if not (0 <= oi < len(objs)):
                    missing += 1
                    continue
                obj = objs[oi]
                if str(obj[attr]) != str(row[attr]):
                    value_mismatch += 1
                if tuple(float(x) for x in obj["box"]) != tuple(float(x) for x in row["box"]):
                    box_mismatch += 1
        out[f"native_{attr}"] = {
            "rows": rows,
            "value_mismatches_vs_derived": value_mismatch,
            "box_mismatches_vs_derived": box_mismatch,
            "missing_or_unmatched": missing,
            "pass": value_mismatch == 0 and box_mismatch == 0 and missing == 0,
        }
    out["pass"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict))
    return out
