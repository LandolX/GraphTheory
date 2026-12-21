"""把 E1/E2 专家预测转成 E5 ``CapabilityProvider`` 的适配器草案。

当前状态
--------
* **真实模型 provider 未实现**（不加载 checkpoint、不读图）；本文件只提供
  “预测表 → provider”的适配器，以及把统一四头 logits 转成标签口径的工具。
* 没有跑过任何真实专家/集群：``scripts/eval_composite.py --provider expert|cluster``
  仍明确 NotImplemented，不会编造模型成绩。
* 适配器的预期输入（未来由 E1/E2/E5 推理脚本落盘）：

  ``image_predictions.jsonl``（每图像一行，物体顺序 = derived_boxes 的
  ``object_index`` 顺序）::

      {"image_index": 0,
       "color": ["blue", ...],              # [N]，在 COLORS 中；或 color_logits [N,8]
       "shape": ["cube", ...],              # [N]，在 SHAPES 中；或 shape_logits [N,3]
       "spatial": [[[0,1,1,0], ...], ...]   # [N,N,4]，0/1；或 spatial_logits [N,N,4]
      }

  ``query_predictions.jsonl``（每条 QA 一行；count/exist 按
  ``(qa_id, program 中 count/exist 节点下标)`` 存，因为计数比较题有多个
  count 节点、每个节点是一次独立查询）::

      {"id": "val:0",
       "counts": {"4": 2},                  # node_index -> int 0..10（或 [11] logits）
       "exists": {"5": false}               # node_index -> bool/0/1/yes/no（或 [2] logits）
      }

  真实专家 adapter 的职责：对每个图像/查询调用模型，把 ``color_logits``、
  ``shape_logits``、``spatial_logits``、``count_logits``、``exist_logits``
  按 docs/10 §3.1 的固定标签顺序转成上述标签并落盘，然后由
  :class:`PredictionTableProvider` 喂给程序执行器。这样 E5 只依赖预测表，
  不绑定模型实现。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .protocols import (
    COLORS,
    CapabilityMissingError,
    EXIST_VALUES,
    InvalidPredictionError,
    MissingPredictionError,
    QuerySpec,
    SHAPES,
    ImageEvidence,
)


def _as_list(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def argmax(values: Sequence[float]) -> int:
    if len(values) == 0:
        raise InvalidPredictionError("argmax on empty sequence")
    best_i = 0
    best_v = values[0]
    for i in range(1, len(values)):
        v = values[i]
        if v > best_v:
            best_i, best_v = i, v
    return best_i


def labels_from_logits(logits: Any, vocab: Sequence[str]) -> tuple[str, ...]:
    """``[N, len(vocab)]`` logits/probs → ``N`` 个标签（argmax）。"""
    rows = _as_list(logits)
    if len(rows) == 0:
        return ()
    out = []
    for row in rows:
        row = _as_list(row)
        if len(row) != len(vocab):
            raise InvalidPredictionError(
                f"logits row has {len(row)} classes, expected {len(vocab)} for {vocab}"
            )
        out.append(vocab[argmax(row)])
    return tuple(out)


def spatial_from_logits(logits: Any) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """``[N,N,4]`` 独立二值 logits → 0/1（阈值 0，即 sigmoid>0.5）。"""
    rows = _as_list(logits)
    n = len(rows)
    out_rows = []
    for i in range(n):
        row = _as_list(rows[i])
        if len(row) != n:
            raise InvalidPredictionError(
                f"spatial_logits row {i} has {len(row)} entries, expected {n}"
            )
        out_row = []
        for j in range(n):
            entry = _as_list(row[j])
            if len(entry) != 4:
                raise InvalidPredictionError(
                    f"spatial_logits[{i}][{j}] has {len(entry)} predicates, expected 4"
                )
            out_row.append(tuple(1 if float(v) > 0.0 else 0 for v in entry))
        out_rows.append(tuple(out_row))
    return tuple(out_rows)


def postprocess_image_heads(
    color_logits: Any = None,
    shape_logits: Any = None,
    spatial_logits: Any = None,
    *,
    color_labels: Sequence[str] | None = None,
    shape_labels: Sequence[str] | None = None,
    spatial_labels: Any = None,
) -> dict[str, Any]:
    """统一四头里的 object/pair 输出 → E5 标签口径（草案）。

    E1/E2 模型输出 ``color_logits[B,N,8]``、``shape_logits[B,N,3]``、
    ``spatial_logits[B,N,N,4]``；这里接受单图（去掉 batch 维）的数组。
    空间是 4 个独立二值谓词，按 >0（sigmoid>0.5）阈值化，不做 4-class softmax。
    """
    out: dict[str, Any] = {}
    if color_labels is not None:
        out["color"] = list(color_labels)
    elif color_logits is not None:
        out["color"] = list(labels_from_logits(color_logits, COLORS))
    if shape_labels is not None:
        out["shape"] = list(shape_labels)
    elif shape_logits is not None:
        out["shape"] = list(labels_from_logits(shape_logits, SHAPES))
    if spatial_labels is not None:
        out["spatial"] = spatial_labels
    elif spatial_logits is not None:
        out["spatial"] = spatial_from_logits(spatial_logits)
    return out


def postprocess_query_heads(
    count_logits: Any = None,
    exist_logits: Any = None,
) -> dict[str, Any]:
    """单次 count/exist 查询的 logits → 标签口径（草案）。"""
    out: dict[str, Any] = {}
    if count_logits is not None:
        row = _as_list(count_logits)
        if len(row) != 11:
            raise InvalidPredictionError(f"count_logits must have 11 classes, got {len(row)}")
        out["count"] = argmax(row)
    if exist_logits is not None:
        row = _as_list(exist_logits)
        if len(row) != 2:
            raise InvalidPredictionError(f"exist_logits must have 2 classes, got {len(row)}")
        out["exist"] = bool(argmax(row))
    return out


# ---------------------------------------------------------------------------
# 预测表
# ---------------------------------------------------------------------------
def _normalize_spatial(raw: Any, n: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
    rows = _as_list(raw)
    if len(rows) == n and all(isinstance(r, (list, tuple)) or hasattr(r, "tolist") for r in rows):
        # 可能是 N x N x 4（嵌套）或 N x (N*4)（扁平行）
        first = _as_list(rows[0]) if n else []
        if n and len(first) == n:
            nested = []
            for i in range(n):
                row = _as_list(rows[i])
                if len(row) != n:
                    raise InvalidPredictionError(
                        f"spatial row {i} has {len(row)} columns, expected {n}"
                    )
                nested.append(
                    tuple(
                        tuple(int(b) for b in _as_list(row[j])) for j in range(n)
                    )
                )
            return tuple(nested)
    # 扁平 N*N*4
    flat = _as_list(raw)
    if len(flat) == n * n * 4:
        out = []
        k = 0
        for i in range(n):
            row = []
            for j in range(n):
                row.append(tuple(int(b) for b in flat[k : k + 4]))
                k += 4
            out.append(tuple(row))
        return tuple(out)
    raise InvalidPredictionError(
        f"spatial prediction shape not understood (n={n}, outer len={len(flat)})"
    )


@dataclass(frozen=True)
class ImagePrediction:
    image_index: int
    color: tuple[str, ...] | None = None
    shape: tuple[str, ...] | None = None
    spatial: tuple[tuple[tuple[int, ...], ...], ...] | None = None


@dataclass(frozen=True)
class QueryPrediction:
    qa_id: str
    counts: dict[int, int] = field(default_factory=dict)
    exists: dict[int, bool] = field(default_factory=dict)


def _parse_image_row(row: Mapping[str, Any]) -> ImagePrediction:
    idx = int(row["image_index"])
    color = None
    shape = None
    spatial = None
    num_objects = row.get("num_objects")
    if "color" in row and row["color"] is not None:
        color = tuple(str(v) for v in row["color"])
        if num_objects is None:
            num_objects = len(color)
    elif "color_logits" in row and row["color_logits"] is not None:
        color = labels_from_logits(row["color_logits"], COLORS)
        if num_objects is None:
            num_objects = len(color)
    if "shape" in row and row["shape"] is not None:
        shape = tuple(str(v) for v in row["shape"])
    elif "shape_logits" in row and row["shape_logits"] is not None:
        shape = labels_from_logits(row["shape_logits"], SHAPES)
    if color is not None and shape is not None and len(color) != len(shape):
        raise InvalidPredictionError(
            f"image {idx}: color has {len(color)} labels, shape has {len(shape)}"
        )
    n = num_objects
    if n is None and color is not None:
        n = len(color)
    if n is None and shape is not None:
        n = len(shape)
    if "spatial" in row and row["spatial"] is not None:
        if n is None:
            sp_rows = _as_list(row["spatial"])
            n = len(sp_rows)
        spatial = _normalize_spatial(row["spatial"], n)
    elif "spatial_logits" in row and row["spatial_logits"] is not None:
        spatial = spatial_from_logits(row["spatial_logits"])
    return ImagePrediction(image_index=idx, color=color, shape=shape, spatial=spatial)


def _parse_query_row(row: Mapping[str, Any]) -> QueryPrediction:
    qa_id = str(row.get("id", row.get("qa_id", "")))
    if not qa_id:
        raise InvalidPredictionError("query prediction row without id/qa_id")
    raw_counts = row.get("counts", row.get("count", {}) or {})
    raw_exists = row.get("exists", row.get("exist", {}) or {})
    counts: dict[int, int] = {}
    exists: dict[int, bool] = {}
    for key, value in raw_counts.items():
        node = int(key)
        if isinstance(value, (list, tuple)) and len(value) == 11:
            counts[node] = argmax([float(v) for v in value])
        elif isinstance(value, Mapping) and "logits" in value:
            counts[node] = argmax([float(v) for v in value["logits"]])
        else:
            counts[node] = int(value)
    for key, value in raw_exists.items():
        node = int(key)
        if isinstance(value, bool):
            exists[node] = value
        elif isinstance(value, str) and value in EXIST_VALUES:
            exists[node] = value == "yes"
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            exists[node] = bool(argmax([float(v) for v in value]))
        elif isinstance(value, Mapping) and "logits" in value:
            exists[node] = bool(argmax([float(v) for v in value["logits"]]))
        else:
            exists[node] = int(value) == 1
    return QueryPrediction(qa_id=qa_id, counts=counts, exists=exists)


def load_image_predictions(path: str | Path) -> dict[int, ImagePrediction]:
    out: dict[int, ImagePrediction] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            pred = _parse_image_row(json.loads(line))
            out[pred.image_index] = pred
    return out


def load_query_predictions(path: str | Path) -> dict[str, QueryPrediction]:
    out: dict[str, QueryPrediction] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            pred = _parse_query_row(json.loads(line))
            out[pred.qa_id] = pred
    return out


class PredictionTableProvider:
    """由预测表驱动的 ``CapabilityProvider``（P-A 单专家或能力子集）。

    参数为 None 时该能力视为“缺失”（访问会抛 ``CapabilityMissingError``），
    因此同一个类也可以作为 P-B 集群聚合的一个能力来源。
    """

    def __init__(
        self,
        image_predictions: Mapping[int, ImagePrediction] | None = None,
        query_predictions: Mapping[str, QueryPrediction] | None = None,
        name: str = "prediction-table",
    ):
        self.image_predictions = dict(image_predictions or {})
        self.query_predictions = dict(query_predictions or {})
        self.name = name

    def _image(self, evidence: ImageEvidence) -> ImagePrediction:
        pred = self.image_predictions.get(evidence.image_index)
        if pred is None:
            raise MissingPredictionError(
                f"{self.name}: no image prediction for image_index {evidence.image_index}"
            )
        return pred

    def color_labels(self, evidence: ImageEvidence) -> tuple[str, ...]:
        pred = self._image(evidence)
        if pred.color is None:
            raise CapabilityMissingError(f"{self.name}: no color predictions")
        if len(pred.color) != evidence.n_objects:
            raise InvalidPredictionError(
                f"{self.name}: color has {len(pred.color)} labels for {evidence.n_objects} objects"
            )
        return pred.color

    def shape_labels(self, evidence: ImageEvidence) -> tuple[str, ...]:
        pred = self._image(evidence)
        if pred.shape is None:
            raise CapabilityMissingError(f"{self.name}: no shape predictions")
        if len(pred.shape) != evidence.n_objects:
            raise InvalidPredictionError(
                f"{self.name}: shape has {len(pred.shape)} labels for {evidence.n_objects} objects"
            )
        return pred.shape

    def spatial_labels(self, evidence: ImageEvidence):
        pred = self._image(evidence)
        if pred.spatial is None:
            raise CapabilityMissingError(f"{self.name}: no spatial predictions")
        if len(pred.spatial) != evidence.n_objects:
            raise InvalidPredictionError(
                f"{self.name}: spatial has {len(pred.spatial)} rows for {evidence.n_objects} objects"
            )
        return pred.spatial

    def _query(self, query: QuerySpec) -> QueryPrediction:
        pred = self.query_predictions.get(query.qa_id)
        if pred is None:
            raise MissingPredictionError(
                f"{self.name}: no query prediction for qa_id {query.qa_id!r}"
            )
        return pred

    def predict_count(self, evidence: ImageEvidence, query: QuerySpec) -> int:
        pred = self._query(query)
        if query.node_index not in pred.counts:
            raise MissingPredictionError(
                f"{self.name}: no count prediction for qa_id {query.qa_id!r} node {query.node_index}"
            )
        return pred.counts[query.node_index]

    def predict_exist(self, evidence: ImageEvidence, query: QuerySpec) -> bool:
        pred = self._query(query)
        if query.node_index not in pred.exists:
            raise MissingPredictionError(
                f"{self.name}: no exist prediction for qa_id {query.qa_id!r} node {query.node_index}"
            )
        return pred.exists[query.node_index]


class CompositeCapabilityProvider:
    """P-B 集群聚合：每个能力取指定专家/来源的预测。

    例如 color 来自 A 专家、shape 来自 B、spatial 来自 C、count/exist 来自 D；
    每个来源是实现了对应方法的 provider（通常是一个只带本能力预测表的
    :class:`PredictionTableProvider`）。当前只是接口草案，未接真实模型。
    """

    def __init__(
        self,
        color_provider,
        shape_provider,
        spatial_provider,
        count_provider,
        name: str = "cluster-composite",
    ):
        self.color_provider = color_provider
        self.shape_provider = shape_provider
        self.spatial_provider = spatial_provider
        self.count_provider = count_provider
        self.name = name

    def color_labels(self, evidence: ImageEvidence):
        return self.color_provider.color_labels(evidence)

    def shape_labels(self, evidence: ImageEvidence):
        return self.shape_provider.shape_labels(evidence)

    def spatial_labels(self, evidence: ImageEvidence):
        return self.spatial_provider.spatial_labels(evidence)

    def predict_count(self, evidence: ImageEvidence, query: QuerySpec):
        return self.count_provider.predict_count(evidence, query)

    def predict_exist(self, evidence: ImageEvidence, query: QuerySpec):
        return self.count_provider.predict_exist(evidence, query)


# ---------------------------------------------------------------------------
# 便捷构造（草案）
# ---------------------------------------------------------------------------
def build_expert_provider(
    image_predictions_path: str | Path | None = None,
    query_predictions_path: str | Path | None = None,
    name: str = "expert",
    image_predictions: Mapping[int, ImagePrediction] | None = None,
    query_predictions: Mapping[str, QueryPrediction] | None = None,
) -> PredictionTableProvider:
    """P-A per-expert composite 的 provider 构造（一名专家四头预测）。"""
    if image_predictions is None and image_predictions_path is not None:
        image_predictions = load_image_predictions(image_predictions_path)
    if query_predictions is None and query_predictions_path is not None:
        query_predictions = load_query_predictions(query_predictions_path)
    return PredictionTableProvider(image_predictions, query_predictions, name=name)


def build_cluster_provider(
    color: PredictionTableProvider,
    shape: PredictionTableProvider,
    spatial: PredictionTableProvider,
    count: PredictionTableProvider,
    name: str = "cluster",
) -> CompositeCapabilityProvider:
    """P-B cluster aggregation 的 provider 构造（按能力选择专家）。"""
    return CompositeCapabilityProvider(color, shape, spatial, count, name=name)


# ---------------------------------------------------------------------------
# 从 train-core（task-8）的 --dump-predictions 原生标签样本格式转换
# ---------------------------------------------------------------------------
# train-core `src/adtl/train.py::evaluate_capability` 的 dump 是“逐原生标签样本”
# JSONL（单 capability），不是 E5 的两级表。行形状（2026-12-18 与 train-core 确认，
# 见 src/adtl/train.py 350-404 行）：
#   color  : {"capability":"color","meta":{"partition","image_index","object_index",...},
#             "target":"red","prediction":"red","probs":[8]}
#   shape  : 同上（3 类）
#   spatial: {"capability":"spatial","meta":{"image_index","reference_index","target_index"},
#             "target":[4],"prediction":[4],"probs":[4]}
#   count  : {"capability":"count","answer_type":"count"|"exist",
#             "meta":{"id","image_index",...},"program":[...],"target":int,
#             "prediction":int,"count_probs":[11],"exist_probs":[2]}
#
# 转换限制（必须知道）：
#   * color/shape/spatial 的 dump 只覆盖 native 标签样本；若 dump 有 limit 或缺失，
#     图像级预测会缺该能力/整图（→ capability_missing / missing_prediction），
#     不会用 GT 补洞。
#   * count dump 只覆盖 native_count 的原有 R={count} 题（val-dev 149 条）；E5 中
#     的计数比较题（两 count 节点）与其它 R(t) 里的 count/exist 节点没有对应 dump
#     行，转换后这些查询仍然缺失（→ missing_prediction）。要完整跑 E5 的真实模型
#     成绩，必须用真实模型对每个 QuerySpec 的 query program 前向（`--provider
#     expert` 仍未实现）。
#   * 不使用 target 字段（只取 prediction/probs）；不读 GT 补预测。
# ---------------------------------------------------------------------------


def _argmax_or_none(probs: Any):
    if probs is None:
        return None
    return argmax([float(v) for v in _as_list(probs)])


def predictions_from_native_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    num_objects_by_image: Mapping[int, int] | None = None,
    partition: str | None = "val-dev",
) -> tuple[dict[int, ImagePrediction], dict[str, QueryPrediction]]:
    """把 train-core 逐原生样本 dump 行聚合成 E5 的图像表 + 查询表。

    仅对 ``meta.partition == partition`` 的行（若行内无 partition 字段则包含）。
    返回 ``(image_predictions, query_predictions)``，可直接传给
    :class:`PredictionTableProvider` / :func:`build_expert_provider`。
    """
    color_map: dict[int, dict[int, str]] = {}
    shape_map: dict[int, dict[int, str]] = {}
    spatial_map: dict[int, dict[tuple[int, int], tuple[int, ...]]] = {}
    count_acc: dict[str, dict[int, int]] = {}
    exist_acc: dict[str, dict[int, bool]] = {}
    explicit_n = (
        {int(k): int(v) for k, v in num_objects_by_image.items()}
        if num_objects_by_image is not None
        else {}
    )

    for row in rows:
        if not isinstance(row, Mapping):
            continue
        meta = row.get("meta") or {}
        if not isinstance(meta, Mapping):
            continue
        row_partition = meta.get("partition")
        if partition is not None and row_partition is not None and row_partition != partition:
            continue
        capability = row.get("capability")
        if capability == "color":
            image_index = meta.get("image_index")
            object_index = meta.get("object_index")
            if image_index is None or object_index is None:
                continue
            label = row.get("prediction")
            if label is None:
                label = _argmax_or_none(row.get("probs"))
                if label is not None:
                    label = COLORS[int(label)]
            if isinstance(label, int):
                label = COLORS[label]
            color_map.setdefault(int(image_index), {})[int(object_index)] = str(label)
        elif capability == "shape":
            image_index = meta.get("image_index")
            object_index = meta.get("object_index")
            if image_index is None or object_index is None:
                continue
            label = row.get("prediction")
            if label is None:
                label = _argmax_or_none(row.get("probs"))
                if label is not None:
                    label = SHAPES[int(label)]
            if isinstance(label, int):
                label = SHAPES[label]
            shape_map.setdefault(int(image_index), {})[int(object_index)] = str(label)
        elif capability == "spatial":
            image_index = meta.get("image_index")
            ref = meta.get("reference_index")
            tgt = meta.get("target_index")
            if image_index is None or ref is None or tgt is None:
                continue
            bits = row.get("prediction")
            if bits is None and row.get("probs") is not None:
                bits = [1 if float(p) > 0.5 else 0 for p in _as_list(row["probs"])]
            if bits is None:
                continue
            spatial_map.setdefault(int(image_index), {})[
                (int(ref), int(tgt))
            ] = tuple(int(b) for b in _as_list(bits))
        elif capability == "count":
            qa_id = meta.get("id", row.get("id"))
            answer_type = row.get("answer_type")
            program = row.get("program") or []
            if not qa_id or not program:
                continue
            last_function = program[-1].get("function") if isinstance(program[-1], Mapping) else None
            if answer_type == "count":
                if last_function != "count":
                    continue
                value = row.get("prediction")
                if value is None:
                    value = _argmax_or_none(row.get("count_probs"))
                if value is None:
                    continue
                count_acc.setdefault(str(qa_id), {})[len(program) - 1] = int(value)
            elif answer_type == "exist":
                if last_function != "exist":
                    continue
                value = row.get("prediction")
                if value is None:
                    value = _argmax_or_none(row.get("exist_probs"))
                if value is None:
                    continue
                if isinstance(value, bool):
                    bit = value
                elif isinstance(value, str):
                    bit = value == "yes"
                else:
                    bit = int(value) == 1
                exist_acc.setdefault(str(qa_id), {})[len(program) - 1] = bit

    image_ids = set(color_map) | set(shape_map) | set(spatial_map) | set(explicit_n)
    image_predictions: dict[int, ImagePrediction] = {}
    for image_index in sorted(image_ids):
        color_objs = color_map.get(image_index, {})
        shape_objs = shape_map.get(image_index, {})
        pairs = spatial_map.get(image_index, {})
        if image_index in explicit_n:
            n = explicit_n[image_index]
        else:
            candidates = []
            for mapping in (color_objs, shape_objs):
                if mapping:
                    candidates.append(max(mapping) + 1)
            if pairs:
                candidates.append(max(max(i, j) for i, j in pairs) + 1)
            n = max(candidates) if candidates else 0
        if n <= 0:
            continue
        color = (
            tuple(color_objs[i] for i in range(n))
            if all(i in color_objs for i in range(n))
            else None
        )
        shape = (
            tuple(shape_objs[i] for i in range(n))
            if all(i in shape_objs for i in range(n))
            else None
        )
        spatial = None
        if all((i, j) in pairs for i in range(n) for j in range(n) if i != j):
            matrix = [[[0, 0, 0, 0] for _ in range(n)] for _ in range(n)]
            for (i, j), bits in pairs.items():
                if 0 <= i < n and 0 <= j < n:
                    matrix[i][j] = list(bits)
            spatial = tuple(tuple(tuple(bits) for bits in row) for row in matrix)
        if color is None and shape is None and spatial is None:
            continue
        image_predictions[image_index] = ImagePrediction(
            image_index=image_index, color=color, shape=shape, spatial=spatial
        )

    qa_ids = set(count_acc) | set(exist_acc)
    query_predictions = {
        qa_id: QueryPrediction(
            qa_id=qa_id,
            counts=count_acc.get(qa_id, {}),
            exists=exist_acc.get(qa_id, {}),
        )
        for qa_id in qa_ids
    }
    return image_predictions, query_predictions


def num_objects_by_image_from_derived(
    derived_boxes_path: str | Path, partition: str = "val-dev"
) -> dict[int, int]:
    """从 derived_boxes.jsonl 取每图物体数（只用于确定预测表长度，不取属性）。"""
    from .oracle import load_derived_records

    records = load_derived_records(derived_boxes_path, partition=partition)
    return {img_idx: len(rec.get("objects", [])) for img_idx, rec in records.items()}


def convert_native_prediction_dumps(
    dump_paths: str | Path | Sequence[str | Path],
    *,
    image_predictions_out: str | Path | None = None,
    query_predictions_out: str | Path | None = None,
    partition: str | None = "val-dev",
    num_objects_by_image: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    """读取 train-core dump JSONL（可多个），写 E5 两级预测表并返回统计。

    仅做格式转换；不加载模型、不修改 dump、不使用 GT ``target``。
    """
    if isinstance(dump_paths, (str, Path)):
        paths = [Path(dump_paths)]
    else:
        paths = [Path(p) for p in dump_paths]
    rows: list[dict[str, Any]] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    images, queries = predictions_from_native_rows(
        rows, num_objects_by_image=num_objects_by_image, partition=partition
    )
    if image_predictions_out is not None:
        out_path = Path(image_predictions_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            for image_index in sorted(images):
                pred = images[image_index]
                row: dict[str, Any] = {"image_index": image_index}
                if pred.color is not None:
                    row["color"] = list(pred.color)
                if pred.shape is not None:
                    row["shape"] = list(pred.shape)
                if pred.spatial is not None:
                    row["spatial"] = [
                        [list(bits) for bits in r] for r in pred.spatial
                    ]
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if query_predictions_out is not None:
        out_path = Path(query_predictions_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            for qa_id in sorted(queries):
                pred = queries[qa_id]
                row = {
                    "id": qa_id,
                    "counts": {str(k): v for k, v in sorted(pred.counts.items())},
                    "exists": {str(k): v for k, v in sorted(pred.exists.items())},
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "dump_files": [str(p) for p in paths],
        "n_dump_rows": len(rows),
        "n_images": len(images),
        "n_queries": len(queries),
        "images_with_color": sum(1 for p in images.values() if p.color is not None),
        "images_with_shape": sum(1 for p in images.values() if p.shape is not None),
        "images_with_spatial": sum(1 for p in images.values() if p.spatial is not None),
        "query_count_nodes": sum(len(q.counts) for q in queries.values()),
        "query_exist_nodes": sum(len(q.exists) for q in queries.values()),
        "partition": partition,
    }


def write_prediction_tables(
    image_predictions: Mapping[int, ImagePrediction],
    query_predictions: Mapping[str, QueryPrediction],
    output_dir: str | Path,
    *,
    image_filename: str = "image_predictions.jsonl",
    query_filename: str = "query_predictions.jsonl",
) -> dict[str, str]:
    """写 E5 两级预测表（image_predictions.jsonl / query_predictions.jsonl）。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    image_path = out / image_filename
    with open(image_path, "w", encoding="utf-8") as handle:
        for image_index in sorted(image_predictions):
            pred = image_predictions[image_index]
            row: dict[str, Any] = {"image_index": image_index}
            if pred.color is not None:
                row["color"] = list(pred.color)
            if pred.shape is not None:
                row["shape"] = list(pred.shape)
            if pred.spatial is not None:
                row["spatial"] = [[list(bits) for bits in r] for r in pred.spatial]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    query_path = out / query_filename
    with open(query_path, "w", encoding="utf-8") as handle:
        for qa_id in sorted(query_predictions):
            pred = query_predictions[qa_id]
            row = {
                "id": qa_id,
                "counts": {str(k): int(v) for k, v in sorted(pred.counts.items())},
                "exists": {str(k): bool(v) for k, v in sorted(pred.exists.items())},
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"image_predictions": str(image_path), "query_predictions": str(query_path)}
