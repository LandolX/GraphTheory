"""E5 provider protocols and shared data structures.

E5 的目标是“在可替换的能力预测上执行 CLEVR 功能程序”。这里只定义接口与
固定标签口径，不包含任何模型或训练代码。

重要边界（见 docs/10 §3、docs/11 §3）：

* ``color`` / ``shape`` / ``spatial`` / ``count`` 四个能力必须来自可替换的
  ``CapabilityProvider``（GT oracle 也实现这个接口，仅用于诊断/自验）。
* ``size`` / ``material`` 是非目标属性，允许作为 oracle 上下文随图像输入
  （``ImageEvidence.sizes`` / ``ImageEvidence.materials``）；它们不进入四能力
  评分，也不代表模型预测。
* ``ImageEvidence`` **不包含** GT color/shape/spatial；真实 provider 只能看到
  图像、derived boxes 和 size/material oracle 上下文。GT 标签由
  ``adtl.e5.oracle.GTOracleProvider`` 单独持有，避免把真值误传给模型。
* CLEVR 没有 GT bbox；``ImageEvidence.boxes`` 来自 ``derived_boxes.jsonl``，
  是推导近似框（定位输入，不是 GT bbox）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

# ---------------------------------------------------------------------------
# 固定标签口径（与 datasets/derived/clevr_capability/splits.json 的
# label_space 一致；顺序即 logits 的类别顺序）
# ---------------------------------------------------------------------------
COLORS = ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow")
SHAPES = ("cube", "sphere", "cylinder")
SPATIAL_RELATIONS = ("left", "right", "front", "behind")
SIZES = ("small", "large")
MATERIALS = ("rubber", "metal")
COUNT_VALUES = tuple(range(11))  # 0..10
EXIST_VALUES = ("no", "yes")  # 索引 0=no, 1=yes

CAPABILITY_ORDER = ("color", "shape", "spatial", "count")

# 程序函数 -> R(t) 能力（size/material 不是能力，仅 oracle 上下文）
FUNCTION_TO_CAPABILITY = {
    "filter_color": "color",
    "query_color": "color",
    "same_color": "color",
    "equal_color": "color",
    "filter_shape": "shape",
    "query_shape": "shape",
    "same_shape": "shape",
    "equal_shape": "shape",
    "relate": "spatial",
    "count": "count",
    "exist": "count",
}

# 26 个在 qa_train / qa_val_dev 中实际出现的 CLEVR 函数（统计见 docs/14）
KNOWN_FUNCTIONS = frozenset(
    {
        "scene",
        "filter_color",
        "filter_shape",
        "filter_size",
        "filter_material",
        "unique",
        "relate",
        "same_color",
        "same_shape",
        "same_size",
        "same_material",
        "union",
        "intersect",
        "count",
        "exist",
        "query_color",
        "query_shape",
        "query_size",
        "query_material",
        "equal_color",
        "equal_shape",
        "equal_size",
        "equal_material",
        "equal_integer",
        "greater_than",
        "less_than",
    }
)


class CapabilityMissingError(RuntimeError):
    """providers 可抛：当前专家没有该能力头 / 未实现该查询。"""


class MissingPredictionError(KeyError):
    """providers 可抛：预测表里缺少该图像或该 (qa_id, node_index) 记录。"""


class InvalidPredictionError(ValueError):
    """providers 可抛：预测值不在标签口径内（执行器也会再校验）。"""


@dataclass(frozen=True)
class ImageEvidence:
    """一次 E5 执行可用的“感知输入”。

    Attributes
    ----------
    image_index:
        CLEVR 图像索引（与 QA 行的 ``image_index`` 一致）。
    boxes:
        ``[N,4]`` derived boxes，顺序 = 该图像的 ``object_index`` 顺序。仅作定位
        输入；不是 GT bbox。
    sizes, materials:
        非目标属性 oracle 上下文（CLEVR GT）。允许传入；若缺失，依赖它们的
        程序步骤会以 ``oracle_context_missing`` 失败，而不是悄悄猜。
    image_path / image_filename:
        供真实视觉模型读图使用（E5 骨架当前不读图）。

    ``color`` / ``shape`` / ``spatial`` **不在这里**：它们只能由 provider 输出。
    """

    image_index: int
    boxes: tuple[tuple[float, float, float, float], ...]
    sizes: tuple[str, ...] | None = None
    materials: tuple[str, ...] | None = None
    image_path: str | None = None
    image_filename: str | None = None

    @property
    def n_objects(self) -> int:
        return len(self.boxes)


@dataclass(frozen=True)
class QuerySpec:
    """一次 count/exist 头的结构化查询。

    统一接口中 D 的 count/exist 头是“查询条件化”的（docs/10 §3.1）。CLEVR
    程序里的 ``count`` / ``exist`` 步骤消费一个物体集合，该集合由前面的过滤/
    关系/同属性/并交步骤定义；这些定义（子程序 AST）就是本对象的
    ``condition_program``。

    * ``condition_program`` 是自包含、按下标 0..k-1 拓扑排序的子程序（只含
      产生物体集合的步骤），最后一个物体集合节点是 ``condition_root``。
    * ``node_index`` 是该 ``count`` / ``exist`` 节点在**完整 QA program** 中的
      下标。适配器用 ``(qa_id, node_index)`` 作为该次查询预测的键；计数比较
      题（greater_than / less_than / equal_integer）里两个 count 节点必须各
      自算一次，不能用同一个预测。
    * ``op`` 是 ``"count"`` 或 ``"exist"``。
    """

    qa_id: str
    op: str
    node_index: int
    condition_program: tuple[dict[str, Any], ...]
    condition_root: int


@runtime_checkable
class CapabilityProvider(Protocol):
    """可替换的四能力预测接口（E5 程序执行器只通过它读取预测）。

    方法返回**离散预测**（标签/答案），而不是 logits；真实专家适配器负责把
    logits 做 argmax / 阈值化后转成这里的标签口径（见 ``adapters.py``）。

    * ``color_labels``: 长度 N，元素在 ``COLORS`` 中。
    * ``shape_labels``: 长度 N，元素在 ``SHAPES`` 中。
    * ``spatial_labels``: ``[N][N][4]``，元素 0/1，顺序 ``left/right/front/
      behind``。``spatial_labels[i][j][k] == 1`` 表示 **目标 j 相对参照 i**
      满足关系 k（即 CLEVR scene graph 的 ``relationships[k][i]`` 含 j）。
      对角线不参与（应为 0）；``relate`` 也会显式排除自环。
    * ``predict_count``: 给定条件子程序，返回 0..10 的整数。
    * ``predict_exist``: 给定条件子程序，返回 bool（yes/no）。
    """

    name: str

    def color_labels(self, evidence: ImageEvidence) -> Sequence[str]: ...

    def shape_labels(self, evidence: ImageEvidence) -> Sequence[str]: ...

    def spatial_labels(
        self, evidence: ImageEvidence
    ) -> Sequence[Sequence[Sequence[int]]]: ...

    def predict_count(self, evidence: ImageEvidence, query: QuerySpec) -> int: ...

    def predict_exist(self, evidence: ImageEvidence, query: QuerySpec) -> bool: ...
