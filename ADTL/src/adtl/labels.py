"""ADTL 统一标签空间与程序词表（与 datasets/derived/clevr_capability 锁定口径一致）。

标签顺序与 datasets/derived/clevr_capability/stats.json 的 label_space 完全一致：
  - color: 8 色；shape: 3 形状；spatial: 4 个独立二值谓词 [left, right, front, behind]
    （每个有序对恰有 2 个正例）；count: 0..10；exist: no/yes。
不要在本文件之外另立标签顺序。
"""
from __future__ import annotations

COLOR_CLASSES = [
    "gray",
    "red",
    "blue",
    "green",
    "brown",
    "purple",
    "cyan",
    "yellow",
]
SHAPE_CLASSES = ["cube", "sphere", "cylinder"]
SPATIAL_PREDICATES = ["left", "right", "front", "behind"]
COUNT_VALUES = list(range(11))
EXIST_CLASSES = ["no", "yes"]

CAPABILITIES = ["color", "shape", "spatial", "count"]
# 12 节点域 -> 能力（native domain）
DOMAIN_TO_CAPABILITY = {
    "color": "color",
    "shape": "shape",
    "spatial": "spatial",
    "count": "count",
}

COLOR_TO_ID = {name: i for i, name in enumerate(COLOR_CLASSES)}
SHAPE_TO_ID = {name: i for i, name in enumerate(SHAPE_CLASSES)}
EXIST_TO_ID = {name: i for i, name in enumerate(EXIST_CLASSES)}

# 输出头维度（统一接口）
NUM_COLOR = len(COLOR_CLASSES)
NUM_SHAPE = len(SHAPE_CLASSES)
NUM_SPATIAL = len(SPATIAL_PREDICATES)
NUM_COUNT = len(COUNT_VALUES)
NUM_EXIST = len(EXIST_CLASSES)

# CLEVR v1.0 程序函数与 value_inputs（来自 qa_val_dev/native_count/probe_queries 实测并集）。
# 顺序固定；0 = PAD，1 = UNK；其余按列表顺序。
PROGRAM_FUNCTIONS = [
    "scene",
    "filter_color",
    "filter_size",
    "filter_material",
    "filter_shape",
    "unique",
    "relate",
    "same_color",
    "same_size",
    "same_material",
    "same_shape",
    "union",
    "intersect",
    "count",
    "exist",
    "query_color",
    "query_size",
    "query_material",
    "query_shape",
    "equal_color",
    "equal_size",
    "equal_material",
    "equal_shape",
    "equal_integer",
    "greater_than",
    "less_than",
]
PROGRAM_VALUES = [
    "gray",
    "red",
    "blue",
    "green",
    "brown",
    "purple",
    "cyan",
    "yellow",
    "cube",
    "sphere",
    "cylinder",
    "small",
    "large",
    "rubber",
    "metal",
    "left",
    "right",
    "front",
    "behind",
]
PROGRAM_FUNC_TO_ID = {name: i + 2 for i, name in enumerate(PROGRAM_FUNCTIONS)}
PROGRAM_VALUE_TO_ID = {name: i + 2 for i, name in enumerate(PROGRAM_VALUES)}
PROGRAM_PAD_ID = 0
PROGRAM_UNK_ID = 1
PROGRAM_FUNC_VOCAB_SIZE = len(PROGRAM_FUNCTIONS) + 2
PROGRAM_VALUE_VOCAB_SIZE = len(PROGRAM_VALUES) + 2

# 派生框的原始图像尺寸（CLEVR v1.0）；仅用于几何特征归一化，模型会从输入张量读实际 H/W。
CLEVR_IMAGE_WIDTH = 480
CLEVR_IMAGE_HEIGHT = 320

# 几何特征维数（见 model.py::pair_geometry）
PAIR_GEOMETRY_DIM = 16
