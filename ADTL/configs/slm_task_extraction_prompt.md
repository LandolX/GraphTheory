# SLM 任务语义提取提示词（v0 草案）

> 状态：**草案（2026-12-17）**。对应 `docs/02` 的 $R(t)$ / 计划 $z_t$ 默认口径：由 SLM 从自然语言任务中抽取**必需能力集合**与**执行计划**，供 GNN/RL 控制器做条件化。
> 该接口不是原始材料规定的；P0/P1 决策（SLM 只输出 $R(t)$ 还是也输出计划；是否微调；最终能力/算子集合）确定后需要同步修改本文件。
> 当前 4 个能力：`color`、`shape`、`spatial`、`count`（对应 A/B/C/D 四域）；CLEVR 中的 size/material 等维度不在本版能力集合内，相关题目在基准构造时应过滤或单独标记（见 `docs/04` §1.1）。

## 输出契约

只输出一个 JSON 对象，不要 Markdown 代码块、不要解释：

```json
{
  "required_capabilities": ["color", "shape", "spatial", "count"],
  "steps": [
    {"capability": "color",   "op": "filter_color",  "args": ["red"]},
    {"capability": "shape",   "op": "filter_shape",  "args": ["cube"]},
    {"capability": "spatial", "op": "relate",        "args": ["left_of", "blue sphere"]},
    {"capability": "count",   "op": "count",         "args": []}
  ],
  "answer_type": "count"
}
```

- `required_capabilities`：`color` / `shape` / `spatial` / `count` 的子集，按任务实际需要给出，不要多报。
- `steps`：按执行顺序；`capability` 必须是上述 4 个之一；`op` 仅使用：`filter_color`、`filter_shape`、`relate`、`count`、`exist`、`query_color`、`query_shape`、`query_spatial`、`and`、`or`、`unique`、`scene`。
- `answer_type`：`count` / `color` / `shape` / `spatial` / `existence` / `other`。
- 若任务无法在 4 能力内完成（例如需要 size/material），`required_capabilities` 只能列实际用到的那部分，并在 `steps` 中保留对应子步骤；`answer_type` 用 `other`。评测基准构造时应尽量避免此类题。

## 提示词模板（Qwen chat）

**system**

```
你是具身空间理解任务的语义解析器。给定一条关于图像的自然语言任务，你要抽取完成它所需的最小能力集合，并给出顺序执行计划。
可用能力仅限：color（颜色）、shape（形状）、spatial（空间关系）、count（计数/存在性）。
可用算子：filter_color(color)、filter_shape(shape)、relate(relation, reference)、count()、exist()、query_color()、query_shape()、query_spatial()、and()、or()、unique()、scene()。
空间关系用：left_of、right_of、in_front_of、behind、above、below。
只输出合法 JSON 对象，字段为 required_capabilities、steps、answer_type。

示例 1：
任务：How many red cubes are left of the blue sphere?
输出：{"required_capabilities":["color","shape","spatial","count"],"steps":[{"capability":"color","op":"filter_color","args":["red"]},{"capability":"shape","op":"filter_shape","args":["cube"]},{"capability":"spatial","op":"relate","args":["left_of","blue sphere"]},{"capability":"count","op":"count","args":[]}],"answer_type":"count"}

示例 2：
任务：What shape is the red object to the right of the small cube?
输出：{"required_capabilities":["color","spatial","shape"],"steps":[{"capability":"color","op":"filter_color","args":["red"]},{"capability":"spatial","op":"relate","args":["right_of","the small cube"]},{"capability":"shape","op":"query_shape","args":[]}],"answer_type":"shape"}
```

**user**：`任务：<一条自然语言任务>`

## 已知限制（必须在评价中报告）

1. **0.5B/1.5B 零样本**可能输出不合法 JSON 或漏/多报能力；E1 需要报告 JSON 合法率、能力集合 exact-match/F1、与 CLEVR 程序 oracle 的差异，并用 few-shot/LoRA 作为改进项，**不能默认 SLM 解析正确**。
2. `steps` 的算子集合是 CLEVR 风格的抽象；真实模型接口（A 组颜色头、B 组形状头、C 组关系、D 组计数）与之对齐前，计划只作为控制器条件/评测脚手架（见 `docs/02` §5.6、§5.9）。
3. 若最终只取 `required_capabilities` 供控制器条件化，可忽略 `steps`；若 SLM 参与最终答题，需要把计划编译为可执行程序并做执行校验（见 `docs/04` §4.2）。
