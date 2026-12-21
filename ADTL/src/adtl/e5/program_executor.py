"""可解释的 CLEVR 功能程序 AST 执行器（E5）。

设计要点
--------
* 程序是 CLEVR 官方格式的列表：``[{function, inputs, value_inputs}, ...]``，
  节点按下标拓扑排序（``inputs`` 只引用更早的节点），最后一个节点给出答案。
* 执行是**惰性**的：从最终节点递归求值。对于 ``count`` / ``exist``：
  - ``count_source="head"``（默认，对应 docs/10 的“查询条件化 D 头”）：
    不递归执行条件前缀，而是把条件子程序 AST 包装成 :class:`QuerySpec` 交给
    ``provider.predict_count`` / ``predict_exist``；D 头自己预测答案。
  - ``count_source="set"``（诊断消融）：把 ``count`` 视为 ``len(集合)``、
    ``exist`` 视为 ``len(集合) > 0``，即用颜色/形状/空间预测先符号地求出集合，
    再由程序计算计数。此时 D 头不被调用。
* ``size`` / ``material`` 来自 :class:`ImageEvidence` 的 oracle 上下文；
  ``color`` / ``shape`` / ``spatial`` / ``count`` 只来自 provider。
* ``unique`` / ``relate`` / ``same_*`` / ``query_*`` 在运行时检查输入集合大小
  恰为 1；不满足时抛出 ``ExecutionError(category="unique_violation")``。
  这是模型预测导致的程序不可执行，不等同于“答案错”。
* 空间语义：``spatial_labels[i][j][k] == 1`` ⇔ 目标 j 相对参照 i 满足关系 k；
  ``relate[k]`` 作用于参照对象 i 时返回所有满足该关系的 j（排除自环）。
  该方向已用 CLEVR 场景图 ``relationships`` 与 ``native_spatial`` 核对
  （见 docs/14 与 ``oracle.audit_spatial``）。
"""
from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .protocols import (
    COLORS,
    CapabilityMissingError,
    COUNT_VALUES,
    FUNCTION_TO_CAPABILITY,
    InvalidPredictionError,
    KNOWN_FUNCTIONS,
    MATERIALS,
    MissingPredictionError,
    QuerySpec,
    SHAPES,
    SIZES,
    SPATIAL_RELATIONS,
)

# 属性名 -> 词表 / 固定的类型标记（类型标记即属性名）
_ATTR_VOCAB = {
    "color": COLORS,
    "shape": SHAPES,
    "size": SIZES,
    "material": MATERIALS,
}

_FILTER_FUNCS = {
    "filter_color": "color",
    "filter_shape": "shape",
    "filter_size": "size",
    "filter_material": "material",
}
_SAME_FUNCS = {
    "same_color": "color",
    "same_shape": "shape",
    "same_size": "size",
    "same_material": "material",
}
_QUERY_FUNCS = {
    "query_color": "color",
    "query_shape": "shape",
    "query_size": "size",
    "query_material": "material",
}
_EQUAL_FUNCS = {
    "equal_color": "color",
    "equal_shape": "shape",
    "equal_size": "size",
    "equal_material": "material",
}
_COMPARE_FUNCS = ("greater_than", "less_than", "equal_integer")

# 节点输出值类型（静态类型推断用）
#   objects / int / bool / color / shape / size / material
_ANSWER_TYPE_BY_NODE_TYPE = {
    "int": "number",
    "bool": "boolean",
    "color": "color",
    "shape": "shape",
    "size": "size",
    "material": "material",
}


class ExecutionError(Exception):
    """程序语义/接口层面的执行失败（不是“答错”）。"""

    def __init__(self, category: str, detail: str, node: int | None = None):
        self.category = category
        self.detail = detail
        self.node = node
        msg = f"{category}: {detail}"
        if node is not None:
            msg = f"node {node}: {msg}"
        super().__init__(msg)


@dataclass
class ExecutionResult:
    answer: str
    answer_type: str
    final_node: int
    raw_value: Any = None
    trace: dict[int, Any] | None = None


def _static_spec(function: str) -> tuple[tuple[str, ...], str, str | None]:
    """返回 (输入值类型元组, 输出值类型, value_inputs 验证类型)。

    ``value_inputs`` 验证类型：None=必须为空；``"color"`` 等=单个属性词表值；
    ``"spatial"``=单个空间关系。
    """
    if function == "scene":
        return (), "objects", None
    if function in _FILTER_FUNCS:
        return ("objects",), "objects", _FILTER_FUNCS[function]
    if function in _SAME_FUNCS:
        return ("objects",), "objects", None
    if function == "unique":
        return ("objects",), "objects", None
    if function == "relate":
        return ("objects",), "objects", "spatial"
    if function in ("union", "intersect"):
        return ("objects", "objects"), "objects", None
    if function == "count":
        return ("objects",), "int", None
    if function == "exist":
        return ("objects",), "bool", None
    if function in _QUERY_FUNCS:
        return ("objects",), _QUERY_FUNCS[function], None
    if function in _EQUAL_FUNCS:
        attr = _EQUAL_FUNCS[function]
        return (attr, attr), "bool", None
    if function in _COMPARE_FUNCS:
        return ("int", "int"), "bool", None
    raise KeyError(function)


def validate_program(program: Sequence[Mapping[str, Any]]) -> list[str]:
    """对完整程序做静态校验，返回每个节点的输出类型。

    校验内容：函数在 26 个已实现函数内；inputs 指向更早节点且类型匹配；
    value_inputs 个数与取值在 CLEVR 词表内。任何问题都抛 ``ExecutionError``
    （``unknown_function`` / ``bad_program`` / ``type_error``）。即使某些节点在
    惰性求值下不会被访问，也全部校验，确保函数覆盖和错误不被隐藏。
    """
    if not isinstance(program, (list, tuple)) or len(program) == 0:
        raise ExecutionError("bad_program", "program must be a non-empty list of nodes")
    node_types: list[str] = []
    for i, step in enumerate(program):
        if not isinstance(step, Mapping):
            raise ExecutionError("bad_program", "node is not an object", i)
        function = step.get("function")
        if not isinstance(function, str):
            raise ExecutionError("bad_program", "missing/non-string function", i)
        if function not in KNOWN_FUNCTIONS:
            raise ExecutionError("unknown_function", f"unsupported function {function!r}", i)
        inputs = step.get("inputs", [])
        if inputs is None:
            inputs = []
        if not isinstance(inputs, (list, tuple)):
            raise ExecutionError("bad_program", "inputs must be a list", i)
        value_inputs = step.get("value_inputs", [])
        if value_inputs is None:
            value_inputs = []
        if not isinstance(value_inputs, (list, tuple)):
            raise ExecutionError("bad_program", "value_inputs must be a list", i)

        arg_types, out_type, value_kind = _static_spec(function)
        if len(inputs) != len(arg_types):
            raise ExecutionError(
                "bad_program",
                f"{function} expects {len(arg_types)} input(s), got {len(inputs)}",
                i,
            )
        for k, expected in zip(inputs, arg_types):
            if isinstance(k, bool) or not isinstance(k, int):
                raise ExecutionError("bad_program", f"input index {k!r} is not int", i)
            if k < 0 or k >= i:
                raise ExecutionError(
                    "bad_program", f"input index {k} does not refer to an earlier node", i
                )
            actual = node_types[k]
            if actual != expected:
                raise ExecutionError(
                    "type_error",
                    f"{function} expects input type {expected!r}, node {k} produces {actual!r}",
                    i,
                )
        if value_kind is None:
            if len(value_inputs) != 0:
                raise ExecutionError(
                    "bad_program", f"{function} takes no value_inputs, got {value_inputs!r}", i
                )
        elif value_kind == "spatial":
            if len(value_inputs) != 1 or value_inputs[0] not in SPATIAL_RELATIONS:
                raise ExecutionError(
                    "bad_program",
                    f"relate expects one spatial relation in {SPATIAL_RELATIONS}, got {value_inputs!r}",
                    i,
                )
        else:
            vocab = _ATTR_VOCAB[value_kind]
            if len(value_inputs) != 1 or value_inputs[0] not in vocab:
                raise ExecutionError(
                    "bad_program",
                    f"{function} expects one value in {vocab}, got {value_inputs!r}",
                    i,
                )
        node_types.append(out_type)
    return node_types


def answer_type_for_program(program: Sequence[Mapping[str, Any]]) -> str:
    """程序的静态答案类型（number/boolean/color/shape/size/material）。"""
    node_types = validate_program(program)
    final_type = node_types[-1]
    if final_type not in _ANSWER_TYPE_BY_NODE_TYPE:
        raise ExecutionError(
            "bad_program",
            f"program final node produces {final_type!r}, not an answer type",
            len(program) - 1,
        )
    return _ANSWER_TYPE_BY_NODE_TYPE[final_type]


def program_functions(program: Sequence[Mapping[str, Any]]) -> list[str]:
    return [step.get("function", "") for step in program]


def build_query_spec(
    program: Sequence[Mapping[str, Any]], qa_id: str, op: str, node_index: int
) -> QuerySpec:
    """构造 ``count`` / ``exist`` 节点的自包含查询（公开入口）。

    ``condition_program`` 只包含该节点条件集合的祖先，按原下标升序重编号；
    ``condition_root`` 指向重编号后的条件根节点。E3 蒸馏探针与 E5 执行器共用
    同一语义（``QuerySpec``，见 ``docs/14`` §3.2）。调用前程序应已通过
    :func:`validate_program`，且 ``node_index`` 必须是 ``count`` / ``exist`` 节点。
    """
    if op not in ("count", "exist"):
        raise ValueError(f"op must be 'count' or 'exist', got {op!r}")
    node = program[node_index]
    if node.get("function") != op:
        raise ValueError(
            f"node {node_index} is {node.get('function')!r}, expected {op!r}"
        )
    root = node["inputs"][0]
    order: list[int] = []
    seen: set[int] = set()
    stack = [root]
    while stack:
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        order.append(k)
        stack.extend(program[k]["inputs"])
    # 输入节点下标恒小于本节点 => 按原下标升序即拓扑序
    order.sort()
    remap = {old: new for new, old in enumerate(order)}
    condition_program = tuple(
        {
            "function": program[old]["function"],
            "inputs": [remap[k] for k in program[old]["inputs"]],
            "value_inputs": list(program[old].get("value_inputs", [])),
        }
        for old in order
    )
    return QuerySpec(
        qa_id=qa_id,
        op=op,
        node_index=node_index,
        condition_program=condition_program,
        condition_root=remap[root],
    )


class ProgramExecutor:
    """在可替换的 :class:`CapabilityProvider` 上执行 CLEVR 程序。"""

    def __init__(self, provider, count_source: str = "head"):
        if count_source not in ("head", "set"):
            raise ValueError(f"count_source must be 'head' or 'set', got {count_source!r}")
        self.provider = provider
        self.count_source = count_source

    # -- provider 调用封装 -------------------------------------------------
    def _wire(self, thunk, node: int | None):
        """调用 provider，并把其异常归类为 ExecutionError。"""
        try:
            return thunk()
        except ExecutionError:
            raise
        except CapabilityMissingError as exc:
            raise ExecutionError("capability_missing", str(exc) or "capability missing", node) from exc
        except NotImplementedError as exc:
            raise ExecutionError(
                "capability_missing", str(exc) or "provider capability not implemented", node
            ) from exc
        except MissingPredictionError as exc:
            raise ExecutionError("missing_prediction", str(exc), node) from exc
        except InvalidPredictionError as exc:
            raise ExecutionError("invalid_prediction", str(exc), node) from exc
        except Exception as exc:  # pragma: no cover - defensive
            raise ExecutionError(
                "provider_error", f"{type(exc).__name__}: {exc}", node
            ) from exc

    @staticmethod
    def _require_unique(obj_set: frozenset, node: int, function: str) -> None:
        if len(obj_set) != 1:
            raise ExecutionError(
                "unique_violation",
                f"{function} expects a unique object set, got {len(obj_set)} objects",
                node,
            )

    def _labels(self, attr: str, evidence, cache: dict, node: int) -> tuple[str, ...]:
        if attr in cache:
            return cache[attr]
        n = evidence.n_objects
        vocab = _ATTR_VOCAB[attr]
        if attr in ("size", "material"):
            raw = evidence.sizes if attr == "size" else evidence.materials
            if raw is None:
                raise ExecutionError(
                    "oracle_context_missing",
                    f"{attr} oracle context is not available in ImageEvidence",
                    node,
                )
            vals = tuple(str(v) for v in raw)
            if len(vals) != n:
                raise ExecutionError(
                    "invalid_evidence",
                    f"{attr} oracle context has {len(vals)} values but image has {n} objects",
                    node,
                )
            bad = [v for v in vals if v not in vocab]
            if bad:
                raise ExecutionError(
                    "invalid_evidence", f"{attr} oracle context has invalid values {bad!r}", node
                )
        else:
            method = (
                self.provider.color_labels if attr == "color" else self.provider.shape_labels
            )
            raw = self._wire(lambda: method(evidence), node)
            try:
                vals = tuple(str(v) for v in raw)
            except TypeError as exc:
                raise ExecutionError(
                    "invalid_prediction", f"{attr} labels are not iterable: {exc}", node
                ) from exc
            if len(vals) != n:
                raise ExecutionError(
                    "invalid_prediction",
                    f"{attr} labels have {len(vals)} entries but image has {n} objects",
                    node,
                )
            bad = [v for v in vals if v not in vocab]
            if bad:
                raise ExecutionError(
                    "invalid_prediction",
                    f"{attr} labels contain values outside {vocab}: {bad!r}",
                    node,
                )
        cache[attr] = vals
        return vals

    def _spatial(self, evidence, cache: dict, node: int):
        if "spatial" in cache:
            return cache["spatial"]
        n = evidence.n_objects
        raw = self._wire(lambda: self.provider.spatial_labels(evidence), node)
        try:
            if len(raw) != n:
                raise ValueError(f"expected {n} rows, got {len(raw)}")
            rows = []
            for i in range(n):
                row = raw[i]
                if len(row) != n:
                    raise ValueError(f"row {i}: expected {n} columns, got {len(row)}")
                parsed_row = []
                for j in range(n):
                    entry = row[j]
                    if len(entry) != 4:
                        raise ValueError(f"pair ({i},{j}): expected 4 bits, got {len(entry)}")
                    bits = tuple(int(bool(b)) if isinstance(b, bool) else int(b) for b in entry)
                    if any(b not in (0, 1) for b in bits):
                        raise ValueError(f"pair ({i},{j}): bits must be 0/1, got {bits!r}")
                    parsed_row.append(bits)
                rows.append(tuple(parsed_row))
            spatial = tuple(rows)
        except ExecutionError:
            raise
        except Exception as exc:
            raise ExecutionError(
                "invalid_prediction", f"spatial_labels malformed: {exc}", node
            ) from exc
        cache["spatial"] = spatial
        return spatial

    def _call_count(self, evidence, spec: QuerySpec, node: int) -> int:
        raw = self._wire(lambda: self.provider.predict_count(evidence, spec), node)
        if isinstance(raw, bool):
            raise ExecutionError("invalid_prediction", f"count prediction is bool: {raw!r}", node)
        if isinstance(raw, numbers.Integral):
            value = int(raw)
        elif isinstance(raw, numbers.Real) and float(raw).is_integer():
            value = int(raw)
        else:
            raise ExecutionError(
                "invalid_prediction", f"count prediction is not an integer: {raw!r}", node
            )
        if not (min(COUNT_VALUES) <= value <= max(COUNT_VALUES)):
            raise ExecutionError(
                "invalid_prediction",
                f"count prediction {value} outside 0..10",
                node,
            )
        return value

    def _call_exist(self, evidence, spec: QuerySpec, node: int) -> bool:
        raw = self._wire(lambda: self.provider.predict_exist(evidence, spec), node)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str) and raw in ("yes", "no"):
            return raw == "yes"
        if isinstance(raw, numbers.Integral) and not isinstance(raw, bool):
            if int(raw) in (0, 1):
                return bool(raw)
        raise ExecutionError(
            "invalid_prediction", f"exist prediction must be bool or yes/no, got {raw!r}", node
        )

    # -- query 构造 --------------------------------------------------------
    @staticmethod
    def _build_query_spec(
        program: Sequence[Mapping[str, Any]], qa_id: str, op: str, node_index: int
    ) -> QuerySpec:
        return build_query_spec(program, qa_id, op, node_index)

    # -- 执行 --------------------------------------------------------------
    def execute(
        self,
        program: Sequence[Mapping[str, Any]],
        evidence,
        qa_id: str = "",
        keep_trace: bool = False,
    ) -> ExecutionResult:
        node_types = validate_program(program)
        final_type = node_types[-1]
        if final_type not in _ANSWER_TYPE_BY_NODE_TYPE:
            raise ExecutionError(
                "bad_program",
                f"program final node produces {final_type!r}, not an answer type",
                len(program) - 1,
            )

        memo: dict[int, Any] = {}
        trace: dict[int, Any] | None = {} if keep_trace else None
        cache: dict[str, Any] = {}

        def eval_node(i: int):
            if i in memo:
                return memo[i]
            step = program[i]
            function = step["function"]
            inputs = list(step.get("inputs", []))
            value_inputs = list(step.get("value_inputs", []))
            try:
                if function == "scene":
                    value = frozenset(range(evidence.n_objects))
                elif function in _FILTER_FUNCS:
                    attr = _FILTER_FUNCS[function]
                    wanted = value_inputs[0]
                    labels = self._labels(attr, evidence, cache, i)
                    source = eval_node(inputs[0])
                    value = frozenset(o for o in source if labels[o] == wanted)
                elif function == "unique":
                    source = eval_node(inputs[0])
                    self._require_unique(source, i, "unique")
                    value = source
                elif function == "relate":
                    rel_idx = SPATIAL_RELATIONS.index(value_inputs[0])
                    spatial = self._spatial(evidence, cache, i)
                    source = eval_node(inputs[0])
                    self._require_unique(source, i, "relate")
                    ref = next(iter(source))
                    n = evidence.n_objects
                    value = frozenset(
                        j for j in range(n) if j != ref and spatial[ref][j][rel_idx] == 1
                    )
                elif function in _SAME_FUNCS:
                    attr = _SAME_FUNCS[function]
                    source = eval_node(inputs[0])
                    self._require_unique(source, i, function)
                    ref = next(iter(source))
                    labels = self._labels(attr, evidence, cache, i)
                    value = frozenset(
                        o
                        for o in range(evidence.n_objects)
                        if o != ref and labels[o] == labels[ref]
                    )
                elif function == "union":
                    value = frozenset(eval_node(inputs[0]) | eval_node(inputs[1]))
                elif function == "intersect":
                    value = frozenset(eval_node(inputs[0]) & eval_node(inputs[1]))
                elif function == "count":
                    if self.count_source == "head":
                        spec = self._build_query_spec(program, qa_id, "count", i)
                        value = self._call_count(evidence, spec, i)
                    else:
                        value = len(eval_node(inputs[0]))
                elif function == "exist":
                    if self.count_source == "head":
                        spec = self._build_query_spec(program, qa_id, "exist", i)
                        value = self._call_exist(evidence, spec, i)
                    else:
                        value = len(eval_node(inputs[0])) > 0
                elif function in _QUERY_FUNCS:
                    attr = _QUERY_FUNCS[function]
                    source = eval_node(inputs[0])
                    self._require_unique(source, i, function)
                    obj = next(iter(source))
                    value = self._labels(attr, evidence, cache, i)[obj]
                elif function in _EQUAL_FUNCS:
                    left = eval_node(inputs[0])
                    right = eval_node(inputs[1])
                    if not isinstance(left, str) or not isinstance(right, str):
                        raise ExecutionError(
                            "type_error",
                            f"{function} expects two attribute strings, got {left!r}, {right!r}",
                            i,
                        )
                    value = left == right
                elif function in _COMPARE_FUNCS:
                    left = eval_node(inputs[0])
                    right = eval_node(inputs[1])
                    if (
                        isinstance(left, bool)
                        or isinstance(right, bool)
                        or not isinstance(left, int)
                        or not isinstance(right, int)
                    ):
                        raise ExecutionError(
                            "type_error",
                            f"{function} expects two integers, got {left!r}, {right!r}",
                            i,
                        )
                    if function == "greater_than":
                        value = left > right
                    elif function == "less_than":
                        value = left < right
                    else:
                        value = left == right
                else:  # pragma: no cover - validate_program already rejects
                    raise ExecutionError("unknown_function", f"unsupported function {function!r}", i)
            except ExecutionError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                raise ExecutionError("internal_error", f"{type(exc).__name__}: {exc}", i) from exc
            memo[i] = value
            if trace is not None:
                trace[i] = value if not isinstance(value, frozenset) else sorted(value)
            return value

        try:
            raw = eval_node(len(program) - 1)
        except RecursionError as exc:  # pragma: no cover
            raise ExecutionError("bad_program", "program too deep") from exc

        if final_type == "int":
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ExecutionError(
                    "type_error", f"final int node produced {type(raw).__name__}", len(program) - 1
                )
            return ExecutionResult(str(raw), "number", len(program) - 1, raw, trace)
        if final_type == "bool":
            if not isinstance(raw, bool):
                raise ExecutionError(
                    "type_error", f"final bool node produced {type(raw).__name__}", len(program) - 1
                )
            return ExecutionResult(
                "yes" if raw else "no", "boolean", len(program) - 1, raw, trace
            )
        if final_type in _ATTR_VOCAB:
            if not isinstance(raw, str):
                raise ExecutionError(
                    "type_error",
                    f"final {final_type} node produced {type(raw).__name__}",
                    len(program) - 1,
                )
            return ExecutionResult(raw, final_type, len(program) - 1, raw, trace)
        raise ExecutionError(  # pragma: no cover
            "bad_program", f"unsupported final type {final_type!r}", len(program) - 1
        )


def execute_program(
    program: Sequence[Mapping[str, Any]],
    evidence,
    provider,
    qa_id: str = "",
    count_source: str = "head",
    keep_trace: bool = False,
) -> ExecutionResult:
    """便捷函数：``ProgramExecutor(provider, count_source).execute(...)``。"""
    return ProgramExecutor(provider, count_source=count_source).execute(
        program, evidence, qa_id=qa_id, keep_trace=keep_trace
    )


def summarize_program_capabilities(program: Sequence[Mapping[str, Any]]) -> list[str]:
    """按程序实际用到的函数推导能力集合（用于自检 R(t) 口径）。"""
    found = set()
    for step in program:
        fn = step.get("function")
        cap = FUNCTION_TO_CAPABILITY.get(fn)
        if cap is not None:
            found.add(cap)
    return [c for c in ("color", "shape", "spatial", "count") if c in found]
