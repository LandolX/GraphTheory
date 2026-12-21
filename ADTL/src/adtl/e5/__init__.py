"""ADTL E5：CLEVR 程序执行器、可替换能力 provider、P-A/P-B 与综合任务评测。

独立子包：不修改 ``src/adtl/__init__.py``（由 Lead 集成）。执行器/评测/oracle/
适配器/PA-PB/SLM R 模块只用 Python 标准库，可在无 torch 的环境运行；真实
checkpoint 推理由 :mod:`adtl.e5.checkpoint_provider`（torch + train-core 模型）
提供，本地 CPU 仅做小样本 pipeline smoke。

主要入口：

* :mod:`adtl.e5.protocols` — ``CapabilityProvider`` / ``ImageEvidence`` /
  ``QuerySpec`` 与固定标签口径；
* :mod:`adtl.e5.program_executor` — CLEVR AST 执行器与公开 ``build_query_spec``；
* :mod:`adtl.e5.oracle` — GT oracle provider（诊断/自验）与空间语义审计；
* :mod:`adtl.e5.adapters` — 预测表读写、provider 适配器与 native dump 转换；
* :mod:`adtl.e5.evaluate` — 评测循环、分层指标与 per-question 落盘；
* :mod:`adtl.e5.pa_pb` — P-A per-expert composite / P-B cluster aggregation；
* :mod:`adtl.e5.r_sources` — R(t) 来源：oracle / SLM 解析缓存；
* :mod:`adtl.e5.checkpoint_provider` — checkpoint → E5 两级预测表 + manifest。
"""
from .protocols import (
    CAPABILITY_ORDER,
    COLORS,
    COUNT_VALUES,
    EXIST_VALUES,
    FUNCTION_TO_CAPABILITY,
    KNOWN_FUNCTIONS,
    MATERIALS,
    SHAPES,
    SIZES,
    SPATIAL_RELATIONS,
    CapabilityMissingError,
    CapabilityProvider,
    ImageEvidence,
    InvalidPredictionError,
    MissingPredictionError,
    QuerySpec,
)
from .program_executor import (
    ExecutionError,
    ExecutionResult,
    ProgramExecutor,
    answer_type_for_program,
    execute_program,
    summarize_program_capabilities,
    validate_program,
)

__all__ = [
    "CAPABILITY_ORDER",
    "COLORS",
    "COUNT_VALUES",
    "EXIST_VALUES",
    "FUNCTION_TO_CAPABILITY",
    "KNOWN_FUNCTIONS",
    "MATERIALS",
    "SHAPES",
    "SIZES",
    "SPATIAL_RELATIONS",
    "CapabilityMissingError",
    "CapabilityProvider",
    "ImageEvidence",
    "InvalidPredictionError",
    "MissingPredictionError",
    "QuerySpec",
    "ExecutionError",
    "ExecutionResult",
    "ProgramExecutor",
    "answer_type_for_program",
    "execute_program",
    "summarize_program_capabilities",
    "validate_program",
]
