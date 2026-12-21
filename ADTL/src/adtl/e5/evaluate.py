"""E5 综合任务评测循环、分层指标、失败明细与 per-question 落盘。

这个模块做：
1. 读取 QA（val-dev 开发；val-test 仅由 CLI 在 --final 时允许）；
2. 用 ``ProgramExecutor`` 在 provider 上执行每条 QA 的 program，并与官方
   ``answer`` 做 exact-match；
3. 输出 metrics JSON / failures JSONL / per_question JSONL（含按 answer_type、
   R(t)、最终函数、程序长度的分层，以及失败分类）。

GT oracle 的运行结果标记为 ``oracle_upper_bound_diagnostic``，**不是模型成绩**。
``r_source="oracle"`` 时 R(t) 取 QA 的 oracle R；``r_source="slm"`` 时取 SLM 解析
缓存（见 ``r_sources.py``），缺解析/契约非法按“无 R”处理并单独统计。
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .adapters import build_expert_provider
from .oracle import (
    DEFAULT_DERIVED_DIR,
    GTOracleProvider,
    GTTables,
    evidence_from_record,
    gt_tables_from_records,
    load_derived_records,
    load_spatial_into,
)
from .program_executor import (
    ExecutionError,
    ProgramExecutor,
    answer_type_for_program,
    program_functions,
    summarize_program_capabilities,
)
from .protocols import CAPABILITY_ORDER, KNOWN_FUNCTIONS, ImageEvidence
from .r_sources import build_r_lookup, effective_R

QA_VAL_DEV = f"{DEFAULT_DERIVED_DIR}/qa_val_dev.jsonl"
SPATIAL_FILE = f"{DEFAULT_DERIVED_DIR}/native_spatial.jsonl"

_ORACLE_DISCLAIMER = (
    "GT oracle 诊断上界：provider 的所有能力输出均来自 GT 标签（color/shape/"
    "spatial/count），仅用于验证程序执行器语义与接口自洽，**不是**模型或专家"
    "集群的成绩，不得写进模型结果表。"
)
_MODEL_DISCLAIMER = (
    "模型/专家预测结果：所有 color/shape/spatial/count 输出均来自可替换 provider"
    "（预测表）；size/material 与 derived boxes 为允许的 oracle 上下文/定位输入。"
)


def load_qa(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def canonical_r_key(R: Sequence[str] | None) -> tuple[str, int]:
    caps = [str(c) for c in (R or [])]
    ordered = [c for c in CAPABILITY_ORDER if c in caps]
    extras = sorted({c for c in caps if c not in CAPABILITY_ORDER})
    return "+".join(ordered + extras), len(set(caps))


def _r_size_key(n_caps: int) -> str:
    return {0: "empty", 1: "single", 2: "pair", 3: "triple", 4: "all4"}.get(
        n_caps, f"{n_caps}caps"
    )


def _program_length_key(n_nodes: int) -> str:
    if n_nodes <= 3:
        return "1-3"
    if n_nodes <= 6:
        return "4-6"
    if n_nodes <= 9:
        return "7-9"
    return "10+"


def _new_bucket() -> dict[str, int]:
    return {"n": 0, "correct": 0, "n_execution_failures": 0}


def _finalize_strata(strata: Mapping[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(strata):
        b = strata[key]
        n = b["n"]
        out[key] = {
            "n": n,
            "correct": b["correct"],
            "exact_match": (b["correct"] / n) if n else None,
            "n_execution_failures": b["n_execution_failures"],
        }
    return out


def evaluate_qa(
    qa_records: Sequence[Mapping[str, Any]],
    provider,
    evidence: Mapping[int, ImageEvidence],
    *,
    count_source: str = "head",
    partition: str = "val-dev",
    provider_kind: str = "unspecified",
    oracle_diagnostic: bool = False,
    qa_file: str | Path | None = None,
    limit: int | None = None,
    output_dir: str | Path | None = None,
    r_source: str = "oracle",
    r_map: Mapping[str, Sequence[str] | None] | None = None,
    r_source_stats: Mapping[str, Any] | None = None,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    seed: int | None = None,
    outcomes_out: list[dict[str, Any]] | None = None,
    extra_metrics: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """逐条执行 QA 并汇总 metrics + failures（不写盘，写盘见 ``write_outputs``）。

    ``outcomes_out`` 若提供，会按 QA 顺序追加每题结果（供 per_question 落盘与
    P-A/P-B 聚合）。
    """
    started = time.perf_counter()
    provider_name = getattr(provider, "name", type(provider).__name__)
    executor = ProgramExecutor(provider, count_source=count_source)
    failures: list[dict[str, Any]] = []
    failure_categories: Counter[str] = Counter()
    strata: dict[str, dict[str, dict[str, int]]] = {
        "by_answer_type": {},
        "by_R": {},
        "by_R_size": {},
        "by_final_function": {},
        "by_program_length": {},
    }
    function_counts: Counter[str] = Counter()
    n = n_correct = n_executed = n_exec_failures = n_wrong = 0
    n_with_R = n_no_R = 0
    answer_type_mismatch = 0
    answer_type_examples: list[dict[str, Any]] = []
    r_mismatch = 0
    r_examples: list[dict[str, Any]] = []

    if r_source == "slm" and r_map is None:
        raise ValueError("r_source='slm' requires r_map from r_sources.build_r_lookup")

    for rec in qa_records:
        n += 1
        qa_id = str(rec.get("id"))
        program = rec.get("program") or []
        gold = str(rec.get("answer"))
        official_answer_type = str(rec.get("answer_type"))
        oracle_R = list(rec.get("R") or [])
        R_eff = effective_R(rec, r_source=r_source, r_map=r_map)
        has_R = bool(R_eff)
        if has_R:
            n_with_R += 1
            r_key, r_size = canonical_r_key(R_eff)
            r_size_key = _r_size_key(r_size)
        else:
            n_no_R += 1
            r_key, r_size_key = "<no-R>", "no-R"
        final_function = str(program[-1].get("function")) if program else "<empty>"
        for fn in program_functions(program):
            function_counts[fn] += 1

        # --- 与执行无关的自检：答案类型 / R(t) 一致性 ---------------------
        try:
            static_answer_type = answer_type_for_program(program)
        except ExecutionError:
            static_answer_type = None
        if static_answer_type is not None and static_answer_type != official_answer_type:
            answer_type_mismatch += 1
            if len(answer_type_examples) < 5:
                answer_type_examples.append(
                    {
                        "id": qa_id,
                        "official_answer_type": official_answer_type,
                        "program_answer_type": static_answer_type,
                    }
                )
        if r_source == "oracle":
            program_caps = summarize_program_capabilities(program)
            r_caps = sorted(str(c) for c in R_eff or [])
            if sorted(program_caps) != r_caps:
                r_mismatch += 1
                if len(r_examples) < 5:
                    r_examples.append(
                        {
                            "id": qa_id,
                            "R": list(R_eff or []),
                            "program_capabilities": program_caps,
                            "final_function": final_function,
                        }
                    )

        # --- 程序执行 -----------------------------------------------------
        failed = False
        category: str | None = None
        detail: str | None = None
        node: int | None = None
        pred: str | None = None
        result = None
        image = evidence.get(int(rec.get("image_index", -1)))
        if image is None:
            failed = True
            category = "missing_evidence"
            detail = f"no ImageEvidence for image_index {rec.get('image_index')}"
        else:
            try:
                result = executor.execute(program, image, qa_id=qa_id)
            except ExecutionError as exc:
                failed = True
                category = exc.category
                detail = exc.detail
                node = exc.node
            except Exception as exc:  # pragma: no cover - defensive
                failed = True
                category = "internal_error"
                detail = f"{type(exc).__name__}: {exc}"

        correct = False
        if failed:
            n_exec_failures += 1
            failure_categories[category or "unknown"] += 1
            failures.append(
                {
                    "id": qa_id,
                    "provider": provider_name,
                    "image_index": rec.get("image_index"),
                    "category": category,
                    "detail": detail,
                    "node": node,
                    "gold": gold,
                    "pred": None,
                    "answer_type": official_answer_type,
                    "R": list(R_eff) if has_R else [],
                    "R_oracle": oracle_R,
                    "R_source": r_source,
                    "question": rec.get("question"),
                    "program": program,
                }
            )
        else:
            n_executed += 1
            pred = result.answer
            if pred == gold:
                correct = True
                n_correct += 1
            else:
                n_wrong += 1
                failure_categories["wrong_answer"] += 1
                failures.append(
                    {
                        "id": qa_id,
                        "provider": provider_name,
                        "image_index": rec.get("image_index"),
                        "category": "wrong_answer",
                        "detail": f"pred {pred!r} != gold {gold!r}",
                        "node": None,
                        "gold": gold,
                        "pred": pred,
                        "answer_type": official_answer_type,
                        "R": list(R_eff) if has_R else [],
                        "R_oracle": oracle_R,
                        "R_source": r_source,
                        "question": rec.get("question"),
                        "program": program,
                    }
                )

        if outcomes_out is not None:
            outcomes_out.append(
                {
                    "id": qa_id,
                    "provider": provider_name,
                    "mode": "single",
                    "correct": bool(correct),
                    "execution_failed": bool(failed),
                    "category": category,
                    "detail": detail,
                    "node": node,
                    "pred": pred,
                    "gold": gold,
                    "answer_type": official_answer_type,
                    "R_used": list(R_eff) if has_R else [],
                    "R_oracle": oracle_R,
                    "R_source": r_source,
                    "image_index": rec.get("image_index"),
                }
            )

        # --- 分层统计 -----------------------------------------------------
        for name, key in (
            ("by_answer_type", official_answer_type),
            ("by_R", r_key),
            ("by_R_size", r_size_key),
            ("by_final_function", final_function),
            ("by_program_length", _program_length_key(len(program))),
        ):
            bucket = strata[name].setdefault(key, _new_bucket())
            bucket["n"] += 1
            bucket["correct"] += int(correct)
            if failed:
                bucket["n_execution_failures"] += 1

    used_functions = set(function_counts)
    implemented_not_used = sorted(KNOWN_FUNCTIONS - used_functions)
    unknown_used = sorted(used_functions - KNOWN_FUNCTIONS)
    elapsed = time.perf_counter() - started

    if r_source == "oracle":
        r_consistency: dict[str, Any] = {
            "mismatches": r_mismatch,
            "examples": r_examples,
            "note": "按 docs/10 的 R(t) 映射，从 program 函数集合推导能力并与 QA.R 对比；should be 0",
        }
    else:
        r_consistency = {
            "mismatches": None,
            "skipped": True,
            "note": "r_source=slm：分组用 SLM R；program-vs-R 一致性只对 oracle R 有意义，未检查（SLM R 与 oracle R 的差异见 r_source_stats）",
        }

    metrics: dict[str, Any] = {
        "experiment": "E5",
        "schema_version": 1,
        "protocol": "E5 composite evaluation (CLEVR program execution over replaceable providers)",
        "method": provider_kind,
        "provider_kind": provider_kind,
        "provider_name": provider_name,
        "seed": seed,
        "oracle_diagnostic": bool(oracle_diagnostic),
        "result_kind": (
            "oracle_upper_bound_diagnostic" if oracle_diagnostic else "model_result"
        ),
        "disclaimer": _ORACLE_DISCLAIMER if oracle_diagnostic else _MODEL_DISCLAIMER,
        "count_source": count_source,
        "partition": partition,
        "final": bool(final),
        "smoke": bool(smoke),
        "run_label": run_label,
        "r_source": r_source,
        "r_source_stats": dict(r_source_stats) if r_source_stats is not None else None,
        "dataset": {
            "qa_file": str(qa_file) if qa_file is not None else None,
            "limit": limit,
            "n_evaluated": n,
        },
        "n_total": n,
        "n_executed": n_executed,
        "n_correct": n_correct,
        "exact_match": (n_correct / n) if n else None,
        "exact_match_provider": provider_name,
        "accuracy_on_executed": (n_correct / n_executed) if n_executed else None,
        "n_wrong_answers": n_wrong,
        "n_execution_failures": n_exec_failures,
        "execution_failure_rate": (n_exec_failures / n) if n else None,
        "n_questions_with_R": n_with_R,
        "n_questions_no_R": n_no_R,
        "failure_categories": dict(sorted(failure_categories.items())),
        "n_failures_logged": len(failures),
        "answer_type_consistency": {
            "mismatches": answer_type_mismatch,
            "examples": answer_type_examples,
        },
        "R_vs_program_capabilities": r_consistency,
        "by_answer_type": _finalize_strata(strata["by_answer_type"]),
        "by_R": _finalize_strata(strata["by_R"]),
        "by_R_size": _finalize_strata(strata["by_R_size"]),
        "by_final_function": _finalize_strata(strata["by_final_function"]),
        "by_program_length": _finalize_strata(strata["by_program_length"]),
        "function_coverage": {
            "n_known_functions": len(KNOWN_FUNCTIONS),
            "n_functions_used": len(used_functions),
            "used_functions": sorted(used_functions),
            "function_node_counts": dict(sorted(function_counts.items())),
            "functions_implemented_but_not_used": implemented_not_used,
            "unknown_functions_used": unknown_used,
            "covered_all_implemented": not implemented_not_used and not unknown_used,
        },
        "elapsed_seconds": round(elapsed, 3),
        "qa_per_second": (n / elapsed) if elapsed > 0 else None,
        "failures_file": "failures.jsonl",
        "per_question_file": None,
    }
    if extra_metrics:
        metrics.update(dict(extra_metrics))
    if output_dir is not None:
        metrics["output_dir"] = str(output_dir)
    return metrics, failures


def write_outputs(
    output_dir: str | Path,
    metrics: Mapping[str, Any],
    failures: Iterable[Mapping[str, Any]],
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    failures_path = out / "failures.jsonl"
    with open(failures_path, "w", encoding="utf-8") as handle:
        for row in failures:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def per_question_row_from_outcome(outcome: Mapping[str, Any], **overrides: Any) -> dict[str, Any]:
    """把 ``evaluate_qa`` 的 outcome 转成 Lead 约定的 per-question 行字段。"""
    row: dict[str, Any] = {
        "id": outcome.get("id"),
        "correct": bool(outcome.get("correct")),
        "execution_failed": bool(outcome.get("execution_failed")),
        "provider": outcome.get("provider"),
        "mode": outcome.get("mode", "single"),
        "category": outcome.get("category"),
        "pred": outcome.get("pred"),
        "gold": outcome.get("gold"),
        "R": list(outcome.get("R_used") or []),
        "R_source": outcome.get("R_source"),
        "answer_type": outcome.get("answer_type"),
        "image_index": outcome.get("image_index"),
    }
    row.update(overrides)
    return row


def write_per_question(
    output_dir: str | Path,
    rows: Iterable[Mapping[str, Any]],
    filename: str = "per_question.jsonl",
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


# ---------------------------------------------------------------------------
# 顶层运行入口（CLI 调用）
# ---------------------------------------------------------------------------
def _evidence_and_gt(
    derived_path: str | Path,
    spatial_path: str | Path | None,
    partition: str,
    image_indices: Iterable[int],
    *,
    with_spatial_gt: bool,
) -> tuple[dict[int, dict[str, Any]], GTTables | None, dict[int, ImageEvidence]]:
    indices = {int(i) for i in image_indices}
    records = load_derived_records(derived_path, partition=partition, image_indices=indices)
    evidence = {idx: evidence_from_record(rec) for idx, rec in records.items()}
    tables: GTTables | None = None
    if with_spatial_gt:
        if spatial_path is None:
            raise ValueError("spatial_path is required when with_spatial_gt=True")
        tables = gt_tables_from_records(records, partition=partition)
        load_spatial_into(tables, spatial_path, partition=partition, image_indices=indices)
    return records, tables, evidence


def run_with_provider(
    qa_records: Sequence[Mapping[str, Any]],
    provider,
    evidence: Mapping[int, ImageEvidence],
    *,
    provider_kind: str,
    partition: str = "val-dev",
    count_source: str = "head",
    output_dir: str | Path | None = None,
    qa_file: str | Path | None = None,
    limit: int | None = None,
    oracle_diagnostic: bool = False,
    r_source: str = "oracle",
    r_map: Mapping[str, Sequence[str] | None] | None = None,
    r_source_stats: Mapping[str, Any] | None = None,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    seed: int | None = None,
    outcomes_out: list[dict[str, Any]] | None = None,
    extra_metrics: Mapping[str, Any] | None = None,
    write: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metrics, failures = evaluate_qa(
        qa_records,
        provider,
        evidence,
        count_source=count_source,
        partition=partition,
        provider_kind=provider_kind,
        oracle_diagnostic=oracle_diagnostic,
        qa_file=qa_file,
        limit=limit,
        output_dir=output_dir,
        r_source=r_source,
        r_map=r_map,
        r_source_stats=r_source_stats,
        final=final,
        smoke=smoke,
        run_label=run_label,
        seed=seed,
        outcomes_out=outcomes_out,
        extra_metrics=extra_metrics,
    )
    if write and output_dir is not None:
        write_outputs(output_dir, metrics, failures)
    return metrics, failures


def run_gt_oracle(
    qa_path: str | Path,
    *,
    derived_path: str | Path = f"{DEFAULT_DERIVED_DIR}/derived_boxes.jsonl",
    spatial_path: str | Path = SPATIAL_FILE,
    partition: str = "val-dev",
    count_source: str = "head",
    limit: int | None = None,
    output_dir: str | Path | None = "results/e5-smoke",
    r_source: str = "oracle",
    r_map: Mapping[str, Sequence[str] | None] | None = None,
    r_source_stats: Mapping[str, Any] | None = None,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    seed: int | None = None,
    outcomes_out: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    qa_records = load_qa(qa_path, limit=limit)
    indices = {int(r["image_index"]) for r in qa_records}
    _, tables, evidence = _evidence_and_gt(
        derived_path, spatial_path, partition, indices, with_spatial_gt=True
    )
    assert tables is not None
    provider = GTOracleProvider(tables)
    return run_with_provider(
        qa_records,
        provider,
        evidence,
        provider_kind="gt-oracle",
        partition=partition,
        count_source=count_source,
        output_dir=output_dir,
        qa_file=qa_path,
        limit=limit,
        oracle_diagnostic=True,
        r_source=r_source,
        r_map=r_map,
        r_source_stats=r_source_stats,
        final=final,
        smoke=smoke,
        run_label=run_label,
        seed=seed,
        outcomes_out=outcomes_out,
        extra_metrics={"method": "GT oracle program execution (diagnostic upper bound)"},
    )


def run_predictions(
    qa_path: str | Path,
    image_predictions_path: str | Path,
    query_predictions_path: str | Path,
    *,
    derived_path: str | Path = f"{DEFAULT_DERIVED_DIR}/derived_boxes.jsonl",
    partition: str = "val-dev",
    count_source: str = "head",
    limit: int | None = None,
    output_dir: str | Path | None = "results/e5-smoke",
    provider_name: str = "expert",
    r_source: str = "oracle",
    r_map: Mapping[str, Sequence[str] | None] | None = None,
    r_source_stats: Mapping[str, Any] | None = None,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    seed: int | None = None,
    outcomes_out: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """从预测表运行（E1/E2/E5 dump 的预测表入口）。"""
    qa_records = load_qa(qa_path, limit=limit)
    indices = {int(r["image_index"]) for r in qa_records}
    _, _, evidence = _evidence_and_gt(
        derived_path, None, partition, indices, with_spatial_gt=False
    )
    provider = build_expert_provider(
        image_predictions_path=image_predictions_path,
        query_predictions_path=query_predictions_path,
        name=provider_name,
    )
    return run_with_provider(
        qa_records,
        provider,
        evidence,
        provider_kind="predictions",
        partition=partition,
        count_source=count_source,
        output_dir=output_dir,
        qa_file=qa_path,
        limit=limit,
        oracle_diagnostic=False,
        r_source=r_source,
        r_map=r_map,
        r_source_stats=r_source_stats,
        final=final,
        smoke=smoke,
        run_label=run_label,
        seed=seed,
        outcomes_out=outcomes_out,
        extra_metrics={"method": "single-provider prediction tables (plan execution)"},
    )
