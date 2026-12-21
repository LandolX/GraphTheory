"""P-A per-expert composite 与 P-B cluster aggregation 评测（E5，docs/04 §4）。

- **P-A（主终点）**：对任务 t 的有效能力集合 R(t)，代表映射
  ``representatives[cap]`` 给出 S(t) 中每个能力对应的代表专家（去重）。每个
  专家 v 用自己的四头预测执行完整 program；``per_expert_composite`` = 对 t 平均
  ``(1/|S(t)|) * sum_{v in S(t)} 1[correct_v(t)]``。无 R 的题（SLM 缺解析/契约
  非法）不进入 composite（在 n_no_R 汇报）。
- **P-B（次终点/兜底）**：``cluster_map`` 按能力拼接各专家头
  （color/shape/spatial/count），得到 ``CompositeCapabilityProvider``；在全部题
  上执行 program，报 ``cluster_accuracy``。
- 默认代表/cluster 映射（Lead 约定）：S=4 的 medium 专家
  ``A-color-medium / B-shape-medium / C-spatial-medium / D-count-medium``；
  可用 ``--representatives`` / ``--cluster-map`` 覆盖。专家名来自预测目录
  manifest 的 ``node``（或目录名）。
- 输出 per-question：单 provider 用 ``per_question.jsonl``；P-A 用
  ``per_question_pa.jsonl``（correct 为 S(t) 上平均的 float）；P-B 用
  ``per_question.jsonl``（provider=cluster）；专家多于一个时另写
  ``per_question_<expert>.jsonl``。
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .adapters import (
    PredictionTableProvider,
    build_cluster_provider,
    load_image_predictions,
    load_query_predictions,
)
from .evaluate import (
    _MODEL_DISCLAIMER,
    _new_bucket,
    _r_size_key,
    canonical_r_key,
    evaluate_qa,
    load_qa,
    per_question_row_from_outcome,
    run_with_provider,
    write_outputs,
    write_per_question,
)
from .oracle import DEFAULT_DERIVED_DIR, evidence_from_record, load_derived_records
from .protocols import CAPABILITY_ORDER
from .r_sources import build_r_lookup, effective_R

DEFAULT_REPRESENTATIVES: dict[str, str] = {
    "color": "A-color-medium",
    "shape": "B-shape-medium",
    "spatial": "C-spatial-medium",
    "count": "D-count-medium",
}

_ALL_CAPS = tuple(CAPABILITY_ORDER)


def parse_capability_map(
    spec: str | Mapping[str, str] | None,
    *,
    default: Mapping[str, str] | None = None,
    valid_experts: Iterable[str] | None = None,
    label: str = "mapping",
) -> dict[str, str]:
    """解析 ``color=A,shape=B,spatial=C,count=D``（或 JSON 对象 / dict）。

    ``spec`` 为 None 时用 ``default``（默认 S=4 medium 代表）。要求四个能力
    全部给出、值必须存在于已加载专家（若给出 ``valid_experts``）。
    """
    if spec is None:
        if default is None:
            raise ValueError(f"{label} 未提供且没有默认值；请提供 color=...,shape=...,spatial=...,count=...")
        mapping = {str(k): str(v) for k, v in default.items()}
    elif isinstance(spec, Mapping):
        mapping = {str(k): str(v) for k, v in spec.items()}
    else:
        text = str(spec).strip()
        if not text:
            raise ValueError(f"{label} 为空；请提供 color=...,shape=...,spatial=...,count=...")
        if text.startswith("{"):
            data = json.loads(text)
            if not isinstance(data, dict):
                raise ValueError(f"{label} JSON 必须是对象")
            mapping = {str(k): str(v) for k, v in data.items()}
        else:
            mapping = {}
            for part in text.split(","):
                part = part.strip()
                if not part:
                    continue
                if "=" not in part:
                    raise ValueError(f"{label} 项 {part!r} 需为 capability=expert")
                cap, expert = part.split("=", 1)
                cap, expert = cap.strip(), expert.strip()
                if not cap or not expert:
                    raise ValueError(f"{label} 项 {part!r} 为空")
                if cap in mapping:
                    raise ValueError(f"{label} 中能力 {cap!r} 重复")
                mapping[cap] = expert
    unknown = sorted(set(mapping) - set(_ALL_CAPS))
    if unknown:
        raise ValueError(f"{label} 含未知能力 {unknown}；允许 {list(_ALL_CAPS)}")
    missing = [c for c in _ALL_CAPS if c not in mapping]
    if missing:
        raise ValueError(f"{label} 缺能力 {missing}；必须给全 {list(_ALL_CAPS)}")
    ordered = {c: mapping[c] for c in _ALL_CAPS}
    if valid_experts is not None:
        valid = set(valid_experts)
        bad = {c: ordered[c] for c in _ALL_CAPS if ordered[c] not in valid}
        if bad:
            raise ValueError(
                f"{label} 引用了未加载的专家 {bad}；已加载专家={sorted(valid)}。"
                "请用 --representatives / --cluster-map 显式映射到已 dump 的专家。"
            )
    return ordered


def _safe_expert_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def load_prediction_sets(
    prediction_dirs: Sequence[str | Path],
) -> tuple[dict[str, PredictionTableProvider], dict[str, dict[str, Any]], bool]:
    """从多个预测目录加载专家 provider（name=manifest.node / 目录名）。"""
    if not prediction_dirs:
        raise ValueError("--predictions-dir 至少给一个目录")
    providers: dict[str, PredictionTableProvider] = {}
    infos: dict[str, dict[str, Any]] = {}
    auto_smoke = False
    for raw_dir in prediction_dirs:
        directory = Path(raw_dir)
        image_path = directory / "image_predictions.jsonl"
        query_path = directory / "query_predictions.jsonl"
        if not image_path.is_file() or not query_path.is_file():
            raise FileNotFoundError(
                f"预测目录 {directory} 需同时含 image_predictions.jsonl 与 query_predictions.jsonl"
            )
        manifest: dict[str, Any] | None = None
        manifest_path = directory / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        base_name = None
        if manifest:
            base_name = manifest.get("node") or manifest.get("expert")
        if not base_name:
            base_name = directory.name
        name = str(base_name)
        if name in providers:
            name = directory.name
            if name in providers:
                name = f"{directory.name}#{len(providers)}"
        images = load_image_predictions(image_path)
        queries = load_query_predictions(query_path)
        providers[name] = PredictionTableProvider(images, queries, name=name)
        infos[name] = {
            "dir": str(directory),
            "name": name,
            "manifest": manifest,
            "image_predictions": str(image_path),
            "query_predictions": str(query_path),
            "n_images": len(images),
            "n_queries": len(queries),
        }
        if manifest and manifest.get("smoke"):
            auto_smoke = True
    return providers, infos, auto_smoke


def make_cluster_provider(
    providers: Mapping[str, PredictionTableProvider],
    cluster_map: Mapping[str, str],
):
    """按 cluster_map 拼 P-B provider（color/shape/spatial/count 各取一个专家）。"""
    return build_cluster_provider(
        color=providers[cluster_map["color"]],
        shape=providers[cluster_map["shape"]],
        spatial=providers[cluster_map["spatial"]],
        count=providers[cluster_map["count"]],
        name="cluster",
    )


def _finalize_pa_strata(strata: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(strata):
        b = strata[key]
        n = b["n"]
        out[key] = {
            "n": n,
            "correct": b["correct"],  # sum of per-task scores (float)
            "exact_match": (b["correct"] / n) if n else None,
            "n_all_correct": b["n_all_correct"],
            "n_execution_failures": b["n_execution_failures"],
        }
    return out


def evaluate_expert_suite(
    qa_records: Sequence[Mapping[str, Any]],
    providers: Mapping[str, PredictionTableProvider],
    evidence: Mapping[int, Any],
    *,
    representatives: Mapping[str, str] | None = None,
    cluster_map: Mapping[str, str] | None = None,
    count_source: str = "head",
    partition: str = "val-dev",
    r_source: str = "oracle",
    r_map: Mapping[str, Sequence[str] | None] | None = None,
    r_source_stats: Mapping[str, Any] | None = None,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    seed: int | None = None,
    limit: int | None = None,
    qa_file: str | Path | None = None,
    output_dir: str | Path | None = None,
    dump_per_question: bool = False,
    write: bool = True,
    expert_infos: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """P-A + P-B 套件评测；返回 (metrics, failures)，按需写盘。"""
    started = time.perf_counter()
    if not providers:
        raise ValueError("没有专家 provider")
    expert_names = sorted(providers)
    reps = parse_capability_map(
        representatives, default=DEFAULT_REPRESENTATIVES, valid_experts=expert_names,
        label="representatives",
    )
    cmap = parse_capability_map(
        cluster_map if cluster_map is not None else reps,
        default=DEFAULT_REPRESENTATIVES,
        valid_experts=expert_names,
        label="cluster_map",
    )
    run_label = run_label or ("pipeline_smoke" if smoke else None)
    n = len(qa_records)
    outcomes_by_expert: dict[str, list[dict[str, Any]]] = {}
    outcomes_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    per_expert: dict[str, dict[str, Any]] = {}
    failures_all: list[dict[str, Any]] = []

    for name in expert_names:
        provider = providers[name]
        outcomes: list[dict[str, Any]] = []
        metrics_v, failures_v = evaluate_qa(
            qa_records,
            provider,
            evidence,
            count_source=count_source,
            partition=partition,
            provider_kind="expert",
            r_source=r_source,
            r_map=r_map,
            r_source_stats=r_source_stats,
            final=final,
            smoke=smoke,
            run_label=run_label,
            seed=seed,
            qa_file=qa_file,
            limit=limit,
            outcomes_out=outcomes,
            extra_metrics={
                "method": "per-expert program execution (P-A inputs)",
                "evaluation_mode": "pa_pb_suite",
            },
        )
        per_expert[name] = metrics_v
        outcomes_by_expert[name] = outcomes
        outcomes_by_id[name] = {str(row["id"]): row for row in outcomes}
        for failure in failures_v:
            failure["mode"] = "expert"
            failure["provider"] = name
            failures_all.append(failure)

    # ---------------- P-A per-expert composite ----------------
    strata: dict[str, dict[str, dict[str, Any]]] = {
        "by_R": {},
        "by_answer_type": {},
        "by_R_size": {},
    }
    s_hist: Counter[str] = Counter()
    fail_cats: Counter[str] = Counter()
    pa_scores: list[float] = []
    n_with_R = n_no_R = n_any_fail = 0
    pa_rows: list[dict[str, Any]] = []

    for rec in qa_records:
        qa_id = str(rec.get("id"))
        answer_type = str(rec.get("answer_type"))
        R_eff = effective_R(rec, r_source=r_source, r_map=r_map)
        if not R_eff:
            n_no_R += 1
            pa_rows.append(
                {
                    "id": qa_id,
                    "provider": "per-expert-composite",
                    "mode": "PA",
                    "correct": None,
                    "n_involved": 0,
                    "n_correct_experts": 0,
                    "S": [],
                    "no_R": True,
                    "execution_failed": False,
                    "R": [],
                    "R_source": r_source,
                    "answer_type": answer_type,
                    "partition": partition,
                    "final": bool(final),
                    "smoke": bool(smoke),
                }
            )
            continue
        n_with_R += 1
        S: list[str] = []
        for cap in _ALL_CAPS:
            if cap in R_eff:
                expert = reps[cap]
                if expert not in S:
                    S.append(expert)
        n_correct_experts = 0
        any_fail = False
        task_fail_cats: list[str] = []
        for expert in S:
            outcome = outcomes_by_id[expert][qa_id]
            if outcome.get("correct"):
                n_correct_experts += 1
            if outcome.get("execution_failed"):
                any_fail = True
                task_fail_cats.append(outcome.get("category") or "unknown")
        score = n_correct_experts / len(S)
        pa_scores.append(score)
        if any_fail:
            n_any_fail += 1
        for cat in task_fail_cats:
            fail_cats[cat] += 1
        r_key, r_size = canonical_r_key(R_eff)
        for stratum_name, key in (
            ("by_R", r_key),
            ("by_answer_type", answer_type),
            ("by_R_size", _r_size_key(r_size)),
        ):
            bucket = strata[stratum_name].setdefault(
                key, {"n": 0, "correct": 0.0, "n_execution_failures": 0, "n_all_correct": 0}
            )
            bucket["n"] += 1
            bucket["correct"] += score
            bucket["n_all_correct"] += int(score == 1.0)
            bucket["n_execution_failures"] += int(any_fail)
        s_hist["|".join(S)] += 1
        pa_rows.append(
            {
                "id": qa_id,
                "provider": "per-expert-composite",
                "mode": "PA",
                "correct": float(score),
                "n_involved": len(S),
                "n_correct_experts": n_correct_experts,
                "S": S,
                "no_R": False,
                "execution_failed": any_fail,
                "R": list(R_eff),
                "R_source": r_source,
                "answer_type": answer_type,
                "partition": partition,
                "final": bool(final),
                "smoke": bool(smoke),
            }
        )

    pa_score_mean = (sum(pa_scores) / len(pa_scores)) if pa_scores else None
    pa_details: dict[str, Any] = {
        "n": n_with_R,
        "n_no_R": n_no_R,
        "score": pa_score_mean,
        "by_R": _finalize_pa_strata(strata["by_R"]),
        "by_answer_type": _finalize_pa_strata(strata["by_answer_type"]),
        "by_R_size": _finalize_pa_strata(strata["by_R_size"]),
        "S_histogram": dict(sorted(s_hist.items())),
        "n_with_any_execution_failure": n_any_fail,
        "failure_categories": dict(sorted(fail_cats.items())),
        "note": (
            "P-A per-expert composite: per-task score = mean_{v in S(t)} 1[correct_v(t)]; "
            "S(t) = reps[R(t)] dedup; tasks without R excluded (n_no_R)."
        ),
    }

    # ---------------- P-B cluster aggregation ----------------
    cluster_provider = make_cluster_provider(providers, cmap)
    cluster_outcomes: list[dict[str, Any]] = []
    cluster_metrics, cluster_failures = evaluate_qa(
        qa_records,
        cluster_provider,
        evidence,
        count_source=count_source,
        partition=partition,
        provider_kind="cluster",
        r_source=r_source,
        r_map=r_map,
        r_source_stats=r_source_stats,
        final=final,
        smoke=smoke,
        run_label=run_label,
        seed=seed,
        qa_file=qa_file,
        limit=limit,
        outcomes_out=cluster_outcomes,
        extra_metrics={
            "method": "P-B cluster aggregation",
            "evaluation_mode": "pa_pb_suite",
            "cluster_map": cmap,
        },
    )
    cluster_metrics["cluster_accuracy"] = cluster_metrics.get("exact_match")
    for failure in cluster_failures:
        failure["mode"] = "cluster"
        failure["provider"] = "cluster"
        failures_all.append(failure)

    # ---------------- per-question rows / files ----------------
    per_expert_rows: dict[str, list[dict[str, Any]]] = {}
    for name in expert_names:
        rows_v = []
        for outcome in outcomes_by_expert[name]:
            row = per_question_row_from_outcome(
                outcome,
                mode="expert",
                provider=name,
                partition=partition,
                final=bool(final),
                smoke=bool(smoke),
            )
            rows_v.append(row)
        per_expert_rows[name] = rows_v
    cluster_rows = []
    for outcome in cluster_outcomes:
        row = per_question_row_from_outcome(
            outcome,
            mode="PB",
            provider="cluster",
            partition=partition,
            final=bool(final),
            smoke=bool(smoke),
        )
        cluster_rows.append(row)

    per_question_files: dict[str, Any] = {}
    if dump_per_question and output_dir is not None and write:
        write_per_question(output_dir, pa_rows, "per_question_pa.jsonl")
        write_per_question(output_dir, cluster_rows, "per_question.jsonl")
        per_expert_files: dict[str, str] = {}
        if len(expert_names) > 1:
            for name in expert_names:
                filename = f"per_question_{_safe_expert_filename(name)}.jsonl"
                write_per_question(output_dir, per_expert_rows[name], filename)
                per_expert_files[name] = filename
        per_question_files = {
            "pa": "per_question_pa.jsonl",
            "cluster": "per_question.jsonl",
            "per_expert": per_expert_files,
        }

    r_stats = dict(r_source_stats) if r_source_stats is not None else (
        build_r_lookup(qa_records, "oracle")[1] if r_source == "oracle" else None
    )
    elapsed = time.perf_counter() - started
    metrics: dict[str, Any] = {
        "experiment": "E5",
        "schema_version": 1,
        "protocol": "E5 composite evaluation (P-A per-expert composite + P-B cluster aggregation)",
        "evaluation_mode": "pa_pb_suite",
        "method": "P-A per-expert composite (primary) + P-B cluster aggregation (secondary)",
        "provider_kind": "expert_suite",
        "provider_name": "per-expert-composite+cluster",
        "seed": seed,
        "partition": partition,
        "final": bool(final),
        "smoke": bool(smoke),
        "run_label": run_label,
        "oracle_diagnostic": False,
        "result_kind": "model_result",
        "disclaimer": _MODEL_DISCLAIMER,
        "count_source": count_source,
        "r_source": r_source,
        "r_source_stats": r_stats,
        "dataset": {
            "qa_file": str(qa_file) if qa_file is not None else None,
            "limit": limit,
            "n_evaluated": n,
        },
        "n_total": n,
        "n_questions_with_R": n_with_R,
        "n_questions_no_R": n_no_R,
        "representatives": reps,
        "cluster_map": cmap,
        "expert_sources": {name: infos_for(info) for name, info in (expert_infos or {}).items()},
        "exact_match": pa_score_mean,
        "exact_match_provider": "per-expert-composite",
        "per_expert_composite": pa_score_mean,
        "per_expert_composite_details": pa_details,
        "per_expert": per_expert,
        "cluster": cluster_metrics,
        "cluster_accuracy": cluster_metrics.get("exact_match"),
        "by_R": pa_details["by_R"],
        "by_answer_type": pa_details["by_answer_type"],
        "by_R_size": pa_details["by_R_size"],
        "failure_categories": dict(sorted(fail_cats.items())),
        "n_with_any_execution_failure": n_any_fail,
        "n_failures_logged": len(failures_all),
        "failures_file": "failures.jsonl",
        "per_question_files": per_question_files,
        "elapsed_seconds": round(elapsed, 3),
    }
    if output_dir is not None:
        metrics["output_dir"] = str(output_dir)
        if write:
            write_outputs(output_dir, metrics, failures_all)
    return metrics, failures_all


def infos_for(info: Mapping[str, Any]) -> dict[str, Any]:
    """从 load_prediction_sets 的 info 提取可放进 metrics 的轻量来源信息。"""
    manifest = info.get("manifest") or {}
    return {
        "dir": info.get("dir"),
        "name": info.get("name"),
        "manifest_node": manifest.get("node"),
        "checkpoint": manifest.get("checkpoint"),
        "checkpoint_sha256": manifest.get("checkpoint_sha256"),
        "split": manifest.get("split"),
        "smoke": manifest.get("smoke"),
        "mock_backbone": manifest.get("mock_backbone"),
        "pool_id": manifest.get("pool_id"),
        "final": manifest.get("final"),
    }


def _load_qa_evidence(
    qa_path: str | Path,
    derived_path: str | Path,
    partition: str,
    limit: int | None,
) -> tuple[list[dict[str, Any]], dict[int, Any]]:
    qa_records = load_qa(qa_path, limit=limit)
    indices = {int(rec["image_index"]) for rec in qa_records}
    records = load_derived_records(derived_path, partition=partition, image_indices=indices)
    evidence = {idx: evidence_from_record(rec) for idx, rec in records.items()}
    return qa_records, evidence


def run_pa_pb(
    qa_path: str | Path,
    prediction_dirs: Sequence[str | Path],
    *,
    representatives: str | Mapping[str, str] | None = None,
    cluster_map: str | Mapping[str, str] | None = None,
    derived_path: str | Path = f"{DEFAULT_DERIVED_DIR}/derived_boxes.jsonl",
    partition: str = "val-dev",
    count_source: str = "head",
    limit: int | None = None,
    output_dir: str | Path | None = "results/e5-smoke",
    r_source: str = "oracle",
    slm_parse_path: str | Path | None = None,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    seed: int | None = None,
    dump_per_question: bool = False,
    write: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """CLI 用：加载预测目录 + QA/evidence，运行 P-A + P-B 套件。"""
    qa_records, evidence = _load_qa_evidence(qa_path, derived_path, partition, limit)
    r_map, r_stats = build_r_lookup(qa_records, r_source, slm_parse_path)
    providers, infos, auto_smoke = load_prediction_sets(prediction_dirs)
    effective_reps = representatives if representatives is not None else DEFAULT_REPRESENTATIVES
    reps = parse_capability_map(
        effective_reps, default=DEFAULT_REPRESENTATIVES, valid_experts=providers,
        label="representatives",
    )
    effective_cmap = cluster_map if cluster_map is not None else reps
    cmap = parse_capability_map(
        effective_cmap, default=DEFAULT_REPRESENTATIVES, valid_experts=providers,
        label="cluster_map",
    )
    run_label = run_label or ("pipeline_smoke" if (smoke or auto_smoke) else None)
    return evaluate_expert_suite(
        qa_records,
        providers,
        evidence,
        representatives=reps,
        cluster_map=cmap,
        count_source=count_source,
        partition=partition,
        r_source=r_source,
        r_map=r_map,
        r_source_stats=r_stats,
        final=final,
        smoke=smoke or auto_smoke,
        run_label=run_label,
        seed=seed,
        limit=limit,
        qa_file=qa_path,
        output_dir=output_dir,
        dump_per_question=dump_per_question,
        write=write,
        expert_infos=infos,
    )


def run_cluster(
    qa_path: str | Path,
    prediction_dirs: Sequence[str | Path],
    *,
    cluster_map: str | Mapping[str, str] | None = None,
    derived_path: str | Path = f"{DEFAULT_DERIVED_DIR}/derived_boxes.jsonl",
    partition: str = "val-dev",
    count_source: str = "head",
    limit: int | None = None,
    output_dir: str | Path | None = "results/e5-smoke",
    r_source: str = "oracle",
    slm_parse_path: str | Path | None = None,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    seed: int | None = None,
    dump_per_question: bool = False,
    write: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """CLI 用：只跑 P-B cluster aggregation（--provider cluster，未给 --representatives）。"""
    qa_records, evidence = _load_qa_evidence(qa_path, derived_path, partition, limit)
    r_map, r_stats = build_r_lookup(qa_records, r_source, slm_parse_path)
    providers, infos, auto_smoke = load_prediction_sets(prediction_dirs)
    cmap = parse_capability_map(
        cluster_map if cluster_map is not None else DEFAULT_REPRESENTATIVES,
        default=DEFAULT_REPRESENTATIVES,
        valid_experts=providers,
        label="cluster_map",
    )
    cluster_provider = make_cluster_provider(providers, cmap)
    run_label = run_label or ("pipeline_smoke" if (smoke or auto_smoke) else None)
    outcomes: list[dict[str, Any]] = []
    metrics, failures = run_with_provider(
        qa_records,
        cluster_provider,
        evidence,
        provider_kind="cluster",
        partition=partition,
        count_source=count_source,
        output_dir=output_dir,
        qa_file=qa_path,
        limit=limit,
        oracle_diagnostic=False,
        r_source=r_source,
        r_map=r_map,
        r_source_stats=r_stats,
        final=final,
        smoke=smoke or auto_smoke,
        run_label=run_label,
        seed=seed,
        outcomes_out=outcomes,
        extra_metrics={
            "method": "P-B cluster aggregation",
            "evaluation_mode": "cluster_only",
            "cluster_map": cmap,
            "cluster_accuracy": None,  # filled below
            "expert_sources": {name: infos_for(info) for name, info in infos.items()},
        },
        write=False,
    )
    metrics["cluster_accuracy"] = metrics.get("exact_match")
    per_question_files: dict[str, Any] = {}
    if dump_per_question and output_dir is not None and write:
        rows = [
            per_question_row_from_outcome(
                outcome,
                mode="PB",
                provider="cluster",
                partition=partition,
                final=bool(final),
                smoke=bool(metrics.get("smoke")),
            )
            for outcome in outcomes
        ]
        write_per_question(output_dir, rows, "per_question.jsonl")
        per_question_files = {"cluster": "per_question.jsonl"}
    metrics["per_question_files"] = per_question_files
    if output_dir is not None and write:
        write_outputs(output_dir, metrics, failures)
    return metrics, failures
