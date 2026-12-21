#!/usr/bin/env python3
"""E5 综合任务评测入口（CLEVR 程序执行器 + 可替换 provider + P-A/P-B）。

可用模式
--------
* ``--provider gt-oracle``: GT 标签执行程序（**诊断上界**，不是模型成绩）。
* ``--provider predictions``: 显式 ``--image-predictions`` / ``--query-predictions``
  两级预测表（单 provider）。
* ``--provider expert --predictions-dir DIR [DIR ...]``: P-A per-expert composite
  （``--representatives`` 或默认 medium S=4 代表） + P-B cluster aggregation
  （``--cluster-map`` 或默认复用 representatives）。
* ``--provider cluster --predictions-dir DIR ...``: P-B cluster aggregation
  （``--cluster-map`` 默认 medium S=4 代表；若同时给 ``--representatives`` 则也报 P-A）。
* ``--r-source oracle|slm``：R(t) 来自 QA oracle 或 ``parse_tasks.py`` 缓存
  （``--slm-parse``）；缺解析/契约非法按“无 R”处理并单独统计。
* ``--qa-file qa_val_test.jsonl`` **仅**在显式 ``--final`` 时允许（val-test 最终
  评测入口）；开发只用 val-dev。
* ``--dump-per-question``：单 provider/cluster 写 ``per_question.jsonl``；P-A 写
  ``per_question_pa.jsonl``；多专家另写 ``per_question_<expert>.jsonl``。
* ``--audit-spatial`` / ``--convert-native-dumps``：原有数据审计与 train-core
  原生 dump 转换工具。

GT oracle 结果始终标 ``oracle_upper_bound_diagnostic``（``oracle_diagnostic=true``），
永不进入模型成绩表。``--smoke`` 标记 pipeline smoke（非模型性能）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adtl.e5.evaluate import (  # noqa: E402
    QA_VAL_DEV,
    SPATIAL_FILE,
    load_qa,
    per_question_row_from_outcome,
    run_gt_oracle,
    run_predictions,
    write_outputs,
    write_per_question,
)
from adtl.e5.oracle import (  # noqa: E402
    DEFAULT_DERIVED_DIR,
    DEFAULT_SCENES_ZIP,
    audit_native_label_files,
    audit_spatial,
    gt_tables_from_records,
    load_derived_records,
    load_spatial_into,
    load_val_scenes_from_zip,
)
from adtl.e5.pa_pb import run_cluster, run_pa_pb  # noqa: E402
from adtl.e5.r_sources import build_r_lookup  # noqa: E402

DERIVED_BOXES = f"{DEFAULT_DERIVED_DIR}/derived_boxes.jsonl"
NATIVE_COLOR = f"{DEFAULT_DERIVED_DIR}/native_color.jsonl"
NATIVE_SHAPE = f"{DEFAULT_DERIVED_DIR}/native_shape.jsonl"


def _abs(path_str: str | None, default: str) -> Path:
    if path_str is None:
        return Path(default) if Path(default).is_absolute() else (ROOT / default)
    path = Path(path_str)
    return path if path.is_absolute() else (Path.cwd() / path)


def run_audit(args, output_dir: Path) -> int:
    partition = args.partition or "val-dev"
    derived_path = _abs(args.derived_boxes, DERIVED_BOXES)
    spatial_path = _abs(args.native_spatial, SPATIAL_FILE)
    scenes_zip = _abs(args.scenes_zip, DEFAULT_SCENES_ZIP)
    print(f"[e5-audit] partition={partition}")
    print(f"[e5-audit] derived_boxes={derived_path}")
    print(f"[e5-audit] native_spatial={spatial_path}")
    print(f"[e5-audit] scenes_zip={scenes_zip}")
    records = load_derived_records(derived_path, partition=partition)
    tables = gt_tables_from_records(records, partition=partition)
    load_spatial_into(
        tables,
        spatial_path,
        partition=partition,
        image_indices=records.keys(),
        require_two_positives=True,
    )
    scenes = load_val_scenes_from_zip(scenes_zip)
    result = audit_spatial(scenes, records, tables, partition=partition)
    if not args.skip_native_audit:
        native = audit_native_label_files(
            records,
            partition=partition,
            native_color_path=_abs(args.native_color, NATIVE_COLOR),
            native_shape_path=_abs(args.native_shape, NATIVE_SHAPE),
        )
        result["native_labels"] = native
        result["pass"] = bool(result["pass"] and native["pass"])
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "spatial_audit.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(
        "[e5-audit] "
        f"images={result['n_images']} objects={result['n_objects']} "
        f"ordered_pairs={result['n_ordered_pairs']} "
        f"attr_mismatch={result['object_count_and_attribute_mismatches']} "
        f"center_mismatch={result['pixel_center_mismatches']} "
        f"spatial_mismatch={result['spatial_label_mismatches_vs_scene_relationships']} "
        f"positive_hist={result['positive_count_histogram']} pass={result['pass']}"
    )
    print(f"[e5-audit] wrote {out_path}")
    return 0 if result["pass"] else 1


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def summarize(metrics: dict, failures: list[dict], output_dir: Path) -> None:
    mode = metrics.get("evaluation_mode")
    print(
        f"[e5] experiment={metrics.get('experiment')} provider_kind={metrics.get('provider_kind')} "
        f"method={metrics.get('method')} result_kind={metrics.get('result_kind')} "
        f"smoke={metrics.get('smoke')} final={metrics.get('final')} "
        f"r_source={metrics.get('r_source')} partition={metrics.get('partition')} n={metrics.get('n_total')}"
    )
    if mode == "pa_pb_suite":
        details = metrics.get("per_expert_composite_details") or {}
        print(
            f"[e5] P-A per_expert_composite={_fmt(metrics.get('per_expert_composite'))} "
            f"n={details.get('n')} n_no_R={details.get('n_no_R')} "
            f"n_with_any_execution_failure={details.get('n_with_any_execution_failure')}"
        )
        for name, m in sorted((metrics.get("per_expert") or {}).items()):
            print(
                f"[e5]   expert {name}: exact_match={_fmt(m.get('exact_match'))} "
                f"n={m.get('n_total')} n_executed={m.get('n_executed')} "
                f"exec_fail={m.get('n_execution_failures')}"
            )
        cluster = metrics.get("cluster") or {}
        print(
            f"[e5] P-B cluster_accuracy={_fmt(metrics.get('cluster_accuracy'))} "
            f"n={cluster.get('n_total')} n_executed={cluster.get('n_executed')} "
            f"n_execution_failures={cluster.get('n_execution_failures')} "
            f"n_wrong_answers={cluster.get('n_wrong_answers')}"
        )
        for name in ("by_R", "by_answer_type", "by_R_size"):
            print(f"[e5] P-A {name}:")
            for key, bucket in (metrics.get(name) or {}).items():
                print(
                    f"[e5]   {key}: n={bucket['n']} exact_match={_fmt(bucket['exact_match'])} "
                    f"exec_fail={bucket['n_execution_failures']} all_correct={bucket.get('n_all_correct')}"
                )
        print(f"[e5] P-A failure_categories={metrics.get('failure_categories')}")
        print(f"[e5] representatives={metrics.get('representatives')} cluster_map={metrics.get('cluster_map')}")
        print(f"[e5] r_source_stats: {json.dumps(metrics.get('r_source_stats'), ensure_ascii=False)}")
        print(f"[e5] per_question_files={metrics.get('per_question_files')}")
    else:
        print(
            f"[e5] n_executed={metrics.get('n_executed')} "
            f"n_execution_failures={metrics.get('n_execution_failures')} "
            f"n_wrong_answers={metrics.get('n_wrong_answers')} "
            f"failure_categories={metrics.get('failure_categories')}"
        )
        print(
            f"[e5] exact_match={_fmt(metrics.get('exact_match'))} "
            f"exact_match_provider={metrics.get('exact_match_provider')} "
            f"accuracy_on_executed={_fmt(metrics.get('accuracy_on_executed'))}"
        )
        if metrics.get("cluster_accuracy") is not None:
            print(
                f"[e5] cluster_accuracy={_fmt(metrics.get('cluster_accuracy'))} "
                f"cluster_map={metrics.get('cluster_map')}"
            )
        if metrics.get("r_source") == "slm":
            print(f"[e5] r_source_stats: {json.dumps(metrics.get('r_source_stats'), ensure_ascii=False)}")
        for name in ("by_answer_type", "by_R", "by_R_size"):
            print(f"[e5] {name}:")
            for key, bucket in (metrics.get(name) or {}).items():
                print(
                    f"[e5]   {key}: n={bucket['n']} correct={bucket['correct']} "
                    f"exact_match={_fmt(bucket['exact_match'])} "
                    f"exec_fail={bucket['n_execution_failures']}"
                )
        fc = metrics.get("function_coverage") or {}
        if fc:
            print(
                f"[e5] functions used={fc['n_functions_used']}/{fc['n_known_functions']} "
                f"covered_all_implemented={fc['covered_all_implemented']} "
                f"unknown={fc['unknown_functions_used']}"
            )
        print(f"[e5] per_question_files={metrics.get('per_question_files')}")
    print(
        f"[e5] wrote {output_dir / 'metrics.json'} and {output_dir / 'failures.jsonl'} "
        f"(failures logged: {len(failures)})"
    )
    if metrics.get("oracle_diagnostic"):
        print(
            "[e5] NOTE: 这是 GT oracle 诊断上界（验证程序执行器/接口），"
            "不是模型或专家集群成绩。"
        )
    elif metrics.get("smoke"):
        print("[e5] NOTE: pipeline smoke（小样本/1 步 checkpoint），不是模型性能结论。")
    else:
        print("[e5] NOTE: 模型/专家预测结果（provider 输出预测，size/material 为 oracle 上下文）。")


def _single_mode_per_question(
    outcomes: list[dict],
    metrics: dict,
    partition: str,
    final: bool,
    smoke: bool,
    mode: str,
    provider: str | None = None,
) -> list[dict]:
    rows = []
    for outcome in outcomes:
        row = per_question_row_from_outcome(
            outcome, mode=mode, partition=partition, final=bool(final), smoke=bool(smoke)
        )
        if provider is not None:
            row["provider"] = provider
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="E5 CLEVR program executor + composite evaluation (P-A/P-B)"
    )
    parser.add_argument(
        "--provider",
        choices=("gt-oracle", "expert", "cluster", "predictions"),
        default="gt-oracle",
    )
    parser.add_argument(
        "--count-source",
        choices=("head", "set"),
        default="head",
        help="count/exist 来源：head=D 头查询预测（默认）；set=对预测集合符号计数（诊断）",
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条 QA（先小后全）")
    parser.add_argument("--output-dir", default="results/e5-smoke")
    parser.add_argument("--qa-file", default=None, help="val-dev；qa_val_test.jsonl 仅 --final")
    parser.add_argument("--partition", default=None, help="默认由 QA 文件名推导（val-dev/val-test）")
    parser.add_argument("--derived-boxes", default=None)
    parser.add_argument("--native-spatial", default=None)
    parser.add_argument("--image-predictions", default=None, help="predictions provider: 图像级预测 JSONL")
    parser.add_argument("--query-predictions", default=None, help="predictions provider: 查询级预测 JSONL")
    parser.add_argument("--provider-name", default="expert", help="predictions provider 显示名")
    parser.add_argument("--predictions-dir", nargs="+", default=None, help="expert/cluster: 一个或多个预测目录")
    parser.add_argument("--representatives", default=None, help="P-A 代表映射 color=...,shape=...,spatial=...,count=...")
    parser.add_argument("--cluster-map", default=None, help="P-B 能力→专家映射 color=...,shape=...,spatial=...,count=...")
    parser.add_argument("--r-source", choices=("oracle", "slm"), default="oracle")
    parser.add_argument("--slm-parse", default=None, help="parse_tasks.py 输出 JSONL（--r-source slm 必需）")
    parser.add_argument("--final", action="store_true", help="最终评测：val-test 必需；metrics 记 final=true")
    parser.add_argument("--smoke", action="store_true", help="标记 pipeline smoke（非模型性能）")
    parser.add_argument("--run-label", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dump-per-question", action="store_true")
    parser.add_argument("--audit-spatial", action="store_true", help="运行 GT 空间语义/标签审计后退出")
    parser.add_argument("--convert-native-dumps", nargs="+", default=None, metavar="DUMP.jsonl")
    parser.add_argument("--out-image-predictions", default=None)
    parser.add_argument("--out-query-predictions", default=None)
    parser.add_argument("--scenes-zip", default=None)
    parser.add_argument("--native-color", default=None)
    parser.add_argument("--native-shape", default=None)
    parser.add_argument("--skip-native-audit", action="store_true")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir

    if args.audit_spatial:
        return run_audit(args, output_dir)

    if args.convert_native_dumps:
        from adtl.e5.adapters import (
            convert_native_prediction_dumps,
            num_objects_by_image_from_derived,
        )

        partition = args.partition or "val-dev"
        derived_path = _abs(args.derived_boxes, DERIVED_BOXES)
        n_objects = num_objects_by_image_from_derived(derived_path, partition=partition)
        out_img = (
            Path(args.out_image_predictions)
            if args.out_image_predictions
            else output_dir / "native_converted_image_predictions.jsonl"
        )
        out_qry = (
            Path(args.out_query_predictions)
            if args.out_query_predictions
            else output_dir / "native_converted_query_predictions.jsonl"
        )
        summary = convert_native_prediction_dumps(
            args.convert_native_dumps,
            image_predictions_out=out_img,
            query_predictions_out=out_qry,
            partition=partition,
            num_objects_by_image=n_objects,
        )
        summary["image_predictions_out"] = str(out_img)
        summary["query_predictions_out"] = str(out_qry)
        print("[e5-convert] " + json.dumps(summary, ensure_ascii=False))
        print(
            "[e5-convert] 注意：只覆盖 dump 中出现的 native 标签样本；"
            "未覆盖的 E5 count/exist 查询会记 missing_prediction，不会用 GT 补洞。"
        )
        return 0

    # ---------------- QA 路径与 val-test 守卫 ----------------
    qa_path = _abs(args.qa_file, QA_VAL_DEV)
    if qa_path.name not in ("qa_val_dev.jsonl", "qa_val_test.jsonl"):
        parser.error(
            "只允许 qa_val_dev.jsonl（开发）或 qa_val_test.jsonl（仅 --final 最终评测）。"
        )
    qa_partition = "val-dev" if qa_path.name == "qa_val_dev.jsonl" else "val-test"
    if qa_partition == "val-test" and not args.final:
        parser.error(
            "qa_val_test.jsonl 仅允许在显式 --final（最终评测）时使用；"
            "开发/调参请用 qa_val_dev.jsonl。本命令未读取 val-test 数据。"
        )
    if args.partition is not None and args.partition != qa_partition:
        parser.error(
            f"--partition {args.partition} 与 QA 文件 {qa_path.name} 不一致（应为 {qa_partition}）"
        )
    partition = qa_partition
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.r_source == "slm" and not args.slm_parse:
        parser.error("--r-source slm 需要 --slm-parse <parse.jsonl>")
    if args.provider in ("expert", "cluster") and not args.predictions_dir:
        parser.error(f"--provider {args.provider} 需要 --predictions-dir DIR [DIR ...]")
    if args.provider == "predictions" and (not args.image_predictions or not args.query_predictions):
        parser.error("--provider predictions 需要 --image-predictions 与 --query-predictions")

    smoke = bool(args.smoke)
    run_label = args.run_label or ("pipeline_smoke" if smoke else None)
    slm_parse = str(_abs(args.slm_parse, args.slm_parse)) if args.slm_parse else None
    derived_path = _abs(args.derived_boxes, DERIVED_BOXES)

    try:
        if args.provider in ("expert", "cluster"):
            pred_dirs = [str(_abs(p, p)) for p in args.predictions_dir]
            if args.provider == "expert" or args.representatives is not None:
                # P-A + P-B 套件（--provider cluster 同时给 representatives 时也报 P-A）
                metrics, failures = run_pa_pb(
                    qa_path,
                    pred_dirs,
                    representatives=args.representatives,
                    cluster_map=args.cluster_map,
                    derived_path=derived_path,
                    partition=partition,
                    count_source=args.count_source,
                    limit=args.limit,
                    output_dir=output_dir,
                    r_source=args.r_source,
                    slm_parse_path=slm_parse,
                    final=args.final,
                    smoke=smoke,
                    run_label=run_label,
                    seed=args.seed,
                    dump_per_question=args.dump_per_question,
                )
            else:
                metrics, failures = run_cluster(
                    qa_path,
                    pred_dirs,
                    cluster_map=args.cluster_map,
                    derived_path=derived_path,
                    partition=partition,
                    count_source=args.count_source,
                    limit=args.limit,
                    output_dir=output_dir,
                    r_source=args.r_source,
                    slm_parse_path=slm_parse,
                    final=args.final,
                    smoke=smoke,
                    run_label=run_label,
                    seed=args.seed,
                    dump_per_question=args.dump_per_question,
                )
        else:
            qa_rows = load_qa(qa_path, limit=args.limit)
            r_map, r_stats = build_r_lookup(qa_rows, args.r_source, slm_parse)
            outcomes: list[dict] = []
            common = dict(
                derived_path=derived_path,
                partition=partition,
                count_source=args.count_source,
                limit=args.limit,
                output_dir=None,
                r_source=args.r_source,
                r_map=r_map,
                r_source_stats=r_stats,
                final=args.final,
                smoke=smoke,
                run_label=run_label,
                seed=args.seed,
                outcomes_out=outcomes,
            )
            if args.provider == "gt-oracle":
                metrics, failures = run_gt_oracle(
                    qa_path,
                    spatial_path=_abs(args.native_spatial, SPATIAL_FILE),
                    **common,
                )
            else:
                metrics, failures = run_predictions(
                    qa_path,
                    args.image_predictions,
                    args.query_predictions,
                    provider_name=args.provider_name,
                    **common,
                )
            if args.dump_per_question:
                rows = _single_mode_per_question(
                    outcomes, metrics, partition, args.final, smoke, "single"
                )
                write_per_question(output_dir, rows, "per_question.jsonl")
                metrics["per_question_file"] = "per_question.jsonl"
                metrics["per_question_files"] = {
                    "single": "per_question.jsonl",
                    "provider": metrics.get("provider_name"),
                }
            metrics["output_dir"] = str(output_dir)
            write_outputs(output_dir, metrics, failures)
    except SystemExit:
        raise
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summarize(metrics, failures, output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
