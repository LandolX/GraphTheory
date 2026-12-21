#!/usr/bin/env python3
"""E6: aggregate E3/E4/E5 results and run paired statistical tests.

Reads ``metrics.json`` files under the given result directories, normalises
E3/E4/E5 outputs, compares each method against a baseline with paired
bootstrap / sign-flip permutation / Wilcoxon tests, applies Holm-Bonferroni,
and writes ``summary.json`` / ``summary.md`` / ``summary.csv`` (+
``paired_tests.csv``, ``groups.csv``).

Safety defaults
---------------
* oracle diagnostics are excluded (``--include-oracle`` to include, flagged);
* val-test / ``final`` records are excluded (``--allow-final-test`` to include);
* smoke records are excluded (``--include-smoke`` to include, flagged);
* missing ids in per-question files are dropped with explicit counts
  (``--on-missing error`` to fail instead).

Examples
--------
    .venv/bin/python scripts/analyze_results.py \
        --results-dir temp_work/e6-synth-input \
        --baseline no_distill::PA --include-smoke \
        --out-dir results/e6-smoke

    .venv/bin/python scripts/analyze_results.py \
        --results-dir results --baseline none --out-dir results/e6-analysis
    # final val-test (separate from val-dev; only after decisions are locked):
    .venv/bin/python scripts/analyze_results.py \
        --results-dir results/e5 --final-mode separate --protocol PA --baseline none-valtest::PA \
        --out-dir results/e6-analysis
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

from adtl.analysis import aggregate as A  # noqa: E402
from adtl.analysis import stats as S  # noqa: E402


def _parse_rename(items: list[str] | None) -> dict[str, str] | None:
    if not items:
        return None
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise S.AnalysisError(f"--rename expects OLD=NEW, got {item!r}")
        old, new = item.split("=", 1)
        old, new = old.strip(), new.strip()
        if not old or not new:
            raise S.AnalysisError(f"--rename expects non-empty OLD and NEW, got {item!r}")
        out[old] = new
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="E6 aggregate E3/E4/E5 results (paired tests, Holm, Pareto).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--results-dir",
        action="append",
        default=None,
        help="Root directory (or metrics.json file) to scan; repeatable. Default: results",
    )
    p.add_argument(
        "--include",
        action="append",
        default=None,
        help="Glob pattern(s) for files to include (match relative path or basename). Default: metrics.json",
    )
    p.add_argument("--exclude", action="append", default=None, help="Glob pattern(s) to exclude")
    p.add_argument("--baseline", default=None, help="Baseline method key (e.g. no_distill::PA, none, random)")
    p.add_argument("--metric", default=None, help="Override the primary metric key (e.g. secondary)")
    p.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for bootstrap / Monte-Carlo permutation")
    p.add_argument("--n-bootstrap", type=int, default=10_000, help="Bootstrap resamples")
    p.add_argument("--n-permutations", type=int, default=10_000, help="Monte-Carlo permutation flips")
    p.add_argument("--include-smoke", action="store_true", help="Include smoke=True records (flagged)")
    p.add_argument(
        "--final-mode",
        choices=("exclude", "separate", "only"),
        default="exclude",
        help="How to handle final val-test records: exclude (default) | separate (dev summary + summary-final.*) | only",
    )
    p.add_argument(
        "--allow-final-test",
        action="store_true",
        help="Deprecated alias for --final-mode separate (never mixes final into dev)",
    )
    p.add_argument("--include-oracle", action="store_true", help="Include oracle diagnostics (never model results)")
    p.add_argument(
        "--include-experiments",
        default="E3,E4,E5",
        help="Comma-separated experiments to include (E3,E4,E5)",
    )
    p.add_argument(
        "--rename",
        action="append",
        default=None,
        help="Rename a method key: OLD=NEW (repeatable)",
    )
    p.add_argument(
        "--protocol",
        choices=("all", "PA", "PB"),
        default="all",
        help="Only include E5 records with this protocol (PA=per-expert, PB=cluster); E3/E4 have no protocol",
    )
    p.add_argument(
        "--on-missing",
        choices=("drop", "error"),
        default="drop",
        help="Per-question id alignment policy (drop records dropped counts; error fails)",
    )
    p.add_argument("--out-dir", default=str(ROOT / "results" / "e6-smoke"), help="Output directory")
    p.add_argument("--quiet", action="store_true", help="Only print the output paths")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_dirs = args.results_dir or [str(ROOT / "results")]
    include = args.include or ["metrics.json"]
    exclude = args.exclude or []
    experiments = [e.strip() for e in args.include_experiments.split(",") if e.strip()]
    try:
        rename = _parse_rename(args.rename)
        summary = A.aggregate_results(
            results_dirs,
            include=include,
            exclude=exclude,
            baseline=args.baseline,
            primary_metric=args.metric,
            alpha=args.alpha,
            seed=args.seed,
            n_bootstrap=args.n_bootstrap,
            n_permutations=args.n_permutations,
            include_smoke=args.include_smoke,
            final_mode=(
                "separate"
                if args.allow_final_test and args.final_mode == "exclude"
                else args.final_mode
            ),
            include_oracle=args.include_oracle,
            include_experiments=experiments,
            rename=rename,
            on_missing=args.on_missing,
            protocols=None if args.protocol == "all" else [args.protocol],
        )
        paths = A.write_summary(summary, args.out_dir)
    except S.AnalysisError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    n_tests = len(summary.get("paired_tests", []))
    n_ok = sum(1 for t in summary.get("paired_tests", []) if t.get("status") == "ok")
    if not args.quiet:
        print("E6 analyze_results")
        print(f"  results dirs : {', '.join(str(x) for x in results_dirs)}")
        print(f"  metrics files: {summary['inputs']['n_metrics_files_discovered']} discovered, "
              f"{summary['inputs']['n_records_kept']} records kept, {summary['inputs']['n_methods']} methods")
        print(f"  baseline     : {summary['baseline']}  (scope={summary.get('analysis_scope')}, final_mode={summary.get('final_mode')})")
        print(f"  comparisons  : {n_tests} total, {n_ok} paired/ok")
        if summary.get("final"):
            ftests = summary["final"].get("paired_tests", [])
            print(f"  final val-test: separate analysis with {len(summary['final'].get('methods', {}))} methods, "
                  f"{sum(1 for t in ftests if t.get('status') == 'ok')} paired/ok comparisons (summary-final.*)")
        elif args.final_mode == "separate" or args.allow_final_test:
            print("  final val-test: none found (no summary-final.* written)")
        for d in summary.get("disclaimers", []):
            print(f"  DISCLAIMER   : {d}")
        for w in summary.get("warnings", []):
            print(f"  WARNING      : {w}")
    for k in (
        "summary_json", "summary_md", "summary_csv", "paired_tests_csv", "groups_csv",
        "summary_final_json", "summary_final_md", "summary_final_csv", "paired_tests_final_csv",
        "groups_final_csv",
    ):
        if k in paths:
            print(f"  {k}: {paths[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
