"""Aggregate E3/E4/E5 synthetic results for E6 (fast, CPU only)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from adtl.analysis import aggregate as A
from adtl.analysis import stats as S

NQ = 10


def _write_json(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def make_e5_suite(
    root: Path,
    method: str,
    *,
    adaptive_thresholds: list[int] | None = None,
    pb_thresholds: list[int] | None = None,
    seeds: list[int] | None = None,
    smoke: bool = True,
    synthetic: bool = True,
    final: bool = False,
    oracle: bool = False,
    partition: str = "val-dev",
) -> dict:
    """Write an E5 pa_pb_suite run tree; return expected per-seed accuracies."""
    seeds = seeds or [0, 1, 2]
    adaptive_thresholds = adaptive_thresholds or [7, 8, 7]
    pb_thresholds = pb_thresholds or [8, 9, 8]
    expected = {"PA": [], "PB": []}
    for i, s in enumerate(seeds):
        pa_thr = adaptive_thresholds[i]
        pb_thr = pb_thresholds[i]
        pa_acc = pa_thr / NQ
        pb_acc = pb_thr / NQ
        expected["PA"].append(pa_acc)
        expected["PB"].append(pb_acc)
        rows: list[dict] = []
        for qi in range(NQ):
            pa_ok = qi < pa_thr
            pb_ok = qi < pb_thr
            rows.append(
                {
                    "id": f"q{qi}",
                    "mode": "PA",
                    "provider": "per-expert-composite",
                    "correct": bool(pa_ok),
                    "pa_score": float(pa_ok),
                    "execution_failed": False,
                    "answer_type": "color",
                    "R_used": ["color"],
                    "R_source": "oracle",
                    "partition": partition,
                    "final": final,
                    "smoke": smoke,
                }
            )
            rows.append(
                {
                    "id": f"q{qi}",
                    "mode": "PB",
                    "provider": "cluster",
                    "correct": bool(pb_ok),
                    "execution_failed": False,
                    "answer_type": "color",
                    "R_used": ["color"],
                    "R_source": "oracle",
                    "partition": partition,
                    "final": final,
                    "smoke": smoke,
                }
            )
        out_dir = root / method / f"seed-{s}"
        metrics = {
            "schema_version": 1,
            "experiment": "E5",
            "evaluation_mode": "pa_pb_suite",
            "result_kind": "oracle_upper_bound_diagnostic" if oracle else "model_result",
            "oracle_diagnostic": bool(oracle),
            "synthetic": bool(synthetic),
            "smoke": bool(smoke),
            "final": bool(final),
            "partition": partition,
            "method": method,
            "seed": s,
            "r_source": "oracle",
            "n_total": NQ,
            "per_expert_composite": {
                "score": pa_acc,
                "n": NQ,
                "n_no_R": 0,
                "by_R": {
                    "color": {"n": NQ // 2, "exact_match": pa_acc},
                    "color+shape": {"n": NQ // 2, "exact_match": pa_acc},
                },
                "by_answer_type": {"color": {"n": NQ, "exact_match": pa_acc}},
            },
            "per_expert_composite_score": pa_acc,
            "cluster": {
                "n": NQ,
                "exact_match": pb_acc,
                "by_R": {
                    "color": {"n": NQ // 2, "exact_match": pb_acc},
                    "color+shape": {"n": NQ // 2, "exact_match": pb_acc},
                },
                "by_answer_type": {"color": {"n": NQ, "exact_match": pb_acc}},
            },
            "cluster_accuracy": pb_acc,
        }
        _write_json(out_dir / "metrics.json", metrics)
        _write_jsonl(out_dir / "per_question.jsonl", rows)
    return expected


def make_e3(
    root: Path,
    method: str,
    values: list[float],
    *,
    budget: float = 4,
    rounds: float = 4,
    distinct_edges: float = 3,
    executed_edges: float = 4,
    elapsed: list[float] | None = None,
    smoke: bool = True,
    synthetic: bool = True,
    seeds: list[int] | None = None,
    extra_metrics: dict | None = None,
) -> None:
    seeds = seeds or list(range(len(values)))
    elapsed = elapsed or [100.0 + 5.0 * i for i in range(len(values))]
    for i, (s, v) in enumerate(zip(seeds, values)):
        metrics = {
            "mean_accuracy": v,
            "capability_accuracy": {"color": v, "shape": v, "spatial": v * 0.9, "count": v * 0.9},
            "coverage": {"color": 1.0},
        }
        if extra_metrics:
            metrics.update(extra_metrics)
        _write_json(
            root / method / f"seed-{s}" / "metrics.json",
            {
                "experiment": "E3",
                "method": method,
                "seed": s,
                "budget": budget,
                "rounds": rounds,
                "nodes": ["A-color-small", "B-shape-small", "C-spatial-small", "D-count-small"],
                "edges": {"distinct_edges": distinct_edges, "executed_edges": executed_edges},
                "cost": {"elapsed_seconds": elapsed[i], "gpu_seconds": None},
                "metrics": metrics,
                "mock": True,
                "mock_backbone": True,
                "smoke": smoke,
                "synthetic": synthetic,
                "partition": "val-dev",
            },
        )


def make_e4(
    root: Path,
    method: str,
    values: list[float],
    *,
    secondary: list[float] | None = None,
    seeds: list[int] | None = None,
    smoke: bool = True,
    synthetic: bool = True,
    include_primary: bool = True,
) -> None:
    seeds = seeds or list(range(len(values)))
    secondary = secondary or [v + 0.05 for v in values]
    for s, v, v2 in zip(seeds, values, secondary):
        metrics = {"mean_accuracy": v, "per_capability": {"color": v, "shape": v}}
        if include_primary:
            metrics["primary"] = v
        if secondary is not None:
            metrics["secondary"] = v2
        _write_json(
            root / method / f"seed-{s}" / "metrics.json",
            {
                "experiment": "E4",
                "method": method,
                "seed": s,
                "budget": 4,
                "rounds": 4,
                "edges": {"distinct_edges": 3, "executed_edges": 8},
                "cost": {"elapsed_seconds": 200.0 + s},
                "metrics": metrics,
                "mock": True,
                "mock_backbone": True,
                "smoke": smoke,
                "synthetic": synthetic,
                "partition": "val-dev",
            },
        )


def make_e5_single(
    root: Path,
    method: str,
    thresholds: list[int],
    *,
    seeds: list[int] | None = None,
    smoke: bool = True,
    synthetic: bool = True,
) -> None:
    seeds = seeds or list(range(len(thresholds)))
    for i, s in enumerate(seeds):
        thr = thresholds[i]
        acc = thr / NQ
        rows = [
            {
                "id": f"q{qi}",
                "correct": bool(qi < thr),
                "execution_failed": False,
                "provider": method,
                "answer_type": "color",
                "partition": "val-dev",
            }
            for qi in range(NQ)
        ]
        out_dir = root / method / f"seed-{s}"
        _write_json(
            out_dir / "metrics.json",
            {
                "experiment": "E5",
                "evaluation_mode": "single",
                "method": method,
                "seed": s,
                "provider_name": method,
                "result_kind": "model_result",
                "oracle_diagnostic": False,
                "exact_match": acc,
                "by_R": {"color": {"n": NQ, "exact_match": acc}},
                "by_answer_type": {"color": {"n": NQ, "exact_match": acc}},
                "partition": "val-dev",
                "smoke": smoke,
                "synthetic": synthetic,
            },
        )
        _write_jsonl(out_dir / "per_question.jsonl", rows)


# ---------------------------------------------------------------------------
# E5 P-A/P-B
# ---------------------------------------------------------------------------


def test_e5_pa_pb_aggregate_and_pooled_pairing(tmp_path):
    root = tmp_path / "res"
    exp_ad = make_e5_suite(root, "adaptive", adaptive_thresholds=[7, 8, 7], pb_thresholds=[8, 9, 8])
    exp_base = make_e5_suite(root, "no_distill", adaptive_thresholds=[5, 5, 5], pb_thresholds=[6, 6, 6])
    summary = A.aggregate_results(
        [root], baseline="no_distill::PA", include_smoke=True, n_bootstrap=500, n_permutations=2000, seed=0
    )
    assert set(summary["methods"]) == {
        "adaptive::PA",
        "adaptive::PB",
        "no_distill::PA",
        "no_distill::PB",
    }
    m = summary["methods"]["adaptive::PA"]
    assert m["n_seeds"] == 3
    assert m["mean"] == pytest.approx(sum(exp_ad["PA"]) / 3)
    assert m["std"] == pytest.approx(
        __import__("statistics").stdev(exp_ad["PA"])
    )
    assert m["primary_metric"] == "per_expert_composite_score"
    assert summary["methods"]["no_distill::PA"]["mean"] == pytest.approx(0.5)
    assert summary["synthetic"] is True and summary["has_smoke"] is True
    assert any("SYNTHETIC" in d for d in summary["disclaimers"])

    # Paired test adaptive::PA vs no_distill::PA using pooled per-question PA rows.
    t = next(x for x in summary["paired_tests"] if x["method"] == "adaptive::PA")
    assert t["status"] == "ok"
    assert t["source"] == "per_question_pooled"
    assert t["n"] == 30 and t["n_seeds"] == 3
    # Per-seed diffs: [0.2, 0.3, 0.2] -> pooled mean diff 7/30.
    assert t["mean_diff"] == pytest.approx(7 / 30)
    # 7 positive, 23 zero differences -> exact two-sided sign-flip p = 2/2^7.
    assert t["permutation"]["exact"] is True
    assert t["permutation"]["n_nonzero"] == 7
    assert t["permutation"]["p_value"] == pytest.approx(2 / 128)
    assert t["bootstrap"]["ci_low"] <= t["mean_diff"] <= t["bootstrap"]["ci_high"]
    assert t["effect_size"]["cohens_dz"] > 0
    assert len(t["per_seed"]) == 3
    assert m["mean_std"].endswith("± 0.0577") or "±" in m["mean_std"]

    # Groups from by_R / by_answer_type
    grp = summary["methods"]["adaptive::PA"]["groups"]["by_R"]
    assert "color" in grp and "color+shape" in grp
    assert grp["color"]["mean"] == pytest.approx(m["mean"])

    # PB comparison with PB baseline
    summary_pb = A.aggregate_results(
        [root], baseline="no_distill::PB", include_smoke=True, n_bootstrap=300, n_permutations=1000, seed=0
    )
    tpb = next(x for x in summary_pb["paired_tests"] if x["method"] == "adaptive::PB")
    assert tpb["status"] == "ok" and tpb["source"] == "per_question_pooled"
    assert summary_pb["methods"]["adaptive::PB"]["mean"] == pytest.approx(
        sum(exp_ad["PB"]) / 3
    )
    # Holm families have one entry per ok comparison
    assert summary_pb["holm"]["permutation"]["n"] == 3
    for tt in summary_pb["paired_tests"]:
        if tt["status"] == "ok":
            assert tt["p_perm_holm"] is not None and 0.0 <= tt["p_perm_holm"] <= 1.0


def test_exclusions_oracle_final_smoke(tmp_path):
    root = tmp_path / "res"
    make_e5_suite(root, "adaptive", smoke=True)
    make_e5_suite(root, "oracle", smoke=True, oracle=True)
    make_e5_suite(root, "finalonly", seeds=[0], smoke=False, final=True, partition="val-test", adaptive_thresholds=[9])
    # Default: smoke + oracle + final all excluded -> no usable results.
    with pytest.raises(S.AnalysisError, match="no usable"):
        A.aggregate_results([root], baseline="adaptive::PA")
    # Include smoke: only 'adaptive' remains; oracle and val-test stay excluded.
    s1 = A.aggregate_results([root], baseline="adaptive::PA", include_smoke=True)
    assert set(s1["methods"]) == {"adaptive::PA", "adaptive::PB"}
    reasons = {e["reason"] for e in s1["inputs"]["excluded_or_ignored"]}
    assert "oracle_diagnostic_excluded" in reasons
    assert "val_test_or_final_excluded" in reasons
    assert not any(k.startswith("oracle") for k in s1["methods"])
    # include oracle explicitly (flagged as diagnostic)
    s2 = A.aggregate_results([root], baseline="adaptive::PA", include_smoke=True, include_oracle=True)
    assert "oracle::PA" in s2["methods"] and s2["has_oracle"] is True
    assert any("ORACLE" in d for d in s2["disclaimers"])
    # final val-test: default excluded; separate analysis never mixes with dev
    s3 = A.aggregate_results([root], baseline="adaptive::PA", include_smoke=True, final_mode="separate")
    assert set(s3["methods"]) == {"adaptive::PA", "adaptive::PB"}  # dev only
    assert s3["final"] is not None
    assert "finalonly::PA" in s3["final"]["methods"]
    assert "adaptive::PA" not in s3["final"]["methods"]
    assert any("FINAL val-test" in d for d in s3["final"]["disclaimers"])
    # backwards-compatible alias -> separate (still never mixed)
    s3b = A.aggregate_results([root], baseline="adaptive::PA", include_smoke=True, allow_final_test=True)
    assert set(s3b["methods"]) == {"adaptive::PA", "adaptive::PB"} and s3b["final"] is not None
    # final-mode=only analyses the final records as top-level
    s3c = A.aggregate_results([root], baseline="finalonly::PA", include_smoke=True, final_mode="only")
    assert set(s3c["methods"]) == {"finalonly::PA", "finalonly::PB"}
    assert s3c["analysis_scope"] == "final_val_test" and s3c["final"] is None
    assert any(e["reason"] == "dev_excluded_final_only" for e in s3c["inputs"]["excluded_or_ignored"])


def test_on_missing_drop_counts_and_error(tmp_path):
    root = tmp_path / "res"
    make_e5_suite(root, "adaptive", seeds=[0], adaptive_thresholds=[7], pb_thresholds=[8])
    make_e5_suite(root, "no_distill", seeds=[0], adaptive_thresholds=[5], pb_thresholds=[6])
    # Add an extra question only to adaptive's PA rows.
    p = root / "adaptive" / "seed-0" / "per_question.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    rows.append({"id": "q_extra", "mode": "PA", "provider": "per-expert-composite", "correct": True, "pa_score": 1.0})
    _write_jsonl(p, rows)
    s_drop = A.aggregate_results(
        [root], baseline="no_distill::PA", include_smoke=True, on_missing="drop", n_bootstrap=200, n_permutations=200
    )
    t = next(x for x in s_drop["paired_tests"] if x["method"] == "adaptive::PA")
    assert t["status"] == "ok"
    assert t["n"] == NQ  # intersection only
    assert t["n_dropped_a"] == 1 and t["n_dropped_b"] == 0
    # Strict mode: alignment error -> not_paired entry with reason (does not crash)
    s_err = A.aggregate_results(
        [root], baseline="no_distill::PA", include_smoke=True, on_missing="error", n_bootstrap=200, n_permutations=200
    )
    t2 = next(x for x in s_err["paired_tests"] if x["method"] == "adaptive::PA")
    assert t2["status"] == "not_paired"
    assert "only in a" in t2.get("reason", "")


def test_single_provider_e5_pairing(tmp_path):
    root = tmp_path / "res"
    make_e5_single(root, "expA", [7, 8, 7])
    make_e5_single(root, "expB", [5, 5, 5])
    s = A.aggregate_results(
        [root], baseline="expB", include_smoke=True, n_bootstrap=300, n_permutations=1000
    )
    assert set(s["methods"]) == {"expA", "expB"}
    assert s["methods"]["expA"]["primary_metric"] == "exact_match"
    t = next(x for x in s["paired_tests"] if x["method"] == "expA")
    assert t["status"] == "ok" and t["source"] == "per_question_pooled"
    assert t["mean_diff"] == pytest.approx(7 / 30)
    assert s["methods"]["expA"]["groups"]["by_R"]["color"]["mean"] == pytest.approx(0.7333333333)


# ---------------------------------------------------------------------------
# E3 / E4 per-seed metrics
# ---------------------------------------------------------------------------


def test_e3_per_seed_pairing_pareto_and_capability_groups(tmp_path):
    root = tmp_path / "res"
    make_e3(root, "none", [0.5, 0.5, 0.5], elapsed=[100, 100, 100], distinct_edges=0, executed_edges=0)
    make_e3(root, "path", [0.60, 0.62, 0.61], elapsed=[110, 110, 110], distinct_edges=3, executed_edges=4)
    make_e3(root, "random", [0.55, 0.54, 0.56], elapsed=[105, 105, 105], distinct_edges=3, executed_edges=4)
    s = A.aggregate_results(
        [root], baseline="none", include_smoke=True, n_bootstrap=500, n_permutations=1000
    )
    assert set(s["methods"]) == {"none", "path", "random"}
    assert s["methods"]["path"]["mean"] == pytest.approx(0.61)
    assert s["methods"]["path"]["budget"] == 4.0
    assert s["methods"]["path"]["distinct_edges"] == 3.0
    t = next(x for x in s["paired_tests"] if x["method"] == "path")
    assert t["status"] == "ok" and t["source"] == "per_seed_metric"
    assert t["n"] == 3 and t["n_seeds"] == 3
    assert t["mean_diff"] == pytest.approx(0.11)
    # all 3 diffs positive -> exact two-sided sign-flip p = 2/2^3 = 0.25
    assert t["permutation"]["exact"] is True
    assert t["permutation"]["p_value"] == pytest.approx(0.25)
    assert any("low power" in n for n in t["notes"])
    # capability groups from metrics.capability_accuracy
    cg = s["methods"]["path"]["groups"]["capability"]
    assert cg["color"]["mean"] == pytest.approx(0.61)
    assert cg["spatial"]["mean"] == pytest.approx(0.61 * 0.9)
    # Pareto fronts exist for budget / distinct_edges / elapsed_seconds
    assert "elapsed_seconds" in s["pareto"]
    el = s["pareto"]["elapsed_seconds"]
    assert set(el["nondominated"]) == {"none", "path", "random"}
    assert "budget" in s["pareto"]
    # budget is equal (4) for all -> only the best-accuracy point is nondominated
    assert s["pareto"]["budget"]["nondominated"] == ["path"]
    # Holm family: two ok comparisons
    assert s["holm"]["permutation"]["n"] == 2
    assert all(tt["p_perm_holm"] is not None for tt in s["paired_tests"] if tt["status"] == "ok")


def test_e4_primary_override_and_missing_metric(tmp_path):
    root = tmp_path / "res"
    make_e4(root, "greedy", [0.50, 0.52], secondary=[0.60, 0.62])
    make_e4(root, "reinforce", [0.58, 0.60], secondary=[0.70, 0.72])
    make_e4(root, "broken", [0.0, 0.0], include_primary=False)
    # remove explicit secondary to test missing metric on 'broken' too: primary fetch checks mean_accuracy first
    # 'broken' still has mean_accuracy, so make an explicit missing-primary record without mean_accuracy.
    _write_json(
        root / "broken2" / "seed-0" / "metrics.json",
        {"experiment": "E4", "method": "broken2", "seed": 0, "metrics": {"foo": 0.1}, "smoke": True, "synthetic": True},
    )
    s = A.aggregate_results(
        [root], baseline="greedy", include_smoke=True, n_bootstrap=300, n_permutations=500
    )
    assert "broken" in s["methods"]
    assert any(e["reason"] == "primary_metric_missing" for e in s["inputs"]["excluded_or_ignored"])
    t = next(x for x in s["paired_tests"] if x["method"] == "reinforce")
    assert t["status"] == "ok" and t["source"] == "per_seed_metric"
    assert t["mean_diff"] == pytest.approx(0.08)

    s2 = A.aggregate_results(
        [root],
        baseline="greedy",
        primary_metric="secondary",
        include_smoke=True,
        n_bootstrap=300,
        n_permutations=500,
    )
    assert s2["methods"]["greedy"]["mean"] == pytest.approx(0.61)
    t2 = next(x for x in s2["paired_tests"] if x["method"] == "reinforce")
    assert t2["mean_diff"] == pytest.approx(0.10)


def test_default_baseline_rename_and_not_paired(tmp_path):
    root = tmp_path / "res"
    make_e3(root, "no_distill", [0.50, 0.50, 0.50])
    make_e3(root, "path", [0.60, 0.62, 0.61])
    # baseline omitted -> name heuristic picks no_distill
    s = A.aggregate_results(
        [root], include_smoke=True, rename={"path": "ours"}, n_bootstrap=200, n_permutations=500
    )
    assert s["baseline"] == "no_distill"
    assert "ours" in s["methods"] and "path" not in s["methods"]
    assert any("renamed from path" in w for w in s["methods"]["ours"]["warnings"])
    assert any("baseline not given" in w for w in s["warnings"])

    # No seed fields anywhere -> no per-seed pairing
    root2 = tmp_path / "res2"
    for m, v in (("no_distill", 0.5), ("path", 0.6)):
        _write_json(
            root2 / "e3-no-seed" / m / "metrics.json",
            {
                "experiment": "E3",
                "method": m,
                "edges": {"distinct_edges": 3, "executed_edges": 4},
                "cost": {"elapsed_seconds": 100},
                "metrics": {"mean_accuracy": v},
                "smoke": True,
                "synthetic": True,
                "partition": "val-dev",
            },
        )
    s2 = A.aggregate_results([root2], baseline="no_distill", include_smoke=True)
    t = next(x for x in s2["paired_tests"] if x["method"] == "path")
    assert t["status"] == "not_paired"
    # methods still carry a descriptive mean (single record per method)
    assert s2["methods"]["path"]["n"] == 1 and s2["methods"]["path"]["std"] is None


def test_per_question_loader_modes_and_pa_score(tmp_path):
    p = tmp_path / "per_question.jsonl"
    rows = [
        {"id": "q1", "mode": "PA", "provider": "per-expert-composite", "correct": True, "pa_score": 0.75},
        {"id": "q2", "mode": "PA", "provider": "per-expert-composite", "correct": False, "pa_score": 0.25},
        {"id": "q1", "mode": "PB", "provider": "cluster", "correct": True},
        {"id": "q2", "mode": "PB", "provider": "cluster", "correct": False},
        {"id": "q1", "mode": "expert", "provider": "A", "correct": True},
    ]
    _write_jsonl(p, rows)
    pa, pa_info = A.load_per_question_values(p, mode="PA")
    assert pa == {"q1": 0.75, "q2": 0.25}
    assert pa_info["value_key"] == "pa_score"
    pb, pb_info = A.load_per_question_values(p, mode="PB")
    assert pb == {"q1": 1.0, "q2": 0.0}
    assert pb_info["value_key"] == "correct"
    single, info = A.load_per_question_values(p, mode=None)
    assert single == {"q1": 1.0}  # rows not PA/PB
    # duplicates after filtering raise
    p2 = tmp_path / "dup.jsonl"
    _write_jsonl(p2, [{"id": "q1", "correct": True}, {"id": "q1", "correct": False}])
    with pytest.raises(S.AnalysisError, match="duplicate ids"):
        A.load_per_question_values(p2)


def test_write_summary_outputs(tmp_path):
    root = tmp_path / "res"
    make_e5_suite(root, "adaptive")
    make_e5_suite(root, "no_distill", adaptive_thresholds=[5, 5, 5], pb_thresholds=[6, 6, 6])
    s = A.aggregate_results(
        [root], baseline="no_distill::PA", include_smoke=True, n_bootstrap=200, n_permutations=500
    )
    out = tmp_path / "out"
    paths = A.write_summary(s, out)
    for name in ("summary_json", "summary_md", "summary_csv", "paired_tests_csv", "groups_csv"):
        assert name in paths and Path(paths[name]).is_file()
    data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 1 and data["baseline"] == "no_distill::PA"
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "SYNTHETIC INPUTS" in md
    assert "Paired tests vs baseline" in md
    csv_lines = (out / "summary.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_lines) == 1 + 4  # header + adaptive::PA/PB + no_distill::PA/PB
    test_csv = (out / "paired_tests.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(test_csv) >= 2
    groups_csv = (out / "groups.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(groups_csv) >= 2

    # final val-test separation: separate files, dev summary untouched
    root3 = tmp_path / "res3"
    make_e5_suite(root3, "adaptive", seeds=[0])
    make_e5_suite(root3, "no_distill", seeds=[0], adaptive_thresholds=[5], pb_thresholds=[6])
    make_e5_suite(root3, "finalmain", seeds=[0], smoke=False, final=True, partition="val-test", adaptive_thresholds=[9], pb_thresholds=[9])
    make_e5_suite(root3, "finalnone", seeds=[0], smoke=False, final=True, partition="val-test", adaptive_thresholds=[4], pb_thresholds=[4])
    sf = A.aggregate_results(
        [root3], baseline="no_distill::PA", include_smoke=True, final_mode="separate",
        n_bootstrap=100, n_permutations=100,
    )
    out2 = tmp_path / "out2"
    paths2 = A.write_summary(sf, out2)
    assert "summary_final_json" in paths2 and "summary_final_md" in paths2
    assert (out2 / "summary-final.md").read_text(encoding="utf-8").count("FINAL val-test") >= 1
    dev_txt = (out2 / "summary.md").read_text(encoding="utf-8")
    assert "finalmain" not in dev_txt
    fin = json.loads((out2 / "summary-final.json").read_text(encoding="utf-8"))
    assert set(fin["methods"]) == {"finalmain::PA", "finalmain::PB", "finalnone::PA", "finalnone::PB"}
    assert fin["baseline"] == "no_distill::PA" or fin["baseline"] in fin["methods"]


def test_e3_variant_normalisation_and_protocol_filter(tmp_path):
    """Actual E3/E4 default variants (``<method>;...`` / ``<method>@<env>``) must not
    create spurious method keys; custom ablation variants must stay distinct."""
    root = tmp_path / "res"
    for seed in (0, 1):
        for method, v in (("none", 0.5), ("path", 0.6)):
            variant = (
                f"{method};connectivity=required;reuse=allow;scope=head;"
                "support_k=4;kd_weight=1.0;support_weight=0.0"
            )
            _write_json(
                root / "E3" / method / f"seed-{seed}" / "metrics.json",
                {
                    "experiment": "E3", "method": method, "variant": variant, "seed": seed,
                    "budget": 4, "rounds": 4, "edges": {"distinct_edges": 3, "executed_edges": 4},
                    "cost": {"elapsed_seconds": 10.0}, "metrics": {"mean_accuracy": v},
                    "smoke": True, "synthetic": True, "partition": "val-dev",
                },
            )
    # custom ablation variant must be kept
    _write_json(
        root / "E3" / "ablate" / "seed-0" / "metrics.json",
        {
            "experiment": "E3", "method": "path", "variant": "path-connectivity-none", "seed": 0,
            "budget": 4, "rounds": 4, "metrics": {"mean_accuracy": 0.55},
            "smoke": True, "synthetic": True, "partition": "val-dev",
        },
    )
    s = A.aggregate_results([root], baseline="none", include_smoke=True, n_bootstrap=100, n_permutations=100)
    assert set(s["methods"]) == {"none", "path", "path::path-connectivity-none"}

    root2 = tmp_path / "res2"
    make_e5_suite(root2, "adaptive")
    make_e5_suite(root2, "no_distill", adaptive_thresholds=[5, 5, 5], pb_thresholds=[6, 6, 6])
    s_pa = A.aggregate_results(
        [root2], baseline="no_distill::PA", include_smoke=True, protocols=["PA"], n_bootstrap=100, n_permutations=100
    )
    assert set(s_pa["methods"]) == {"adaptive::PA", "no_distill::PA"}
    assert any(e["reason"].startswith("protocol_filtered") for e in s_pa["inputs"]["excluded_or_ignored"])
