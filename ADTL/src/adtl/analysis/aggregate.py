"""Aggregate E3/E4/E5 result files into an E6 summary.

The E6 analyzer deliberately does not fit models or "improve" numbers: it reads
``metrics.json`` files (and optional per-question JSONL files), normalises them
into a common schema, computes seed-level mean±std and paired comparisons, and
writes machine-readable + human-readable artifacts.

Expected result schemas (finalised with Lead / E3 / E4 / E5 owners)::

    E3/E4 metrics.json (top level)
      experiment: "E3" | "E4"
      method: "path" | "star" | ... | "random" | "greedy" | "search" | "exhaustive" |
              "bc" | "mlp" | "gnn_greedy" | "reinforce" | "ppo"
      variant, seed, budget (B), rounds (T), nodes, required_capabilities,
      mock_backbone, mock, partition, final, smoke, synthetic,
      edges {distinct_edges, executed_edges}, cost {elapsed_seconds, gpu_seconds?},
      metrics {...}   # E3: capability_accuracy, mean_accuracy, ...; E4: primary, ...
      by_R / by_answer_type (optional)

    E5 metrics.json
      evaluation_mode: "pa_pb_suite" with per_expert_composite(_score) + cluster
        -> two records: "<method>::PA" and "<method>::PB"
      or single-provider: provider_name/provider/kind, exact_match, by_R,
      by_answer_type, partition, final, smoke, oracle_diagnostic, result_kind,
      per_question*.jsonl in the same directory.
      P-A per-question rows: mode="PA" (or provider="per-expert-composite") with
      ``pa_score`` (preferred) or ``correct``; P-B rows: mode="PB" or
      provider="cluster"; single-provider rows carry ``correct``.

Rules
-----
* Oracle diagnostics (``oracle_diagnostic``/``result_kind`` containing oracle)
  are excluded from the model table unless ``include_oracle=True``.
* ``final`` / val-test records are excluded by default; ``final_mode="separate"``
  analyses them independently under ``summary["final"]`` / ``summary-final.*``;
  ``final_mode="only"`` analyses only final records.  Dev and final are never
  mixed (development tuning must not read val-test).
* ``smoke=True`` records are excluded unless ``include_smoke=True``.  Synthetic
  records are always flagged in the output (``synthetic=true``).
* Pairing: prefer per-question files from matching seeds (pooled across seeds
  with an explicit note); otherwise pair per-seed primary metrics when seeds
  align.  If neither is possible, the comparison is reported as not paired.
* Missing ids in per-question files follow ``on_missing`` (default ``"drop"``,
  with dropped counts recorded); statistics functions default to ``"error"``.
"""

from __future__ import annotations

import csv
import fnmatch
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import stats as S

__all__ = [
    "aggregate_results",
    "discover_metrics",
    "extract_records",
    "write_summary",
    "summary_to_markdown",
    "summary_to_csv_rows",
    "summary_to_test_rows",
]

METRIC_PATH_CANDIDATES = (
    "per_expert_composite_score",
    "primary",
    "mean_accuracy",
    "cluster_accuracy",
    "exact_match",
    "accuracy_on_executed",
    "accuracy",
)

COST_AXES = ("budget", "distinct_edges", "executed_edges", "elapsed_seconds", "gpu_seconds")


# ---------------------------------------------------------------------------
# Discovery / loading
# ---------------------------------------------------------------------------


def discover_metrics(
    roots: Sequence[str | Path],
    *,
    include: Sequence[str] = ("metrics.json",),
    exclude: Sequence[str] = (),
) -> list[Path]:
    """Find metrics.json files under ``roots`` (recursive), honouring globs.

    ``include``/``exclude`` fnmatch patterns are matched against the
    POSIX-style path relative to each root (and against the basename).
    """
    out: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        rp = Path(root)
        if not rp.exists():
            continue
        if rp.is_file():
            cands = [rp]
        else:
            cands = sorted(rp.glob("**/metrics.json"))
        for p in cands:
            if not p.is_file():
                continue
            if p in seen:
                continue
            try:
                rel = p.relative_to(rp).as_posix()
            except ValueError:
                rel = p.as_posix()
            if not any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(p.name, pat) for pat in include):
                continue
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(p.name, pat) for pat in exclude):
                continue
            seen.add(p)
            out.append(p)
    return out


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as fh:
            obj = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def _num(mapping: Mapping[str, Any] | None, *keys: str) -> float | None:
    if not mapping:
        return None
    for k in keys:
        if k in mapping:
            v = _as_float(mapping[k])
            if v is not None:
                return v
    return None


def _seed_from_name(name: str) -> int | None:
    m = re.search(r"(?:^|[^a-zA-Z])seed[-_]?(\d+)|(?:^|[^a-zA-Z])s(\d+)(?:$|[^0-9])", name)
    if not m:
        return None
    g = m.group(1) or m.group(2)
    return int(g) if g is not None else None


def _record_seed(data: Mapping[str, Any], path: Path) -> tuple[int | None, str]:
    for k in ("seed", "run_seed", "random_seed"):
        if k in data and data[k] is not None:
            try:
                return int(data[k]), f"field:{k}"
            except (TypeError, ValueError):
                pass
    cfg = data.get("config")
    if isinstance(cfg, Mapping) and cfg.get("seed") is not None:
        try:
            return int(cfg["seed"]), "field:config.seed"
        except (TypeError, ValueError):
            pass
    s = _seed_from_name(path.parent.name)
    if s is not None:
        return s, "dir"
    s = _seed_from_name(path.as_posix())
    if s is not None:
        return s, "path"
    return None, "missing"


def _is_val_test(data: Mapping[str, Any], path: Path) -> bool:
    if bool(data.get("final", False)):
        return True
    for k in ("partition", "split"):
        v = data.get(k)
        if isinstance(v, str):
            vs = v.strip().lower()
            if vs in ("val-test", "val_test", "test") or vs.startswith("val-test") or vs.startswith("val_test"):
                return True
    qa = data.get("qa_file") or (data.get("dataset") or {}).get("qa_file") if isinstance(data.get("dataset"), Mapping) else data.get("qa_file")
    if isinstance(qa, str) and ("qa_val_test" in qa or "val_test" in qa or "val-test" in qa):
        return True
    if "val-test" in path.as_posix() or "val_test" in path.as_posix():
        return True
    return False


def _is_oracle(data: Mapping[str, Any]) -> bool:
    if bool(data.get("oracle_diagnostic", False)):
        return True
    for k in ("result_kind", "provider_kind", "provider"):
        v = data.get(k)
        if isinstance(v, str) and "oracle" in v.lower():
            return True
    return False


def _is_smoke(data: Mapping[str, Any], path: Path) -> bool:
    if bool(data.get("smoke", False)):
        return True
    for k in ("partition", "split"):
        v = data.get(k)
        if isinstance(v, str) and "smoke" in v.lower():
            return True
    if "smoke" in path.as_posix().lower():
        return True
    return False


def _is_mock(data: Mapping[str, Any]) -> bool:
    if bool(data.get("mock", False)) or bool(data.get("mock_backbone", False)):
        return True
    cfg = data.get("config")
    if isinstance(cfg, Mapping) and (cfg.get("mock") or cfg.get("mock_backbone")):
        return True
    return False


def _method_and_variant(data: Mapping[str, Any], path: Path) -> tuple[str, str, str]:
    method = None
    src = None
    for k in ("method", "algo", "topology", "variant", "provider_name", "provider", "name"):
        v = data.get(k)
        if isinstance(v, str) and v.strip():
            method = v.strip()
            src = f"field:{k}"
            break
    variant = str(data.get("variant") or "").strip()
    if method is None:
        method = path.parent.name or "unknown"
        src = "dir"
    # If only variant was present as a field, method == variant; avoid "x::x".
    # Default auto variants look like "<method>@<env>" (E4) or "<method>@e3";
    # only keep variants that encode a non-default configuration.
    if variant:
        _vhead = variant.split("@", 1)[0].replace("-", "_")
        if variant == method or variant.startswith(f"{method};") or _vhead == method.replace("-", "_"):
            variant = ""
    if variant:
        key = f"{method}::{variant}"
    else:
        key = method
    return key, method, variant if variant else ""


def _nested_lookup(data: Mapping[str, Any], key: str, *, max_depth: int = 2) -> tuple[Any, str | None]:
    """Look up ``key`` at top level then inside dict values up to ``max_depth``."""
    if key in data:
        return data[key], key
    for k, v in data.items():
        if isinstance(v, Mapping):
            if key in v:
                return v[key], f"{k}.{key}"
            if max_depth >= 2 and k in ("metrics", "cluster", "cost", "edges", "config"):
                for k2, v2 in v.items():
                    if isinstance(v2, Mapping) and key in v2:
                        return v2[key], f"{k}.{k2}.{key}"
    return None, None


def _lookup_primary(
    data: Mapping[str, Any], metric_override: str | None
) -> tuple[str | None, float | None, str | None]:
    keys = (metric_override,) if metric_override else METRIC_PATH_CANDIDATES
    # explicit nested paths for E5 / E3 / E4
    if metric_override:
        v, pos = _nested_lookup(data, metric_override)
        f = _as_float(v)
        if f is not None:
            return metric_override, f, pos
    for key in keys:
        v, pos = _nested_lookup(data, key)
        if isinstance(v, Mapping):
            for sub in ("score", "mean_accuracy", "value", "accuracy"):
                if _as_float(v.get(sub)) is not None:
                    v = v.get(sub)
                    pos = f"{pos}.{sub}" if pos else sub
                    break
            else:
                v = None
        f = _as_float(v)
        if f is not None:
            return key, f, pos
    return None, None, None


def _extract_groups(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("by_R", "by_answer_type"):
        v = data.get(k)
        if isinstance(v, Mapping) and v:
            out[k] = {str(kk): vv for kk, vv in v.items()}
    # capability-level summaries (E3/E4)
    for k in ("capability_accuracy", "per_capability"):
        v, _ = _nested_lookup(data, k)
        if isinstance(v, Mapping) and v:
            out["capability"] = {str(kk): vv for kk, vv in v.items()}
            break
    return out


def _extract_design(data: Mapping[str, Any]) -> dict[str, Any]:
    B = _num(data, "budget", "B")
    T = _num(data, "rounds", "T")
    edges = data.get("edges") if isinstance(data.get("edges"), Mapping) else {}
    distinct = _num(edges, "distinct_edges") or _num(data, "distinct_edges")
    executed = _num(edges, "executed_edges") or _num(data, "executed_edges")
    cost = data.get("cost") if isinstance(data.get("cost"), Mapping) else {}
    elapsed = _num(cost, "elapsed_seconds", "wall_seconds") or _num(data, "elapsed_seconds", "wall_seconds")
    gpu = _num(cost, "gpu_seconds") or _num(data, "gpu_seconds")
    nodes = data.get("nodes")
    if nodes is None:
        cfg = data.get("config")
        if isinstance(cfg, Mapping):
            nodes = cfg.get("nodes")
    return {
        "budget": B,
        "rounds": T,
        "nodes": nodes,
        "distinct_edges": distinct,
        "executed_edges": executed,
        "elapsed_seconds": elapsed,
        "gpu_seconds": gpu,
    }


def _per_question_candidates(directory: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for name in ("per_question.jsonl", "per_question_pa.jsonl", "per_question_pb.jsonl"):
        p = directory / name
        if p.is_file():
            out[name] = p
    for p in sorted(directory.glob("per_question*.jsonl")):
        out.setdefault(p.name, p)
    return out


def _e5_base_name(data: Mapping[str, Any], path: Path) -> tuple[str, str]:
    """Choose a short method label for E5 (the E5 ``method`` field is often a
    long description, e.g. "P-A per-expert composite (primary) + P-B ...").

    Preference: run_label > variant > provider_name (if specific) > short
    method (no spaces, <= 48 chars) > directory name (skipping a ``seed-*`` dir).
    """
    rl = data.get("run_label")
    if isinstance(rl, str) and rl.strip():
        return rl.strip(), "field:run_label"
    va = data.get("variant")
    if isinstance(va, str) and va.strip():
        return va.strip(), "field:variant"
    pn = data.get("provider_name")
    if isinstance(pn, str) and pn.strip() and "+" not in pn and pn.strip() not in ("expert", "cluster", "predictions", "provider"):
        return pn.strip(), "field:provider_name"
    me = data.get("method")
    if isinstance(me, str) and me.strip() and " " not in me.strip() and len(me.strip()) <= 48:
        return me.strip(), "field:method"
    parent = path.parent
    if _seed_from_name(parent.name) is not None and parent.parent.name:
        parent = parent.parent
    return parent.name or "unknown", "dir"


def _normalise_record(
    data: Mapping[str, Any],
    path: Path,
    *,
    metric_override: str | None,
    include_experiments: Sequence[str],
) -> list[dict[str, Any]]:
    """Return zero, one or two normalised records for one metrics.json."""
    warnings: list[str] = []
    experiment = data.get("experiment")
    exp_str = str(experiment) if experiment is not None else ""
    # E5 detection
    is_e5 = (
        exp_str.upper() == "E5"
        or data.get("evaluation_mode") == "pa_pb_suite"
        or "per_expert_composite" in data
        or "per_expert" in data
        or ("by_R" in data and ("exact_match" in data or "cluster_accuracy" in data) and "protocol" in data)
        or (isinstance(data.get("protocol"), str) and "E5" in str(data.get("protocol")))
    )
    if not exp_str:
        if is_e5:
            exp_str = "E5"
        else:
            p = path.as_posix().lower()
            for e in ("E3", "E4", "E5"):
                if f"/{e.lower()}-" in p or f"/{e.lower()}_" in p or f"{e.lower()}-smoke" in p:
                    exp_str = e
                    break
    if not exp_str:
        return [
            {
                "path": path.as_posix(),
                "ignored": True,
                "reason": "unsupported_experiment",
            }
        ]
    if exp_str.upper() not in {e.upper() for e in include_experiments} and exp_str.upper() != "E5":
        return [
            {
                "path": path.as_posix(),
                "ignored": True,
                "reason": f"experiment_not_included:{exp_str}",
            }
        ]
    if exp_str.upper() == "E5" and "E5" not in {e.upper() for e in include_experiments}:
        return [
            {
                "path": path.as_posix(),
                "ignored": True,
                "reason": "experiment_not_included:E5",
            }
        ]
    seed, seed_source = _record_seed(data, path)
    final_flag = _is_val_test(data, path)
    smoke_flag = _is_smoke(data, path)
    oracle_flag = _is_oracle(data)
    mock_flag = _is_mock(data)
    synthetic_flag = bool(data.get("synthetic", False))
    partition = data.get("partition") or data.get("split")
    design = _extract_design(data)
    pq_dir = path.parent
    pq_files = _per_question_candidates(pq_dir)

    def base_flags() -> dict[str, Any]:
        return {
            "path": path.as_posix(),
            "dir": path.parent.as_posix(),
            "partition": partition,
            "final": bool(final_flag),
            "smoke": bool(smoke_flag),
            "synthetic": bool(synthetic_flag),
            "oracle_diagnostic": bool(oracle_flag),
            "mock": bool(mock_flag),
            "seed": seed,
            "seed_source": seed_source,
            "experiment": exp_str.upper(),
            "warnings": list(warnings),
            **design,
        }

    records: list[dict[str, Any]] = []
    if exp_str.upper() == "E5" and data.get("evaluation_mode") == "pa_pb_suite":
        base_method, base_src = _e5_base_name(data, path)
        method = base_method
        variant = ""
        base_key = method
        # E5 real schemas: per_expert_composite may be a float, or absent with
        # score in per_expert_composite_details; per_expert_composite_score is
        # an optional float alias.
        pa_score = _as_float(data.get("per_expert_composite_score"))
        if pa_score is None and "per_expert_composite" in data:
            pa_score = _as_float(data.get("per_expert_composite"))
        pa_details = data.get("per_expert_composite_details")
        if not isinstance(pa_details, Mapping):
            pe = data.get("per_expert_composite")
            pa_details = pe if isinstance(pe, Mapping) else {}
        if pa_score is None:
            pa_score = _as_float(pa_details.get("score"))
        pb = data.get("cluster") if isinstance(data.get("cluster"), Mapping) else {}
        pb_score = _as_float(data.get("cluster_accuracy"))
        if pb_score is None:
            pb_score = _as_float(pb.get("exact_match"))
            if pb_score is None:
                pb_score = _as_float(pb.get("accuracy_on_executed"))
        pa_pq = pq_files.get("per_question_pa.jsonl") or pq_files.get("per_question.jsonl")
        pb_pq = pq_files.get("per_question_pb.jsonl") or pq_files.get("per_question.jsonl")
        common = base_flags()
        r_source = data.get("r_source")
        top_groups = _extract_groups(data)
        for proto, score, sub, pq_path in (
            ("PA", pa_score, pa_details, pa_pq),
            ("PB", pb_score, pb, pb_pq),
        ):
            rec = dict(common)
            g = _extract_groups(sub)
            if proto == "PA" and not (g.get("by_R") or g.get("by_answer_type")):
                # Some E5 runs keep by_R/by_answer_type at the top level (the
                # provider identified by exact_match_provider).
                if data.get("exact_match_provider") in (None, "per-expert-composite"):
                    for gk in ("by_R", "by_answer_type"):
                        if top_groups.get(gk):
                            g[gk] = top_groups[gk]
            rec.update(
                {
                    "method_key": f"{base_key}::{proto}",
                    "method": method,
                    "variant": variant,
                    "protocol": proto,
                    "primary_metric": (
                        "per_expert_composite_score" if proto == "PA" else "cluster_accuracy"
                    ),
                    "primary_value": score,
                    "by_R": g.get("by_R", {}),
                    "by_answer_type": g.get("by_answer_type", {}),
                    "by_capability": g.get("capability", {}),
                    "groups": g,
                    "per_question_file": pq_path.as_posix() if pq_path else None,
                    "per_question_mode": proto,
                    "r_source": r_source,
                    "method_source": base_src,
                }
            )
            if score is None:
                rec["warnings"].append("primary metric missing for this protocol")
            records.append(rec)
        return records

    # E5 single provider or E3/E4
    groups = _extract_groups(data)
    if exp_str.upper() == "E5":
        base_method, base_src = _e5_base_name(data, path)
        method = base_method
        variant = ""
        key = method
        # For single-provider E5 prefer cluster_accuracy when provider is cluster.
        if isinstance(data.get("cluster_accuracy"), (int, float)):
            metric_name, val, _pos = "cluster_accuracy", float(data["cluster_accuracy"]), "cluster_accuracy"
        else:
            metric_name, val, pos = _lookup_primary(data, metric_override)
        # Single-provider filenames: per_question.jsonl (mode absent or one mode)
        pq = pq_files.get("per_question.jsonl") or next(iter(pq_files.values()), None)
        # provider filter for files that mix providers (suite should have been caught above)
        provider_name = data.get("provider_name") or data.get("provider")
        rec = base_flags()
        rec.update(
            {
                "method_key": key,
                "method": method,
                "variant": variant,
                "protocol": "PB" if metric_name == "cluster_accuracy" else "single",
                "primary_metric": metric_name or "missing",
                "primary_value": val,
                "by_R": groups.get("by_R", {}),
                "by_answer_type": groups.get("by_answer_type", {}),
                "by_capability": groups.get("capability", {}),
                "groups": groups,
                "per_question_file": pq.as_posix() if pq else None,
                "per_question_mode": "PB" if metric_name == "cluster_accuracy" else None,
                "provider_filter": provider_name,
                "r_source": data.get("r_source"),
                "method_source": base_src,
            }
        )
        if val is None:
            rec["warnings"].append("primary metric not found")
        return [rec]

    # E3/E4
    key, method, variant = _method_and_variant(data, path)
    metric_name, val, pos = _lookup_primary(data, metric_override)
    rec = base_flags()
    rec.update(
        {
            "method_key": key,
            "method": method,
            "variant": variant,
            "protocol": None,
            "primary_metric": metric_name or "missing",
            "primary_value": val,
            "metric_path": pos,
            "by_R": groups.get("by_R", {}),
            "by_answer_type": groups.get("by_answer_type", {}),
            "by_capability": groups.get("capability", {}),
            "groups": groups,
            "per_question_file": None,
            "per_question_mode": None,
            "r_source": data.get("r_source"),
            "method_source": "field" if data.get("method") or data.get("algo") or data.get("variant") else "dir",
        }
    )
    if val is None:
        rec["warnings"].append("primary metric not found")
    return [rec]


def extract_records(
    files: Sequence[Path],
    *,
    metric_override: str | None = None,
    include_experiments: Sequence[str] = ("E3", "E4", "E5"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract normalised records and exclusion/ignored entries from files."""
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for path in files:
        data = _load_json(path)
        if data is None:
            skipped.append({"path": path.as_posix(), "reason": "invalid_or_non_dict_json"})
            continue
        for rec in _normalise_record(
            data, path, metric_override=metric_override, include_experiments=include_experiments
        ):
            if rec.get("ignored"):
                skipped.append({"path": path.as_posix(), "reason": rec.get("reason", "ignored")})
            else:
                records.append(rec)
    return records, skipped


# ---------------------------------------------------------------------------
# Per-question loading
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise S.AnalysisError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def load_per_question_values(
    path: str | Path,
    *,
    mode: str | None = None,
    provider: str | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Load one per-question JSONL into ``id -> value``.

    ``mode`` is ``"PA"``, ``"PB"`` or ``None`` (single provider).  Rows are
    filtered by the ``mode``/``provider`` fields when present.  For P-A rows the
    continuous ``pa_score`` is preferred over the binary ``correct`` (which is
    ``pa_score == 1.0``); for everything else ``correct`` is used.
    """
    rows = _read_jsonl(Path(path))
    if not rows:
        return {}, {"n_rows": 0, "n_used": 0, "value_key": None, "mode": mode}
    has_mode = any("mode" in r for r in rows)
    has_provider = any("provider" in r for r in rows)
    selected: list[dict[str, Any]] = []
    if mode == "PA":
        if has_mode:
            selected = [r for r in rows if r.get("mode") == "PA"]
        elif has_provider:
            selected = [r for r in rows if r.get("provider") == "per-expert-composite"]
        else:
            selected = rows if "pa" in Path(path).name.lower() else []
        value_key = "pa_score" if any("pa_score" in r for r in rows) else None
    elif mode == "PB":
        if has_mode:
            selected = [r for r in rows if r.get("mode") == "PB"]
        elif has_provider:
            selected = [r for r in rows if r.get("provider") == "cluster"]
        else:
            selected = rows if "pb" in Path(path).name.lower() else []
        value_key = None
    else:
        if has_mode:
            selected = [r for r in rows if r.get("mode") not in ("PA", "PB")]
        else:
            selected = rows
        if provider and has_provider:
            filt = [r for r in selected if str(r.get("provider")) == str(provider)]
            if filt:
                selected = filt
        value_key = None
    # Deduplicate rows by id (should be one per id after filtering); duplicate is an error.
    values: dict[str, float] = {}
    seen: list[str] = []
    n_skip_no_r = 0
    n_skip_null = 0
    for i, r in enumerate(selected):
        raw_id = r.get("id", r.get("qa_id", r.get("question_id")))
        if raw_id is None or str(raw_id) == "":
            raise S.AnalysisError(f"{path}: selected row {i} has no id")
        key = str(raw_id)
        if key in values:
            seen.append(key)
            continue
        pa_raw = r.get("pa_score")
        if value_key == "pa_score" and pa_raw is not None:
            v = _as_float(pa_raw)
            if v is None:
                raise S.AnalysisError(f"{path}: id={key} has non-finite pa_score")
            values[key] = v
            continue
        if "correct" in r:
            raw = r.get("correct")
            if raw is None:
                # E5 P-A rows for questions without a usable R(t) carry
                # no_R=true and correct=null; they cannot be paired.  Keep an
                # explicit count instead of silently turning them into 0.
                if bool(r.get("no_R", False)):
                    n_skip_no_r += 1
                    continue
                if bool(r.get("execution_failed", False)):
                    values[key] = 0.0
                    continue
                n_skip_null += 1
                continue
            v = _as_float(raw)
            if v is None:
                raise S.AnalysisError(f"{path}: id={key} has non-finite correct")
            values[key] = v
        elif bool(r.get("execution_failed", False)):
            values[key] = 0.0
        else:
            raise S.AnalysisError(f"{path}: id={key} has neither correct nor execution_failed")
    if seen:
        raise S.AnalysisError(f"{path}: duplicate ids after mode/provider filter: {seen[:5]}")
    return values, {
        "n_rows": len(rows),
        "n_selected": len(selected),
        "n_used": len(values),
        "n_modes": sorted({str(r.get("mode")) for r in rows if "mode" in r}) if has_mode else [],
        "n_skipped_no_R": n_skip_no_r,
        "n_skipped_null_correct": n_skip_null,
        "value_key": value_key or "correct",
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def _seeds_map(records: Sequence[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    """seed -> record (first occurrence); warnings for duplicates handled by caller."""
    out: dict[Any, dict[str, Any]] = {}
    for r in records:
        seed = r.get("seed")
        if seed is None:
            seed = "__none__"
        out.setdefault(seed, r)
    return out


def _primary_for(record: dict[str, Any]) -> float | None:
    return _as_float(record.get("primary_value"))


def _summarize_method(
    key: str,
    records: Sequence[dict[str, Any]],
    *,
    baseline_pq: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seeds = [r.get("seed") for r in records]
    values = [_primary_for(r) for r in records]
    pairs = [(s, v) for s, v in zip(seeds, values) if v is not None]
    summary: dict[str, Any] = {
        "method_key": key,
        "n_records": len(records),
        "n_seeds": len({str(s) for s, _ in pairs}),
        "seeds": [s for s, _ in pairs],
        "per_seed": [{"seed": s, "value": v} for s, v in pairs],
        "primary_metric": records[0].get("primary_metric") if records else None,
        "experiment": sorted({str(r.get("experiment")) for r in records if r.get("experiment")}),
        "protocols": sorted({str(r.get("protocol")) for r in records if r.get("protocol")}),
        "paths": [r.get("path") for r in records],
        "flags": {
            "mock": any(bool(r.get("mock")) for r in records),
            "smoke": any(bool(r.get("smoke")) for r in records),
            "synthetic": any(bool(r.get("synthetic")) for r in records),
            "oracle_diagnostic": any(bool(r.get("oracle_diagnostic")) for r in records),
            "final": any(bool(r.get("final")) for r in records),
        },
        "warnings": sorted({w for r in records for w in r.get("warnings", [])}),
        "method_sources": sorted({str(r.get("method_source")) for r in records if r.get("method_source")}),
        "seed_sources": sorted({str(r.get("seed_source")) for r in records if r.get("seed_source")}),
    }
    if pairs:
        try:
            summ = S.summarize([v for _, v in pairs])
            summary.update(
                n=len(pairs),
                mean=summ["mean"],
                std=summ["std"],
                sem=summ["sem"],
                min=summ["min"],
                max=summ["max"],
                mean_std=summ["mean_std"],
            )
        except S.AnalysisError as exc:
            summary["warnings"].append(f"summary failed: {exc}")
    else:
        summary.update(n=0, mean=None, std=None, sem=None, min=None, max=None, mean_std="n/a")
    # design/cost: mean across records
    def _mean_field(rec_key: str) -> float | None:
        vals = [_as_float(r.get(rec_key)) for r in records]
        vals = [v for v in vals if v is not None]
        return float(sum(vals) / len(vals)) if vals else None

    for fld in ("budget", "rounds", "distinct_edges", "executed_edges", "elapsed_seconds", "gpu_seconds"):
        summary[fld] = _mean_field(fld)
    # groups (mean±std of exact_match/accuracy per group across seeds)
    groups: dict[str, dict[str, Any]] = {}
    for gtype in ("by_R", "by_answer_type"):
        acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            for label, g in (r.get(gtype) or {}).items():
                if isinstance(g, Mapping):
                    acc[label].append(g)
        if acc:
            gsum: dict[str, Any] = {}
            for label, gs in sorted(acc.items()):
                metric_keys = ("exact_match", "accuracy", "score")
                mk = next((k for k in metric_keys if any(_as_float(g.get(k)) is not None for g in gs)), None)
                vals = [_as_float(g.get(mk)) for g in gs] if mk else []
                vals = [v for v in vals if v is not None]
                ns = [_as_float(g.get("n")) for g in gs]
                ns = [v for v in ns if v is not None]
                entry: dict[str, Any] = {
                    "group": label,
                    "metric": mk,
                    "n_seeds": len(vals),
                    "n_questions_mean": (sum(ns) / len(ns)) if ns else None,
                }
                if vals:
                    st = S.summarize(vals)
                    entry.update(mean=st["mean"], std=st["std"], mean_std=st["mean_std"])
                gsum[label] = entry
            groups[gtype] = gsum
    # capability groups (E3/E4): scalar or dict values
    cap_acc: dict[str, list[float]] = defaultdict(list)
    for r in records:
        for label, g in (r.get("by_capability") or {}).items():
            val = _as_float(g)
            if val is None and isinstance(g, Mapping):
                val = _as_float(g.get("accuracy", g.get("score")))
            if val is not None:
                cap_acc[label].append(val)
    if cap_acc:
        gsum = {}
        for label, vals in sorted(cap_acc.items()):
            st = S.summarize(vals)
            gsum[label] = {
                "group": label,
                "metric": "capability_accuracy",
                "n_seeds": st["n"],
                "mean": st["mean"],
                "std": st["std"],
                "mean_std": st["mean_std"],
            }
        groups["capability"] = gsum
    if groups:
        summary["groups"] = groups
    return summary


def _load_question_maps(
    record: dict[str, Any], *, on_missing: str
) -> tuple[dict[str, float], dict[str, Any] | None]:
    pq = record.get("per_question_file")
    if not pq:
        return {}, None
    p = Path(pq)
    if not p.is_file():
        return {}, {"path": pq, "error": "per_question file missing"}
    try:
        vals, info = load_per_question_values(
            p, mode=record.get("per_question_mode"), provider=record.get("provider_filter")
        )
    except S.AnalysisError as exc:
        return {}, {"path": pq, "error": str(exc)}
    info = dict(info)
    info["path"] = pq
    return vals, info


def _pair_test(
    key: str,
    a_records: Sequence[dict[str, Any]],
    b_records: Sequence[dict[str, Any]],
    *,
    baseline_key: str,
    alpha: float,
    seed: int,
    n_bootstrap: int,
    n_permutations: int,
    on_missing: str,
) -> dict[str, Any]:
    """Paired comparison of method key vs baseline key."""
    base_out: dict[str, Any] = {
        "method": key,
        "baseline": baseline_key,
        "alpha": alpha,
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
    }
    # ---- 1) per-question (preferred)
    a_seed_map = _seeds_map(a_records)
    b_seed_map = _seeds_map(b_records)
    a_pq = {s: r for s, r in a_seed_map.items() if r.get("per_question_file")}
    b_pq = {s: r for s, r in b_seed_map.items() if r.get("per_question_file")}
    shared_pq = sorted(set(a_pq) & set(b_pq), key=lambda x: str(x))
    if shared_pq:
        a_pool: dict[str, float] = {}
        b_pool: dict[str, float] = {}
        per_seed: list[dict[str, Any]] = []
        dropped_a = dropped_b = 0
        notes: list[str] = []
        for s in shared_pq:
            av, ainfo = _load_question_maps(a_pq[s], on_missing=on_missing)
            bv, binfo = _load_question_maps(b_pq[s], on_missing=on_missing)
            if not av or not bv:
                notes.append(f"seed {s}: per-question data unavailable (a_info={ainfo}, b_info={binfo})")
                continue
            try:
                sample = S.align_paired(av, bv, on_missing=on_missing)
            except S.AlignmentError as exc:
                return {
                    **base_out,
                    "status": "not_paired",
                    "source": "per_question",
                    "reason": f"seed {s}: {exc}",
                    "warnings": notes,
                }
            a_pool.update({f"s{s}:{i}": float(x) for i, x in zip(sample.ids, sample.a)})
            b_pool.update({f"s{s}:{i}": float(x) for i, x in zip(sample.ids, sample.b)})
            per_seed.append(
                {
                    "seed": s,
                    "n": sample.n,
                    "mean_diff": sample.mean_diff,
                    "mean_a": sample.mean_a,
                    "mean_b": sample.mean_b,
                    "n_dropped_a": sample.n_dropped_a,
                    "n_dropped_b": sample.n_dropped_b,
                }
            )
            dropped_a += sample.n_dropped_a
            dropped_b += sample.n_dropped_b
        if a_pool:
            ps = S.paired_summary(
                a_pool,
                b_pool,
                n_resamples=n_bootstrap,
                n_permutations=n_permutations,
                alpha=alpha,
                seed=seed,
                on_missing="error",
                force_wilcoxon_fallback=False,
            )
            if len(shared_pq) > 1:
                notes.append(
                    f"per-question observations pooled across {len(shared_pq)} seeds "
                    f"(n={ps['n']}); seeds are not independent draws of questions"
                )
            return {
                **base_out,
                "status": "ok",
                "source": "per_question_pooled" if len(shared_pq) > 1 else "per_question",
                "n_seeds": len(shared_pq),
                "n": ps["n"],
                "mean_a": ps["mean_a"],
                "mean_b": ps["mean_b"],
                "mean_diff": ps["mean_diff"],
                "bootstrap": ps["bootstrap"],
                "permutation": ps["permutation"],
                "wilcoxon": ps["wilcoxon"],
                "effect_size": ps["effect_size"],
                "per_seed": per_seed,
                "n_dropped_a": dropped_a,
                "n_dropped_b": dropped_b,
                "notes": notes,
                "alignment": ps["alignment"],
            }
        notes.append("per-question files present but no usable rows; falling back to per-seed metrics")

    # ---- 2) per-seed primary metrics
    a_vals: dict[str, float] = {}
    b_vals: dict[str, float] = {}
    for s, r in a_seed_map.items():
        if s == "__none__":
            continue
        v = _primary_for(r)
        if v is not None:
            a_vals[str(s)] = v
    for s, r in b_seed_map.items():
        if s == "__none__":
            continue
        v = _primary_for(r)
        if v is not None:
            b_vals[str(s)] = v
    shared = sorted(
        set(a_vals) & set(b_vals),
        key=lambda x: (0, float(x), x) if x.replace(".", "").isdigit() else (1, 0.0, x),
    )
    if shared:
        try:
            sample = S.align_paired({k: a_vals[k] for k in shared}, {k: b_vals[k] for k in shared})
        except S.AlignmentError as exc:  # pragma: no cover - shared keys guarantee alignment
            return {**base_out, "status": "not_paired", "source": "per_seed_metric", "reason": str(exc)}
        ps = S.paired_summary(
            sample,
            n_resamples=n_bootstrap,
            n_permutations=n_permutations,
            alpha=alpha,
            seed=seed,
            on_missing="error",
        )
        notes = []
        if sample.n < 5:
            notes.append(f"only {sample.n} paired seeds: tests have very low power; report descriptively")
        return {
            **base_out,
            "status": "ok",
            "source": "per_seed_metric",
            "n_seeds": len(shared),
            "n": ps["n"],
            "mean_a": ps["mean_a"],
            "mean_b": ps["mean_b"],
            "mean_diff": ps["mean_diff"],
            "bootstrap": ps["bootstrap"],
            "permutation": ps["permutation"],
            "wilcoxon": ps["wilcoxon"],
            "effect_size": ps["effect_size"],
            "per_seed": [
                {"seed": k, "a": a_vals[k], "b": b_vals[k], "diff": a_vals[k] - b_vals[k]} for k in shared
            ],
            "notes": notes,
            "alignment": ps["alignment"],
        }

    return {
        **base_out,
        "status": "not_paired",
        "source": "none",
        "reason": "no shared per-question files or seeds between method and baseline",
        "notes": [],
    }


def _pareto(
    methods: dict[str, dict[str, Any]],
    metric_key: str = "mean",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for axis in COST_AXES:
        pts = []
        for key, m in methods.items():
            acc = _as_float(m.get(metric_key))
            cost = _as_float(m.get(axis))
            if acc is None or cost is None:
                continue
            pts.append({"method": key, "accuracy": acc, "cost": cost})
        if len(pts) < 2:
            continue
        front = []
        for p in pts:
            dominated = any(
                (q["accuracy"] >= p["accuracy"] and q["cost"] <= p["cost"])
                and (q["accuracy"] > p["accuracy"] or q["cost"] < p["cost"])
                for q in pts
                if q is not p
            )
            if not dominated:
                front.append(p["method"])
        out[axis] = {
            "accuracy_key": metric_key,
            "points": pts,
            "nondominated": sorted(front),
        }
    return out


# ---------------------------------------------------------------------------
# Main aggregation
# ---------------------------------------------------------------------------


def _build_core(
    kept: Sequence[dict[str, Any]],
    *,
    baseline: str | None,
    alpha: float,
    seed: int,
    n_bootstrap: int,
    n_permutations: int,
    on_missing: str,
    allow_missing_baseline: bool = False,
) -> dict[str, Any]:
    """Analyse one set of records (dev or final) into core summary fields."""
    warnings: list[str] = []
    if not kept:
        raise S.AnalysisError("no usable model results in this analysis group")
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kept:
        by_method[r["method_key"]].append(r)
    for key, recs in by_method.items():
        seen: dict[tuple[Any, Any], int] = defaultdict(int)
        for r in recs:
            seen[(r.get("seed"), r.get("protocol"))] += 1
        dups = {k: v for k, v in seen.items() if v > 1}
        if dups:
            warnings.append(f"{key}: duplicate (seed, protocol) records: {dups}; using all records in mean but first per seed for pairing")
    methods: dict[str, Any] = {}
    for key in sorted(by_method):
        methods[key] = _summarize_method(key, by_method[key])
    # Choose baseline
    if baseline is None:
        preferred = []
        for key in methods:
            k = key.lower()
            if any(tok in k for tok in ("no-distill", "no_distill", "nodedistill", "none", "frozen", "nokd", "no-kd")):
                preferred.append(key)
        if preferred:
            baseline = sorted(preferred)[0]
            warnings.append(f"baseline not given; chose '{baseline}' by name heuristic")
        else:
            baseline = sorted(methods)[0]
            warnings.append(f"baseline not given; chose lexicographically first method '{baseline}'")
    if baseline not in methods:
        if allow_missing_baseline:
            new_b = sorted(methods)[0]
            warnings.append(f"baseline '{baseline}' not present in this analysis group; using '{new_b}' instead")
            baseline = new_b
        else:
            raise S.AnalysisError(
                f"baseline '{baseline}' not found among methods: {sorted(methods)}"
            )
    tests: list[dict[str, Any]] = []
    for key in sorted(methods):
        if key == baseline:
            continue
        try:
            t = _pair_test(
                key,
                by_method[key],
                by_method[baseline],
                baseline_key=baseline,
                alpha=alpha,
                seed=seed,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                on_missing=on_missing,
            )
        except S.AlignmentError as exc:
            t = {
                "method": key,
                "baseline": baseline,
                "status": "not_paired",
                "source": "error",
                "reason": str(exc),
                "notes": [],
                "alpha": alpha,
                "seed": seed,
            }
        tests.append(t)
    ok_tests = [t for t in tests if t.get("status") == "ok"]
    p_perm = [t["permutation"]["p_value"] for t in ok_tests]
    p_wil = [t["wilcoxon"]["p_value"] for t in ok_tests]
    holm_perm = S.holm_bonferroni(p_perm, alpha=alpha) if p_perm else None
    holm_wil = S.holm_bonferroni(p_wil, alpha=alpha) if p_wil else None
    for i, t in enumerate(ok_tests):
        t["p_perm_holm"] = holm_perm["p_adjusted"][i] if holm_perm else None
        t["reject_perm_holm"] = bool(holm_perm["reject"][i]) if holm_perm else None
        t["p_wilcoxon_holm"] = holm_wil["p_adjusted"][i] if holm_wil else None
        t["reject_wilcoxon_holm"] = bool(holm_wil["reject"][i]) if holm_wil else None
    pareto = _pareto(methods)
    synthetic = any(m["flags"]["synthetic"] for m in methods.values())
    has_oracle = any(m["flags"]["oracle_diagnostic"] for m in methods.values())
    has_smoke = any(m["flags"]["smoke"] for m in methods.values())
    disclaimers: list[str] = []
    if synthetic:
        disclaimers.append("SYNTHETIC INPUTS: these are synthetic smoke fixtures, not model results.")
    if has_smoke:
        disclaimers.append("SMOKE RUNS: results are pipeline smoke runs; do not interpret as full training results.")
    if has_oracle:
        disclaimers.append("ORACLE DIAGNOSTICS INCLUDED: oracle rows are upper-bound diagnostics, never model achievements.")
    return {
        "methods": methods,
        "baseline": baseline,
        "paired_tests": tests,
        "holm": {
            "permutation": holm_perm,
            "wilcoxon": holm_wil,
            "family": "all method-vs-baseline comparisons with status=ok",
        },
        "pareto": pareto,
        "warnings": warnings,
        "disclaimers": disclaimers,
        "synthetic": synthetic,
        "has_smoke": has_smoke,
        "has_oracle": has_oracle,
    }


def aggregate_results(
    results_dirs: Sequence[str | Path],
    *,
    include: Sequence[str] = ("metrics.json",),
    exclude: Sequence[str] = (),
    baseline: str | None = None,
    primary_metric: str | None = None,
    alpha: float = 0.05,
    seed: int = 0,
    n_bootstrap: int = 10_000,
    n_permutations: int = 10_000,
    include_smoke: bool = False,
    allow_final_test: bool = False,
    final_mode: str | None = None,
    include_oracle: bool = False,
    include_experiments: Sequence[str] = ("E3", "E4", "E5"),
    rename: Mapping[str, str] | None = None,
    on_missing: str = "drop",
    protocols: Sequence[str] | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """Read result files and build the E6 summary dictionary.

    Final (val-test) separation: ``final_mode`` is ``"exclude"`` (default),
    ``"separate"`` (val-dev summary as top-level; val-test results analysed
    independently under ``summary["final"]`` and written to ``summary-final.*``)
    or ``"only"`` (analyse val-test final records only).  ``allow_final_test=True``
    is kept as a backwards-compatible alias for ``final_mode="separate"``;
    dev and final records are never mixed.
    """
    if on_missing not in ("error", "drop"):
        raise S.AnalysisError("on_missing must be 'error' or 'drop'")
    if final_mode is None:
        final_mode = "separate" if allow_final_test else "exclude"
    if final_mode not in ("exclude", "separate", "only"):
        raise S.AnalysisError(f"final_mode must be exclude|separate|only, got {final_mode!r}")
    stamp = now or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    files = discover_metrics(results_dirs, include=include, exclude=exclude)
    records, ignored = extract_records(
        files, metric_override=primary_metric, include_experiments=include_experiments
    )
    excluded: list[dict[str, Any]] = list(ignored)
    dev_kept: list[dict[str, Any]] = []
    final_kept: list[dict[str, Any]] = []
    for rec in records:
        if rename:
            old = rec["method_key"]
            if old in rename:
                new = rename[old]
                rec["method_key"] = new
                rec.setdefault("warnings", []).append(f"renamed from {old} to {new}")
        if protocols and rec.get("protocol") not in protocols:
            excluded.append({"path": rec["path"], "reason": f"protocol_filtered:{rec.get('protocol')}"})
            continue
        if rec.get("oracle_diagnostic") and not include_oracle:
            excluded.append({"path": rec["path"], "reason": "oracle_diagnostic_excluded"})
            continue
        if rec.get("smoke") and not include_smoke:
            excluded.append({"path": rec["path"], "reason": "smoke_excluded"})
            continue
        if _primary_for(rec) is None:
            excluded.append({"path": rec["path"], "reason": "primary_metric_missing"})
            continue
        if rec.get("final"):
            if final_mode == "exclude":
                excluded.append({"path": rec["path"], "reason": "val_test_or_final_excluded"})
            else:
                final_kept.append(rec)
        else:
            if final_mode == "only":
                excluded.append({"path": rec["path"], "reason": "dev_excluded_final_only"})
            else:
                dev_kept.append(rec)
    if final_mode == "only":
        if not final_kept:
            raise S.AnalysisError(
                "no final (val-test) results found after exclusions; "
                "check --final-mode only / --include-smoke / results dirs"
            )
        core = _build_core(
            final_kept, baseline=baseline, alpha=alpha, seed=seed,
            n_bootstrap=n_bootstrap, n_permutations=n_permutations, on_missing=on_missing,
            allow_missing_baseline=True,
        )
        scope = "final_val_test"
        final_block = None
    else:
        if not dev_kept:
            raise S.AnalysisError(
                "no usable development (val-dev) model results found after exclusions; "
                "check results dirs and flags (--include-smoke/--include-oracle; "
                "final val-test records require --final-mode separate|only)"
            )
        core = _build_core(
            dev_kept, baseline=baseline, alpha=alpha, seed=seed,
            n_bootstrap=n_bootstrap, n_permutations=n_permutations, on_missing=on_missing,
        )
        scope = "dev_val_dev"
        final_block = None
        if final_mode == "separate" and final_kept:
            fcore = _build_core(
                final_kept, baseline=baseline, alpha=alpha, seed=seed,
                n_bootstrap=n_bootstrap, n_permutations=n_permutations, on_missing=on_missing,
                allow_missing_baseline=True,
            )
            final_block = {
                "schema_version": 1,
                "tool": "E6 analyze_results",
                "generated_at": stamp,
                "analysis_scope": "final_val_test",
                "final_mode": "separate",
                "config": {
                    "results_dirs": [str(x) for x in results_dirs],
                    "final_mode": "separate",
                    "alpha": alpha,
                    "seed": seed,
                    "n_bootstrap": n_bootstrap,
                    "n_permutations": n_permutations,
                    "on_missing": on_missing,
                },
                "inputs": {
                    "n_records_kept": len(final_kept),
                    "n_methods": len(fcore["methods"]),
                },
                **fcore,
            }
            final_block["disclaimers"] = list(final_block.get("disclaimers", [])) + [
                "FINAL val-test results are analysed separately from val-dev; do not use them for tuning."
            ]
    summary = {
        "schema_version": 1,
        "tool": "E6 analyze_results",
        "generated_at": stamp,
        "analysis_scope": scope,
        "final_mode": final_mode,
        "config": {
            "results_dirs": [str(x) for x in results_dirs],
            "include": list(include),
            "exclude": list(exclude),
            "baseline": core["baseline"],
            "primary_metric_override": primary_metric,
            "alpha": alpha,
            "seed": seed,
            "n_bootstrap": n_bootstrap,
            "n_permutations": n_permutations,
            "include_smoke": include_smoke,
            "allow_final_test": allow_final_test,
            "final_mode": final_mode,
            "include_oracle": include_oracle,
            "include_experiments": list(include_experiments),
            "rename": dict(rename) if rename else None,
            "on_missing": on_missing,
            "protocols": list(protocols) if protocols else None,
        },
        "inputs": {
            "n_metrics_files_discovered": len(files),
            "metrics_files": [p.as_posix() for p in files],
            "n_records_kept": len(dev_kept) if final_mode != "only" else len(final_kept),
            "n_dev_records": len(dev_kept),
            "n_final_records": len(final_kept),
            "n_methods": len(core["methods"]),
            "excluded_or_ignored": excluded,
        },
        **core,
        "final": final_block,
    }
    return summary


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "+inf" if v > 0 else "-inf"
        return f"{v:.{digits}f}"
    return str(v)


def summary_to_markdown(summary: Mapping[str, Any]) -> str:
    lines: list[str] = []
    A = lines.append
    A("# E6 result summary")
    A("")
    A(f"- generated_at: `{summary.get('generated_at')}`")
    A(f"- baseline: `{summary.get('baseline')}`")
    A(f"- alpha: `{summary['config']['alpha']}`; seed: `{summary['config']['seed']}`; "
      f"n_bootstrap: `{summary['config']['n_bootstrap']}`; n_permutations: `{summary['config']['n_permutations']}`")
    _inp = summary.get("inputs", {})
    A(f"- metrics files discovered: {_inp.get('n_metrics_files_discovered', 'n/a')}; "
      f"records kept: {_inp.get('n_records_kept', 'n/a')}; methods: {_inp.get('n_methods', 'n/a')}")
    A("")
    for d in summary.get("disclaimers", []):
        A(f"> **{d}**")
        A("")
    if summary.get("final"):
        A("_Final val-test results are analysed separately; see `summary-final.md` / `summary-final.json` (not mixed into this dev summary)._")
        A("")
    A("## Methods (primary metric, mean ± std across seeds)")
    A("")
    A("| method | exp | seeds | n | metric | mean ± std | per-seed | B | T | distinct edges | executed edges | elapsed s | flags |")
    A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, m in summary["methods"].items():
        flags = ",".join(k for k, v in (m.get("flags") or {}).items() if v) or "-"
        per_seed = "; ".join(f"{ps['seed']}:{_fmt(ps['value'])}" for ps in m.get("per_seed", [])) or "-"
        A(
            "| {k} | {e} | {ns} | {n} | {met} | {ms} | {ps} | {B} | {T} | {de} | {ex} | {el} | {fl} |".format(
                k=key,
                e=",".join(m.get("experiment") or []) or "-",
                ns=_fmt(m.get("n_seeds")),
                n=_fmt(m.get("n")),
                met=m.get("primary_metric") or "-",
                ms=m.get("mean_std") or "n/a",
                ps=per_seed,
                B=_fmt(m.get("budget")),
                T=_fmt(m.get("rounds")),
                de=_fmt(m.get("distinct_edges")),
                ex=_fmt(m.get("executed_edges")),
                el=_fmt(m.get("elapsed_seconds")),
                fl=flags,
            )
        )
    A("")
    A("## Paired tests vs baseline")
    A("")
    if not summary.get("paired_tests"):
        A("_No comparisons._")
    else:
        A("| method | status/source | n | n_seeds | mean diff | 95% CI (bootstrap) | perm p (exact?) | Wilcoxon p | p_perm Holm | p_wilcoxon Holm | Cohen's d_z |")
        A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for t in summary["paired_tests"]:
            if t.get("status") != "ok":
                A(f"| {t['method']} | {t.get('status')} | - | - | - | - | - | - | - | - | - |")
                continue
            boot = t.get("bootstrap") or {}
            perm = t.get("permutation") or {}
            wil = t.get("wilcoxon") or {}
            eff = t.get("effect_size") or {}
            A(
                "| {m} | {src} | {n} | {ns} | {md} | [{lo}, {hi}] | {pp} ({ex}) | {pw} | {hp} | {hw} | {dz} |".format(
                    m=t["method"],
                    src=t.get("source", "-"),
                    n=_fmt(t.get("n")),
                    ns=_fmt(t.get("n_seeds")),
                    md=_fmt(t.get("mean_diff")),
                    lo=_fmt(boot.get("ci_low")),
                    hi=_fmt(boot.get("ci_high")),
                    pp=_fmt(perm.get("p_value"), 6),
                    ex="exact" if perm.get("exact") else "MC",
                    pw=_fmt(wil.get("p_value"), 6),
                    hp=_fmt(t.get("p_perm_holm"), 6),
                    hw=_fmt(t.get("p_wilcoxon_holm"), 6),
                    dz=_fmt(eff.get("cohens_dz"), 3),
                )
            )
        A("")
        A("Notes: paired bootstrap = percentile 95% CI over paired observations; permutation = paired sign-flip "
          "(exact for ≤12 non-zero diffs, otherwise Monte-Carlo with +1 correction); Wilcoxon = scipy when available; "
          "Holm adjustment is computed within the family of all ok comparisons (two families: permutation and Wilcoxon).")
    A("")
    groups = {k: v for k, v in (summary.get("groups") or {}).items() if v}
    # groups live inside methods; collect from methods for rendering
    gtypes: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for mkey, m in summary["methods"].items():
        for gtype, g in (m.get("groups") or {}).items():
            for label, entry in g.items():
                gtypes[gtype].setdefault(label, {})[mkey] = entry
    if gtypes:
        A("## Group summaries (mean ± std across seeds)")
        A("")
        for gtype, labels in gtypes.items():
            A(f"### {gtype}")
            A("")
            A("| group | " + " | ".join(summary["methods"].keys()) + " |")
            A("| --- | " + " | ".join("---" for _ in summary["methods"]) + " |")
            for label in sorted(labels):
                cells = []
                for mkey in summary["methods"]:
                    e = labels[label].get(mkey)
                    cells.append(e.get("mean_std", "n/a") if e else "-")
                A(f"| {label} | " + " | ".join(cells) + " |")
            A("")
    pareto = summary.get("pareto") or {}
    if pareto:
        A("## Pareto fronts (maximize primary metric, minimize cost axis)")
        A("")
        for axis, p in pareto.items():
            A(f"- **{axis}**: nondominated = {', '.join(p['nondominated']) or '(none)'}")
            for pt in p["points"]:
                A(f"  - {pt['method']}: accuracy={_fmt(pt['accuracy'])}, cost={_fmt(pt['cost'])}")
        A("")
    if summary.get("warnings"):
        A("## Warnings")
        A("")
        for w in summary["warnings"]:
            A(f"- {w}")
        A("")
    ex = summary["inputs"].get("excluded_or_ignored") or []
    A(f"## Excluded / ignored ({len(ex)})")
    A("")
    if ex:
        A("| path | reason |")
        A("| --- | --- |")
        for e in ex:
            A(f"| {e.get('path')} | {e.get('reason')} |")
    else:
        A("_None._")
    A("")
    return "\n".join(lines)


def summary_to_csv_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, m in summary["methods"].items():
        per_seed = json.dumps(m.get("per_seed", []), ensure_ascii=False)
        rows.append(
            {
                "method": key,
                "experiment": ",".join(m.get("experiment") or []),
                "protocols": ",".join(m.get("protocols") or []),
                "primary_metric": m.get("primary_metric"),
                "n_seeds": m.get("n_seeds"),
                "n": m.get("n"),
                "mean": m.get("mean"),
                "std": m.get("std"),
                "sem": m.get("sem"),
                "min": m.get("min"),
                "max": m.get("max"),
                "mean_std": m.get("mean_std"),
                "per_seed": per_seed,
                "budget_B": m.get("budget"),
                "rounds_T": m.get("rounds"),
                "distinct_edges": m.get("distinct_edges"),
                "executed_edges": m.get("executed_edges"),
                "elapsed_seconds": m.get("elapsed_seconds"),
                "gpu_seconds": m.get("gpu_seconds"),
                "flags": ",".join(k for k, v in (m.get("flags") or {}).items() if v),
                "sources": "; ".join(str(x) for x in (m.get("paths") or [])[:5]),
            }
        )
    return rows


def summary_to_test_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for t in summary.get("paired_tests", []):
        boot = t.get("bootstrap") or {}
        perm = t.get("permutation") or {}
        wil = t.get("wilcoxon") or {}
        eff = t.get("effect_size") or {}
        rows.append(
            {
                "method": t.get("method"),
                "baseline": t.get("baseline"),
                "status": t.get("status"),
                "source": t.get("source"),
                "n": t.get("n"),
                "n_seeds": t.get("n_seeds"),
                "mean_diff": t.get("mean_diff"),
                "ci_low": boot.get("ci_low"),
                "ci_high": boot.get("ci_high"),
                "p_perm": perm.get("p_value"),
                "perm_exact": perm.get("exact"),
                "p_wilcoxon": wil.get("p_value"),
                "p_perm_holm": t.get("p_perm_holm"),
                "reject_perm_holm": t.get("reject_perm_holm"),
                "p_wilcoxon_holm": t.get("p_wilcoxon_holm"),
                "cohens_dz": eff.get("cohens_dz"),
                "n_dropped_a": t.get("n_dropped_a"),
                "n_dropped_b": t.get("n_dropped_b"),
                "reason": t.get("reason"),
                "notes": "; ".join(t.get("notes") or []),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def write_summary(summary: Mapping[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Write summary.json/md/csv (+ paired_tests.csv, groups.csv) and return paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    jp = out / "summary.json"
    jp.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=False), encoding="utf-8")
    paths["summary_json"] = jp.as_posix()
    mp = out / "summary.md"
    mp.write_text(summary_to_markdown(summary), encoding="utf-8")
    paths["summary_md"] = mp.as_posix()
    cp = out / "summary.csv"
    _write_csv(cp, summary_to_csv_rows(summary))
    paths["summary_csv"] = cp.as_posix()
    tp = out / "paired_tests.csv"
    _write_csv(tp, summary_to_test_rows(summary))
    paths["paired_tests_csv"] = tp.as_posix()
    # groups.csv
    grows: list[dict[str, Any]] = []
    for key, m in summary["methods"].items():
        for gtype, labels in (m.get("groups") or {}).items():
            for label, e in labels.items():
                if isinstance(e, Mapping):
                    grows.append(
                        {
                            "method": key,
                            "group_type": gtype,
                            "group": label,
                            "metric": e.get("metric"),
                            "n_seeds": e.get("n_seeds"),
                            "n_questions_mean": e.get("n_questions_mean"),
                            "mean": e.get("mean"),
                            "std": e.get("std"),
                            "mean_std": e.get("mean_std"),
                        }
                    )
    if grows:
        gp = out / "groups.csv"
        _write_csv(gp, grows)
        paths["groups_csv"] = gp.as_posix()
    final = summary.get("final")
    if final:
        fj = out / "summary-final.json"
        fj.write_text(json.dumps(final, ensure_ascii=False, indent=2, sort_keys=False), encoding="utf-8")
        fm = out / "summary-final.md"
        fm.write_text(summary_to_markdown(final), encoding="utf-8")
        fc = out / "summary-final.csv"
        _write_csv(fc, summary_to_csv_rows(final))
        ft = out / "paired_tests-final.csv"
        _write_csv(ft, summary_to_test_rows(final))
        paths.update(
            summary_final_json=fj.as_posix(),
            summary_final_md=fm.as_posix(),
            summary_final_csv=fc.as_posix(),
            paired_tests_final_csv=ft.as_posix(),
        )
        fgrows: list[dict[str, Any]] = []
        for key, m in final.get("methods", {}).items():
            for gtype, labels in (m.get("groups") or {}).items():
                for label, e in labels.items():
                    if isinstance(e, Mapping):
                        fgrows.append(
                            {
                                "method": key,
                                "group_type": gtype,
                                "group": label,
                                "metric": e.get("metric"),
                                "n_seeds": e.get("n_seeds"),
                                "n_questions_mean": e.get("n_questions_mean"),
                                "mean": e.get("mean"),
                                "std": e.get("std"),
                                "mean_std": e.get("mean_std"),
                            }
                        )
        if fgrows:
            fgp = out / "groups-final.csv"
            _write_csv(fgp, fgrows)
            paths["groups_final_csv"] = fgp.as_posix()
    return paths
