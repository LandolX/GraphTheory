#!/usr/bin/env python3
"""Conditional count error diagnostics for E5 A06 and D-v3 object membership.

Two subcommands (CPU only; read-only on results/datasets):

1) ``e5-a06``
   Reproduce the fixed A06 target + D-v2 reader (E5 val-dev) numeric-count
   diagnostic from
       results/count-v2/e5-A06-new-eval/per_question.jsonl
   joined with qa_val_dev.jsonl for program structure, and qa_train.jsonl for
   the train-prior baseline.  It reports:
     * numeric count exact (all numeric), all4 numeric exact, within ±1
     * gold-count strata 0 / 1 / 2-4 / >=5 (and >=2)
     * prediction distribution (0..10) and max prediction
     * filter-count strata and relation-type strata
     * train-prior baseline (count=1 / exist=no from qa_train)
   Known reference numbers (docs/34; independently re-derived here):
     all numeric 39.84%, all4 numeric 39.15%, within ±1 86.39%,
     gold>=5 0%, pred max 5.

2) ``dv3``
   Evaluate a D-v3 membership-head checkpoint on val-dev features/queries:
     * count exact / within ±1 / by gold (all numeric and all4 numeric)
     * object-level membership precision / recall / accuracy (micro + macro)
     * member-probability sum vs gold distribution
     * optional round / threshold / mode decoding comparison
     * filter-count / relation-type strata and train-prior when available
   The 70% acceptance criterion (docs/35) is: BOTH ``numeric_count`` and
   ``all4_numeric_count`` exact >= 0.70.  Membership P/R/F1 is diagnostic only.

Example:
    .venv/bin/python scripts/count_v3_diagnostics.py e5-a06
    .venv/bin/python scripts/count_v3_diagnostics.py dv3 \
        --checkpoint temp_work/count-v2/smoke-D-membership/reader.pt \
        --features temp_work/count-v2/features-smoke-D/val-dev.pt \
        --queries temp_work/count-v2/queries-smoke/val_queries.jsonl \
        --membership temp_work/count-v2/membership-val-dev.jsonl \
        --train-queries temp_work/count-v2/queries-smoke/train_queries.jsonl \
        --out temp_work/count-v2/diagnose_Dv3_smoke.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ALL4 = {"color", "shape", "spatial", "count"}
FILTER_PREFIX = "filter_"
SAME_RELS = ("same_color", "same_shape", "same_size", "same_material")
REL_TYPES = ("none", "relate", "same_color", "same_shape", "same_size", "same_material", "mixed")
RELDIR_TYPES = ("none", "left", "right", "front", "behind", "mixed")
GOLD_BUCKETS = ("0", "1", "2-4", ">=5")


def _read_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(_read_jsonl(path))


def _safe_div(a: float, b: float) -> float | None:
    return (a / b) if b else None


def _gold_bucket(g: int) -> str:
    if g <= 0:
        return "0"
    if g == 1:
        return "1"
    if g <= 4:
        return "2-4"
    return ">=5"


def program_features(program: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Descriptive program strata used by both diagnostics.

    filter_count = count of *all* filter_* ops (color/shape/size/material);
    relation_type = none / relate / same_color|shape|size|material / mixed
    (multiple distinct relation functions);
    relate_direction = none / left|right|front|behind / mixed (multiple values).
    """
    filter_ops: list[str] = []
    rel_types: list[str] = []
    relate_dirs: list[str] = []
    for op in program or []:
        fn = str(op.get("function") or "")
        if fn.startswith(FILTER_PREFIX):
            filter_ops.append(fn)
        if fn == "relate":
            rel_types.append("relate")
            vals = op.get("value_inputs") or []
            relate_dirs.append(str(vals[0]) if vals else "?")
        elif fn in SAME_RELS:
            rel_types.append(fn)
    distinct_rel = set(rel_types)
    if not distinct_rel:
        relation_type = "none"
    elif len(distinct_rel) == 1:
        relation_type = next(iter(distinct_rel))
    else:
        relation_type = "mixed"
    distinct_dirs = set(relate_dirs)
    if not distinct_dirs:
        relate_direction = "none"
    elif len(distinct_dirs) == 1:
        relate_direction = next(iter(distinct_dirs))
    else:
        relate_direction = "mixed"
    return {
        "filter_count": len(filter_ops),
        "filter_types": sorted(set(filter_ops)),
        "relation_type": relation_type,
        "relate_direction": relate_direction,
    }


def _all4(R: Sequence[str] | None) -> bool:
    return set(R or []) == ALL4


def _count_metrics(rows: Sequence[Mapping[str, Any]], *, pred_key: str = "pred",
                   gold_key: str = "gold") -> dict[str, Any]:
    """Exact / within±1 / MAE / bias / pred distribution for numeric rows."""
    vals = []
    for r in rows:
        p = int(r[pred_key])
        g = int(r[gold_key])
        vals.append((p, g))
    n = len(vals)
    correct = sum(1 for p, g in vals if p == g)
    within = sum(1 for p, g in vals if abs(p - g) <= 1)
    errs = [p - g for p, g in vals]
    out = {
        "n": n,
        "n_correct": correct,
        "exact": _safe_div(correct, n),
        "n_within1": within,
        "within1": _safe_div(within, n),
        "mae": _safe_div(sum(abs(e) for e in errs), n),
        "mean_signed_error": _safe_div(sum(errs), n),
        "max_pred": max((p for p, _ in vals), default=None),
        "pred_distribution": {str(k): int(v) for k, v in sorted(Counter(p for p, _ in vals).items())},
        "gold_distribution": {str(k): int(v) for k, v in sorted(Counter(g for _, g in vals).items())},
    }
    return out


def _group(rows: Sequence[Mapping[str, Any]], key_fn) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        out[str(key_fn(r))].append(r)
    return dict(out)


def _strata(rows: Sequence[Mapping[str, Any]], *, key_fn, order: Sequence[str] | None = None,
            gold_key: str = "gold", pred_key: str = "pred", train_prior: int | None = None) -> dict[str, Any]:
    groups = _group(rows, key_fn)
    keys = list(order) if order is not None else sorted(groups)
    out: dict[str, Any] = {}
    for k in keys:
        sub = groups.get(str(k), [])
        if not sub:
            continue
        m = _count_metrics(sub, pred_key=pred_key, gold_key=gold_key)
        if train_prior is not None:
            m["train_prior_exact"] = sum(1 for r in sub if int(r[gold_key]) == train_prior) / max(len(sub), 1)
        out[str(k)] = m
    return out


# ---------------------------------------------------------------------------
# E5 A06 fixed analysis
# ---------------------------------------------------------------------------


def run_e5_a06(args: argparse.Namespace) -> dict[str, Any]:
    per_question = _load_jsonl(args.per_question)
    qa = {str(q["id"]): q for q in _read_jsonl(args.qa)}
    train = _load_jsonl(args.qa_train)

    rows: list[dict[str, Any]] = []
    missing_qa = 0
    for r in per_question:
        q = qa.get(str(r.get("id")))
        if q is None:
            missing_qa += 1
            continue
        pred_raw = r.get("pred")
        gold_raw = r.get("gold")
        ans_type = r.get("answer_type") or q.get("answer_type")
        base: dict[str, Any] = {
            "id": str(r["id"]),
            "answer_type": ans_type,
            "R": list(r.get("R") or q.get("R") or []),
            "all4": _all4(r.get("R") or q.get("R")),
            "correct": bool(r.get("correct")),
            "program": q.get("program") or [],
            "pred_raw": pred_raw,
            "gold_raw": gold_raw,
        }
        base.update(program_features(base["program"]))
        if ans_type == "number":
            base["pred"] = int(pred_raw)
            base["gold"] = int(gold_raw)
        elif ans_type == "boolean":
            # yes/no -> 1/0 for the final count/exist view; keep gold for exact.
            base["gold_bool"] = 1 if str(gold_raw).lower() == "yes" else 0
        rows.append(base)

    numeric = [r for r in rows if r["answer_type"] == "number"]
    numeric_all4 = [r for r in numeric if r["all4"]]
    final_ce = [r for r in rows if r["answer_type"] in ("number", "boolean")]
    final_ce_all4 = [r for r in final_ce if r["all4"]]

    # train-prior: majority count / exist label in qa_train
    train_counts = [int(q["answer"]) for q in train if q.get("answer_type") == "number"]
    train_exists = [str(q["answer"]).lower() for q in train if q.get("answer_type") == "boolean"]
    count_prior = Counter(train_counts)
    exist_prior = Counter(train_exists)
    count_mode = count_prior.most_common(1)[0][0] if count_prior else None
    exist_mode = exist_prior.most_common(1)[0][0] if exist_prior else None

    def prior_for(r: Mapping[str, Any]) -> int:
        if r["answer_type"] == "number":
            return int(count_mode)
        return 1 if exist_mode == "yes" else 0

    def final_ce_accuracy(sub: Sequence[Mapping[str, Any]], use_prior: bool = False) -> dict[str, Any]:
        """Final count/exist accuracy; booleans with pred=None must count as wrong.

        per_question booleans can have pred=None for unresolved/execution-failed
        rows (they are already marked correct=False).  For actual predictions we
        therefore use per_question.correct; for the train-prior baseline we
        compute gold from the QA answer.
        """
        n = len(sub)
        gold_vals: list[int] = []
        preds: list[int] = []
        for r in sub:
            if r["answer_type"] == "number":
                g = int(r["gold"])
            else:
                g = 1 if str(r["gold_raw"]).lower() == "yes" else 0
            gold_vals.append(g)
            if use_prior:
                preds.append(prior_for(r))
            elif r["answer_type"] == "number":
                preds.append(int(r["pred"]))
            else:
                # None means unresolved; compare as False, never as a "no" prediction.
                preds.append(1 if str(r.get("pred_raw")).lower() == "yes" else -1)
        if use_prior:
            correct = sum(1 for g, p in zip(gold_vals, preds) if g == p)
        else:
            correct = sum(1 for r in sub if bool(r.get("correct")))
        return {
            "n": n,
            "n_correct": correct,
            "exact": _safe_div(correct, n),
            "gold_positive": sum(1 for g in gold_vals if g == 1),
            "pred_positive": sum(1 for p in preds if p == 1) if use_prior else None,
        }

    # Known headline metrics.
    numeric_count = _count_metrics(numeric)
    all4_numeric_count = _count_metrics(numeric_all4)
    if count_mode is not None:
        numeric_count["train_prior_exact"] = sum(1 for r in numeric if r["gold"] == count_mode) / max(len(numeric), 1)
        all4_numeric_count["train_prior_exact"] = sum(
            1 for r in numeric_all4 if r["gold"] == count_mode
        ) / max(len(numeric_all4), 1)

    by_gold_all = _strata(numeric, key_fn=lambda r: _gold_bucket(r["gold"]), order=GOLD_BUCKETS,
                          train_prior=count_mode)
    by_gold_all4 = _strata(numeric_all4, key_fn=lambda r: _gold_bucket(r["gold"]), order=GOLD_BUCKETS,
                           train_prior=count_mode)
    # aggregate >=2 / >=5 for convenience
    for label, src, dst in (
        (">=2", numeric, by_gold_all),
        (">=5", numeric, by_gold_all),
        (">=2", numeric_all4, by_gold_all4),
        (">=5", numeric_all4, by_gold_all4),
    ):
        sub = [r for r in src if (int(r["gold"]) >= 2 if label == ">=2" else int(r["gold"]) >= 5)]
        if sub:
            m = _count_metrics(sub)
            if count_mode is not None:
                m["train_prior_exact"] = sum(1 for r in sub if int(r["gold"]) == count_mode) / len(sub)
            dst[label] = m

    filter_groups = {
        "all_numeric": _strata(numeric, key_fn=lambda r: r["filter_count"], order=[str(i) for i in range(0, 20)],
                               train_prior=count_mode),
        "all4_numeric": _strata(numeric_all4, key_fn=lambda r: r["filter_count"],
                                order=[str(i) for i in range(0, 20)], train_prior=count_mode),
    }
    # grouped filter counts for the report (0-2 / 3-5 / 6-8 / 9+)
    def filter_bucket(n: int) -> str:
        if n <= 2:
            return "0-2"
        if n <= 5:
            return "3-5"
        if n <= 8:
            return "6-8"
        return "9+"

    filter_buckets = {
        "all_numeric": _strata(numeric, key_fn=lambda r: filter_bucket(r["filter_count"]),
                               order=["0-2", "3-5", "6-8", "9+"], train_prior=count_mode),
        "all4_numeric": _strata(numeric_all4, key_fn=lambda r: filter_bucket(r["filter_count"]),
                                order=["0-2", "3-5", "6-8", "9+"], train_prior=count_mode),
    }
    relation_type = {
        "all_numeric": _strata(numeric, key_fn=lambda r: r["relation_type"], order=REL_TYPES,
                               train_prior=count_mode),
        "all4_numeric": _strata(numeric_all4, key_fn=lambda r: r["relation_type"], order=REL_TYPES,
                                train_prior=count_mode),
    }
    relate_direction = {
        "all_numeric": _strata(numeric, key_fn=lambda r: r["relate_direction"], order=RELDIR_TYPES,
                               train_prior=count_mode),
        "all4_numeric": _strata(numeric_all4, key_fn=lambda r: r["relate_direction"], order=RELDIR_TYPES,
                                train_prior=count_mode),
    }

    final_ce_metrics = final_ce_accuracy(final_ce)
    final_ce_all4_metrics = final_ce_accuracy(final_ce_all4)
    final_ce_prior = final_ce_accuracy(final_ce, use_prior=True)
    final_ce_all4_prior = final_ce_accuracy(final_ce_all4, use_prior=True)

    result = {
        "mode": "e5-a06",
        "inputs": {
            "per_question": str(args.per_question),
            "qa": str(args.qa),
            "qa_train": str(args.qa_train),
            "n_per_question": len(per_question),
            "n_qa_joined": len(rows),
            "n_missing_qa": missing_qa,
            "n_numeric": len(numeric),
            "n_all4_numeric": len(numeric_all4),
            "n_final_count_exist": len(final_ce),
            "n_all4_final_count_exist": len(final_ce_all4),
        },
        "definitions": {
            "numeric": "per_question.answer_type == 'number' (final conditional count queries)",
            "all4": "R set == {color, shape, spatial, count}",
            "all4_numeric": "numeric AND all4",
            "final_count_exist": "answer_type in {'number','boolean'}",
            "within1": "|pred - gold| <= 1 on numeric rows",
            "filter_count": "number of filter_* ops in the QA program (color/shape/size/material)",
            "relation_type": "none / relate / same_color|shape|size|material / mixed (multiple distinct relation functions)",
            "relate_direction": "none / left|right|front|behind / mixed (for relate ops)",
            "train_prior": "majority count=1 / exist=no from qa_train; predict it for every row",
        },
        "headline": {
            "numeric_count": numeric_count,
            "all4_numeric_count": all4_numeric_count,
            "all_final_count_exist": final_ce_metrics,
            "all4_final_count_exist": final_ce_all4_metrics,
            "train_prior": {
                "count_mode": count_mode,
                "exist_mode": exist_mode,
                "count_prior": {str(k): int(v) for k, v in sorted(count_prior.items())},
                "exist_prior": {str(k): int(v) for k, v in sorted(exist_prior.items())},
                "numeric_count_exact": numeric_count.get("train_prior_exact"),
                "all4_numeric_count_exact": all4_numeric_count.get("train_prior_exact"),
                "all_final_count_exist": final_ce_prior,
                "all4_final_count_exist": final_ce_all4_prior,
            },
        },
        "by_gold": {"all_numeric": by_gold_all, "all4_numeric": by_gold_all4},
        "filter_count": filter_groups,
        "filter_count_buckets": filter_buckets,
        "relation_type": relation_type,
        "relate_direction": relate_direction,
        "notes": [
            "val-dev only; per_question is results/count-v2/e5-A06-new-eval (A06 target + D-v2 reader); no val-test read.",
            "all numeric = 11,811 rows; all4 numeric = 3,415 rows (per_question answer_type number, R all4).",
            "Known reference: all numeric 39.84%, all4 numeric 39.15%, within±1 86.39%, gold>=5 0%, pred max 5 (docs/34).",
            "train-prior predicts count=1 / exist=no; its numeric accuracy equals the share of gold=1 in each subset.",
        ],
    }
    return result


# ---------------------------------------------------------------------------
# D-v3 membership diagnostics
# ---------------------------------------------------------------------------


def _membership_file(path: str | Path) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for row in _read_jsonl(path):
        out[str(row["qid"])] = [int(x) for x in row.get("membership") or []]
    return out


def run_dv3(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from adtl.count_v2.data import FeatureStore, QueryCollator, load_queries
    from adtl.count_v2.model import CountReader
    from adtl.count_v2.train import _batch_to_device, membership_count_pred

    device = torch.device(args.device)
    model = CountReader.load(args.checkpoint, device=device)
    model.eval()
    store = FeatureStore.load(args.features)
    queries = load_queries(args.queries)
    membership_map = _membership_file(args.membership) if args.membership else {}
    train_queries = load_queries(args.train_queries) if args.train_queries else []

    # Attach membership labels and keep only queries whose image is in the feature cache.
    kept: list[dict[str, Any]] = []
    missing_features = 0
    missing_membership = 0
    membership_len_mismatch = 0
    for q in queries:
        if q["image_key"] not in store:
            missing_features += 1
            continue
        q = dict(q)
        bits = membership_map.get(str(q["qid"]))
        if bits is not None:
            q["membership"] = bits
        else:
            missing_membership += 1
        kept.append(q)

    # Majority constants from provided train queries (if any); no train files are modified.
    train_count = [int(q["label"]) for q in train_queries if q.get("op") == "count"]
    train_exist = [int(q["label"]) for q in train_queries if q.get("op") == "exist"]
    count_mode = Counter(train_count).most_common(1)[0][0] if train_count else None
    exist_mode = Counter(train_exist).most_common(1)[0][0] if train_exist else None

    collator = QueryCollator()
    per_query: list[dict[str, Any]] = []
    # membership micro counters
    tp = fp = fn = tn = 0
    macro_prec: list[float] = []
    macro_rec: list[float] = []
    macro_acc: list[float] = []
    membership_available = bool(getattr(model.config, "membership_head", False))
    decode_modes = [m.strip() for m in args.decode.split(",") if m.strip()]
    if not decode_modes:
        decode_modes = ["round"]

    with torch.no_grad():
        for start in range(0, len(kept), int(args.batch_size)):
            chunk = kept[start:start + int(args.batch_size)]
            batch = collator.collate(chunk, {"val-dev": store, "native-train": store, "probe": store})
            batch = _batch_to_device(batch, device)
            out = model(
                batch["feats"], batch["boxes"], batch["box_mask"],
                batch["program_func"], batch["program_val"], batch["program_mask"], batch["op"],
            )
            probs = None
            if out.get("membership_logits") is not None:
                probs = torch.sigmoid(out["membership_logits"])
                probs = probs * batch["box_mask"].to(probs.dtype)
            for i, q in enumerate(chunk):
                gold = int(q["label"])
                op = str(q.get("op"))
                bits = membership_map.get(str(q["qid"]))
                probs_i = probs[i].detach().cpu().tolist() if probs is not None else None
                row: dict[str, Any] = {
                    "qid": str(q["qid"]),
                    "op": op,
                    "gold": gold,
                    "R": q.get("R"),
                    "all4": _all4(q.get("R")),
                    "image_key": q.get("image_key"),
                    "program": q.get("program") or [],
                }
                row.update(program_features(row["program"]))
                if probs_i is not None:
                    n_obj = len(probs_i)
                    row["n_objects"] = n_obj
                    row["membership_sum"] = float(sum(probs_i))
                    row["membership_probs"] = [round(float(x), 6) for x in probs_i]
                    row["membership_pred"] = [1 if x > 0.5 else 0 for x in probs_i]
                    if bits is not None:
                        if len(bits) != n_obj:
                            membership_len_mismatch += 1
                        row["membership_label"] = bits
                        # object-level micro/macro (only where lengths agree)
                        if len(bits) == n_obj:
                            qtp = qfp = qfn = qtn = 0
                            for p, y in zip(row["membership_pred"], bits):
                                if p == 1 and y == 1:
                                    qtp += 1
                                elif p == 1 and y == 0:
                                    qfp += 1
                                elif p == 0 and y == 1:
                                    qfn += 1
                                else:
                                    qtn += 1
                            tp += qtp
                            fp += qfp
                            fn += qfn
                            tn += qtn
                            macro_prec.append(qtp / (qtp + qfp) if (qtp + qfp) else 1.0)
                            macro_rec.append(qtp / (qtp + qfn) if (qtp + qfn) else 1.0)
                            macro_acc.append((qtp + qtn) / max(n_obj, 1))
                    for mode in decode_modes:
                        row[f"pred_{mode}"] = int(
                            membership_count_pred(probs[i:i + 1], mode).item()
                        )
                    row["pred_exist"] = 1 if row["membership_sum"] > 0.5 else 0
                else:
                    # old count reader fallback: classification heads only
                    row["pred_round"] = int(out["count_logits"][i].argmax().item())
                    row["pred_exist"] = int(out["exist_logits"][i].argmax().item())
                per_query.append(row)

    # ---- membership metrics ----
    membership_metrics = None
    if membership_available and (tp + fp + fn + tn) > 0:
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if prec is not None or rec is not None else None)
        membership_metrics = {
            "n_objects": tp + fp + fn + tn,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1,
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "macro_precision": sum(macro_prec) / len(macro_prec) if macro_prec else None,
            "macro_recall": sum(macro_rec) / len(macro_rec) if macro_rec else None,
            "macro_accuracy": sum(macro_acc) / len(macro_acc) if macro_acc else None,
            "n_queries_with_labels": len(macro_prec),
            "definition": "object-level inclusion of each object in the condition-program set (label=1); micro counts over objects; p>0.5",
        }

    # ---- numeric count metrics per decode ----
    numeric_all = [r for r in per_query if r["op"] == "count"]
    numeric_all4 = [r for r in numeric_all if r["all4"]]
    decode_metrics: dict[str, Any] = {}
    for mode in decode_modes:
        key = f"pred_{mode}"
        if not any(key in r for r in numeric_all):
            continue
        decode_metrics[mode] = {
            "all_numeric": _count_metrics(numeric_all, pred_key=key, gold_key="gold"),
            "all4_numeric": _count_metrics(numeric_all4, pred_key=key, gold_key="gold"),
            "by_gold": sorted(
                [
                    {"gold": k, **_count_metrics([r for r in numeric_all if _gold_bucket(r["gold"]) == k],
                                                 pred_key=key, gold_key="gold")}
                    for k in GOLD_BUCKETS
                    if any(_gold_bucket(r["gold"]) == k for r in numeric_all)
                ],
                key=lambda x: x["gold"],
            ),
        }

    # Primary decode: round for membership head (same as docs/34 default); class head fallback round.
    primary_decode = args.primary_decode if args.primary_decode in decode_metrics else (
        decode_modes[0] if decode_modes and decode_modes[0] in decode_metrics else None
    )
    primary_all = decode_metrics.get(primary_decode, {}).get("all_numeric") if primary_decode else None
    primary_all4 = decode_metrics.get(primary_decode, {}).get("all4_numeric") if primary_decode else None

    # ---- final count/exist (numeric + exist) and train prior ----
    def final_pred(r: Mapping[str, Any], use_prior: bool = False) -> int:
        if use_prior:
            return int(count_mode if r["op"] == "count" else exist_mode)
        if r["op"] == "count":
            return int(r.get(f"pred_{primary_decode}", r.get("pred_round", r.get("pred_threshold", 0))))
        return int(r.get("pred_exist", 0))

    final_rows = [r for r in per_query if r["op"] in ("count", "exist")]
    final_all4 = [r for r in final_rows if r["all4"]]

    def _final_acc(rows: Sequence[Mapping[str, Any]], use_prior: bool = False) -> dict[str, Any]:
        preds = [final_pred(r, use_prior) for r in rows]
        gold = [int(r["gold"]) for r in rows]
        n = len(rows)
        correct = sum(1 for p, g in zip(preds, gold) if p == g)
        return {"n": n, "n_correct": correct, "exact": _safe_div(correct, n)}

    final_all_metrics = _final_acc(final_rows)
    final_all4_metrics = _final_acc(final_all4)

    # ---- membership probability sum vs gold (count rows) ----
    sum_rows = [r for r in numeric_all if "membership_sum" in r]
    sum_by_gold = []
    for k in GOLD_BUCKETS:
        sub = [r for r in sum_rows if _gold_bucket(r["gold"]) == k]
        if not sub:
            continue
        errs = [r["membership_sum"] - r["gold"] for r in sub]
        sum_by_gold.append({
            "gold": k,
            "n": len(sub),
            "mean_sum_p": sum(r["membership_sum"] for r in sub) / len(sub),
            "mean_abs_error": sum(abs(e) for e in errs) / len(sub),
            "mean_signed_error": sum(errs) / len(sub),
        })
    sum_metrics = None
    if sum_rows:
        errs = [r["membership_sum"] - r["gold"] for r in sum_rows]
        sum_metrics = {
            "n": len(sum_rows),
            "mean_sum_p": sum(r["membership_sum"] for r in sum_rows) / len(sum_rows),
            "mean_abs_error": sum(abs(e) for e in errs) / len(sum_rows),
            "rmse": math.sqrt(sum(e * e for e in errs) / len(sum_rows)),
            "mean_signed_error": sum(errs) / len(sum_rows),
            "by_gold": sum_by_gold,
        }

    # ---- filter/relation strata for primary numeric all ----
    filter_strata = None
    relation_strata = None
    if primary_decode:
        key = f"pred_{primary_decode}"
        filter_strata = _strata(numeric_all, key_fn=lambda r: r["filter_count"],
                                order=[str(i) for i in range(0, 20)], gold_key="gold",
                                pred_key=key, train_prior=count_mode)
        relation_strata = _strata(numeric_all, key_fn=lambda r: r["relation_type"],
                                  order=list(REL_TYPES), gold_key="gold",
                                  pred_key=key, train_prior=count_mode)

    acceptance = None
    threshold = float(args.threshold)
    if primary_all is not None and primary_all4 is not None:
        passed = (primary_all.get("exact") is not None
                  and primary_all4.get("exact") is not None
                  and primary_all["exact"] >= threshold
                  and primary_all4["exact"] >= threshold)
        acceptance = {
            "threshold": threshold,
            "metrics": ["numeric_count (all numeric count exact)", "all4_numeric_count (all4 numeric count exact)"],
            "numeric_count": primary_all.get("exact"),
            "all4_numeric_count": primary_all4.get("exact"),
            "passed": bool(passed),
            "rule": "BOTH numeric_count >= threshold AND all4_numeric_count >= threshold; membership P/R/F1 and within±1 are diagnostic only.",
        }

    result = {
        "mode": "dv3",
        "inputs": {
            "checkpoint": str(args.checkpoint),
            "features": str(args.features),
            "queries": str(args.queries),
            "membership": str(args.membership) if args.membership else None,
            "train_queries": str(args.train_queries) if args.train_queries else None,
            "n_queries": len(queries),
            "n_feature_images": len(store),
            "n_kept_queries": len(kept),
            "n_missing_features": missing_features,
            "n_missing_membership": missing_membership,
            "n_membership_len_mismatch": membership_len_mismatch,
            "membership_head": membership_available,
            "decode_modes": decode_modes,
            "primary_decode": primary_decode,
            "label": args.label,
            "smoke": bool(args.smoke),
        },
        "headline": {
            "numeric_count": primary_all,
            "all4_numeric_count": primary_all4,
            "all_final_count_exist": final_all_metrics,
            "all4_final_count_exist": final_all4_metrics,
            "train_prior": {
                "count_mode": count_mode,
                "exist_mode": exist_mode,
                "all_final_count_exist": _final_acc(final_rows, use_prior=True),
                "all4_final_count_exist": _final_acc(final_all4, use_prior=True),
            },
        },
        "membership": membership_metrics,
        "membership_sum_vs_gold": sum_metrics,
        "decode_comparison": decode_metrics,
        "filter_count": filter_strata,
        "relation_type": relation_strata,
        "acceptance": acceptance,
        "per_query": per_query,
        "notes": [
            "Read-only CPU diagnostics; no training, no data/model modification, no val-test.",
            "Membership P/R/F1 is object-level inclusion diagnostic, NOT conditional count exact.",
            "Count exact/within±1 are over conditional count queries; all4 = R all four capabilities.",
            "Smoke/label is set by the caller; do not interpret a smoke checkpoint as a 70% result.",
        ],
    }
    return result


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v * 100:.{digits}f}%"
    return str(v)


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_markdown(result: Mapping[str, Any], path: str | Path) -> None:
    mode = result.get("mode")
    lines: list[str] = []
    if mode == "e5-a06":
        h = result["headline"]
        lines.append("# 计数误差诊断：E5 A06 target（D-v2 reader，val-dev）")
        lines.append("")
        lines.append(f"- per_question: `{result['inputs']['per_question']}`")
        lines.append(f"- QA: `{result['inputs']['qa']}`; train prior: `{result['inputs']['qa_train']}`")
        lines.append(f"- numeric n={result['inputs']['n_numeric']}; all4 numeric n={result['inputs']['n_all4_numeric']}")
        lines.append("")
        lines.append("## 1. 头部数字")
        rows = []
        for name, m in (("numeric_count（全部 numeric）", h["numeric_count"]),
                        ("all4_numeric_count", h["all4_numeric_count"])):
            rows.append([name, m["n"], m["n_correct"], _fmt(m["exact"]), _fmt(m["within1"]), f"{m['mae']:.2f}", m["max_pred"], _fmt(m.get("train_prior_exact"))])
        rows.append(["all final count/exist", h["all_final_count_exist"]["n"], h["all_final_count_exist"]["n_correct"], _fmt(h["all_final_count_exist"]["exact"]), "n/a", "n/a", "n/a", _fmt(h["train_prior"]["all_final_count_exist"]["exact"])])
        rows.append(["all4 final count/exist", h["all4_final_count_exist"]["n"], h["all4_final_count_exist"]["n_correct"], _fmt(h["all4_final_count_exist"]["exact"]), "n/a", "n/a", "n/a", _fmt(h["train_prior"]["all4_final_count_exist"]["exact"])])
        lines.append(_table(["指标", "n", "correct", "exact", "within±1", "MAE (count)", "max pred", "train-prior exact"], rows))
        lines.append("")
        lines.append("训练先验：count mode=%s；exist mode=%s；numeric all=%s，all4 numeric=%s。" % (
            h["train_prior"]["count_mode"], h["train_prior"]["exist_mode"],
            _fmt(h["train_prior"]["numeric_count_exact"]), _fmt(h["train_prior"]["all4_numeric_count_exact"])))
        lines.append("")
        lines.append("## 2. 按 gold count 分层（all numeric / all4 numeric）")
        rows = []
        for k in list(GOLD_BUCKETS) + [">=2"]:
            for name, key in (("all", "all_numeric"), ("all4", "all4_numeric")):
                m = result["by_gold"][key].get(k)
                if m:
                    rows.append([k, name, m["n"], m["n_correct"], _fmt(m["exact"]), _fmt(m["within1"]), f"{m['mae']:.2f}", _fmt(m["train_prior_exact"])])
        lines.append(_table(["gold", "subset", "n", "correct", "exact", "within±1", "MAE (count)", "train-prior"], rows))
        lines.append("")
        lines.append("## 3. 预测值分布（all numeric）")
        dist = result["headline"]["numeric_count"]["pred_distribution"]
        lines.append(_table(["pred", "n"], [[k, dist.get(k, 0)] for k in [str(i) for i in range(11)]]))
        lines.append("")
        lines.append("## 4. 按 filter 数量分组（filter_* ops；all numeric）")
        rows = []
        for k in ["0-2", "3-5", "6-8", "9+"]:
            m = result["filter_count_buckets"]["all_numeric"].get(k)
            if m:
                rows.append([k, m["n"], _fmt(m["exact"]), _fmt(m["within1"]), _fmt(m["train_prior_exact"])])
        lines.append(_table(["filter_count", "n", "exact", "within±1", "train-prior"], rows))
        lines.append("")
        lines.append("## 5. 按 relation 类型（all numeric）")
        rows = []
        for k in REL_TYPES:
            m = result["relation_type"]["all_numeric"].get(k)
            if m:
                rows.append([k, m["n"], _fmt(m["exact"]), _fmt(m["within1"]), _fmt(m["train_prior_exact"])])
        lines.append(_table(["relation_type", "n", "exact", "within±1", "train-prior"], rows))
        lines.append("")
        lines.append("## 6. relate 方向（all numeric）")
        rows = []
        for k in RELDIR_TYPES:
            m = result["relate_direction"]["all_numeric"].get(k)
            if m:
                rows.append([k, m["n"], _fmt(m["exact"]), _fmt(m["within1"]), _fmt(m["train_prior_exact"])])
        lines.append(_table(["relate_direction", "n", "exact", "within±1", "train-prior"], rows))
        lines.append("")
        lines.append("> 说明：all numeric = per_question answer_type=number；all4 = R 为 color/shape/spatial/count；filter_count = 程序中的 filter_* 次数（color/shape/size/material）；relation_type 按关系函数归类，多个不同类型记 mixed；relate_direction 仅看 relate 的 value_inputs。train-prior = 用 qa_train 的多数 count=1 预测；因此其 exact = 该层 gold=1 的比例。")
    elif mode == "dv3":
        h = result["headline"]
        lines.append(f"# 计数误差诊断：D-v3（{result['inputs'].get('label') or 'val-dev'}）")
        lines.append("")
        lines.append(f"- checkpoint: `{result['inputs']['checkpoint']}`; features: `{result['inputs']['features']}`")
        lines.append(f"- queries: `{result['inputs']['queries']}`; membership: `{result['inputs']['membership']}`")
        lines.append(f"- kept queries={result['inputs']['n_kept_queries']}; feature images={result['inputs']['n_feature_images']}; membership_head={result['inputs']['membership_head']}; smoke={result['inputs']['smoke']}")
        lines.append("")
        if result["inputs"]["smoke"]:
            lines.append("> **SMOKE / 脚本自测**：不是正式 D-v3 结果；不得据此报 70% 或性能结论。")
            lines.append("")
        lines.append("## 1. 验收相关（两个 numeric 指标都报）")
        if result.get("acceptance"):
            a = result["acceptance"]
            lines.append(f"- 规则：{a['rule']}")
            lines.append(f"- numeric_count = {_fmt(a['numeric_count'])}；all4_numeric_count = {_fmt(a['all4_numeric_count'])}；threshold={a['threshold']}；**passed={a['passed']}**")
        else:
            lines.append("- 无可用 numeric 预测/计数指标；未判定。")
        lines.append("")
        lines.append("## 2. 头部数字（按 decode）")
        rows = []
        for mode, m in result["decode_comparison"].items():
            rows.append([mode, m["all_numeric"]["n"], m["all_numeric"]["n_correct"], _fmt(m["all_numeric"]["exact"]), _fmt(m["all_numeric"]["within1"]), _fmt(m["all4_numeric"]["exact"]), _fmt(m["all4_numeric"]["within1"])])
        lines.append(_table(["decode", "n numeric", "correct", "numeric exact", "numeric within±1", "all4 numeric exact", "all4 within±1"], rows))
        lines.append("")
        lines.append("## 3. 按 gold count 分层（primary decode=%s）" % result["inputs"].get("primary_decode"))
        rows = []
        for m in (result["decode_comparison"].get(result["inputs"].get("primary_decode")) or {}).get("by_gold", []):
            rows.append([m["gold"], m["n"], m["n_correct"], _fmt(m["exact"]), _fmt(m["within1"]), f"{m['mae']:.2f}", m["max_pred"]])
        lines.append(_table(["gold", "n", "correct", "exact", "within±1", "MAE (count)", "max pred"], rows))
        lines.append("")
        lines.append("## 4. 对象级 membership（诊断，不是 count exact）")
        mm = result.get("membership")
        if mm:
            lines.append(_table(["对象数", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "accuracy", "macro P", "macro R", "macro acc"],
                                [[mm["n_objects"], mm["tp"], mm["fp"], mm["fn"], mm["tn"], _fmt(mm["precision"]), _fmt(mm["recall"]), _fmt(mm["f1"]), _fmt(mm["accuracy"]), _fmt(mm["macro_precision"]), _fmt(mm["macro_recall"]), _fmt(mm["macro_accuracy"])]]))
        else:
            lines.append("- 无 membership 标签/head；未计算。")
        lines.append("")
        lines.append("## 5. 成员概率和 vs gold（count 行）")
        sm = result.get("membership_sum_vs_gold")
        if sm:
            lines.append(f"- overall n={sm['n']}；mean_sum_p={sm['mean_sum_p']:.4f}；MAE={sm['mean_abs_error']:.4f}；RMSE={sm['rmse']:.4f}；mean signed error={sm['mean_signed_error']:.4f}")
            rows = [[x["gold"], x["n"], f"{x['mean_sum_p']:.4f}", f"{x['mean_abs_error']:.4f}", f"{x['mean_signed_error']:.4f}"] for x in sm["by_gold"]]
            lines.append(_table(["gold", "n", "mean sum p", "mean |err|", "mean signed err"], rows))
        else:
            lines.append("- 无成员概率和（无 membership head/无可用行）。")
        lines.append("")
        lines.append("## 6. train-prior / final count-exist")
        tp = h["train_prior"]
        lines.append(f"- train prior: count mode={tp['count_mode']}；exist mode={tp['exist_mode']}；all final={_fmt(tp['all_final_count_exist']['exact'])}；all4 final={_fmt(tp['all4_final_count_exist']['exact'])}")
        lines.append(f"- 当前 all final={_fmt(h['all_final_count_exist']['exact'])}；all4 final={_fmt(h['all4_final_count_exist']['exact'])}")
        lines.append("")
        lines.append("> 说明：count exact/within±1 是条件计数题；membership P/R/F1 是逐对象 inclusion 的检测口径，不是 count exact；all4 = R 四能力齐全。")
    else:
        lines.append(f"# Unknown diagnostics mode: {mode}")
    lines.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _strip_per_query(result: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(result)
    out.pop("per_query", None)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Conditional count diagnostics: E5 A06 fixed analysis + D-v3 membership evaluation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e5 = sub.add_parser("e5-a06", help="Reproduce fixed E5 A06 numeric-count diagnostics")
    e5.add_argument("--per-question", default=str(ROOT / "results/count-v2/e5-A06-new-eval/per_question.jsonl"))
    e5.add_argument("--qa", default=str(ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"))
    e5.add_argument("--qa-train", default=str(ROOT / "datasets/derived/clevr_capability/qa_train.jsonl"))
    e5.add_argument("--out", default=str(ROOT / "temp_work/count-v2/diagnose_A06.json"))
    e5.add_argument("--md", default=str(ROOT / "temp_work/count-v2/diagnose_A06.md"))

    dv3 = sub.add_parser("dv3", help="D-v3 membership/count diagnostics on val-dev")
    dv3.add_argument("--checkpoint", required=True)
    dv3.add_argument("--features", required=True)
    dv3.add_argument("--queries", required=True)
    dv3.add_argument("--membership", default=None)
    dv3.add_argument("--train-queries", default=None)
    dv3.add_argument("--out", default=str(ROOT / "temp_work/count-v2/diagnose_Dv3.json"))
    dv3.add_argument("--md", default=str(ROOT / "temp_work/count-v2/diagnose_Dv3.md"))
    dv3.add_argument("--per-query-out", default=None)
    dv3.add_argument("--decode", default="round,threshold,mode", help="comma-separated decode modes")
    dv3.add_argument("--primary-decode", default="round")
    dv3.add_argument("--threshold", type=float, default=0.70, help="acceptance threshold for BOTH numeric metrics")
    dv3.add_argument("--batch-size", type=int, default=64)
    dv3.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    dv3.add_argument("--label", default="")
    dv3.add_argument("--smoke", action="store_true", help="mark this as smoke/script self-test only")
    dv3.add_argument("--print-summary", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "e5-a06":
        result = run_e5_a06(args)
    else:
        result = run_dv3(args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = _strip_per_query(result)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(result, args.md)
    if getattr(args, "per_query_out", None):
        with open(args.per_query_out, "w", encoding="utf-8") as f:
            for row in result.get("per_query", []):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    h = result["headline"]
    print(json.dumps({
        "mode": args.cmd,
        "out": str(out),
        "md": str(args.md),
        "numeric_count_exact": (h.get("numeric_count") or {}).get("exact"),
        "all4_numeric_count_exact": (h.get("all4_numeric_count") or {}).get("exact"),
        "within1": (h.get("numeric_count") or {}).get("within1"),
        "membership": result.get("membership"),
        "acceptance": result.get("acceptance"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
