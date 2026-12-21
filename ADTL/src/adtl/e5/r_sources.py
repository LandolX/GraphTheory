"""E5 的 R(t) 来源：QA 的 oracle R，或 SLM 解析缓存（scripts/parse_tasks.py）。

- ``r_source="oracle"``：直接使用 QA 行里的 ``R``（CLEVR 程序能力集合）。
- ``r_source="slm"``：读取 ``parse_tasks.py`` 的输出 JSONL，只取每条记录的
  ``pred_caps``（SLM 解析出的能力集合）作为有效 R；**不静默回退到 oracle**：
  - 缓存缺该 id → 计 ``n_missing_id``，该题按“无 R”处理；
  - 缓存有 id 但没有可解析 JSON → 计 ``n_json_not_parsed``，按无 R；
  - JSON 存在但 v0 契约非法（``contract_valid=false`` / ``validation_errors``
    非空 / ``pred_caps`` 含未知能力）→ 计 ``n_contract_invalid``，按无 R；
  - 契约合法但能力集合为空 → 计 ``n_empty_R``，按无 R。
  
“无 R”的题不进入 P-A composite 的 S(t) 定义（在 metrics 的 ``n_no_R`` 汇报）；
单专家/P-B 的可执行性不依赖 R，仍会执行，但分组键为 ``<no-R>``。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .protocols import CAPABILITY_ORDER

_CAPS = tuple(CAPABILITY_ORDER)


def load_slm_cache(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """读取 parse_tasks.py 的解析缓存 JSONL，按 id 索引（重复 id 后者覆盖并计数）。"""
    rows: dict[str, dict[str, Any]] = {}
    n_rows = 0
    n_dup = 0
    n_no_id = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            n_rows += 1
            qid = row.get("id")
            if qid is None:
                n_no_id += 1
                continue
            qid = str(qid)
            if qid in rows:
                n_dup += 1
            rows[qid] = row
    return rows, {
        "cache_file": str(path),
        "cache_rows": n_rows,
        "cache_unique_ids": len(rows),
        "cache_duplicate_ids": n_dup,
        "cache_rows_without_id": n_no_id,
    }


def build_r_lookup(
    qa_records: Sequence[Mapping[str, Any]],
    r_source: str = "oracle",
    slm_parse_path: str | Path | None = None,
) -> tuple[dict[str, list[str] | None] | None, dict[str, Any]]:
    """返回 ``(r_map, stats)``。

    ``oracle`` 时 ``r_map`` 为 None（由 evaluate 直接读 QA.R）；``slm`` 时 ``r_map``
    覆盖所有 QA id（值为能力列表或 None=无 R）。
    """
    n = len(qa_records)
    if r_source == "oracle":
        n_with = sum(1 for rec in qa_records if rec.get("R"))
        return None, {
            "source": "oracle",
            "n_questions": n,
            "n_with_R": n_with,
            "n_no_R": n - n_with,
            "note": "R(t) from QA oracle program capabilities (CLEVR program functions); not SLM parsed.",
        }
    if r_source != "slm":
        raise ValueError(f"unsupported r_source {r_source!r} (expected 'oracle' or 'slm')")
    if slm_parse_path is None:
        raise ValueError("r_source='slm' requires slm_parse_path")

    cache, cache_stats = load_slm_cache(slm_parse_path)
    r_map: dict[str, list[str] | None] = {}
    stats: dict[str, Any] = {
        "source": "slm",
        **cache_stats,
        "n_questions": n,
        "n_matched": 0,
        "n_missing_id": 0,
        "n_json_not_parsed": 0,
        "n_contract_invalid": 0,
        "n_empty_R": 0,
        "n_used": 0,
        "n_no_R": 0,
        "n_r_mismatch_vs_oracle": 0,
        "r_mismatch_examples": [],
        "note": (
            "R(t) from SLM parse cache pred_caps (contract-valid only); "
            "missing/invalid/no-parse = no R, never silently falls back to oracle R."
        ),
    }

    for rec in qa_records:
        qa_id = str(rec.get("id"))
        row = cache.get(qa_id)
        if row is None:
            stats["n_missing_id"] += 1
            stats["n_no_R"] += 1
            r_map[qa_id] = None
            continue
        stats["n_matched"] += 1
        parsed = row.get("parsed")
        json_ok = row.get("json_parsed")
        if parsed is None or json_ok is False:
            stats["n_json_not_parsed"] += 1
            stats["n_no_R"] += 1
            r_map[qa_id] = None
            continue
        validation_errors = row.get("validation_errors") or []
        contract_valid = row.get("contract_valid")
        if contract_valid is not True or validation_errors:
            stats["n_contract_invalid"] += 1
            stats["n_no_R"] += 1
            r_map[qa_id] = None
            continue
        pred_caps = row.get("pred_caps")
        if pred_caps is None and isinstance(parsed, dict):
            pred_caps = parsed.get("required_capabilities")
        if not isinstance(pred_caps, (list, tuple)):
            stats["n_contract_invalid"] += 1
            stats["n_no_R"] += 1
            r_map[qa_id] = None
            continue
        unknown = [c for c in pred_caps if c not in _CAPS]
        if unknown:
            stats["n_contract_invalid"] += 1
            stats["n_no_R"] += 1
            r_map[qa_id] = None
            continue
        caps = [c for c in _CAPS if c in pred_caps]
        if not caps:
            stats["n_empty_R"] += 1
            stats["n_no_R"] += 1
            r_map[qa_id] = None
            continue
        r_map[qa_id] = caps
        stats["n_used"] += 1
        oracle_R = sorted(str(c) for c in (rec.get("R") or []))
        if sorted(caps) != oracle_R:
            stats["n_r_mismatch_vs_oracle"] += 1
            if len(stats["r_mismatch_examples"]) < 5:
                stats["r_mismatch_examples"].append(
                    {"id": qa_id, "slm_R": caps, "oracle_R": oracle_R}
                )
    return r_map, stats


def effective_R(
    rec: Mapping[str, Any],
    r_source: str = "oracle",
    r_map: Mapping[str, Sequence[str] | None] | None = None,
) -> list[str] | None:
    """返回该题实际使用的 R（oracle）或 SLM R；无 R 返回 None。"""
    if r_source == "oracle":
        R = list(rec.get("R") or [])
        return R if R else None
    if r_source == "slm":
        if r_map is None:
            return None
        R = r_map.get(str(rec.get("id")))
        return list(R) if R else None
    raise ValueError(f"unsupported r_source {r_source!r}")
