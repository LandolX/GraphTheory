"""D-v3 dense object-membership labels for count/exist queries.

Training-only supervision: for each final count/exist question, execute its
program over the CLEVR scene graph (GT attributes + scene relationships) and
record which object indices belong to the final queried set.  At inference the
reader still receives only frozen object features + derived boxes + program;
no object attributes or membership labels are inputs.  QA answers and locked
splits are not modified.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ..e5.oracle import GTOracleProvider, evidence_from_record, load_gt_tables
from ..e5.program_executor import ExecutionError, ProgramExecutor

ALLOWED_PARTITIONS = ("native-train", "val-dev")


def build_membership_records(
    queries: Sequence[Mapping],
    *,
    derived_boxes: str | Path,
    native_spatial: str | Path,
    partition: str,
) -> list[dict]:
    """Return one membership row per count/exist query (aligned to object order)."""
    if partition not in ALLOWED_PARTITIONS:
        raise ValueError(f"membership labels only allowed for {ALLOWED_PARTITIONS}, got {partition!r}")
    tables, records = load_gt_tables(
        derived_boxes, native_spatial, partition=partition,
    )
    provider = GTOracleProvider(tables)
    executor = ProgramExecutor(provider, count_source="set")
    out: list[dict] = []
    skipped = 0
    mismatches = 0
    for q in queries:
        if q.get("partition") != partition or q.get("op") not in ("count", "exist"):
            continue
        image_index = int(q["image_index"])
        record = records.get(image_index)
        if record is None:
            skipped += 1
            continue
        program = q["program"]
        try:
            result = executor.execute(program, evidence_from_record(record), qa_id=str(q["qid"]), keep_trace=True)
        except ExecutionError as exc:
            skipped += 1
            continue
        # The final node's input set is the queried object set (count/exist).
        input_node = int(program[-1]["inputs"][0])
        members = result.trace.get(input_node) if result.trace else None
        n_objects = len(record.get("objects") or [])
        bits = [0] * n_objects
        for idx in (members or []):
            if 0 <= int(idx) < n_objects:
                bits[int(idx)] = 1
        # Validate the symbolic execution against the existing QA answer (sanity only).
        if q["op"] == "count":
            matches = int(result.raw_value) == int(q["label"])
        else:
            matches = bool(result.raw_value) == bool(int(q["label"]))
        mismatches += 0 if matches else 1
        out.append({
            "qid": str(q["qid"]),
            "image_key": q["image_key"],
            "partition": partition,
            "image_index": image_index,
            "n_objects": n_objects,
            "membership": bits,
        })
    print(f"[membership] partition={partition} queries={len(queries)} rows={len(out)} "
          f"skipped={skipped} answer_mismatches={mismatches}", flush=True)
    return out


def write_membership(
    queries_path: str | Path,
    out_path: str | Path,
    *,
    derived_boxes: str | Path,
    native_spatial: str | Path,
    partition: str,
    limit: int = 0,
) -> dict:
    queries = [json.loads(line) for line in open(queries_path, "r", encoding="utf-8") if line.strip()]
    if limit:
        queries = queries[: int(limit)]
    rows = build_membership_records(
        queries, derived_boxes=derived_boxes, native_spatial=native_spatial, partition=partition,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema_version": 1,
        "stage": "count_v3_membership_labels",
        "partition": partition,
        "queries": len(queries),
        "rows": len(rows),
        "source": "QA programs executed over CLEVR scene graph object attributes + relationships",
        "note": "training-only labels; no object attributes or membership labels are model inputs",
    }
    Path(str(out_path) + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
