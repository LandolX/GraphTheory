#!/usr/bin/env python3
"""Build dense object-membership labels for count/exist queries (D-v3)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.count_v2.membership import write_membership  # noqa: E402

DEFAULT_DERIVED = ADTL_ROOT / "datasets/derived/clevr_capability/derived_boxes.jsonl"
DEFAULT_SPATIAL = ADTL_ROOT / "datasets/derived/clevr_capability/native_spatial.jsonl"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partition", default="native-train")
    ap.add_argument("--derived-boxes", default=str(DEFAULT_DERIVED))
    ap.add_argument("--native-spatial", default=str(DEFAULT_SPATIAL))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    summary = write_membership(
        args.queries, args.out,
        derived_boxes=args.derived_boxes, native_spatial=args.native_spatial,
        partition=args.partition, limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
