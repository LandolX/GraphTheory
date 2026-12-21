#!/usr/bin/env python3
"""Build D-v2 Phase-0 conditional count queries (train=native-train, eval=val-dev, KD=probe).

No data files are modified; val-test is never read.
Example smoke:
  .venv/bin/python scripts/count_v2_build_queries.py --out-dir temp_work/count-v2/queries-smoke \
      --train-image-limit 24 --val-image-limit 16 --probe-image-limit 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.count_v2.data import write_queries  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build D-v2 conditional count queries")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-image-limit", type=int, default=0, help="only first N native-train images (0=all)")
    ap.add_argument("--val-image-limit", type=int, default=0, help="only first N val-dev images (0=all)")
    ap.add_argument("--probe-image-limit", type=int, default=0, help="only first N probe images (0=all)")
    ap.add_argument("--include-augmented", action="store_true", help="optional ablation: include native_count augmented rows (default: QA final count/exist only)")
    args = ap.parse_args(argv)
    meta = write_queries(
        args.out_dir,
        train_image_limit=args.train_image_limit or None,
        val_image_limit=args.val_image_limit or None,
        probe_image_limit=args.probe_image_limit or None,
        include_augmented=bool(args.include_augmented),
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
