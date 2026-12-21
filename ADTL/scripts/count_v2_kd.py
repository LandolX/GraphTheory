#!/usr/bin/env python3
"""Count-capability KD from D-v2 teacher to an A target count reader (probe only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.count_v2.kd import kd_train  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="D-v2 -> A count KD on probe count/exist nodes")
    ap.add_argument("--teacher-checkpoint", required=True)
    ap.add_argument("--teacher-features", required=True)
    ap.add_argument("--student-features", required=True)
    ap.add_argument("--probe-queries", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--student-init", default=None)
    ap.add_argument("--val-queries", default=None)
    ap.add_argument("--val-features", default=None)
    ap.add_argument("--train-queries", default=None, help="for majority constants in val metrics")
    ap.add_argument("--membership-weight", type=float, default=0.0,
                    help="D-v3 dense object-membership KD weight (teacher must have membership head)")
    args = ap.parse_args(argv)
    result = kd_train(
        teacher_checkpoint=args.teacher_checkpoint,
        teacher_features=args.teacher_features,
        student_features=args.student_features,
        probe_queries_path=args.probe_queries,
        out_dir=args.out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
        seed=args.seed,
        device=args.device,
        student_init=args.student_init,
        val_queries_path=args.val_queries,
        val_features=args.val_features,
        train_queries_path=args.train_queries,
        membership_weight=args.membership_weight,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
