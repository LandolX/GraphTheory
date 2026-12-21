#!/usr/bin/env python3
"""Train D-v2 object-conditioned count reader (Phase 0; precomputed features)."""
from __future__ import annotations

import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.count_v2.train import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
