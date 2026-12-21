#!/usr/bin/env python3
"""Extract object features for D-v2 (frozen E1 checkpoint + derived boxes)."""
from __future__ import annotations

import sys
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

from adtl.count_v2.features import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
