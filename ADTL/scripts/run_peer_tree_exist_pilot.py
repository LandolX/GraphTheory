#!/usr/bin/env python3
"""Run the Budgeted Evidence Tree pilot in existence mode.

The capability set is color / shape / spatial / existence (the archived count
pilot stays the package default).  This wrapper sets the capability mode before
importing any peer_tree module, then delegates to the existing pilot.  Defaults:
reliability profile ``exist_measured`` and output ``results/peer-tree-exist/seed<seed>``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["ADTL_PEER_TREE_CAPSET"] = "exist"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

if "--reliability-profile" not in sys.argv:
    sys.argv += ["--reliability-profile", "exist_measured"]
if "--out" not in sys.argv:
    seed = "0"
    if "--seed" in sys.argv:
        i = sys.argv.index("--seed")
        if i + 1 < len(sys.argv):
            seed = sys.argv[i + 1]
    sys.argv += ["--out", f"results/peer-tree-exist/seed{seed}"]

from run_peer_tree_pilot import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
