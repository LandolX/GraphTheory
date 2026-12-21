#!/usr/bin/env python3
"""E6 ablation orchestration: build/validate the run manifest; default dry-run.

* Default: build the manifest, audit every script's real ``--help`` flags,
  validate every command, write ``ablation_manifest.json``; nothing executes.
* ``--execute``: run ready entries serially (in manifest order), skipping
  entries whose prerequisites are missing, recording per-entry state in
  ``ablation_state.json`` and logs in ``logs/e6-ablation/``; resumable
  (done entries are skipped unless ``--force``).
* Blocked/pending entries (E3 CLI not landed, direction/matching/… not
  implemented, val-test final-only) are never run as part of ablations.

Examples
--------
    .venv/bin/python scripts/run_ablations.py --help
    .venv/bin/python scripts/run_ablations.py
    .venv/bin/python scripts/run_ablations.py --execute --only E4-ppo-s0
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adtl.analysis import ablation as AB  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="E6 ablation manifest builder + serial/resumable runner (default dry-run).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", choices=AB.PROFILE_NAMES, default="main", help="main = GPU formal-run profile; smoke = smoke-sized budgets (tests only)")
    p.add_argument("--manifest", default=None, help="Manifest path (default: results/e6-smoke/ablation_manifest.json for main; ablation_manifest_smoke.json for smoke)")
    p.add_argument("--state", default=None, help="State JSON (default: alongside manifest)")
    p.add_argument("--log-dir", default=str(ROOT / "logs" / "e6-ablation"))
    p.add_argument("--results-root", default=AB.DEFAULT_RESULTS_ROOT, help="Results root referenced by commands (default: results)")
    p.add_argument("--python", default=sys.executable, help="Python interpreter used in generated commands")
    p.add_argument("--seeds", default="0,1,2", help="Comma-separated seeds for the matrix (default 0,1,2; use 0,1,2,3,4 to extend)")
    p.add_argument("--no-final", action="store_true", help="Exclude final val-test entries from the manifest")
    p.add_argument("--execute", action="store_true", help="Actually run ready entries (default: dry-run only)")
    p.add_argument("--include-optional", action="store_true", help="Allow tier=optional entries (e.g. E1 seed robustness) during --execute")
    p.add_argument("--only", action="append", default=None, help="Run only these entry ids (repeatable)")
    p.add_argument("--force", action="store_true", help="Re-run entries whose state is done")
    p.add_argument("--timeout", type=float, default=None, help="Per-entry timeout seconds")
    p.add_argument("--max-entries", type=int, default=None, help="Stop after N executed entries")
    p.add_argument("--quiet", action="store_true")
    return p


def _print_manifest_summary(manifest: dict) -> None:
    print("E6 ablation manifest (dry-run)" if not manifest.get("dry_run") else "E6 ablation manifest")
    print(f"  manifest      : {manifest.get('manifest_path', '(not written)')}")
    print(f"  profile       : {manifest.get('profile')}")
    print(f"  matrix        : {manifest.get('matrix_version')}  seeds={manifest.get('seeds')}")
    print(f"  results root  : {manifest.get('results_root')}")
    s = manifest["summary"]
    print(f"  entries       : {s['total']} total | ready={s.get('ready', 0)} blocked={s.get('blocked', 0)} pending={s.get('pending', 0)}")
    tiers = manifest.get("tier_totals") or {}
    if tiers:
        print("  tiers         : " + ", ".join(f"{k}={v}" for k, v in sorted(tiers.items())))
    print("  by dimension  :")
    for dim, c in sorted(manifest.get("summary_by_dimension", {}).items()):
        print(f"    - {dim:24s} total={c['total']:3d} ready={c.get('ready', 0):3d} blocked={c.get('blocked', 0):3d} pending={c.get('pending', 0):3d}")
    blocked = [e for e in manifest["entries"] if e["status"] == "blocked"]
    pend = [e for e in manifest["entries"] if e["status"] == "pending"]
    if blocked:
        print("  blocked ids   : " + ", ".join(e["id"] for e in blocked[:12]) + (" ..." if len(blocked) > 12 else ""))
        reasons: dict[str, int] = {}
        for e in blocked:
            r = (e.get("blocked_reason") or "?").split(":")[0]
            reasons[r] = reasons.get(r, 0) + 1
        print("  blocked reasons: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())))
    if pend:
        print("  pending ids   : " + ", ".join(e["id"] for e in pend))
    final_only = [e for e in manifest["entries"] if e.get("final_only")]
    if final_only:
        print("  final_only    : " + ", ".join(e["id"] for e in final_only))
    missing_prereq = sum(1 for e in manifest["entries"] if e["status"] == "ready" and e.get("prerequisites_missing"))
    if missing_prereq:
        print(f"  ready entries with missing prerequisites now: {missing_prereq} (checked again before --execute)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if args.manifest is None:
        mname = "ablation_manifest.json" if args.profile == "main" else "ablation_manifest_smoke.json"
        args.manifest = str(ROOT / "results" / "e6-smoke" / mname)
    manifest = AB.build_matrix(
        ROOT,
        python=args.python,
        results_root=args.results_root,
        seeds=seeds,
        include_final=not args.no_final,
        profile=args.profile,
    )
    mpath = Path(args.manifest)
    manifest["manifest_path"] = mpath.as_posix() if mpath.is_absolute() else str(mpath)
    AB.write_manifest(manifest, mpath)
    manifest["manifest_path"] = str(mpath)
    _print_manifest_summary(manifest)
    if not args.execute:
        print("  mode          : DRY-RUN (nothing executed; use --execute to run ready entries)")
        if args.only:
            print("  note          : --only is only used with --execute")
        return 0
    # ---- execute ----
    state_path = args.state or str(mpath.parent / "ablation_state.json")
    run_entries = list(manifest["entries"])
    if args.only:
        only_set = set(args.only)
        run_entries = [e for e in run_entries if e["id"] in only_set or e.get("tier") == "core" or args.include_optional]
    else:
        run_entries = [e for e in run_entries if e.get("tier") == "core" or args.include_optional]
    ready = [e for e in run_entries if e["status"] == "ready"]
    if not ready:
        print("ERROR: no ready entries to execute (manifest has blocked/pending entries only)", file=sys.stderr)
        return 2
    print(f"  mode          : EXECUTE ({len(ready)} ready; tier filter={'all' if args.include_optional else 'core'}; state={state_path})")
    if args.only:
        print(f"  only          : {', '.join(args.only)}")
    state = AB.execute_entries(
        run_entries,
        root=ROOT,
        state_path=state_path,
        log_dir=args.log_dir,
        only=args.only,
        force=args.force,
        timeout=args.timeout,
        max_entries=args.max_entries,
    )
    entries = state.get("entries", {})
    counts: dict[str, int] = {}
    for e in entries.values():
        counts[e.get("status", "?")] = counts.get(e.get("status", "?"), 0) + 1
    print("  state summary : " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    log = Path(args.log_dir) / f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        f"# {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        f"manifest={mpath}\nstate={state_path}\n"
        f"summary={counts}\n",
        encoding="utf-8",
    )
    failed = [k for k, v in entries.items() if v.get("status") == "failed"]
    if failed:
        print("  failed ids    : " + ", ".join(sorted(failed)[:20]))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
