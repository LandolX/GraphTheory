#!/usr/bin/env python3
"""ADTL model fetcher.

Downloads the model snapshots registered in configs/model_registry.yaml from
either modelscope.cn (fast in CN) or hf-mirror.com, pins each repo to the
revision recorded in the registry, drops redundant duplicate weight formats
(when safetensors exists), verifies size + sha256, and writes a manifest.

Design notes
------------
* Pure stdlib + PyYAML. No huggingface_hub needed (hf CLI v1.19 cannot talk
  to hf-mirror's API revision endpoints; direct resolve URLs work).
* Files > CHUNK_THRESHOLD are split into 32 MB chunks downloaded by a small
  thread pool. Completed chunks are kept on disk (``<dest>.parts/``), so an
  interrupted download resumes where it stopped.
* Range requests are verified to return HTTP 206; if a server ignores Range
  the file falls back to a single streamed download.
* sha256 source of truth:
    - HF: tree entry ``lfs.oid`` when present; otherwise computed and recorded
      (small git blobs have no sha256 in the tree API).
    - ModelScope: ``Sha256`` field from the repo files API for every file.

Usage
-----
    python scripts/fetch_models.py --list
    python scripts/fetch_models.py --id A-color-small --manifest-out manifests/downloads/A-color-small.json
    python scripts/fetch_models.py --source modelscope --manifest-out manifests/agents/download_manifest_ms.json
    python scripts/fetch_models.py --source huggingface_mirror --manifest-out manifests/agents/download_manifest_hf.json
    python scripts/fetch_models.py --all --manifest-out manifests/downloads.json
    python scripts/fetch_models.py --all --check-only --manifest-out manifests/verify.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "model_registry.yaml"

CHUNK_THRESHOLD = 64 * 1024 * 1024
CHUNK_SIZE = 32 * 1024 * 1024
IO_BUF = 256 * 1024
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ADTL-fetch/1.0"

_print_lock = threading.Lock()
LOG_FH = None


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _print_lock:
        print(line, flush=True)
        if LOG_FH is not None:
            LOG_FH.write(line + "\n")
            LOG_FH.flush()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n:.1f}TB"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _headers(extra: dict | None = None) -> dict:
    h = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if extra:
        h.update(extra)
    return h


def _sleep_backoff(attempt: int, err: str = "") -> None:
    wait = min(2 ** min(attempt, 6), 60)
    if "429" in err:
        wait = max(wait, 30)
    log(f"    retry in {wait}s ({err[:160]})")
    time.sleep(wait)


def download_http_stream(url: str, dest: Path, expected_size: int, retries: int = 10) -> None:
    """Single-stream download with resume via Range, for files <= threshold."""
    tmp = dest.parent / (dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        if expected_size and have > expected_size:
            tmp.unlink()
            have = 0
        if expected_size and have == expected_size:
            break
        try:
            hdr = {"Range": f"bytes={have}-"} if have else {}
            req = urllib.request.Request(url, headers=_headers(hdr))
            with urllib.request.urlopen(req, timeout=90) as r:
                status = getattr(r, "status", 200)
                if status == 200 and have:
                    # server ignored Range -> restart cleanly
                    tmp.unlink(missing_ok=True)
                    have = 0
                elif status not in (200, 206):
                    raise IOError(f"HTTP {status}")
                mode = "ab" if have else "wb"
                with open(tmp, mode) as f:
                    while True:
                        buf = r.read(IO_BUF)
                        if not buf:
                            break
                        f.write(buf)
            got = tmp.stat().st_size
            if expected_size and got != expected_size:
                raise IOError(f"size mismatch: got {got}, expected {expected_size}")
            os.replace(tmp, dest)
            return
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            _sleep_backoff(attempt, str(e))
    if expected_size and tmp.exists() and tmp.stat().st_size == expected_size:
        os.replace(tmp, dest)
    elif not tmp.exists():
        raise IOError("download finished without data")


def _fetch_chunk(url: str, part: Path, start: int, end: int, retries: int = 12) -> None:
    expected = end - start + 1
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > expected:
            part.unlink()
            have = 0
        if have == expected:
            return
        try:
            hdr = {"Range": f"bytes={start + have}-{end}"}
            req = urllib.request.Request(url, headers=_headers(hdr))
            with urllib.request.urlopen(req, timeout=90) as r:
                status = getattr(r, "status", 200)
                if status != 206:
                    raise IOError(f"range request returned HTTP {status} (no 206)")
                mode = "ab" if have else "wb"
                with open(part, mode) as f:
                    while True:
                        buf = r.read(IO_BUF)
                        if not buf:
                            break
                        f.write(buf)
            if part.stat().st_size != expected:
                raise IOError(f"chunk size {part.stat().st_size} != {expected}")
            return
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            _sleep_backoff(attempt, str(e))


def download_chunked(url: str, dest: Path, expected_size: int, workers: int = 4, retries: int = 12) -> None:
    """Chunked + resumable download for large files."""
    parts_dir = dest.parent / (dest.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    n = (expected_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    tasks = []
    for i in range(n):
        s = i * CHUNK_SIZE
        e = min(s + CHUNK_SIZE, expected_size) - 1
        tasks.append((i, s, e, parts_dir / f"{i:05d}.part"))

    t0 = time.time()
    done_bytes = 0
    done_count = 0

    def work(t):
        i, s, e, p = t
        _fetch_chunk(url, p, s, e, retries=retries)
        return p.stat().st_size

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            got = fut.result()
            done_bytes += got
            done_count += 1
            if done_count == 1 or done_count == n or done_count % max(1, n // 10) == 0:
                el = max(time.time() - t0, 0.001)
                log(f"    chunk {done_count}/{n}  {human(done_bytes)}  {human(done_bytes / el)}/s")

    tmp = dest.parent / (dest.name + ".concat.tmp")
    h = hashlib.sha256()
    with open(tmp, "wb") as out:
        for i, s, e, p in tasks:
            with open(p, "rb") as inp:
                while True:
                    b = inp.read(8 * 1024 * 1024)
                    if not b:
                        break
                    h.update(b)
                    out.write(b)
    if tmp.stat().st_size != expected_size:
        tmp.unlink(missing_ok=True)
        raise IOError(f"concat size {tmp.stat().st_size} != {expected_size}")
    os.replace(tmp, dest)
    # clean up chunk parts after successful concat
    for _, _, _, p in tasks:
        p.unlink(missing_ok=True)
    try:
        parts_dir.rmdir()
    except OSError:
        pass


def download_file(url: str, dest: Path, size: int, expected_sha: str | None, workers: int = 4,
                  force: bool = False, check_only: bool = False) -> dict:
    """Return a per-file record. Raises on failure."""
    rec = {
        "path": str(dest.relative_to(ROOT)) if dest.is_relative_to(ROOT) else str(dest),
        "size_expected": size,
        "sha256_expected": expected_sha,
        "sha256": None,
        "size_actual": None,
        "verified": False,
        "skipped": False,
        "error": None,
    }
    if check_only:
        if not dest.exists():
            rec["error"] = "missing"
            return rec
        rec["size_actual"] = dest.stat().st_size
        rec["sha256"] = sha256_file(dest)
        rec["verified"] = (rec["size_actual"] == size) and (expected_sha is None or rec["sha256"] == expected_sha)
        if not rec["verified"]:
            rec["error"] = "size or sha256 mismatch"
        return rec

    # skip if already good
    if dest.exists() and not force:
        if dest.stat().st_size == size:
            if expected_sha is None:
                rec.update(size_actual=size, sha256=sha256_file(dest), verified=True, skipped=True)
                return rec
            got = sha256_file(dest)
            if got == expected_sha:
                rec.update(size_actual=size, sha256=got, verified=True, skipped=True)
                return rec
        log(f"  existing file invalid, re-downloading: {dest.name}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    # remove stale partial concat/stream markers
    for stale in (dest.parent / (dest.name + ".part"), dest.parent / (dest.name + ".concat.tmp")):
        if stale.exists():
            stale.unlink()

    last_err = None
    for attempt in range(1, 4):
        try:
            if size > CHUNK_THRESHOLD:
                download_chunked(url, dest, size, workers=workers)
            else:
                download_http_stream(url, dest, size)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            log(f"  attempt {attempt} failed: {e}")
            if attempt < 3:
                _sleep_backoff(attempt, str(e) + " (file-level)")
    else:
        rec["error"] = str(last_err)
        return rec

    rec["size_actual"] = dest.stat().st_size
    rec["sha256"] = sha256_file(dest)
    ok = rec["size_actual"] == size and (expected_sha is None or rec["sha256"] == expected_sha)
    rec["verified"] = ok
    if not ok:
        rec["error"] = f"verification failed: size {rec['size_actual']}/{size}, sha {rec['sha256'][:12]} vs {str(expected_sha)[:12]}"
    return rec


def build_file_plan(meta: dict, tree: dict, policy: dict) -> tuple[list[dict], list[dict]]:
    files = tree["files"]
    paths = {f["path"] for f in files}
    has_safetensors = "model.safetensors" in paths
    dropped = []
    plan = []
    drop_policy = policy.get("drop_duplicate_formats_when_safetensors_exists", {})
    basenames = set(drop_policy.get("basenames", []))
    prefixes = tuple(drop_policy.get("path_prefixes", []))
    for f in files:
        p = f["path"]
        if f.get("type", "file") != "file":
            continue  # directories are not listed by HF recursive tree; MS lists files only
        if has_safetensors:
            if os.path.basename(p) in basenames:
                dropped.append({"path": p, "reason": "duplicate weight format (safetensors kept)"})
                continue
            if p.startswith(prefixes):
                dropped.append({"path": p, "reason": "duplicate weight format prefix (safetensors kept)"})
                continue
        size = f.get("size", 0)
        sha = f.get("sha256") or ((f.get("lfs") or {}).get("oid"))
        # ModelScope resolves per-file commits; HF uses the model-level commit.
        src_rev = f.get("revision") or meta["revision"]
        plan.append({"path": p, "size": size, "sha256": sha, "source_revision": src_rev})
    return plan, dropped


def entry_url(meta: dict, f: dict, endpoints: dict) -> str:
    src = meta["source"]
    path = f["path"]
    rev = f.get("source_revision") or meta["revision"]
    qpath = urllib.parse.quote(path, safe="/")
    if src == "modelscope":
        base = endpoints["modelscope"].rstrip("/")
        return f"{base}/models/{meta['repo']}/resolve/{rev}/{qpath}"
    if src == "huggingface_mirror":
        base = endpoints["huggingface_mirror"].rstrip("/")
        # HF file URLs have no /models/ prefix; dataset repos use /datasets/.
        if meta.get("kind") == "dataset":
            return f"{base}/datasets/{meta['repo']}/resolve/{rev}/{qpath}"
        return f"{base}/{meta['repo']}/resolve/{rev}/{qpath}"
    raise ValueError(f"unknown source {src}")


def main() -> int:
    global LOG_FH
    ap = argparse.ArgumentParser(description="ADTL model fetcher", formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--id", action="append", default=[], help="model id to fetch (repeatable)")
    ap.add_argument("--source", choices=["modelscope", "huggingface_mirror"], help="only models of this source")
    ap.add_argument(
        "--group",
        choices=["agents", "reference_agents", "initializers", "slm", "deps", "datasets"],
        help="only this section (agents is kept as an alias for reference_agents; the new cluster agents are plans, not downloadable final weights)",
    )
    ap.add_argument("--all", action="store_true", help="all registry entries (default if no filter)")
    ap.add_argument("--list", action="store_true", help="list registry ids and exit")
    ap.add_argument("--check-only", action="store_true", help="only verify existing local files")
    ap.add_argument("--force", action="store_true", help="re-download even if local file verifies")
    ap.add_argument("--workers", type=int, default=4, help="chunk download workers")
    ap.add_argument("--manifest-out", default=None, help="combined manifest path (relative to ADTL root or absolute)")
    ap.add_argument("--per-model-dir", default=None, help="optional dir for per-model manifests")
    ap.add_argument("--log-file", default=None)
    args = ap.parse_args()

    reg = yaml.safe_load(open(args.registry, encoding="utf-8"))
    endpoints = reg["endpoints"]
    policy = reg.get("download_policy", {})

    entries = []
    # Only sections with downloadable/inspectable snapshots. The new cluster
    # agents (top-level ``agents``) are plans whose final weights are produced
    # on GPU; they point to initializer/reference assets.
    for sec in ("reference_agents", "initializers", "slm", "deps", "datasets"):
        for m in reg.get(sec, []):
            m = dict(m)
            m["_section"] = sec
            entries.append(m)

    if args.list:
        for m in entries:
            print(f"{m['id']:32s} {m['source']:18s} {m['repo']:45s} {m['local_dir']}")
        print("\nCluster nodes (plan; final weights pending GPU training):")
        for n in reg.get("agents", []):
            init = n.get("init", {})
            print(f"{n['id']:32s} init={init.get('kind')}:{init.get('id')} params_backbone={n.get('params_backbone_m')}M")
        return 0

    group_filter = "reference_agents" if args.group == "agents" else args.group
    if args.all or not (args.id or args.source or args.group):
        sel = entries
    else:
        # filters combine with AND (--id takes precedence as an explicit allow-list)
        sel = []
        for m in entries:
            if args.id:
                ok = m["id"] in args.id
            else:
                ok = True
                if args.source:
                    ok = ok and m["source"] == args.source
                if group_filter:
                    ok = ok and m["_section"] == group_filter
            if ok:
                sel.append(m)
        # preserve registry order, de-dup
        seen = set()
        uniq = []
        for m in sel:
            if m["id"] not in seen:
                uniq.append(m)
                seen.add(m["id"])
        sel = uniq

    if args.log_file:
        lp = Path(args.log_file)
        if not lp.is_absolute():
            lp = ROOT / lp
        lp.parent.mkdir(parents=True, exist_ok=True)
        LOG_FH = open(lp, "a", encoding="utf-8")

    log(f"ADTL fetch: {len(sel)} models, workers={args.workers}, check_only={args.check_only}")
    manifest = {
        "schema_version": 1,
        "generated_at": utcnow(),
        "root": str(ROOT),
        "check_only": args.check_only,
        "models": [],
    }
    failures = []
    for meta in sel:
        mid = meta["id"]
        log(f"=== {mid}  [{meta['source']}]  {meta['repo']}")
        tree_path = ROOT / meta["tree"]
        tree = json.load(open(tree_path, encoding="utf-8"))
        # consistency check: registry revision vs cached tree revision
        if tree.get("revision") and tree["revision"] != meta["revision"]:
            log(f"  WARNING: registry revision {meta['revision'][:12]} != tree revision {tree['revision'][:12]}")
        plan, dropped = build_file_plan(meta, tree, policy)
        local_dir = ROOT / meta["local_dir"]
        local_dir.mkdir(parents=True, exist_ok=True)
        recs = []
        t0 = time.time()
        for i, f in enumerate(plan, 1):
            dest = local_dir / f["path"]
            url = entry_url(meta, f, endpoints)
            try:
                rec = download_file(url, dest, f["size"], f["sha256"], workers=args.workers,
                                    force=args.force, check_only=args.check_only)
            except Exception as e:  # noqa: BLE001
                rec = {"path": f["path"], "size_expected": f["size"], "sha256_expected": f["sha256"],
                       "sha256": None, "size_actual": None, "verified": False, "skipped": False,
                       "error": str(e)}
            rec["url"] = url
            rec["source_revision"] = f.get("source_revision")
            recs.append(rec)
            state = "OK" if rec["verified"] else "FAIL"
            extra = " (cached)" if rec["skipped"] else ""
            log(f"  [{i}/{len(plan)}] {state} {f['path']} {human(f['size'])}{extra}")
        ok_files = sum(1 for r in recs if r["verified"])
        total_bytes = sum(r["size_expected"] for r in recs)
        all_ok = ok_files == len(recs)
        status = "complete" if all_ok else "failed"
        if not all_ok:
            failures.append(mid)
        model_rec = {
            "id": mid,
            "section": meta["_section"],
            "group": meta.get("group"),
            "domain": meta.get("domain"),
            "scale": meta.get("scale"),
            "alias": meta.get("alias"),
            "repo": meta["repo"],
            "source": meta["source"],
            "revision": meta["revision"],
            "license": meta.get("license"),
            "local_dir": meta["local_dir"],
            "status": status,
            "files_ok": ok_files,
            "files_total": len(recs),
            "bytes_total": total_bytes,
            "elapsed_s": round(time.time() - t0, 1),
            "dropped": dropped,
            "files": recs,
        }
        manifest["models"].append(model_rec)
        log(f"--- {mid}: {status} ({ok_files}/{len(recs)} files, {human(total_bytes)}) in {model_rec['elapsed_s']}s")
        if args.per_model_dir:
            pd = Path(args.per_model_dir)
            if not pd.is_absolute():
                pd = ROOT / pd
            pd.mkdir(parents=True, exist_ok=True)
            (pd / f"{mid}.json").write_text(json.dumps(model_rec, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest["summary"] = {
        "models_total": len(sel),
        "models_complete": sum(1 for m in manifest["models"] if m["status"] == "complete"),
        "models_failed": failures,
        "files_total": sum(m["files_total"] for m in manifest["models"]),
        "files_ok": sum(m["files_ok"] for m in manifest["models"]),
        "bytes_total": sum(m["bytes_total"] for m in manifest["models"]),
    }
    out = Path(args.manifest_out) if args.manifest_out else ROOT / "manifests" / "downloads.json"
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"manifest written: {out}")
    log(f"SUMMARY: {manifest['summary']}")
    if LOG_FH:
        LOG_FH.close()
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
