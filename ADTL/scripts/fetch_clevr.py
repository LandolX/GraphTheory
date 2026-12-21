#!/usr/bin/env python3
"""Fetch official CLEVR / CLEVR-CoGenT archives with resumable parallel ranges.

Usage:
  .venv/bin/python scripts/fetch_clevr.py --which full --workers 4
  .venv/bin/python scripts/fetch_clevr.py --which cogent_no_images

Notes
- Official archives have no published SHA256; this script records the SHA256 it
  computes into `<archive>.sha256` for later manifest / reproducibility use.
- Does not extract by default; extraction is a separate, explicit step.
- Full CLEVR: ~19.0 GB; CoGenT: ~24.7 GB; no-image annotation zips: ~0.09/0.11 GB.
- The script is safe to re-run: finished archives are skipped by size; partial
  range files are resumed.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]  # ADTL project root
BASE = "https://dl.fbaipublicfiles.com/clevr"
TARGETS = {
    "full": (f"{BASE}/CLEVR_v1.0.zip", ROOT / "datasets/clevr/CLEVR_v1.0.zip"),
    "no_images": (f"{BASE}/CLEVR_v1.0_no_images.zip", ROOT / "datasets/clevr/CLEVR_v1.0_no_images.zip"),
    "cogent": (f"{BASE}/CLEVR_CoGenT_v1.0.zip", ROOT / "datasets/cogent/CLEVR_CoGenT_v1.0.zip"),
    "cogent_no_images": (f"{BASE}/CLEVR_CoGenT_v1.0_no_images.zip", ROOT / "datasets/cogent/CLEVR_CoGenT_v1.0_no_images.zip"),
}

_lock = threading.Lock()
_done = 0


def head_size(url: str) -> int:
    r = requests.head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    n = int(r.headers["Content-Length"])
    if n <= 0:
        raise RuntimeError(f"bad content-length for {url}")
    return n


def fetch_part(url: str, path: Path, start: int, end: int, chunk: int = 8 << 20) -> None:
    """Download [start, end] inclusive, resuming from current file size."""
    global _done
    expected = end - start + 1
    while True:
        have = path.stat().st_size if path.exists() else 0
        if have >= expected:
            if have > expected:
                raise RuntimeError(f"part too large: {path} ({have} > {expected})")
            return
        headers = {"Range": f"bytes={start + have}-{end}"}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code} for range {start + have}-{end}")
                mode = "ab" if have else "wb"
                with open(path, mode) as f:
                    for block in r.iter_content(chunk_size=chunk):
                        if not block:
                            continue
                        f.write(block)
                        with _lock:
                            _done += len(block)
        except Exception as e:  # noqa: BLE001
            print(f"[retry] {path.name}: {type(e).__name__}: {e}", flush=True)
            time.sleep(3)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=sorted(TARGETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    url, final = TARGETS[args.which]
    if args.out is not None:
        final = args.out / final.name
    final.parent.mkdir(parents=True, exist_ok=True)
    total = head_size(url)
    print(f"target={args.which} url={url}\nbytes={total:,} -> {final}", flush=True)

    if final.exists() and final.stat().st_size == total:
        print(f"already complete: {final}", flush=True)
    else:
        if final.exists():
            print(f"size mismatch on existing final ({final.stat().st_size}); removing", flush=True)
            final.unlink()
        parts_dir = final.parent / f".{final.name}.parts"
        parts_dir.mkdir(exist_ok=True)
        n = max(1, min(args.workers, 16))
        size = total // n
        ranges = []
        for i in range(n):
            s = i * size
            e = total - 1 if i == n - 1 else (i + 1) * size - 1
            ranges.append((i, s, e))
        threads = []
        for i, s, e in ranges:
            p = parts_dir / f"part{i:02d}"
            t = threading.Thread(target=fetch_part, args=(url, p, s, e), daemon=True)
            t.start()
            threads.append(t)
        t0 = time.time()
        while any(t.is_alive() for t in threads):
            time.sleep(30)
            el = time.time() - t0
            rate = _done / el / 1e6 if el > 0 else 0
            pct = _done / total * 100 if total else 0
            print(f"{pct:5.1f}%  {rate:5.2f} MB/s  elapsed={el/60:5.1f} min", flush=True)
        for i, s, e in ranges:
            p = parts_dir / f"part{i:02d}"
            expected = e - s + 1
            if not p.exists() or p.stat().st_size != expected:
                print(f"PART INCOMPLETE: {p} ({p.stat().st_size if p.exists() else 0}/{expected})", flush=True)
                return 1
        tmp = final.with_suffix(final.suffix + ".downloading")
        with open(tmp, "wb") as out:
            for i, s, e in ranges:
                p = parts_dir / f"part{i:02d}"
                with open(p, "rb") as f:
                    for block in iter(lambda: f.read(8 << 20), b""):
                        out.write(block)
        if tmp.stat().st_size != total:
            print(f"FINAL SIZE MISMATCH: {tmp.stat().st_size} != {total}", flush=True)
            return 1
        os.replace(tmp, final)
        for i, _, _ in ranges:
            (parts_dir / f"part{i:02d}").unlink(missing_ok=True)
        parts_dir.rmdir()
        print(f"complete: {final} ({final.stat().st_size:,} bytes)", flush=True)

    digest = sha256(final)
    (final.parent / (final.name + ".sha256")).write_text(f"{digest}  {final.name}\n")
    print(f"sha256={digest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
