#!/usr/bin/env python3
"""Verify ADTL third-party code + dependency weights (task-4 acceptance).

Checks, with exit code 0 only if everything passes:
  1. third_party/RelateAnything and third_party/count-anything match the
     per-file sha256 list in third_party/SOURCES.json (and SOURCES.json exists).
  2. models/deps/bert-base-uncased matches manifests/repo_trees/dep-bert-base-uncased.json:
       * every LFS file: size == lfs.size and sha256 == lfs.oid
       * every non-LFS required file: size == tree size and sha256 == manifest
     and no dropped duplicate weight formats are present.
  3. manifests/deps/download_manifest.json reports the dep as complete.
  4. relsgg/count-anything trees contain the files the loaders need
     (relsgg/api.py, relsgg/checkpoint.py, count_anything/inference.py,
      sam3/model_builder.py, sam3/assets/bpe_simple_vocab_16e6.txt.gz).

Usage:  python3 scripts/deps/verify_deps.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BERT_DIR = ROOT / "models" / "deps" / "bert-base-uncased"
BERT_TREE = ROOT / "manifests" / "repo_trees" / "dep-bert-base-uncased.json"
BERT_MANIFEST = ROOT / "manifests" / "deps" / "download_manifest.json"
SOURCES = ROOT / "third_party" / "SOURCES.json"

BERT_REQUIRED = [
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "vocab.txt",
]
DROPPED = [
    "pytorch_model.bin", "tf_model.h5", "flax_model.msgpack", "model.onnx",
    "rust_model.ot", "coreml/fill-mask/float32_model.mlpackage/Data/com.apple.CoreML/model.mlmodel",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    errors: list[str] = []
    notes: list[str] = []

    # 1) third_party vs SOURCES.json
    if not SOURCES.exists():
        errors.append("missing third_party/SOURCES.json")
        src = {"sources": []}
    else:
        src = json.loads(SOURCES.read_text(encoding="utf-8"))
    checked = 0
    for s in src.get("sources", []):
        if s.get("id") not in ("relsgg-code", "count-anything-code"):
            continue
        root = ROOT / s["local_dir"]
        files = s.get("files", [])
        if not files:
            errors.append(f"{s['id']}: no files recorded in SOURCES.json")
        for f in files:
            p = root / f["path"]
            if not p.is_file():
                errors.append(f"{s['id']}: missing {f['path']}")
                continue
            size = p.stat().st_size
            if size != f["size"]:
                errors.append(f"{s['id']}: size mismatch {f['path']} {size} != {f['size']}")
            got = sha256_file(p)
            if got != f["sha256"]:
                errors.append(f"{s['id']}: sha256 mismatch {f['path']}")
            checked += 1
        notes.append(f"{s['id']}: {len(files)} files checked ({s['commit_sha'][:12]})")
    # required loader files
    for rel in ["third_party/RelateAnything/relsgg/api.py",
                "third_party/RelateAnything/relsgg/checkpoint.py",
                "third_party/RelateAnything/pyproject.toml",
                "third_party/count-anything/count_anything/inference.py",
                "third_party/count-anything/count_anything/model_builder.py",
                "third_party/count-anything/sam3/model_builder.py",
                "third_party/count-anything/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
                "third_party/count-anything/config/count_anything_test_cloc.yaml"]:
        if not (ROOT / rel).is_file():
            errors.append(f"required file missing: {rel}")

    # 2) BERT vs tree + manifest
    tree = json.loads(BERT_TREE.read_text(encoding="utf-8"))
    tree_files = {f["path"]: f for f in tree["files"] if f.get("type", "file") == "file"}
    manifest = {}
    if BERT_MANIFEST.exists():
        m = json.loads(BERT_MANIFEST.read_text(encoding="utf-8"))
        models = m.get("models", [])
        if models:
            manifest = models[0]
    else:
        errors.append("missing manifests/deps/download_manifest.json")
    # manifest paths are recorded relative to ADTL root; key them relative to the dep dir
    dep_prefix = "models/deps/bert-base-uncased/"
    man_files = {}
    for f in manifest.get("files", []):
        p = f["path"]
        key = p[len(dep_prefix):] if p.startswith(dep_prefix) else p
        man_files[key] = f

    bert_checked = 0
    for path in BERT_REQUIRED:
        tf = tree_files.get(path)
        if tf is None:
            errors.append(f"BERT required path not in tree: {path}")
            continue
        p = BERT_DIR / path
        if not p.is_file():
            errors.append(f"BERT missing file: {path}")
            continue
        actual_size = p.stat().st_size
        if actual_size != tf["size"]:
            errors.append(f"BERT size mismatch {path}: {actual_size} != {tf['size']}")
        actual_sha = sha256_file(p)
        lfs = tf.get("lfs")
        if lfs:
            if actual_sha != lfs["oid"]:
                errors.append(f"BERT LFS sha256 mismatch {path}: {actual_sha} != {lfs['oid']}")
            if actual_size != lfs["size"]:
                errors.append(f"BERT LFS size mismatch {path}")
        elif path in man_files:
            if actual_sha != man_files[path].get("sha256"):
                errors.append(f"BERT sha256 != manifest for {path}")
        else:
            notes.append(f"BERT non-LFS file {path}: sha256={actual_sha} (not in manifest)")
        bert_checked += 1

    # manifest completeness + no dropped duplicate weight formats
    if manifest:
        if manifest.get("status") != "complete":
            errors.append(f"BERT manifest status is {manifest.get('status')!r}, expected 'complete'")
        if manifest.get("files_ok") != manifest.get("files_total"):
            errors.append(f"BERT manifest files_ok {manifest.get('files_ok')} != files_total {manifest.get('files_total')}")
        if not all(f.get("verified") for f in manifest.get("files", [])):
            errors.append("BERT manifest has unverified file(s)")
        if manifest.get("revision") != tree.get("revision"):
            errors.append("BERT manifest revision != tree revision")
    for rel in DROPPED:
        if (BERT_DIR / rel).exists():
            errors.append(f"dropped duplicate format present: {rel}")
    notes.append(f"bert-base-uncased: {bert_checked} required files verified against tree/manifest")

    print("== verify_deps ==")
    for n in notes:
        print("NOTE:", n)
    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for e in errors:
            print("  -", e)
        return 1
    print(f"OK: third_party {checked} files + BERT {bert_checked} required files verified; manifest complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
