#!/usr/bin/env python3
"""Build ADTL/third_party/SOURCES.json from the local vendored trees.

All hashes/SHAs in the output are read from actually fetched artifacts
(checked into this workspace) — nothing is typed in from memory.
Re-run after refreshing third_party/ with scripts/deps/fetch_third_party.sh.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def tree_files(root: Path) -> tuple[list[dict], int]:
    files = []
    total = 0
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for name in sorted(fn):
            p = Path(dp) / name
            if p.is_symlink() or not p.is_file():
                continue
            size = p.stat().st_size
            total += size
            files.append({
                "path": str(p.relative_to(root)),
                "size": size,
                "sha256": sha256_file(p),
            })
    return files, total


def urls_for(d: dict, base: str) -> list[dict]:
    out = []
    for f in d.get("files", []):
        p = f["path"]
        out.append({"path": p, "size_bytes": f["size"], "sha256": f["sha256"],
                    "url": base + "/" + p, "present": True})
    return out


def main() -> int:
    ra = ROOT / "third_party" / "RelateAnything"
    ca = ROOT / "third_party" / "count-anything"
    ra_files, ra_bytes = tree_files(ra)
    ca_files, ca_bytes = tree_files(ca)

    sources = []

    # --- RelateAnything (relsgg code) --------------------------------------
    sources.append({
        "id": "relsgg-code",
        "role": "C-spatial (relsgg-convnext-tiny / relsgg-vits16plus / relsgg-vitb16) inference code",
        "repo": "Maelic/RelateAnything",
        "host": "github.com",
        "default_branch": "main",
        "commit_sha": "e4f65cc5d1085f731f3ffcde40fe7c2cccb298c4",
        "commit_date": "2026-11-14T19:59:34Z",
        "commit_message": "Merge pull request #11 from Maelic/setup-mirrors-and-dataset-paths",
        "license": "AGPL-3.0",
        "local_dir": "third_party/RelateAnything",
        "installation": "pip install --no-deps -e third_party/RelateAnything  (or PYTHONPATH=third_party/RelateAnything); package name relsgg 1.0.0, requires-python>=3.12, see LOADING.md for why --no-deps)",
        "file_count": len(ra_files),
        "bytes_total": ra_bytes,
        "acquisition": {
            "method": "GitHub REST API for repo/default-branch/commit/tree; archive tarball downloaded through gh-proxy mirror, extracted, then only inference-relevant paths copied",
            "metadata_urls": [
                "https://api.github.com/repos/Maelic/RelateAnything",
                "https://api.github.com/repos/Maelic/RelateAnything/commits/main",
                "https://api.github.com/repos/Maelic/RelateAnything/git/trees/main?recursive=1",
            ],
            "tarball_url": "https://gh-proxy.com/https://github.com/Maelic/RelateAnything/archive/e4f65cc5d1085f731f3ffcde40fe7c2cccb298c4.tar.gz",
            "tarball_sha256": "71426c41f50ef2195efbd09345e4725d8480e0b46abe406c3f8b062d86f55f1e",
            "tarball_bytes": 23658472,
            "fallback_tarball_url": "https://codeload.github.com/Maelic/RelateAnything/tar.gz/e4f65cc5d1085f731f3ffcde40fe7c2cccb298c4",
            "included_paths": ["relsgg/", "pyproject.toml", "README.md", "LICENSE", "NOTICE",
                               "THIRD_PARTY_NOTICES.md", "CITATION.cff",
                               "docs/installation.md", "docs/quickstart.md", "docs/pitfalls.md"],
            "omitted_note": "348 blobs in the repo tree; 44 copied. Omitted assets/, benchmark/, datagen/, deploy/, release/, research/, tests/, training/, train.py/train.sh. The upstream tarball is ~23.7 MB (repo API size 28320 KB) — not a 900 MB repo at this commit.",
            "revision_caveat": "Maelic/RelateAnything is the code repo; the HF org repo maelic/RelateAnything (weights) is separate and not fetched here.",
        },
        "verification": {
            "import_test_local_venv": "OK: `from relsgg import RelateAnything` / relsgg.api / relsgg.model imported under .venv (torch 2.2.2, transformers 4.49.0) — package import only; no model build (needs torch>=2.4 + transformers 5.x with DINOv3).",
            "not_tested": "from_checkpoint/model load/forward (C-spatial weights not landed at time of writing; env conflict documented in LOADING.md).",
        },
        "files": ra_files,
    })

    # --- count-anything (incl. vendored sam3) ------------------------------
    sources.append({
        "id": "count-anything-code",
        "role": "D-count-large (MengqiLei/count-anything) inference code + vendored SAM3 model code",
        "repo": "Mengqi-Lei/count-anything",
        "host": "github.com",
        "default_branch": "main",
        "commit_sha": "9ab1d5a82e4cc484697fd656f905845970000e23",
        "commit_date": "2026-08-12T06:07:21Z",
        "commit_message": "Update README_CN.md",
        "license": "Apache-2.0",
        "local_dir": "third_party/count-anything",
        "installation": "no packaging metadata; add third_party/count-anything to PYTHONPATH (CountAnything wrapper does this itself). Dependencies in third_party/count-anything/requirements.txt (+ env/requirements-extra.txt).",
        "file_count": len(ca_files),
        "bytes_total": ca_bytes,
        "acquisition": {
            "method": "GitHub REST API for repo/default-branch/commit/tree; archive tarball downloaded through gh-proxy mirror, extracted, then inference-relevant paths copied",
            "metadata_urls": [
                "https://api.github.com/repos/Mengqi-Lei/count-anything",
                "https://api.github.com/repos/Mengqi-Lei/count-anything/commits/main",
                "https://api.github.com/repos/Mengqi-Lei/count-anything/git/trees/main?recursive=1",
            ],
            "tarball_url": "https://gh-proxy.com/https://github.com/Mengqi-Lei/count-anything/archive/9ab1d5a82e4cc484697fd656f905845970000e23.tar.gz",
            "tarball_sha256": "2c0a0c291d370057d1d2a2cf1f490114c39ebcb07d836f356d90ea02bba84963",
            "tarball_bytes": 65708927,
            "fallback_tarball_url": "https://codeload.github.com/Mengqi-Lei/count-anything/tar.gz/9ab1d5a82e4cc484697fd656f905845970000e23",
            "included_paths": ["count_anything/", "sam3/", "config/", "requirements.txt", "README.md",
                               "LICENSE", "test.sh", "val.sh", "train.sh",
                               "checkpoints/.gitkeep", "pretrained/.gitkeep"],
            "omitted_note": "204 blobs in the repo tree; 122 copied. Omitted assets/ (44 MB paper PDF + images), data/ (dataset docs, conversion tools and reconstruction recipes), exp/, checkpoint weights, pretrained SAM3 weights. count_anything/ imports sam3/ code, so sam3/ is required for inference even though SAM3 pretrained weights are not.",
            "missing_note": "Weights count_anything.pt are NOT in third_party/; they come from the HF repo MengqiLei/count-anything (D-count/large, revision 951ee711d600af580f83d534967af491728de995) and are handled by the HF download task.",
        },
        "verification": {
            "import_test_local_venv": "count_anything top-level import OK (lazy); count_anything.model_builder import FAILED: ModuleNotFoundError pkg_resources (setuptools missing in .venv); static trace shows triton/decord also required -> Linux/CUDA only.",
            "not_tested": "model load/forward (requires Linux/CUDA + count_anything.pt + full deps).",
        },
        "files": ca_files,
    })

    # --- libreyolo PyPI wheel ---------------------------------------------
    wheel = ROOT / "temp_work" / "libreyolo-1.8.0.whl"
    sources.append({
        "id": "libreyolo",
        "role": "D-count-small runtime: PyPI package libreyolo==1.8.0 (LibreFOMO class)",
        "repo": "LibreYOLO/libreyolo",
        "host": "pypi.org",
        "version": "1.8.0",
        "license": "MIT",
        "local_dir": None,
        "installation": "pip install libreyolo==1.8.0 (cloud only: requires torch>=2.4.0, torchvision>=0.19.0; local Intel mac has torch 2.2.2). See env/requirements-extra.txt [3].",
        "acquisition": {
            "method": "PyPI JSON API metadata + wheel downloaded to temp_work for inspection (not vendored into the repo)",
            "metadata_url": "https://pypi.org/pypi/libreyolo/json",
            "wheel_url": "https://files.pythonhosted.org/packages/05/05/b8bcfe9991f421fe6c91859c3668772d5953004553df01969680004b5170/libreyolo-1.8.0-py3-none-any.whl",
            "wheel_sha256": "3dc504a437527ac5f6fb3ba7f242d266495fe38a5948f3fdd22c2e4eefbdf2bd",
            "wheel_bytes": 8184792,
            "wheel_entries": 1506,
            "requires_python": ">=3.10",
            "dependencies_checked": "torch>=2.4.0, torchvision>=0.19.0, opencv-python>=4.11.0.86, pycocotools>=2.0.0, typer>=0.9.0,<0.29, numpy>=1.19.0, Pillow>=9.1.0, PyYAML>=6.0, requests>=2.25.0, mss>=9.0.1, tqdm>=4.65.0, click>=8.0.0, safetensors>=0.4.0, scipy>=1.7.0, cloudpickle>=3.0.0, huggingface_hub>=0.34.0",
        },
        "verification": {
            "import_with_system_torch_2.2.2": "failed at libreyolo/models/rtdetrv4/trainer.py -> torch.amp.GradScaler ImportError (torch 2.2.2 too old)",
            "load_test": "after monkeypatching torch.amp.GradScaler/autocast in a throwaway process: LibreFOMO(weights, size='s') loaded OK (size=s, input_size=96); LibreFOMO(weights) with default size='m' failed with state_dict shape mismatch. Path: LibreFOMO(path, size='s').",
        },
    })

    # --- LibreFOMOs-point weight (for provenance of the load test) ---------
    fomo_w = ROOT / "temp_work" / "fomo" / "LibreFOMOs-point.pt"
    wp = ROOT / "models" / "agents" / "D-count" / "small" / "LibreFOMOs-point.pt"
    w = wp if wp.exists() else fomo_w
    sources.append({
        "id": "librefomo-weights",
        "role": "D-count-small weights LibreYOLO/LibreFOMOs-point (architecture-only, random init)",
        "repo": "LibreYOLO/LibreFOMOs-point",
        "host": "modelscope.cn",
        "revision": "per-file pin 96b4cb34718ab6f2c8d04f6fd8c6f19e695c522f (tree: manifests/repo_trees/D-count-small.json; upstream default branch master)",
        "license": "MIT",
        "local_dir": "models/agents/D-count/small",
        "acquisition": {
            "method": "Downloaded by the ModelScope download task; a copy was fetched to temp_work only to inspect metadata/keys. Not vendored into third_party/.",
            "url": "https://modelscope.cn/models/LibreYOLO/LibreFOMOs-point/resolve/master/LibreFOMOs-point.pt",
            "weight_sha256_observed": sha256_file(w) if w.exists() else None,
            "weight_bytes_observed": w.stat().st_size if w.exists() else None,
            "metadata_from_actual_file": {"model_family": "fomo", "size": "s", "task": "point", "nc": 1, "names": [0], "imgsz": 96, "state_dict_keys": 116},
            "model_card_quote": "Architecture-only weights. These weights are randomly initialised (nc=1, class \"object\"). They produce no meaningful predictions out of the box. Fine-tune on your own labelled data before deploying.",
        },
    })

    # --- CountGD++ HF repo code (inspected, not re-hosted) -----------------
    cgd_dir = ROOT / "temp_work" / "cgd"
    cgd_files = []
    if cgd_dir.exists():
        cgd_files, _ = tree_files(cgd_dir)
    sources.append({
        "id": "countgdpp-code",
        "role": "D-count-medium inference code (nikigoli/CountGDPlusPlus HF repo; already being downloaded to models/agents/D-count/medium by the HF model-download task)",
        "repo": "nikigoli/CountGDPlusPlus",
        "host": "hf-mirror.com",
        "revision": "06bd674ecd2d18ea55ec0dd9183fa24603dfa7e1",
        "license": "MIT (model card metadata; LICENSE file in repo is 1074 B)",
        "local_dir": "models/agents/D-count/medium (owned by model-download task; NOT duplicated here)",
        "file_count": 70,
        "acquisition": {
            "method": "read-only inspection: fetched only small text files (README, requirements.txt, config.json, example.py, countgdpp.py, cfg_app.py, tokenizer loaders, inference helpers) from hf-mirror resolve URLs at the pinned revision; weight model.safetensors was NOT re-downloaded",
            "url_template": "https://hf-mirror.com/nikigoli/CountGDPlusPlus/resolve/06bd674ecd2d18ea55ec0dd9183fa24603dfa7e1/<path>",
            "tree_manifest": "manifests/repo_trees/D-count-medium.json",
            "inspected_files": cgd_files,
            "inspected_file_count": len(cgd_files),
            "also_referenced": ["https://github.com/niki-amini-naieni/CountGDPlusPlus (README link; not fetched)"],
        },
        "key_loading_facts": {
            "text_encoder_config_key": "text_encoder_type (config.json: bert-base-uncased; default_config() in countgdpp.py hard-codes it)",
            "local_override": "cfg=default_config(); cfg['text_encoder_type']='<abs>/models/deps/bert-base-uncased'; CountGDPlusPlus.from_pretrained('<abs>/models/agents/D-count/medium', config=cfg)",
            "tokenizer_loader": "util/get_tokenlizer.py: AutoTokenizer.from_pretrained(dir) + BertModel.from_pretrained(dir)",
            "transformers_constraint": "transformers<4.50 (README/requirements.txt)",
        },
    })

    # --- bert-base-uncased dependency weight -------------------------------
    manifest_path = ROOT / "manifests" / "deps" / "download_manifest.json"
    bert = {
        "id": "bert-base-uncased",
        "role": "CountGD++ (D-count-medium) text encoder dependency",
        "repo": "bert-base-uncased",
        "host": "hf-mirror.com",
        "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
        "license": "apache-2.0",
        "local_dir": "models/deps/bert-base-uncased",
        "acquisition": {
            "method": "Lead's scripts/fetch_models.py --id bert-base-uncased (resolve URLs, 32 MB chunked with resume, sha256 from tree lfs.oid), produced by code-deps for task-4",
            "url_template": "https://hf-mirror.com/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/<path>",
            "tree_manifest": "manifests/repo_trees/dep-bert-base-uncased.json",
            "manifest": "manifests/deps/download_manifest.json",
            "dropped_duplicate_formats": ["pytorch_model.bin", "tf_model.h5", "flax_model.msgpack", "model.onnx", "rust_model.ot", "coreml/fill-mask/float32_model.mlpackage/**"],
        },
    }
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = m.get("models", [])
        if models:
            bert["verification"] = {
                "manifest_status": models[0].get("status"),
                "files_ok": models[0].get("files_ok"),
                "files_total": models[0].get("files_total"),
                "bytes_total": models[0].get("bytes_total"),
                "all_verified": all(f.get("verified") for f in models[0].get("files", [])),
            }
            bert["files"] = [
                {"path": f["path"], "size_bytes": f.get("size_actual"), "sha256": f.get("sha256"),
                 "sha256_expected": f.get("sha256_expected"), "verified": f.get("verified"),
                 "url": f.get("url")}
                for f in models[0].get("files", [])
            ]
            bert["dropped"] = models[0].get("dropped", [])
    sources.append(bert)

    out = {
        "schema_version": 1,
        "project": "ADTL",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": "code-deps (task-4)",
        "working_date": "2026-12-17",
        "verification_policy": "Every repo/commit/file hash in this file was obtained from the live APIs or from bytes actually downloaded in this session; no hash is invented.",
        "network_notes": {
            "github.com_main": "curl timeout from this Intel mac (10000 ms no bytes)",
            "api.github.com": "reachable (200)",
            "gh-proxy.com": "reachable (200); used for both archive tarballs",
            "codeload.github.com": "reachable (HEAD / -> 301); kept as fallback in scripts/deps/fetch_third_party.sh",
            "raw.githubusercontent.com": "timeout (not used)",
            "hf-mirror.com": "reachable; resolve works; 4-worker chunked download ~1-2 MB/s observed; an initial 6-parallel burst hit a transient 429 quota message, after which single/chunked requests worked",
            "pypi.org": "reachable (JSON metadata, wheel download)",
            "modelscope.cn": "reachable (model card + 113,697-byte weight)",
            "sam3": "facebook/sam3 on Hugging Face is gated (manual); anonymous download not attempted/succeeded; no SAM3 weight is included here.",
        },
        "sources": sources,
        "docs": {
            "loading_guide": "third_party/LOADING.md",
            "third_party_fetcher": "scripts/deps/fetch_third_party.sh",
            "sources_builder": "scripts/deps/build_sources.py",
            "deps_verifier": "scripts/deps/verify_deps.py",
        },
    }
    dest = ROOT / "third_party" / "SOURCES.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dest} ({dest.stat().st_size} bytes, {len(sources)} sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
