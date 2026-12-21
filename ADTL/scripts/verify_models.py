#!/usr/bin/env python3
"""Verify the ADTL model store against the pinned registry + cached repo trees.

For every downloadable asset (old 12 reference_agents, ResNet-18 initializers, 2 SLM, dependency weights):
  * every file in the planned snapshot must exist with the expected size;
  * sha256 must match the pin recorded in manifests/repo_trees/*.json
    (HF LFS oid / ModelScope Sha256); for small HF git blobs the tree API has
    no sha256, so we compute it, record it and check consistency with any
    previous manifest;
  * dropped duplicate weight formats are listed but not required on disk.

It also checks that each of the 12 new cluster nodes in ``agents`` has a
complete initialization source (the final self-trained weights are produced on GPU).

Outputs:
  manifests/verification.json   machine readable, per file records
  manifests/verification.md     summary table for humans
Exit code 0 iff all registered entries are complete.

Usage:
  python scripts/verify_models.py
  python scripts/verify_models.py --only-agents
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_models import build_file_plan, sha256_file  # noqa: E402

REGISTRY = ROOT / "configs" / "model_registry.yaml"
MANIFEST_CANDIDATES = [
    ROOT / "manifests" / "agents" / "download_manifest_hf.json",
    ROOT / "manifests" / "agents" / "download_manifest_ms.json",
    ROOT / "manifests" / "initializers" / "download_manifest.json",
    ROOT / "manifests" / "slm" / "download_manifest_ms.json",
    ROOT / "manifests" / "deps" / "download_manifest.json",
]


def load_manifest_hashes() -> dict[str, dict]:
    """Collect sha256 recorded by previous download manifests, keyed by path."""
    out: dict[str, dict] = {}
    for mp in MANIFEST_CANDIDATES:
        if not mp.exists():
            continue
        try:
            d = json.load(open(mp, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for m in d.get("models", []):
            for f in m.get("files", []):
                key = f.get("path")
                if key:
                    out[key] = {
                        "sha256": f.get("sha256"),
                        "source_manifest": str(mp.relative_to(ROOT)),
                    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-agents", action="store_true", help="verify only reference_agents + initializers (model assets)")
    args = ap.parse_args()

    reg = yaml.safe_load(open(REGISTRY, encoding="utf-8"))
    policy = reg.get("download_policy", {})
    recorded = load_manifest_hashes()

    entries = []
    for sec in ("reference_agents", "initializers", "slm", "deps"):
        if args.only_agents and sec not in ("reference_agents", "initializers"):
            continue
        for m in reg.get(sec, []):
            m = dict(m)
            m["_section"] = sec
            entries.append(m)

    out = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": str(ROOT),
        "registry": "configs/model_registry.yaml",
        "entries": [],
    }
    now = out["generated_at"]

    all_ok = True
    for m in entries:
        tree = json.load(open(ROOT / m["tree"], encoding="utf-8"))
        plan, dropped = build_file_plan(m, tree, policy)
        local_dir = ROOT / m["local_dir"]
        files_out = []
        missing, size_bad, sha_bad, sha_unpinned = [], [], [], []
        total_size = 0
        for f in plan:
            dest = local_dir / f["path"]
            relpath = str(dest.relative_to(ROOT))
            rec = {
                "path": f["path"],
                "size_expected": f["size"],
                "sha256_expected": f["sha256"],
                "exists": dest.exists(),
                "size_actual": None,
                "sha256_actual": None,
                "size_ok": False,
                "sha_verified": None,
                "manifest_sha256": recorded.get(relpath, {}).get("sha256"),
                "sha_matches_manifest": None,
            }
            total_size += f["size"]
            if dest.exists():
                rec["size_actual"] = dest.stat().st_size
                rec["size_ok"] = rec["size_actual"] == f["size"]
                if rec["size_ok"]:
                    rec["sha256_actual"] = sha256_file(dest)
                    if f["sha256"]:
                        rec["sha_verified"] = rec["sha256_actual"] == f["sha256"]
                        if not rec["sha_verified"]:
                            sha_bad.append(f["path"])
                    else:
                        sha_unpinned.append(f["path"])
                        if rec["manifest_sha256"]:
                            rec["sha_matches_manifest"] = rec["sha256_actual"] == rec["manifest_sha256"]
                else:
                    size_bad.append(f["path"])
            else:
                missing.append(f["path"])
            files_out.append(rec)
        ok = not missing and not size_bad and not sha_bad
        if not ok:
            all_ok = False
        status = "complete" if ok else "incomplete"
        if ok and sha_unpinned:
            status = "complete (sha256 computed & recorded; not exposed by HF tree for git blobs)"
        out["entries"].append(
            {
                "id": m["id"],
                "section": m["_section"],
                "group": m.get("group"),
                "domain": m.get("domain"),
                "scale": m.get("scale"),
                "repo": m["repo"],
                "source": m["source"],
                "revision": m["revision"],
                "local_dir": m["local_dir"],
                "status": status,
                "complete": ok,
                "files_expected": len(plan),
                "files_present": sum(1 for r in files_out if r["exists"]),
                "bytes_expected": total_size,
                "bytes_present": sum(r["size_actual"] or 0 for r in files_out if r["exists"]),
                "missing": missing,
                "size_mismatch": size_bad,
                "sha256_mismatch": sha_bad,
                "sha256_unpinned_git_blobs": sha_unpinned,
                "sha256_recorded_in_manifest": sum(1 for r in files_out if r["manifest_sha256"]),
                "dropped": dropped,
                "files": files_out,
            }
        )

    ref_agents = [e for e in out["entries"] if e["section"] == "reference_agents"]
    inits = [e for e in out["entries"] if e["section"] == "initializers"]
    by_id = {(e["section"], e["id"]): e for e in out["entries"]}
    cluster = []
    init_ready = 0
    for n in reg.get("agents", []):
        init = n.get("init", {})
        kind = init.get("kind")
        iid = init.get("id")
        source_sec = {"initializer": "initializers", "reference": "reference_agents"}.get(kind)
        src = by_id.get((source_sec, iid)) if source_sec else None
        ready = bool(src and src["complete"])
        if ready:
            init_ready += 1
        else:
            all_ok = False
        cluster.append(
            {
                "id": n["id"],
                "alias": n.get("alias"),
                "group": n.get("group"),
                "scale": n.get("scale"),
                "params_backbone_m": n.get("params_backbone_m"),
                "init": init,
                "init_source_section": source_sec,
                "init_source_ready": ready,
                "init_source_status": src["status"] if src else "missing",
                "weight_status": n.get("weight_status"),
                "final_weights": "pending_gpu_training",
            }
        )
    out["cluster_nodes"] = cluster
    out["summary"] = {
        "reference_agents_total": len(ref_agents),
        "reference_agents_complete": sum(1 for e in ref_agents if e["complete"]),
        "initializers_total": len(inits),
        "initializers_complete": sum(1 for e in inits if e["complete"]),
        "cluster_nodes_total": len(cluster),
        "cluster_nodes_init_ready": init_ready,
        "slm_complete": sum(1 for e in out["entries"] if e["section"] == "slm" and e["complete"]),
        "deps_complete": sum(1 for e in out["entries"] if e["section"] == "deps" and e["complete"]),
        "all_assets_complete": all_ok,
        "all_complete": all_ok,
    }
    (ROOT / "manifests" / "verification.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# ADTL 模型库校验报告",
        "",
        f"- 生成时间（UTC）：{now}",
        f"- 校验对象：{len(entries)} 个资产条目（reference_agents {len(ref_agents)}、initializers {len(inits)}、SLM、依赖）",
        f"- 新 12 节点初始化源就绪：{init_ready}/{len(cluster)}（最终自训权重待 GPU 阶段产出）",
        f"- 资产结论：{'✅ 全部完整且校验通过' if all_ok else '❌ 存在缺失/校验失败项，见下表'}",
        "",
        "| ID | 类型 | 来源 | Repo | 文件 | 字节 | 状态 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in out["entries"]:
        okmark = "✅" if e["complete"] else "❌"
        lines.append(
            f"| {e['id']} | {e['section']} | {e['source']} | `{e['repo']}` | "
            f"{e['files_present']}/{e['files_expected']} | {e['bytes_present']} | {okmark} {e['status']} |"
        )
    lines += [
        "",
        "## 新 12 节点（cluster_nodes）",
        "",
        "> 这些是新研究方案的节点定义；最终权重需在 GPU 阶段训练/适配后产出。下表校验其**初始化来源**是否已在本地完整就绪。",
        "",
        "| 节点 | 别名 | 档位 | 主干参数(M) | 初始化来源 | 来源就绪 | 状态 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in cluster:
        init = c.get("init", {})
        mark = "✅" if c["init_source_ready"] else "❌"
        src_status = "missing" if not c["init_source_ready"] else "ok"
        lines.append(
            f"| {c['id']} | {c.get('alias')} | {c.get('scale')} | {c.get('params_backbone_m')} | "
            f"{init.get('kind')}:{init.get('id')} | {mark} {src_status} | {c.get('weight_status')} |"
        )
    lines += ["", "说明：", "", "- 新 12 节点是研究节点，不是已下载完成的最终权重；最终自训/适配产物在 GPU 阶段生成。", "- `reference_agents` 是原先 12 个已下载/校验的参考权重（ID 前缀 `ref-`）；`initializers` 是共享通用初始化权重。", "- `sha256_expected` 来自模型仓库 tree 缓存：HF 为 LFS `oid`，ModelScope 为 API 的 `Sha256`。", "- HF 小文件（git blob）tree API 不提供 sha256，本脚本计算并记录，尺寸仍按 tree 校验。", "- 丢弃的重复权重格式（如 `pytorch_model.bin`）只登记、不要求存在。", "- 详细逐文件记录见 `manifests/verification.json`。", ""]
    (ROOT / "manifests" / "verification.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(out["summary"], ensure_ascii=False))
    for e in out["entries"]:
        if not e["complete"]:
            print(f"INCOMPLETE {e['id']}: missing={e['missing']} size_bad={e['size_mismatch']} sha_bad={e['sha256_mismatch']}")
    for c in cluster:
        if not c["init_source_ready"]:
            print(f"INIT SOURCE NOT READY for {c['id']}: {c.get('init')}")
    print(f"wrote {ROOT/'manifests'/'verification.json'} and {ROOT/'manifests'/'verification.md'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
