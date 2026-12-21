"""专家池（expert pool）manifest 的构建与校验工具。

E1 产生的 12 个本域 checkpoint 通过一份 manifest 交给 E3（静态拓扑蒸馏）、
E4（控制器）与 E5（综合任务评测）使用。manifest 只记录**引用与校验信息**，
不复制大文件；checkpoint 的权威内容仍是各自 `model.pt`。

manifest 形状（schema_version=1）::

    {
      "schema_version": 1,
      "pool_id": "e1-seed0",
      "created_at": "2026-12-19T...Z",
      "complete": true,                 # 12 个节点是否齐全
      "contains_mock": false,           # 是否含 mock backbone（C 本地冒烟为 true）
      "expected_nodes": ["A-color-small", ...],
      "missing_nodes": [],
      "nodes": {
        "A-color-medium": {
          "checkpoint": "checkpoints/e1-seed0/A-color-medium/model.pt",
          "checkpoint_sha256": "...",
          "checkpoint_bytes": 123,
          "meta": "checkpoints/e1-seed0/A-color-medium/meta.json",
          "node": "A-color-medium",
          "capability": "color",
          "native_capability": "color",
          "phase": "E1_native",
          "run_id": "e1:A-color-medium:full:seed0",
          "train_scope": "full",
          "mock_backbone": false,
          "created_at": "..."
        }, ...
      }
    }

路径统一写相对 ADTL 根（若在根外则写绝对路径）。该模块不做任何下载或训练。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import ADTL_ROOT, list_nodes, rel_to_root, resolve_path

SCHEMA_VERSION = 1


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load_meta(checkpoint: Path) -> dict:
    meta_path = checkpoint.with_name("meta.json")
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def build_pool_manifest(
    node_paths: Mapping[str, str | Path],
    *,
    pool_id: str,
    out_path: str | Path | None = None,
    expected_nodes: Iterable[str] | None = None,
    allow_partial: bool = False,
    allow_mock: bool = False,
    verify_sha: bool = True,
) -> dict[str, Any]:
    """把 ``node_id -> checkpoint 路径`` 汇总成 manifest 并可选写盘。

    参数
    ----
    node_paths: 必须是 `model.pt` 文件路径（不是目录）。
    expected_nodes: 默认取 `configs/train/nodes.yaml` 的全部 12 个节点。
    allow_partial / allow_mock: 默认拒绝缺节点或 mock backbone，避免把冒烟池
      当成正式 12 节点池；显式开启时在 manifest 中如实记录。
    """
    expected = list(expected_nodes) if expected_nodes is not None else list_nodes()
    unknown = sorted(set(node_paths) - set(expected))
    if unknown:
        raise ValueError(f"manifest 含未知节点: {unknown}")
    missing = sorted(set(expected) - set(node_paths))
    if missing and not allow_partial:
        raise ValueError(f"专家池缺节点 {missing}（冒烟可显式 --allow-partial）")

    nodes: dict[str, dict[str, Any]] = {}
    contains_mock = False
    for node in expected:
        if node not in node_paths:
            continue
        checkpoint = resolve_path(node_paths[node])
        assert checkpoint is not None
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{node}: checkpoint 不存在: {checkpoint}")
        if checkpoint.name != "model.pt" and not allow_partial:
            raise ValueError(f"{node}: 期望 model.pt，实际 {checkpoint.name}")
        meta = _load_meta(checkpoint)
        mock = bool(meta.get("mock_backbone", False))
        if mock and not allow_mock:
            raise ValueError(
                f"{node}: checkpoint 标记 mock_backbone=true；正式池请使用真实权重或显式 --allow-mock"
            )
        contains_mock = contains_mock or mock
        capability = meta.get("native_capability") or meta.get("capability")
        nodes[node] = {
            "checkpoint": rel_to_root(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint) if verify_sha else None,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "meta": rel_to_root(checkpoint.with_name("meta.json"))
            if checkpoint.with_name("meta.json").is_file()
            else None,
            "node": node,
            "capability": capability,
            "native_capability": capability,
            "phase": meta.get("phase"),
            "run_id": meta.get("run_id"),
            "train_scope": meta.get("train_scope"),
            "mock_backbone": mock,
            "created_at": meta.get("created_at"),
        }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pool_id": str(pool_id),
        "created_at": now_iso(),
        "tool": "src/adtl/pool.py (scripts/make_expert_pool.py)",
        "expected_nodes": expected,
        "missing_nodes": missing,
        "complete": not missing,
        "contains_mock": contains_mock,
        "nodes": nodes,
    }
    if out_path is not None:
        out = resolve_path(out_path)
        assert out is not None
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_pool_manifest(path: str | Path) -> dict[str, Any]:
    p = resolve_path(path)
    assert p is not None
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"不支持的 pool manifest schema_version={data.get('schema_version')!r}（期望 {SCHEMA_VERSION}）"
        )
    if not isinstance(data.get("nodes"), dict):
        raise ValueError("pool manifest 缺少 nodes 字典")
    return data


def verify_pool_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """核对 manifest 中的节点、文件存在性/大小与 sha256。"""
    manifest = load_pool_manifest(manifest_path)
    errors: list[str] = []
    checked = 0
    for node, spec in manifest["nodes"].items():
        checkpoint = resolve_path(spec.get("checkpoint"))
        if checkpoint is None or not checkpoint.is_file():
            errors.append(f"{node}: checkpoint 不存在: {spec.get('checkpoint')}")
            continue
        expected_bytes = spec.get("checkpoint_bytes")
        if expected_bytes is not None and checkpoint.stat().st_size != int(expected_bytes):
            errors.append(
                f"{node}: checkpoint 大小不符（manifest {expected_bytes}，实际 {checkpoint.stat().st_size}）"
            )
        expected_sha = spec.get("checkpoint_sha256")
        if expected_sha:
            actual = sha256_file(checkpoint)
            if actual != expected_sha:
                errors.append(f"{node}: sha256 不符（manifest {expected_sha[:12]}…，实际 {actual[:12]}…）")
        checked += 1
    return {
        "manifest": rel_to_root(resolve_path(manifest_path) or Path(manifest_path)),
        "pool_id": manifest.get("pool_id"),
        "n_nodes": len(manifest.get("nodes", {})),
        "n_checked": checked,
        "complete": bool(manifest.get("complete")),
        "contains_mock": bool(manifest.get("contains_mock")),
        "missing_nodes": manifest.get("missing_nodes", []),
        "errors": errors,
        "ok": not errors,
    }


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI 在 scripts/ 中
    raise SystemExit("请使用 scripts/make_expert_pool.py")
