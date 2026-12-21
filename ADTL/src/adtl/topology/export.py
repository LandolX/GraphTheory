"""E3 结果导出：蒸馏后专家 checkpoint + expert-pool manifest（供 E5 P-A/P-B）。"""
from __future__ import annotations

import time
from pathlib import Path

from ..config import rel_to_root
from ..model import save_checkpoint
from ..pool import build_pool_manifest


def save_experts(
    env,
    output_dir: str | Path,
    *,
    run_id: str,
    distill_meta: dict | None = None,
    pool_id: str | None = None,
    save: bool = True,
    allow_mock: bool | None = None,
) -> dict:
    """保存 env 当前（蒸馏后）每个节点的 model.pt+meta.json，并用 pool.build_pool_manifest 生成 manifest。

    输出：<output_dir>/checkpoints/<node>/model.pt|meta.json
          <output_dir>/expert_pool/manifest.json
    不改 dataset/原始 E1 checkpoint；不下载。
    """
    if not save:
        return {"saved": False, "reason": "--no-save-checkpoints", "checkpoints": [], "pool_manifest": None}
    out_dir = Path(output_dir)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    node_paths: dict[str, Path] = {}
    saved = []
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for node in env.nodes:
        expert = env.experts[node]
        meta = {
            "schema_version": 1,
            "phase": "E3_distill",
            "created_at": now,
            "node": node,
            "native_capability": env.native_capability[node],
            "capability": env.native_capability[node],
            "run_id": run_id,
            "train_scope": env.kd_scope,
            "mock_backbone": bool(env.node_meta[node]["mock_backbone"]),
            "source": {
                "checkpoint": env.node_meta[node].get("checkpoint"),
                "source": env.node_meta[node].get("source"),
            },
            "distill": distill_meta or {},
            "probe": {
                "probe_limit": env.probe_limit,
                "kd_weight": env.kd_weight,
                "support_k": env.support_k,
                "support_weight": env.support_weight,
                "episode_seed": env.episode_seed,
                "kd_scope": env.kd_scope,
            },
            "state": {
                "round": env.round,
                "coverage": env.state()["coverage"],
                "known": env.state()["known"][node],
            },
            "notes": [
                "E3 static topology distillation 输出；本地/云端结果以 metrics.json 为准",
                "mock_backbone=true 时该节点 backbone 为 mock（非真实 C/DINOv3 或随机初始化）",
            ],
        }
        path = ckpt_root / node / "model.pt"
        save_checkpoint(path, expert, meta)
        node_paths[node] = path
        saved.append({"node": node, "checkpoint": rel_to_root(path), "meta": rel_to_root(path.with_name("meta.json"))})
    manifest_out = out_dir / "expert_pool" / "manifest.json"
    manifest = build_pool_manifest(
        {n: str(p) for n, p in node_paths.items()},
        pool_id=pool_id or run_id,
        out_path=manifest_out,
        expected_nodes=list(env.nodes),
        allow_partial=False,
        allow_mock=bool(env.contains_mock) if allow_mock is None else bool(allow_mock),
        verify_sha=True,
    )
    return {
        "saved": True,
        "checkpoints": saved,
        "pool_manifest": rel_to_root(manifest_out),
        "pool": manifest,
    }


__all__ = ["save_experts"]
