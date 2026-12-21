"""E5 真实 checkpoint 推理：把 E1/E2 的 ``CapabilityExpert`` 输出落成 E5 预测表。

本模块负责：

1. 加载 E1/E2 checkpoint（``model.pt``，train-core 的 ``CapabilityExpert``）；
2. **图像级预测**（每图像一次前向）：N 个 derived boxes → color ``[N,8]`` /
   shape ``[N,3]`` / spatial ``[N,N,4]``（4 个独立谓词；sigmoid>0.5 即
   logit>0；对角与无效对被模型 mask 为 0）；
3. **查询级预测**：用公开的 ``program_executor.build_query_spec`` 把 QA
   program 中每个 count/exist 节点变成自包含查询 ``condition_program + op``，
   喂给 D 头（全图 backbone 特征 + 结构化 program encoder），按图分组、批量
   前向；默认对同一图像只算一次全图 backbone 特征（与 ``CapabilityExpert``
   N=0 路径等价，测试中对拍），输出 count/exist 预测；
4. 写 ``image_predictions.jsonl`` / ``query_predictions.jsonl`` / ``manifest.json``。

**预测严格来自模型输出**；不使用 GT color/shape/spatial/count 补洞（derived boxes
与 size/material oracle 上下文由 ``ImageEvidence`` 提供，和 E5 执行器口径一致）。
本地 CPU 仅能做小样本管线冒烟（C 的真实权重需云上 ``.venv-train``；本地 C 只能
用 mock checkpoint）。
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

from .adapters import ImagePrediction, QueryPrediction, write_prediction_tables
from .oracle import DEFAULT_DERIVED_DIR, evidence_from_record, load_derived_records
from .evaluate import load_qa
from .program_executor import ExecutionError, build_query_spec, validate_program
from .protocols import COLORS, SHAPES, ImageEvidence, QuerySpec

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DERIVED = str(ROOT / DEFAULT_DERIVED_DIR / "derived_boxes.jsonl")
SPLIT_QA_FILES = {
    "val-dev": str(ROOT / DEFAULT_DERIVED_DIR / "qa_val_dev.jsonl"),
    "val-test": str(ROOT / DEFAULT_DERIVED_DIR / "qa_val_test.jsonl"),
}
SPLIT_PARTITIONS = {"val-dev": "val-dev", "val-test": "val-test"}


def _rel(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint_from_pool(
    pool_path: str | Path, expert_id: str
) -> tuple[Path, dict[str, Any]]:
    """从专家池 manifest（``src/adtl/pool.py`` / ``scripts/make_expert_pool.py``）解析 checkpoint。"""
    from ..config import resolve_path
    from ..pool import load_pool_manifest, sha256_file as pool_sha256_file

    manifest = load_pool_manifest(pool_path)
    nodes = manifest.get("nodes") or {}
    if expert_id not in nodes:
        raise ValueError(
            f"专家池 {pool_path} 中无节点 {expert_id!r}；可用节点={sorted(nodes)}"
        )
    spec = nodes[expert_id]
    checkpoint = resolve_path(spec.get("checkpoint"))
    if checkpoint is None or not checkpoint.is_file():
        raise FileNotFoundError(
            f"专家池节点 {expert_id} 的 checkpoint 不存在: {spec.get('checkpoint')}"
        )
    actual_sha = pool_sha256_file(checkpoint)
    expected_sha = spec.get("checkpoint_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"专家池节点 {expert_id} 的 checkpoint sha256 不符（manifest {expected_sha[:12]}…，实际 {actual_sha[:12]}…）"
        )
    info = {
        "pool_manifest": _rel(pool_path),
        "pool_id": manifest.get("pool_id"),
        "pool_node": expert_id,
        "pool_checkpoint": spec.get("checkpoint"),
        "pool_checkpoint_sha256": actual_sha,
        "pool_contains_mock": manifest.get("contains_mock"),
        "pool_complete": manifest.get("complete"),
    }
    return checkpoint, info


def _env_info(device: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        import transformers  # type: ignore

        info["transformers"] = transformers.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        import timm  # type: ignore

        info["timm"] = timm.__version__
    except Exception:  # pragma: no cover
        pass
    return info


def query_program_for_spec(spec: QuerySpec) -> list[dict[str, Any]]:
    """``condition_program + op 节点``（D 头输入的完整查询 program）。"""
    program = [dict(step) for step in spec.condition_program]
    program.append(
        {
            "function": spec.op,
            "inputs": [spec.condition_root],
            "value_inputs": [],
        }
    )
    return program


class CheckpointPredictor:
    """加载 checkpoint 并对其做 E5 所需的图像级 / 查询级预测。"""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        batch_size: int = 8,
        query_batch_size: int = 16,
        reuse_image_features: bool = True,
    ):
        from ..data import transform_from_model_config
        from ..model import load_checkpoint

        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(str(device))
        self.expert, self.payload = load_checkpoint(self.checkpoint_path, device=str(self.device))
        self.meta: dict[str, Any] = dict(self.payload.get("meta") or {})
        meta_path = self.checkpoint_path.with_name("meta.json")
        if not self.meta and meta_path.is_file():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.transform = transform_from_model_config(self.expert.model_cfg)
        self.batch_size = max(int(batch_size), 1)
        self.query_batch_size = max(int(query_batch_size), 1)
        self.reuse_image_features = bool(reuse_image_features)
        self.expert.eval()

    # ------------------------------------------------------------------
    def predict_images(self, evidences: Sequence[ImageEvidence]) -> dict[int, ImagePrediction]:
        """每个图像一次前向（N 个 boxes）→ color/shape/spatial 标签。"""
        out: dict[int, ImagePrediction] = {}
        for start in range(0, len(evidences), self.batch_size):
            chunk = list(evidences[start : start + self.batch_size])
            images = torch.stack(
                [self.transform.load(ev.image_path) for ev in chunk], dim=0
            ).to(self.device)
            nmax = max(ev.n_objects for ev in chunk)
            boxes = torch.zeros((len(chunk), nmax, 4), dtype=torch.float32, device=self.device)
            box_mask = torch.zeros((len(chunk), nmax), dtype=torch.bool, device=self.device)
            for b, ev in enumerate(chunk):
                if ev.n_objects:
                    boxes[b, : ev.n_objects] = torch.tensor(ev.boxes, dtype=torch.float32, device=self.device)
                    box_mask[b, : ev.n_objects] = True
            with torch.no_grad():
                out_dict = self.expert(
                    images, boxes, box_mask, capability=self.expert.native_capability
                )
            color_logits = out_dict["color_logits"].detach().cpu()
            shape_logits = out_dict["shape_logits"].detach().cpu()
            spatial_logits = out_dict["spatial_logits"].detach().cpu()
            for b, ev in enumerate(chunk):
                n = ev.n_objects
                color_idx = color_logits[b, :n].argmax(dim=-1).tolist()
                shape_idx = shape_logits[b, :n].argmax(dim=-1).tolist()
                color = tuple(COLORS[i] for i in color_idx)
                shape = tuple(SHAPES[i] for i in shape_idx)
                spatial_raw = spatial_logits[b, :n, :n, :].tolist()
                spatial = tuple(
                    tuple(
                        tuple(1 if float(v) > 0.0 else 0 for v in spatial_raw[i][j])
                        for j in range(n)
                    )
                    for i in range(n)
                )
                out[ev.image_index] = ImagePrediction(
                    image_index=ev.image_index,
                    color=color,
                    shape=shape,
                    spatial=spatial,
                )
        return out

    # ------------------------------------------------------------------
    def _global_feature(self, image: torch.Tensor) -> torch.Tensor:
        resized = F.interpolate(
            image.unsqueeze(0),
            size=(self.expert.image_size, self.expert.image_size),
            mode="bilinear",
            align_corners=False,
        )
        with torch.no_grad():
            return self.expert._run_backbone(resized)  # [1, feature_dim]

    def _forward_queries(
        self,
        image: torch.Tensor | None,
        global_feat: torch.Tensor | None,
        programs: Sequence[Sequence[Mapping[str, Any]]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tok = self.expert.program_tokenizer.encode(list(programs))
        func_ids = tok["func_ids"].to(self.device)
        value_ids = tok["value_ids"].to(self.device)
        mask = tok["mask"].to(self.device)
        bsz = len(programs)
        with torch.no_grad():
            if self.reuse_image_features:
                assert global_feat is not None
                prog_emb = self.expert.program_encoder(func_ids, value_ids, mask)
                query_in = torch.cat(
                    [global_feat.expand(bsz, -1), prog_emb], dim=-1
                )
                count_logits, _ = self.expert.count_head(query_in)
                exist_logits, _ = self.expert.exist_head(query_in)
            else:
                assert image is not None
                images = image.unsqueeze(0).expand(bsz, -1, -1, -1)
                out_dict = self.expert(
                    images,
                    None,
                    None,
                    func_ids,
                    value_ids,
                    mask,
                    capability="count",
                )
                count_logits = out_dict["count_logits"]
                exist_logits = out_dict["exist_logits"]
        return count_logits.detach().cpu(), exist_logits.detach().cpu()

    def predict_queries_grouped(
        self,
        evidences: Mapping[int, ImageEvidence],
        specs_by_image: Mapping[int, Sequence[QuerySpec]],
    ) -> dict[str, QueryPrediction]:
        counts: dict[str, dict[int, int]] = {}
        exists: dict[str, dict[int, bool]] = {}
        for image_index in sorted(specs_by_image):
            specs = list(specs_by_image[image_index])
            if not specs:
                continue
            ev = evidences.get(int(image_index))
            if ev is None:
                raise KeyError(f"缺少 image_index={image_index} 的 ImageEvidence")
            if ev.image_path is None:
                raise ValueError(f"image_index={image_index} 缺少 image_path，无法推理")
            image = self.transform.load(ev.image_path).to(self.device)
            global_feat = self._global_feature(image) if self.reuse_image_features else None
            for start in range(0, len(specs), self.query_batch_size):
                chunk = specs[start : start + self.query_batch_size]
                programs = [query_program_for_spec(spec) for spec in chunk]
                count_logits, exist_logits = self._forward_queries(
                    image if not self.reuse_image_features else None,
                    global_feat,
                    programs,
                )
                for i, spec in enumerate(chunk):
                    if spec.op == "count":
                        value = int(count_logits[i].argmax(dim=-1).item())
                        counts.setdefault(spec.qa_id, {})[spec.node_index] = value
                    elif spec.op == "exist":
                        bit = bool(int(exist_logits[i].argmax(dim=-1).item()))
                        exists.setdefault(spec.qa_id, {})[spec.node_index] = bit
                    else:  # pragma: no cover - build_query_spec restricts op
                        raise ValueError(f"未知 query op: {spec.op!r}")
        qa_ids = sorted(set(counts) | set(exists))
        return {
            qa_id: QueryPrediction(
                qa_id=qa_id,
                counts=counts.get(qa_id, {}),
                exists=exists.get(qa_id, {}),
            )
            for qa_id in qa_ids
        }


def _enumerate_queries(
    qa_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[int, list[QuerySpec]], dict[str, int]]:
    specs_by_image: dict[int, list[QuerySpec]] = {}
    n_count = n_exist = 0
    for rec in qa_records:
        qa_id = str(rec.get("id"))
        program = rec.get("program") or []
        try:
            validate_program(program)
        except ExecutionError as exc:
            raise ValueError(f"QA {qa_id} 的 program 非法: {exc}") from exc
        for i, step in enumerate(program):
            fn = step.get("function")
            if fn in ("count", "exist"):
                spec = build_query_spec(program, qa_id, fn, i)
                specs_by_image.setdefault(int(rec["image_index"]), []).append(spec)
                if fn == "count":
                    n_count += 1
                else:
                    n_exist += 1
    return specs_by_image, {"n_count_queries": n_count, "n_exist_queries": n_exist}


def dump_e5_predictions(
    checkpoint_path: str | Path,
    *,
    split: str = "val-dev",
    qa_file: str | Path | None = None,
    derived_path: str | Path = DEFAULT_DERIVED,
    limit_questions: int | None = None,
    limit_images: int | None = None,
    output_dir: str | Path = "results/e5-predictions/run",
    device: str = "cpu",
    batch_size: int = 8,
    query_batch_size: int = 16,
    reuse_image_features: bool = True,
    final: bool = False,
    smoke: bool = False,
    run_label: str | None = None,
    expert_id: str | None = None,
    pool_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """对指定 split 的 QA 枚举图像/查询，落盘 E5 两级预测表与 manifest。

    * ``split`` 仅 ``val-dev`` / ``val-test``；``val-test`` 必须显式 ``final=True``；
    * ``limit_questions=K``：QA 文件前 K 题；``limit_images=M``：在剩余题中只保留
      首次出现的 M 个不同 image_index。两参数都在 manifest 记录；
    * QA 的 program 当作 oracle 计划（当前阶段）；**不读取 QA 的 answer** 作为
      预测，也不使用任何 GT 能力标签。
    """
    started = time.perf_counter()
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_absolute():
        ckpt_path = Path.cwd() / ckpt_path
    checkpoint_path = ckpt_path
    if split not in SPLIT_QA_FILES:
        raise ValueError(f"split 必须是 {list(SPLIT_QA_FILES)}，收到 {split!r}")
    if split == "val-test" and not final:
        raise ValueError("split=val-test 仅允许在显式 final=True（--final）时使用；开发请用 val-dev")
    if limit_questions is not None and limit_questions <= 0:
        raise ValueError("limit_questions 必须为正整数")
    if limit_images is not None and limit_images <= 0:
        raise ValueError("limit_images 必须为正整数")

    expected_qa_name = Path(SPLIT_QA_FILES[split]).name
    qa_path = Path(qa_file) if qa_file is not None else Path(SPLIT_QA_FILES[split])
    if not qa_path.is_absolute():
        qa_path = Path.cwd() / qa_path
    if not Path(derived_path).is_absolute():
        derived_path = Path.cwd() / derived_path
    if Path(qa_path).name != expected_qa_name:
        raise ValueError(
            f"split={split} 只允许 {expected_qa_name}，收到 {Path(qa_path).name}；"
            "val-test 仅供 --final 最终评测"
        )
    qa_records = load_qa(qa_path, limit=limit_questions)
    if limit_images is not None:
        keep: list[int] = []
        for rec in qa_records:
            idx = int(rec["image_index"])
            if idx not in keep:
                keep.append(idx)
                if len(keep) >= limit_images:
                    break
        keep_set = set(keep)
        qa_records = [rec for rec in qa_records if int(rec["image_index"]) in keep_set]
    if not qa_records:
        raise ValueError("没有可推理的 QA 记录（检查 --limit-questions / --limit-images）")

    partition = SPLIT_PARTITIONS[split]
    image_indices = sorted({int(rec["image_index"]) for rec in qa_records})
    records = load_derived_records(
        derived_path, partition=partition, image_indices=image_indices
    )
    missing_images = sorted(set(image_indices) - set(records))
    if missing_images:
        raise ValueError(
            f"derived_boxes 缺少 partition={partition} 的 image_index {missing_images[:10]}"
            f"{'...' if len(missing_images) > 10 else ''}"
        )
    evidence = {idx: evidence_from_record(rec) for idx, rec in records.items()}
    for idx, ev in evidence.items():
        if ev.image_path is None:
            raise ValueError(f"image_index={idx} 的 derived 记录缺少 image_path")

    specs_by_image, query_counts = _enumerate_queries(qa_records)

    predictor = CheckpointPredictor(
        checkpoint_path,
        device=device,
        batch_size=batch_size,
        query_batch_size=query_batch_size,
        reuse_image_features=reuse_image_features,
    )
    image_t0 = time.perf_counter()
    image_predictions = predictor.predict_images([evidence[idx] for idx in image_indices])
    image_elapsed = time.perf_counter() - image_t0
    query_t0 = time.perf_counter()
    query_predictions = predictor.predict_queries_grouped(evidence, specs_by_image)
    query_elapsed = time.perf_counter() - query_t0

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = write_prediction_tables(image_predictions, query_predictions, out_dir)
    image_sha = sha256_file(paths["image_predictions"])
    query_sha = sha256_file(paths["query_predictions"])
    meta = predictor.meta
    node_id = expert_id or meta.get("node") or predictor.expert.node_id or ckpt_path.parent.name
    mock_backbone = bool(meta.get("mock_backbone", False))
    elapsed = time.perf_counter() - started
    notes = [
        "Predictions are model outputs only (no GT color/shape/spatial/count); "
        "derived boxes + size/material oracle context are inputs as in E5.",
        "Program source: oracle QA program (current stage); R(t) is not used for prediction.",
    ]
    if smoke:
        notes.insert(0, "PIPELINE SMOKE: 小样本管线冒烟，不是模型性能结论。")
    if mock_backbone:
        notes.append("mock_backbone=true: backbone 是随机小网络，不代表真实 C/DINOv3 等权重。")
    if split == "val-test":
        notes.append("FINAL evaluation split=val-test; 仅最终评测使用。")
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "tool": "scripts/dump_e5_predictions.py / src/adtl/e5/checkpoint_provider.py",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": _rel(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "expert": node_id,
        "node": meta.get("node") or node_id,
        "native_capability": meta.get("native_capability") or predictor.expert.native_capability,
        "mock_backbone": mock_backbone,
        "train_scope": meta.get("train_scope"),
        "run_id": meta.get("run_id"),
        "phase": meta.get("phase"),
        "pool": dict(pool_info) if pool_info else None,
        "split": split,
        "partition": partition,
        "qa_file": _rel(qa_path),
        "qa_file_bytes": Path(qa_path).stat().st_size,
        "derived_boxes": _rel(derived_path),
        "limit_questions": limit_questions,
        "limit_images": limit_images,
        "n_questions": len(qa_records),
        "n_images": len(image_indices),
        "n_query_qa_rows": len(query_predictions),
        **query_counts,
        "batch_size": int(batch_size),
        "query_batch_size": int(query_batch_size),
        "reuse_image_features": bool(reuse_image_features),
        "device": str(device),
        "final": bool(final),
        "smoke": bool(smoke),
        "run_label": run_label or ("pipeline_smoke" if smoke else None),
        "result_kind": "model_predictions",
        "notes": notes,
        "files": {
            "image_predictions": Path(paths["image_predictions"]).name,
            "query_predictions": Path(paths["query_predictions"]).name,
            "manifest": "manifest.json",
        },
        "image_predictions_sha256": image_sha,
        "query_predictions_sha256": query_sha,
        "elapsed_seconds": round(elapsed, 3),
        "image_elapsed_seconds": round(image_elapsed, 3),
        "query_elapsed_seconds": round(query_elapsed, 3),
        "environment": _env_info(predictor.device),
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    manifest["output_dir"] = _rel(out_dir)
    manifest["manifest_path"] = _rel(manifest_path)
    return manifest
