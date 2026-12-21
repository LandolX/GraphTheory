"""在给定带标签样本上评测 CapabilityExpert（与 docs/13 指标一致）。

与 `adtl.train.evaluate_capability` 的 val-dev 路径使用相同 metrics 函数；
额外支持外部传入的带标签样本（E4 meta-train 内部划分、E3 state/final）。
"""
from __future__ import annotations

import time
from typing import Sequence

import torch

from ..data import batch_to_device, collate_samples, make_batches, transform_from_model_config
from ..labels import CAPABILITIES
from ..metrics import color_metrics, count_exist_metrics, shape_metrics, spatial_metrics


def metric_accuracy(capability: str, metrics: dict) -> float:
    """从 metrics 中提取“能力准确率”标量（用于 known 阈值/state/reward）：
    color/shape -> accuracy；spatial -> bit_accuracy；count -> (count 正确 + exist 正确)/(n_count+n_exist)。
    """
    if capability in ("color", "shape"):
        return float(metrics.get("accuracy", 0.0))
    if capability == "spatial":
        return float(metrics.get("bit_accuracy", 0.0))
    if capability == "count":
        n_c = int(metrics.get("count", {}).get("n", 0) or 0)
        n_e = int(metrics.get("exist", {}).get("n", 0) or 0)
        acc_c = float(metrics.get("count", {}).get("accuracy", 0.0))
        acc_e = float(metrics.get("exist", {}).get("accuracy", 0.0))
        return (acc_c * n_c + acc_e * n_e) / (n_c + n_e) if (n_c + n_e) else 0.0
    raise ValueError(f"未知 capability {capability!r}")


@torch.no_grad()
def evaluate_samples(
    expert,
    capability: str,
    samples: Sequence,
    *,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
    transform=None,
    log=None,
) -> dict:
    """在给定带标签 Sample 序列上评测 expert 的 capability，返回 {n, metrics, seconds}。"""
    if capability not in CAPABILITIES:
        raise ValueError(f"未知 capability {capability!r}")
    if not samples:
        raise ValueError(f"evaluate_samples: capability={capability} 的样本为空")
    dev = torch.device(device)
    transform = transform or transform_from_model_config(expert.model_cfg)
    expert.eval()
    y_true: list = []
    y_pred: list = []
    count_true: list[int] = []
    count_pred: list[int] = []
    exist_true: list[int] = []
    exist_pred: list[int] = []
    t0 = time.time()
    for batch_samples in make_batches(samples, batch_size):
        batch = collate_samples(batch_samples, transform, expert.program_tokenizer)
        batch = batch_to_device(batch, dev)
        out = expert(
            batch["images"], batch["boxes"], batch["box_mask"],
            batch["program_func"], batch["program_val"], batch["program_mask"],
            capability=capability,
        )
        if capability == "color":
            preds = out["color_logits"][:, 0, :].argmax(dim=-1).cpu().tolist()
            truth = batch["targets"].cpu().tolist()
            y_true.extend(truth)
            y_pred.extend(preds)
        elif capability == "shape":
            preds = out["shape_logits"][:, 0, :].argmax(dim=-1).cpu().tolist()
            truth = batch["targets"].cpu().tolist()
            y_true.extend(truth)
            y_pred.extend(preds)
        elif capability == "spatial":
            logits = out["spatial_logits"][:, 0, 1, :]
            preds = (torch.sigmoid(logits.float()) > 0.5).long().cpu().tolist()
            truth = batch["targets"].long().cpu().tolist()
            y_true.extend(truth)
            y_pred.extend(preds)
        else:  # count
            cpred = out["count_logits"].argmax(dim=-1).cpu().tolist()
            epred = out["exist_logits"].argmax(dim=-1).cpu().tolist()
            truth = batch["targets"].cpu().tolist()
            ats = batch.get("answer_types") or []
            for i, at in enumerate(ats):
                if at == "count":
                    count_true.append(int(truth[i]))
                    count_pred.append(int(cpred[i]))
                elif at == "exist":
                    exist_true.append(int(truth[i]))
                    exist_pred.append(int(epred[i]))
                else:
                    raise ValueError(f"未知 answer_type {at!r}")
    if capability == "color":
        metrics = color_metrics(y_true, y_pred)
        n = len(y_true)
    elif capability == "shape":
        metrics = shape_metrics(y_true, y_pred)
        n = len(y_true)
    elif capability == "spatial":
        metrics = spatial_metrics(y_true, y_pred)
        n = len(y_true)
    else:
        metrics = count_exist_metrics(count_true, count_pred, exist_true, exist_pred)
        n = len(count_true) + len(exist_true)
    result = {
        "capability": capability,
        "n": int(n),
        "metrics": metrics,
        "accuracy": metric_accuracy(capability, metrics),
        "seconds": round(time.time() - t0, 3),
    }
    if log is not None:
        log(f"      eval {capability}: n={n} acc={result['accuracy']:.4f} ({result['seconds']}s)")
    return result


__all__ = ["evaluate_samples", "metric_accuracy"]
