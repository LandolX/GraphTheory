"""E1/E2 原生评测指标（纯 numpy，无 sklearn 依赖）。

口径（写进 docs/13）：
  - color / shape（object-level）：accuracy、macro-F1（仅在 y_true 中出现的类别上平均）、
    macro-F1-all（全部类别都计入、缺失类 F1=0）、逐类 precision/recall/F1/support、混淆矩阵。
  - spatial（pair-level）：4 个独立二值谓词各自 accuracy/precision/recall/F1；
    macro-F1 = 4 个谓词 F1 的均值；exact-match = 4-bit 全对的比例；另报 bit accuracy。
  - count-exist：count（0..10）accuracy / MAE / RMSE；exist（no/yes）accuracy / macro-F1。
  - 所有指标都是 val-dev 上的原生监督指标；不代表 GPU 完整训练结果。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .labels import COLOR_CLASSES, EXIST_CLASSES, SHAPE_CLASSES, SPATIAL_PREDICATES


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict:
    yt = np.asarray(list(y_true), dtype=np.int64)
    yp = np.asarray(list(y_pred), dtype=np.int64)
    n = int(yt.size)
    n_classes = len(class_names)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "macro_f1": 0.0, "macro_f1_all": 0.0, "per_class": {}, "confusion_matrix": []}
    if yt.shape != yp.shape:
        raise ValueError(f"y_true/y_pred 长度不一致: {yt.shape} vs {yp.shape}")
    if (yt.min() < 0 or yt.max() >= n_classes or yp.min() < 0 or yp.max() >= n_classes):
        raise ValueError("标签下标越界")

    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(yt.tolist(), yp.tolist()):
        confusion[t, p] += 1

    per_class: dict[str, dict] = {}
    f1s_present: list[float] = []
    f1s_all: list[float] = []
    for c in range(n_classes):
        tp = int(confusion[c, c])
        support = int(confusion[c, :].sum())
        pred_count = int(confusion[:, c].sum())
        precision = _safe_div(tp, pred_count)
        recall = _safe_div(tp, support)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class[class_names[c]] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "pred_count": pred_count,
        }
        if support > 0:
            f1s_present.append(f1)
        f1s_all.append(f1)

    return {
        "n": n,
        "accuracy": _safe_div(int((yt == yp).sum()), n),
        "macro_f1": float(np.mean(f1s_present)) if f1s_present else 0.0,
        "macro_f1_all": float(np.mean(f1s_all)) if f1s_all else 0.0,
        "macro_f1_definition": "mean over classes with support>0 in y_true",
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "class_names": list(class_names),
    }


def spatial_metrics(y_true: Sequence[Sequence[int]], y_pred: Sequence[Sequence[int]]) -> dict:
    yt = np.asarray(list(y_true), dtype=np.int64)
    yp = np.asarray(list(y_pred), dtype=np.int64)
    if yt.ndim != 2 or yt.shape[1] != len(SPATIAL_PREDICATES):
        raise ValueError(f"spatial 标签应为 [N,4]，实际 {yt.shape}")
    if yt.shape != yp.shape:
        raise ValueError(f"y_true/y_pred 形状不一致: {yt.shape} vs {yp.shape}")
    n = int(yt.shape[0])
    per_pred: dict[str, dict] = {}
    f1s: list[float] = []
    for i, name in enumerate(SPATIAL_PREDICATES):
        t = yt[:, i]
        p = yp[:, i]
        tp = int(((t == 1) & (p == 1)).sum())
        fp = int(((t == 0) & (p == 1)).sum())
        fn = int(((t == 1) & (p == 0)).sum())
        tn = int(((t == 0) & (p == 0)).sum())
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_pred[name] = {
            "accuracy": _safe_div(tp + tn, n),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support_pos": int(t.sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
        f1s.append(f1)
    return {
        "n": n,
        "per_predicate": per_pred,
        "predicate_order": list(SPATIAL_PREDICATES),
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "bit_accuracy": float((yt == yp).mean()) if n else 0.0,
        "exact_match": float((yt == yp).all(axis=1).mean()) if n else 0.0,
    }


def count_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    yt = np.asarray(list(y_true), dtype=np.float64)
    yp = np.asarray(list(y_pred), dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true/y_pred 长度不一致: {yt.shape} vs {yp.shape}")
    n = int(yt.size)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "mae": 0.0, "rmse": 0.0, "per_class": {}}
    err = yp - yt
    per_class: dict[str, dict] = {}
    for c in range(11):
        mask = yt == c
        if mask.any():
            per_class[str(c)] = {
                "support": int(mask.sum()),
                "exact": int(((yp == yt) & mask).sum()),
                "mae": float(np.abs(err[mask]).mean()),
            }
    return {
        "n": n,
        "accuracy": float((yt == yp).mean()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "per_class": per_class,
    }


def exist_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    return classification_metrics(y_true, y_pred, EXIST_CLASSES)


def color_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    return classification_metrics(y_true, y_pred, COLOR_CLASSES)


def shape_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    return classification_metrics(y_true, y_pred, SHAPE_CLASSES)


def count_exist_metrics(
    count_true: Sequence[int],
    count_pred: Sequence[int],
    exist_true: Sequence[int],
    exist_pred: Sequence[int],
) -> dict:
    return {
        "count": count_metrics(count_true, count_pred),
        "exist": exist_metrics(exist_true, exist_pred),
        "n_count": int(len(count_true)),
        "n_exist": int(len(exist_true)),
    }
