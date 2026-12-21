"""E1/E2 训练/评测工具：种子、设备、loss、评测循环、KD、版本信息。"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import ADTL_ROOT, rel_to_root
from .data import (
    NativeSampleSource,
    batch_to_device,
    collate_samples,
    make_batches,
    transform_from_model_config,
)
from .labels import (
    CAPABILITIES,
    COLOR_TO_ID,
    COLOR_CLASSES,
    EXIST_CLASSES,
    SHAPE_CLASSES,
    SHAPE_TO_ID,
    SPATIAL_PREDICATES,
)
from .metrics import (
    classification_metrics,
    color_metrics,
    count_exist_metrics,
    exist_metrics,
    shape_metrics,
    spatial_metrics,
)


# --------------------------------------------------------------------------- #
# 基础
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(arg: str = "auto") -> torch.device:
    arg = str(arg or "auto").lower()
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"请求 device={arg}，但本机 torch.cuda.is_available()=False（本地冒烟请用 cpu/auto）")
    return torch.device(arg)


def env_info(device: torch.device | None = None) -> dict:
    import transformers
    import timm

    info = {
        "torch": torch.__version__,
        "torchvision": getattr(__import__("torchvision"), "__version__", "?"),
        "transformers": transformers.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "python": __import__("sys").version.split()[0],
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"),
    }
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info


def version_info() -> dict:
    """架构/接口版本，写入 metrics/meta 便于复核。"""
    from . import __version__

    return {"adtl": __version__, "pipeline": "E1/E2 minimal closed loop", "schema_version": 1}


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def default_transform(expert) -> object:
    return transform_from_model_config(expert.model_cfg)


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def compute_supervised_loss(out: dict, batch: dict) -> tuple[torch.Tensor, dict]:
    capability = batch["capability"]
    targets = batch["targets"]
    if targets is None:
        raise ValueError("无标签 batch 不能计算监督损失")
    if capability == "color":
        logits = out["color_logits"][:, 0, :]
        loss = F.cross_entropy(logits, targets)
        return loss, {"ce": float(loss.detach())}
    if capability == "shape":
        logits = out["shape_logits"][:, 0, :]
        loss = F.cross_entropy(logits, targets)
        return loss, {"ce": float(loss.detach())}
    if capability == "spatial":
        logits = out["spatial_logits"][:, 0, 1, :]
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        return loss, {"bce": float(loss.detach())}
    if capability == "count":
        ats = batch["answer_types"]
        count_idx = [i for i, a in enumerate(ats) if a == "count"]
        exist_idx = [i for i, a in enumerate(ats) if a == "exist"]
        loss = out["count_logits"].new_zeros(())
        parts: dict = {}
        if count_idx:
            lc = F.cross_entropy(out["count_logits"][count_idx], targets[count_idx])
            loss = loss + lc
            parts["count_ce"] = float(lc.detach())
        if exist_idx:
            le = F.cross_entropy(out["exist_logits"][exist_idx], targets[exist_idx])
            loss = loss + le
            parts["exist_ce"] = float(le.detach())
        if not parts:
            raise ValueError("count batch 中没有任何 count/exist 记录")
        return loss, parts
    raise ValueError(f"未知 capability: {capability!r}")


def compute_kd_loss(student_out: dict, teacher_out: dict, batch: dict, temperature: float = 2.0) -> torch.Tensor:
    """输出分布 KD：CE/BCE 的 soft-target 版本；跨架构不需要特征同维。

    - color/shape：KL(student||teacher) * T^2
    - spatial：对 4 个独立二值谓词用 teacher sigmoid 作 soft target 的 BCE
    - count：按 answer_type 分别对 count / exist 做 KL
    """
    capability = batch["capability"]
    t = float(temperature)
    if capability in ("color", "shape"):
        key = f"{capability}_logits"
        s = student_out[key][:, 0, :] / t
        q = teacher_out[key][:, 0, :] / t
        return F.kl_div(F.log_softmax(s, dim=-1), F.softmax(q, dim=-1), reduction="batchmean") * (t * t)
    if capability == "spatial":
        s = student_out["spatial_logits"][:, 0, 1, :]
        q = teacher_out["spatial_logits"][:, 0, 1, :]
        return F.binary_cross_entropy_with_logits(s, torch.sigmoid(q))
    if capability == "count":
        ats = batch["answer_types"]
        count_idx = [i for i, a in enumerate(ats) if a == "count"]
        exist_idx = [i for i, a in enumerate(ats) if a == "exist"]
        loss = student_out["count_logits"].new_zeros(())
        if count_idx:
            s = student_out["count_logits"][count_idx] / t
            q = teacher_out["count_logits"][count_idx] / t
            loss = loss + F.kl_div(F.log_softmax(s, -1), F.softmax(q, -1), reduction="batchmean") * (t * t)
        if exist_idx:
            s = student_out["exist_logits"][exist_idx] / t
            q = teacher_out["exist_logits"][exist_idx] / t
            loss = loss + F.kl_div(F.log_softmax(s, -1), F.softmax(q, -1), reduction="batchmean") * (t * t)
        return loss
    raise ValueError(f"未知 capability: {capability!r}")


def compute_grouped_supervised_loss(out: dict, batch: dict) -> tuple[torch.Tensor, dict]:
    """grouped-by-image 训练损失：batch 的 targets/target_mask 覆盖一张图内全部对象或有序对。

    - color/shape: out[<cap>_logits] 为 [B,N,C]，targets 为 [B,N]（只对有效对象求 CE）
    - spatial: out["spatial_logits"] 为 [B,N,N,4]，targets 为 [B,N,N,4]（只对有效有序对求 BCE）
    与 `compute_supervised_loss` 的逐对象/逐对 CE/BCE 是同一类监督目标，只是在 batch 内
    把所有有效标签一起平均；effective batch 标签数会比 old sample-mode 大。
    """
    capability = batch["capability"]
    target_mask = batch.get("target_mask")
    targets = batch.get("targets")
    if targets is None or target_mask is None:
        raise ValueError("grouped batch 需要 targets 与 target_mask")
    target_mask = target_mask.bool()
    if capability in ("color", "shape"):
        logits = out[f"{capability}_logits"]
        valid = target_mask
        if not bool(valid.any()):
            raise ValueError(f"{capability} grouped batch 没有有效对象标签")
        loss = F.cross_entropy(logits[valid], targets[valid])
        return loss, {"ce": float(loss.detach())}
    if capability == "spatial":
        logits = out["spatial_logits"]
        valid = target_mask
        if not bool(valid.any()):
            raise ValueError("spatial grouped batch 没有有效对数")
        loss = F.binary_cross_entropy_with_logits(logits[valid], targets[valid])
        return loss, {"bce": float(loss.detach())}
    raise ValueError(f"未知 grouped capability: {capability!r}")


# --------------------------------------------------------------------------- #
# 训练循环
# --------------------------------------------------------------------------- #
def run_training(
    expert,
    capability: str,
    epoch_iter_factory: Callable[[int], Iterable],
    *,
    epochs: int,
    batch_size: int,
    lr: float | None,
    weight_decay: float,
    grad_clip: float,
    max_steps: int,
    device: torch.device,
    transform=None,
    teacher=None,
    kd_weight: float = 0.0,
    kd_temperature: float = 2.0,
    log: Callable[[str], None] = print,
) -> dict:
    """通用训练循环。epoch_iter_factory(epoch) 返回 Sample 可迭代对象（每次重新开始一个 epoch）。"""
    # 设备放置必须在构造优化器/开始训练之前完成：E1 的 build_expert_from_node 只建 CPU 模型，
    # 若调用方传 --device cuda 而模型仍留在 CPU，首步前向会报 CPU/GPU dtype 不一致（2026-12-18 云端踩过）。
    device = torch.device(device)
    expert.to(device)
    transform = transform or default_transform(expert)
    params = [p for p in expert.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("没有可训练参数：请先 set_train_scope")
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    compute_kd = teacher is not None and kd_weight > 0
    if teacher is not None:
        teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    history: list[dict] = []
    steps = 0
    epochs_run = 0
    loss_value = None
    for epoch in range(int(epochs)):
        epochs_run += 1
        expert.train()
        epoch_losses: list[float] = []
        for samples in make_batches(epoch_iter_factory(epoch), batch_size):
            batch = collate_samples(samples, transform, expert.program_tokenizer)
            batch = batch_to_device(batch, device)
            out = expert(
                batch["images"],
                batch["boxes"],
                batch["box_mask"],
                batch["program_func"],
                batch["program_val"],
                batch["program_mask"],
                capability=capability,
            )
            loss, parts = compute_supervised_loss(out, batch)
            if compute_kd:
                with torch.no_grad():
                    t_out = teacher(
                        batch["images"],
                        batch["boxes"],
                        batch["box_mask"],
                        batch["program_func"],
                        batch["program_val"],
                        batch["program_mask"],
                        capability=capability,
                    )
                kd = compute_kd_loss(out, t_out, batch, kd_temperature)
                loss = loss + float(kd_weight) * kd
                parts["kd"] = float(kd.detach())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
            optimizer.step()
            steps += 1
            loss_value = float(loss.detach())
            epoch_losses.append(loss_value)
            rec = {
                "epoch": epoch,
                "step": steps,
                "n_samples": len(samples),
                "loss": loss_value,
                "loss_parts": parts,
            }
            history.append(rec)
            log(f"  [epoch {epoch}] step {steps} n={len(samples)} loss={loss_value:.6f} parts={parts}")
            if max_steps and steps >= int(max_steps):
                break
        if max_steps and steps >= int(max_steps):
            log(f"  达到 --max-steps={max_steps}，提前结束")
            break

    return {
        "steps": steps,
        "epochs_requested": int(epochs),
        "epochs_run": epochs_run,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "max_steps": int(max_steps),
        "kd_enabled": bool(compute_kd),
        "kd_weight": float(kd_weight) if compute_kd else 0.0,
        "kd_temperature": float(kd_temperature) if compute_kd else None,
        "final_loss": loss_value,
        "history": history,
    }


def run_grouped_training(
    expert,
    capability: str,
    batch_iter_factory: Callable[[int], Iterable[dict]],
    *,
    epochs: int,
    batch_size: int,
    lr: float | None,
    weight_decay: float,
    grad_clip: float,
    max_steps: int,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> dict:
    """grouped-by-image 的 E1 训练循环；`batch_size` 是每批图像数，不是对象/对数。

    batches 由 `NativeGroupedSource.iter_batches` 生成；一次 forward 输出整图全部对象/对，
    损失只在有效标签上平均。数据仍只来自 native-train；不改标签、不改评测。
    """
    device = torch.device(device)
    expert.to(device)
    params = [p for p in expert.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("没有可训练参数：请先 set_train_scope")
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    history: list[dict] = []
    steps = 0
    epochs_run = 0
    loss_value = None
    for epoch in range(int(epochs)):
        epochs_run += 1
        expert.train()
        epoch_losses: list[float] = []
        for batch in batch_iter_factory(epoch):
            batch = batch_to_device(batch, device)
            out = expert(
                batch["images"],
                batch["boxes"],
                batch["box_mask"],
                batch["program_func"],
                batch["program_val"],
                batch["program_mask"],
                capability=capability,
            )
            loss, parts = compute_grouped_supervised_loss(out, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
            optimizer.step()
            steps += 1
            loss_value = float(loss.detach())
            epoch_losses.append(loss_value)
            n_img = int(batch["images"].shape[0])
            n_labels = int(batch["target_mask"].sum()) if batch.get("target_mask") is not None else 0
            rec = {
                "epoch": epoch,
                "step": steps,
                "n_images": n_img,
                "n_labels": n_labels,
                "loss": loss_value,
                "loss_parts": parts,
            }
            history.append(rec)
            log(f"  [epoch {epoch}] step {steps} n_img={n_img} n_labels={n_labels} loss={loss_value:.6f} parts={parts}")
            if max_steps and steps >= int(max_steps):
                break
        if max_steps and steps >= int(max_steps):
            log(f"  达到 --max-steps={max_steps}，提前结束")
            break
    return {
        "steps": steps,
        "epochs_requested": int(epochs),
        "epochs_run": epochs_run,
        "batch_size": int(batch_size),
        "batch_size_unit": "images",
        "train_mode": "grouped",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "max_steps": int(max_steps),
        "kd_enabled": False,
        "kd_weight": 0.0,
        "kd_temperature": None,
        "final_loss": loss_value,
        "history": history,
    }


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #
def _iter_limited(iterable: Iterable, limit: int) -> Iterator:
    if not limit:
        yield from iterable
        return
    n = 0
    for x in iterable:
        yield x
        n += 1
        if n >= limit:
            return


@torch.no_grad()
def evaluate_capability(
    expert,
    capability: str,
    *,
    limit: int = 0,
    batch_size: int = 16,
    device: torch.device | str = "cpu",
    transform=None,
    log: Callable[[str], None] | None = None,
    dump_predictions: str | Path | None = None,
) -> dict:
    """在 val-dev 上评测指定 capability（训练只用 native-train；评测固定 val-dev）。

    limit=0 表示整个 val-dev partition；>0 只取前 limit 条（小样本冒烟）。
    """
    if capability not in CAPABILITIES:
        raise ValueError(f"未知 capability: {capability!r}")
    if transform is None:
        transform = default_transform(expert)
    device = torch.device(device)
    expert.to(device)
    expert.eval()
    tokenizer = expert.program_tokenizer

    source = NativeSampleSource(capability, "val-dev", max_samples=limit, shuffle_buffer=1, seed=0)
    samples_iter = source.iter_samples(epoch=0)

    y_true: list = []
    y_pred: list = []
    count_true: list[int] = []
    count_pred: list[int] = []
    exist_true: list[int] = []
    exist_pred: list[int] = []
    records: list[dict] = []
    n_batches = 0
    t0 = time.time()

    for samples in make_batches(_iter_limited(samples_iter, limit), batch_size):
        batch = collate_samples(samples, transform, tokenizer)
        batch = batch_to_device(batch, device)
        out = expert(
            batch["images"],
            batch["boxes"],
            batch["box_mask"],
            batch["program_func"],
            batch["program_val"],
            batch["program_mask"],
            capability=capability,
        )
        n_batches += 1
        if capability == "color":
            logits = out["color_logits"][:, 0, :]
            preds = logits.argmax(dim=-1).cpu().tolist()
            truth = batch["targets"].cpu().tolist()
            y_true.extend(truth)
            y_pred.extend(preds)
            if dump_predictions is not None:
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                for i, s in enumerate(samples):
                    records.append({"capability": "color", "meta": s.meta, "target": COLOR_CLASSES[truth[i]], "prediction": COLOR_CLASSES[preds[i]], "probs": probs[i]})
        elif capability == "shape":
            logits = out["shape_logits"][:, 0, :]
            preds = logits.argmax(dim=-1).cpu().tolist()
            truth = batch["targets"].cpu().tolist()
            y_true.extend(truth)
            y_pred.extend(preds)
            if dump_predictions is not None:
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                for i, s in enumerate(samples):
                    records.append({"capability": "shape", "meta": s.meta, "target": SHAPE_CLASSES[truth[i]], "prediction": SHAPE_CLASSES[preds[i]], "probs": probs[i]})
        elif capability == "spatial":
            logits = out["spatial_logits"][:, 0, 1, :]
            probs = torch.sigmoid(logits.float())
            preds = (probs > 0.5).long().cpu().tolist()
            truth = batch["targets"].long().cpu().tolist()
            y_true.extend(truth)
            y_pred.extend(preds)
            if dump_predictions is not None:
                for i, s in enumerate(samples):
                    records.append({"capability": "spatial", "meta": s.meta, "target": truth[i], "prediction": preds[i], "probs": probs[i].cpu().tolist()})
        elif capability == "count":
            count_logits = out["count_logits"]
            exist_logits = out["exist_logits"]
            cpred = count_logits.argmax(dim=-1).cpu().tolist()
            epred = exist_logits.argmax(dim=-1).cpu().tolist()
            truth = batch["targets"].cpu().tolist()
            cprobs = torch.softmax(count_logits.float(), dim=-1).cpu().tolist()
            eprobs = torch.softmax(exist_logits.float(), dim=-1).cpu().tolist()
            for i, s in enumerate(samples):
                at = batch["answer_types"][i]
                if at == "count":
                    count_true.append(truth[i])
                    count_pred.append(cpred[i])
                elif at == "exist":
                    exist_true.append(truth[i])
                    exist_pred.append(epred[i])
                else:
                    raise ValueError(f"未知 answer_type: {at!r}")
                if dump_predictions is not None:
                    records.append(
                        {
                            "capability": "count",
                            "answer_type": at,
                            "meta": s.meta,
                            "program": s.program,
                            "target": truth[i],
                            "prediction": cpred[i] if at == "count" else epred[i],
                            "count_probs": cprobs[i],
                            "exist_probs": eprobs[i],
                        }
                    )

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

    if dump_predictions is not None:
        p = Path(dump_predictions)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    result = {
        "capability": capability,
        "partition": "val-dev",
        "n": int(n),
        "limit": int(limit),
        "batch_size": int(batch_size),
        "n_batches": n_batches,
        "seconds": round(time.time() - t0, 3),
        "metrics": metrics,
        "predictions_dumped": str(rel_to_root(dump_predictions)) if dump_predictions is not None else None,
    }
    if log is not None:
        log(f"  eval {capability} on val-dev: n={n} " + _metric_summary(capability, metrics))
    return result


def _metric_summary(capability: str, metrics: dict) -> str:
    if capability in ("color", "shape"):
        return f"acc={metrics.get('accuracy', 0):.4f} macro_f1={metrics.get('macro_f1', 0):.4f}"
    if capability == "spatial":
        return (
            f"bit_acc={metrics.get('bit_accuracy', 0):.4f} macro_f1={metrics.get('macro_f1', 0):.4f} "
            f"exact={metrics.get('exact_match', 0):.4f}"
        )
    c = metrics.get("count", {})
    e = metrics.get("exist", {})
    return (
        f"count_acc={c.get('accuracy', 0):.4f} count_mae={c.get('mae', 0):.4f} "
        f"exist_acc={e.get('accuracy', 0):.4f} exist_macro_f1={e.get('macro_f1', 0):.4f}"
    )


def evaluate_all_capabilities(
    expert,
    *,
    limit: int = 0,
    batch_size: int = 16,
    device: torch.device | str = "cpu",
    transform=None,
    log: Callable[[str], None] | None = None,
) -> dict:
    """返回 {'by_capability': {cap: result}}；用于检查统一四头接口（非本域头为随机初始化）。"""
    out = {}
    for cap in CAPABILITIES:
        out[cap] = evaluate_capability(expert, cap, limit=limit, batch_size=batch_size, device=device, transform=transform, log=log)
    return {"by_capability": out, "partition": "val-dev", "limit": int(limit), "native_capability": expert.native_capability}
