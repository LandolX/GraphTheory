"""E3 蒸馏算子：teacher -> student 的输出分布 KD + 可选 K-shot support 监督。

与 E1/E2 共用：
  - `adtl.train.compute_kd_loss`（输出分布 KD：color/shape/count KL×T²，spatial soft-BCE）
  - `adtl.train.compute_supervised_loss`（K-shot support 监督：CE/BCE）
  - `adtl.data.collate_samples` / `CapabilityExpert.forward` 统一接口
学生默认 head scope；teacher eval + no_grad；跨架构/不同 normalization 时 teacher/student 各自用
自己的 transform 对同一批样本预处理（不使用任何标签做 KD）。
"""
from __future__ import annotations

import random
import time
from typing import Callable, Sequence

import torch

from ..data import batch_to_device, collate_samples, transform_from_model_config
from ..labels import CAPABILITIES
from ..train import compute_kd_loss, compute_supervised_loss


def _make_batch(samples: Sequence, model) -> dict:
    transform = transform_from_model_config(model.model_cfg)
    batch = collate_samples(samples, transform, model.program_tokenizer)
    # probe count 样本 label=None，collate 不会填 answer_types；KD 需要用它分 count/exist
    if batch["capability"] == "count" and batch.get("answer_types") is None:
        batch["answer_types"] = [s.answer_type for s in samples]
    return batch


def kd_transfer(
    teacher,
    student,
    capability: str,
    probe_samples: Sequence,
    support_samples: Sequence,
    *,
    teacher_id: str | None = None,
    student_id: str | None = None,
    kd_weight: float = 1.0,
    support_weight: float = 1.0,
    kd_steps: int = 1,
    probe_batch_size: int = 4,
    support_batch_size: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    temperature: float = 2.0,
    scope: str = "head",
    device: str | torch.device = "cpu",
    seed: int = 0,
    grad_clip: float = 1.0,
    log: Callable[[str], None] | None = None,
) -> dict:
    """对一个有向能力迁移 (teacher -> student, capability) 执行 kd_steps 个优化步。

    组合语义：
      loss = kd_weight * KD(teacher→student on probe) + support_weight * sup(student on support labels)
      - support_samples 为空 / support_weight=0：纯 probe KD；
      - kd_weight=0 且 support_samples 非空：K-shot only（无 teacher 前向；但调用方/边仍决定“哪些能力可迁移”）；
      - 全为 0：不训练（返回 steps=0）。
    """
    if capability not in CAPABILITIES:
        raise ValueError(f"未知 capability {capability!r}")
    if kd_steps < 0:
        raise ValueError("kd_steps 必须 ≥0")
    kd_weight = float(kd_weight)
    support_weight = float(support_weight)
    use_kd = kd_weight > 0 and len(probe_samples) > 0
    use_support = support_weight > 0 and len(support_samples) > 0
    if kd_weight > 0 and not probe_samples:
        raise ValueError("kd_weight>0 但没有 probe 样本")
    if not use_kd and not use_support:
        return {
            "capability": capability,
            "teacher": teacher_id,
            "student": student_id,
            "scope": scope,
            "steps": 0,
            "kd_weight": kd_weight,
            "support_weight": support_weight,
            "kd_loss": None,
            "support_loss": None,
            "total_loss": None,
            "history": [],
            "n_probe": len(probe_samples),
            "n_support": len(support_samples),
            "probe_batch_size": int(probe_batch_size),
            "support_batch_size": int(support_batch_size),
            "trainable_params": 0,
            "seconds": 0.0,
            "note": "kd_weight/support 权重均为 0 或无可用样本：未训练",
        }

    t0 = time.time()
    dev = torch.device(device)
    if kd_weight > 0:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.to(dev)
    student.to(dev)
    student.set_train_scope(scope, capability)
    student.train()
    torch.manual_seed(int(seed))
    rng = random.Random(int(seed))
    params = [p for p in student.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("学生没有可训练参数（head package 为空？）")
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    trainable_params = int(sum(p.numel() for p in params))

    history: list[dict] = []
    last = {"kd_loss": None, "support_loss": None, "total_loss": None}
    steps = 0
    for step in range(int(kd_steps)):
        loss = torch.zeros((), device=dev)
        parts: dict = {}
        if use_kd:
            k = min(int(probe_batch_size), len(probe_samples)) if probe_batch_size and int(probe_batch_size) > 0 else len(probe_samples)
            p_idx = rng.sample(range(len(probe_samples)), k)
            p_samples = [probe_samples[i] for i in p_idx]
            s_batch = batch_to_device(_make_batch(p_samples, student), dev)
            out_s = student(
                s_batch["images"], s_batch["boxes"], s_batch["box_mask"],
                s_batch["program_func"], s_batch["program_val"], s_batch["program_mask"],
                capability=capability,
            )
            t_batch = batch_to_device(_make_batch(p_samples, teacher), dev)
            with torch.no_grad():
                out_t = teacher(
                    t_batch["images"], t_batch["boxes"], t_batch["box_mask"],
                    t_batch["program_func"], t_batch["program_val"], t_batch["program_mask"],
                    capability=capability,
                )
            kd = compute_kd_loss(out_s, out_t, s_batch, float(temperature))
            loss = loss + kd_weight * kd
            parts["kd_loss"] = float(kd.detach())
            last["kd_loss"] = parts["kd_loss"]
        if use_support:
            if support_batch_size and int(support_batch_size) > 0 and int(support_batch_size) < len(support_samples):
                s_idx = rng.sample(range(len(support_samples)), int(support_batch_size))
                sup_list = [support_samples[i] for i in s_idx]
            else:
                sup_list = list(support_samples)
            sup_batch = batch_to_device(_make_batch(sup_list, student), dev)
            out_sup = student(
                sup_batch["images"], sup_batch["boxes"], sup_batch["box_mask"],
                sup_batch["program_func"], sup_batch["program_val"], sup_batch["program_mask"],
                capability=capability,
            )
            sup_loss, _parts = compute_supervised_loss(out_sup, sup_batch)
            loss = loss + support_weight * sup_loss
            parts["support_loss"] = float(sup_loss.detach())
            last["support_loss"] = parts["support_loss"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
        optimizer.step()
        steps += 1
        last["total_loss"] = float(loss.detach())
        rec = {"step": step + 1, "total_loss": last["total_loss"], **parts}
        history.append(rec)
        if log is not None:
            log(f"      transfer {teacher_id}->{student_id} [{capability}] step {step + 1} loss={rec['total_loss']:.6f} {parts}")

    return {
        "capability": capability,
        "teacher": teacher_id,
        "student": student_id,
        "scope": scope,
        "steps": steps,
        "kd_weight": kd_weight,
        "support_weight": support_weight,
        "kd_loss": last["kd_loss"],
        "support_loss": last["support_loss"],
        "total_loss": last["total_loss"],
        "history": history,
        "n_probe": len(probe_samples),
        "n_support": len(support_samples),
        "probe_batch_size": int(probe_batch_size),
        "support_batch_size": int(support_batch_size),
        "trainable_params": trainable_params,
        "seconds": round(time.time() - t0, 3),
        "kd_enabled": bool(use_kd),
        "support_enabled": bool(use_support),
    }


__all__ = ["kd_transfer"]
