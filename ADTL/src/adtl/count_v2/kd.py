"""Count-capability KD: D-v2 teacher -> A target count reader on probe count nodes.

No GT labels are used for KD (probe records are unlabeled); teacher soft logits
are the only supervision.  Evaluation (if requested) uses val-dev labels only.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import FeatureStore, QueryCollator, load_queries, majority_constants
from .model import CountReader, CountReaderConfig
from .train import evaluate_reader, resolve_device


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    out = dict(batch)
    for k in ("feats", "boxes", "box_mask", "program_func", "program_val", "program_mask", "op", "labels"):
        out[k] = out[k].to(device)
    return out


def kd_train(
    *,
    teacher_checkpoint: str | Path,
    teacher_features: str | Path,
    student_features: str | Path,
    probe_queries_path: str | Path,
    out_dir: str | Path,
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 3e-4,
    temperature: float = 2.0,
    seed: int = 0,
    device: str = "cpu",
    student_init: str | Path | None = None,
    val_queries_path: str | Path | None = None,
    val_features: str | Path | None = None,
    train_queries_path: str | Path | None = None,
    membership_weight: float = 0.0,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    dev = resolve_device(device)
    teacher = CountReader.load(teacher_checkpoint, device=dev).eval()
    teacher_store = FeatureStore.load(teacher_features)
    student_store = FeatureStore.load(student_features)
    probe_queries = [q for q in load_queries(probe_queries_path) if q["image_key"] in teacher_store and q["image_key"] in student_store]
    if not probe_queries:
        raise RuntimeError("no probe queries with teacher+student features")
    if student_init:
        student = CountReader.load(student_init, device=dev)
        if int(student.config.feature_dim) != int(student_store.feature_dim):
            raise ValueError("student_init feature_dim != student features")
    else:
        tcfg = teacher.config.to_dict()
        tcfg["feature_dim"] = int(student_store.feature_dim)
        student = CountReader(CountReaderConfig.from_dict(tcfg)).to(dev)
    if membership_weight > 0 and not teacher.config.membership_head:
        raise ValueError("membership KD requested but teacher has no membership head")
    if membership_weight > 0 and not student.config.membership_head:
        raise ValueError("membership KD requested but student has no membership head")
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    collator = QueryCollator()
    history = []
    start_t = time.time()
    print(f"[count-v2-kd] teacher={teacher_checkpoint} student_feature_dim={student_store.feature_dim} "
          f"probe={len(probe_queries)} steps={steps} batch={batch_size} device={dev}", flush=True)
    step = 0
    while step < int(steps):
        order = list(range(len(probe_queries)))
        random.Random(seed + step).shuffle(order)
        for start in range(0, len(order), int(batch_size)):
            if step >= int(steps):
                break
            chunk = [probe_queries[i] for i in order[start : start + int(batch_size)]]
            tbatch = _batch_to_device(collator.collate(chunk, {"probe": teacher_store}), dev)
            sbatch = _batch_to_device(collator.collate(chunk, {"probe": student_store}), dev)
            with torch.no_grad():
                t_out = teacher(
                    tbatch["feats"], tbatch["boxes"], tbatch["box_mask"],
                    tbatch["program_func"], tbatch["program_val"], tbatch["program_mask"], tbatch["op"],
                    geom=tbatch.get("geom"),
                )
            s_out = student(
                sbatch["feats"], sbatch["boxes"], sbatch["box_mask"],
                sbatch["program_func"], sbatch["program_val"], sbatch["program_mask"], sbatch["op"],
                geom=sbatch.get("geom"),
            )
            losses = []
            op = sbatch["op"]
            cm = op == 0
            em = op == 1
            if bool(cm.any()):
                losses.append(F.kl_div(
                    F.log_softmax(s_out["count_logits"][cm] / temperature, dim=-1),
                    F.softmax(t_out["count_logits"][cm] / temperature, dim=-1),
                    reduction="batchmean",
                ) * (temperature ** 2))
            if bool(em.any()):
                losses.append(F.kl_div(
                    F.log_softmax(s_out["exist_logits"][em] / temperature, dim=-1),
                    F.softmax(t_out["exist_logits"][em] / temperature, dim=-1),
                    reduction="batchmean",
                ) * (temperature ** 2))
            if membership_weight > 0:
                # Dense object-membership KD: teacher's per-object inclusion probabilities.
                t_mem = torch.sigmoid(t_out["membership_logits"])
                s_mem = s_out["membership_logits"]
                box_mask = tbatch["box_mask"].bool()
                if bool(box_mask.any()):
                    losses.append(
                        membership_weight
                        * F.binary_cross_entropy_with_logits(s_mem[box_mask], t_mem[box_mask])
                    )
            loss = sum(losses) if losses else torch.tensor(0.0, device=dev)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 50 == 0:
                history.append({"step": step, "kd_loss": float(loss.detach().cpu()), "elapsed_s": time.time() - start_t})
                print(f"[count-v2-kd] step={step}/{steps} kd_loss={history[-1]['kd_loss']:.4f}", flush=True)
    student.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save(str(out_dir / "reader.pt"))
    result = {
        "schema_version": 1,
        "stage": "count_v2_kd",
        "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_features": str(teacher_features),
        "student_features": str(student_features),
        "student_init": str(student_init) if student_init else None,
        "membership_weight": float(membership_weight),
        "probe_queries": len(probe_queries),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "temperature": float(temperature),
        "seed": int(seed),
        "device": str(dev),
        "history": history,
        "checkpoint": str(out_dir / "reader.pt"),
        "elapsed_s": time.time() - start_t,
    }
    if val_queries_path and val_features:
        val_store = FeatureStore.load(val_features)
        val_queries = [q for q in load_queries(val_queries_path) if q["image_key"] in val_store]
        majority = majority_constants(load_queries(train_queries_path)) if train_queries_path else None
        val_metrics = evaluate_reader(student, val_queries, val_store, batch_size=64, device=dev, majority=majority)
        result["val"] = val_metrics
        all4 = val_metrics.get("subsets", {}).get("all4_final_count_exist", {})
        num = val_metrics.get("subsets", {}).get("all4_numeric_count", {})
        exi = val_metrics.get("subsets", {}).get("all4_exist", {})
        print(f"[count-v2-kd] val all4_final={all4.get('accuracy')} numeric={num.get('accuracy')} "
              f"exist={exi.get('accuracy')} n={all4.get('n')}", flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
