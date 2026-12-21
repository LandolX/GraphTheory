"""Train / evaluate the D-v2 count reader on precomputed object features."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import (
    FeatureStore,
    OP_TO_ID,
    QueryCollator,
    eval_subsets,
    load_queries,
    majority_constants,
    summarize_accuracy,
)
from .model import CountReader, CountReaderConfig


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _available_queries(queries: list[dict], store: FeatureStore) -> tuple[list[dict], int]:
    kept = [q for q in queries if q["image_key"] in store]
    return kept, len(queries) - len(kept)


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    out = dict(batch)
    for k in ("feats", "boxes", "box_mask", "geom", "program_func", "program_val", "program_mask", "op", "labels",
              "membership", "membership_mask"):
        if k in out:
            out[k] = out[k].to(device)
    return out


def _loss_for_batch(
    out: dict,
    batch: dict,
    *,
    membership_weight: float = 0.0,
    aux_weight: float = 1.0,
    count_sum_weight: float = 0.0,
) -> torch.Tensor:
    labels = batch["labels"]
    op = batch["op"]
    losses = []
    cm = op == 0
    em = op == 1
    if aux_weight > 0:
        if bool(cm.any()):
            losses.append(aux_weight * F.cross_entropy(out["count_logits"][cm], labels[cm]))
        if bool(em.any()):
            losses.append(aux_weight * F.cross_entropy(out["exist_logits"][em], labels[em]))
    if membership_weight > 0 and out.get("membership_logits") is not None:
        mem_logits = out["membership_logits"]
        mem_mask = batch.get("membership_mask")
        if mem_mask is not None and bool(mem_mask.any()):
            losses.append(
                membership_weight
                * F.binary_cross_entropy_with_logits(mem_logits[mem_mask], batch["membership"][mem_mask])
            )
            if count_sum_weight > 0 and bool(cm.any()):
                probs = torch.sigmoid(mem_logits)
                pred_sum = (probs * mem_mask.to(probs.dtype)).sum(dim=1)
                losses.append(count_sum_weight * F.smooth_l1_loss(pred_sum[cm], labels[cm].to(pred_sum.dtype)))
    if not losses:
        raise ValueError("batch has no labeled count/exist example")
    return sum(losses)


def _poisson_binomial_mode(probs: torch.Tensor, max_count: int = 10) -> torch.Tensor:
    """Mode of sum of independent Bernoulli probabilities, per row (0..max_count)."""
    b, n = probs.shape
    dp = torch.zeros((b, max_count + 1), dtype=probs.dtype, device=probs.device)
    dp[:, 0] = 1.0
    for j in range(n):
        p = probs[:, j].clamp(0.0, 1.0)
        new = dp * (1.0 - p).unsqueeze(1)
        upper = min(j + 1, max_count)
        new[:, 1 : upper + 1] += dp[:, :upper] * p.unsqueeze(1)
        dp = new
    return dp.argmax(dim=1)


def membership_count_pred(probs: torch.Tensor, decode: str = "round", max_count: int = 10) -> torch.Tensor:
    if decode == "round":
        return torch.round(probs.sum(dim=1)).clamp(0, max_count).to(torch.long)
    if decode == "threshold":
        return (probs > 0.5).sum(dim=1).clamp(0, max_count).to(torch.long)
    if decode == "mode":
        return _poisson_binomial_mode(probs, max_count=max_count)
    raise ValueError(f"unknown membership decode mode: {decode!r}")


@torch.no_grad()
def predict_reader(
    model: CountReader,
    queries: list[dict],
    store: FeatureStore,
    *,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    tokenizer=None,
    membership_decode: str = "round",
) -> list[int]:
    model.eval()
    dev = torch.device(device)
    collator = QueryCollator(tokenizer)
    preds: list[int] = []
    for start in range(0, len(queries), batch_size):
        chunk = queries[start : start + batch_size]
        batch = collator.collate(chunk, {"val-dev": store, "native-train": store, "probe": store})
        batch = _batch_to_device(batch, dev)
        out = model(
            batch["feats"], batch["boxes"], batch["box_mask"],
            batch["program_func"], batch["program_val"], batch["program_mask"], batch["op"],
            geom=batch.get("geom"),
        )
        op = batch["op"]
        if out.get("membership_logits") is not None:
            # D-v3: count = number of selected objects; exist = non-empty selected set.
            probs = torch.sigmoid(out["membership_logits"])
            if "box_mask" in batch:
                probs = probs * batch["box_mask"].to(probs.dtype)
            count_pred = membership_count_pred(probs, membership_decode)
            exist_pred = (probs.sum(dim=1) > 0.5).to(torch.long)
        else:
            count_pred = out["count_logits"].argmax(dim=-1)
            exist_pred = out["exist_logits"].argmax(dim=-1)
        pred = torch.where(op == 0, count_pred, exist_pred)
        preds.extend(int(x) for x in pred.cpu().tolist())
    return preds


def evaluate_reader(
    model: CountReader,
    queries: list[dict],
    store: FeatureStore,
    *,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    majority: dict | None = None,
    membership_decode: str = "round",
) -> dict:
    preds = predict_reader(model, queries, store, batch_size=batch_size, device=device, membership_decode=membership_decode)
    return summarize_accuracy(queries, preds, majority=majority)


def train_reader(
    *,
    train_queries_path: str | Path,
    train_features: str | Path,
    out_dir: str | Path,
    val_queries_path: str | Path | None = None,
    val_features: str | Path | None = None,
    epochs: int = 2,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    max_steps: int = 0,
    seed: int = 0,
    device: str = "cpu",
    config: CountReaderConfig | None = None,
    membership_path: str | Path | None = None,
    membership_weight: float = 0.0,
    aux_weight: float = 1.0,
    count_sum_weight: float = 0.0,
    log_prefix: str = "[count-v2]",
) -> dict:
    """Train a reader; return metrics (and write checkpoint + metrics.json)."""
    random.seed(seed)
    torch.manual_seed(seed)
    train_store = FeatureStore.load(train_features)
    train_queries, missing_train = _available_queries(load_queries(train_queries_path), train_store)
    if not train_queries:
        raise RuntimeError("no training queries have features; check query/feature partitions")
    membership_missing = 0
    if membership_path:
        membership = {}
        with open(membership_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                membership[str(row["qid"])] = row["membership"]
        for q in train_queries:
            bits = membership.get(str(q["qid"]))
            if bits is None:
                membership_missing += 1
            else:
                q["membership"] = bits
    majority = majority_constants(train_queries)
    geom_dim = 0
    if train_store.images:
        first = next(iter(train_store.images.values()))
        if first.get("geom") is not None:
            geom_dim = int(first["geom"].shape[-1])
    cfg = config or CountReaderConfig(feature_dim=train_store.feature_dim, geom_dim=geom_dim)
    if config is not None and int(cfg.geom_dim) != geom_dim and geom_dim:
        raise ValueError(f"config geom_dim={cfg.geom_dim} != train features geom_dim={geom_dim}")
    if membership_path:
        cfg.membership_head = True
    if int(cfg.feature_dim) != int(train_store.feature_dim):
        raise ValueError(f"config feature_dim={cfg.feature_dim} != train features {train_store.feature_dim}")
    dev = resolve_device(device)
    model = CountReader(cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    collator = QueryCollator()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_data = None
    if val_queries_path and val_features:
        val_store = FeatureStore.load(val_features)
        if int(val_store.feature_dim) != int(cfg.feature_dim):
            raise ValueError("val feature_dim != train feature_dim")
        val_queries, missing_val = _available_queries(load_queries(val_queries_path), val_store)
        val_data = (val_queries, val_store, missing_val)
    else:
        missing_val = 0
    total_steps = 0
    started = time.time()
    history = []
    print(f"{log_prefix} train={len(train_queries)} missing_train={missing_train} feature_dim={cfg.feature_dim} "
          f"val={len(val_data[0]) if val_data else 0} missing_val={missing_val} device={dev} "
          f"membership={bool(membership_path)} membership_missing={membership_missing}", flush=True)
    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = list(range(len(train_queries)))
        random.Random(seed + epoch).shuffle(order)
        epoch_loss = 0.0
        epoch_steps = 0
        for start in range(0, len(order), int(batch_size)):
            if max_steps and total_steps >= int(max_steps):
                break
            chunk = [train_queries[i] for i in order[start : start + int(batch_size)]]
            batch = collator.collate(chunk, {"native-train": train_store})
            batch = _batch_to_device(batch, dev)
            out = model(
                batch["feats"], batch["boxes"], batch["box_mask"],
                batch["program_func"], batch["program_val"], batch["program_mask"], batch["op"],
                geom=batch.get("geom"),
            )
            loss = _loss_for_batch(
                out, batch,
                membership_weight=membership_weight,
                aux_weight=aux_weight,
                count_sum_weight=count_sum_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_steps += 1
            epoch_steps += 1
            epoch_loss += float(loss.detach().cpu())
            if total_steps % 50 == 0:
                print(f"{log_prefix} epoch={epoch} step={total_steps} loss={epoch_loss / max(epoch_steps, 1):.4f}", flush=True)
        row = {"epoch": epoch, "steps": total_steps, "train_loss": epoch_loss / max(epoch_steps, 1), "elapsed_s": time.time() - started}
        if val_data:
            val_metrics = evaluate_reader(model, val_data[0], val_data[1], batch_size=batch_size, device=dev, majority=majority)
            row["val"] = val_metrics
            sub = val_metrics.get("subsets", {})
            all4 = sub.get("all4_final_count_exist", {})
            num = sub.get("all4_numeric_count", {})
            exi = sub.get("all4_exist", {})
            print(f"{log_prefix} epoch={epoch} val_all4_final={all4.get('accuracy')} "
                  f"(n={all4.get('n')}) numeric={num.get('accuracy')} exist={exi.get('accuracy')}", flush=True)
        history.append(row)
        if max_steps and total_steps >= int(max_steps):
            break
    model.eval()
    model.save(str(out_dir / "reader.pt"))
    metrics = {
        "schema_version": 1,
        "stage": "count_v2_reader",
        "train_queries": len(train_queries),
        "missing_train": missing_train,
        "val_queries": len(val_data[0]) if val_data else 0,
        "missing_val": missing_val,
        "config": cfg.to_dict(),
        "membership_path": str(membership_path) if membership_path else None,
        "membership_missing": int(membership_missing),
        "membership_weight": float(membership_weight),
        "aux_weight": float(aux_weight),
        "count_sum_weight": float(count_sum_weight),
        "majority_constants": majority,
        "epochs": int(epochs),
        "completed_steps": total_steps,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "seed": int(seed),
        "device": str(dev),
        "history": history,
        "checkpoint": str(out_dir / "reader.pt"),
        "elapsed_s": time.time() - started,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train D-v2 count reader (Phase 0)")
    ap.add_argument("--train-queries", required=True)
    ap.add_argument("--train-features", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-queries", default=None)
    ap.add_argument("--val-features", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--membership-file", default=None, help="D-v3 dense object-membership labels (training only)")
    ap.add_argument("--membership-weight", type=float, default=0.0)
    ap.add_argument("--aux-weight", type=float, default=1.0, help="weight of legacy 11-way/2-way CE heads")
    ap.add_argument("--count-sum-weight", type=float, default=0.0, help="aux L1 on sum(membership probabilities) vs count")
    args = ap.parse_args(argv)
    metrics = train_reader(
        train_queries_path=args.train_queries,
        train_features=args.train_features,
        out_dir=args.out_dir,
        val_queries_path=args.val_queries,
        val_features=args.val_features,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        seed=args.seed,
        device=args.device,
        membership_path=args.membership_file,
        membership_weight=args.membership_weight,
        aux_weight=args.aux_weight,
        count_sum_weight=args.count_sum_weight,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
