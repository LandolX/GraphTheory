#!/usr/bin/env python3
"""Exist-only fine-tune of an existing CountReader (task-27).

Train only on final op=exist train queries; optionally repeat all4-exist queries
to upweight them (deterministic oversampling). Evaluate on val-dev op=exist:
overall exist, all4 exist, and by |R|. No val-test; no production files changed.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ADTL_ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from adtl.count_v2.data import FeatureStore, QueryCollator, load_queries  # noqa: E402
from adtl.count_v2.model import CountReader  # noqa: E402
from adtl.count_v2.train import _batch_to_device, resolve_device  # noqa: E402

ALL4 = {"color", "shape", "spatial", "count"}


def is_all4(q: dict) -> bool:
    return set(q.get("R") or []) == ALL4


def predict_exist(model, queries, store, *, batch_size=128, device="cpu"):
    model.eval()
    collator = QueryCollator()
    out_rows = []
    for start in range(0, len(queries), batch_size):
        chunk = queries[start : start + batch_size]
        batch = collator.collate(chunk, {"val-dev": store, "native-train": store, "probe": store})
        batch = _batch_to_device(batch, torch.device(device))
        with torch.no_grad():
            out = model(
                batch["feats"], batch["boxes"], batch["box_mask"],
                batch["program_func"], batch["program_val"], batch["program_mask"], batch["op"],
                geom=batch.get("geom"),
            )
        probs = torch.softmax(out["exist_logits"].float(), dim=-1)[:, 1].cpu().tolist()
        preds = out["exist_logits"].argmax(dim=-1).cpu().tolist()
        for q, p, pr in zip(chunk, preds, probs):
            out_rows.append({
                "qid": str(q["qid"]), "image_key": q["image_key"], "op": q["op"],
                "label": int(q["label"]), "pred": int(p), "prob_yes": float(pr),
                "R": list(q.get("R") or []), "all4": is_all4(q), "r_size": len(set(q.get("R") or [])),
            })
    return out_rows


def summarize(rows):
    def acc(rs):
        n = len(rs)
        c = sum(1 for r in rs if int(r["label"]) == int(r["pred"]))
        return {"n": n, "correct": c, "accuracy": (c / n if n else None)}
    ex = [r for r in rows if r["op"] == "exist"]
    return {
        "exist_all": acc(ex),
        "all4_exist": acc([r for r in ex if r["all4"]]),
        "exist_by_r_size": {str(k): acc([r for r in ex if r["r_size"] == k]) for k in (1, 2, 3, 4)},
        "all4_exist_by_gold": {
            "yes": acc([r for r in ex if r["all4"] and int(r["label"]) == 1]),
            "no": acc([r for r in ex if r["all4"] and int(r["label"]) == 0]),
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Exist-only fine-tune of CountReader")
    ap.add_argument("--init-checkpoint", required=True)
    ap.add_argument("--train-queries", required=True)
    ap.add_argument("--train-features", required=True)
    ap.add_argument("--val-queries", required=True)
    ap.add_argument("--val-features", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--all4-repeat", type=int, default=1)
    ap.add_argument("--only-all4", action="store_true", help="train only on all4-exist queries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--freeze-encoders", action="store_true")
    ap.add_argument("--log-prefix", default="[exist-ft]")
    args = ap.parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = resolve_device(args.device)
    train_store = FeatureStore.load(args.train_features)
    val_store = FeatureStore.load(args.val_features)
    train_all = [q for q in load_queries(args.train_queries) if q["op"] == "exist" and q["image_key"] in train_store]
    if args.only_all4:
        train_all = [q for q in train_all if is_all4(q)]
    val_all = [q for q in load_queries(args.val_queries) if q["op"] == "exist" and q["image_key"] in val_store]
    train_q = []
    for q in train_all:
        if is_all4(q):
            train_q.extend([q] * max(1, int(args.all4_repeat)))
        else:
            train_q.append(q)
    # repeat all4 means one baseline copy + (repeat-1) extra; if repeat=1 no extra
    # (the loop above repeats plain all4; non-all4 once). total for all4 repeat=R is R copies.
    print(f"{args.log_prefix} train_exist={len(train_all)} train_used={len(train_q)} all4_train={sum(is_all4(q) for q in train_all)} "
          f"all4_repeat={args.all4_repeat} val_exist={len(val_all)} device={dev}", flush=True)
    model = CountReader.load(args.init_checkpoint, device=dev)
    if args.freeze_encoders:
        for name in ("object_encoder", "program_encoder"):
            for p in getattr(model, name).parameters():
                p.requires_grad = False
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    collator = QueryCollator()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time(); history = []; total_steps = 0; best_all4 = None; best_payload = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_q)))
        random.Random(args.seed + epoch).shuffle(order)
        epoch_loss = 0.0; epoch_steps = 0
        for start in range(0, len(order), args.batch_size):
            if args.max_steps and total_steps >= args.max_steps:
                break
            chunk = [train_q[i] for i in order[start:start + args.batch_size]]
            batch = collator.collate(chunk, {"native-train": train_store})
            batch = _batch_to_device(batch, dev)
            out = model(
                batch["feats"], batch["boxes"], batch["box_mask"],
                batch["program_func"], batch["program_val"], batch["program_mask"], batch["op"],
                geom=batch.get("geom"),
            )
            loss = F.cross_entropy(out["exist_logits"], batch["labels"])
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total_steps += 1; epoch_steps += 1; epoch_loss += float(loss.detach().cpu())
            if total_steps % 20 == 0:
                print(f"{args.log_prefix} epoch={epoch} step={total_steps} loss={epoch_loss/max(epoch_steps,1):.4f}", flush=True)
            if args.max_steps and total_steps >= args.max_steps:
                break
        rows = predict_exist(model, val_all, val_store, batch_size=args.batch_size, device=dev)
        sm = summarize(rows)
        hist = {"epoch": epoch, "steps": total_steps, "train_loss": epoch_loss / max(epoch_steps, 1), "elapsed_s": time.time() - started, "val": sm}
        history.append(hist)
        if best_all4 is None or sm["all4_exist"]["accuracy"] > best_all4:
            best_all4 = sm["all4_exist"]["accuracy"]
            best_payload = {"epoch": epoch, "step": total_steps, "val": sm}
            model.eval(); model.save(str(out_dir / "best_reader.pt"))
            (out_dir / "best_metrics.json").write_text(json.dumps(best_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{args.log_prefix} epoch={epoch} val_exist={sm['exist_all']['correct']}/{sm['exist_all']['n']} "
              f"all4_exist={sm['all4_exist']['correct']}/{sm['all4_exist']['n']} "
              f"all4_acc={sm['all4_exist']['accuracy']:.4f} byR="
              + ",".join(f"{k}:{v['correct']}/{v['n']}" for k, v in sm["exist_by_r_size"].items() if v["n"]), flush=True)
    # final eval
    rows = predict_exist(model, val_all, val_store, batch_size=args.batch_size, device=dev)
    sm = summarize(rows)
    model.eval(); model.save(str(out_dir / "reader.pt"))
    metrics = {
        "schema_version": 1, "stage": "count_v2_exist_explore_finetune",
        "init_checkpoint": str(args.init_checkpoint), "train_queries": len(train_all), "train_used": len(train_q),
        "all4_train": sum(is_all4(q) for q in train_all), "all4_repeat": int(args.all4_repeat), "only_all4": bool(args.only_all4),
        "val_exist": len(val_all), "epochs": int(args.epochs), "completed_steps": total_steps,
        "batch_size": int(args.batch_size), "lr": float(args.lr), "weight_decay": float(args.weight_decay),
        "seed": int(args.seed), "device": str(dev), "freeze_encoders": bool(args.freeze_encoders),
        "history": history, "final": sm, "best": best_payload,
        "checkpoint": str(out_dir / "reader.pt"), "best_checkpoint": str(out_dir / "best_reader.pt"),
        "elapsed_s": time.time() - started,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "per_query.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"final": sm, "elapsed_s": metrics["elapsed_s"], "steps": total_steps}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
