#!/usr/bin/env python3
"""Plot one qualitative E5 composite-task example from a v1 target checkpoint.

This is a visualisation of one *selected* local E5 task, not a performance
estimate. It consumes the local prediction tables produced by
``dump_e5_predictions.py`` and the per-question result from
``eval_composite.py``. The final answer is taken from the E5 D query head;
a separate set-mode execution is used only to visualise the program trace.

Example:
  .venv/bin/python scripts/plot_v1_composite_example.py \
    --qa-id val:3 --qa-file temp_work/v1-gpu-gate/vis_v1/qa_val_dev.jsonl \
    --predictions-dir temp_work/v1-gpu-gate/vis_v1/dump \
    --eval-dir temp_work/v1-gpu-gate/vis_v1/eval \
    --checkpoint temp_work/v1-gpu-gate/e5-target-D04-valdev-s0/target/D-count-large/model.pt \
    --meta temp_work/v1-gpu-gate/e5-target-D04-valdev-s0/target/D-count-large/meta.json \
    --full-metrics temp_work/v1-gpu-gate/e5_quick_fetched/temp_work/v1-gpu-gate/e5-target-D04-valdev-s0/e5_eval_full/metrics.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
from pathlib import Path
from textwrap import wrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

from adtl.e5.adapters import (  # noqa: E402
    build_expert_provider,
    load_image_predictions,
    load_query_predictions,
)
from adtl.e5.oracle import evidence_from_record, load_derived_records  # noqa: E402
from adtl.e5.program_executor import ProgramExecutor  # noqa: E402

DERIVED_PATH = ROOT / "datasets/derived/clevr_capability/derived_boxes.jsonl"

BG = "#F4EEE2"
CARD = "#FFFDF7"
DARK = "#1F2D33"
MUTED = "#627178"
TEAL = "#2A9D8F"
TEAL_DARK = "#1F776D"
AMBER = "#B96616"
RED = "#A93226"
GREEN = "#287A3D"
LINE = "#D8CDBB"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def filter_label(node: dict) -> str:
    f = str(node["function"])
    v = str(node["value_inputs"][0])
    if f in ("filter_size", "filter_color", "filter_shape"):
        return v
    return f"{f.removeprefix('filter_')}={v}"


def analyze_program(program, set_trace: dict):
    """Extract the connected filter/unique/relate chain for the simple example."""
    funcs = [str(n["function"]) for n in program]
    if "unique" not in funcs or "relate" not in funcs:
        raise ValueError("This plotter currently supports unique→relate→count/exist examples")
    u = funcs.index("unique")
    pre_nodes = []
    j = u - 1
    while j >= 0 and funcs[j].startswith("filter_"):
        pre_nodes.append(j)
        j = int(program[j]["inputs"][0])
    pre_nodes = list(reversed(pre_nodes))

    block_set = set_trace.get(u)
    if not isinstance(block_set, list) or len(block_set) != 1:
        raise ValueError(f"unique node did not resolve to exactly one predicted object: {block_set!r}")
    block = int(block_set[0])

    r = funcs.index("relate", u + 1)
    if funcs[r] != "relate":
        raise ValueError("expected the node after unique to be relate")
    relation = str(program[r]["value_inputs"][0])
    rel_set = set_trace.get(r)
    if not isinstance(rel_set, list):
        raise ValueError(f"relate node trace missing: {rel_set!r}")

    post_nodes = []
    j = r + 1
    while j < len(program) - 1 and funcs[j].startswith("filter_"):
        post_nodes.append(j)
        j += 1
    if j != len(program) - 1:
        raise ValueError("expected filters between relate and the final count/exist node")
    final_node = len(program) - 1
    final_func = funcs[final_node]
    if final_func not in ("count", "exist"):
        raise ValueError(f"unsupported final node: {final_func}")
    if post_nodes:
        final_set = set_trace.get(post_nodes[-1])
    else:
        final_set = rel_set
    if not isinstance(final_set, list):
        raise ValueError(f"final condition set trace missing: {final_set!r}")

    return {
        "pre_nodes": pre_nodes,
        "post_nodes": post_nodes,
        "block": block,
        "relation": relation,
        "rel_node": r,
        "rel_set": rel_set,
        "final_node": final_node,
        "final_func": final_func,
        "final_set": final_set,
        "pre_labels": [filter_label(program[i]) for i in pre_nodes],
        "post_labels": [filter_label(program[i]) for i in post_nodes],
    }


def load_inputs(args):
    qa_path = resolve(args.qa_file)
    qa = next(r for r in read_jsonl(qa_path) if r["id"] == args.qa_id)
    img_idx = int(qa["image_index"])
    pred_dir = resolve(args.predictions_dir)
    eval_dir = resolve(args.eval_dir)
    checkpoint = resolve(args.checkpoint)
    meta_path = resolve(args.meta)

    image_pred = load_image_predictions(pred_dir / "image_predictions.jsonl")
    query_pred = load_query_predictions(pred_dir / "query_predictions.jsonl")
    if img_idx not in image_pred:
        raise KeyError(f"no image prediction for {img_idx}")
    provider = build_expert_provider(
        image_predictions=image_pred,
        query_predictions=query_pred,
        name="D04-target",
    )
    derived = load_derived_records(DERIVED_PATH, partition="val-dev", image_indices=[img_idx])[img_idx]
    evidence = evidence_from_record(derived)
    set_res = ProgramExecutor(provider, count_source="set").execute(
        qa["program"], evidence, qa_id=qa["id"], keep_trace=True
    )
    head_res = ProgramExecutor(provider, count_source="head").execute(
        qa["program"], evidence, qa_id=qa["id"], keep_trace=True
    )
    per_q = next(
        r for r in read_jsonl(eval_dir / "per_question.jsonl") if r["id"] == args.qa_id
    )
    if head_res.answer != per_q["pred"]:
        raise RuntimeError(
            f"local head execution ({head_res.answer}) != eval per_question pred ({per_q['pred']})"
        )
    meta = json.load(open(meta_path, encoding="utf-8"))
    full_metrics = None
    if args.full_metrics:
        fm_path = resolve(args.full_metrics)
        if fm_path.exists():
            full_metrics = json.load(open(fm_path, encoding="utf-8"))
    return {
        "qa": qa,
        "qa_path": qa_path,
        "image_index": img_idx,
        "derived": derived,
        "image_pred": image_pred[img_idx],
        "query_pred": query_pred.get(args.qa_id),
        "provider": provider,
        "per_q": per_q,
        "set_res": set_res,
        "head_res": head_res,
        "meta": meta,
        "checkpoint": checkpoint,
        "meta_path": meta_path,
        "pred_dir": pred_dir,
        "eval_dir": eval_dir,
        "full_metrics": full_metrics,
        "full_metrics_path": resolve(args.full_metrics) if args.full_metrics else None,
    }


def draw(args) -> None:
    ex = load_inputs(args)
    qa = ex["qa"]
    img_pred = ex["image_pred"]
    per_q = ex["per_q"]
    meta = ex["meta"]
    chain = analyze_program(qa["program"], ex["set_res"].trace)
    block = chain["block"]
    final_set = [int(x) for x in chain["final_set"]]
    block_role = " ".join(chain["pre_labels"]) if chain["pre_labels"] else "object"
    post_role = " ".join(chain["post_labels"]) if chain["post_labels"] else "related object"
    final_role = f"{post_role} {chain['relation']} of #{block}"

    objs = sorted(ex["derived"]["objects"], key=lambda o: o["object_index"])
    image_path = ROOT / qa["image_path"]
    img = Image.open(image_path).convert("RGB")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": DARK,
            "axes.edgecolor": LINE,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
        }
    )
    fig = plt.figure(figsize=(16, 10.8), dpi=180, facecolor=BG)

    fig.text(
        0.04,
        0.965,
        "One Target Expert Answers a Four-Capability Composite Question",
        fontsize=24,
        fontweight="bold",
        color=DARK,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        0.925,
        "D-count-large (Sam) · v1 plan D04, val-dev s0, seed 0 · CLEVR val-dev image 0 · question val:3",
        fontsize=13.2,
        color=MUTED,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        0.884,
        "DEVELOPMENT RUN (state = val-dev) · local one-question E5 inference · selected illustrative example, not a performance estimate.",
        fontsize=12.5,
        color=RED,
        fontweight="bold",
        ha="left",
        va="top",
    )

    # Left: image with derived boxes.
    ax_img = fig.add_axes([0.04, 0.32, 0.46, 0.4585])
    ax_img.imshow(img)
    ax_img.set_xlim(0, img.width)
    ax_img.set_ylim(img.height, 0)
    ax_img.axis("off")
    used_ids = {block, *final_set}
    for o in objs:
        x0, y0, x1, y1 = o["box"]
        used = o["object_index"] in used_ids
        edge = AMBER if used else TEAL
        ax_img.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=edge,
                linewidth=2.2,
                joinstyle="round",
            )
        )
        ax_img.text(
            x0 + 3,
            y0 + 3,
            f"#{o['object_index']}",
            fontsize=8.5,
            color=DARK,
            fontweight="bold",
            ha="left",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.45",
                facecolor="#FFFFFF",
                edgecolor=edge,
                linewidth=0.9,
                alpha=0.93,
            ),
        )

    fig.text(
        0.04,
        0.292,
        "Boxes are derived approximations (not GT). Orange outline = objects used in the program trace.",
        fontsize=9.4,
        color=MUTED,
    )

    # Right: card.
    ax = fig.add_axes([0.53, 0.31, 0.44, 0.454])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    card = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=0.8,
        edgecolor=LINE,
        facecolor=CARD,
        transform=ax.transAxes,
        clip_on=False,
        zorder=-1,
    )
    ax.add_patch(card)

    x0 = 0.055
    ax.text(x0, 0.965, "QUESTION", fontsize=9.2, color=MUTED, fontweight="bold", va="top")
    question = qa["question"]
    ax.text(
        x0,
        0.925,
        "\n".join(wrap(question, width=47)),
        fontsize=13.2,
        color=DARK,
        va="top",
        linespacing=1.25,
    )
    ax.text(x0, 0.775, "REQUIRED CAPABILITIES  R(t)", fontsize=9.2, color=MUTED, fontweight="bold", va="top")
    ax.text(
        x0,
        0.738,
        "color  ·  shape  ·  spatial  ·  count (exist)",
        fontsize=12.0,
        color=TEAL_DARK,
        fontweight="bold",
        va="top",
    )
    ax.text(
        x0,
        0.688,
        "Solver: D-count-large (Sam) — one target, its own four heads.",
        fontsize=10.2,
        color=MUTED,
        va="top",
    )
    ax.text(
        x0,
        0.628,
        "OBJECT-LEVEL PREDICTIONS  (model; size is oracle context)",
        fontsize=9.2,
        color=MUTED,
        fontweight="bold",
        va="top",
    )

    header_y = 0.592
    row_y = 0.555
    row_dy = 0.033
    ax.text(x0, header_y, "ID", fontsize=9.4, color=MUTED, fontweight="bold", va="top")
    ax.text(x0 + 0.101, header_y, "COLOR", fontsize=9.4, color=MUTED, fontweight="bold", va="top")
    ax.text(x0 + 0.296, header_y, "SHAPE", fontsize=9.4, color=MUTED, fontweight="bold", va="top")
    ax.text(x0 + 0.512, header_y, "SIZE", fontsize=9.4, color=MUTED, fontweight="bold", va="top")
    ax.text(x0 + 0.651, header_y, "TRACE ROLE", fontsize=9.4, color=MUTED, fontweight="bold", va="top")

    colors = img_pred.color
    shapes = img_pred.shape
    for o in objs:
        i = int(o["object_index"])
        role = ""
        if i == block:
            role = block_role
        elif i in final_set:
            role = final_role
        role_color = AMBER if role else DARK
        weight = "bold" if role else "normal"
        ax.text(x0, row_y, f"#{i}", fontsize=10.1, color=role_color, fontweight=weight, va="top")
        ax.text(x0 + 0.101, row_y, colors[i], fontsize=10.1, color=role_color, fontweight=weight, va="top")
        ax.text(x0 + 0.296, row_y, shapes[i], fontsize=10.1, color=role_color, fontweight=weight, va="top")
        ax.text(x0 + 0.512, row_y, o["size"], fontsize=10.1, color=role_color, fontweight=weight, va="top")
        if role:
            ax.text(x0 + 0.651, row_y, role, fontsize=9.0, color=role_color, fontweight=weight, va="top")
        row_y -= row_dy

    # Program trace.
    trace_top = 0.362
    trace_bottom = 0.145
    trace = FancyBboxPatch(
        (x0, trace_bottom),
        0.885,
        trace_top - trace_bottom,
        boxstyle="round,pad=0.014,rounding_size=0.012",
        linewidth=0.8,
        edgecolor="#D9C9AD",
        facecolor="#F8F1E3",
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(trace)
    ax.text(
        x0 + 0.022,
        0.338,
        "PROGRAM TRACE  (predicted labels; set check for visualisation)",
        fontsize=8.8,
        color=MUTED,
        fontweight="bold",
        va="top",
        zorder=2,
    )
    pre_text = " + ".join(chain["pre_labels"]) if chain["pre_labels"] else "scene"
    trace_lines = [
        f"{pre_text}  →  #{block}",
        f"{chain['relation']} of #{block}  →  {{{', '.join(str(i) for i in chain['rel_set'])}}}",
        f"{post_role}  →  {{{', '.join(str(i) for i in final_set)}}}",
        (
            f"{chain['final_func']} head: {ex['head_res'].answer}    "
            f"(set trace: {ex['set_res'].answer})"
        ),
    ]
    ty = 0.300
    for line in trace_lines:
        ax.text(
            x0 + 0.022,
            ty,
            line,
            fontsize=9.7,
            color=DARK,
            va="top",
            zorder=2,
        )
        ty -= 0.041

    # Answer band.
    correct = bool(per_q.get("correct"))
    answer_y = 0.052
    answer_box = FancyBboxPatch(
        (x0, answer_y),
        0.885,
        0.074,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=0,
        facecolor="#E7F2E7" if correct else "#F7E4E1",
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(answer_box)
    ax.text(
        x0 + 0.025,
        answer_y + 0.038,
        f"PREDICTED ANSWER:  {str(per_q['pred']).upper()}",
        fontsize=12.4,
        color=GREEN if correct else RED,
        fontweight="bold",
        va="center",
        zorder=2,
    )
    ax.text(
        x0 + 0.70,
        answer_y + 0.038,
        f"GOLD:  {str(per_q['gold']).upper()}",
        fontsize=10.4,
        color=MUTED,
        fontweight="bold",
        va="center",
        zorder=2,
    )

    # Footer context and caveats.
    iq = meta.get("initial_target_q", {})
    fq = meta.get("final_target_q", {})
    if iq and fq:
        fig.text(
            0.04,
            0.255,
            "Target q (32 val-dev states): "
            + " · ".join(
                f"{k} {iq.get(k, float('nan')):.3f}→{fq.get(k, float('nan')):.3f}"
                for k in ("color", "shape", "spatial", "count")
            )
            + ".",
            fontsize=9.2,
            color=MUTED,
        )
    full_text = ""
    if ex["full_metrics"]:
        full_text = (
            f" Full val-dev E5 run (same target, cloud GPU): "
            f"{ex['full_metrics'].get('exact_match', float('nan')):.4f} exact match "
            f"({ex['full_metrics'].get('n_total')} questions)."
        )
    fig.text(
        0.04,
        0.220,
        "Local one-question E5 inference on CPU; plan D04: A→D, B→C, then C→D."
        + full_text
        + " This figure is a selected example, not a performance estimate.",
        fontsize=9.2,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.185,
        "Boxes are derived (not GT); size/material and R(t) are oracle context; no GT color/shape/spatial/count labels are used for predictions. "
        "The final exist/count answer uses the D query head; set-mode execution is only a visual trace. Val-dev only; val-test was not read.",
        fontsize=9.0,
        color=MUTED,
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    manifest = {
        "schema_version": 1,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "figure": str(args.out_png.relative_to(ROOT)) if args.out_png.is_relative_to(ROOT) else str(args.out_png),
        "figure_sha256": sha256(args.out_png),
        "setting": "v1 single-target, plan D04, val-dev s0, seed 0 (development run)",
        "solver": "one target D-count-large using its own four heads",
        "checkpoint": str(ex["checkpoint"].relative_to(ROOT)) if ex["checkpoint"].is_relative_to(ROOT) else str(ex["checkpoint"]),
        "checkpoint_sha256": sha256(ex["checkpoint"]),
        "qa_id": qa["id"],
        "image_index": ex["image_index"],
        "question": qa["question"],
        "required_capabilities": qa.get("R"),
        "predicted_answer": per_q["pred"],
        "gold_answer": per_q["gold"],
        "correct": per_q.get("correct"),
        "set_mode_answer": ex["set_res"].answer,
        "answer_source": "D query head (head mode); set-mode trace is diagnostic only",
        "object_predictions": [
            {
                "id": int(o["object_index"]),
                "pred_color": colors[int(o["object_index"])],
                "pred_shape": shapes[int(o["object_index"])],
                "size_oracle": o["size"],
                "used_in_trace": int(o["object_index"]) in used_ids,
            }
            for o in objs
        ],
        "trace": {
            "pre_filters": chain["pre_labels"],
            "unique_object": block,
            "relation": chain["relation"],
            "relate_set": chain["rel_set"],
            "post_filters": chain["post_labels"],
            "final_set": final_set,
            "head_answer": ex["head_res"].answer,
            "set_answer": ex["set_res"].answer,
        },
        "target_q": {"initial": iq, "final": fq},
        "local_environment_note": args.local_env_note,
        "full_val_dev_metrics": (
            {
                "exact_match": ex["full_metrics"].get("exact_match"),
                "n_total": ex["full_metrics"].get("n_total"),
                "smoke": ex["full_metrics"].get("smoke"),
                "result_kind": ex["full_metrics"].get("result_kind"),
                "path": str(ex["full_metrics_path"]),
            }
            if ex["full_metrics"]
            else None
        ),
        "sources": {
            str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha256(p)
            for p in [
                ex["qa_path"],
                DERIVED_PATH,
                ex["pred_dir"] / "image_predictions.jsonl",
                ex["pred_dir"] / "query_predictions.jsonl",
                ex["eval_dir"] / "per_question.jsonl",
                ex["meta_path"],
            ]
        },
        "caveat": (
            "Selected illustrative example from a local one-question E5 run using the D04 val-dev s0 target checkpoint "
            "(state partition = val-dev, E5 = val-dev; development only). Not a random sample or performance estimate; "
            "full-run metric is shown for context only. No val-test data read."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out_png}")
    print(f"wrote {args.out_json}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qa-id", default="val:3")
    ap.add_argument("--qa-file", default="temp_work/v1-gpu-gate/vis_v1/qa_val_dev.jsonl")
    ap.add_argument("--predictions-dir", default="temp_work/v1-gpu-gate/vis_v1/dump")
    ap.add_argument("--eval-dir", default="temp_work/v1-gpu-gate/vis_v1/eval")
    ap.add_argument(
        "--checkpoint",
        default="temp_work/v1-gpu-gate/e5-target-D04-valdev-s0/target/D-count-large/model.pt",
    )
    ap.add_argument(
        "--meta",
        default="temp_work/v1-gpu-gate/e5-target-D04-valdev-s0/target/D-count-large/meta.json",
    )
    ap.add_argument(
        "--full-metrics",
        default="temp_work/v1-gpu-gate/e5_quick_fetched/temp_work/v1-gpu-gate/e5-target-D04-valdev-s0/e5_eval_full/metrics.json",
    )
    ap.add_argument("--out-png", default="docs/figures/composite_task_example_v1_D04_valdev_s0.png")
    ap.add_argument("--out-json", default="docs/figures/composite_task_example_v1_D04_valdev_s0.json")
    ap.add_argument(
        "--local-env-note",
        default=(
            "Local .venv has transformers 4.49.0; the target checkpoint uses transformers 5.16.1 "
            "ViT state-dict names. Local one-question inference remapped ViT keys and left zero-init "
            "head-scope adapters at identity; val:3 image/query predictions match the cloud full-run dump."
        ),
        help="Technical note stored in the manifest (not printed in the figure).",
    )
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.qa_file = str(resolve(args.qa_file))
    args.predictions_dir = str(resolve(args.predictions_dir))
    args.eval_dir = str(resolve(args.eval_dir))
    args.checkpoint = str(resolve(args.checkpoint))
    args.meta = str(resolve(args.meta))
    args.out_png = resolve(args.out_png)
    args.out_json = resolve(args.out_json)
    if args.full_metrics:
        args.full_metrics = str(resolve(args.full_metrics))
    draw(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
