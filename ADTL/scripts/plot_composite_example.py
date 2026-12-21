#!/usr/bin/env python3
"""Plot a qualitative composite-task example from an E3-complete checkpoint.

This is a *visualisation of an existing trained checkpoint*, not a new model
result and not a replacement for the E5 aggregate evaluation. The checkpoint
used here is A-color-medium from E3 complete, seed 0 (the old setting: four
medium representatives, bidirectional KD). Only A-color-medium's own heads
produce the four required capabilities for this example.

Inputs (all local; val-dev only):
  - datasets/derived/clevr_capability/qa_val_dev.jsonl
  - datasets/derived/clevr_capability/derived_boxes.jsonl
  - temp_work/vis_demo/A-color-medium-l5/{image,query}_predictions.jsonl
  - temp_work/vis_demo/eval_single_A_l5/per_question.jsonl

Output:
  - docs/figures/composite_task_example_e3_complete_A_medium.png
  - docs/figures/composite_task_example_e3_complete_A_medium.json
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
from textwrap import wrap

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

QA_PATH = ROOT / "datasets/derived/clevr_capability/qa_val_dev.jsonl"
DERIVED_PATH = ROOT / "datasets/derived/clevr_capability/derived_boxes.jsonl"
PRED_DIR = ROOT / "temp_work/vis_demo/A-color-medium-l5"
EVAL_DIR = ROOT / "temp_work/vis_demo/eval_single_A_l5"
MODEL_PATH = ROOT / "results/e3/seed0/complete/checkpoints/A-color-medium/model.pt"
OUT_PNG = ROOT / "docs/figures/composite_task_example_e3_complete_A_medium.png"
OUT_JSON = ROOT / "docs/figures/composite_task_example_e3_complete_A_medium.json"

QA_ID = "val:3"
IMAGE_INDEX = 0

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


def load_example():
    qa = next(r for r in read_jsonl(QA_PATH) if r["id"] == QA_ID)
    derived = next(
        r
        for r in read_jsonl(DERIVED_PATH)
        if r.get("partition") == "val-dev" and r.get("image_index") == IMAGE_INDEX
    )
    image_pred = next(
        r for r in read_jsonl(PRED_DIR / "image_predictions.jsonl")
        if r["image_index"] == IMAGE_INDEX
    )
    query_pred = next(
        r for r in read_jsonl(PRED_DIR / "query_predictions.jsonl") if r["id"] == QA_ID
    )
    result = next(
        r for r in read_jsonl(EVAL_DIR / "per_question.jsonl") if r["id"] == QA_ID
    )

    objs = sorted(derived["objects"], key=lambda o: o["object_index"])
    colors = image_pred["color"]
    shapes = image_pred["shape"]
    spatial = image_pred["spatial"]
    obj_rows = []
    for o in objs:
        i = int(o["object_index"])
        obj_rows.append(
            {
                "id": i,
                "size": o["size"],
                "box": o["box"],
                "pred_color": colors[i],
                "pred_shape": shapes[i],
            }
        )

    # Simplified trace, computed from the predictions of A-color-medium.
    blocks = [
        o["id"]
        for o in obj_rows
        if o["size"] == "small" and o["pred_color"] == "gray" and o["pred_shape"] == "cube"
    ]
    if len(blocks) != 1:
        raise RuntimeError(f"expected one small gray cube, got {blocks}")
    block = blocks[0]
    spheres_left = [
        o["id"]
        for o in obj_rows
        if o["pred_shape"] == "sphere" and spatial[o["id"]][block][0] == 1
    ]
    if len(spheres_left) != 1:
        raise RuntimeError(f"expected one sphere left of #{block}, got {spheres_left}")
    sphere = spheres_left[0]
    exists = query_pred.get("exists", {})
    if len(exists) != 1:
        raise RuntimeError(f"expected one exist query, got {exists}")
    exist_value = bool(next(iter(exists.values())))

    if result.get("pred") != "yes" or result.get("gold") != "yes":
        raise RuntimeError(f"selected example is no longer a correct 'yes': {result}")
    if result.get("R") != ["color", "shape", "spatial", "count"]:
        raise RuntimeError(f"unexpected R(t): {result.get('R')}")

    return {
        "qa": qa,
        "derived": derived,
        "image_pred": image_pred,
        "query_pred": query_pred,
        "result": result,
        "objects": obj_rows,
        "block": block,
        "sphere": sphere,
        "exist_value": exist_value,
    }


def draw() -> None:
    ex = load_example()
    qa = ex["qa"]
    objs = ex["objects"]
    block = ex["block"]
    sphere = ex["sphere"]
    exists = ex["exist_value"]
    pred = ex["result"]["pred"]
    gold = ex["result"]["gold"]

    image_path = ROOT / ex["qa"]["image_path"]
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

    # Header.
    fig.text(
        0.04,
        0.965,
        "A Single Trained Expert Answers a Four-Capability Composite Question",
        fontsize=24,
        fontweight="bold",
        color=DARK,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        0.925,
        "A-color-medium (Tom) · E3 complete, seed 0 · CLEVR val-dev image 0 · question val:3",
        fontsize=13.2,
        color=MUTED,
        ha="left",
        va="top",
    )
    fig.text(
        0.04,
        0.884,
        "ILLUSTRATIVE — OLD E3 SETTING: four medium experts, bidirectional KD; not the new single-target model.",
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

    for o in objs:
        x0, y0, x1, y1 = o["box"]
        used = o["id"] in (block, sphere)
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
            f"#{o['id']}",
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

    # Right: question, object predictions, trace, answer.
    ax = fig.add_axes([0.53, 0.31, 0.44, 0.454])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Card background.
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

    ax.text(
        x0,
        0.775,
        "REQUIRED CAPABILITIES  R(t)",
        fontsize=9.2,
        color=MUTED,
        fontweight="bold",
        va="top",
    )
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
        "Solver: A-color-medium (Tom) — one expert, using its own four heads.",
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
    ax.text(x0, header_y, "ID", fontsize=9.8, color=MUTED, fontweight="bold", va="top")
    ax.text(x0 + 0.10, header_y, "PRED COLOR", fontsize=9.8, color=MUTED, fontweight="bold", va="top")
    ax.text(x0 + 0.36, header_y, "PRED SHAPE", fontsize=9.8, color=MUTED, fontweight="bold", va="top")
    ax.text(x0 + 0.64, header_y, "TRACE ROLE", fontsize=9.8, color=MUTED, fontweight="bold", va="top")

    for o in objs:
        role = ""
        if o["id"] == block:
            role = "small gray block"
        elif o["id"] == sphere:
            role = "sphere left of #4"
        color = AMBER if role else DARK
        weight = "bold" if role else "normal"
        ax.text(x0, row_y, f"#{o['id']}", fontsize=10.3, color=color, fontweight=weight, va="top")
        ax.text(
            x0 + 0.10, row_y, o["pred_color"], fontsize=10.3, color=color, fontweight=weight, va="top"
        )
        ax.text(
            x0 + 0.36, row_y, o["pred_shape"], fontsize=10.3, color=color, fontweight=weight, va="top"
        )
        if role:
            ax.text(x0 + 0.64, row_y, role, fontsize=9.4, color=color, fontweight=weight, va="top")
        row_y -= row_dy

    # Trace box.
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
        "PROGRAM TRACE  (simplified)",
        fontsize=9.2,
        color=MUTED,
        fontweight="bold",
        va="top",
        zorder=2,
    )
    trace_lines = [
        f"small + gray + cube  →  #{block}",
        f"spatial head: #{sphere} left of #{block}  →  True",
        f"sphere filter → #{sphere};  exist → {exists}",
    ]
    ty = 0.292
    for line in trace_lines:
        ax.text(
            x0 + 0.022,
            ty,
            line,
            fontsize=10.1,
            color=DARK,
            va="top",
            zorder=2,
        )
        ty -= 0.046

    # Answer band.
    answer_y = 0.052
    answer_box = FancyBboxPatch(
        (x0, answer_y),
        0.885,
        0.074,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=0,
        facecolor="#E7F2E7",
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(answer_box)
    ax.text(
        x0 + 0.025,
        answer_y + 0.038,
        f"PREDICTED ANSWER:  {pred.upper()}",
        fontsize=12.4,
        color=GREEN,
        fontweight="bold",
        va="center",
        zorder=2,
    )
    ax.text(
        x0 + 0.70,
        answer_y + 0.038,
        f"GOLD:  {gold.upper()}",
        fontsize=10.4,
        color=MUTED,
        fontweight="bold",
        va="center",
        zorder=2,
    )

    # Footer and caveats.
    fig.text(
        0.04,
        0.255,
        "Source: A-color-medium checkpoint, E3 complete (seed 0), one expert using its own four heads; "
        "inference on CLEVR val-dev only. No new training was run.",
        fontsize=9.2,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.220,
        "R(t) and size are oracle context. "
        "This is a selected illustrative example, not a random sample or a performance estimate.",
        fontsize=9.2,
        color=MUTED,
    )
    fig.text(
        0.04,
        0.185,
        "Old setting: E3 complete (four medium representatives, bidirectional KD); not the new single-target controller. "
        "The new model has no trained result yet.",
        fontsize=9.2,
        color=RED,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    manifest = {
        "schema_version": 1,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "figure": str(OUT_PNG.relative_to(ROOT)),
        "figure_sha256": sha256(OUT_PNG),
        "model": "A-color-medium",
        "setting": "E3 complete, seed 0 (old: 4 medium representatives, bidirectional KD)",
        "solver_mode": "single expert; A-color-medium's own four heads used for all required capabilities",
        "checkpoint": str(MODEL_PATH.relative_to(ROOT)),
        "checkpoint_sha256": sha256(MODEL_PATH),
        "qa_id": QA_ID,
        "image_index": IMAGE_INDEX,
        "question": qa["question"],
        "required_capabilities": qa["R"],
        "predicted_answer": pred,
        "gold_answer": gold,
        "object_predictions": [
            {
                "id": o["id"],
                "pred_color": o["pred_color"],
                "pred_shape": o["pred_shape"],
                "size_oracle": o["size"],
                "used_in_trace": o["id"] in (block, sphere),
            }
            for o in objs
        ],
        "trace": {
            "small_gray_cube": block,
            "sphere_left_of_block": sphere,
            "spatial_left_is_true": True,
            "exist": exists,
        },
        "sources": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                QA_PATH,
                DERIVED_PATH,
                PRED_DIR / "image_predictions.jsonl",
                PRED_DIR / "query_predictions.jsonl",
                EVAL_DIR / "per_question.jsonl",
            ]
        },
        "caveat": (
            "Selected illustrative example from an existing E3-complete checkpoint, not a new model result; "
            "old E3 setting (4 medium reps, bidirectional). Not a performance estimate. No val-test data read."
        ),
    }
    OUT_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PNG}")
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    draw()
