"""E5 真实数据审计/积分自验（默认跳过，避免拖慢日常 pytest）。

运行（在 ADTL 根目录）::

    E5_RUN_AUDIT=1 .venv/bin/python -m pytest tests/e5_audit_spatial.py -q

包含：
  * val-dev：derived boxes / GT 属性 / native_spatial 与 CLEVR 场景图逐项核对，
    并核对 native_color/native_shape 与 derived_boxes 一致；
  * val-dev 前 500 条 QA：GT oracle 程序执行 exact-match 必须为 1.0（诊断上界）。
只读 datasets/。不读取 qa_val_test.jsonl（最终评测未接入）。
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

RUN = os.environ.get("E5_RUN_AUDIT") == "1"
DERIVED = ROOT / "datasets/derived/clevr_capability"


@unittest.skipUnless(RUN, "set E5_RUN_AUDIT=1 to run real-data E5 integration audit")
class RealDataAuditTests(unittest.TestCase):
    def test_spatial_and_native_label_audit(self):
        from adtl.e5.oracle import (
            audit_native_label_files,
            audit_spatial,
            gt_tables_from_records,
            load_derived_records,
            load_spatial_into,
            load_val_scenes_from_zip,
        )

        records = load_derived_records(DERIVED / "derived_boxes.jsonl", partition="val-dev")
        tables = gt_tables_from_records(records, partition="val-dev")
        load_spatial_into(
            tables,
            DERIVED / "native_spatial.jsonl",
            partition="val-dev",
            image_indices=records.keys(),
        )
        scenes = load_val_scenes_from_zip(ROOT / "datasets/clevr/CLEVR_v1.0_no_images.zip")
        result = audit_spatial(scenes, records, tables, partition="val-dev")
        self.assertEqual(result["n_images"], 5000)
        self.assertEqual(result["n_objects"], 32279)
        self.assertEqual(result["n_ordered_pairs"], 202586)
        self.assertEqual(result["spatial_label_mismatches_vs_scene_relationships"], 0)
        self.assertEqual(result["object_count_and_attribute_mismatches"], 0)
        self.assertEqual(result["pixel_center_mismatches"], 0)
        self.assertEqual(result["positive_count_histogram"], {"2": 202586})
        self.assertTrue(result["pass"])
        native = audit_native_label_files(
            records,
            partition="val-dev",
            native_color_path=DERIVED / "native_color.jsonl",
            native_shape_path=DERIVED / "native_shape.jsonl",
        )
        self.assertTrue(native["pass"])

    def test_gt_oracle_limit500_exact_match(self):
        from adtl.e5.evaluate import run_gt_oracle

        metrics, failures = run_gt_oracle(
            DERIVED / "qa_val_dev.jsonl",
            derived_path=DERIVED / "derived_boxes.jsonl",
            spatial_path=DERIVED / "native_spatial.jsonl",
            limit=500,
            output_dir=None,
        )
        self.assertEqual(metrics["n_total"], 500)
        self.assertEqual(metrics["n_correct"], 500)
        self.assertEqual(metrics["exact_match"], 1.0)
        self.assertEqual(metrics["n_execution_failures"], 0)
        self.assertEqual(metrics["n_wrong_answers"], 0)
        self.assertEqual(failures, [])
        self.assertTrue(metrics["oracle_diagnostic"])
        self.assertEqual(metrics["result_kind"], "oracle_upper_bound_diagnostic")


if __name__ == "__main__":
    unittest.main()
