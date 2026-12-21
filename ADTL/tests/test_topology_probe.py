"""E3 probe：无标签泄漏检查、probe 规模、带标签样本 image_range/limit/seed、val-test 守卫。"""
from __future__ import annotations

import pytest

from adtl.topology.probe import (
    ALLOWED_LABELED_PARTITIONS,
    build_probe_samples,
    load_labeled_samples,
    load_probe_objects,
)

CAPS = ("color", "shape", "spatial", "count")
EXPECTED_PROBE_COUNTS = {"color": 6677, "shape": 6677, "spatial": 42346, "count": 5572}

_PROBE_OBJECT_META_KEYS = {"partition", "image_index", "object_index", "source"}
_PROBE_COUNT_META_KEYS = {"partition", "qa_id", "id", "image_index", "node_index", "op", "source"}


def test_probe_samples_unlabeled_and_counts():
    full = {c: build_probe_samples(c, limit=0, seed=0) for c in CAPS}
    for cap, samples in full.items():
        assert len(samples) == EXPECTED_PROBE_COUNTS[cap], (cap, len(samples))
        assert all(s.label is None for s in samples), f"{cap} probe 样本不得带标签"
        assert all(s.capability == cap for s in samples)
        assert all("/images/probe/" not in s.image_path and "/images/test/" not in s.image_path for s in samples)
        if cap in ("color", "shape"):
            assert all(len(s.boxes) == 1 for s in samples)
            assert all(set(s.meta) <= _PROBE_OBJECT_META_KEYS for s in samples)
            assert all("color" not in s.meta and "shape" not in s.meta and "label" not in s.meta for s in samples)
        elif cap == "spatial":
            assert all(len(s.boxes) == 2 for s in samples)
            assert all(set(s.meta) <= _PROBE_OBJECT_META_KEYS | {"reference_index", "target_index"} for s in samples)
        else:
            assert all(s.boxes == [] for s in samples)
            assert all(s.answer_type in ("count", "exist") for s in samples)
            assert all(s.program and s.program[-1]["function"] == s.answer_type for s in samples)
            assert all(set(s.meta) <= _PROBE_COUNT_META_KEYS for s in samples)
            assert all("question" not in s.meta and "answer" not in s.meta for s in samples)
    # probe 物体框来自 derived_boxes + probe_queries；无答案/标签字段
    objs = load_probe_objects()
    assert len(objs) == 6677
    assert set(objs[0]) == {"image_index", "image_path", "object_index", "box"}


def test_probe_limit_is_deterministic_and_seed_controlled():
    a = build_probe_samples("color", limit=5, seed=7)
    b = build_probe_samples("color", limit=5, seed=7)
    assert len(a) == 5 and len(b) == 5
    assert [s.meta for s in a] == [s.meta for s in b]
    assert all(s.label is None for s in a)


def test_labeled_samples_ranges_partition_and_seed():
    assert set(ALLOWED_LABELED_PARTITIONS) == {"meta-train", "val-dev"}
    # 前段：meta-train 46024--60000；后段：60000--70000（半开区间）
    early = load_labeled_samples("color", "meta-train", limit=4, image_range=(46024, 60000), seed=0, shuffle=True)
    assert len(early) == 4
    assert all(46024 <= s.meta["image_index"] < 60000 for s in early)
    assert all(s.meta["partition"] == "meta-train" and s.label is not None for s in early)
    late = load_labeled_samples("spatial", "meta-train", limit=2, image_range=(60000, 70000), seed=0, shuffle=False)
    assert len(late) == 2
    assert all(60000 <= s.meta["image_index"] < 70000 for s in late)
    assert all(len(s.boxes) == 2 and s.label is not None for s in late)
    val = load_labeled_samples("count", "val-dev", limit=2)
    assert len(val) == 2 and all(s.meta["partition"] == "val-dev" and s.label is not None for s in val)
    # 同 seed 的 shuffle 抽样可复现
    a = load_labeled_samples("color", "meta-train", limit=6, image_range=(46024, 47000), seed=3, shuffle=True)
    b = load_labeled_samples("color", "meta-train", limit=6, image_range=(46024, 47000), seed=3, shuffle=True)
    assert [s.meta for s in a] == [s.meta for s in b]


def test_labeled_samples_refuses_val_test_and_test():
    for bad in ("val-test", "test"):
        with pytest.raises(ValueError):
            load_labeled_samples("color", bad, limit=1)
    with pytest.raises(ValueError):
        load_labeled_samples("color", "meta-train", image_range=(60000, 59000), limit=1)
