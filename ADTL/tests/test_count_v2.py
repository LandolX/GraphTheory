"""Fast CPU unit tests for D-v2 Phase 0 count reader (docs/31)."""
from __future__ import annotations

import torch

from adtl.count_v2.data import condition_flags, majority_constants, summarize_accuracy
from adtl.count_v2.model import CountReader, CountReaderConfig
from adtl.program import ProgramTokenizer


def _batch():
    b, n = 2, 4
    feats = torch.randn(b, n, 16)
    boxes = torch.tensor(
        [
            [[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4], [0.5, 0.1, 0.6, 0.2], [0, 0, 0, 0]],
            [[0.2, 0.2, 0.3, 0.3], [0.4, 0.2, 0.6, 0.5], [0, 0, 0, 0], [0, 0, 0, 0]],
        ]
    )
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    programs = [
        [{"function": "scene", "inputs": [], "value_inputs": []},
         {"function": "filter_color", "inputs": [0], "value_inputs": ["red"]},
         {"function": "count", "inputs": [1], "value_inputs": []}],
        [{"function": "scene", "inputs": [], "value_inputs": []},
         {"function": "exist", "inputs": [0], "value_inputs": []}],
    ]
    tok = ProgramTokenizer(max_len=8).encode(programs)
    op = torch.tensor([0, 1])
    return feats, boxes, mask, tok, op


def test_reader_forward_backward_and_save_load(tmp_path):
    feats, boxes, mask, tok, op = _batch()
    cfg = CountReaderConfig(feature_dim=16, d_model=32, nhead=4, object_layers=1,
                            program_layers=1, decoder_layers=1, dropout=0.0, max_program_len=8)
    model = CountReader(cfg)
    out = model(feats, boxes, mask, tok["func_ids"], tok["value_ids"], tok["mask"], op)
    assert out["count_logits"].shape == (2, 11)
    assert out["exist_logits"].shape == (2, 2)
    assert out["query_embedding"].shape == (2, 32)
    loss = torch.nn.functional.cross_entropy(out["count_logits"][0:1], torch.tensor([2]))
    loss = loss + torch.nn.functional.cross_entropy(out["exist_logits"][1:2], torch.tensor([1]))
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    path = tmp_path / "reader.pt"
    model.save(str(path))
    loaded = CountReader.load(str(path))
    with torch.no_grad():
        out2 = loaded(feats, boxes, mask, tok["func_ids"], tok["value_ids"], tok["mask"], op)
    assert torch.allclose(out["count_logits"], out2["count_logits"])


def test_empty_program_is_safe():
    feats, boxes, mask, tok, op = _batch()
    cfg = CountReaderConfig(feature_dim=16, d_model=32, nhead=4, object_layers=1,
                            program_layers=1, decoder_layers=1, dropout=0.0, max_program_len=8)
    model = CountReader(cfg)
    empty = {"func_ids": torch.zeros((2, 1), dtype=torch.long),
             "value_ids": torch.zeros((2, 1), dtype=torch.long),
             "mask": torch.zeros((2, 1), dtype=torch.bool)}
    out = model(feats, boxes, mask, empty["func_ids"], empty["value_ids"], empty["mask"], op)
    assert torch.isfinite(out["count_logits"]).all()


def test_condition_flags():
    p = [{"function": "scene", "inputs": [], "value_inputs": []},
         {"function": "filter_color", "inputs": [0], "value_inputs": ["red"]},
         {"function": "count", "inputs": [1], "value_inputs": []}]
    flags = condition_flags(p)
    assert flags["has_color_shape_spatial"] and not flags["only_global"]
    p2 = [{"function": "scene", "inputs": [], "value_inputs": []},
          {"function": "count", "inputs": [0], "value_inputs": []}]
    assert condition_flags(p2)["only_global"]


def test_majority_and_summary_acc():
    qs = [
        {"op": "count", "label": 1, "R": ["color", "shape", "spatial", "count"], "has_color_shape_spatial": True, "has_size_material": True, "only_global": False},
        {"op": "count", "label": 0, "R": ["color", "shape", "spatial", "count"], "has_color_shape_spatial": True, "has_size_material": True, "only_global": False},
        {"op": "exist", "label": 1, "R": ["color", "shape", "spatial", "count"], "has_color_shape_spatial": True, "has_size_material": True, "only_global": False},
        {"op": "exist", "label": 0, "R": ["color", "shape", "spatial", "count"], "has_color_shape_spatial": True, "has_size_material": True, "only_global": False},
    ]
    maj = majority_constants(qs)
    assert maj["count"] in (0, 1) and maj["exist"] in (0, 1)
    out = summarize_accuracy(qs, [1, 1, 1, 0], majority={"count": 1, "exist": 0})
    assert out["n"] == 4
    assert out["subsets"]["all4_numeric_count"]["n"] == 2
    assert out["subsets"]["all4_exist"]["n"] == 2
    assert out["subsets"]["all4_final_count_exist"]["n"] == 4
    assert out["subsets"]["all4_numeric_count"]["accuracy"] == 0.5


def test_membership_head_and_collator():
    from adtl.count_v2.data import QueryCollator, FeatureStore

    feats, boxes, mask, tok, op = _batch()
    cfg = CountReaderConfig(feature_dim=16, d_model=32, nhead=4, object_layers=1,
                            program_layers=1, decoder_layers=1, dropout=0.0,
                            max_program_len=8, membership_head=True)
    model = CountReader(cfg)
    out = model(feats, boxes, mask, tok["func_ids"], tok["value_ids"], tok["mask"], op)
    assert out["membership_logits"].shape == (2, 4)
    # Sum-of-membership decoder: 3 selected objects -> count 3; non-empty -> exist.
    probs = torch.tensor([[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    count_pred = torch.round(probs.sum(dim=1)).clamp(0, 10).long()
    exist_pred = (probs.sum(dim=1) > 0.5).long()
    assert count_pred.tolist() == [3, 0]
    assert exist_pred.tolist() == [1, 0]

    queries = [
        {"qid": "a", "partition": "native-train", "image_key": "native-train:0", "op": "count",
         "label": 3, "program": [{"function": "scene", "inputs": [], "value_inputs": []}],
         "membership": [1, 1, 1]},
        {"qid": "b", "partition": "native-train", "image_key": "native-train:1", "op": "exist",
         "label": 0, "program": [{"function": "scene", "inputs": [], "value_inputs": []}],
         "membership": [0, 0]},
    ]
    store = FeatureStore(images={
        "native-train:0": {"feats": torch.zeros(3, 16), "boxes": torch.zeros(3, 4)},
        "native-train:1": {"feats": torch.zeros(2, 16), "boxes": torch.zeros(2, 4)},
    }, feature_dim=16)
    batch = QueryCollator().collate(queries, {"native-train": store})
    assert batch["membership"].shape == (2, 3)
    assert batch["membership"][0, :3].tolist() == [1.0, 1.0, 1.0]
    assert batch["membership_mask"][1, :2].all()
    assert batch["membership_mask"][1, 2] == 0


def test_membership_decode_modes():
    from adtl.count_v2.train import membership_count_pred

    probs = torch.tensor([[1.0, 1.0, 1.0, 0.0], [0.4, 0.4, 0.1, 0.0], [0.9, 0.8, 0.7, 0.0]])
    assert membership_count_pred(probs, "threshold").tolist() == [3, 0, 3]
    assert membership_count_pred(probs, "round").tolist() == [3, 1, 2]
    mode = membership_count_pred(probs, "mode")
    assert mode.tolist()[0] == 3 and mode.tolist()[2] in (2, 3)


def test_geometry_features_and_collator(tmp_path):
    from adtl.count_v2.data import FeatureStore, QueryCollator

    feats, boxes, mask, tok, op = _batch()
    geom = torch.randn(2, 4, 4)
    cfg = CountReaderConfig(feature_dim=16, d_model=32, nhead=4, object_layers=1,
                            program_layers=1, decoder_layers=1, dropout=0.0,
                            max_program_len=8, geom_dim=4)
    model = CountReader(cfg)
    out = model(feats, boxes, mask, tok["func_ids"], tok["value_ids"], tok["mask"], op, geom=geom)
    assert torch.isfinite(out["count_logits"]).all()
    loss = out["count_logits"].sum()
    loss.backward()
    assert model.object_encoder.geom_proj is not None
    # Old checkpoints remain loadable with geom_dim=0.
    old = CountReader(CountReaderConfig(feature_dim=16, d_model=32, nhead=4, object_layers=1,
                                        program_layers=1, decoder_layers=1, dropout=0.0, max_program_len=8))
    assert old.object_encoder.geom_proj is None
    old(feats, boxes, mask, tok["func_ids"], tok["value_ids"], tok["mask"], op)

    queries = [
        {"qid": "a", "partition": "native-train", "image_key": "native-train:0", "op": "count",
         "label": 2, "program": [{"function": "scene", "inputs": [], "value_inputs": []}],
         "membership": [1, 1, 0]},
    ]
    store = FeatureStore(images={
        "native-train:0": {"feats": torch.zeros(3, 16), "boxes": torch.zeros(3, 4), "geom": torch.zeros(3, 4)},
    }, feature_dim=16)
    batch = QueryCollator().collate(queries, {"native-train": store})
    assert batch["geom"].shape == (1, 3, 4)
