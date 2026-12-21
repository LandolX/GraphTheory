"""Smoke tests for the Budgeted Evidence Tree GNN."""
from __future__ import annotations

import numpy as np
import torch

from adtl.peer_tree.data import generate_instances
from adtl.peer_tree.gnn import (
    DenseGNN,
    GNNTrainConfig,
    build_edge_features,
    build_node_features,
    evaluate_gnn,
    instance_tensors,
    train_gnn,
)


def test_feature_shapes():
    inst = generate_instances("datasets/derived/clevr_capability/qa_val_dev.jsonl", 2, seed=0)[0]
    nf = build_node_features(inst)
    ef = build_edge_features(inst)
    assert nf.shape == (12, 18)
    assert ef.shape == (12, 12, 4)
    assert np.isfinite(nf).all() and np.isfinite(ef).all()


def test_gnn_forward_shapes():
    model = DenseGNN(hidden=32, layers=2)
    nf = torch.zeros(4, 12, 18)
    ef = torch.zeros(4, 12, 12, 4)
    nl, el = model(nf, ef)
    assert nl.shape == (4, 12)
    assert el.shape == (4, 12, 12)
    # self edges masked
    assert torch.all(el[:, range(12), range(12)] < -1e8)


def test_training_smoke_and_decode_feasible():
    insts = generate_instances("datasets/derived/clevr_capability/qa_val_dev.jsonl", 12, seed=0)
    model, hist = train_gnn(
        insts[:8],
        insts[8:10],
        GNNTrainConfig(epochs=2, hidden=32, layers=1, batch_size=4, seed=0),
        verbose=False,
    )
    assert len(hist) == 2
    metrics = evaluate_gnn(model, insts[10:], batch=4)
    assert metrics["feasible"] == metrics["n"]
    assert metrics["gnn_reliability"] > 0
