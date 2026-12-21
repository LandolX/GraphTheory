"""Real-KD adapter tests for the v1 single-target model.

No GPU and no val-test: the integration test uses mock backbones and meta-train
samples only.  The state-machine test replaces the heavy KD/measurement calls
with fakes so that the round/no-relay/all-known semantics are tested quickly.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from adtl.config import get_node_config
from adtl.model import build_expert_from_node
from adtl.single_target.env import IllegalAction
from adtl.single_target.pool import ExpertPool
from adtl.single_target import real_kd as real_kd_module
from adtl.single_target.real_kd import (
    RealKDSingleTargetEnv,
    prepare_real_kd_samples,
)
from adtl.single_target.selection import selection_from_nodes

ALL4 = ("color", "shape", "spatial", "count")
POOL = ExpertPool.default()


def _checksum(model: nn.Module) -> float:
    return float(
        sum(
            float(v.double().sum())
            for v in model.state_dict().values()
            if v.is_floating_point()
        )
    )


@pytest.fixture(scope="module")
def real_mock_env():
    nodes = [
        "A-color-small",
        "B-shape-small",
        "C-spatial-small",
        "D-count-small",
    ]
    selection = selection_from_nodes(POOL, ALL4, nodes, "B-shape-small")
    experts = {}
    for i, node in enumerate(nodes):
        torch.manual_seed(100 + i)
        model, _cfg = build_expert_from_node(
            get_node_config(node), mock_backbone=True
        )
        experts[node] = model
    data = prepare_real_kd_samples(
        ALL4,
        probe_limit=2,
        state_limit=2,
        support_k=0,
    )
    env = RealKDSingleTargetEnv(
        selection,
        experts,
        state_samples=data["state"],
        probe_samples=data["probe"],
        support_samples=data["support"],
        budget=3,
        rounds=2,
        kd_weight=1.0,
        support_weight=0.0,
        kd_steps=1,
        probe_batch_size=2,
        scope="head",
        device="cpu",
        seed=0,
    )
    return env


def test_real_kd_single_step_updates_student_only_and_reset_restores(real_mock_env):
    env = real_mock_env
    env.reset()
    sel = env.selection
    target = sel.target
    teacher, student = "A-color-small", target
    action = ((teacher, student),)
    assert env.is_legal(action)
    assert not env.is_legal(((target, teacher),)), "target may not teach"
    with pytest.raises(IllegalAction):
        env.step(((target, teacher),))

    initial_target_q = env.target_accuracy
    initial_student_ckpt = _checksum(env.experts[student])
    initial_teacher_ckpt = _checksum(env.experts[teacher])
    info = env.step(action)

    assert info.rounds_done == 1
    assert info.used_edges == ((teacher, student),)
    assert info.execution_cost == 1
    assert info.all_nodes_reach_target is False
    assert info.transfer_results and info.transfer_results[0]["steps"] == 1
    assert any(
        r["teacher"] == teacher and r["student"] == student
        for r in info.transfer_results
    )
    # The real KD call changed the student and left the teacher untouched.
    assert abs(_checksum(env.experts[student]) - initial_student_ckpt) > 1e-9
    assert abs(_checksum(env.experts[teacher]) - initial_teacher_ckpt) < 1e-9
    assert info.target_accuracy == env.target_accuracy
    assert info.target_success == all(
        env.target_accuracy[c] >= 0.5 for c in ALL4
    )
    # Round-start known sets: A knows only color, so exactly one transfer.
    assert len(info.transfer_results) == 1

    env.reset()
    assert env.rounds_done == 0 and env.execution_cost == 0
    assert env.target_accuracy == initial_target_q
    assert abs(_checksum(env.experts[student]) - initial_student_ckpt) < 1e-9
    assert env.knowledge[target] == frozenset(
        {"shape"}
    ), "initial known is native only"


def test_state_machine_no_same_round_relay_and_all_known_transmit(monkeypatch):
    """Target D; A->B, B->C, C->D over three rounds.

    B starts with shape and must teach C both color (learned in round 1) and
    shape in round 2; C then teaches D color/shape/spatial in round 3.  The
    fake KD records called capability transfers to verify A4 and round order.
    """
    nodes = [
        "A-color-small",
        "B-shape-small",
        "C-spatial-small",
        "D-count-small",
    ]
    selection = selection_from_nodes(POOL, ALL4, nodes, "D-count-small")
    q = {
        "A-color-small": {"color": 0.9, "shape": 0.1, "spatial": 0.1, "count": 0.1},
        "B-shape-small": {"color": 0.1, "shape": 0.8, "spatial": 0.1, "count": 0.1},
        "C-spatial-small": {"color": 0.1, "shape": 0.1, "spatial": 0.8, "count": 0.1},
        "D-count-small": {"color": 0.1, "shape": 0.1, "spatial": 0.1, "count": 0.8},
    }
    calls: list[tuple[str, str, str]] = []
    experts = {}
    for i, node in enumerate(nodes):
        torch.manual_seed(500 + i)
        model = nn.Linear(1, 1)
        model._node_name = node  # type: ignore[attr-defined]
        experts[node] = model

    def fake_eval(expert, capability, samples, **_kwargs):
        return {"accuracy": q[expert._node_name][capability]}

    def fake_kd(teacher, student, capability, probe, support, **kwargs):
        tn, sn = teacher._node_name, student._node_name
        calls.append((tn, sn, capability))
        q[sn][capability] = 0.95
        return {
            "teacher": tn,
            "student": sn,
            "capability": capability,
            "steps": 1,
            "kd_loss": 0.0,
            "support_loss": None,
            "total_loss": 0.0,
        }

    monkeypatch.setattr(real_kd_module, "evaluate_samples", fake_eval)
    monkeypatch.setattr(real_kd_module, "kd_transfer", fake_kd)

    env = RealKDSingleTargetEnv(
        selection,
        experts,
        state_samples={c: [SimpleNamespace(label=0)] for c in ALL4},
        probe_samples={c: [SimpleNamespace(label=None)] for c in ALL4},
        support_samples={},
        budget=3,
        rounds=3,
        kd_weight=1.0,
        support_weight=0.0,
        kd_steps=1,
        scope="head",
        device="cpu",
        seed=0,
    )
    assert env.knowledge["B-shape-small"] == frozenset({"shape"})

    info1 = env.step((("A-color-small", "B-shape-small"),))
    assert calls == [("A-color-small", "B-shape-small", "color")]
    assert env.knowledge["B-shape-small"] == frozenset({"shape", "color"})
    assert info1.target_success is False

    info2 = env.step((("B-shape-small", "C-spatial-small"),))
    # B must transmit both of its known capabilities (color and shape).
    assert calls[1:] == [
        ("B-shape-small", "C-spatial-small", "color"),
        ("B-shape-small", "C-spatial-small", "shape"),
    ]
    assert env.knowledge["C-spatial-small"] == frozenset({"spatial", "color", "shape"})
    assert info2.target_success is False

    info3 = env.step((("C-spatial-small", "D-count-small"),))
    assert calls[3:] == [
        ("C-spatial-small", "D-count-small", "color"),
        ("C-spatial-small", "D-count-small", "shape"),
        ("C-spatial-small", "D-count-small", "spatial"),
    ]
    assert info3.target_success is True
    assert info3.terminal_valid is True
    assert env.knowledge["D-count-small"] == frozenset(ALL4)
    assert env.used_edges == (
        ("A-color-small", "B-shape-small"),
        ("B-shape-small", "C-spatial-small"),
        ("C-spatial-small", "D-count-small"),
    )


def test_prepare_samples_refuses_val_test_before_loading():
    with pytest.raises(ValueError, match="val-test"):
        prepare_real_kd_samples(
            ALL4,
            probe_limit=1,
            state_limit=1,
            state_partition="val-test",
        )
