"""A small GNN for the Budgeted Evidence Tree pilot.

The GNN sees 12 agent nodes and all ordered agent pairs, and predicts node and
edge logits.  A candidate tree is decoded by enumerating feasible trees and
maximising the sum of predicted node/edge logits.  Training uses the exact
graph-solver trees as supervision.

This is deliberately an *offline graph predictor* for the pilot.  Once the
offline predictor is shown to work, the decoder can be replaced by each peer's
local parent choice, so that the GNN is not a central scheduler at execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import AGENTS, CAPABILITIES, Instance, SCALES
from .solver import (
    CandidateBank,
    candidate_cost_reliability,
    exact_solve,
    get_candidate_bank,
    score_candidates,
)

_N_AGENTS = len(AGENTS)
_CAP_IDX = {c: i for i, c in enumerate(CAPABILITIES)}
_SCALE_IDX = {s: i for i, s in enumerate(SCALES)}
_SCALE_NUM = np.asarray([_SCALE_IDX[a.scale] for a in AGENTS], dtype=np.float64)


def _one_hot(value: str, mapping: Dict[str, int], size: int) -> np.ndarray:
    out = np.zeros(size, dtype=np.float64)
    out[mapping[value]] = 1.0
    return out


def build_node_features(instance: Instance) -> np.ndarray:
    """(12, 18) node features: capability, scale, p, cost, required/root masks, budget."""
    n = _N_AGENTS
    feat = np.zeros((n, 18), dtype=np.float64)
    req = np.zeros(len(CAPABILITIES), dtype=np.float64)
    for c in instance.required:
        req[_CAP_IDX[c]] = 1.0
    root = _one_hot(instance.root_capability, _CAP_IDX, len(CAPABILITIES))
    for i, agent in enumerate(AGENTS):
        feat[i, _CAP_IDX[agent.capability]] = 1.0
        feat[i, 4 + _SCALE_IDX[agent.scale]] = 1.0
        feat[i, 7] = float(instance.p[i])
        feat[i, 8] = float(instance.node_cost[i]) / 3.0
        feat[i, 9:13] = req
        feat[i, 13:17] = root
        feat[i, 17] = float(instance.budget) / 20.0
    return feat


def build_edge_features(instance: Instance) -> np.ndarray:
    """(12, 12, 4) directed pair features: cost, q, scale diff, same capability."""
    n = _N_AGENTS
    feat = np.zeros((n, n, 4), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            feat[i, j, 0] = float(instance.edge_cost[i, j]) / 3.0
            feat[i, j, 1] = float(instance.edge_q[i, j])
            feat[i, j, 2] = abs(float(_SCALE_NUM[i] - _SCALE_NUM[j])) / 2.0
            feat[i, j, 3] = 1.0 if AGENTS[i].capability == AGENTS[j].capability else 0.0
    return feat


def instance_tensors(instance: Instance) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(build_node_features(instance)).float(),
        torch.from_numpy(build_edge_features(instance)).float(),
    )


class DenseGNN(nn.Module):
    """Dense message passing over 12 nodes (no PyG dependency)."""

    def __init__(self, node_dim: int = 18, edge_dim: int = 4, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.node_in = nn.Linear(node_dim, hidden)
        self.edge_in = nn.Linear(edge_dim, hidden)
        self.layers = nn.ModuleList()
        for _ in range(layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "msg": nn.Sequential(
                            nn.Linear(3 * hidden, hidden),
                            nn.GELU(),
                            nn.Linear(hidden, hidden),
                        ),
                        "upd": nn.Sequential(
                            nn.Linear(2 * hidden, hidden),
                            nn.GELU(),
                            nn.Linear(hidden, hidden),
                        ),
                        "norm": nn.LayerNorm(hidden),
                    }
                )
            )
        self.node_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.edge_head = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, node_feat: torch.Tensor, edge_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # node_feat: (B,N,F); edge_feat: (B,N,N,E)
        b, n, _ = node_feat.shape
        h = self.node_in(node_feat)
        e = self.edge_in(edge_feat)
        mask = torch.eye(n, device=h.device, dtype=h.dtype).unsqueeze(0).unsqueeze(-1)
        for layer in self.layers:
            hi = h.unsqueeze(2).expand(-1, -1, n, -1)
            hj = h.unsqueeze(1).expand(-1, n, -1, -1)
            msg = layer["msg"](torch.cat([hi, hj, e], dim=-1))
            msg = msg * (1.0 - mask)
            agg = msg.sum(dim=2) / float(n - 1)
            h = layer["norm"](h + layer["upd"](torch.cat([h, agg], dim=-1)))
        hi = h.unsqueeze(2).expand(-1, -1, n, -1)
        hj = h.unsqueeze(1).expand(-1, n, -1, -1)
        edge_logits = self.edge_head(torch.cat([hi, hj, e], dim=-1)).squeeze(-1)
        # self edges are never part of a tree
        diag = torch.eye(n, device=h.device, dtype=torch.bool).unsqueeze(0)
        edge_logits = edge_logits.masked_fill(diag, -1e9)
        node_logits = self.node_head(h).squeeze(-1)
        return node_logits, edge_logits


@dataclass
class GNNTrainConfig:
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    hidden: int = 64
    layers: int = 3
    node_pos_weight: float = 2.0
    edge_pos_weight: float = 10.0
    listwise_weight: float = 1.0
    bce_weight: float = 0.05
    eval_every: int = 1
    seed: int = 0


def tree_labels(instance: Instance) -> Dict[str, np.ndarray]:
    """Node/edge labels from the exact graph solution."""
    sol = exact_solve(instance, "any")
    if sol is None:
        raise RuntimeError(f"no feasible exact solution for {instance.task_id}")
    node_y = np.zeros(len(AGENTS), dtype=np.float32)
    edge_y = np.zeros((len(AGENTS), len(AGENTS)), dtype=np.float32)
    node_y[list(sol.selected)] = 1.0
    for p, c in sol.edges:
        edge_y[p, c] = 1.0
    return {"node": node_y, "edge": edge_y, "solution": sol}


class Batching:
    def __init__(self, instances: Sequence[Instance]):
        self.instances = list(instances)
        self.labels = [tree_labels(inst) for inst in self.instances]
        nodes, edges = [], []
        for inst in self.instances:
            nf, ef = instance_tensors(inst)
            nodes.append(nf)
            edges.append(ef)
        self.node_feat = torch.stack(nodes)
        self.edge_feat = torch.stack(edges)
        self.node_y = torch.from_numpy(np.stack([l["node"] for l in self.labels])).float()
        self.edge_y = torch.from_numpy(np.stack([l["edge"] for l in self.labels])).float()
        self.solutions = [l["solution"] for l in self.labels]
        # Candidate-bank tensors for position-aware/listwise training.
        self.banks: List[CandidateBank] = []
        self.bank_node_ids: List[torch.Tensor] = []
        self.bank_edges: List[torch.Tensor] = []
        self.bank_feasible: List[torch.Tensor] = []
        self.bank_targets: List[torch.Tensor] = []
        for inst, sol in zip(self.instances, self.solutions):
            bank = get_candidate_bank(inst.required, inst.root_capability)
            cost, _ = candidate_cost_reliability(inst, bank)
            feasible = cost <= float(inst.budget) + 1e-9
            self.banks.append(bank)
            self.bank_node_ids.append(torch.as_tensor(bank.node_ids, dtype=torch.long))
            self.bank_edges.append(torch.as_tensor(bank.edges, dtype=torch.long))
            self.bank_feasible.append(torch.as_tensor(feasible, dtype=torch.bool))
            self.bank_targets.append(torch.tensor(int(sol.candidate_index), dtype=torch.long))

    def index(self, idx: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = list(idx)
        return (
            self.node_feat[idx],
            self.edge_feat[idx],
            self.node_y[idx],
            self.edge_y[idx],
        )


def train_gnn(
    train_instances: Sequence[Instance],
    val_instances: Sequence[Instance],
    cfg: GNNTrainConfig,
    *,
    device: str = "cpu",
    verbose: bool = True,
) -> Tuple[DenseGNN, List[Dict[str, float]]]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    train = Batching(train_instances)
    val = Batching(val_instances)
    model = DenseGNN(hidden=cfg.hidden, layers=cfg.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    node_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg.node_pos_weight, device=device))
    edge_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg.edge_pos_weight, device=device))
    history: List[Dict[str, float]] = []
    best_state = None
    best_val = -1.0
    n = len(train_instances)
    rng = np.random.default_rng(cfg.seed)
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(n)
        total_loss = 0.0
        for start in range(0, n, cfg.batch_size):
            b = order[start : start + cfg.batch_size]
            nf, ef, ny, ey = train.index(b)
            nf, ef, ny, ey = nf.to(device), ef.to(device), ny.to(device), ey.to(device)
            node_logits, edge_logits = model(nf, ef)
            loss = cfg.bce_weight * (node_loss_fn(node_logits, ny) + edge_loss_fn(edge_logits, ey))
            # Listwise candidate loss: score all feasible trees using the GNN's
            # node/edge logits and put mass on the exact optimal tree.  This is
            # a decision-focused objective and is much more informative than
            # sparse edge BCE alone.
            if cfg.listwise_weight > 0:
                rank_loss = 0.0
                for k, idx in enumerate(b):
                    if len(b) > 1:
                        nl = node_logits[k]
                        el = edge_logits[k]
                    else:
                        nl = node_logits[0]
                        el = edge_logits[0]
                    node_ids = train.bank_node_ids[idx].to(device)
                    edges = train.bank_edges[idx].to(device)
                    feasible = train.bank_feasible[idx].to(device)
                    node_score = nl[node_ids].sum(dim=1)
                    if edges.numel() == 0:
                        edge_score = torch.zeros_like(node_score)
                    else:
                        edge_score = el[edges[:, :, 0], edges[:, :, 1]].sum(dim=1)
                    scores = node_score + edge_score
                    scores = scores.masked_fill(~feasible, -1e9)
                    target = train.bank_targets[idx].to(device).unsqueeze(0)
                    rank_loss = rank_loss + F.cross_entropy(scores.unsqueeze(0), target)
                if len(b):
                    loss = loss + cfg.listwise_weight * (rank_loss / len(b))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += float(loss.detach()) * len(b)
        should_eval = ((epoch + 1) % max(1, cfg.eval_every) == 0) or (epoch + 1 == cfg.epochs)
        val_rel = 0.0
        if should_eval:
            val_metrics = evaluate_gnn(model, val.instances, device=device, batch=64)
            val_rel = val_metrics.get("gnn_reliability", 0.0)
            history.append({"epoch": epoch, "loss": total_loss / n, "val_reliability": val_rel})
            if val_rel > best_val:
                best_val = val_rel
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
            print(f"epoch {epoch+1:3d} loss={total_loss/n:.4f} val_rel={val_rel:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def gnn_scores(
    model: DenseGNN, instances: Sequence[Instance], device: str = "cpu", batch: int = 64
) -> List[Tuple[np.ndarray, np.ndarray]]:
    model.eval()
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for start in range(0, len(instances), batch):
        chunk = instances[start : start + batch]
        nf = torch.stack([instance_tensors(i)[0] for i in chunk]).to(device)
        ef = torch.stack([instance_tensors(i)[1] for i in chunk]).to(device)
        nl, el = model(nf, ef)
        nl = nl.cpu().numpy()
        el = el.cpu().numpy()
        for j in range(len(chunk)):
            out.append((nl[j], el[j]))
    return out


def evaluate_gnn(
    model: DenseGNN,
    instances: Sequence[Instance],
    device: str = "cpu",
    batch: int = 64,
) -> Dict[str, float]:
    from .solver import decode_gnn

    scores = gnn_scores(model, instances, device=device, batch=batch)
    rels: List[float] = []
    feas = 0
    exact_rels = []
    gaps = []
    for inst, (nl, el) in zip(instances, scores):
        sol = decode_gnn(inst, nl, el, topology="any")
        ex = exact_solve(inst, "any")
        if sol is None:
            continue
        feas += 1
        rels.append(sol.reliability)
        if ex is not None:
            exact_rels.append(ex.reliability)
            gaps.append(ex.reliability - sol.reliability)
    return {
        "n": float(len(instances)),
        "feasible": float(feas),
        "gnn_reliability": float(np.mean(rels)) if rels else 0.0,
        "exact_reliability": float(np.mean(exact_rels)) if exact_rels else 0.0,
        "mean_gap": float(np.mean(gaps)) if gaps else 0.0,
    }
