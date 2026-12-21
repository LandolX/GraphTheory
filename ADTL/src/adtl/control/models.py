"""E4 控制器网络（纯 torch）：GNN 编码器、匹配打分策略、MLP 对照、ValueNet。

关键设计（与 docs/02 §3.4、docs/04 §7 对齐）：
- 策略只在 `env.legal_actions()` 给出的动作集合上输出 logits（掩码严格来自 env，不在全动作空间上做惩罚）；
- 动作 = 一轮 matching（无向边 tuple）；匹配级打分 = 匹配内各边得分之和（空匹配用可学习的 empty logit）；
- GNN encoder 在当前累计图（现有边）上做消息传递；候选边打分使用 [h_u, h_v, |h_u-h_v|, 边特征, 全局特征]；
- MLP 对照（无消息传递）：用 node 特征 mean/max + 全局特征作为 context，边打分用 [边特征, context]；
- 两种策略使用同一套特征（state.build_features），保证 GNN vs MLP 对照公平。

注意：这里的网络输出**不是**能力准确率预测，而是动作/匹配的打分；终端奖励由 env 给出（见 algos.py）。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..labels import CAPABILITIES
from .state import (
    StateSnapshot,
    action_pair_keys,
    build_features,
    edge_key,
    feature_dims,
    normalize_action,
)

PairScores = Mapping[tuple[str, str], torch.Tensor]


def _mlp(in_dim: int, hidden: int, out_dim: int, layers: int = 2) -> nn.Module:
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(max(1, layers - 1)):
        mods += [nn.Linear(d, hidden), nn.GELU()]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class GNNEncoder(nn.Module):
    """纯 torch 图消息传递编码器（无 torch_geometric 依赖）。

    节点初表示：[node_feats, global_feats]；每层对当前累计图的边做消息传递：
      m_{u->v} = MLP([h_u, h_v, edge_attr_{uv}, global])，聚合（均值）后 residual + LayerNorm。
    当前图无边/孤立节点时消息项为 0，节点仍保留自身特征。
    """

    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, hidden: int = 32, layers: int = 2) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.global_dim = global_dim
        self.hidden = hidden
        self.layers = layers
        self.node_in = nn.Linear(node_dim + global_dim, hidden)
        self.msg = nn.ModuleList(
            [_mlp(2 * hidden + edge_dim + global_dim, hidden, hidden, layers=2) for _ in range(layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.act = nn.GELU()

    def forward(
        self,
        node: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        global_feat: torch.Tensor,
    ) -> torch.Tensor:
        n = node.shape[0]
        gexp = global_feat.unsqueeze(0).expand(n, -1)
        h = self.act(self.node_in(torch.cat([node, gexp], dim=-1)))
        src, dst = edge_index[0], edge_index[1]
        deg = torch.zeros(n, device=node.device, dtype=node.dtype)
        if edge_index.numel() > 0:
            deg.index_add_(0, dst, torch.ones(dst.shape[0], device=node.device, dtype=node.dtype))
        for layer, norm in zip(self.msg, self.norms):
            agg = torch.zeros_like(h)
            if edge_index.numel() > 0:
                msg_in = torch.cat([h[src], h[dst], edge_attr, gexp[dst]], dim=-1)
                msg = layer(msg_in)
                agg.index_add_(0, dst, msg)
                agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
            h = norm(h + agg)
        return h


def _context_from_features(feats: Mapping[str, Any]) -> torch.Tensor:
    node = feats["node"]
    return torch.cat([node.mean(dim=0), node.max(dim=0).values, feats["global"]], dim=-1)


class GNNPolicy(nn.Module):
    """GNN 编码 + 边打分 + 匹配级 logits；可在合法 matching 集合上采样/贪心。"""

    def __init__(self, capabilities: Sequence[str] = CAPABILITIES, hidden: int = 32, gnn_layers: int = 2) -> None:
        super().__init__()
        self.capabilities = list(capabilities)
        dims = feature_dims(len(self.capabilities))
        self.dims = dims
        self.hidden = int(hidden)
        self.encoder = GNNEncoder(dims["node"], dims["pair"], dims["global"], hidden=hidden, layers=gnn_layers)
        self.context_dim = int(hidden)
        self.edge_head = _mlp(3 * hidden + dims["pair"] + dims["global"], hidden, 1, layers=2)
        self.empty_logit = nn.Parameter(torch.zeros(()))

    # ---- 前向 ----
    def encode(self, snap: StateSnapshot, device: str | torch.device = "cpu") -> dict[str, Any]:
        feats = build_features(snap)
        node = feats["node"].to(device)
        g = feats["global"].to(device)
        edge_index = feats["edge_index"].to(device)
        edge_attr = feats["edge_attr"].to(device)
        h = self.encoder(node, edge_index, edge_attr, g)
        return {"feats": feats, "h": h, "g": g}

    def edge_logits(self, snap: StateSnapshot, device: str | torch.device = "cpu") -> torch.Tensor:
        """对所有节点对（i<j 顺序，对应 feats['pair_keys']）输出边打分 [P]。"""
        enc = self.encode(snap, device=device)
        feats, h, g = enc["feats"], enc["h"], enc["g"]
        pair_keys = feats["pair_keys"]
        if not pair_keys:
            return torch.zeros(0, device=h.device)
        idx = {name: i for i, name in enumerate(feats["nodes"])}
        u = torch.tensor([idx[a] for a, _ in pair_keys], device=h.device)
        v = torch.tensor([idx[b] for _, b in pair_keys], device=h.device)
        pair = feats["pair"].to(device)
        gexp = g.unsqueeze(0).expand(len(pair_keys), -1)
        hi, hj = h[u], h[v]
        edge_in = torch.cat([hi, hj, (hi - hj).abs(), pair, gexp], dim=-1)
        return self.edge_head(edge_in).squeeze(-1)

    def action_logits(
        self, snap: StateSnapshot, legal_actions: Sequence[Any], device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        """对 legal_actions 输出 logits [A]；不在 legal_actions 的动作不可能被选到。"""
        if not legal_actions:
            raise ValueError("legal_actions 为空：当前状态无合法动作（检查 env 约束/参数）")
        feats = build_features(snap)
        enc = self.encode(snap, device=device)
        h, g = enc["h"], enc["g"]
        pair_keys = feats["pair_keys"]
        idx = {name: i for i, name in enumerate(feats["nodes"])}
        u = torch.tensor([idx[a] for a, _ in pair_keys], device=h.device)
        v = torch.tensor([idx[b] for _, b in pair_keys], device=h.device)
        pair = feats["pair"].to(device)
        gexp = g.unsqueeze(0).expand(len(pair_keys), -1)
        hi, hj = h[u], h[v]
        edge_in = torch.cat([hi, hj, (hi - hj).abs(), pair, gexp], dim=-1)
        e_score = self.edge_head(edge_in).squeeze(-1)
        pair_index = feats["pair_index"]
        scores: list[torch.Tensor] = []
        for action in legal_actions:
            pairs = action_pair_keys(action)
            if not pairs:
                scores.append(self.empty_logit)
            else:
                s = torch.zeros((), device=h.device, dtype=e_score.dtype)
                for key in pairs:
                    if key not in pair_index:
                        raise ValueError(f"动作含未知节点对 {key}（节点: {feats['nodes']}）")
                    s = s + e_score[pair_index[key]]
                scores.append(s)
        return torch.stack(scores)

    # ---- 贪心/采样（仅合法集合内）----
    @torch.no_grad()
    def act(
        self,
        snap: StateSnapshot,
        legal_actions: Sequence[Any],
        *,
        greedy: bool = False,
        device: str | torch.device = "cpu",
        generator: torch.Generator | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        logits = self.action_logits(snap, legal_actions, device=device)
        dist = torch.distributions.Categorical(logits=logits)
        idx = int(torch.argmax(logits)) if greedy else int(torch.multinomial(dist.probs, 1, generator=generator))
        lp = dist.log_prob(torch.tensor(idx, device=logits.device))
        return idx, lp, dist.entropy()


class MLPPolicy(nn.Module):
    """无消息传递的对照策略：context = MLP([mean node, max node, global])；边打分 = MLP([pair, context])。"""

    def __init__(self, capabilities: Sequence[str] = CAPABILITIES, hidden: int = 32) -> None:
        super().__init__()
        self.capabilities = list(capabilities)
        dims = feature_dims(len(self.capabilities))
        self.dims = dims
        self.hidden = int(hidden)
        ctx_in = 2 * dims["node"] + dims["global"]
        self.ctx = _mlp(ctx_in, hidden, hidden, layers=2)
        self.edge_head = _mlp(dims["pair"] + hidden, hidden, 1, layers=2)
        self.empty_logit = nn.Parameter(torch.zeros(()))

    def encode(self, snap: StateSnapshot, device: str | torch.device = "cpu") -> dict[str, Any]:
        feats = build_features(snap)
        node = feats["node"].to(device)
        g = feats["global"].to(device)
        ctx = self.ctx(torch.cat([node.mean(dim=0), node.max(dim=0).values, g], dim=-1))
        return {"feats": feats, "ctx": ctx, "g": g}

    def edge_logits(self, snap: StateSnapshot, device: str | torch.device = "cpu") -> torch.Tensor:
        enc = self.encode(snap, device=device)
        feats, ctx = enc["feats"], enc["ctx"]
        pair_keys = feats["pair_keys"]
        if not pair_keys:
            return torch.zeros(0, device=ctx.device)
        pair = feats["pair"].to(device)
        ctx_exp = ctx.unsqueeze(0).expand(len(pair_keys), -1)
        return self.edge_head(torch.cat([pair, ctx_exp], dim=-1)).squeeze(-1)

    def action_logits(
        self, snap: StateSnapshot, legal_actions: Sequence[Any], device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        if not legal_actions:
            raise ValueError("legal_actions 为空：当前状态无合法动作")
        feats = build_features(snap)
        enc = self.encode(snap, device=device)
        ctx = enc["ctx"]
        pair_keys = feats["pair_keys"]
        pair = feats["pair"].to(device)
        ctx_exp = ctx.unsqueeze(0).expand(len(pair_keys), -1)
        e_score = self.edge_head(torch.cat([pair, ctx_exp], dim=-1)).squeeze(-1)
        pair_index = feats["pair_index"]
        scores: list[torch.Tensor] = []
        for action in legal_actions:
            pairs = action_pair_keys(action)
            if not pairs:
                scores.append(self.empty_logit)
            else:
                s = torch.zeros((), device=ctx.device, dtype=e_score.dtype)
                for key in pairs:
                    if key not in pair_index:
                        raise ValueError(f"动作含未知节点对 {key}（节点: {feats['nodes']}）")
                    s = s + e_score[pair_index[key]]
                scores.append(s)
        return torch.stack(scores)

    @torch.no_grad()
    def act(
        self,
        snap: StateSnapshot,
        legal_actions: Sequence[Any],
        *,
        greedy: bool = False,
        device: str | torch.device = "cpu",
        generator: torch.Generator | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        logits = self.action_logits(snap, legal_actions, device=device)
        dist = torch.distributions.Categorical(logits=logits)
        idx = int(torch.argmax(logits)) if greedy else int(torch.multinomial(dist.probs, 1, generator=generator))
        lp = dist.log_prob(torch.tensor(idx, device=logits.device))
        return idx, lp, dist.entropy()


class ValueNet(nn.Module):
    """状态价值基线 V(s)（纯 MLP；输入 = global + node mean/max；与策略同特征来源）。"""

    def __init__(self, capabilities: Sequence[str] = CAPABILITIES, hidden: int = 32) -> None:
        super().__init__()
        dims = feature_dims(len(capabilities))
        self.net = _mlp(2 * dims["node"] + dims["global"], hidden, 1, layers=2)

    def forward(self, node: torch.Tensor, global_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([node.mean(dim=0), node.max(dim=0).values, global_feat], dim=-1)
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def value(self, snap: StateSnapshot, device: str | torch.device = "cpu") -> float:
        feats = build_features(snap)
        node = feats["node"].to(device)
        g = feats["global"].to(device)
        return float(self.forward(node, g).item())


def score_actions_from_edge_scores(
    edge_scores: torch.Tensor,
    pair_index: Mapping[tuple[str, str], int],
    legal_actions: Sequence[Any],
    *,
    empty_logit: float = 0.0,
) -> torch.Tensor:
    """给定所有 pair 的边分数 [P]，按匹配内边求和得到 legal_actions 的 logits [A]。"""
    out: list[torch.Tensor] = []
    for action in legal_actions:
        pairs = action_pair_keys(action)
        if not pairs:
            out.append(edge_scores.new_tensor(float(empty_logit)))
        else:
            s = torch.zeros((), device=edge_scores.device, dtype=edge_scores.dtype)
            for key in pairs:
                s = s + edge_scores[pair_index[key]]
            out.append(s)
    return torch.stack(out)


__all__ = [
    "GNNEncoder",
    "GNNPolicy",
    "MLPPolicy",
    "ValueNet",
    "score_actions_from_edge_scores",
]
