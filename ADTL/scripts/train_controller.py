#!/usr/bin/env python3
"""E4：GNN+RL 拓扑控制器与强 baselines（CPU 冒烟 / 云上可扩展）。

用法示例（本地 CPU、toy 合成 env）：
  .venv/bin/python scripts/train_controller.py --algo reinforce ppo random greedy search \
      --episodes 4 --eval-episodes 2 --budget 4 --rounds 2 --nodes 4 --hidden 16 \
      --output-dir results/e4-smoke
  .venv/bin/python scripts/train_controller.py --algo exhaustive bc gnn-greedy mlp-greedy \
      --episodes 4 --eval-episodes 2 --budget 4 --rounds 2 --nodes 4 --hidden 16 \
      --bc-episodes 2 --bc-epochs 4 --search-plans 6 --output-dir results/e4-smoke
  # 导出 E3 可用 plan（{"nodes":[...],"rounds":[[["A","B"],...],...]}）：
  .venv/bin/python scripts/train_controller.py --algo reinforce --episodes 8 --eval-episodes 4 \
      --budget 4 --rounds 2 --nodes 4 --output-dir results/e4-smoke --export-plan results/e4-smoke/plan.json

接 E3 真实 TopologyEnv（需 src/adtl/topology/env.py 落盘；本地 CPU 仅 mock/极小配置）：
  .venv/bin/python scripts/train_controller.py --env topology --expert-pool checkpoints/expert_pool/<pool>/manifest.json \
      --algo random --eval-episodes 1 --budget 3 --rounds 2 --state-limit 8 --final-limit 8 \
      --output-dir results/e4-smoke --export-plan results/e4-smoke/plan.json

约定（与 Lead/E3/E5/E6 对齐）：
- 动作=每轮合法 matching（tuple of undirected pairs）；动作只来自 env.legal_actions()（硬掩码），不在全空间做惩罚。
- 训练/评估只用 meta-train 内部划分：state 样本图像区间 [46024,60000)，final 样本 [60000,70000)；
  **不使用 val-dev 选控制器、不使用 val-test**（toy env 无数据，partition="toy-synthetic"）。
- 动作空间枚举仅 n_nodes<=8；12 节点压力设置明确拒绝（会报错，不假装支持）。
- metrics.json 顶层含：experiment="E4"、method、variant、seed、budget、rounds、nodes、required_capabilities、
  mock_backbone、partition、edges{distinct_edges,executed_edges}、cost{elapsed_seconds,gpu_seconds,...}、
  metrics{primary/mean_accuracy, per_capability, ...}；每 eval seed 的 return/plan 写 episodes.json 与 plans/。
- 约束透传：--connectivity {required,none}、--reuse {allow,forbid} 对 toy/E3 均支持；--direction（E3 pending）、
  --support-k、--kd-weight 仅 --env topology 透传 E3（toy 使用会明确报错）；未支持项见 docs/17。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

ADTL_ROOT = Path(__file__).resolve().parents[1]
SRC = ADTL_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adtl.control.algos import (  # noqa: E402
    ALL_ALGOS,
    E4Config,
    ExhaustiveLimitExceeded,
    METHOD_NAMES,
    episode_to_public,
    plan_export_dict,
    plan_to_rounds,
    run_algo,
    summarize_metrics,
    to_jsonable,
)
from adtl.control.toy_env import ToyTopologyEnv  # noqa: E402
from adtl.labels import CAPABILITIES  # noqa: E402

DEFAULT_MEDIUM_NODES = ["A-color-medium", "B-shape-medium", "C-spatial-medium", "D-count-medium"]


def parse_caps(text: str | None) -> list[str] | None:
    if not text:
        return None
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        return None
    if parts == ["all4"]:
        return list(CAPABILITIES)
    bad = [p for p in parts if p not in CAPABILITIES]
    if bad:
        raise SystemExit(f"--required 含未知能力 {bad}（可选 {CAPABILITIES} 或 all4）")
    return parts


def parse_range(text: str | None, default: tuple[int, int]) -> tuple[int, int]:
    if not text:
        return default
    if isinstance(text, (tuple, list)) and len(text) == 2:
        return int(text[0]), int(text[1])
    raw = str(text).replace(":", ",").strip("[]()")
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    if len(parts) != 2:
        raise SystemExit(f"image range 需要 'lo,hi'（半开区间），得到 {text!r}")
    lo, hi = int(parts[0]), int(parts[1])
    if not (0 <= lo < hi):
        raise SystemExit(f"非法 image range [{lo},{hi})")
    return lo, hi


def default_pool_path() -> str | None:
    for rel in (
        "checkpoints/expert_pool/e4-smoke-4/manifest.json",
        "checkpoints/expert_pool/e4-medium-4/manifest.json",
        "checkpoints/expert_pool/e3-smoke-4/manifest.json",
    ):
        p = ADTL_ROOT / rel
        if p.is_file():
            return rel
    return None


def build_toy_env(args: argparse.Namespace, required: Sequence[str]) -> Any:
    n = args.nodes
    nodes: Any = n
    if args.node_ids:
        nodes = [x.strip() for x in args.node_ids.split(",") if x.strip()]
    if args.direction is not None:
        raise SystemExit("toy env 不支持 --direction（E3 也 pending；当前仅无向互学）；请勿传 --direction")
    if args.support_k is not None:
        raise SystemExit("--support-k 仅 --env topology（E3）支持；toy synthetic env 没有 K-shot support")
    if args.kd_weight is not None:
        raise SystemExit("--kd-weight 仅 --env topology（E3）支持；toy synthetic env 无 KD 权重")
    if args.probe_limit is not None:
        raise SystemExit("--probe-limit 仅 --env topology（E3）支持；toy synthetic env 无 probe 样本")
    if args.kd_steps is not None:
        raise SystemExit("--kd-steps 仅 --env topology（E3）支持；toy synthetic env 无 KD 步数")
    toy_edge_cost = args.toy_edge_cost if args.edge_cost is None else float(args.edge_cost)
    env = ToyTopologyEnv(
        nodes=nodes,
        required_capabilities=list(required),
        budget=args.budget,
        rounds=args.rounds,
        connectivity=args.connectivity,
        reuse=args.reuse,
        seed=args.seed,
        jitter=args.toy_jitter,
        edge_cost=toy_edge_cost,
        cost_mode=args.cost_mode,
        reward_aggregate=args.reward_aggregate,
        transfer_rate=args.toy_transfer_rate,
    )
    return env


def build_topology_env(args: argparse.Namespace, required: Sequence[str], cfg: E4Config) -> Any:
    """接 E3 TopologyEnv（接口见 task-10 契约 / train-core 2026-12-18 消息）。

    状态样本（KD 训练）来自 meta-train 图像区间 [46024,60000)；final 样本来自 [60000,70000)；
    不读 val-dev/val-test。
    """
    try:
        from adtl.topology.env import TopologyEnv
        from adtl.topology import probe as topo_probe
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "E3 topology 环境不可用（src/adtl/topology/env.py 尚未落盘或导入失败）："
            f"{type(exc).__name__}: {exc}。请先用 --env toy 跑通控制器；待 E3 落盘后再接。"
        ) from exc

    pool = args.expert_pool or default_pool_path()
    if not pool:
        raise RuntimeError(
            "找不到 expert pool manifest：请用 --expert-pool 指定（Lead 约定 manifest 含 nodes.{NODE}.checkpoint；"
            "默认 S=4 代表 A-color-medium,B-shape-medium,C-spatial-medium,D-count-medium）"
        )
    nodes = [x.strip() for x in args.node_ids.split(",") if x.strip()] if args.node_ids else list(DEFAULT_MEDIUM_NODES)

    train_lo, train_hi = parse_range(args.train_image_range, (46024, 60000))
    eval_lo, eval_hi = parse_range(args.eval_image_range, (60000, 70000))

    def _samples(image_range: tuple[int, int], limit: int, shuffle: bool) -> dict[str, list]:
        out: dict[str, list] = {}
        for cap in CAPABILITIES:
            n = 0 if limit <= 0 else int(limit)
            out[cap] = topo_probe.load_labeled_samples(
                cap, "meta-train", limit=n, image_range=image_range, seed=int(args.seed), shuffle=shuffle
            )
        return out

    state_samples = _samples((train_lo, train_hi), args.state_limit, True)
    final_eval_samples = _samples((eval_lo, eval_hi), args.final_limit, False)

    kwargs: dict[str, Any] = {
        "nodes": nodes,
        "required_capabilities": list(required),
        "budget": int(args.budget),
        "rounds": int(args.rounds),
        "state_samples": state_samples,
        "final_eval_samples": final_eval_samples,
        "connectivity_required": args.connectivity == "required",
        "reuse_allowed": args.reuse == "allow",
        "reward_mode": "terminal" if cfg.reward_mode == "terminal" else "accuracy_delta",
        "edge_cost": 0.0 if args.edge_cost is None else float(args.edge_cost),
        "seed": int(args.seed),
        "episode_seed": int(args.seed),
        # 不能漏传 device：E4 的 topology env 默认 device="cpu"，而 KD 训练在 env.step() 里；
        # 不传会让 PPO/REINFORCE/BC 在 CPU 上跑 KD（GPU 1MiB、CPU 700%），2026-12-18 云端 pilot 踩过。
        "device": str(cfg.device),
        "state_partition": "meta-train",
        "final_partition": "meta-train",
    }
    if args.support_k is not None:
        kwargs["support_k"] = int(args.support_k)
    if args.kd_weight is not None:
        kwargs["kd_weight"] = float(args.kd_weight)
    if args.probe_limit is not None:
        kwargs["probe_limit"] = int(args.probe_limit)
    if args.kd_steps is not None:
        kwargs["kd_steps"] = int(args.kd_steps)
    if args.direction is not None:
        raise SystemExit("E3 的 --direction pending（train-core：当前仅无向互学，不支持有向动作）；不要传 --direction")
    # 注：E3 env 没有 mock_backbone 构造参数；mock 状态由 pool/checkpoint 元数据决定并回显在 env.state()['mock_backbone']

    env = None
    errors: list[str] = []
    # 1) 首选 from_expert_pool（train-core 推荐）
    if hasattr(TopologyEnv, "from_expert_pool"):
        try:
            env = TopologyEnv.from_expert_pool(pool, **kwargs)
        except TypeError as exc:
            errors.append(f"from_expert_pool TypeError: {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"from_expert_pool {type(exc).__name__}: {exc}")
    if env is None:
        # 2) 退回直接构造：nodes = [{"id":..., "checkpoint":...}]（从 pool manifest 取 checkpoint）
        try:
            manifest = json.loads((ADTL_ROOT / pool).read_text(encoding="utf-8")) if not Path(pool).is_absolute() else json.loads(Path(pool).read_text(encoding="utf-8"))
            pool_nodes = manifest.get("nodes", {})
            node_specs = []
            for nid in nodes:
                if nid not in pool_nodes:
                    raise RuntimeError(f"expert pool {pool} 缺少节点 {nid}（可用：{sorted(pool_nodes)}）")
                ck = pool_nodes[nid].get("checkpoint")
                node_specs.append({"id": nid, "checkpoint": ck, "mock": bool(pool_nodes[nid].get("mock_backbone", False))})
            direct = dict(kwargs)
            direct["nodes"] = node_specs
            env = TopologyEnv(**direct)
        except TypeError as exc:
            errors.append(f"TopologyEnv TypeError: {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"TopologyEnv {type(exc).__name__}: {exc}")
    if env is None:
        raise RuntimeError("无法构造 E3 TopologyEnv：\n  " + "\n  ".join(errors))
    return env


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _export_path_for(path: str, algo: str, multi: bool) -> Path:
    p = Path(path)
    if not multi:
        return p
    return p.with_name(f"{p.stem}.{algo}{p.suffix or '.json'}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="E4 GNN+RL 拓扑控制器与 baselines（CPU 冒烟；动作枚举 n<=8；12 节点未支持）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--algo", nargs="+", choices=ALL_ALGOS, default=["random"], help=f"算法/基线：{ALL_ALGOS}")
    ap.add_argument("--env", choices=["toy", "topology"], default="toy", help="toy=合成动力学；topology=接 E3 TopologyEnv")
    ap.add_argument("--expert-pool", default=None, help="E3 expert pool manifest（--env topology 用）")
    ap.add_argument("--node-ids", default=None, help="逗号分隔 node id；toy 默认由 --nodes 生成，topology 默认 S=4 medium reps")
    ap.add_argument("--nodes", type=int, default=4, help="toy env 节点数（默认 4；>8 拒绝）")
    ap.add_argument("--budget", type=int, default=4, help="边预算 B（累计不同边数）")
    ap.add_argument("--rounds", type=int, default=2, help="轮数 T")
    ap.add_argument("--required", default="all4", help="required capabilities：all4 或逗号分隔 color,shape,spatial,count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=8, help="RL/BC 训练 episodes（toy env 的 seed 数）")
    ap.add_argument("--eval-episodes", type=int, default=4, help="eval episodes（seed = seed+1000+i）")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--gnn-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--batch-episodes", type=int, default=4)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--reward-mode", choices=["sum", "terminal"], default="sum",
                    help="sum=逐步 reward 求和（E3 accuracy_delta 下=终端提升−成本；toy 与 terminal 等价）；terminal=env.terminal_reward")
    ap.add_argument("--final-eval", action="store_true", help="每次评估后调用 env.final_evaluate()（E3 真实 env 可能很贵；toy 可开）")
    ap.add_argument("--baseline", choices=["mean", "none"], default="mean", help="REINFORCE baseline")
    ap.add_argument("--search-plans", type=int, default=16, help="search（随机搜索）候选计划数")
    ap.add_argument("--max-exhaustive-plans", type=int, default=2000, help="exhaustive 计划数上限（超过明确拒绝）")
    ap.add_argument("--bc-episodes", type=int, default=8, help="BC/gnn-greedy 的专家轨迹 episodes")
    ap.add_argument("--bc-epochs", type=int, default=20)
    ap.add_argument("--bc-expert", choices=["search", "greedy", "exhaustive"], default="search")
    ap.add_argument("--connectivity", choices=["required", "none"], default="required")
    ap.add_argument("--reuse", choices=["allow", "forbid"], default="allow")
    ap.add_argument("--direction", default=None, help="PENDING（E3 当前不支持有向）；传了会报错")
    ap.add_argument("--support-k", type=int, default=None, help="E3 support K-shot（仅 --env topology；toy 不支持）")
    ap.add_argument("--kd-weight", type=float, default=None, help="E3 KD 权重（仅 --env topology；toy 不支持）")
    ap.add_argument("--probe-limit", type=int, default=None, help="E3 每能力 probe 样本数（仅 topology；toy 不支持）")
    ap.add_argument("--kd-steps", type=int, default=None, help="E3 每次迁移的 KD 步数（仅 topology；toy 不支持）")
    ap.add_argument("--edge-cost", type=float, default=None,
                    help="每新增不同边的成本系数（toy 默认 0.02；E3 默认 0.0；给定则两者都用此值）")
    ap.add_argument("--state-limit", type=int, default=16, help="E3 每能力 state 样本数（meta-train [lo,hi)）")
    ap.add_argument("--final-limit", type=int, default=16, help="E3 每能力 final 样本数（meta-train [lo,hi)）")
    ap.add_argument("--train-image-range", default="46024,60000", help="E3 控制器训练用 meta-train 图像区间 [lo,hi)")
    ap.add_argument("--eval-image-range", default="60000,70000", help="E3 控制器验证/测试用 meta-train 图像区间 [lo,hi)")
    ap.add_argument("--toy-jitter", type=float, default=0.02)
    ap.add_argument("--toy-edge-cost", type=float, default=0.02)
    ap.add_argument("--cost-mode", choices=["executed", "distinct"], default="executed")
    ap.add_argument("--reward-aggregate", choices=["max", "mean"], default="mean", help="toy 奖励聚合：mean（默认，transfer 可提升）| max（初始即 0.9，无提升）")
    ap.add_argument("--toy-transfer-rate", type=float, default=0.6)
    ap.add_argument("--mock-backbone", action="store_true", help="E3/mock 标记（toy env 始终 mock）")
    ap.add_argument("--device", default="cpu", help="cpu / cuda / cuda:0")
    ap.add_argument("--variant", default="", help="metrics.variant（默认 <algo>@<env>）")
    ap.add_argument("--output-dir", default="results/e4-smoke")
    ap.add_argument("--run-name", default="", help="可选子目录名")
    ap.add_argument("--export-plan", default=None, help="导出最终 plan JSON 到该路径（E3 --plan-file 格式）")
    ap.add_argument("--config", default=None, help="可选 YAML 默认值文件（configs/train/e4_*.yaml；CLI 显式值优先）")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(raw_argv)
    if args.config:
        import yaml

        cfg_path = Path(args.config)
        if not cfg_path.is_absolute():
            cfg_path = ADTL_ROOT / cfg_path
        cfg_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        # 显式 CLI 参数优先：记录 argv 中出现的 option 字符串，只对未显式给出的参数应用 config 默认值
        provided_opts = {tok.split("=", 1)[0] for tok in raw_argv if str(tok).startswith("--")}
        for action in ap._actions:  # type: ignore[attr-defined]
            dest = action.dest
            if dest in ("help", "config") or dest not in cfg_yaml:
                continue
            if any(opt in provided_opts for opt in action.option_strings):
                continue
            setattr(args, dest, cfg_yaml[dest])

    required = parse_caps(args.required) or list(CAPABILITIES)
    train_lo, train_hi = parse_range(args.train_image_range, (46024, 60000))
    eval_lo, eval_hi = parse_range(args.eval_image_range, (60000, 70000))
    if args.env == "topology":
        if train_lo < 46024 or train_hi > 70000 or eval_lo < 46024 or eval_hi > 70000:
            raise SystemExit("E3 的 meta-train 内部划分必须落在 [46024,70000) 内（不得用 val-dev/val-test）")
    partition = (
        f"meta-train train=[{train_lo},{train_hi}) eval=[{eval_lo},{eval_hi}); no val-dev for selection; no val-test"
        if args.env == "topology"
        else "toy-synthetic (no CLEVR data; no val-dev/val-test)"
    )
    device = args.device

    base = E4Config(
        env_kind=args.env,
        episodes=args.episodes,
        eval_episodes=args.eval_episodes,
        budget=args.budget,
        rounds=args.rounds,
        nodes=args.nodes,
        required_capabilities=list(required),
        seed=args.seed,
        hidden=args.hidden,
        gnn_layers=args.gnn_layers,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip=args.clip,
        ppo_epochs=args.ppo_epochs,
        batch_episodes=args.batch_episodes,
        entropy_coef=args.entropy_coef,
        value_coef=args.value_coef,
        reward_mode=args.reward_mode,
        final_eval=bool(args.final_eval),
        baseline=args.baseline,
        search_plans=args.search_plans,
        max_exhaustive_plans=args.max_exhaustive_plans,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        bc_expert=args.bc_expert,
        connectivity=args.connectivity,
        reuse=args.reuse,
        device=device,
        variant=args.variant,
        mock_backbone=True if args.env == "toy" else bool(args.mock_backbone),
        partition=partition,
        partition_train=f"meta-train[{train_lo},{train_hi})" if args.env == "topology" else "n/a (toy)",
        partition_eval=f"meta-train[{eval_lo},{eval_hi})" if args.env == "topology" else "n/a (toy)",
        expert_pool=args.expert_pool,
        direction=args.direction,
        support_k=args.support_k,
        kd_weight=args.kd_weight,
    )

    # 构造 env（一次；各 algo 通过 reset 复用）
    try:
        if args.env == "toy":
            env = build_toy_env(args, required)
        else:
            env = build_topology_env(args, required, base)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[E4] ERROR 构造环境失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 2

    env_nodes = list(getattr(env, "nodes", []))
    if len(env_nodes) > 8:
        print(
            f"[E4] ERROR 动作空间枚举仅支持 n_nodes<=8；当前 env.nodes={len(env_nodes)}（{env_nodes}）。"
            "12 节点压力设置未支持（见 docs/17）",
            file=sys.stderr,
        )
        return 2
    print(f"[E4] env={type(env).__name__} nodes={env_nodes} B={getattr(env, 'budget', None)} T={getattr(env, 'rounds', None)} "
          f"required={list(getattr(env, 'required_capabilities', required))} partition={partition} device={device}",
          flush=True)

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = ADTL_ROOT / out_root
    if args.run_name:
        out_root = out_root / args.run_name
    multi = len(args.algo) > 1
    exit_code = 0
    for algo in args.algo:
        cfg = E4Config(**{**base.__dict__, "algo": algo})
        out_dir = out_root / algo
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[E4] ===== algo={algo} (method={METHOD_NAMES[algo]}) -> {out_dir.relative_to(ADTL_ROOT)} =====", flush=True)
        t0 = time.perf_counter()
        try:
            run = run_algo(env, cfg, device=device)
        except ExhaustiveLimitExceeded as exc:
            msg = f"exhaustive 跳过：{exc}"
            print(f"[E4] {msg}", file=sys.stderr, flush=True)
            _write_json(out_dir / "error.json", {"experiment": "E4", "algo": algo, "error": msg})
            exit_code = 1
            continue
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[E4] ERROR algo={algo}: {msg}", file=sys.stderr, flush=True)
            traceback.print_exc()
            _write_json(out_dir / "error.json", {"experiment": "E4", "algo": algo, "error": msg})
            exit_code = 1
            continue
        metrics = summarize_metrics(cfg, run, env, device=device, output_dir=str(out_dir))
        metrics["wall_seconds_script"] = float(time.perf_counter() - t0)
        _write_json(out_dir / "metrics.json", metrics)
        episodes = [episode_to_public(r) for r in run["eval_results"]]
        _write_json(out_dir / "episodes.json", {"experiment": "E4", "algo": algo, "method": METHOD_NAMES[algo],
                                                "seed": args.seed, "partition": partition, "episodes": episodes})
        if run.get("train_history") is not None:
            _write_json(out_dir / "train_history.json", run["train_history"])
        # per-seed plan 文件 + best plan（E3 --plan-file 格式）
        plans_dir = out_dir / "plans"
        for i, r in enumerate(run["eval_results"]):
            seed_i = int(r.get("seed", args.seed + 1000 + i))
            _write_json(plans_dir / f"seed_{seed_i}.json", plan_export_dict(env_nodes, r.get("plan", [])))
        best_idx = max(range(len(run["eval_results"])), key=lambda i: (float(run["eval_results"][i]["return"]), -i))
        best_pub = episodes[best_idx]
        best_plan_dict = plan_export_dict(env_nodes, run["eval_results"][best_idx].get("plan", []))
        _write_json(out_dir / "plan_best.json", best_plan_dict)
        if args.export_plan:
            # 只写 E3 约定的两个字段（nodes + rounds），不夹带 meta
            exp_path = _export_path_for(args.export_plan, algo, multi)
            _write_json(exp_path, plan_export_dict(env_nodes, run["eval_results"][best_idx].get("plan", [])))
            print(f"[E4] exported plan -> {exp_path}", flush=True)
        m = metrics["metrics"]
        print(
            f"[E4] {algo}: primary_mean_accuracy={m['primary']['mean_accuracy']:.4f} mean_return={m['mean_return']:.4f} "
            f"distinct_edges={metrics['edges']['distinct_edges']:.2f} executed_edges={metrics['edges']['executed_edges']:.2f} "
            f"elapsed={metrics['cost']['elapsed_seconds']:.2f}s train={metrics['cost']['train_seconds']:.2f}s",
            flush=True,
        )
        print(f"[E4] {algo}: plan(best eval seed {best_pub.get('seed')}) = {plan_to_rounds(run['eval_results'][best_idx].get('plan', []))}", flush=True)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
