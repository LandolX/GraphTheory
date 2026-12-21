# GraphTheory — 群智智能 / ADTL

本仓库是《Graphs and Applications》课程项目 **ADTL（Adaptive Distillation Topology Learning）** 的公开快照：一个由 **12 个能力专家（4 种能力 × 3 个规模）** 组成的协作系统，研究“任务需要哪些能力 → 如何选一棵预算内可靠的协作树 → 各专家如何沿树贡献能力并组合出答案”。

> 当前主线不是“数值计数”，而是**四能力存在性**：`color / shape / spatial / existence`。旧的 counting route 与 v1 KD 实验保留为历史记录。

## 当前进展（2026-12-21）

- **12 个节点**：color / shape / spatial / exist × small / medium / large。
- **存在性 val-dev 测量**：R=2 **96.56%**、R=3 **90.15%**、R=4/all4 **67.78%**（模型侧 best 69.08%）；**all4 是瓶颈**。
- **单题全链路已跑通**：`val:4563` 上 `SLM-1.5B → R → color-root GNN 选树 → 真实 E1 checkpoints 执行`，答案 **purple**（gold=purple）。
  - SLM raw 输出不符合 schema、漏 shape；当前用模型自己 steps 的 `op→capability` 确定性修复，不能宣称“通用可靠 SLM 解析器”。
  - color-root GNN 是为该任务族额外训练的 pilot；existence 主线的“SLM→GNN→树执行”尚未闭合。
  - 结果：[`ADTL/results/peer-tree-execution/val4563-gnn.json`](ADTL/results/peer-tree-execution/val4563-gnn.json)
- **未读 val-test**；GNN 仍是离线中心规划；执行是 root-mediated 树路由，不是去中心协议；不是通用任务求解器。

## 从哪里读

| 入口 | 内容 |
|---|---|
| [`ADTL/docs/50_存在性路线_2026-12-21.md`](ADTL/docs/50_存在性路线_2026-12-21.md) | **当前主线的协议、测量、pilot、单题全链路与边界**（首推） |
| [`ADTL/docs/51_存在性模型探索_2026-12-21.md`](ADTL/docs/51_存在性模型探索_2026-12-21.md) | all4 existence 模型探索与负结果 |
| [`ADTL/docs/47_peer_tree模型_2026-12-20.md`](ADTL/docs/47_peer_tree模型_2026-12-20.md) | Budgeted Evidence Tree 建模 |
| [`ADTL/README.md`](ADTL/README.md) | 项目总入口（顶部有当前状态，下面为历史阶段记录） |
| [`ADTL/PROGRESS.md`](ADTL/PROGRESS.md) | 进度与决策日志（最新在顶部） |
| [`ADTL/AGENTS.md`](ADTL/AGENTS.md) | 项目约定、已知事实、坑与边界 |
| [`ADTL/docs/figures/peer_tree_color_example.png`](ADTL/docs/figures/peer_tree_color_example.png) | `val:4563` 的 SLM→GNN→执行图 |

## 目录

```text
ADTL/
├── src/adtl/                 # 核心代码：E1–E6、peer_tree（BET/GNN/执行）、e5 执行器、count_v2 等
├── scripts/                  # 训练/评测/树执行/SLM 解析/绘图入口
├── configs/                  # 12 节点、训练、SLM prompt、pipeline 配置
├── docs/                     # 研究文档与图（当前入口 docs/50、docs/51）
├── tests/                    # 本地 pytest（当前全量 245 passed）
├── env/                      # 本地/云端环境规格
├── manifests/                # 模型/数据/仓库树 manifest 与校验信息
├── results/                  # **精选结果**：peer-tree-*、slm-parse、e1 等
├── logs/                     # **精选证据**：当前全链路日志与关机截图
├── source/                   # 课程汇报原始材料副本
├── AGENTS.md / PROGRESS.md / SPEC.md
```

## 仓库里没有什么

为了保持仓库可克隆、可审阅，以下大体积/临时内容**未入库**：

- `ADTL/datasets/`（CLEVR 原始图像/问题、派生 split；约 37 GB）
- `ADTL/models/`（SLM、参考专家权重；约 11 GB）
- `ADTL/checkpoints/`（E1/E3 训练产物；约 720 MB）
- `ADTL/temp_work/`（2.7 GB 临时实验）、`ADTL/.venv/`、`ADTL/third_party/`（第三方参考代码，许可与来源见原项目记录）
- 未精选的 `ADTL/results/` 与训练全量日志（原始结果约 3.4 GB）

完整复现需按 `ADTL/env/`、`ADTL/manifests/` 准备环境与数据，并在 GPU 上重新产出权重/结果。`ADTL/third_party` 的代码与许可不在本快照内；C 空间主干只复用视觉 backbone，不依赖 relsgg 训练代码。

## 复现入口

```bash
cd ADTL
# 本地纯 CPU 测试（不跑大模型）
.venv/bin/python -m pytest -q

# GPU 全链路（需云端 .venv-train 与 E1 checkpoints）
.venv-train/bin/python scripts/slm_parse_current.py --task-id val:4563 \
  --model-dir models/slm/Qwen2.5-1.5B-Instruct --device cuda \
  --out results/slm-parse/current-val4563-1p5b-repaired.json
.venv-train/bin/python scripts/run_peer_tree_color_gnn.py \
  --slm-result results/slm-parse/current-val4563-1p5b-repaired.json \
  --device cuda --out results/peer-tree-color-gnn/seed0
.venv-train/bin/python scripts/run_peer_tree_example.py --task-id val:4563 \
  --plan results/peer-tree-color-gnn/seed0/holdout_val4563.json --plan-key gnn \
  --pool checkpoints/expert_pool/e1-seed0/manifest.json --device cuda \
  --out results/peer-tree-execution/val4563-gnn.json
```

更细的命令、数据/环境准备与负结果见 [`ADTL/docs/50_存在性路线_2026-12-21.md`](ADTL/docs/50_存在性路线_2026-12-21.md)。
