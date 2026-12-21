
> **历史说明（2026-12-21）**：本页是旧数值计数 pilot；当前主线已改为四能力存在性（color/shape/spatial/existence），见 [docs/50](50_存在性路线_2026-12-21.md) 与 [docs/51](51_存在性模型探索_2026-12-21.md)。本页数字不再作为当前主结果。
# 48 Budgeted Evidence Tree pilot 结果（2026-12-20；历史：数值计数版）

> 对应模型见 [docs/47](47_peer_tree模型_2026-12-20.md)。本页记录第一轮**可控 pilot**：先建模 → 图论精确解 → 强基线 → GNN 学习。1000/3000 与 E1 校准 run 在本地 CPU；10000 题扩展在云端 RTX 4090 上完成，并已按控制台“关机 → 勾选方框 → 确定”关闭 GPU。没有读 val-test；pilot 的可靠性/成本是受控参数，不是真实 12 个专家的 per-question 结果。

## 0. 结论先行

- **问题构造有效**：在“预算不宽裕”的构造下，固定星形（answer owner 直接问所有能力）经常不可行；精确树搜索会选 chain / 混合树。图结构本身有优化价值。
- **图论精确解**在 3 个 seed、1000 题上：平均期望可靠性 **0.5718 ± 0.0133**；star-opt **0.4751**，chain-opt **0.5471**，random **0.5395**。
- **GNN 学得会**：同样 3 个 seed 上 GNN **0.5714 ± 0.0133**，与图论最优的平均 gap **0.0004**；解码树 100% 可行。
- 扩大到 3000 题（单 seed）、10000 题（GPU，单 seed）与换成 E1 精度校准（1000 题）后结论保持。
- 当前 GNN 是**离线图求解器**；执行阶段的去中心化父节点选择尚未做；真实模型 per-question 可靠性也尚未接。

![pilot comparison](figures/peer_tree_pilot.png)

完整汇总：`results/peer-tree-pilot/summary.json`。

---

## 1. 问题怎么构造

### 1.1 任务

- 从 CLEVR `qa_val_dev.jsonl` 取题，只保留：
  - answer type ∈ {color, shape, number}；
  - 映射后的 root capability 在 \(R\) 内；
  - \(2 \le |R| \le 4\)。
- 只使用 `R` 与 root capability；不读取图像/val-test。
- 这样任务是真实 CLEVR 的能力需求分布，而不是凭空造 R。

### 1.2 Agent

12 个 agent = 4 capability × 3 scale：

- capability：color、shape、spatial、count；
- scale：small、medium、large；
- 节点成本：small 1、medium 2、large 3；
- 每个实例对每个 agent 采样一个可靠性 \(p_i\)（见下）；
- 每条边采样通信成本 \(d_{ij}\in[1,3]\) 与消息可靠性 \(q_{ij}\in[0.90,0.995]\)（对称 pair 参数）。

### 1.3 两种可靠性 profile

1. **controlled**（主 pilot）：按 capability × scale 给定基线，再加 N(0, 0.025) 噪声：
   - color: 0.86 / 0.91 / 0.95
   - shape: 0.85 / 0.90 / 0.94
   - spatial: 0.82 / 0.88 / 0.92
   - count: 0.70 / 0.66 / 0.68
2. **e1**（真实精度校准）：用 E1 val-dev native 指标近似：
   - color: 1.000 / 1.000 / 0.9995
   - shape: 1.000 / 1.000 / 0.9985
   - spatial: 0.9993 / 0.9993 / 0.9993
   - count: 0.6250 / 0.5341 / 0.5909

controlled 用于让节点选择/图结构有足够的张力；e1 用于看“用现有 12 专家的真实能力精度做校准”时结论是否还在。两者都不是 per-question 真实结果。

### 1.4 预算

对每个实例：

1. 枚举所有候选树（见下）；
2. 取最小可行成本 \(C_{\min}\)；
3. 设预算 \(B=C_{\min}+U(0,2)\)。

所以预算总是**紧但可行**；不是随便给一个大预算。星形树经常超预算，正是这个构造的意图。

### 1.5 目标

\[
\max_T \prod_{i\in V_T}p_i \prod_{(i,j)\in E_T} q_{ij}
\quad\text{s.t.}\quad
\sum_{i\in V_T}c_i+\sum_{(i,j)\in E_T}d_{ij}\le B.
\]

每个必需能力恰好选一个 agent；root 是 answer owner；树边 parent→child。

---

## 2. 图论求解

### 2.1 精确搜索

对每个 task：

- 每个必需能力有 3 个尺度可选 → 至多 \(3^{|R|}\le 81\) 种节点选择；
- 对选中节点枚举 labeled tree：
  - \(|R|=2\)：1 棵树；
  - \(|R|=3\)：3 棵树；
  - \(|R|=4\)：16 棵树；
- root 固定，树边定向为 parent→child；
- 计算成本与可靠性，保留预算内可靠性最大的树（并列取成本更低）。

这就是 budgeted maximum-reliability group Steiner arborescence 在小规模上的精确解。代码：`src/adtl/peer_tree/solver.py`。

### 2.2 强基线

| 基线 | 含义 |
|---|---|
| exact | 枚举所有候选树，图论精确最优 |
| star-opt | 只在星形树中精确搜索（answer owner 直接问所有能力） |
| chain-opt | 只在链形树中精确搜索（一次只问一个下一跳） |
| random | 所有可行树上的均匀平均 |
| no-collab | 单 agent，不能覆盖多能力；多能力任务为 0 |

**计分口径**：预算内不可行的基线在该题得 0（因为不能提交答案）；另报“共同可行子集”上的 exact−baseline，以区分“结构收益”和“能不能进预算”。

---

## 3. GNN 求解

### 3.1 特征与模型

- 12 节点完全图；
- 节点特征 18 维：capability one-hot(4)、scale one-hot(3)、\(p_i\)、节点成本、任务 required mask(4)、root capability mask(4)、预算；
- 边特征 4 维：通信成本、消息可靠性、scale 差、同 capability；
- 3 层 dense message passing，hidden=96；输出节点 logit 与有向边 logit；
- 训练：图论 exact 树作监督；BCE + listwise candidate ranking（对可行候选树 softmax，目标为 exact 树）；
- 解码：枚举可行候选树，用节点+边 logit 打分取最大；
- 训练规模：1000 题 run 为 700/150/150，50 epochs，CPU；10000 题 run 为 8000/1000/1000，30 epochs、eval every 5，`device=cuda`（RTX 4090）。

### 3.2 结果

**controlled，1000 题 × 3 seeds**：

| 方法 | 平均期望可靠性（test） |
|---|---:|
| exact | **0.5718 ± 0.0133** |
| star-opt | 0.4751 ± 0.0192 |
| chain-opt | 0.5471 ± 0.0192 |
| random | 0.5395 ± 0.0132 |
| GNN | **0.5714 ± 0.0133** |

- GNN−exact 平均 gap：**0.0004**（每 seed 0.00038–0.00045）。
- star-opt 可行率 81.8% ± 2.1%；chain-opt 可行率 95.6% ± 2.0%；exact 始终可行。
- 共同可行子集上：exact − star-opt = **+0.0158**，exact − chain-opt = **+0.0050**；说明不只是“star 进不了预算”，即便 star 可行，精确树仍更好。
- exact − random = **+0.0322**。

**controlled，3000 题（单 seed）**：

| 方法 | 平均期望可靠性 |
|---|---:|
| exact | 0.5554 |
| GNN | **0.5553**（gap 0.00014） |
| chain-opt | 0.5189 |
| random | 0.5247 |
| star-opt | 0.4596 |

**controlled，10000 题（GPU，单 seed）**：

| 方法 | 平均期望可靠性 |
|---|---:|
| exact | 0.5537 |
| GNN | **0.5536**（gap 0.00014） |
| chain-opt | 0.5253 |
| random | 0.5237 |
| star-opt | 0.4436 |

- star-opt 可行率 78.4%，chain-opt 94.6%，exact/GNN 均 100%。
- 共同可行子集：exact−star = +0.0152，exact−chain = +0.0054；exact−random = +0.0300。

**E1 精度校准，1000 题（单 seed）**：

| 方法 | 平均期望可靠性 |
|---|---:|
| exact | 0.7571 |
| GNN | **0.7568**（gap 0.00028） |
| chain-opt | 0.7280 |
| random | 0.7274 |
| star-opt | 0.6348 |

### 3.3 最优树长什么样

1000 题 × 3 seeds 的 test 上，exact 解（每 seed 150 题）：

- seed0：star 76，chain 62，branched 12
- seed1：star 72，chain 62，branched 16
- seed2：star 69，chain 73，branched 8

也就是说，最优解不是“永远星形”或“永远链形”；约 5–11% 的题需要真正分叉的树。这是图结构存在的直接证据。

### 3.4 单个 task 的完整例子：val:31298#858

![example task](figures/peer_tree_example.png)

这个 task 来自 CLEVR val-dev：

- **问题**：“How many red spheres are behind the red rubber ball?”
- **答案**：0；**R** = {color, shape, spatial, count}；**root** = count；**预算** B = 10.42。
- **Exact / GNN 选出的树**：`count-small → color-small → shape-large`，同时 `count-small → spatial-medium`；reliability = 0.456，cost = 10.36。
- **Star-opt**：为了不超预算，只能直接问 `shape-small`；reliability = 0.370，cost = 8.97。
- **Chain-opt**：0.397；**random**：0.365。

这正是“预算改变结构”的一个具体例子：star 的 cost 更低，但为了留在预算内只能用较弱的 shape-small；exact 让 `color-small` 多问一跳 `shape-large`，总可靠性更高。GNN 输出的树与 exact 完全相同。

数据文件：`results/peer-tree-pilot/example_task_val31298.json`；绘图脚本：`scripts/plot_peer_tree_example.py`。

---

## 4. 复现

```bash
cd ADTL

# controlled, 1000 tasks, seed 0
.venv/bin/python scripts/run_peer_tree_pilot.py \
  --n-tasks 1000 --seed 0 --epochs 50 --hidden 96 --layers 3 \
  --out results/peer-tree-pilot/seed0

# 汇总
.venv/bin/python scripts/summarize_peer_tree_pilot.py

# 测试
.venv/bin/python -m pytest -q tests/test_peer_tree.py tests/test_peer_tree_gnn.py
```

# 10000 tasks, GPU run (RTX 4090, 8000/1000/1000, 30 epochs)
.venv-train/bin/python scripts/run_peer_tree_pilot.py \
  --n-tasks 10000 --seed 5 --epochs 30 --hidden 96 --layers 3 \
  --batch-size 32 --eval-every 5 --train-frac 0.8 --val-frac 0.1 \
  --device cuda --out results/peer-tree-pilot/seed5-10000-gpu
```

其他 run：

- `results/peer-tree-pilot/seed1`, `seed2`
- `results/peer-tree-pilot/seed3-3000`
- `results/peer-tree-pilot/seed5-10000-gpu`
- `results/peer-tree-pilot/e1-seed0`
- 汇总 `results/peer-tree-pilot/summary.json`
- 示例 `results/peer-tree-pilot/seed0/examples.json`
- 10000 题 run 日志：`logs/peer-tree-10000-gpu.log`；GPU 运行/关机证据：`logs/gpu_peer_tree_running.png`, `logs/gpu_peer_tree_shutdown_success.png`

---

## 5. 诚实边界

1. **pilot 的 p/cost/q 是受控参数**。任务需求来自 CLEVR，但 agent 正确率不是从当前 12 个模型的逐题输出估计的；不能把 0.554/0.572 写成真实 CLEVR 集群准确率。
2. **E1 校准只是 per-capability 近似**（A/B/C ≈ 1，D-count 弱），不是 per-question、per-agent 的真实结果。
3. **GNN 是离线图求解器**：解码枚举候选树，执行时还没有改成每个 peer 的局部 parent 选择；目前它验证的是“GNN 能否逼近图论最优”，不是“GNN 自身就是去中心执行器”。
4. 目标函数目前是 AND 型（所有能力都需答对 + 所有边都需传对），没有多数投票/冗余/校准；后续可扩展。
5. 没有读 val-test；10000 题扩展用 GPU 跑完后已确认“操作成功、关机”并 SSH 不可达；当前实例保持关机。
6. 10000 题是单 seed；多 seed 的更大规模尚未跑；这是“先验证效果”的 pilot，不是最终论文规模。

---

## 5.1 计数精度敏感性：45.6% 不能作为最终结果

单任务图里的 0.456 是 controlled pilot 的**模型期望可靠性**，不是当前系统在 CLEVR 上的准确率。它低的一个直接原因是计数 agent 的 p 只有 0.68（且 controlled 表里 A/B/C 的 p 也是 0.82–0.95，不是 E1 的接近 1）。

按 E1 校准的 A/B/C 精度，固定其它量、只改 count agent 的 p，exact 期望可靠性是：

| count p | test 全部题 | 含 count 的题（n=71） |
|---:|---:|---:|
| 0.625（当前 E1 count） | 0.7575 | 0.5673 |
| 0.75 | 0.8112 | 0.6808 |
| 0.85 | 0.8541 | 0.7715 |
| 0.90 | 0.8756 | 0.8169 |
| 0.95 | 0.8971 | 0.8623 |

数据：`results/peer-tree-pilot/count_sensitivity.json`；脚本：`scripts/peer_tree_count_sensitivity.py`。这只是 what-if，不是新计数模型的实测。

结论：

- **当前 0.456 / 0.56 不能作为最终论文的主结果**；它只用于说明图结构/算法机制。
- 现在不用蒸馏，计数 agent 可以直接换成更强的计数基础模型（CountGD/CountAnything/VLM count specialist 等），A/B/C 也不必被旧 target 约束；但必须**先在同一 val-dev 口径下实测这个强模型的 p**，再重新跑 BET/GNN；不能拍脑袋把 p 改成 0.9。
- 如果强计数模型能到 0.85–0.90，绝对期望可靠性大致到 0.85–0.88，才算“拿得出手”；否则要继续换计数模型或增加冗余/校准。

---

## 6. 下一步

1. 将 GNN 解码改成去中心的多 peer parent 选择（或保留离线 solver 作为上界，并报告去中心策略的 gap）。
2. 用真实 12 专家在 val-dev 小样本上的 per-question 输出估计 \(p_i\)，把“真实数据”版本跑出来。
3. 更大规模/更深 GNN 仍按用户授权开关 GPU；本轮 10000 题已验证过关机流程，当前实例已关机。
4. 把故事文档、模型、结果和边界统一成一个完整的研究叙事；不要在此 pilot 上直接声称最终准确率。
