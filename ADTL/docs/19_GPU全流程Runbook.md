# 19 GPU 全流程 Runbook（2026-12-18 代码就绪；待租卡）

> **2026-12-19 目标更新（先读）**：用户已确认主线目标改为“一次任务至少一个目标专家掌握全部所需能力并解题”，教学为单向汇聚，控制器同时选每组参与者、目标与边；新模型见 [docs/22](22_单向汇聚系统建模与GNN图表示.md)。本 runbook 中“per-expert all4 / 双向 / 固定 4 代表 / mean accuracy”等流程属于旧设定，**不能直接用来执行新模型**。用户已停云实例；新的实验/预算须按 docs/22 重新设计。**v1 当前本地进展与下一步短时 GPU 真实-KD gate 见 [docs/25](25_v1图论基线与真实KD接口_本地验证.md) §6；在用户明确同意前不要用本页旧 pipeline 直接开 v1 训练。**

> **状态**：数据集已确认锁定；12 节点初始化权重、本地环境、E1–E6 代码、E5 真实 checkpoint provider、P-A/P-B、SLM→E5 入口均已就绪并完成**本地 CPU 冒烟**。**没有 GPU 结果**；C 真权重、GPU/CUDA、完整训练/收敛、E4 RL 效果、val-test 最终结果都**还没有跑**。本文件是租卡后的操作手册；卡型/价格/预算见 [docs/12 §6](12_云GPU选型与训练环境建议.md#6-2026-12-18-定稿卡型公开价格与分期预算)。
>
> 相关：[docs/12](12_云GPU选型与训练环境建议.md)、[docs/13](13_训练管线E1E2.md)、[docs/14](14_程序执行器与E5评测.md)、[docs/16](16_E3静态拓扑蒸馏.md)、[docs/17](17_E4控制器.md)、[docs/18](18_E6统计与消融.md)、[docs/11](11_数据集准备与确认.md)、[docs/10](10_模型复用统一接口与数据方案.md)。

## 0. 现在到哪一步（本地证据）

| 项 | 状态/证据 |
| --- | --- |
| 数据 | CLEVR train/val 70,000/15,000 图 + 34 个派生文件；`verify_datasets.py` **77/77**、exit 0；用户 2026-12-18 确认锁定（`manifests/datasets/user_confirmation.json`） |
| 模型/环境 | 12 节点初始化源、2 个 SLM、BERT、ResNet-18 已校验；云 `.venv-train` **112 pins**（含 `ijson==3.6.0` 供数据校验；**未在真实 GPU 安装验证**） |
| 代码 | E1/E2（`train_experts`/`eval_zeroshot`/`train_adapt`）、E2 容量探针（`capacity_probe`）、E3（`train_distill`）、E4（`train_controller`）、E5（程序执行器 + `dump_e5_predictions` + `checkpoint_provider` + P-A/P-B/SLM-R）、SLM 解析（`parse_tasks`）、E6（`analyze_results`/`run_ablations`）、专家池（`make_expert_pool`）及编排（`run_e1_pool`/`finalize_main_pool`/`run_pipeline`） |
| 本地测试/冒烟 | `pytest -q` 全绿（本机 CPU，约 1–2 分钟）；E1/E2/E3/E4/E5/E6 各自 smoke 见 docs/13–18；**E4 plan→E3 `--plan-file`→E5 全链路**：`results/e3-smoke/lead-e4-plan-chain/`、`results/e5-smoke/lead-chain/pa_pb/`（4 个 small 节点 + mock C + 微小样本，**只是联调，不是性能**） |
| 未验证 | C 真权重加载/前向/训练（需云 `.venv-train`）；GPU/CUDA；真实 medium 池的 E3/E4/E5；E4 RL 的必要性；SLM 解析质量；val-test |

> 本地冒烟不能当性能：E1 小 checkpoint 只训练 1 步，E3/E4/E5 冒烟均为极小样本；C 本地只能用 mock。**不要把本地 smoke 写进论文结果表。**

## 1. 选卡与首轮预算（详见 docs/12 §6）

- 首轮建议 **1×48GB**：A6000 48GB（国内监测低价约 ¥2.20/h）或 L40S 48GB（约 ¥4.68/h，海外平台；国内平台当日报价可能不同）；A100 40GB（约 ¥3.45/h）可作次选；只能 24GB 时选 4090D/4090（约 ¥1.14/¥0.87/h）并接受降 batch/检查点/SLM QLoRA。**先单卡 pilot，不要先租多卡。**
- 磁盘 ≥200GB、RAM ≥64GB、CPU ≥8 核；下单前 `nvidia-smi` 确认驱动支持 cu129（老驱动退 cu126/cu130；cu124/cu121 只支持旧 main 环境）。
- 公开价格是 2026-12-18 监测的**最低标价**（[快报](https://rentgpu.link/posts/daily-2026-12-18)，更新 16:30），可能为活动/竞价/海外价，**以下单页为准**。
- **首轮建议授权 20–30 GPU-h** 做 pilot + E2 gate（按 A6000/L40S 量级约 ¥44–140，不含存储/网络），看到 E1/E3/E4 的实测耗时和显存后再批 main（docs/04 的 MVP 粗估 70–200 GPU-h、完整 150–400 GPU-h；必须校准）。**不要在没有 pilot 的情况下按上限租用。**

## 2. 上云：传数据、建环境、做校验

```bash
cd /data/ADTL    # 以下命令都在 ADTL 根目录；实际路径按云上改
# 1) 数据：只传 zip + 派生数据 + 标注；train/val 图像按需只保留（test 不提取）
#    rsync 示例见 docs/07 §2.1；本地已有 datasets/ 与 manifests/
unzip -q datasets/clevr/CLEVR_v1.0.zip 'CLEVR_v1.0/images/train/*' 'CLEVR_v1.0/images/val/*' -d datasets/clevr
# 2) 模型/初始化：models/ 可传，或在云上按 registry 固定 revision 拉取
# 3) 新训练环境（只有这一套用于新 12 节点；旧 main/relsgg 仅在跑旧基线时需要）
bash env/setup_cloud.sh --target train 2>&1 | tee logs/env-train-cloud-install.log
# 若用更老驱动：加 --cuda cu126|cu130（见 env/setup_cloud.sh --help）
# 4) 版本/加载探针（C 三档 DINOv3 backbone 真加载在这里验证；Qwen 可选 --load-slm）
.venv-train/bin/python scripts/env/verify_train_env.py --load-models 2>&1 | tee logs/env-train-cloud-probe.log
# 5) 资产/数据/测试（verify_datasets 需要 ijson==3.6.0，已加入 requirements-cloud-train）
.venv-train/bin/python scripts/verify_models.py 2>&1 | tee logs/cloud-verify-models.log
.venv-train/bin/python scripts/verify_datasets.py 2>&1 | tee logs/cloud-verify-datasets.log
.venv-train/bin/python -m pytest -q 2>&1 | tee logs/cloud-pytest.log
```

- 数据/模型资产**不要落盘凭证**；HF/SAM3 token 只走环境变量。不要绕过 gated SAM3。
- 首次上传/解压/repo 版本以 `manifests/datasets/dataset_manifest.json` 与 `docs/11` 为准。

## 3. 主流程（MVP main；一条配置，分段执行）

配置文件：`configs/pipeline/gpu_mvp.yaml`（113 个 job：verify ×4、E1、E2 容量、E2 K-shot、E3 静态、E4 控制器、finalize、E5 val-dev、SLM val-dev、分析）。命令参数与 E6 main profile 对齐；**`gpu_mvp.yaml` 不含 val-test**。

先 dry-run 检查（不会启动训练；`.venv-train` 尚未建也可 dry-run）：

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml --list
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml --dry-run
```

`run_pipeline.py` 的行为：按顺序执行、每条命令日志写 `logs/pipeline/adtl-gpu-mvp/<job>.log`、成功后按 outputs/状态续跑（`--force` 重跑）；失败默认停（`--continue-on-error` 可改）；`--only` 选 job，`--from/--until` 取区间，`--max-jobs` 限制本次执行数。**建议按下面 gate 分段**，不要一条命令无脑跑完。

### Gate 0：环境/资产

`gpu_mvp.yaml` 的前四个 job（verify-env/verify-models/verify-datasets/pytest）等价于 §2 的校验；可以单独先跑：

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml --only verify-env,verify-models,verify-datasets,pytest
```

若 `verify_train_env.py --load-models` 显示 C 三档无法真加载，或 `verify_models`/`verify_datasets` 不通过：**停**，先修环境/数据；不要启动训练。

### Gate 1：E1 本域 12 节点专家池（固定 seed0）

```bash
# 先只做 E1（会先跑四个 verify；约 12×单节点训练，耗时/显存要实测）
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml --until E1-pool
```

- 产物：`checkpoints/e1/seed0/<node>/model.pt` + `meta.json`；`results/e1/seed0/<node>/train_eval_metrics.json`；`checkpoints/expert_pool/e1-seed0/manifest.json`；日志 `logs/e1/seed0/<node>.log` 与 `logs/pipeline/adtl-gpu-mvp/E1-pool.log`。
- E1 默认 scope：A/D/B-small **full**；B-medium/large、C **adapter**（`configs/train/e1_pool.yaml`）；`eval_limit=2048`（count 为 val-dev 全部 149）。这些是**起点**，不是已证实最优；E1 的 val-dev 指标和 E2 gate 用来调整。
- **2026-12-18 云端实际启动后新增（重要）**：E1 的 `color/shape/spatial` 改为 `train_mode=grouped`（按图像合并对象/有序对；一次 forward 覆盖整图全部标签）；`batch_size` 在这些节点是**图像数**（D-count 仍 sample，batch 为记录数）。这是同一 native-train 数据/标签、只改 batch 组织方式；日志出现 `n_img=... n_labels=...`。原因与实测见 [docs/13 §13](13_训练管线E1E2.md) 与 `AGENTS.md` 坑 21。旧的逐对 sample 模式会重复解码/重复 backbone，在 4090 上极慢。
- **E1 固定 seed0** 的理由：主随机性通过 support episode/probe/控制器等下游 seed 体现（docs/04 §9）；如需 E1 训练 seed 稳健性，E6 有 optional `Optional-E1-seed-robustness`（额外训练 seeds 1–4，不在默认预算内）。
- **不要继续如果**：C 真加载失败、E1 出现 NaN/大面积失败、显存/耗时超出 pilot 预算 → 记录失败、按 docs/04 stop rules 处理。

### Gate 2：E2 容量探针（A-large→A-small、D-large→D-small × head/adapter/full；seeds 0-2）

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml \
  --from E2-capacity-head-s0 --until E2-capacity-D-full-s2
```

- 产物：`results/e2/capacity/seed-{0,1,2}/{head,adapter,full}/metrics.json`（A）与 `results/e2/capacity/D-pair/seed-{0,1,2}/{head,adapter,full}/metrics.json`（D）；每个有 `before/after/delta`（val-dev 前 512 条/能力）与 `run_manifest.json`。
- 判据（docs/10 §3.4）：若 small 在 **head/adapter** 下无法从大教师吸收（before→after 无提升），而 full 可以 → **在正式 E3 前把 small 升档**（ResNet-34/ConvNeXt-Tiny 等），并更新 registry/docs；若所有 scope 都不行 → 先查 KD 实现/数据/教师，不要硬跑 E3。
- 这组探针在本地只跑过 1 步/极小样本（结果无意义）；**不要用本地 smoke 判断容量**。
- 观察完 gate 后继续：E2 K-shot 机制检查、E3 静态、E4：

### Gate 3：E3 静态拓扑 + E4 控制器与 baselines（seeds 0-2）

先 pilot 一个 E3 方法和一个 E4 PPO（测单次耗时/显存）：

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml --only E3-path-s0,E4-ppo-s0
```

pilot 通过后跑完整 E2-K4 + E3 + E4（会跳过已完成的 E3-path-s0/E4-ppo-s0）：

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml \
  --from E2-K4-s0 --until E4-ppo-s2
```

- E3 静态：`none/path/star/chain/cycle/random/complete` × seeds 0-2；S=4 medium reps（A/B/C/D-medium），B=4,T=4，K=4，support+probe KD，probe 256/state 128/kd 100/eval 512；`complete` 为 unbounded，不与同 B 直接比。产物 `results/e3/seed<S>/<method>/metrics.json`、`plan.json`、`expert_pool/manifest.json`。
- E4：8 个方法（random/greedy/search/bc/gnn-greedy/mlp-greedy/reinforce/ppo）× seeds 0-2；episodes 32、eval-episodes 4、hidden 32、probe 256/state 128/kd 100/final 64；**动作空间仅 n≤8，12 节点压力设置未支持**；`--direction` pending。产物 `results/e4/seed<S>/<algo>/metrics.json`、`plan.json`（由 `--export-plan` 导出）。
- **32 episodes / kd 100 是 main profile 的起点**，不是经过 GPU 校准的最优值；如 pilot 显示每 episode 过慢，须**所有 E4 方法同步**降低 episodes/KD 步数/probe（或采用更便宜的 E4 env）并在结果/论文中报告配置与成本差异；不要只降 RL。
- **RL 必要性决策点（docs/06 R-02）**：先看 E4 meta-test/analysis（`results/e6/analysis/e4` 尚未生成时手动跑 `analyze_results.py --results-dir results/e4 --baseline greedy --out-dir results/e6/analysis/e4`）。预注册 ours = PPO；若 PPO 在相同 rollout/episode 预算下没有稳定优于搜索/监督/贪心，**按 docs/06 R-02 退路改 claim/方法**，不要把 RL 作为必然结论。**但本 runbook 默认仍用 PPO 建 main 池**（预注册），改方法需要显式记录并重跑 downstream。
- E4 的 `exhaustive` 因真实 env 太贵，不在 core；E6 optional `E4-exhaustive-reduced-*` 为 reduced env，不能与 main 直接比。

### Gate 4：最终蒸馏与 E5 主结果（val-dev）

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml \
  --from Finalize-main-pools --until E5-none-pa-pb-s2
```

- `Finalize-main-pools`：`scripts/finalize_main_pool.py --seeds 0,1,2 --algo ppo`，用 E4 的 `results/e4/seed<S>/ppo/plan.json` 做 E3 `--plan-file` 最终蒸馏（same main profile），生成 `results/e3/seed<S>/final-ppo/` 与 `checkpoints/expert_pool/e5-main-seed<S>/manifest.json`（4 个 medium reps）。默认 ours=PPO；若 Gate 3 决定改用其他方法：把命令中的 `--algo ppo` 换成新方法并确保对应 `plan.json` 存在，**并清理/重跑所有下游 `main` 结果**（不要混用）；同时在 docs/记录中说明理由。
- E5 dumps：main 池 / E1 none 池 × 4 专家 × seeds 0,1,2，写 `results/e5/predictions/{main,none}/seed-<S>/<expert>/{image_predictions.jsonl,query_predictions.jsonl,manifest.json}`（预测来自真实 checkpoint，不读 GT 补洞）。
- E5 评估：P-A per-expert composite + P-B cluster（`--representatives` / `--cluster-map` = 4 个 medium reps；`--r-source oracle`；`--dump-per-question`），输出 `results/e5/{main,none}/seed-<S>/{metrics.json,failures.jsonl,per_question*.jsonl}`。
- 之后跑 count-source=set 消融、SLM val-dev、分析：

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml --from E5-main-countset-s0
```

  包括 `E5-main-countset-s{0,1,2}`、`SLM-parse-valdev`（Qwen2.5-1.5B，全量 val-dev，**较慢**）、`E5-main-slm-s{0,1,2}`、`Analyze-E3/E4/E5-PA/E5-PB`（输出 `results/e6/analysis/{e3,e4,e5-pa,e5-pb}/`）。如只想先看主结果，可在 `--until E5-none-pa-pb-s2` 停下，之后再跑这些。
- SLM R 只用于 E5 的 `--r-source slm`；程序仍用 QA oracle program（**SLM steps→program 编译器未实现**）。SPM 解析质量未验证（docs/08/docs/15）；缺 id/契约非法/无 R 会单列，不静默回退。
- `per_question.jsonl` / `per_question_pa.jsonl` 已供 E6 配对统计；真实 run 的 `run_label` 和 `--seed` 已写清，不要在 E6 中把不同方法合并。

### Gate 5：E6 消融（选择性，不是全跑）

E6 的 main matrix：`results/e6-smoke/ablation_manifest.json`（239 entries；main profile；seeds 0,1,2；core 230/optional 4/pending 5）。**不要直接 `--execute` 全跑**（预算大且含大量 ablations）；按 claim 选择性用 `--only`：

```bash
# 示例：只跑 E3 连通性/复用/B-T/蒸馏机制等（实际选择见 results/e6-smoke/ablation_manifest.json）
.venv-train/bin/python scripts/run_ablations.py --profile main --execute --no-final \
  --only E3-path-connectivity-none-s0 --only E3-path-reuse-forbid-s0 --only E3-path-B3-T4-s0 --only E3-path-B4-T2-s0
# 可选：E2 K 扫描、E4 PPO 消融等；用 --only 逐个指定
# optional reduced exhaustive / E1 seed robustness 需加 --include-optional
```

- 必须先 `--no-final` 跑开发阶段；final-only 条目（val-test dumps/eval/final analysis）只到最后阶段，见 Gate 6。
- 矩阵的 `E3/E4/E2` 命令带完整 main profile；`E4` 的 `--output-dir` 约定见 docs/18（实际输出 `<output-dir>/<algo>/`），manifest 已与代码对齐。`E4-exhaustive-reduced-*` 是 reduced env，不可与 main 直接比较。
- E6 分析：`analyze_results.py` 输出 summary.json/md/csv、paired_tests.csv、groups.csv；默认排除 smoke/oracle/final；final 另写 `summary-final.*`。**统计限制**：3 seeds 双侧 sign-flip 最小 p=0.25，5 seeds 0.0625；E3/E4 的逐 seed 检验在默认 seeds 下只作描述性/CI/效应量，主推断用 E5 per-question（数万题）或扩 seeds（docs/18 §2.4）。不要写“p<0.05”的假结论。
- `--direction` / 一对一放宽 / 异构性 / 检测器前端 / CoGenT OOD 仍 pending（E6 `pending-*`，无 command）；不要声称已做。

### Gate 6：val-test 最终评测（只跑一次；模型/方法确定后）

**前置**：Gate 4 的 main 池已确定（`checkpoints/expert_pool/e5-main-seed0/manifest.json`）；没有再用 val-test 调参；不再改方法/超参。最终评测配置 `configs/pipeline/gpu_final.yaml`（10 个 job，**不含开发阶段分析**）：

```bash
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_final.yaml --dry-run
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_final.yaml
```

- 产物：`results/e5/predictions-valtest/{main,none}/{expert}/`；`results/e5/final/{main,none}/metrics.json` + `per_question*.jsonl`；`results/e6/analysis/e5-final-{pa,pb}/`。
- 之后**不要**再改模型/主方法；若必须改，需按 docs/04 §9 标注为 dev 并重跑。没有 val-test 的 SLM R 最终结果；SLM R 目前只在 val-dev（Gate 4）。
- 与 E6 matrix 的 final 条目等价；**不要同时跑 `gpu_final.yaml` 和 E6 的 final-only 条目**，否则会重复/覆盖。若使用 E6 runner 的 final 条目，则把此处视为替代；选一种并记录。

## 4. 成本/时间记录与止损

- 每个阶段记录：GPU 型号/驱动、torch/CUDA、批量、单步耗时、峰值显存、wall-clock、成功/失败；E1/E2/E3/E4/E5 的 metrics 里已有 elapsed，但**GPU 小时要以云端实际计时为准**。
- Stop rules（docs/04 §11）：环境/资产不通过不训练；E1 出现 NaN/失败停；E2 capacity 全部 scope 无吸收先查再决定升档；E3 全拓扑无差异回查数据/接口；E4 RL 不胜搜索/监督/贪心 → 停 RL 追加，按 R-02 改 claim；S 超预算 1.5× 且无趋势 → 暂停重评。
- 不要在 GPU 上写代码/准备数据：这些已在本地完成；若上传缺失，先补数据/环境，不计入训练窗口。

## 5. 已知限制（不要写成已完成）

1. **没有 GPU/val-test/真实 C 结果**。所有本地结果都是 CPU smoke。
2. **C 三档真权重**需 `.venv-train` 的 transformers 5.16.1；本地只 mock。云上第一步必须验证；若失败，按 docs/12/07 记录并降级（不硬耗）。
3. **E4 RL 必要性**未决；本任务只提供可运行代码、判据和 smoke；不要把 toy/1-episode 结果写入论文。
4. **12 节点 RL 动作空间**未支持（E4 只支持 n≤8，4 medium reps 主设置）；E3 静态 12 节点也未作为主设置验证。
5. **方向/匹配放宽**（`--direction`/`--matching`）pending；**同构/异构泛化、感知前端（检测器）、CoGenT OOD** pending。
6. **SLM**：目前只做 R 条件化/消融与解析缓存；计划仍用 oracle program；SLM steps→program 编译器未实现；真实解析质量未验证（现有 2 条真实缓存均契约非法）。
7. **E1 scope 默认值**（A/D/B-small full；B-medium/large、C adapter）未通过 GPU 实测定论；E1 固定 seed0；E4 episodes 32/kd 100 是起点，需 pilot 校准；E6 统计 3 seeds 的功效限制见 docs/18。
8. **SLM val-test** 未实现；E5 final 只有 oracle R/program。
9. **数据**：derived boxes 是近似框（非 GT bbox）；size/material 是 oracle 上下文；答案已裁到四能力词表；计数比较题保留 QA、不进 native_count/K-shot。不要改数据口径（已锁定）。

## 6. 文件索引

- Runbook/配置：`configs/pipeline/gpu_mvp.yaml`、`gpu_final.yaml`；`scripts/run_pipeline.py`、`scripts/run_e1_pool.py`、`scripts/finalize_main_pool.py`、`scripts/make_expert_pool.py`。
- E1/E2：`src/adtl/**`、`scripts/train_experts.py`、`eval_zeroshot.py`、`train_adapt.py`、`configs/train/e1_pool.yaml`；docs/13。
- E3/E2 capacity：`src/adtl/topology/**`、`scripts/train_distill.py`、`scripts/capacity_probe.py`；docs/16。
- E4：`src/adtl/control/**`、`scripts/train_controller.py`；docs/17。
- E5：`src/adtl/e5/**`、`scripts/eval_composite.py`、`scripts/dump_e5_predictions.py`、`scripts/parse_tasks.py`；docs/14、15。
- E6：`src/adtl/analysis/**`、`scripts/analyze_results.py`、`scripts/run_ablations.py`、`results/e6-smoke/ablation_manifest.json`；docs/18。
- 本地 smoke/联调：`results/e3-smoke/lead-e4-plan-chain/`、`results/e5-smoke/lead-chain/pa_pb/`、`logs/lead-*.log`、`results/finalize-main/summary.json`；测试 `tests/`。
