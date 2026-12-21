# 12 云 GPU 选型与训练环境建议（基于 2026-12-17 确认的新方案）

> 状态：**2026-12-18 定稿（代码/数据已在本地就绪并完成 CPU 冒烟；云上 GPU 尚未实测）**。本地仍无 GPU；以下显存/时长为基于模型与数据规模的**估算**，不是实测结果。实测校准必须等云端 E1/E3/E4 pilot；预算按 docs/19 分阶段批。
> 相关：[docs/10](10_模型复用统一接口与数据方案.md)（新 12 节点/接口/容量）、[docs/11](11_数据集准备与确认.md)（数据确认）、[docs/19](19_GPU全流程Runbook.md)（**当前权威上云 runbook**）、[docs/07](07_云算力交接清单.md)（旧版交接清单，部分内容被本文更新）。
> **2026-12-18 就绪状态**：CLEVR 数据已本地备齐并 verify 77/77、用户确认锁定；E1/E2（train_experts/eval_zeroshot/train_adapt）、E2 容量探针（capacity_probe）、E3（train_distill）、E4（train_controller）、E5 程序执行器 + 真实 checkpoint provider/P-A/P-B/SLM-R 入口、SLM 解析缓存、E6 统计/消融（analyze_results/run_ablations）均已实现并本地 CPU 冒烟；`pytest -q` **157 passed**（本机）。**没有 GPU 结果**；C 真权重/GPU/完整训练/E4 RL 效果/最终 val-test 尚未运行。租卡后按 docs/19 的 verify → E1 → E2 gate → E3/E4 → E5 主结果 →（E6 消融）→ val-test final 顺序执行。

## 1. 规模事实（2026-12-17 晚）

- 新 12 节点视觉主干：small 11.69M / medium 23.57–30.48M / large 85.66–86.57M；**合计 513.53M**；最大单节点 **86.57M**。四头 bank 在接口实现后补精确值（预计每个专家为个位数 M 量级，不改变卡型结论）。
- 旧 12 个参考权重仍然保留（≈7.15GB，作为外部基线/初始化），2 个 SLM（≈4.10GB），BERT（≈0.44GB），ResNet-18 初始化（≈0.045GB）。**旧 D 大模型（count-anything 0.85B 参数 / 3.57GB 权重）不是节点**，只在需要外部强基线时使用。
- 数据（已确认部分以 docs/11 为准）：
  - CLEVR 官方 zip 19.02GB；解压后 **只保留 train+val 图像约 16.08GB**（train 13.24GB、val 2.84GB；test 2.84GB 不提取）；
  - CLEVR 标注（questions/scenes）约 1.09GB（已解压于 `datasets/clevr_no_images/`；zip 完整包中也包含）；
  - 派生数据（切分/QA/native 标签/派生框/预览/K-shot/manifest）当前 **34 文件 / 2,952,956,987 B ≈ 2.95GB**；
  - 0-ma 形状数据 0.025GB。
- 本地数据准备结束后的关键体积：约 19GB（zip，若保留）+ 16GB（train/val 图像）+ 3GB 派生 + 1.1GB 标注 + 12GB 旧模型/初始化/SLM+BERT ≈ **51GB**。云上可只传 zip+派生+标注（约 23GB）再解压；还需环境与训练产物。**数据已 verify 77/77，用户已于 2026-12-18 确认并锁定**。

## 2. 显卡建议

| 档位 | 建议卡型 | 适合 | 限制/说明 |
| --- | --- | --- | --- |
| 起步（省钱） | **1×24GB**：RTX 4090 / 4090D / A10 / L4 | E0–E2；A/B/D 全参微调；C 用 224 或 448 + 梯度检查点；SLM 用 QLoRA | SLM 1.5B **全参** SFT、C 大分辨率全参微调、同时加载多个大教师时可能吃紧；需要控 batch/检查点。 |
| **推荐（默认）** | **1×40–48GB**：A100 40GB / L40S 48GB / A6000 48GB | 完整 E0–E6；C 448 全参；SLM 1.5B 全参或 LoRA；教师+学生同卡 | 显存余量大、OOM 少，适合把 12 个节点/多 baseline 快速跑完；本方案首轮首选。 |
| 扩展（E1 后再加） | 2×24GB 或 2×48GB | 并行 seeds/拓扑/baseline | **不要一开始就租多卡**；小模型 DDP 收益有限，优先进程级并行不同实验/种子。 |

**建议**：若预算允许，首轮选 **1×48GB（L40S/A6000）或 1×40GB（A100 40GB）**；若只能 24GB，选 RTX 4090/4090D，并接受 SLM 用 QLoRA、C 降低 batch/加检查点。不要把旧 D 的 850M 模型当成必须常驻的训练节点；它只是 optional 外部基线。

其他规格：

- **磁盘：≥200GB，建议 250GB**。模型约 12GB + 环境 ~10GB + CLEVR 数据 ~29GB（zip+images+派生+标注；可删 zip 后约 19GB）+ checkpoints/results 预留 50–100GB + 余量。
- **内存：≥32GB，建议 64GB**；数据解析（ijson/JSON）与图像解压同时进行时 16GB 本地机已显紧张，云上训练建议 64GB。
- **CPU：≥8 核，建议 16 核**；**Python 3.12**。
- **CUDA/驱动**：若用 torch 2.13.0+cu129，先确认驱动版本（cu129 参考 ≥575，具体以 `nvidia-smi` 为准）；驱动较旧则改用 cu126 可用组合。不要先选卡后才发现驱动不匹配。
- **网络/传输**：本地已备数据；云上优先一次性传 zip（19GB）+ 派生数据（约 3GB），在云上解压；若上传慢，可在实例上重新跑 `scripts/fetch_clevr.py`（仅建议在 GPU 租用前/并行进行，避免占训练窗口）。不要反复下载全部数据。

## 3. 训练环境（已准备，云上待验证）

env-setup task-7（2026-12-17 晚）已落地；证据见 [env/REPORT.md](../env/REPORT.md) §11、[env/README.md](../env/README.md)：

- **新训练主环境 `.venv-train`**（`bash env/setup_cloud.sh --target train`）：`env/requirements-cloud-train.txt`，**112 pins**；torch 2.13.0+cu129 / torchvision 0.28.0+cu129 / **transformers 5.16.1** / numpy 2.5.1 / timm 1.0.32 / peft 0.22.0 / trl 1.20.0 / accelerate 1.16.0 / torch-geometric 2.8.1 / gymnasium 1.4.0 / SB3 2.9.2 / tensorboard / matplotlib / scikit-learn / bitsandbytes 0.51.0，以及 **`ijson==3.6.0`（仅 `verify_datasets.py` 数据校验用）**。**不含** relsgg、CountGD++、libreyolo、count-anything、opencv、onnx。
- **旧两套保留**：`.venv-cloud`（transformers 4.49；旧资产/CountGD++/旧 D 基线）与 `.venv-cloud-relsgg`（transformers 5.14.1；旧 C 全模型/relsgg 代码）。`--target all` 现在建三套；**默认 target 仍为 main**（兼容旧文档），新训练请显式 `--target train`。
- **C 忠实加载方案**：C 旧 ViT checkpoint 的 `backbone_config` 记录 transformers 5.16.1；5.16.1 的 DINOv3ViT 默认 query_bias=True/key_bias=False/value_bias=True/proj_bias=True，与 checkpoint 的 q/v/o bias、无 k bias 逐项一致。按 `backbone_config → AutoConfig → DINOv3ViTModel/DINOv3ConvNextModel → 仅取 backbone.model.*` 加载（missing/unexpected 预期 0/0）；丢弃 relsgg 的 `layer_weights/stage_proj/stage_norm`；**不用 timm DINOv3 映射，不装 relsgg 代码**。ConvNeXt 旧 config（4.56.0.dev0）需云上确认。
- **上云第一步**（未执行）：
  ```bash
  bash env/setup_cloud.sh --target train 2>&1 | tee logs/env-train-cloud-install.log
  .venv-train/bin/python scripts/env/verify_train_env.py --load-models 2>&1 | tee logs/env-train-cloud-probe.log
  # 可选: --load-slm
  ```
  探针检查：import/版本、timm ResNet-18/50、HF ViT-B/ResNet-50、**C 三档 DINOv3 backbone 加载/前向**、Qwen tokenizer（`--load-slm` 加载 0.5B 生成 8 tokens）。
- **明确未验证**：真实 Linux/GPU 安装、transformers 5.16.1 + torch 2.13.0 运行期、A/B/D 在 5.16.1 下加载、C 三档 AutoConfig/加载/前向、Qwen 加载/生成、peft/trl LoRA/SFT、GPU 训练/显存/吞吐。训练/评测脚本（E1–E6）已在本地 CPU 冒烟（docs/13–18），但**未在云端 GPU 运行**。E1 前必须过探针与 `verify_models.py`/数据校验；`verify_datasets.py` 需要 `.venv-train` 安装 `ijson==3.6.0`（已补入 requirements-cloud-train）。
- **驱动**：train/relsgg 仅 torch 2.13 profile（cu129/cu126/cu130/cpu）；cu124/cu121 仅 `--target main`。新训练环境请勿用 cu124 退路。

## 4. 推荐启动顺序

> 当前权威操作手册是 [docs/19](19_GPU全流程Runbook.md)（含命令/阶段/门禁/预算/已知限制）；本节只列顺序。

1. 数据集已由用户确认并锁定（2026-12-18；见 docs/11 §11、`manifests/datasets/user_confirmation.json`）。
2. 租卡前**代码已就绪**：E1–E6 脚本 + 真实 E5 provider/P-A/P-B + SLM R 接入 + 本地 CPU 冒烟（`pytest -q` 157 passed；全链路 E4 plan→E3 plan-file→E5 smoke 已跑通）；**没有 GPU 实测**。
3. 按预算选卡（建议 1×48GB；24GB 为省钱备选）与实例；磁盘 200GB+、RAM 64GB、8–16 核。
4. 上传/解压数据与模型资产；建 `.venv-train` 并按 docs/19 §2 验证；跑 `verify_models.py`、`verify_datasets.py`（需 ijson）、`verify_train_env.py --load-models` 与 pytest。
5. 按 docs/19 分阶段：**E1 本域专家池** → **E2 容量 gate（A-large→A-small、D-large→D-small × head/adapter/full）** → **E3 静态 baseline** → **E4 控制器与 baselines**（先看 RL 必要性判据）→ **Finalize main 池** → **E5 主结果（val-dev）** → E6 选择性消融 → **val-test 最终评测（只在模型/方法确定后）**。每阶段按 docs/04/19 的 stop rules 决定是否续费/扩容。
6. 每个阶段记录实测显存、wall-clock、GPU 小时、峰值显存与失败；用 E1/E2/E3/E4 pilot 实测校准预算。

## 5. 需要用户确认/提供的信息

- 云厂商/实例类型/预算与租期（按量或包月），以及是否可提供 48GB 卡；如果只有 24GB，是否接受 SLM QLoRA + C 降 batch/检查点；
- 是否有 200GB+ 磁盘、64GB 内存与可用的 CUDA 驱动版本；
- 数据/环境上传通道（SSH/对象存储/其他）；
- 是否要求首轮同时跑旧 D（CountGD++/count-anything）外部基线（会增加显存/时间；可后置）；
- 是否接受“新训练环境（transformers 5.x）”方案；若不接受，需要预留 C 双环境/离线缓存方案的工程量。

---

## 6. 2026-12-18 定稿：卡型、公开价格与分期预算

> **价格来源与日期**：以下是 2026-12-18 抓取的公开监测最低标价（[GPU 算力雷达 12-18 快报](https://rentgpu.link/posts/daily-2026-12-18)，页面更新 2026-12-18 16:30；[每周榜单](https://rentgpu.link/weekly)）。这些是**各平台最低标价/竞价或活动价**，可能含海外平台、需外币支付或库存不稳定；**以实际下单页为准**，本文件不构成报价。机器尚未租用，也没有 GPU 实测；下面的卡型判断基于模型规模（12 节点 backbone 合计 513.53M、单个最大 86.57M；四头 bank 另计）、数据量和 runbook 的显存需求。

### 6.1 公开低价快照（2026-12-18，¥/小时）

| 卡型 | 显存 | 监测最低价 | 平台（快报所列） | 对本项目的判断 |
| --- | ---: | ---: | --- | --- |
| RTX 4090D | 24GB | ¥1.14 | 算家云 | 最便宜的可用备选；C 大分辨率/全参、多教师同卡需降 batch/检查点 |
| RTX 4090 | 24GB | ¥0.87 | Vast.ai（美国） | 同上；海外平台、需外币/网络条件 |
| **A6000** | **48GB** | **¥2.20** | 恒源云 | **性价比首选**（国内平台）；需确认实例驱动满足 cu129/实际 torch 要求 |
| A40 | 48GB | ¥2.52 | RunPod（美国） | 48GB 备选；海外 |
| **A100 40GB** | 40GB | **¥3.45** | AutoDL | 显存/驱动生态稳，40GB 略小于 48GB 但足够本方案；可作次选 |
| L40 48GB | 48GB | ¥4.50 | 共绩算力 | 48GB 国内备选 |
| **L40S 48GB** | **48GB** | **¥4.68** | Cloudrift（美国）/ 国内见当日报价 | 性能/新架构首选（若预算允许）；国内平台可能略贵 |
| A100 80GB | 80GB | ¥6.41 | Jarvislabs（印度） | 过度配置，非必需 |

**建议**：首轮优先 **1×48GB（A6000 48GB 或 L40S 48GB）**；A100 40GB 可作为同价位性能/驱动更稳的替代；若只能 24GB，选 4090D/4090 并接受 SLM QLoRA、C 降 batch/梯检、E4 rollout 降并发。**不要一开始租多卡**；先用单卡 pilot 校准。下单前在实例上跑 `nvidia-smi` 并确认驱动支持所选 CUDA profile（默认 cu129；老驱动退 cu126/cu130，见 §3）。磁盘 ≥200GB、RAM ≥64GB、CPU ≥8 核（见 §2）。

### 6.2 分期预算（估算，必须由 pilot 校准）

| 阶段 | 内容 | 估算 GPU-h | 说明 |
| --- | --- | ---: | --- |
| Pilot（首批） | 环境/资产校验 + E1 12 节点池（seed0） + E2 容量 gate（A/D × 3 scopes × seeds 0-2） + 1 个 E3 静态 + 1 个 E4 PPO 小跑 | **约 10–30**（粗估） | 先拿到 E1/E2/E3/E4 的单步耗时、峰值显存、C 真加载结果；按 docs/19 的 gate 决定是否继续 |
| MVP main（3 seeds） | E3 静态 7 方法、E4 8 方法、E5 P/A/P-B main+none、SLM val-dev R、分析 | **约 40–120**（粗估；docs/04 MVP 总量 70–200 含 E0-E2） | E4 epochs/episodes 与 KD 步数必须按 pilot 调整；先跑 seed0 再扩 1/2 |
| E6 消融 + final | 关键 E3/E4 消融、K 扫描、B/T/connectivity/reuse、val-test final | **约 50–150**（粗估；docs/04 完整 E0–E6 150–400） | 只做支撑/推翻 claim 的消融；`direction`/`matching` 仍未实现 |
| **合计（按量）** | | **MVP 约 70–200；完整约 150–400** | 与 docs/04 §10 一致；**在 E1/E3/E4 pilot 校准前不要承诺总额** |

- 成本粗略换算（仅按上表最低价，不含存储/网络/失败重跑）：A6000 48GB ¥2.20/h 时，70–200 GPU-h ≈ **¥154–440**；L40S 48GB ¥4.68/h 时 ≈ **¥328–936**；完整 150–400 GPU-h 在 A6000 下 ≈ **¥330–880**。价格以下单页为准。
- 首轮建议授权 **20–30 GPU-h**（约 ¥44–140 按 A6000/L40S 量级）用于 pilot + gate；看到实测后再批 main。若 pilot 显示 E4 慢于预期，按 docs/04 的 stop rule 减 episodes/KD steps/种子数，或改用更便宜的 E4 环境（需在结果中如实报告成本与配置差异）。
- **seed 口径**：E1 固定 seed0（12 节点训练一次）；E3/E4/E5 下游 seeds 0,1,2（MVP），需要更强统计时扩到 5/6。E6 已注明：3 个 seed 的双侧 sign-flip 最小 p=0.25、5 个 seed 最小 p=0.0625；E3/E4 的 per-seed 检验默认只能作描述性/CI，主推断以 E5 per-question（数万题）为准或增加 seeds。不要在论文里把 3 seeds 的 p 值写成显著。
