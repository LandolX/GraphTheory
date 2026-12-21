> **2026-12-21 当前状态（先读这条）**：主线已切换为**四能力存在性**（color / shape / spatial / existence），12 个节点 = 4 能力 × 3 规模。当前入口是 [docs/50](docs/50_存在性路线_2026-12-21.md) 与 [docs/51](docs/51_存在性模型探索_2026-12-21.md)。**已完成**：`val:4563` 的 SLM→GNN→真实执行全链路答出 `purple`（SLM raw 输出需修复；color-root GNN 为额外 pilot；结果见 [results/peer-tree-execution/val4563-gnn.json](results/peer-tree-execution/val4563-gnn.json)）；存在性 val-dev 的 E5 hybrid / D-v2 测量：R2 96.6%、R3 90.2%、R4 67.8%，all4 仍是瓶颈；未读 val-test。**本 README 下面 2026-12-17 至 2026-12-20 的 E1–E6、数值计数与 v1 章节是历史记录**；当前系统与证据以 docs/50 和 AGENTS/PROGRESS 顶部为准。
>
> 本仓库只收录代码、文档、配置、测试与**精选结果/日志**；**数据集、模型权重、checkpoint、temp_work、third_party 不随仓库分发**。完整数据/权重需按 `manifests/` 校验并在本地或 GPU 环境重建。

# ADTL — 边预算与连通性约束下小样本专家集群自适应蒸馏拓扑学习

> Adaptive Distillation Topology Learning for Few-Shot Expert Clusters under Edge-Budget and Connectivity Constraints

本项目把《Graphs and Applications》课程汇报中的研究构想落成一个可复现的研究工程：**4 个任务域 × 3 个规模档 = 12 个研究节点**，外加以 **Qwen2.5-Instruct SLM** 做任务语义提取、以 **GNN + RL 控制器** 在边预算与连通性约束下选择蒸馏拓扑。最终目标为 NeurIPS / ICLR 级投稿；**数据集已于 2026-12-18 确认并锁定**。**2026-12-19 用户确认新主线目标**：一次任务只需一个目标专家掌握全部所需能力并解题；教学为**单向汇聚**；控制器同时选择每组参与者、目标解题者和连接方式；模型见 [docs/22](docs/22_单向汇聚系统建模与GNN图表示.md)，精简系统总览见 [docs/23](docs/23_系统总览_节点边模型与流程.md)，v1 冻结与首轮本地结构测试见 [docs/24](docs/24_v1路线冻结与首轮结构化测试.md)，图论基线（带权汇聚树/时间调度/有向匹配解码）与真实 KD 适配层的本地验证见 [docs/25](docs/25_v1图论基线与真实KD接口_本地验证.md)。旧 G4（全员 all4）、双向互教、固定 4 代表仅作历史设定。E1–E6 代码与本地 CPU 冒烟/单测已就绪；**2026-12-18/19 已在云端 RTX 4090 完成 Gate 0、E1 12/12、E2（invalid/inconclusive）、E2-K4 与 E3 21/21**（E3 为旧双向/全代表设定下的描述性结果；E4 pilot 停止、无 metrics；旧双向/全代表流程的 E5/Finalize/val-test 未跑；C 真权重已在云 `.venv-train` 验证）；**2026-12-19 稍后用户重新开机并授权 v1 真实 KD gate：30 个完成 run（7 success；强 KD 14 个 run 中 7 个成功；D01/A06 各 3 个 seed 均失败，成功仍只在 target D）；多 seed 批已完成；E5 target-alone baseline 与 D04 val-dev s0 首轮开发结果已完成（head 主协议 20.40%→37.25%，但 all4 37.19%→37.19% 不变；set 诊断另报）；clean D04 meta E5 已完成（37.25%，与 valdev s0 target 权重完全相同）；count-transfer A06 S300 失败（count 仍 .281），B04 S300 也失败（count .406 但 color .094），A06 S300 adapter 探针无效（无 adapter 参数），full OOM 未执行 count，full-b4 无 count transfer 且无效；真实 KD 证据与两阶段研究路线见 [docs/26](docs/26_v1真实KD验证与两阶段论文路线_2026-12-19.md)。**2026-12-19 21:45 更新：adapter no-op 根因（transformers 5.16 ViT 的 `model.layers` 未被 site 发现）已修复并云端 CPU 验证；full-b4 缺 count transfer 根因是 full-scope KD 抹掉 D 的 native count；理论证明/文献核查已完成（[docs/27](docs/27_结构命题证明_2026-12-19.md)、[docs/28](docs/28_汇聚轮数文献核查_2026-12-19.md)），T* 与 B=r-1 为经典广播对偶/树下界、非新定理；尚无 GPU adapter 复测。** 当前仍无 GNN、无 val-test；E5 首轮（含 clean D04 meta）已完成但非 val-test 最终结果，全流程未跑通**；现有 E3/E4 结果不能直接作为新模型证据。理论复盘见 [docs/21](docs/21_理论可行性与claim复盘.md)，云端证据见 [docs/20](docs/20_云端GPU实测报告_2026-12-18.md)，上云操作见 **[docs/19_GPU全流程Runbook.md](docs/19_GPU全流程Runbook.md)**；本地 pytest 与全链路 smoke 见 §6。

> **2026-12-17 晚，用户已确认新的模型与数据方案**：B/C 复用已有模型、A/D 自训、12 节点统一四头接口、参数按蒸馏容量重排、数据在租卡前备好。权威说明见 [docs/10_模型复用统一接口与数据方案.md](docs/10_模型复用统一接口与数据方案.md)；数据集准备与确认见 [docs/11_数据集准备与确认.md](docs/11_数据集准备与确认.md)（交付后请用户确认）。原始课程材料见 [source/课程汇报原文.md](source/课程汇报原文.md)、[source/相关说明.docx](source/相关说明.docx)、[source/Figure.pptx](source/Figure.pptx)；原始文件仍在 [../课程汇报/](../课程汇报/)，未改动。

## 1. 课程汇报讲了什么（速览）

- **问题**：大样本训练成本高、可解释性低；小样本模型泛化差。能否让分别只具备颜色 / 形状 / 空间关系 / 计数能力的小模型集群，通过蒸馏互补，求解综合任务？
- **智能体集群**：4 个任务域（Group A 颜色识别、B 形状识别、C 空间位置关系、D 计数/存在性），每域 3 档规模；节点间连边表示**可交流 / 可蒸馏**。
- **约束**：边数上限（边 = 学习成本）；最终参与节点需**连通**；蒸馏是一对一的，且有先后时序，因此每一轮每个节点至多参与一条蒸馏边（迭代式匹配）。
- **方法构想**：SLM 做任务拆解/语义提取 → GNN 拓扑控制器决策蒸馏通路 → 通过（深度）强化学习动态调整连接拓扑 → 集群以尽量少的边成本获得对新型任务的最优求解能力，并实现高效 scaling。
- **最终目标**：让多个小样本专家集群能解答综合性问题；在具身智能空间理解层面有实际意义。

原始材料中未指定的实现细节（如 SLM 具体选型、连通性约束算每轮还是累计、综合任务评测接口等）在 [docs/02_问题形式化与假设.md](docs/02_问题形式化与假设.md) 中列为假设，本工程有明确默认；2026-12-17 晚确认的模型/接口/数据口径以 docs/10 为准。

## 2. 新 12 个研究节点（已确认）

| 域 | small | medium | large | 来源 |
| --- | --- | --- | --- | --- |
| A 颜色识别 | ResNet-18 **11.69M** | ResNet-50 **25.56M** | ViT-B/16 **86.57M** | ImageNet 初始化，自训颜色头 |
| B 形状识别 | ResNet-18 **11.69M** | 0-ma ResNet-50 **23.57M** | 0-ma ViT-B **85.80M** | 中/大复用 0-ma；small 替换原 3.32M mit-b0 自训 |
| C 空间关系 | relsgg ViT-S/16+ backbone **28.69M** | relsgg ConvNeXt-T backbone **30.48M** | relsgg ViT-B backbone **85.66M** | 复用视觉 backbone；small/medium 按实测参数量对调；不用 19k 开放词表头 |
| D 计数/存在性 | ResNet-18 **11.69M** | ResNet-50 **25.56M** | ViT-B/16 **86.57M** | ImageNet 初始化，自训 count/exist |

- 主干参数为实测；统一四头 bank 的额外参数在接口实现后补精确总数。新节点主干合计约 **0.51B**；旧 12 个参考权重约 1.57B。
- **旧 12 个已下载/校验的模型保留为参考资产**（registry 中 `reference_agents`，ID `ref-*`）：用作初始化、外部基线或消融；不作为新集群节点，也不删除。旧 D 的 FOMO（0.018M）/ CountGD++（233.86M）/ count-anything（849.80M）不再作节点，保留为外部强基线/教师候选。
- **新下载只有 ResNet-18 初始化**：`timm/resnet18.a1_in1k`（ModelScope，5 文件，46,848,172 B），已下载校验；A-small/B-small/D-small 共用该初始化。
- **旧 D 不删、但节点替换**；B/C 的主干复用、新头按 CLEVR 标签空间训练；C 仅复用视觉 backbone，主训练栈不再引入 relsgg 的 AGPL 代码（权重仍受 DINOv3 license 约束）。
- 当前 registry 结构：`agents`（新 12 节点）、`initializers`（ResNet-18）、`reference_agents`（旧 12）、`slm`、`deps`、`datasets`（可拉取的 HF 数据集）、`data_assets`（本地已备的 CLEVR 官方/派生数据）。详见 [configs/model_registry.yaml](configs/model_registry.yaml)、[docs/10](docs/10_模型复用统一接口与数据方案.md)。
- **别名约定**（沿用 PPT 12 个人名，按组内容量对应；原文未指定映射）：A: Ben/Tom/Alice；B: Joe/Amy/Jack；C: Kevin/Leo/Mike；D: Frank/Emily/Sam。C 的 small/medium 权重按实测对调，旧 ref 条目保留原名。
- **是否存在“完全匹配”的 12 个模型？** 调研见 [docs/09_任务匹配模型调研.md](docs/09_任务匹配模型调研.md)：严格意义上的 4×3 同标签空间/任务专用/许可清晰权重不存在；因此按用户确认的路线复用 B/C、自训 A/D。颜色/计数的窄域候选暂不替换；后续若有更好的权重，可在同一接口下替换初始化。

### 2.1 统一接口（简介）

所有专家暴露同一输入输出协议（参数独立、不共享）：

- 输入：图像 + 物体框 + 结构化查询（能力/物体/框对/谓词）。
- 输出：颜色 `[N,8]`、形状 `[N,3]`、空间 `[N,N,4]`（4 个独立二值谓词，sigmoid；每个有序对恰 2 个正例）、计数 `[11]`（0–10）、存在性 `[2]`、256-d embedding。
- 四头同构；初始只有本域头有效，其他头通过蒸馏/跨能力学习获得；教师只教自己已具备的能力。
- 蒸馏主通道为输出分布 KD（跨架构不需要特征同维）；特征 KD 用 256-d 投影作可选增强。

## 3. SLM 与依赖

- **SLM**（任务语义提取）：主用 `Qwen/Qwen2.5-1.5B-Instruct`，轻量/消融 `Qwen/Qwen2.5-0.5B-Instruct`（原始材料未指定具体 SLM；可在 registry 中替换）。任务解析 v0 契约见 [configs/slm_task_extraction_prompt.md](configs/slm_task_extraction_prompt.md)，冒烟脚本 [scripts/slm_parse_demo.py](scripts/slm_parse_demo.py)，实测记录见 [docs/08_SLM任务解析冒烟记录.md](docs/08_SLM任务解析冒烟记录.md)。
  - **实测提醒**：Qwen2.5-0.5B + few-shot 在两条未见任务上能输出合法 JSON，但出现**漏报能力、计划与能力集合不一致**等语义错误；它还不能直接当可靠的 $R(t)$ 解析器，E1 必须用程序 oracle 对照并做规则/1.5B/LoRA 对比。
- **依赖权重**：`bert-base-uncased`（CountGD++ 参考基线文本编码器，离线预置）；新 12 节点训练不依赖它，保留用于外部基线复现。
- **数据**：CLEVR v1.0 为主基准（官方 test 无答案，不使用）；0-ma 仅作 B 原生诊断。A/D 自训使用 CLEVR train 的 native-train，CLEVR 图像/标注在本地准备（见 §6）；不再为 A/D 另找颜色/计数外部源域数据集。外部效度数据（CountBench/FSC-147/VG/PSG）许可未清或非首轮必需，暂不下载。数据准备细节与确认见 [docs/11](docs/11_数据集准备与确认.md)。

## 4. 目录结构

```
ADTL/
├── README.md                  # 本文件：总入口
├── AGENTS.md                  # 项目级协作约定/事实/坑（后续会话自动读）
├── SPEC.md                    # 目标、范围、验收标准
├── PROGRESS.md                # 进度与决策日志
├── source/                    # 原始汇报材料副本 + 结构化转写
├── docs/                      # 01–09 旧研究文档；10 方案；11 数据确认；12 云 GPU；13 E1/E2；14 E5；15 SLM；16 E3；17 E4；18 E6；19 GPU runbook；20 云端实测；21 理论可行性复盘；22 单向汇聚建模；23 系统总览（节点/边模型与流程）；24 v1 冻结与首轮本地测试；25 v1 图论基线与真实 KD 接口（本地）；26 v1 真实 KD 验证与两阶段论文路线
├── configs/model_registry.yaml# 新 12 节点 + 初始化器 + 旧 12 参考资产 + SLM/BERT/数据
├── configs/pipeline/          # gpu_mvp.yaml（MVP main）/ gpu_final.yaml（val-test 最终）
├── configs/train/             # nodes.yaml、e1_pool.yaml、E3/E4 smoke 配置
├── configs/slm_task_extraction_prompt.md # SLM 任务解析 v0 输出契约与提示词
├── manifests/                 # repo tree 缓存、下载 manifest、校验报告
├── models/
│   ├── agents/{A-color,B-shape,C-spatial,D-count}/{small,medium,large}/  # 旧 12 参考权重
│   ├── initializers/timm-resnet18.a1_in1k/   # 新 small 档共享初始化
│   ├── slm/{Qwen2.5-1.5B-Instruct,Qwen2.5-0.5B-Instruct}/
│   └── deps/bert-base-uncased/
├── third_party/               # relsgg、count-anything 等推理代码（记录 commit）
├── scripts/                   # 下载/校验/环境/数据准备 + E1–E6 训练/评测/统计 + GPU 编排（run_pipeline/run_e1_pool/finalize_main_pool）
├── src/adtl/                  # E1/E2 训练核心（CapabilityExpert/数据/指标/KD）；topology(E3)/control(E4)/e5(E5)/analysis(E6) 子包
├── tests/                     # 全量本地单测（E1–E6 + 池/编排；实际结果见 §6/日志；另有 gated 真实数据审计）
├── env/                       # 本地/云环境规格与报告（main/relsgg/train 三套云环境）
├── datasets/                  # CLEVR v1.0、0-ma、派生 split/标签/预览
├── results/ checkpoints/      # 实验产物（GPU 阶段）
└── logs/                      # 下载/安装/验证/数据日志
```

## 5. 快速开始

```bash
cd ADTL
# 查看资产与新 12 节点
python3 scripts/fetch_models.py --list
# 校验模型资产：旧 12 ref + ResNet-18 + SLM + BERT；并检查新 12 节点初始化源
python3 scripts/verify_models.py
# 数据已在本地备好；校验/重建命令见 docs/11
python3 scripts/verify_datasets.py
# 本地环境（CPU 冒烟 + 全量单测）
source scripts/env/env.sh && source .venv/bin/activate
.venv/bin/python -m pytest -q
python scripts/env/smoke_test.py --generate
python scripts/env/smoke_test.py --countgd
# 租卡后：按 docs/19 分阶段跑 configs/pipeline/gpu_mvp.yaml（先 dry-run，再 --until/--from）
.venv-train/bin/python scripts/run_pipeline.py --config configs/pipeline/gpu_mvp.yaml --dry-run
```

当前模型库校验输出（2026-12-17 晚）：

```
reference_agents_total=12, reference_agents_complete=12,
initializers_total=1, initializers_complete=1,
cluster_nodes_total=12, cluster_nodes_init_ready=12,
slm_complete=2, deps_complete=1,
all_assets_complete=true, all_complete=true
```

> 该输出中的 `cluster_nodes_init_ready=12` 只表示**初始化来源就绪**；新节点的最终自训/适配权重在 GPU 阶段产出，不能当成“12 个新模型已训练完成”。

下载脚本说明：`scripts/fetch_models.py` 从 ModelScope 或 hf-mirror 按 registry 下载，固定 revision，4 线程 32MB 分块可续传，逐文件校验 sha256；`scripts/fetch_clevr.py` 下载官方 CLEVR/CLEVR-CoGenT（4 路可续传，记录 sha256）。本机 HF 直连不通，**请勿**改成 `huggingface.co`。

### 5.1 环境（本地/云，2026-12-17 晚）

- **本地 `.venv`**：88 pins（torch 2.2.2 / tf 4.49.0 / timm 1.0.25 / numpy 1.26.4；含数据准备用的 `ijson==3.6.0`）；旧 A3/B3/CountGD++ 前向、Qwen 1.5B/0.5B 加载+生成、研究栈冒烟通过（见 [env/REPORT.md](env/REPORT.md)）。本地仍无法加载 C 三档、D 小、D 大；这些旧资产的云上加载未实测。
- **云上三套 venv（互不混用）**：
  - `.venv-train`（**新 12 节点训练主环境**，**112 pins**）：torch 2.13.0+cu129 / torchvision 0.28.0+cu129 / **transformers 5.16.1** / numpy 2.5.1 / timm 1.0.32 / peft 0.22.0 / trl 1.20.0 / torch-geometric 2.8.1 / SB3 2.9.2 等；含 `ijson==3.6.0`（**仅 `verify_datasets.py` 数据校验用**）；不装 relsgg/CountGD++/libreyolo/opencv/onnx。C 的视觉 backbone 用 transformers 5.16.1 的 DINOv3ViT/ConvNext 忠实加载（保留 q/v bias；按计划 missing/unexpected 应为 0/0）。
  - `.venv-cloud`（旧资产/旧 D 基线）：transformers 4.49.0 / numpy 1.26.4；覆盖旧 A/B/SLM、CountGD++、libreyolo、count-anything。仍是默认 target（兼容旧文档）。
  - `.venv-cloud-relsgg`（旧 C 全模型/relsgg 代码）：transformers 5.14.1；仅旧资产/外部基线。
  - 安装：**新训练请显式用 `bash env/setup_cloud.sh --target train`**（或 `--target all` 三环境一起）；默认 target 仍为 main。仅做过 dry-run/依赖解析/静态核对，**没有 GPU 实测**。上云后先跑 `.venv-train/bin/python scripts/env/verify_train_env.py --load-models`（详见 [env/README.md](env/README.md) §新训练环境）。
- 版本细节、驱动建议、未验证项与上云第一步见 [env/REPORT.md](env/REPORT.md) §11、[env/README.md](env/README.md)、[docs/12](docs/12_云GPU选型与训练环境建议.md)。**不要用旧 env 的“已通过”推断新 env 已通过。**

## 6. 当前阶段与下一步

### 6.1 已完成（截至 2026-12-18 下午）

- **模型资产**：旧 12 参考权重 + 2 SLM + BERT 已下载校验（188 文件，11.69GB；`reference_agents` 12/12）；ResNet-18 初始化已下载校验（1/1）；新 12 节点初始化源全部就绪。Manifest：`manifests/agents/download_manifest_hf.json`、`manifests/agents/download_manifest_ms.json`、`manifests/initializers/download_manifest.json`、`manifests/slm/download_manifest_ms.json`、`manifests/deps/download_manifest.json`；校验报告：[manifests/verification.md](manifests/verification.md)、[manifests/verification.json](manifests/verification.json)。
- **新方案落盘**：docs/10（模型复用/统一接口/数据口径）；registry 已改（新增 `data_assets` 登记 CLEVR 数据）；fetch/verify 脚本支持 `reference_agents`/`initializers` 并校验新节点初始化来源。
- **数据（已确认并锁定，2026-12-18）**：CLEVR v1.0 全量 zip 已下载并 CRC 校验（19,021,600,724 B，sha256 `5cd61cf1096ed20944df93c9adb31e74d189b8459a94f54ba00090e5c59936d1`）；**只解压 train/val 图像 70,000/15,000**（官方 test 不提取）；派生数据 34 文件 / 2,952,956,987 B，含 splits、QA、native 标签、derived boxes、probe、K-shot 支持池与 episodes。`scripts/verify_datasets.py` 完整校验 **77/77 通过（exit 0）**；报告见 [docs/11](docs/11_数据集准备与确认.md)，预览见 [contact sheet](datasets/derived/clevr_capability/preview/derived_boxes_contact_sheet.png)，文件清单见 [dataset_manifest.json](manifests/datasets/dataset_manifest.json)。用户确认记录：[user_confirmation.json](manifests/datasets/user_confirmation.json)。
- **K-shot / D 口径**：`native_count` 82,459 条（existing 2,459 + augmented 80,000；计数比较题 294 道只保留在 QA、不进 D 标签）；`support_count_pool` 10,144 条（support 5,000 图），确定性 episodes 100 个（4 能力 × 5 seeds × 5 K，K=1/2/4/8/16，K 嵌套、无 shortfall）；0-ma 24.77MB 已备。
- **E1/E2 训练/评测管线（2026-12-18 落地，CPU 小样本冒烟）**：`src/adtl/`（CapabilityExpert 四头/256-d embedding、program encoder、框裁剪特征、head/adapter/full、输出分布 KD）；`scripts/train_experts.py`、`eval_zeroshot.py`、`train_adapt.py`；`configs/train/`；文档 [docs/13](docs/13_训练管线E1E2.md)。总冒烟 **25 步全部 rc=0（422.68s，CPU）**，含 A-small/B-small/D-small/B-medium 真实权重 1 步训练→保存→重载→val-dev 评测；A-medium/A-large/B-large/D-medium/D-large 真实加载+前向探针；C 用 mock + 静态核对（真实加载需云 `.venv-train`）。**全部是冒烟，不是 GPU/收敛结果**。
- **E5 程序执行器 + 真实 provider（2026-12-18 落地，CPU 诊断/管线 smoke）**：`src/adtl/e5/` + `scripts/eval_composite.py` + `scripts/dump_e5_predictions.py`。GT oracle 在 val-dev **41,086/41,086 exact_match=1.0**（执行诊断上界，非模型成绩）；函数覆盖 26/26；空间标签与场景图 202,586 对 0 mismatch。真实 checkpoint→两级预测表（图像级 color/shape/spatial + 逐 count/exist 节点查询）、P-A per-expert composite、P-B cluster、SLM-R 来源与 val-test 守卫已实现；local pipeline smoke（4 个 1 步 small checkpoint + mock C、8 题）只证明管线，**不是模型性能**。见 [docs/14](docs/14_程序执行器与E5评测.md)。
- **E3 静态拓扑 + E2 容量探针（2026-12-18 落地，CPU 冒烟）**：`src/adtl/topology/**`、`scripts/train_distill.py`、`scripts/capacity_probe.py`；实现 per-round matching、累计不同边预算、终局连通、probe KD + K-shot support、静态 `none/path/star/chain/cycle/random/complete(unbounded)`、`--plan-file`、蒸馏后保存专家/pool。smoke（4 small 节点，C mock）全部 rc=0、21 tests passed；**只是管线验证**。见 [docs/16](docs/16_E3静态拓扑蒸馏.md)。
- **E4 GNN+RL 控制器（2026-12-18 落地，CPU 冒烟）**：`src/adtl/control/**`、`scripts/train_controller.py`；GNN/MLP 策略、REINFORCE/PPO、BC、GNN-greedy、random/greedy/search/exhaustive；动作硬掩码来自 `legal_actions()`；toy + 真实 E3 env 极小跑通并导出 plan。**RL 必要性未定**；12 节点动作空间未支持；`direction` pending。见 [docs/17](docs/17_E4控制器.md)。
- **E6 统计与消融编排（2026-12-18 落地，CPU 合成/真实 smoke 读取）**：`src/adtl/analysis/**`、`scripts/analyze_results.py`、`scripts/run_ablations.py`；paired bootstrap/permutation/Wilcoxon、Holm、summary、main/smoke profile 消融矩阵（239 entries，均经真实 `--help` 校验；5 项 pending 无 command）。仅用于计划/统计代码验证；**未执行真实 GPU 消融**。见 [docs/18](docs/18_E6统计与消融.md)。
- **SLM 解析缓存**：`scripts/parse_tasks.py`（可续跑、JSON/schema/能力 F1）；2 条 CPU 冒烟 JSON 解析 1.0、契约合法 0.0、能力 micro-F1 0.75（0.5B 漏 count/契约错误，符合 docs/08 预期）；E5 侧 `--r-source slm` 已接入（缺解析/契约非法单列，不静默回退；程序仍用 oracle program）；文档 [docs/15](docs/15_SLM解析缓存.md)。
- **本地全链路联调**：E4 plan → E3 `--plan-file` 最终蒸馏 → E4/E3 池 → E5 dump → P-A/P-B，`results/e3-smoke/lead-e4-plan-chain/` 与 `results/e5-smoke/lead-chain/pa_pb/`（small 节点 + mock C、极小样本；仅验证接口；E5 结果 `smoke=true`，**非模型成绩**）。
- **测试**：`pytest -q` 全量通过（E1–E6、池/编排、E5 审计 gated 等；当前本地 **220 passed/110.70s** 见 `logs/adapter-fix-full-pytest.log`；含新增 adapter 兼容测试 4 项；v1 单包 53 passed；旧记录见 `logs/v1-graph-full-pytest.log`、`logs/v1-full-pytest.log`、`logs/lead-pytest-final.log` 与 §6；未使用 test/val-test）。
- **v1 图论基线与真实 KD 适配层（2026-12-19 本地）**：新增 `src/adtl/single_target/{graph,baselines,synthetic,real_kd}.py`；图论基线含带权汇聚树（Edmonds/Chu–Liu）、汇聚树枚举/时间调度、有向匹配解码；`real_kd.py` 复用真实 `kd_transfer` 并保持 v1 动作/预算/无同轮接力约束。**已在合成异质 transfer、mock-backbone CPU smoke 与真实 E1 权重 KD gate 上跑通；真实 KD 30 run（7 success；强 KD 14 个 run 中 7 个成功，多 seed 批已完成）；E5 baseline 与 D04 val-dev s0 首轮开发结果见 [docs/26](docs/26_v1真实KD验证与两阶段论文路线_2026-12-19.md)；GNN 仍未实现/训练，未读 val-test。** 详见 [docs/25](docs/25_v1图论基线与真实KD接口_本地验证.md)、[合成结果](results/v1-graph-baseline-smoke/summary.md)、[mock 真实-KD 结果](results/v1-real-kd-mock-smoke/summary.md)。
- **本地环境/冒烟**：`.venv` 88 pins；旧 A3/B3/CountGD++ 前向、Qwen 1.5B/0.5B 加载+生成、研究栈冒烟通过；C 组/D 小/D 大需云上验证（见 [env/REPORT.md](env/REPORT.md)）。
- **文档与契约**：docs/01–19 与 22–28（13 E1/E2、14 E5、15 SLM、16 E3、17 E4、18 E6、19 GPU runbook；22 单向汇聚建模、23 系统总览、24 v1 冻结、25 图论基线/真实 KD、26 真实 KD 证据路线、27 结构命题证明、28 汇聚轮数文献核查）；SLM 冒烟记录；旧 12 模型调研；审计报告。
- **仍未验证（不是“未实现”）**：C 三档真实加载/训练；GPU/CUDA、完整训练/收敛、显存/吞吐；真实 medium 池的 E3/E4/E5；E4 RL 必要性；SLM 解析质量与 steps→program 编译；val-test 最终结果；`--direction`/匹配放宽/检测器前端/CoGenT OOD。

### 6.2 下一步

> **2026-12-19 v1 路线更新**：下文 E2/E3/E4/GPU 阶段属于历史工程记录，不是 v1 计划；v1 的冻结设定与首轮本地结构测试见 [docs/24](docs/24_v1路线冻结与首轮结构化测试.md)，图论基线与真实 KD 适配层的本地验证见 [docs/25](docs/25_v1图论基线与真实KD接口_本地验证.md)。v1 的真实 E1 权重 KD 已跑首轮 gate（30 run，7 success；强 KD 14 个 run 中 7 success；D01/A06 各 3 个 seed 均失败；见 [docs/26](docs/26_v1真实KD验证与两阶段论文路线_2026-12-19.md)）；多 seed 批已完成；E5 baseline/D04 val-dev s0 首轮已跑（head 主协议 overall 20.40%→37.25%，all4 37.19%→37.19% 不变；set 诊断另报）；clean D04 meta E5 已完成（37.25%，与 valdev s0 target 权重完全相同）；count-transfer A06 S300 失败（count 仍 .281），B04 S300 也失败（count .406 但 color .094），A06 S300 adapter 探针无效（无 adapter 参数），full OOM 未执行 count，full-b4 无 count transfer 且无效；多目标/更多容量档/E5 复现未完成，GNN 仍未训练。

1. **数据集确认（已完成）**：[docs/11](docs/11_数据集准备与确认.md) 的切分、标签、derived boxes、D 口径与 K-shot 协议已于 2026-12-18 由用户确认并锁定（记录 `manifests/datasets/user_confirmation.json`）；不再改数据口径。
2. **训练/评测/统计管线（已全部就绪，本地 CPU 冒烟）**：E1/E2（docs/13）、E3/E4（docs/16/17）、E5 程序执行器 + 真实 provider/P-A/P-B/SLM-R（docs/14）、E6 统计与消融（docs/18）；`pytest -q` 全绿；E4 plan→E3 plan-file→E5 全链路 smoke 已跑通。**没有 GPU 结果**。
3. **云 GPU 选型/预算**：docs/12 已定稿（1×48GB 建议；2026-12-18 公开价格快照；首轮 20–30 GPU-h pilot，后按实测再批 main）；租卡后的分阶段命令见 **[docs/19](docs/19_GPU全流程Runbook.md)**。仍待你确认：云厂商/实例/预算/租期、是否 48GB、上传通道。
4. **GPU 阶段（按 docs/19）**：verify → E1 12 节点池（固定 seed0）→ **E2 容量 gate（A/D × head/adapter/full）** → E3 静态 → E4 控制器/基线（看 RL 必要性判据）→ **Finalize main 池（E4 plan→E3 plan-file）** → E5 val-dev 主结果（P-A/P-B、none、countset、SLM R）→ E6 选择性消融 → **[gpu_final.yaml](configs/pipeline/gpu_final.yaml) val-test 最终评测**（方法确定后只跑一次）。每阶段记录实测显存/耗时并设 stop rules。
5. **待开放 P0**：主终点 per-expert composite 仍为默认（见 docs/02/04）；连通节点集、预算口径/旧边复用、边方向、RL 必要性等见 [docs/06](docs/06_风险与开放问题.md)。E4 `--direction`/匹配放宽与 12 节点 RL 仍未实现（docs/17），不要声称已做。

## 7. 当前风险与提醒（详见 docs/06、docs/10、docs/11）

1. **A/D 是自训专家，不是现成权重**：A/D 的首轮性能取决于 CLEVR native-train 训练与 C backbone 封装；旧 D 大模型的强基线性能不能直接当作新节点性能。
2. **C 的复用边界**：只复用视觉 backbone；新训练环境（transformers 5.16.1）已按 DINOv3 加载路径准备（静态核对通过），但 C 三档 AutoConfig/加载/前向、A/B/D 在 5.16.1 下加载均**未在 GPU 实测**；上云第一件事是 `verify_train_env.py --load-models`。主训练栈仍不引入 relsgg AGPL 代码；权重受 DINOv3 license 约束。
3. **B 的 0-ma 原生 6 类头不沿用**：主基准 CLEVR 3 类形状，需新建/适配头；0-ma 99% 不是 CLEVR 成绩。
4. **数据口径**：CLEVR 无 GT bbox，默认派生近似框；size/material 仅作 oracle 上下文；答案只保留四能力词表；spatial 是 4 个独立二值谓词（每对 2 个正例）；纯 spatial 问题极少（train 24 / val 2，已剔除 size/material 答案后）。任何一项在数据确认时都可调整。
5. **容量/参数量**：small 档主干 11.69M；E2 必须用只训头/适配器/全参三种预算验证其是否能吸收教师；不足则升 small 档后再进 E3。
6. **SLM 还不是可靠解析器**：本机 Qwen2.5-0.5B + few-shot 在未见任务上漏报能力/计划错误；E1 需 oracle 对照并比较规则/1.5B/LoRA。
7. **研究 novelty 风险**：GNN+RL 选拓扑并非新意本身；可辩护点必须落在参数级跨能力蒸馏 + 边预算/逐轮匹配/累计连通 + 综合任务评测；默认每能力 1 代表时动作空间小（$M_4=10$），强搜索/穷举 baseline 可能打败 RL。
8. **云环境**：现为三套 venv（main/relsgg/train）。旧资产有本地冒烟，新 train 环境只有依赖解析与静态加载路径核对，**没有 GPU 实测**；驱动选 cu129/cu126/cu130 需先看 `nvidia-smi`；`--target train` 是新训练入口。详见 env/REPORT.md §11、docs/12。
9. **代码已就绪但 GPU 未验证**：E1–E6 与 E5 真实 provider 已实现并通过本地 CPU 冒烟/单测；但 **没有 GPU 结果**，C 真权重、GPU/CUDA、完整训练、E4 RL 效果、val-test 均未实测；C 三档/E2 容量 gate/E4 episodes 32 等仍需云端 pilot 校准。**不要把本地 smoke 当性能；不要在没有 docs/19 gate/预算校准的情况下直接长时间租卡。**
