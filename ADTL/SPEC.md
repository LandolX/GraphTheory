# ADTL — 本轮工作 SPEC（本地准备阶段）

> **2026-12-17 晚更新（用户已确认）**：本文 §2/§7 中“12 个智能体模型”的旧验收指已归档的 `reference_agents`（旧 12 个参考权重）；新研究节点、统一接口、参数阶梯与数据口径以 [docs/10](docs/10_模型复用统一接口与数据方案.md) 为准，数据集确认见 [docs/11](docs/11_数据集准备与确认.md)。新增验收见 §8。
>
> **2026-12-18 更新**：CLEVR 数据已全部本地备齐并通过完整校验（77/77，exit 0），**已于 2026-12-18 由用户确认并锁定（回复“ky”=可以；记录 `manifests/datasets/user_confirmation.json`）**；**E1–E6 全部代码、E5 真实 checkpoint provider/P-A/P-B/SLM-R、E6 统计/消融与 GPU 编排均已实现并通过本地 CPU 冒烟/单测**（docs/13–19；`pytest -q` 全绿；E4 plan→E3 plan-file→E5 联调已跑通）；**没有 GPU/val-test 结果，C 真权重待云 `.venv-train`**。租卡后按 [docs/19_GPU全流程Runbook.md](docs/19_GPU全流程Runbook.md) 分阶段执行；见 §8。


## 1. 目标

把《Graphs and Applications》课程汇报的研究构想（边预算与连通性约束下小样本专家集群自适应蒸馏拓扑学习）转化为**可复现、可交接、面向 NeurIPS/ICLR 投稿**的工程与文档基础，为云 GPU 阶段做好全部离线准备。

## 2. 本轮交付（本地无 GPU）

| # | 交付物 | 验收标准（可执行/可观察） |
| --- | --- | --- |
| 1 | 课程汇报内容解读 | `source/课程汇报原文.md` 完整转写；`docs/01_汇报内容解读.md` 忠实概括 4 域 × 3 档、12 智能体、边/预算/连通/一对一迭代、SLM+GNN+RL 构想，区分原文与整理 |
| 2 | 旧 12 个参考模型（reference_agents） | `models/agents/` 下 12 个目录齐全；`python3 scripts/verify_models.py` 显示 `reference_agents_complete=12`；每个文件 size 与 sha256 对照缓存 tree 校验通过（HF 小文件记录计算出的 sha256）。新研究节点见 §8 |
| 3 | 任务语义提取 SLM | `models/slm/Qwen2.5-1.5B-Instruct/` 与 `models/slm/Qwen2.5-0.5B-Instruct/` 齐全且校验通过（`slm_complete: 2`） |
| 4 | 依赖与第三方代码 | `models/deps/bert-base-uncased/` 齐全；`third_party/` 下 relsgg、count-anything 推理代码（记录 commit SHA）；`third_party/LOADING.md` 写明加载入口/限制 |
| 5 | 环境 | `ADTL/.venv` 可 `import torch/transformers/timm`；至少 2 个真实模型 CPU 加载/前向冒烟通过（见 `env/REPORT.md`）；`env/requirements-local.txt`、`env/requirements-cloud.txt`、`env/setup_cloud.sh` 存在且版本钉死；GPU 未实测处明确标注 |
| 6 | 材料结构化 | `docs/01–07` 七份文档齐全；所有外部引用真实可核验或标"未验证"；风险（A 组非颜色专家、D 小档随机初始化、DINOv3 许可、SAM3 gated、接口异构）写明 |
| 7 | 总入口与交接 | `README.md` 可独立读懂；`manifests/verification.md` 一页看全状态；`docs/07_云算力交接清单.md` 给出 GPU 上线后的执行顺序与止损点 |
| 8 | 项目治理 | `AGENTS.md`（项目事实/坑/红线）、`PROGRESS.md`（决策日志）、本 `SPEC.md` 存在；原始材料未被改动 |

## 3. 非目标（本轮不做）

- 不训练/微调模型、不跑 GPU 实验、不生成论文正文全文。原计划不做大规模数据集下载；2026-12-17 晚用户要求租卡前备好数据，CLEVR v1.0（19GB zip + train/val 图像）与 0-ma 已在本地备齐并校验（见 §8）。
- ~~不实现完整的研究代码~~（2026-12-18 已更新）：GNN+RL 控制器、E3 静态拓扑蒸馏循环、E5 真实 provider/P-A/P-B、E6 统计/消融编排均已实现并本地 CPU 冒烟；**仍未做**：GPU 训练/实测、C 真权重加载、val-test 最终结果、`--direction`/匹配放宽/12 节点 RL/检测器前端/CoGenT OOD、SLM steps→program 编译。
- 不申请 HF token / SAM3 访问；不替代用户做许可接受操作。

## 4. 关键事实（详见 AGENTS.md）

- 4 域：A 颜色、B 形状、C 空间关系、D 计数/存在性；每域小/中/大 3 档。
- HF 直连不通：模型走 hf-mirror.com 或 modelscope.cn；仓库树固定 revision + sha256。
- SLM 默认选型 Qwen2.5-1.5B-Instruct（主）+ Qwen2.5-0.5B-Instruct（轻量/消融）；原始材料未指定，属于本项目的默认决策。
- 12 智能体别名沿用 PPT 人名，按组内小/中/大对应（整理约定）。

## 5. 验收命令

```bash
cd ADTL
python3 scripts/verify_models.py            # 退出码 0：reference_agents=12/12, initializer=1/1, cluster_init_ready=12/12, SLM=2, deps=1
source .venv/bin/activate
python scripts/env/smoke_test.py            # 见 env/REPORT.md 的实测记录
```

## 6. 交接对象

用户（提供云 GPU 后按 `docs/07_云算力交接清单.md` 启动）与后续负责实验实现的会话。

## 7. 本轮验收结果（2026-12-17 18:37 本地准备阶段）

| # | 交付物 | 结果 | 证据 |
| --- | --- | --- | --- |
| 1 | 课程汇报内容解读 | ✅ 完成（docs/01；另含渲染图事实与原文/核实差异表） | `docs/01_汇报内容解读.md`、`source/课程汇报原文.md`、`source/figures/slide-1..4.png` |
| 2 | 12 个智能体模型 | ✅ 12/12 校验通过；158 文件，7,149,651,355 B | `scripts/verify_models.py`（2026-12-17T10:37:05Z，all_complete=true）、`manifests/verification.md` |
| 3 | 任务语义提取 SLM | ✅ 2/2 校验通过；1.5B/0.5B 本地加载+生成；解析冒烟有语义错误记录 | `manifests/slm/download_manifest_ms.json`、`logs/env-smoke-local-models.log`、`logs/env-smoke-qwen-1.5b.log`、`docs/08` |
| 4 | 依赖与第三方代码 | ✅ BERT 8/8；relsgg(44 文件) + count-anything(122 文件) 代码；`verify_deps.py` exit 0 | `third_party/SOURCES.json`、`third_party/LOADING.md`、`manifests/deps/download_manifest.json` |
| 5 | 环境 | ✅ 本地 `.venv` 88 pins + CPU 冒烟（A3/B3/CountGD++/Qwen/研究栈）；云规格三套 venv（main 143 / relsgg 62 / train **112 pins**，含 ijson==3.6.0 供数据校验）+ setup_cloud.sh（train 于 2026-12-17 晚补、2026-12-18 补 ijson）；**GPU 未实测** | `env/REPORT.md`、`env/README.md`、`logs/env-*.log` |
| 6 | 材料结构化 | ✅ docs/01–08（含 SLM 冒烟）；关键风险与 P0 决策写明；外部引用经核验/标注 | `docs/`、`README.md`、`docs/06` |
| 7 | 总入口与交接 | ✅ README + verification.md + docs/07；云上命令/目录/stop rules 明确 | `README.md`、`manifests/verification.md`、`docs/07` |
| 8 | 项目治理 | ✅ AGENTS.md/SPEC.md/PROGRESS.md；原件未改 | 本目录 |

**未完成（按设计留到云 GPU/后续会话）**：GPU 安装与训练/推理；C3/D 小/D 大云上加载；`scripts/check_env.py` 与 E1–E6 实验脚本；P0 决策的用户确认。


## 8. 2026-12-17 晚新方案验收（模型/接口/数据）

| # | 交付物 | 验收标准 | 当前状态 |
| --- | --- | --- | --- |
| 1 | 新 12 节点与参数阶梯 | registry 的 `agents` 含新 12 节点；旧 12 归档为 `reference_agents`（`ref-*`）；节点/参数/初始化来源见 docs/10 | ✅ 已完成（registry 已改；docs/10） |
| 2 | ResNet-18 初始化 | `timm/resnet18.a1_in1k` 5 文件 46,848,172 B；manifest 校验；`verify_models.py` 显示 `initializers_complete=1` | ✅ 已完成（`manifests/initializers/download_manifest.json`） |
| 3 | 12 节点初始化源 | `verify_models.py` 显示 `reference_agents_complete=12`、`cluster_nodes_init_ready=12`；明确最终权重待 GPU | ✅ 已完成（不等于最终模型就绪） |
| 4 | 统一接口与容量方案 | docs/10 写明四头/空间 4 独立二值谓词/KD/容量探针/参数阶梯 | ✅ 已完成 |
| 5 | CLEVR 数据准备 | CLEVR v1.0 标注/图像、派生近似框、切分、native 标签、QA、D 增强、K-shot、预览、manifest/校验 | ✅ 已完成（2026-12-18）：zip 19,021,600,724 B + CRC 通过；train/val 70,000/15,000；derived 34 文件 2,952,956,987 B；verify 77/77，exit 0；见 docs/11、dataset_manifest.json |
| 6 | 数据集用户确认 | docs/11 + 预览 + verify_datasets 退出码 + 用户确认 | ✅ 用户已于 2026-12-18 确认并锁定（回复“ky”=可以；`manifests/datasets/user_confirmation.json`；docs/11 §11 已更新） |
| 7 | 旧资产保全 | 旧 12 权重不删；manifest/README 可追溯；不冒充新节点 | ✅ 已保留 |
| 8 | 训练/评测管线 | E1–E6 + E5 真实 provider + 本地 CPU/小样本冒烟 | ✅ E1/E2（docs/13）、E3 + E2 容量探针（docs/16）、E4（docs/17）、E5 真实 provider/P-A/P-B/SLM-R（docs/14）、E6 统计/消融（docs/18）、GPU 编排（docs/19）全部实现；`pytest -q` 本地全绿（最终计数见 logs/lead-pytest-final.log）；**E4 plan→E3 plan-file→E5 联调**已跑通（small 节点 + mock C、极小样本）。**没有 GPU/val-test 结果** |

**仍未完成（按设计留到云 GPU/后续会话）**：GPU 安装与训练/推理；C backbone 真实加载/统一头训练；A/D 本域自训与 E2 容量 gate 的真实结果；E3/E4/E5 在真实 medium 池/GPU 上的运行；E4 RL 必要性与 E6 真实消融/统计；val-test 最终评测；`--direction`/匹配放宽/12 节点 RL/检测器前端/CoGenT OOD；CLEVR 外部效度数据；SLM steps→program 编译。**不得把初始化源就绪当成最终模型就绪，不得把数据准备/CPU 冒烟当成 GPU 训练结果；代码/CPU 冒烟就绪不等于 GPU 已跑通。**
