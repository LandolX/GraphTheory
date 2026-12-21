# ADTL 进度与决策日志

> 本项目所有"已核实"状态都应有文件/命令证据；最新端到端状态以 `python3 scripts/verify_models.py` 输出为准。

## 2026-12-21：存在性四能力路线（当前执行）

- 用户决定：四个能力改为 **color / shape / spatial / existence**，不做数值计数；四个能力都保留，R 仍为 2–4。旧计数 pilot 归档。
- 协议：6,664 条 val-dev existence 题（R=2/3/4：1,193/4,090/1,381），root=exist；旧 QA 的 count 能力标签映射为 exist。未读 val-test。
- 模型/校准：当前稳定路由策略——R2/R3 用 E5 hybrid（set 执行 + head 回退，96.6%/90.2%），R4 用 D-v2 exist head（67.8%）；按 R 合并约 86.6%。模型侧 all4 best 69.08%（docs/51，未到 75%）。
- Pilot（`exist_measured`，1000 题 × 3 seeds，val-dev）：exact **0.8566 ± 0.0013**；GNN **0.8564 ± 0.0012**（gap 0.0002，解码 100% 可行）；star-opt 0.6649；chain-opt 0.8027；random 0.8505。
- 分层：all4 exact 约 0.663（瓶颈）；R=2 约 0.961、R=3 约 0.890。存在性实测 all4 67.8%（D-v2）/ best 69.08%，R2–4 平均 85.7%。
- 结果：`results/peer-tree-exist/{seed0,seed1,seed2}/`、`summary.json`、`analysis.json`；图 `docs/figures/peer_tree_exist_pilot.png`；文档 `docs/50`、`docs/51`。
- 并行子智能体 train-core（task-27）探索 all4 existence：exist-only 微调最好 954/1381=69.08%，等权 ensemble 67.13% 负结果，误差主要是 gold=yes 的 left/front 与多关系条件；未到 75%。GPU 已空闲后关机，SSH 超时；证据 `logs/gpu_exist_explore_shutdown_success_20261221.png`。
- 边界：存在性 p 按 |R| 路由（混合 A06 hybrid 与 D-v2）；`exist_measured` 把 edge q 设为 1 以便与 E5 end-to-end 存在性准确率对齐，controlled/e1 仍保留边噪声；exist p 三尺度相同；GNN 仍是离线中心解码；未读 val-test。
- **2026-12-21 补充：单题真实树执行**：用户要求“去做”后，在 3 能力颜色题 `val:4563` 上补了根节点中继的树执行原型。用 E1-seed0 的 `A-color-small` / `B-shape-small` / `C-spatial-medium` 真实 checkpoint，按 exact 树 `color-small→spatial-medium→shape-small` 路由；答案 **purple**（gold=purple，correct=true，execution_failed=false，GPU 约 21s），star-opt 树同样答对。结果 `results/peer-tree-execution/val4563.json`、`val4563-star.json`；图 `docs/figures/peer_tree_color_example.png`；代码 `src/adtl/peer_tree/execute.py`、`scripts/run_peer_tree_example.py`；测试 `tests/test_peer_tree_execute.py`（5 passed）。边界：root 仍承载程序解释器并汇总，属 tree-routed/root-mediated，不是去中心协议；单题执行，不是 benchmark 准确率；0.949/0.899 仍是模型 expected reliability；未读 val-test。**随后补了 SLM+GNN 全链路**：Qwen2.5-1.5B（GPU）输出 R（raw required_capabilities 缺 shape、contract invalid；按模型自己的 steps 做 op→capability 修复后 R={color,shape,spatial} 与 QA 一致）→ color-root GNN 训练（700/150/150，test expected 0.93194 vs exact 0.93216，gap 0.00022；holdout 选出 exact 树 0.9488）→ 真实执行 answer=purple，`planner=gnn`、`R_source=slm:slm_steps_union`；结果 `results/peer-tree-execution/val4563-gnn.json`、`results/peer-tree-color-gnn/seed0/`。SLM raw 仍需修复，color-root GNN 是额外任务族 pilot；不能据此称通用全链路或 benchmark 成绩。 云实例随后已关机（证据 `logs/gpu_peer_tree_execute_shutdown_20261221.png`、`logs/gpu_peer_tree_execute_shutdown_final_20261221.png`，SSH 超时）。 全链路补跑（1.5B SLM + color-root GNN + 执行）结束后再次关机（证据 `logs/gpu_peer_tree_fullchain_shutdown_20261221.png`，SSH 超时）。

## 2026-12-20 晚：旧数值计数 Budgeted Evidence Tree pilot（历史）

- 用户当前目标：完整做出“12 个 peer 的自组织协作图”小问题：先建模 → 图论求解 → GNN 求解；先小规模验证效果，再考虑上量；聚焦问题、讲完整故事。
- 建模：`docs/47`。任务需求/root 取自 CLEVR val-dev 真实题；12 agent = 4 capability × 3 scale；协作树 root 为 answer owner；节点/边成本 + 可靠性；预算约束下最大化 expected reliability。
- 代码：`src/adtl/peer_tree/`（model/data/solver/gnn）、`scripts/run_peer_tree_pilot.py`、`scripts/summarize_peer_tree_pilot.py`、测试 9 个；全量 pytest **235 passed**（2026-12-21 01:xx 本地，`tests/test_peer_tree*.py` 新增）。
- Pilot（controlled，1000 题 × 3 seeds）：exact 0.5718 ± 0.0133；star-opt 0.4751；chain-opt 0.5471；random 0.5395；GNN 0.5714 ± 0.0133（gap 0.0004）。3000 题单 seed 与 E1 精度校准（exact 0.7571 / GNN 0.7568）结论保持。
- 结果：`results/peer-tree-pilot/`（seed0/seed1/seed2、seed3-3000、e1-seed0、summary.json）；图 `docs/figures/peer_tree_pilot.png`；结果文档 `docs/48`；故事 `docs/49`。
- 边界：pilot 的 p/cost 是 controlled 或 E1-calibrated，不是真实 per-question 结果；未读 val-test；GNN 是离线图求解器，执行阶段去中心 decoder 尚未做；10000 题扩展在云端 RTX 4090 上完成，已按“关机→勾选方框→确定”成功关机（证据 logs/gpu_peer_tree_shutdown_success.png）。
- 本轮未使用/未改变旧 target-only KD 主线；旧结果只作历史证据。

## 2026-12-17（本地准备阶段）

### 17:25–17:45 读取原始材料与立项

- 读取 `../课程汇报/相关说明.docx`、`Figure.pptx`、`../README.md`、`Lecture05-Coloring.*`（课程背景）。
- 确认原提案：4 域（A 颜色、B 形状、C 空间关系、D 计数/存在性）× 3 档 = 12 个智能体；边=交流/蒸馏；边预算；连通性；每轮一对一匹配；SLM 任务拆解 + GNN 拓扑控制器 + RL 动态拓扑；最终让集群处理综合任务。
- 决策：项目名 **ADTL**；新建 `ADTL/`，复制原始材料到 `source/`（原件不动）；生成 `source/课程汇报原文.md` 转写。
- 决策（默认，待用户确认）：A 大档选 `google/vit-base-patch16-224`（不选 CLIP）；D 中档选 `CountGDPlusPlus`（不选 CountGD）；SLM 主用 `Qwen/Qwen2.5-1.5B-Instruct` + 轻量 `Qwen/Qwen2.5-0.5B-Instruct`；12 个人名按组内小/中/大顺序与模型对应（整理约定）。

### 17:45–17:50 模型注册表、下载与校验脚本

- 实测：HF 直连不通；hf-mirror 可下但慢（单连接 ~0.2MB/s；4 分块 ~0.7–0.9MB/s）；ModelScope 快（~4.5–6.5MB/s）；GitHub 主站不通、api.github.com 可达；pypi 可达。
- 抓取 15 个 repo 的 tree 文件 + 12 个模型/MS/SLM 的 revision/sha256 到 `manifests/repo_trees/`。
- 写 `configs/model_registry.yaml`（12 智能体 + 2 SLM + BERT + 1 数据集）与 `scripts/fetch_models.py`（固定 revision、去重重复权重格式、>64MB 分块 4 线程续传、sha256 校验）。
- 实测小模型：`A-color-small`（ModelScope，10.2MB，5/5）、`B-shape-small`（hf-mirror，13.3MB，6/6）通过。
- 发现并修复：ModelScope 是**每文件独立 commit**（model-level revision=master，脚本改用文件级 revision + sha256）；`--source` 与 `--group` 原为 OR，已改为 AND（避免 models-ms 误选 14 个模型；models-ms 30 秒内止损，未触及 HF 目录）。
- 下载分工：models-hf（B/C/D 中/大，共 8 个，hf-mirror）；models-ms（A 组 3 + D 小 + 2 SLM，ModelScope）；code-deps（relsgg/count-anything 代码 + BERT）。

### 17:50–18:00 环境、工程与文档启动

- 并行启动：env-setup（隔离 `.venv` + 云规格）、code-deps（GitHub 代码 + BERT）、research-docs（docs/01–07）。
- 环境初验：`.venv` 中 torch 2.2.2、transformers 4.49.0、timm 1.0.25、torch_geometric 已装；A 组三档加载/前向通过（timm 严格加载 small/medium；ViT-base 通过 transformers）；B-small 加载通过。
- 发现 **B 组标签错位**：config `id2label` = 0..5→"1".."6"，但 README/示例/数据集真实标签 = 0..5→None/Circle/Triangle/Square/Pentagon/Hexagon；实测 6 张示例图 argmax 与真实类别逐一对齐（0.92–1.0 置信度）。已通知 research-docs 写入风险。
- 渲染 Figure.pptx → `source/figures/slide-1..4.png`，核对：Iteration 1 边 Alice–Amy、Sam–Mike（双向箭头，一对一匹配）；Iteration 2 保留旧边并新增 Amy–Mike，累计图 Alice–Amy–Mike–Sam 连通。已通知 research-docs。
- 下载 `datasets/0-ma-geometric-shapes`（MIT，24.8MB；train 14694/val 2100/test 4200，label 0..5），manifest 在 `manifests/datasets/geometric_shapes_download.json`。
- 写 `README.md`、`AGENTS.md`、`SPEC.md`、`scripts/verify_models.py`（当前校验脚本因 B/C/D、SLM、BERT 未下完显示 incomplete，属预期）。

### 进行中（截至 18:00 快照）

- SLM 下载中（Qwen2.5-1.5B 4.5MB/s）；B-shape-medium 在 hf-mirror 下载中；BERT 分块 9/14；count-anything/RelateAnything 代码已落 `third_party/`。
- 待完成：C 三档、D 中/大、SLM 全部校验；env REPORT/requirements；code-deps LOADING.md；docs 01–07；端到端 verify + 冒烟；GPU 交接清单核对。

## 2026-12-17 18:17 更新（环境/代码/文档交付；下载收尾中）

### 已完成并核验

- **task-2（models-ms）完成**：A 三档、D 小、Qwen2.5-1.5B/0.5B 共 6 个目录，43 文件，4,557,826,981 B；逐文件 sha256/size 与 repo_trees 一致，manifest 写入 `manifests/agents/download_manifest_ms.json`、`manifests/slm/download_manifest_ms.json`。
- **task-4（code-deps）完成**：`third_party/RelateAnything`（commit `e4f65cc5…`，44 文件，AGPL-3.0）、`third_party/count-anything`（commit `9ab1d5a8…`，122 文件，Apache-2.0）、`third_party/LOADING.md`、`third_party/SOURCES.json`、`scripts/deps/*`；BERT 8/8 文件 441,170,320 B 校验通过，manifest `manifests/deps/download_manifest.json`；`verify_deps.py` exit 0。关键结论：relsgg 上游钉 torch~=2.13/transformers~=5.14，CountGD++ 要 transformers<4.50 → 两套 venv；libreyolo 需 torch≥2.4；count-anything 的 SAM3 代码顶层 import triton/decord（Linux-only），推理不需要 SAM3 预训练权重，训练初始化需 gated `facebook/sam3`。
- **task-3（env-setup）完成**：`.venv`（87 pins；torch 2.2.2 / transformers 4.49.0 / timm 1.0.25 / numpy 1.26.4）；`env/README.md`、`env/REPORT.md`、`requirements-{local,cloud-main,cloud-relsgg,cloud,extra}.txt`、`setup_cloud.sh`（`--target main|relsgg|all`，默认 main，cu129 默认）；`scripts/env/{env.sh,verify_env.py,smoke_local_models.py,smoke_a_group.py,smoke_research_stack.py,smoke_test.py}`。本地实测：A3 三档前向、B3 三档前向、Qwen 1.5B/0.5B tokenizer + 完整 fp32 加载 + 24-token 贪心生成（45.8s/5.1s）、研究栈（GCN/SB3 PPO/peft/trl/onnx）冒烟通过。云端仅 wheel 存在性 + Linux 依赖解析（main 143 / relsgg 62 pins），**无 GPU 实测**；transformers 4.49+torch 2.13 运行期兼容未验证，退路 `--cuda cu124 --target main`。
- **task-5（research-docs）完成**：`docs/01–07`（约 252KB）全部落盘并通过内部链接校验；默认口径：双向互学、每轮执行边集为匹配、累计不同边数预算（旧边可复用、执行计成本）、每必需能力 1 代表 S(t)（示例 4 人 B=3/T=3 或 B=4/T=2）、CLEVR 派生主基准、per-expert composite 为主终点、Route 1 能力头、few-shot=预训练专家+K-shot 适配（K=4 主）；P0 决策清单见 docs/06 §7。
- **Lead 补测**：B-large 标签映射也错位（argmax 0..5 ↔ README 列表，置信度 0.998–1.0）→ B 三档全部已复核；渲染 Figure.pptx（source/figures/slide-1..4.png）确认 Iteration 1 边 Alice–Amy、Sam–Mike，Iteration 2 保留旧边并新增 Amy–Mike（累计图 Alice–Amy–Mike–Sam 连通）。新增 `configs/slm_task_extraction_prompt.md`、`scripts/slm_parse_demo.py`、`docs/08_SLM任务解析冒烟记录.md`：Qwen2.5-0.5B 对 2 条与示例相同的任务照抄合法 JSON（不作泛化证据）；对 2 条未见任务能输出合法 JSON 但语义错误（漏 count / 漏 shape、计划冗余），见 docs/08。
- **Lead 修复的 bug**：`fetch_models.py` 加 dataset 支持时把 HF 模型 URL 误写成 `/models/<repo>/...`，导致 18:02 起的并行进程全部 404；18:04 修复为 HF 模型 `/<repo>/resolve/...`、dataset `/datasets/<repo>/resolve/...`，重启后正常。另 `--source`+`--group` 由 OR 改为 AND（models-ms 已止损）；ModelScope 改用文件级 revision+sha256。

### 进行中（下载收尾）

- B 组 3 个完成（`manifests/agents/parts/B-shape.json`）；C 三档、D 中由 models-hf 并行下载；D 大由 Lead 下载（`manifests/agents/parts/lead_D-count-large.json`，8 workers）。
- `verify_models.py` 最近快照：agents_complete=7（A3+B3+D小），slm_complete=2，deps_complete=1；C3/D中/D大待完成。
- 待完成：等待 C3/D中/D大 → 合并 `download_manifest_hf.json` → `verify_models.py` 全绿 → CountGD++ 本地 smoke 并回填 env/REPORT.md → 最终校验与交付。

## 2026-12-17 18:37 最终收尾（全部本地准备完成）

- **D-count-large 完成**：Lead 用 8 workers 下载，18:35:19 complete（7/7 文件，3,624,005,640 B；`count_anything.pt` 3,565,313,633 B，sha256 `2f84be3c…0f92`）。models-hf 18:36:40 合并 6+1 part → `manifests/agents/download_manifest_hf.json`（8 模型，137/137 文件，check-only 通过）。
- **最终校验**：`python3 scripts/verify_models.py` → `{"agents_total":12,"agents_complete":12,"slm_complete":2,"deps_complete":1,"all_complete":true}`，exit 0；时间戳 2026-12-17T10:37:05Z；清单 15 条（12 agents + 2 SLM + BERT），188 文件，11,689,399,252 B（≈11.69 GB）。`scripts/deps/verify_deps.py` → `OK: third_party 166 files + BERT 5 required files verified; manifest complete`。
- **CountGD++（D 中）本地 CPU 前向通过**：env-setup `logs/env-smoke-countgd.log`（loaded 4.0s、forward 33.2s、count=16、boxes (16,4)、scores (16,)、纯 PyTorch fallback）；Lead 独立复跑 `logs/smoke_countgd.out`（6.1s / 35.2s / count=16）一致。**仅通路验证，不是准确率**；云上（torch 2.13 + transformers 4.49）仍未验证。
- **SLM 任务解析冒烟**：`configs/slm_task_extraction_prompt.md` + `scripts/slm_parse_demo.py` + `docs/08_SLM任务解析冒烟记录.md`；0.5B 对未见任务能出合法 JSON 但语义错误（漏能力/计划冗余）；E1 需 oracle 对照与规则/1.5B/LoRA 比较。
- **C 组权重抽检**：三档 `model.pth` 均可 torch.load；keys 含 `backbone_config`、`pred_names=19103`；small=ConvNext，medium/large=ViT；推理无需 gated DINOv3 登录（已写入 `third_party/LOADING.md` 与 docs）。
- **文档最终同步**：docs/01–08（08 由 Lead 新增）；`env/REPORT.md` 与 `env/README.md` 已包含最终能力矩阵与 CountGD++ 实测；README/AGENTS/SPEC/PROGRESS 已更新至最终 12/12 状态。
- **未完成/待云**：GPU 环境安装与训练/推理实测；C3/D 小/D 大本地不可加载（云上验证）；`scripts/check_env.py` 与 `prepare_datasets.py`、`eval_zeroshot.py`、`train_experts.py`、`train_distill.py`、`train_controller.py`、`eval_composite.py`、`parse_tasks.py` 待实现；CLEVR 等大数据未下载；P0 研究决策待用户确认。

### 关键数字（最终）

- 12 智能体：158 文件，7,149,651,355 B（≈7.15 GB）；2 SLM：22 文件，4,098,577,577 B（≈4.10 GB）；BERT：8 文件，441,170,320 B；合计 188 文件，11.69 GB。
- 0-ma geometric-shapes：11 文件，24,766,597 B（MIT）。
- 本机 `.venv` 87 pins；云 main 143 pins / relsgg 62 pins（依赖解析级验证，无 GPU 实测）。
- 本机缓存 `.cache` 约 1.9 GB、`.venv` 约 1.5 GB；`models/` 约 11 GB；总 `ADTL/` 约 15 GB。

## 2026-12-17 19:35 补充调研：是否存在“完全匹配”的 12 个模型

- 用户问“是否找下完全匹配的模型”。经 HF API/模型卡/官方代码/PaddleClas 文档调研（`docs/09_任务匹配模型调研.md`），结论：**严格 4×3 同标签空间、任务专用、许可清晰、开箱即用的 12 个权重不存在**。
- 候选（均未正式下载/替换）：A 颜色 small=`giosanchez0208/clothing-color-recognition`（MobileNetV3-Small 1.53M，MIT，13 类，服饰，仅 student 权重）；medium=`piotreksl/vehicle-color-recognition`（EfficientNet-B4，212MB，MIT，14 类）；large=`prithivMLmods/Fashion-Product-baseColour`（SigLIP2-base，371.7MB，Apache-2.0，时尚）；原始文档提的 ALPR/7-color 均无许可/代码信息不足。D 小：`bdanko/LibreFOMO`、`fomo-edge-ai/FOMO` 的 s/m/l 权重已训练但 `names={0:'person'}`（CC-BY-NC-4.0，仅人计数）；通用开放词表计数 `zx1239856/yolo-count`（515MB/ckpt，FSC-147/LVIS/Obj365/OImgv7，CC-BY-SA-4.0，ICCV 2025）可作 D 中/大替代；`r28112072/upcount` 无许可暂不推荐；`Intel/object-counting` 是用例/流水线非权重。
- 默认建议：统一基准 + 轻量能力头/适配（当前 12 个作初始化；E1 零样本、E2 适配）；如用户坚持“下载即用”，只能接受窄域/标签不一致或改题（车辆/服饰颜色、人群计数、VSR、2D 形状），需重定基准与 claim。待用户决策。

## 2026-12-17 19:40 用户回复

- 用户对“完全匹配模型”路线的回复：**“我再找下合适的模型”**。决定：**暂不下载候选、不替换当前 12 个主干模型**；等待用户提供具体模型/链接。当前 12 模型 + 2 SLM + BERT 校验状态仍为 `all_complete=true`。收到用户候选后，按 `docs/09` 的判据（任务专用、三档同标签、许可、接口可加载）核实、下载、登记 manifest/registry，再决定是否替换。

## 2026-12-17 20:55 参数审计、模型复用/自训方案（待用户确认）与数据准备启动

- 用户新方向：形状/空间可复用已有模型；颜色与计数/存在性若无合适权重可自训；所有专家统一接口；参数设置要考虑蒸馏（太小容量不够）。并要求训练数据集在租卡前就位。
- **实测参数量（本轮新证据）**：
  - A：2.56 / 25.61 / 86.57 M（safetensors 实测）；
  - B：3.32 / 23.57 / 85.80 M；
  - C（含 relsgg 开放词表头）68.42 / 63.04 / 123.60 M；**只取视觉 backbone** 30.48 / 28.69 / 85.66 M（small/medium 与名称倒挂）；
  - D：0.018 / 233.86 / 849.80 M（FOMO/LibreFOMOs-point、CountGD++、count-anything）。
- 发现：现有最小档 0.018–3.32 M 容量过小；C 的 small/medium 参数倒挂；D 三档跨 47,000× 且 VLM 式接口无法统一。拟改为：
  - A：ResNet-18 / ResNet-50 / ViT-B（11.69 / 25.56 / 86.57 M），ImageNet 初始化，自训颜色头；
  - B：ResNet-18（自训，替换 mit-b0）/ 0-ma ResNet-50（23.57 M）/ 0-ma ViT-B（85.80 M）；
  - C：relsgg 视觉 backbone，按参数重排 C-small=ViT-S/16+（28.69 M）、C-medium=ConvNeXt-Tiny（30.48 M）、C-large=ViT-B（85.66 M）；丢弃开放词表头，保留旧全模型作外部基线；
  - D：ResNet-18 / ResNet-50 / ViT-B（自训 count/exist）；旧 CountGD++/count-anything 不再作为节点，保留为外部强基线/教师候选；
  - 统一 4 能力头 bank + 固定语义投影，专家间参数不共享；本域自训用 CLEVR train 的 native-train，K-shot 留给非本域能力；E2 先验证 12M 档容量（只训头/适配器/全参）。
  - 新下载只需 ResNet-18 初始化（ModelScope 已有 timm/resnet18.a1_in1k）；旧权重不删除。**上述 12 节点重排待用户确认后改 registry/manifests/docs。**
- **数据准备**：新增 `scripts/fetch_clevr.py`（4 路可续传范围下载 + sha256 记录）。
  - 已下载：CLEVR 无图像包（85 MB，解压到 `datasets/clevr_no_images/CLEVR_v1.0`，含 train/val/test questions 与 train/val scenes）；CLEVR-CoGenT 无图像包（110.5 MB，到 `datasets/cogent`）。
  - 进行中：CLEVR v1.0 全量（19,021,600,724 B）后台下载到 `datasets/clevr/CLEVR_v1.0.zip`；20:55 约 6.6%，约 3.2 MB/s。
  - 已用 ijson 解析 train/val 问题（R(t) 映射：color={filter_color,query_color,same_color,equal_color}, shape={filter_shape,query_shape,same_shape,equal_shape}, spatial={relate}, count={count,exist}）：
    - all4：train 110,375 / val 23,888；
    - color-only 13,092/2,845；shape-only 5,370/1,145；spatial-only 356/76；count-only 2,256/497（train/val）；
    - 仅保留四能力模块（去掉 size/material 等）的子集只有 11,817 train / 2,556 val（all4 仅 1,090/246）→ 默认保留全部问题、把 size/material 当程序上下文/oracle，不纳入四能力分数；另切 closed subset 作干净对照。
- **数据事实更正**：CLEVR 场景图没有 bbox，只有物体中心 `pixel_coords`（含深度）、`3d_coords`、size；原 docs 的“GT boxes”口径需改为“由场景图派生近似框并可视化核对（否则用共享固定检测器）”。D 纯 count/exist 本域样本偏少，准备用场景图补生成 count/exist 查询。
- 计划：用户确认方案 → 改 registry/README/AGENTS/docs（02/04/05/07 及新 docs/10）→ 完成 CLEVR 解压、框核对、图像级 split（native-train/support/probe/meta-train/val-dev/val-test，互不重叠）、派生 JSONL/manifest → 本地校验后再选卡。

## 2026-12-17 21:10 用户确认方案；模型/文档落地，数据准备并行进行

- **用户回复“可以，做好之后记得让我确认下数据集”**：确认新 12 节点、统一接口、参数阶梯、A/D 自训与数据先备；要求数据集交付后先给用户确认。
- **registry 重构**：`agents` 改为新 12 节点（init 指向 ResNet-18/旧权重）；新增 `initializers`（`resnet18-a1-in1k`）；旧 12 改为 `reference_agents`（ID 前缀 `ref-`，不删）；`fetch_models.py`/`verify_models.py` 支持新 section 并检查 cluster init；`verify_models.py` 输出：`reference_agents_complete=12, initializers_complete=1, cluster_nodes_init_ready=12, slm_complete=2, deps_complete=1, all_complete=true`（仅初始化源就绪，不是最终模型）。
- **ResNet-18 初始化已下载校验**：`timm/resnet18.a1_in1k`，ModelScope，5 文件 46,848,172 B；`manifests/initializers/download_manifest.json`；tree `manifests/repo_trees/init-resnet18-a1-in1k.json`。
- **文档**：新增 `docs/10_模型复用统一接口与数据方案.md`（新 12 节点/接口/容量/数据口径权威）；README、AGENTS、SPEC 重组；docs/02/03/04/05/06/07 加更新提示；旧 12 参考权重与旧文档保留。
- **数据准备**：创建共享任务 task-6，spawn `data-prep`（fork），Data-prep 已 claim 并开始：CLEVR 派生切分/本域标签/派生框/预览/校验/docs/11。CLEVR v1.0 全量下载 job `bash-4d0afc5873ff45d8` 运行中（21:08 约 19.3%，约 3.2MB/s，ETA 约 1.3h）；标注包已解析。**数据待用户确认，未定稿。**
- **数据事实新增**：剔除 size/material 答案后 train 574,230/val 123,074；all4 110,375/23,888；纯 count/exist 2,256/497；纯 spatial 24/2；空间每对恰 2 个正例（4 个独立二值谓词）。
- **下一步**：等 data-prep 交付 docs/11 + 预览 + verify；Lead 审查后请用户确认数据集 → 按新 12 节点规模重算 GPU 规格/卡型（docs/07）→ 启动云环境与训练。C 的 backbone 提取/统一头、A/D 自训、B/C 适配、E2 容量探针仍待 GPU 阶段。

## 2026-12-17 21:50 环境补齐（task-7）、数据标注级自检通过；图像下载中

- **env-setup task-7 完成（rev 3）**：新增 `env/requirements-cloud-train.txt`（111 pins：torch 2.13.0+cu129 / transformers 5.16.1 / numpy 2.5.1 / timm 1.0.32 / peft 0.22 / trl 1.20 / SB3 2.9.2 / torch-geometric 2.8.1 等；**2026-12-18 补 `ijson==3.6.0` 后为 112 pins**）；`env/setup_cloud.sh --target train` 新增 `.venv-train`（`--target all` 为 main+relsgg+train 三套；默认仍 main）；`scripts/env/verify_train_env.py`（上云探针：A/B/D、C DINOv3 backbone、Qwen tokenizer）。旧 main/relsgg 与旧资产未动；**仅依赖解析/静态核对/dry-run，无 GPU 实测**。C 的 q/v bias 由 transformers 5.16.1 的 DINOv3ViT 原生支持；不用 timm 映射、不装 relsgg 代码。env/REPORT §11，docs/12 §3 已同步；本地 `.venv` 88 pins（ijson 3.6.0 已补入 requirements-local）。
- **data-prep 标注级交付**：QA 574,230/123,074；all4 110,375/23,888；objects 552,990；ordered pairs 3,492,630；D 增强 80,000（40k count + 40k exist，仅 size/material/global，无 color/shape/spatial 监督）；probe 1,024 图 / 8,377 无标签查询；派生目录约 2.8GB。39/39 自检通过（data-prep）。
- **Lead 独立核对**：QA ids 697,304 无重复、答案均在四能力词表、R(t) 与程序一致；boxes 85,000 行/552,990 物体全部在图像边界内、中心在框内（2,106 个边缘截断）；spatial 3,492,630 行每行恰 2 个正例、四谓词各 50%；D 增强无目标属性词、程序仅 scene/filter_size/filter_material/count/exist；还抽检 4 张真实 CLEVR 图像（train 0/1/40000、val 5000）目视 derived boxes 无明显漏/偏（样例 temp_work/clevr_samples/）。
- **仍阻塞**：CLEVR v1.0 全量 zip 下载中（21:48 约 48.8%，约 2.65 MB/s，ETA 约 1h）；zip 完成后 data-prep 自动解压 train/val → preview/box_check → manifest → verify → docs/11。**数据集待用户确认，未定稿。**

## 2026-12-18 15:20 数据集本地备齐并完整校验（待用户确认）；训练代码缺口确认

- **用户要求（14:43）**：“将训练需要的数据集在本地准备好……不要到时候再来准备东西导致浪费”。本轮把数据作为租卡前硬门槛收尾，并同步检查“GPU 到手能否直接开跑”。
- **昨夜下载中断**：会话结束时 `bash-4d0afc5873ff45d8` 被杀，zip 停在 85.51%（16,265,510,912 B）。Lead 用 curl 从 part 续传；发现 **`curl -C -` 把本地文件大小当 URL Range offset**（对整文件正确，对 part 文件错误），导致 part01/02/03 中段约 1.74GB 错位；按显式全局 Range 重下后重拼，`unzip -t` 无错。最终 zip 19,021,600,724 B，sha256 `5cd61cf1096ed20944df93c9adb31e74d189b8459a94f54ba00090e5c59936d1`。校验通过后删除 `.CLEVR_v1.0.zip.parts`（约 18GB 临时文件）。
- **数据最终交付**：只解压 train/val **70,000 / 15,000** 图像（test 不提取；images 下只有 train/val）；派生 **34 文件 / 2,952,956,987 B**；`scripts/verify_datasets.py` **77/77，exit 0**（2026-12-18T07:19:38Z）；data-prep 独立复跑后再由 Lead 完整复跑（`logs/lead_dataset_verify.json`，77/77，exit 0，2026-12-18T07:23:47Z）。报告 [docs/11](docs/11_数据集准备与确认.md) 已去草稿、状态仍为“待用户确认”；manifest [dataset_manifest.json](manifests/datasets/dataset_manifest.json)。
- **计数语义修正（data-prep 发现、Lead 同意）**：`R(t)={count}` 含计数比较题（如 “more X than Y”，答案 yes/no，程序含 count 但非数值 count/非 exist）；共 294 题（train 245/val 49；support 25）从 D 本域标签剔除、仍保留在 `qa_*` 供 E5 程序执行器。`native_count` = **82,459**（existing 2,459 = count 1,399 + exist 1,060；augmented 80,000）；`native_count` 中不允许非 exist 的 boolean 答案，verify 已逐行断言。
- **K-shot（为 GPU 阶段准备）**：`support_count_pool.jsonl` 10,144 条（support 现有 144 + 新补 10,000；仅 size/material/global，无目标属性）；`k_shot_episodes.jsonl` 100 episodes（4 能力 × seeds 0–4 × K=1/2/4/8/16）；K 嵌套、episode 内图像不重复、无 shortfall（count:10 最少也 73 个候选）；协议 `k_shot_protocol.json`。Lead 独立核对 100 episodes 0 错误、pool 无目标属性、全 5,000 support 图。
- **Lead 独立复核**：85,000 张图全部存在且与 splits 覆盖一致（train 70k/val 15k，无 test 目录）；manifest full zip sha/bytes、图像字节、34 个 derived 文件的 sha 与关键统计通过；K-shot 嵌套/去重/类别覆盖通过；`native_count` 82,459 与比较题 294 通过；12 张 preview 源图存在且 sha 一致；人工看过 contact sheet（框略宽松但无漏/明显偏）。
- **数据/治理更新**：registry 新增 `data_assets`（CLEVR v1.0 + CoGenT 标注；CLEVR 状态 `prepared_pending_user_confirmation`）；README/AGENTS/SPEC/docs/04/05/06/07/10/12 同步数据状态、K 值、K-shot、计数修正、上云改为传 zip+派生、**E1–E6 训练/评测脚本仍未实现**的租卡前缺口。
- **关键判断**：数据/环境/资产已备齐，但当前 repo 还**没有训练/评测脚本**（`eval_zeroshot.py`/`train_experts.py`/`train_distill.py`/`train_controller.py`/`eval_composite.py`/`parse_tasks.py`）；**不建议直接租卡**。下一步先在本地 CPU/小样本写通 E1/E2 最小闭环，再按 docs/12 定卡型/预算；否则会在 GPU 租期内写代码。
- **仍待完成**：用户确认数据集；训练/评测脚本与本地冒烟；GPU 安装/训练、C backbone 提取与统一头、A/D 自训、E2 容量探针、E3–E6；外部效度数据（CoGenT 图像/CountBench/FSC-147/VG/PSG 未下，不阻塞主实验）；P0 决策（主终点/连通节点集/预算口径/边方向/RL 必要性）。

## 2026-12-18 15:26 用户确认数据集并锁定；进入训练/评测管线实现

- **用户回复“ky”**（按上下文解释为“可以”）：接受 docs/11 §11 六点；数据集确认并锁定。确认记录：`manifests/datasets/user_confirmation.json`（confirmed=true；confirmed_at 2026-12-18T15:26:00+08:00；user_message=ky）。registry `data_assets` 状态改为 `confirmed_by_user_2026-12-18`。
- **docs/11 更新**：`prepare_datasets.py --skip-data --write-report` 已支持读取确认记录；报告状态改为“已确认并锁定”，§11 改为“用户确认记录”；未改任何数据/统计。
- **同步**：README/AGENTS/SPEC/docs/04/05/06/07/10/12 的“待用户确认”改为“已确认并锁定（2026-12-18）”；数据口径冻结，后续如需改切分/标签须用户再次确认。
- **当前工作**：进入租卡前训练/评测管线（E1/E2 最小闭环优先；本地 CPU 冒烟），完成后再更新卡型/预算并申请云 GPU。

## 2026-12-18 16:00 E1/E2 训练管线、E5 程序执行器、SLM 解析缓存落地（CPU 冒烟；租卡前）

- **task-8（train-core）完成**：`src/adtl/` + `scripts/train_experts.py`、`eval_zeroshot.py`、`train_adapt.py`、`configs/train/`；统一 CapabilityExpert（四头/256-d embedding、结构化 program encoder、框裁剪对象特征、head/adapter/full、输出分布 KD）；文档 [docs/13](docs/13_训练管线E1E2.md)。
  - 总冒烟 `src/adtl/smoke.py`：**25 步全部 rc=0，422.68s，CPU**；E1 真实权重 A-small/B-small/D-small/B-medium 各 1 步→保存→重载→val-dev 前 16 条评测；A-medium/A-large/B-large/D-medium/D-large 真实加载+前向探针；C 仅 mock/静态（本地 transformers 4.49 无 DINOv3）；train-core 专项测试 17 passed。
  - E2：A→shape head/adapter/full、A→count、B→spatial、D→color、C-mock→shape 全部跑通；teacher-KD 输出分布路径跑通（仅数据流，效果未验证）。
  - **所有指标为 1–2 步冒烟，不是性能/容量结论；无 GPU 实测**。
- **task-9（e5-executor）完成**：`src/adtl/e5/` + `scripts/eval_composite.py`；GT oracle 在 val-dev **41,086/41,086 exact_match=1.0**（执行诊断上界，非模型成绩），`head`/`set` 两种 count 口径均满分；26/26 程序函数覆盖；空间标签与 CLEVR scene relationships 202,586 对 0 mismatch；e5 测试 30 passed；文档 [docs/14](docs/14_程序执行器与E5评测.md)。真实 expert/cluster provider、P-A/P-B、SLM 接入、val-test 最终评测仍未实现；val-test 未读取。
- **Lead 补件**：`scripts/parse_tasks.py`（SLM 批量解析缓存/JSON+schema+能力 F1）、`docs/15_SLM解析缓存.md`；2 条 CPU 冒烟 `json_parse_rate=1.0`、`contract_valid_rate=0.0`、`capability_micro_f1=0.75`（0.5B 漏 count、answer_type/steps 契约错误，符合 docs/08 预期）；不是 E1 准确率。`pytest.ini` 让默认 pytest 收集 e5_test；`pytest -q` 集成 **47 passed**（E1/E2 17 + E5 30）；E5 gated 真实数据审计 2 passed。
- **数据确认收尾**：用户回复“ky”按“可以”解释；确认记录 `manifests/datasets/user_confirmation.json`；`prepare_datasets.py --write-report` 已支持确认记录，docs/11 改为“已确认并锁定”，§11 为用户确认记录；registry `data_assets` 状态 `confirmed_by_user_2026-12-18`。
- **当前判断**：E1/E2/E5 执行器/SLM 解析已可供 GPU 阶段使用；**但 E3（静态拓扑蒸馏）、E4（GNN+RL 控制器）、E6（消融/统计）、E5 真实 expert/cluster provider + P-A/P-B 仍缺**。现在仍不建议直接租卡；下一步先补 E3/E4 与 E5 接线，再做本地冒烟，再定卡型/预算。
- **未验证**：C 三档真实加载/训练（需云 `.venv-train` transformers 5.16 + `verify_train_env.py --load-models`）；GPU/CUDA/混合精度/完整训练/容量/KD 收益；C 224 vs relsgg 448、ConvNeXt 旧 config；真实模型下 E5 的 unique_violation 等失败率。

## 2026-12-18 16:xx 后续：E3/E4/E5 real/E6 与 GPU 编排全部落地（本地 CPU 冒烟；仍无 GPU）

> 用户 2026-12-18 回复“继续”后，按 task-10..13 并行完成；本地全部 CPU，无 GPU、无 val-test 结果。**代码/数据/环境/本地测试已备齐；租卡后按 [docs/19](docs/19_GPU全流程Runbook.md) 执行。**

### 完成与证据

- **task-10（train-core，E3 + E2 capacity）**：`src/adtl/topology/{plans,probe,ops,env,evaluation,export}.py`、`scripts/train_distill.py`、`scripts/capacity_probe.py`、`configs/train/e3_smoke_{mock,real}.yaml`、`tests/test_topology_*.py`（21 passed）、`docs/16`。实现 per-round matching、累计不同边预算/复用、终局连通硬掩码、`legal_actions`、probe 输出分布 KD + 可选 K-shot support（K=4 默认；`support-k 0`=纯 probe KD；`kd-weight 0`=K-shot only）、静态 `none/path/star/chain/cycle/random/complete(unbounded)`、无标注 probe（不读标签）、plan-file、蒸馏后保存专家/pool。`--direction`/`--matching` 未实现并标 pending。smoke：mock 2 轮 path/chain/none/plan-file/connectivity-none/reuse-forbid 与真实权重（A/B/D 1 步 E1 权重 + C mock）path 均 exit 0；pools verify ok；`complete` T=3 6 边跑通；**全部极小样本/1 步，不是性能/容量结论**。E2 容量探针真实 B-medium→B-small head（probe 4、eval 8、1 步）**acc .375→.250（负 delta；仅管线，不是容量结论）**；mock head/adapter/full 三 scope 跑通。
- **task-11（env-setup，E4）**：`src/adtl/control/{state,toy_env,models,algos}.py`、`scripts/train_controller.py`、`configs/train/e4_*.yaml`、`tests/test_control_*.py`（33 passed）、`docs/17`。9 方法：GNN+REINFORCE、GNN+PPO、MLP+PPO 对照、BC、GNN 边分+贪心（RL-free）、random、greedy（一步 lookahead）、search、exhaustive；动作只在 `legal_actions()` 上硬掩码；n≤8（12 节点明确 exit 2）；meta-train 内部划分（train 46024–60000 / eval 60000–70000），不用 val-dev/val-test 选择；`--export-plan` 导出 E3 plan。toy 9 方法 exit 0；真实 E3 env 1-episode random 11.7s、search(3) 79.7s；**RL 必要性未定**（不能从 toy/1-episode 下结论）。**E4 `--output-dir` 自动追加 `<algo>/`**（E6 matrix 曾少一层，已修）。
- **task-12（e5-executor，E5 真实 provider）**：`src/adtl/e5/checkpoint_provider.py`、`pa_pb.py`、`r_sources.py`、`scripts/dump_e5_predictions.py`、`docs/14` 重写/新增 §10、`tests/e5_test_*.py`。真实 checkpoint → 图像级（每图一次前向：color/shape/spatial 阈值）+ 查询级（每 count/exist 节点用 `build_query_spec` 的 condition_program+op；按图分组、缓存全图特征），写 image/query 预测表 + manifest；`--provider expert|cluster` 消费预测表；**P-A per-expert composite / P-B cluster**；`--r-source oracle|slm`（SLM 只用契约合法 R；缺 id/非法单列，不静默回退）；val-test 仅 `--final`；per-question 落盘（P-A 写 `per_question_pa.jsonl`，单 provider/P-B 写 `per_question.jsonl`）。smoke（4 个 1 步 small checkpoint，C mock，val-dev 8 题）：P-A `per_expert_composite=0.1875`、P-B `0.125`（**仅 pipeline smoke，不是模型成绩**）；不读 GT 补洞；val-test 未运行（仅守卫测试）。**真实 checkpoint dump→P-A/P-B；GT oracle val-dev 仍 41,086/41,086**。
- **task-13（research-docs，E6）**：`src/adtl/analysis/{stats,aggregate,ablation}.py`、`scripts/analyze_results.py`、`scripts/run_ablations.py`、`tests/test_analysis_*.py`（38 passed）、`docs/18`、`results/e6-smoke/**`。Stats：paired bootstrap CI、sign-flip permutation、Wilcoxon、Holm、d_z/相对差、缺失/并列处理；aggregate 兼容 E3/E4/E5 真实 schema 与 per-question，`--final-mode exclude|separate|only`、smoke/oracle/final 排除；ablation：**main/smoke profile**（默认 main）、239 entries、main 234 ready / 0 blocked / 5 pending（`pending-*` 无 command），E3/E4/E2-capacity 命令全带 main flags（E3 probe 256/state 128/kd 100/batch 16/eval 512/episode-seed；E4 额外 episodes 32/eval 4/hidden 32 等）；所有 E4 带 `--export-plan`；**E4 output-dir 路径已按实测修正**；E5 final 使用 `predictions-valtest/`；`--profile smoke` 保留。**统计功效**：3 seeds 双侧 sign-flip 最小 p=0.25、5 seeds 0.0625；E3/E4 per-seed 检验仅描述性/CI，主推断以 E5 per-question 或扩 seed 为准。合成输入与真实 smoke 读取均 exit 0；未执行真实 GPU 消融。
- **Lead 集成**：`build_query_spec` 提为公开（`e5/program_executor.py`，原私有方法委托；30 旧 E5 测试通过）；`src/adtl/pool.py` + `scripts/make_expert_pool.py`（专家池 manifest 构建/校验；4 测试）；`scripts/run_e1_pool.py`（12 节点 E1 批量 + 续跑 + pool）；`scripts/finalize_main_pool.py`（E4 plan → E3 plan-file → `e5-main-seed*` 池；本地 smoke 通过）；`scripts/run_pipeline.py` + `configs/pipeline/gpu_mvp.yaml`（113 jobs，val-dev；E1→E2 gate→E3→E4→finalize→E5 main/none/countset/SLM→分析）+ `gpu_final.yaml`（val-test final）；`tests/test_pipeline_configs.py`、`tests/test_expert_pool_manifest.py`；`docs/19`（上云 runbook）；docs/12 定稿（1×48GB 建议 + 2026-12-18 公开价格快照 + 分期预算）；README/AGENTS/SPEC/docs/05/07/PROGRESS 同步；`env/requirements-cloud-train.txt` 补 `ijson==3.6.0`（112 pins；仅 verify_datasets 用），env/README/REPORT 更新。
- **本地全链路联调**：E4 导出 `results/e4-smoke/topology/plan.json` → E3 `--plan-file` 蒸馏（`results/e3-smoke/lead-e4-plan-chain/`，保存 4 个 checkpoint + pool）→ E5 dump 4 专家（val-dev 8 题）→ P-A/P-B（`results/e5-smoke/lead-chain/pa_pb/`；`smoke=true`、`run_label=lead_chain`；P-A 0.2917、P-B 0.125，仅接口联调）。E4 small 池 plan-file→E3 已由 train-core/env-setup 也核对。
- **本地测试**：`pytest -q` **157 passed**（最新本地运行 38.81s；`logs/lead-pytest-final.log`，exit 0；含 E1–E6、pool、pipeline 配置测试）；`verify_models.py` 仍 all_complete=true；**所有本地测试均为 CPU；没有 GPU/val-test 结果**。
- **E6 matrix 现状**：239 entries（main profile；seeds 0,1,2；core 230 / optional 4 / pending 5；`E4-exhaustive-reduced-*` 3 个 + `Optional-E1-seed-robustness`）；5 项 pending：one-to-one matching、edge direction、heterogeneity、perception front-end、data OOD。**E1 固定 seed0**（下游 seeds 0-2 体现 support/probe/controller 随机性）；E1 seed 稳健性为 optional。

### 仍未验证（租卡后按 docs/19）

- GPU/CUDA 环境、真实 C 三档加载/前向/训练；E1 完整 12 节点训练与 E2 容量 gate 真实结果；真实 medium 池上的 E3/E4/E5；E4 RL 必要性；E6 真实消融（B/T、connectivity、reuse、support/probe/kd、K 扫描、heterogeneity）与统计显著性；val-test 最终结果；SLM 全量解析质量与 steps→program 编译；12 节点 RL（未支持）；`--direction`/匹配放宽/检测器前端/CoGenT OOD。
- 云端预估：docs/12 §6 建议 1×48GB（A6000/L40S 或 A100 40GB），首轮 20–30 GPU-h pilot；MVP 70–200 GPU-h、完整 150–400 GPU-h（待 pilot 校准）。**等用户提供云厂商/实例/预算/上传通道后启动。**

### 关键判断/待用户确认

- 数据集已锁定，不再改；本地代码已就绪，可开始租卡。
- 需要用户确认：云厂商与实例、预算/租期、是否有 48GB 卡、数据/环境上传通道；以及 E1 默认 scope（A/D/B-small full；B-medium/large、C adapter）与 E4 main profile（episodes 32 等）是否按 pilot 结果调整。
- **不要写“GPU 已跑通/全流程已跑完”**；P0（主终点/连通集/预算口径/边方向/RL 必要性）仍未完全定，E4 的 RL 结果出来后再做方法决策。

## 2026-12-19 云端结果、停止 E4 与理论可行性复盘（用户已停实例）

> 说明：以下为当时状态。2026-12-19 稍后用户重新开机并授权 v1 真实 KD gate；最新路线与证据见文末“2026-12-19 路线记录”和 [docs/26](docs/26_v1真实KD验证与两阶段论文路线_2026-12-19.md)。

- **云端 4090 实测（2026-12-18/19）**：Gate 0 ✅；E1 12/12（5h13m；A/B/C 接近天花板，D count .5341–.6250，`docs/13 §13.4`）；E2 capacity 18/18 但 **invalid/inconclusive**（A ceiling；D teacher .5909 < student .6250；纯 probe KD 后 D 降到 .227–.375）；E2-K4 3/3（Δacc +4.7~+11.7）；E3 21/21（3h06m；path/chain .5494±.0030、star .6385±.0051、cycle .6443±.0024、random .6332±.0428、complete .6852±.0064 unbounded；E6 Analyze-E3 3-seed p=.25，Holm=1.0，仅描述性）；E4 主 profile pilot 停止（修 no_grad/device 两 bug 后，4 个 PPO episodes >8.8min 无 update；24 jobs 预算/工期不可行）；旧流程 E5/Finalize/val-test 未跑（v1 E5 另见 docs/26）。详见 [docs/20](docs/20_云端GPU实测报告_2026-12-18.md) 与 [docs/13 §13.6–13.7](docs/13_训练管线E1E2.md)。
- **用户已停掉云实例**：2026-12-19；GPU 不再空转计费，未启动新 GPU 任务。
- **理论可行性复盘（无 GPU）**：[docs/21](docs/21_理论可行性与claim复盘.md)。三项关键修正：
  1. E2 不是容量命题的否证，而是有效测试条件不成立（invalid/inconclusive）；
  2. E3 的 path/chain 实际计划只执行 2 个有边轮次、R3/R4 为空、未复用旧边，且 star 中心固定为 A-color（能力分配混淆）；因此不能写成“预注册 path 假设已被否证”，应降级为 one-shot path/chain 的描述性结果；边数、有效轮次、path=chain 同构、E3 mean 与 E5 主终点不衔接、3 seeds 功效不足均需控制；
  3. E4 的 RL 必要性未成立：4 节点动作空间小、强搜索先验强、需 ≥5 seeds（docs/04 §9、docs/17 §9），而本轮只编排 3 seeds；成本模型与 E4 计时 pilot 排期过晚。E4 当前无 metrics/plan。
- **结论**：课程汇报可诚实交付“系统 + E1/E2-K4/E3 描述性结果 + 无效/负结果诊断”；按 NeurIPS/ICLR 标准尚无成立的主 claim。旧 A/B/C 暂不适用；下一步先决定“课程汇报收尾”还是“顶会重构”，若继续须先补预注册、有效性和成本判据；**未经用户确认不启动新 GPU 任务，不读 val-test，不改已锁定数据**。

## 2026-12-19 目标与建模更新（用户确认：单目标、单向汇聚、控制器选人）

- **用户澄清并确认**（2026-12-19 对话）：
  - 研究目标不是“每个代表都掌握四种能力”，也不是全部 12 人；**一次任务只要至少一个参与专家掌握全部所需能力并解题即可**。
  - 教学改为**单向**（teacher→student），最终目标为**向目标汇聚**；原始 PPT 的双向箭头与 docs/02 的 G4、双向默认不再作为主线。
  - 控制器除“连接方式”外，还要**从每组中选谁参与**；并按单目标事实选择目标解题者（本页模型基准）。
- **新权威模型**：[docs/22 单向汇聚系统建模与 GNN 图表示](docs/22_单向汇聚系统建模与GNN图表示.md)。
  - 任务 \(t\) 需要 \(R(t)\)；每组选 1 人，目标 \(v^\star\in S(t)\)；目标-rooted 汇聚 DAG（最小为 in-arborescence）；每轮有向匹配；边预算 \(B\) 按不同有向边默认；能力沿 teacher→student 传播；目标掌握 \(R(t)\) 即成功，其他参与专家不必全知。
  - 理想集合传播与真实有损 KD 分离；GNN 用任务/组/专家选人图 + 选中专家有向执行图（节点能力/准确率、目标/角色、边使用/成本特征；动作=选人+目标+有向匹配；掩码=匹配/预算/无环/目标可达）。
  - 4 节点基准：\(B=3\)、\(T=2\) 可做到一个目标专家全会（如 Alice→Amy、Sam→Mike、Mike→Amy，目标 Amy）；不需要第 3 轮，也不要求所有代表 all4。
  - GNN/RL 必要性仍待验证；现有 E3/E4 是固定 medium 代表 + 双向 + 无目标，**不符合新模型，不能作为新模型证据**。
- **已同步**：docs/02（覆盖 G4/双向/固定代表）、docs/19（新模型先读）、docs/20、docs/21（旧结论按 G4 历史化）、AGENTS、README 已加目标更新与 docs/22 指针；**未改数据，未跑 GPU/val-test，未重新实现新模型**。

## 2026-12-19 系统总览文档（节点/边模型与流程）

- 新增 [docs/23 系统总览：节点模型、边模型与单向汇聚流程](docs/23_系统总览_节点边模型与流程.md)。
  - 把节点模型（选人图 target-first、目标/组员头、执行节点状态）和边模型（有向候选边、能力差、边头打分、净权重与匹配）合并成一份精简说明；明确节点权重是目标/组员 logit，执行阶段无独立节点动作，边权重是教学收益减成本。
  - 覆盖完整流程：任务 \(R(t)\) → 选人/选目标 → 每轮有向匹配 → KD 更新 → 目标成功/准确率 → 终局奖励训练；含约束、A1–A7 基准假设、四人例子和模型/现有实验的边界。
  - 本页是模型文档，**不产生新实验、不运行 GPU**；仍按现有结论：E2 invalid，E3/E4 为旧设定结果，不能验证本模型。
- 索引已同步：docs/22 顶部加上 docs/23 导读指针；README、AGENTS 的 docs 索引加入 23。

## 2026-12-19 综合任务识别可视化（旧 E3 示例，非新模型）

- 新增 [综合任务识别示例图](docs/figures/composite_task_example_e3_complete_A_medium.png) 与 [manifest](docs/figures/composite_task_example_e3_complete_A_medium.json)；脚本 `scripts/plot_composite_example.py`。
  - 来源：旧 E3 complete、seed 0 的 `A-color-medium` 单专家；用其自己的四个头，在 val-dev image 0 / question val:3（R(t)=color+shape+spatial+count）上回答正确（场景题答 `yes`，gold `yes`）。
  - 图里对象级 color/shape 预测来自 checkpoint，空间关系来自空间头；R(t) 与 size 为 oracle 上下文，box 为 derived 近似框。
  - **明确标注为旧 E3 设定的 selected illustrative example**：不是新单目标模型结果，不是随机样本或性能估计；新模型尚未训练，无对应图。
  - 本次只做 CPU 小样本推理与可视化，没有新训练、没有 GPU、没有 val-test。

## 2026-12-19 V1 路线冻结与首轮本地结构测试

- **用户确认**：先冻结路线，然后开始测试。冻结记录与测试说明见 [docs/24](docs/24_v1路线冻结与首轮结构化测试.md)。
  - v1 冻结：A1–A7、target-first、开始时显式选定目标、跨任务研究范围；成功只看目标 \(v^\star\) 掌握 \(R(t)\) 并解出综合任务；不要求其他专家 all4。
  - 未冻结：GNN 网络结构/训练算法、真实 KD 接入、GPU 预算与 seed 数；明确不在本轮启动 GPU。
- **新增实现**：`src/adtl/single_target/`（`pool.py`, `selection.py`, `env.py`, `search.py`）；新增 [smoke 脚本](scripts/run_single_target_smoke.py)、[测试](tests/test_single_target_search.py) 与 [结构摘要](results/v1-structural-smoke/summary.md)。
  - target-first 选择数：r=1/2/3/4 分别为 3/18/81/324；四节点 Amy 例与 Mike 变体通过有向计划校验。
  - 穷举结构搜索：all4 在 \(B=3,T=2\) 下 324/324 可行；\(B=2,T=2\) 与 \(B=3,T=1\) 均为 0/324；r3@B=2,T=2 为 81/81；r2@B=1,T=1 为 18/18。
  - **关键观察**：理想结构层对 target/scale 没有选择区分度（all4 的 324 个选择全可行）；选择学习的信号必须来自真实 KD/异质准确率与成本。首轮验证了冻结契约和搜索基线，不验证 GNN 学习。
- **测试**：新增 24 个单测通过；全量本地 pytest **185 passed, 83.90s**（日志 `logs/v1-full-pytest.log`）；无 GPU、无 val-test、无真实 KD/GNN 训练。
- **索引已同步**：docs/22/23 标注 v1 冻结；docs/24、README、AGENTS 的 docs 索引加入 24。

## 2026-12-19 V1 图论基线与真实 KD 适配层（本地；无 GPU）

- **用户确认**：调整目标，开始做；沿用 docs/24 冻结路线。目标改为本地完成图论基线与真实 KD 适配层、合成权重机制测试，并准备短时 GPU 真实-KD gate；**不开 GPU、不读 val-test、不训练 GNN**。详见 [docs/25](docs/25_v1图论基线与真实KD接口_本地验证.md)。
- **新增图论原语**：`src/adtl/single_target/graph.py`：Edmonds/Chu–Liu（networkx）最大汇聚树、4 节点等小型树枚举、树的时间调度（子先于父、无同轮接力、目标不教）、每轮最大权有向匹配解码。`baselines.py`：target-first + 汇聚树的 `exact_schedulable` / `edmonds` 图基线；已确认 current scale 下 group Steiner 选人层为精确枚举。
- **合成异质 transfer**：`synthetic.py` + `scripts/run_single_target_graph_smoke.py`。all4、B=3、T=2、30 seeds（synthetic：native U(0.60,0.90)、gain U(0.50,0.95)、threshold 0.5）：
  - 图基线（精确可调度树）30/30 返回合法计划，目标成功 **15/30**，平均目标效用 **0.670591**；
  - Edmonds 树+调度 30/30，目标成功 15/30，平均目标效用 0.663332；
  - 合成 oracle（B=r-1 树）30/30 成功，平均效用 **0.718315**；
  - 图基线结构与 oracle 完全相同 3/30；效用差 0.047724。
  - **只是合成机制测试，不是真实 KD、不是 GNN 必要性证据。**
- **真实 KD 适配层**：`real_kd.py`（`RealKDSingleTargetEnv` + `prepare_real_kd_samples`）复用 `adtl.topology.ops.kd_transfer`，保持 v1 有向匹配、目标不教、轮初 known 快照/无同轮接力、预算/无环约束；按轮重测学生 accuracy 和 known。`target_success` 为本轮**能力准确率阈值代理**，不是 E5 综合任务；`meta-train`/`val-dev` 才允许，val-test 由守卫拒绝。
- **本地 mock 真实-KD smoke**：`results/v1-real-kd-mock-smoke/`（4 个 mock-backbone、target D-count-small、K=1 support、2 state/probe、all4、B=3/T=2）：4 次 KD transfer，KD 墙钟约 3.1s（CPU mock；多次运行约 3–4s），target proxy 失败；**target 初始 shape 1.0 被弱教师降到 0.0，暴露“native 初始视为 known vs 按准确率阈值确定 known”的开放实现选择**；脚本会记录 native 精度 warning。明确标注 mock，不作为论文结果。
- **测试**：新增 29 个 v1 测试（graph 19、baseline/synthetic 7、real KD 3）；v1 共 **53 passed**；全量本地 pytest **214 passed, 112.57s**（`logs/v1-graph-full-pytest.log`）。**无 GPU、无 val-test、无真实 E1 权重 KD、无 GNN 训练**。
- **索引同步**：docs/22/23/24 加 docs/25 后续指针；README、AGENTS、PROGRESS 更新；未改数据口径/旧 E3/E4 实现。
- **下一步**：按 docs/25 §6，先做短时 GPU 真实-KD 接口 gate（native 精度检查；一个合法计划；记录 target 初始/最终 accuracy、KD loss、耗时；不训练 GNN、不碰 val-test）；gate 通过后再测 transfer gain、评估更强 per-capability 图基线，最后再冻结/实现 GNN。**未经用户确认不启动 GPU。**

## 2026-12-19 路线记录：真实 KD gate 与两阶段研究路线

- **用户指示**：“先将刚才我们定下来的路线记下来，然后一步步做，踏实，一步一个脚印。” 新增单一记录 [docs/26](docs/26_v1真实KD验证与两阶段论文路线_2026-12-19.md)，并同步 README/AGENTS 的当前状态与索引。
- **两阶段路线**：
  - 第一阶段（当前重点）：v1 单向汇聚建模 + 精确图优化（Edmonds/枚举/时序调度）+ 启发式/图基线；先做完整“结构理论 + 精确规划 + 真实 KD 验证”，即使 GNN 不成功也必须独立成立。
  - 第二阶段（条件性，后置）：真实 KD 的迁移增益未知/昂贵/带噪且存在关系结构；GNN 预测可迁移性，图解码器保证计划合法；公平对照 pairwise/MLP、bandit/贝叶斯、自适应贪心、oracle 增益规划器。不靠人为加约束/削弱基线来制造 GNN 优势；不把“端到端穿过真实 KD 内循环”作为当前目标。
  - 候选结构命题 \(T^*(r)=\lceil\log_2 r\rceil\)（v1 规则 + 每轮匹配/同轮不中继/目标不教/边传全部已知；\(B\ge r-1\)，\(B=r-1\) 可达）已用构造检查 \(r=2\ldots16\)，**尚未查文献、未正式证明，不宣称新定理**；\(r=4,T^*=2\)，324 个 target-first 选择结构上全可行，纯拓扑无 selection signal。
- **真实 KD gate 当前证据（截至 20:13 CST）**：已完成 **30 个真实 E1 权重 run**，**7 success**。16 个短 KD run 全部失败；14 个强 KD run 中 7 个成功：meta-train seed0 D04/D06、val-dev seed0 D04、val-dev seed1 D04/D06、all-small D04/D06；失败为 D06 val-dev seed0、D01/A06 各 seed0/1/2。强 KD 设置 K=16、100 步、probe 64、state 32、head scope；除 all-small（small 节点、目标 D-count-small）与 A06（目标 A-color-large）外，目标均为 D-count-large；D01/A06 多 seed 已收尾，4 个 run 全部 exit 0，D01/A06 各 3 个 seed 均失败。成功均为能力阈值代理，**不是 GNN**；E5 首轮开发结果已出。**E5 head 主协议：target-alone 20.40% → D04 val-dev s0 37.25%，但 all4 37.19%→37.19% 不变；提升全部来自不含 count 的题（0.51%→39.14%）；set 诊断另报（7.81%→54.64%）。** clean D04 meta E5 已完成（19:25 CST）：head 37.25%，target 权重与 D04 valdev s0 完全相同（282 tensor max abs diff=0），E5 预测 41,086 条逐题相同；**count-transfer A06 S300 已完成且失败（count 仍 .28125；19:48 CST）；B04 S300 已完成且失败（count .40625，color .09375，target_success=false；20:13 CST）**；详见 [docs/26](docs/26_v1真实KD验证与两阶段论文路线_2026-12-19.md) §3.5。
  - 失败初步观察：D06 val-dev seed0 失败、seed1 成功（seed/计划敏感性）；D01 的 A→B color 迁移失败导致 D 最终 color .156；A06 最终 count .312；均需多 seed 复现。
  - 证据见 [docs/26](docs/26_v1真实KD验证与两阶段论文路线_2026-12-19.md) §3.1（14 个强 KD run 的 summary 链接）；本轮新增：[D04 all-small](results/v1-real-kd-gate-20261219-small-D04_K16_S100/summary.md)、[D06 all-small](results/v1-real-kd-gate-20261219-small-D06_K16_S100/summary.md)、[D01 control](results/v1-real-kd-gate-20261219-ctrl-D01_K16_S100/summary.md)、[A06 control](results/v1-real-kd-gate-20261219-ctrl-A06_K16_S100/summary.md)、[D04 val-dev s1](results/v1-real-kd-gate-20261219-valdev-D04_s1/summary.md)、[D06 val-dev s1](results/v1-real-kd-gate-20261219-valdev-D06_s1/summary.md)、[D01 s1](results/v1-real-kd-gate-20261219-ctrl-D01_s1_K16_S100/summary.md)、[D01 s2](results/v1-real-kd-gate-20261219-ctrl-D01_s2_K16_S100/summary.md)、[A06 s1](results/v1-real-kd-gate-20261219-ctrl-A06_s1_K16_S100/summary.md)、[A06 s2](results/v1-real-kd-gate-20261219-ctrl-A06_s2_K16_S100/summary.md)。
- **下一步**：按 docs/26 第 4 节：多 seed 批已完成；E5 baseline、D04 val-dev s0 quick 与 clean D04 meta E5 均已完成（clean 37.25%）→ **count-transfer A06 S300 失败；B04 S300 也失败** → 程序化整理 → 补多目标/容量对照 → 文献核查/理论定稿 → 第一阶段收口 → 再决定 GNN 第二阶段。**不跳过第一阶段、不先开 GNN/大扫、不读取 val-test、不改数据口径。**




## 2026-12-19 21:55 卡点定位、adapter 修复与理论/文献核查

- **adapter no-op 根因与修复**：`HFAutoBackbone` 的 adapter site 发现漏了 transformers 5.16 ViT 的 `model.layers`，A/B/D ViT-large 的 `adapters=0`；A06 S300 adapter 探针实际只做了 head，目标 checkpoint 282 keys、无 adapter。已补 `("layers",)` 并让 `load_checkpoint` 兼容旧的无 adapter checkpoint（零初始化 adapter 保持恒等）；回归测试 `tests/test_adapter_compat.py`。云端 CPU 验证 A/D-large 装上 4 个 adapter（adapter trainable 1,183,488）、旧 282-key checkpoint 可加载、前向正常。本地全量 pytest **220 passed**（`logs/adapter-fix-full-pytest.log`）。尚未重跑 GPU adapter 探针。
- **full-b4 缺 count transfer 根因**：`final_state` 显示 D 在第 2 轮前 count 从 native .8125 被 full-scope 的 B→D shape KD 抹到 .28125，D 的 known 只剩 spatial；所以 D→A 只能传 spatial，并非计划未派发 count 边。full-scope 的灾难性遗忘须记录；仍需 adapter-scope 的干净容量检验。
- **理论证明**：[docs/27](docs/27_结构命题证明_2026-12-19.md) 完成 T*(r)=ceil(log2 r) 的严格证明：下界用全图最大集合每轮至多翻倍（并给出逐节点翻倍反例）、上界用二进制分包/时间反转构造、B>=r-1 最小性、r=1 边界；r=2..16 构造检查 + r=2..5 穷举（`temp_work/v1-gpu-gate/theory_agent/`）。结论是模型命题，真实 KD 不保证。
- **文献核查**：[docs/28](docs/28_汇聚轮数文献核查_2026-12-19.md) 完成；核实 b(K_n)=ceil(log2 n) 为经典完全图 telephone broadcast 时间（Fraigniaud & Harutyunyan 2025, arXiv:2503.04511 §1.1；Tale 2024 下界），v1 target-only gather 为其时间反转对偶，B=r-1 为广播树/生成树边下界；all-to-all gossip 是不同问题。**结论：T*/B 不是新定理，不能列为论文主要理论贡献；论文定位为系统建模 + 精确规划 + 真实 KD 验证（含阴性结果）。**
- **当前状态**：无 GPU 任务；未读 val-test；下一步先做一次修复后的最小 adapter-scope count-transfer 探针，再决定补多目标/容量对照或收缩 claim。
- **adapter-fixed 复测（2026-12-19 22:00–22:07 CST）**：启动后约 7 分钟因账户余额/预算被主动终止（rc=143），未产生 summary 或 target checkpoint；仅 partial log。GPU 已释放；实例本身仍需在云控制台关机。**没有新的 adapter 容量结论。**
