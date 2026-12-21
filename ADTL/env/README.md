# ADTL 环境使用说明（README）

> 维护：env-setup（task-3）· 2026-12-17  
> 精确版本、命令输出、坑与未验证项见 [REPORT.md](REPORT.md)。本文只讲"怎么用、为什么这么分"。

## 一句话

**本地 `.venv` = CPU 冒烟 / 小模型推理；云 GPU 用三套互不混用的 venv = 旧资产基线（main/relsgg）+ 新 12 节点训练（train）。**  
四套环境的 torch / transformers / numpy 组合不同，**不要把一套的包装进另一套**。

| 环境 | 位置 | 用来做什么 | 关键版本（精确） | 现在验证到哪一步 |
| --- | --- | --- | --- | --- |
| 本地 `.venv` | `ADTL/.venv` | CPU 冒烟；A 组 3 个、B 组 3 个、CountGD++（纯 PyTorch fallback）、Qwen2.5 2 个、研究栈 | torch 2.2.2 / torchvision 0.17.2 / transformers 4.49.0 / numpy 1.26.4 | **已建好并实测**（见 REPORT §4） |
| 云 main `.venv-cloud` | 云上 `ADTL/.venv-cloud` | **旧资产/旧 D 参考**：A/B/SLM、CountGD++、libreyolo、count-anything | torch 2.13.0+cu129 / torchvision 0.28.0+cu129 / transformers 4.49.0 / numpy 1.26.4 | 仅 wheel 存在性 + Linux 依赖解析；**未在 GPU 实测** |
| 云 relsgg `.venv-cloud-relsgg` | 云上 `ADTL/.venv-cloud-relsgg` | **旧 C 组完整模型**（relsgg 代码 + DINOv3 骨干，AGPL） | torch 2.13.0+cu129 / torchvision 0.28.0+cu129 / transformers 5.14.1 / numpy 2.5.1 | 仅 wheel 存在性 + Linux 依赖解析；**未在 GPU 实测** |
| 云 train `.venv-train`（**新**） | 云上 `ADTL/.venv-train` | **新 12 节点训练主环境**：A/B/D（timm+transformers）、C（仅 DINOv3 视觉 backbone）、Qwen2.5、peft/trl、GNN、SB3 | torch 2.13.0+cu129 / torchvision 0.28.0+cu129 / transformers 5.16.1 / numpy 2.5.1 | 仅 wheel 存在性 + Linux 依赖解析 + 静态/键名核对；**未在 GPU 实测** |

> **为什么分三套云 venv**（2026-12-17 晚用户确认新 12 节点方案后）：
> - `main`（transformers 4.49.0 / numpy 1.26.4）：CountGD++ 要求 `transformers<4.50`；旧资产/旧 D 参考基线；
> - `relsgg`（transformers 5.14.1 / numpy 2.5.1）：旧 C 组 3 个完整 relsgg 模型（含 AGPL relsgg 代码）；
> - `train`（transformers 5.16.1 / numpy 2.5.1 + 训练栈）：新 12 节点训练主环境。C 只复用 relsgg 视觉 backbone
>   （**不装 relsgg 代码**），A/B/D 用 timm/transformers；CountGD++/FOMO/count-anything 不再是节点。
> - 新训练/主实验请用 `train`；旧 main/relsgg 保留给旧资产/外部基线。本地 `.venv` 仍是 torch 2.2.2 的冒烟环境。

## 本地怎么用（Intel mac，本机）

```bash
cd ADTL
source scripts/env/env.sh          # 必须！把 UV/PIP/HF/MODELSCOPE/XDG/TORCH 缓存全指向 ADTL/.cache
source .venv/bin/activate

# 一键冒烟（import + B 组三档前向 + Qwen tokenizer），约 20–40s
python scripts/env/smoke_test.py
python scripts/env/smoke_test.py --generate     # 再加 Qwen2.5-0.5B 贪心生成（约 5s）
python scripts/env/smoke_test.py --countgd      # 追加 CountGD++ CPU 前向（已实测：加载 4.0s、前向 33.2s）

# 也可以单跑
python scripts/env/verify_env.py                # 纯 import + torch/transformers 可用性
python scripts/env/verify_env.py --models       # + B-small 前向 + Qwen tokenizer
python scripts/env/smoke_local_models.py        # B 三档 + Qwen 1.5B/0.5B tokenizer
python scripts/env/smoke_a_group.py             # A 组三档（timm small/medium + ViT-base）
python scripts/env/smoke_research_stack.py      # datasets/GNN/SB3/peft/onnx 最小冒烟
```

注意：
- **不要用系统 `python3`** 跑模型。系统里是 torch 2.2.2 + transformers 5.12.1，import transformers 会报
  "PyTorch was not found"（5.x 需要 torch≥2.4）。本机一切模型命令都用 `ADTL/.venv/bin/python`。
- **不要 `--system-site-packages`**。本项目环境完全隔离（本机实测无需该退路，因为 torch 2.2.2 mac wheel 可装）。
- 沙箱禁止写 home，所以 `source scripts/env/env.sh` 是必需的；否则 HF/datasets 会尝试写 `~/.cache` 报
  `Operation not permitted`。模型脚本自身也会 `setdefault` 这些变量，但建议统一 source。
- 从零重建本地环境（万一 `.venv` 坏了）：
  ```bash
  source scripts/env/env.sh
  uv venv --python /usr/local/bin/python3 --seed .venv
  uv pip install --python .venv/bin/python --index-url https://pypi.org/simple -r env/requirements-local.txt
  ```
  （本机 pip 默认配置指向清华源；`requirements-local.txt` 里有 2026 年版本号，清华可能滞后，优先用 pypi.org。）

本地**能**加载：A-color 小/中/大（通用骨干，需微调）、B-shape 小/中/大、CountGD++（transformers<4.50；纯 PyTorch deformable-attention fallback，已实测加载+CPU 前向）、Qwen2.5-1.5B/0.5B（tokenizer + fp32 生成）。  
本地**不能**加载：C-spatial 3 个（relsgg 需 torch≥2.4 + transformers 5.x）、D-count 小（libreyolo 1.8.0 需
torch≥2.4）、D-count 大（vendored SAM3 顶层 `import triton`、`decord` 无 py3.12 mac wheel）。原因与证据见 REPORT §5、`third_party/LOADING.md`。

## 云上怎么用（Linux x86_64 + NVIDIA GPU）

### 0. 前置检查

- 系统：Linux x86_64、NVIDIA GPU + 驱动、`python3.12`（含 venv）、网络可访问 PyPI 与
  `download.pytorch.org`（CUDA wheel 只能来自这里）。
- 驱动与 profile 的对应（参考值，以 NVIDIA 官方为准；**未在真实 GPU 验证**）：

  | profile | torch / torchvision | torch index | 建议驱动 | 能装 relsgg / train |
  | --- | --- | --- | --- | --- |
  | `cu129`（默认） | 2.13.0+cu129 / 0.28.0+cu129 | `https://download.pytorch.org/whl/cu129` | ≥ 575 | ✅ / ✅ |
  | `cu126` | 2.13.0+cu126 / 0.28.0+cu126 | `.../whl/cu126` | ≥ 560 | ✅ / ✅ |
  | `cu130` | 2.13.0+cu130 / 0.28.0+cu130 | `.../whl/cu130` | ≥ 580 | ✅ / ✅ |
  | `cu124` | 2.5.1+cu124 / 0.20.1+cu124（老驱动退路） | `.../whl/cu124` | ≥ 550 | ❌（torch≠2.13） / ❌ |
  | `cu121` | 2.5.1+cu121 / 0.20.1+cu121（更老退路） | `.../whl/cu121` | ≥ 525 | ❌ / ❌ |
  | `cpu` | 2.13.0+cpu / 0.28.0+cpu | `.../whl/cpu` | — | ✅（很慢） / ✅（很慢） |

  为什么默认 `cu129` 而不是 `cu124`：torch 2.13.0（relsgg 上游钉的版本；新 train 环境也按 2.13 准备）**没有 cu124/cu128 wheel**；
  实测可用的索引是 cu126 / cu129 / cu130（见 REPORT §6）。若驱动只到 CUDA 12.4/12.1，可先只装旧 main 环境
  （`--cuda cu124 --target main`，torch 2.5.1，满足 libreyolo/count-anything/CountGD++，但**不能**装 relsgg 的 DINOv3 或新 train）。
- 磁盘：旧方案建议 ≥ 30GB；**新方案另需训练数据/产物**（docs/12：≥200GB、建议 250GB；环境本身约 10GB 量级）。
- 先同步整个仓库（`models/`、`datasets/`、`third_party/`、`env/` 都要在）。本机 `.venv` 是 mac 二进制，**不要拷到 Linux 用**。

### 1. 安装（只装依赖，不训练）

```bash
cd ADTL
# ★ 新 12 节点训练（2026-12-17 晚确认的新方案）：装 .venv-train
bash env/setup_cloud.sh --target train     # 只装 train（.venv-train）；装完自动做 import/CUDA 检查
bash env/setup_cloud.sh --target all       # main + relsgg + train 三个 venv 都装
# 旧资产/旧 D 基线（默认 target 仍是 main，兼容旧文档）
bash env/setup_cloud.sh                    # 默认：只装旧 main（.venv-cloud）
bash env/setup_cloud.sh --target relsgg    # 旧 C 组完整 relsgg 环境（.venv-cloud-relsgg）
```

脚本会做什么：
1. 检查 `nvidia-smi` 与驱动版本（没有 GPU 会直接报错并提示用 `--cpu`；**不会**在无 GPU 机器上偷装 CUDA 版）；
2. 建 venv、装 pip、先装 `torch==2.13.0+cu129` / `torchvision==0.28.0+cu129`（来自 PyTorch 官方 index），
   再装 `requirements-cloud-main.txt` / `requirements-cloud-relsgg.txt` / `requirements-cloud-train.txt` 里的其余精确钉子；
3. main：`pip install --no-deps libreyolo==1.8.0`（避免它拉 `opencv-python` 与 `opencv-python-headless` 冲突）；
4. relsgg：`pip install --no-deps -e third_party/RelateAnything`（避免上游 `~=` 钉把 torch/numpy 升级）；
   train：**不装 relsgg / libreyolo / CountGD++**（新方案 C 只用视觉 backbone，旧 D 只是外部基线）；
5. 做 import + `torch.cuda.is_available()` + CUDA 小矩阵乘检查（`cuda` 版 torch 不可用会退出码 2；import 失败退出码 3）；
6. **结束，不启动任何训练/蒸馏**。

其它参数：`--cuda cu126|cu130|cu124|cu121|cpu`、`--torch-version X --torchvision-version Y`（必须成对）、
`--with-extra`（额外装 `env/requirements-extra.txt`，一般不需要，主体已并入 main）、`--no-libreyolo`、
`--no-relsgg-pkg`、`--venv-main PATH`、`--venv-relsgg PATH`、`--venv-train PATH`、`--skip-verify`、`--dry-run`、`--help`。

> 脚本当前只在 mac 上做过 `bash -n` 与 `--dry-run`（含伪造 `nvidia-smi` 的 cu129 分支推演，见 `logs/setup-cloud-dryrun-*.log`、`logs/env-train-dryrun-*.log`）；
> **没有在真实 GPU 上运行过**。第一次上云请把完整输出留在 `logs/`。
> 注意：train/relsgg 只支持 torch 2.13 的 profile（cu129/cu126/cu130/cpu）；cu124/cu121 仅 `--target main`。

### 2. 安装后

- 激活：`source .venv-train/bin/activate`（**新 12 节点训练**）、`source .venv-cloud/bin/activate`（旧资产/旧 D 基线）、
  `source .venv-cloud-relsgg/bin/activate`（旧 C 完整模型）。
- 自检：安装脚本已自动检查；重跑 `bash env/setup_cloud.sh --target ...` 会复用 venv 并重新检查（幂等，已满足的包不会重下）。
- **新训练环境上云第一件事**：跑模型加载路径探针（见下节「新 12 节点训练环境」）。
- 旧资产加载片段见 `third_party/LOADING.md`；新方案训练顺序见 `docs/12_云GPU选型与训练环境建议.md`（与 docs/10/11）。
- 训练/评估顺序（旧版，部分被 docs/12 更新）见 `docs/07_云算力交接清单.md`。

### 3. 不想用脚本？手动三条命令

```bash
# train（新 12 节点训练；pypi + cu129 extra index）
python3.12 -m venv .venv-train && source .venv-train/bin/activate
pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu129 \
    torch==2.13.0+cu129 torchvision==0.28.0+cu129
pip install --index-url https://pypi.org/simple -r env/requirements-cloud-train.txt

# main（旧资产/CountGD++ 基线）
python3.12 -m venv .venv-cloud && source .venv-cloud/bin/activate
pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu129 \
    torch==2.13.0+cu129 torchvision==0.28.0+cu129
pip install --index-url https://pypi.org/simple -r env/requirements-cloud-main.txt
pip install --no-deps libreyolo==1.8.0

# relsgg（旧 C 完整模型）
python3.12 -m venv .venv-cloud-relsgg && source .venv-cloud-relsgg/bin/activate
pip install --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu129 \
    torch==2.13.0+cu129 torchvision==0.28.0+cu129
pip install --index-url https://pypi.org/simple -r env/requirements-cloud-relsgg.txt
pip install --no-deps -e third_party/RelateAnything
```

注意 `requirements-cloud-*.txt` 文件头自带 `--extra-index-url`，直接 `pip install -r` 也能找到 CUDA 版 torch；
但换 CUDA tag / torch 版本时，文件里与 torch 耦合的传递依赖（`sympy/triton/nvidia-*/cuda-*`）需要交给所选
torch 决定——脚本会在非默认 profile 时自动放开这些钉子，手动装时请删掉对应行（train 的 `libreyolo` 不装）。

## 新 12 节点训练环境（train，2026-12-17 晚新增）

> 依据 `docs/10_模型复用统一接口与数据方案.md`（新 12 节点/接口/数据）与 `docs/12_云GPU选型与训练环境建议.md`。
> 新训练/主实验一律用 `.venv-train`；旧 `.venv-cloud` / `.venv-cloud-relsgg` **保留不动**，只服务旧资产/旧 D 基线/旧 C 全模型。

- **规格**：`env/requirements-cloud-train.txt`（112 pins；含数据校验用 `ijson==3.6.0`）= torch 2.13.0+cu129 / torchvision 0.28.0+cu129 +
  **transformers 5.16.1** + numpy 2.5.1 + timm 1.0.32 + peft 0.22.0 + trl 1.20.0 + accelerate 1.16.0 + datasets 5.2.0 +
  torch-geometric 2.8.1 + gymnasium 1.4.0 + stable-baselines3 2.9.2 + tensorboard/matplotlib/scikit-learn + bitsandbytes 0.51.0（QLoRA 可选）。
- **为什么是 transformers 5.16.1**：C 的旧 ViT backbone checkpoint 的 `backbone_config` 记录 `transformers_version=5.16.1`；
  5.16.1 含 `DINOv3ViTModel` / `DINOv3ConvNextModel`，且满足 relsgg 上游 `transformers~=5.14`；
  与 5.14.1 相比 DINOv3 配置代码完全相同、modeling 仅非参数小改动。旧 relsgg venv 仍钉 5.14.1，不动。
- **模型加载路径（新节点）**：

  | 新节点 | 用哪些已落盘权重 | 加载器 | 备注 |
  | --- | --- | --- | --- |
  | A-small / B-small / D-small | `models/initializers/timm-resnet18.a1_in1k` | timm `create_model` + `load_state_dict` | 旧 .venv（timm 1.0.25）实测 strict 0/0；train 的 timm 1.0.32 由云端探针验证 |
  | A-medium / D-medium | `models/agents/A-color/medium`（resnet50 timm 格式） | timm | 同上（旧 .venv 0/0） |
  | A-large / D-large | `models/agents/A-color/large`（ViT-B/16，1000 类） | transformers `AutoModelForImageClassification` | 旧 .venv（4.49）实测加载/前向；**5.16.1 下由云端探针验证** |
  | B-medium | `models/agents/B-shape/medium`（0-ma ResNet-50，6 类头） | transformers `AutoModelForImageClassification` | 6 类头需换 3 类头；旧 .venv 实测；5.16.1 待云上 |
  | B-large | `models/agents/B-shape/large`（0-ma ViT-B，6 类头） | transformers `AutoModelForImageClassification` | 同上 |
  | C-small | `models/agents/C-spatial/medium/model.pth`（vits16plus, `dinov3_vit`） | **transformers `DINOv3ViTModel`** | 从 `backbone_config` 建 config；只取 `backbone.model.*` 作为 HF backbone 权重；q/v bias 保留（见下） |
  | C-medium | `models/agents/C-spatial/small/model.pth`（convnext-tiny, `dinov3_convnext`） | **transformers `DINOv3ConvNextModel`** | 同上；丢弃 relsgg 的 `stage_proj/stage_norm/layer_weights` |
  | C-large | `models/agents/C-spatial/large/model.pth`（vitb16, `dinov3_vit`） | **transformers `DINOv3ViTModel`** | 同上 |
  | Qwen2.5 | `models/slm/Qwen2.5-{0.5,1.5}B-Instruct` | `AutoTokenizer` / `AutoModelForCausalLM` | **静态核对：5.16.1 wheel 中只有 `Qwen2Tokenizer`（统一 fast 后端），没有 `Qwen2TokenizerFast` 类**；代码用 `AutoTokenizer`，不要做类型断言 |

  C 的忠实加载要点（旧 relsgg checkpoint，含 DINOv3 license）：
  ```python
  ck = torch.load("models/agents/C-spatial/medium/model.pth", map_location="cpu", weights_only=False)
  # 1) 把 ck["backbone_config"] 写成临时 config.json -> AutoConfig.from_pretrained(dir)
  # 2) model = DINOv3ViTModel(cfg) 或 DINOv3ConvNextModel(cfg)（按 cfg.model_type）
  # 3) sd = {k[len("backbone.model."):]: v for k, v in ck["model"].items() if k.startswith("backbone.model.")}
  # 4) model.load_state_dict(sd, strict=False) -> 预期 missing=0, unexpected=0
  ```
  - ViT 的 `q_proj.bias` / `v_proj.bias` 与 `o_proj.bias` 保留在 checkpoint 中；transformers 5.16.1 的
    `DINOv3ViTConfig` 默认 `query_bias=True, key_bias=False, value_bias=True, proj_bias=True`，与 checkpoint
    （q/v/o bias 12 层、k_proj 无 bias）逐项一致。**不要用 timm 的 DINOv3 ViT 直接映射**（其 qkv 无 bias，会丢参数）；
    也不要装 relsgg 代码（AGPL）——新方案只取视觉 backbone 权重。
  - 丢弃的 `backbone.layer_weights`（ViT）与 `backbone.stage_proj.*/stage_norm.*/layer_weights`（ConvNeXt）是 relsgg 的
    多层特征融合参数，不属于 HF backbone；新四头/特征接口自行决定如何用多层特征。
- **peft / trl 与 transformers 5.16.1**：peft 0.22.0 源码有 transformers 版本门（要求 `>=5.6`；对 `>=5.15`/`>=5.17` 有分支）；
  trl 1.20.0 元数据要求 `transformers!=5.25.0,>=4.56.2`、`datasets>=4.7.0`、`pyarrow>=21.0.0`、`torch>=2.6.0`。均满足 5.16.1（解析/静态级）。
  **运行期（LoRA/SFT、DINOv3 前向反传）未验证**。
- **上云第一件事（装完后）**：
  ```bash
  .venv-train/bin/python scripts/env/verify_train_env.py --load-models
  # 可选：再加载 Qwen2.5-0.5B 生成 8 tokens
  .venv-train/bin/python scripts/env/verify_train_env.py --load-models --load-slm
  ```
  `verify_train_env.py` 会检查 import/版本 + timm ResNet-18/50、HF ViT/ResNet、**C 三个 DINOv3 backbone 的忠实加载
  （missing/unexpected 必须 0 + q/v bias + CPU 前向）**、Qwen tokenizer。
  ⚠️ 该脚本在 Intel mac 上只做过 `py_compile` + 旧 .venv 机制演练（4.49 下 A/B 路径通过、C 因无 DINOv3 预期失败），
  **未在 .venv-train 实跑**；上云把输出留存到 `logs/`。
- **未验证项（必须云上确认）**：`bash env/setup_cloud.sh --target train` 真实安装；CUDA/驱动与 cu129；
  transformers 5.16.1 + torch 2.13.0 运行期；peft/trl 在 5.16.1 下的 LoRA/SFT；C backbone 转换后的加载/前向；
  A/B/D 在 5.16.1 下加载（旧 .venv 4.49 的成功不能直接外推）；四头接口反传；显存/时长。

## 环境里装了什么 / 没装什么

- **本地 `.venv`**：见 `requirements-local.txt`（**88 个包**，直接 `pip freeze`；2026-12-17 晚补入 `ijson==3.6.0`，
  Lead 安装用于 CLEVR 大 JSON 流式读取；数据准备用，云训练环境不需要）。含 torch/torchvision、transformers 4.49.0、
  timm 1.0.25、numpy 1.26.4、datasets 3.6.0、pyarrow 19.0.1、accelerate、safetensors、tokenizers、huggingface-hub、
  peft 0.17.1、trl 0.17.0、torch-geometric 2.6.1、gymnasium 0.29.1、stable-baselines3 2.3.2、onnx/onnxruntime、
  opencv-python-headless 4.11.0.86、pycocotools、scipy、pillow、matplotlib、pyyaml、tqdm、pytest、yapf==0.40.1 等。
- **本地没装**（云上才需要 / 装不了）：`flash-attn`、`xformers` 等 GPU-only 包；`libreyolo`（需 torch≥2.4）；
  `triton`、`decord`、`hydra-core`、`torchmetrics` 等 count-anything 依赖（本机 import 不了，装无意义）；
  relsgg 本体（需 transformers 5.x）。
- **云 main**：`requirements-cloud-main.txt`（143 个包）= 本地栈同版本 + CUDA torch 2.13.0 + count-anything/libreyolo
  依赖 + `setuptools==80.9.0`（`<81` 给 SAM3 的 `pkg_resources`）；`libreyolo` 本体由脚本 `--no-deps` 安装。
  **仅旧资产/旧 D 基线**；不是新训练主环境。
- **云 relsgg**：`requirements-cloud-relsgg.txt`（62 个包）= torch 2.13.0+cu129 / torchvision 0.28.0+cu129 /
  transformers 5.14.1 / numpy 2.5.1 / Pillow 12.3.0 / opencv-python-headless 5.1.0.95 / scipy 1.18.1 / pycocotools 2.0.11
  等 + `relsgg` editable 安装。**仅旧 C 完整模型**。
- **云 train（新 12 节点训练主环境）**：`requirements-cloud-train.txt`（112 个包）= torch 2.13.0+cu129 / torchvision 0.28.0+cu129 /
  transformers 5.16.1 / numpy 2.5.1 / timm 1.0.32 / peft 0.22.0 / trl 1.20.0 / accelerate 1.16.0 / datasets 5.2.0 /
  torch-geometric 2.8.1 / gymnasium 1.4.0 / stable-baselines3 2.9.2 / tensorboard 2.22.0 / matplotlib 3.11.2 /
  scikit-learn 1.10.0 / bitsandbytes 0.51.0 等。**不装** relsgg、CountGD++、libreyolo、count-anything、opencv、pycocotools、onnx、flash-attn、xformers。
  **含** `ijson==3.6.0`（2026-12-18 补入，仅数据校验用：`scripts/verify_datasets.py` 顶层 `import ijson`，云上跑数据校验需要；不参与训练）。

## 文件清单

| 文件 | 说明 |
| --- | --- |
| `env/README.md` | 本文件（怎么用） |
| `env/REPORT.md` | 实测记录、精确版本、能力矩阵、坑、未验证项、云规格依据 |
| `env/requirements-local.txt` | 本地 `.venv` 的 88 包精确版本（pip freeze；含 ijson 3.6.0） |
| `env/requirements-cloud-main.txt` | 云 main 环境（旧资产/旧 D 基线）143 包精确版本（Linux 解析验证） |
| `env/requirements-cloud-relsgg.txt` | 云 relsgg 环境（旧 C 完整模型）62 包精确版本（Linux 解析验证） |
| `env/requirements-cloud-train.txt` | **云 train 环境（新 12 节点训练）112 包精确版本（Linux 解析验证；含数据校验用 ijson 3.6.0）** |
| `env/requirements-cloud.txt` | 兼容入口：`-r requirements-cloud-main.txt` + 说明 |
| `env/requirements-extra.txt` | code-deps 产出的第三方推理依赖清单（三段；已并入 main，保留供审计/手动安装） |
| `env/setup_cloud.sh` | 云上安装脚本（`--target main` / `relsgg` / `train` / `all`、profile、dry-run、verify） |
| `scripts/env/env.sh` | 本机/云端缓存环境变量（source 用） |
| `scripts/env/verify_env.py` | import + torch/transformers + 可选模型冒烟 |
| `scripts/env/verify_train_env.py` | **新 train 环境自检 + 模型加载路径探针（A/B/D + C DINOv3 backbone + Qwen；未在 .venv-train 实跑，上云第一件事）** |
| `scripts/env/smoke_local_models.py` | B 三档 + Qwen tokenizer（+ `--generate`） |
| `scripts/env/smoke_test.py` | 一键冒烟（README/docs 引用的名字；调用上面两个） |
| `scripts/env/smoke_a_group.py` | A 组三档前向 |
| `scripts/env/smoke_research_stack.py` | 研究栈最小冒烟 |
| `logs/env-*.log` | 安装/验证/冒烟原始日志（证据） |
| `logs/setup-cloud-dryrun-*.log` | `setup_cloud.sh` dry-run 推演日志 |

## 常见问题

- **为什么不直接用系统 Python？** 系统 transformers 5.12.1 与 torch 2.2.2 不兼容（import 即报 PyTorch not found）。
- **为什么本地 datasets 是 3.6.0，而本机系统里是 4.8.5？** 4.8.5 要求 `pyarrow>=21`，而新 pyarrow（26）拒绝
  numpy 1.26.4（`pyarrow requires NumPy 2.0 or newer`）；本项目 numpy 必须 <2。3.6.0 + pyarrow 19.0.1 实测可用。
- **为什么 opencv 是 4.11.0.86？** 4.12+ 要求 numpy≥2；4.11 是 numpy 1.26 下最后可用版本，也正好对齐
  libreyolo 声明的 `opencv-python>=4.11.0.86`。我们统一用 `opencv-python-headless`，libreyolo 用 `--no-deps` 装，避免
  同时装两个 `cv2` 提供者。
- **本地为什么跑不了 C 组 / D 小 / D 大？** C 组需 transformers 5.x + torch≥2.4；D 小 libreyolo 需 torch≥2.4；
  D 大 vendored SAM3 无条件 `import triton`、`decord` 无 py3.12 mac wheel。详见 REPORT §5。
- **本地能训练吗？** 不能（无 GPU，16GB RAM，torch 2.2.2 CPU）。本地只做冒烟/小规模 CPU 验证；训练上云。
- **`setup_cloud.sh` 会在 mac 上直接装吗？** 默认 profile 会先查 `nvidia-smi`，mac 上会报错退出（这是故意的）；
  只想看命令用 `bash env/setup_cloud.sh --cpu --dry-run`。
- **换 CUDA/驱动怎么办？** 见上面 profile 表；例如驱动 560 → `--cuda cu126 --target all`；驱动 <575 又只要旧主环境 →
  `--cuda cu124 --target main`（cu124/cu121 不能装 train/relsgg）。
- **新 12 节点训练用哪个 venv？** `.venv-train`（`--target train`）。不用旧 `.venv-cloud`（transformers 4.49，无 DINOv3，是
  CountGD++/旧 D 基线）也不用 `.venv-cloud-relsgg`（含 AGPL relsgg 代码，仅旧 C 完整模型）。
- **为什么不直接用 timm 的 DINOv3 加载 C？** timm 的 DINOv3 ViT qkv 无 bias，而 relsgg 权重 q_proj/v_proj 带 bias；
  直接映射会丢参数。用 transformers 5.16.1 的 `DINOv3ViTModel`（`query_bias/value_bias=True`、`key_bias=False`）可逐项保留。
- **新 train 环境里 Qwen tokenizer 类型变了吗？** 静态核对：transformers 5.16.1 wheel 里只有 `Qwen2Tokenizer`（统一 fast 后端），
  没有 `Qwen2TokenizerFast` 类（运行期待云上确认）；用 `AutoTokenizer` + `apply_chat_template`，不要做类名断言。
- **为什么 train 的 transformers 是 5.16.1 而不是 5.14.1？** C 的 ViT backbone_config 记录的是 5.16.1；
  5.14.1 与 5.16.1 的 DINOv3 配置代码相同、modeling 仅非参数小改动；两者都在 relsgg 上游 `~=5.14` 内。旧 relsgg venv 未改。
- **新 train 环境装好就算验证通过了吗？** 不算。目前只有版本解析 + 静态/键名核对；必须上云跑
  `scripts/env/verify_train_env.py --load-models` 并记录输出，才能写"新环境验证通过（CPU/GPU）"。
