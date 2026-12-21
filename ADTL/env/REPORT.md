# ADTL 本地/云环境实测报告（REPORT）

> 维护：env-setup（task-3；§11 新训练环境为 task-7）· 核对日期：**2026-12-17**（含晚间的 task-7）  
> 机器：macOS 15.7.3 (24G419)，Intel i9-9880H，16GB RAM，x86_64，16 逻辑核，**无 NVIDIA GPU**。  
> 使用说明（怎么跑）见 [README.md](README.md)；本文记录"装了什么、实测到什么程度、哪些没验证、为什么"。

## 1. 结论摘要（TL;DR）

| 项目 | 状态 | 证据 |
| --- | --- | --- |
| 本地隔离 `.venv`（Python 3.12.5，**88 包**） | ✅ 已建成并实测 | `logs/env-freeze.txt`、`logs/env-verify-models.log` |
| `ijson==3.6.0` | ✅ 本地 `.venv` 已装；✅ 2026-12-18 按 Lead 要求补入 `requirements-cloud-train.txt`（数据校验用，不参与训练） | `logs/env-freeze.txt`、`logs/env-train-ijson-*.log`；`scripts/verify_datasets.py` 顶层 `import ijson`，云上跑数据校验需要 |
| torch 2.2.2 / torchvision 0.17.2 / transformers 4.49.0 / timm 1.0.25 / numpy 1.26.4 | ✅ import 全通过；`transformers.utils.is_torch_available()==True` | `logs/env-verify-models.log` |
| A 组小/中/大 CPU 前向 | ✅ 通过（通用骨干，仅验证加载/前向） | `logs/env-smoke-a-group.log` |
| B 组小/中/大 CPU 前向 | ✅ 通过（说明：合成图，仅验证前向；标签用 README 顺序） | `logs/env-smoke-local-models.log` |
| Qwen2.5-1.5B/0.5B tokenizer | ✅ 通过 | 同上 |
| Qwen2.5-0.5B / 1.5B fp32 CPU 贪心生成 | ✅ 通过（24 tokens：5.1s / 45.8s） | `logs/env-smoke-local-models.log`、`logs/env-smoke-qwen-1.5b.log` |
| 研究栈（datasets / GNN / gym+SB3 / peft / trl / onnx） | ✅ 最小可运行步骤通过（trl 仅 import；未跑训练循环） | `logs/env-smoke-research-stack.log` |
| BERT 离线加载 | ✅ 由 code-deps 实测（tokenizer+BertModel；本环境版本一致） | `third_party/LOADING.md` §3、`manifests/deps/` |
| **CountGD++（D 中）本地前向** | ✅ 通过（权重 18:29 校验通过后补测：加载 4.0s、CPU 前向 33.2s，`count=16`、boxes (16,4)、scores (16,)；纯 PyTorch deformable attention fallback） | `logs/env-smoke-countgd.log`；权重 76/76 文件、`manifests/agents/parts/D-count-medium.json` 校验通过 |
| C 组 3 个（relsgg）本地 | ❌ 不可加载（需 transformers 5.x + torch≥2.4；本机最后 torch 为 2.2.2） | `third_party/LOADING.md` §1；`logs/env-verify-models.log` |
| D 小（libreyolo）本地 | ❌ 不可加载（libreyolo 1.8.0 需 torch≥2.4；torch 2.2.2 下 `GradScaler` ImportError） | code-deps 实测；`env/requirements-extra.txt` [3] |
| D 大（count-anything）本地 | ❌ 不可加载（vendored SAM3 顶层 `import triton`；`decord` 无 py3.12 mac wheel） | 权重已校验（7/7 文件、3,624,005,640 B；`download_manifest_hf.json`）；code-deps 读码/实测；`third_party/LOADING.md` §2 |
| 云端三套 venv 规格 | ✅ 已产出；wheel 存在性（curl 索引）与 Linux 依赖解析（uv compile）通过 | `requirements-cloud-main.txt`（143 包，旧 main）/ `requirements-cloud-relsgg.txt`（62 包，旧 C）/ `requirements-cloud-train.txt`（112 包，**新训练**；含数据校验用 ijson 3.6.0）；§6、§11 |
| **新训练环境 train（transformers 5.16.1 + DINOv3；task-7）** | ✅ 规格/脚本/静态核对；Linux 解析通过；**未在 .venv-train 或 GPU 实跑** | `requirements-cloud-train.txt`；`scripts/env/verify_train_env.py`；§11 |
| 新 12 节点模型加载路径（A/B/D + C DINOv3 backbone） | ⚠️ C：静态键名/偏置对齐；A/B/D：旧 .venv 机制验证 + wheel 类存在性；**5.16.1 运行期未验证** | §11.3、§11.4；`logs/env-train-wheel-compat.log`、`logs/env-train-probe-local-oldenv.log` |
| 云端 GPU 安装/运行/训练 | ❌ **未验证**（本机无 GPU；`setup_cloud.sh` 仅 mac 上 `bash -n` + `--dry-run`） | `logs/setup-cloud-dryrun-*.log`、`logs/env-train-dryrun-*.log` |
| 12 个模型"本地全部加载通过" | **不成立，也不应这样写**：本地（旧资产）为 A3+B3+CountGD++(D 中)+Qwen；C3/D 小/D 大在云上；新 12 节点尚未训练 | §5 能力矩阵、§11 |

一句话：**本地 = A3 + B3 + CountGD++ + Qwen2.5（旧资产）；C3、D 小、D 大是云上验证项；新 12 节点训练用新 `.venv-train`（transformers 5.16.1 + DINOv3），云规格只做到"解析/静态/键名级证据"，没有 GPU 实测。**

## 2. 机器事实与沙箱约束

- 系统 Python：`/usr/local/bin/python3` = **Python 3.12.5**；系统 site-packages 有 torch 2.2.2 + transformers 5.12.1 等（**未使用**）。
- `uv` 0.11.7（`/usr/local/bin/uv`）；venv 内 pip 26.3.1；`pytest` 在本机可用。
- 沙箱禁止写 home：写 `~/.cache`、`~/.modelscope` 会 `Operation not permitted`。所有缓存/临时文件必须落到 `ADTL/.cache/`。
- 网络实测：`pypi.org`、清华 `pypi.tuna.tsinghua.edu.cn`、`download.pytorch.org/whl/*` 均 200 可达；`hf-mirror.com` 慢（下载走 Lead 的 `scripts/fetch_models.py`，与本任务无关）。
- 本机 `torch.backends.mps.is_available()` 返回 True（AMD GPU 的 MPS），但本报告所有模型实测都在 **CPU** 上做（`device="cpu"` / 无 `.to()`），**没有任何 GPU/CUDA 训练或推理**。

`scripts/env/env.sh` 把下列变量指向 `ADTL/.cache/`（source 后生效；所有 venv 命令都应在 source 后执行）：

```
UV_CACHE_DIR, PIP_CACHE_DIR, HF_HOME, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE,
MODELSCOPE_CACHE, XDG_CACHE_HOME, TORCH_HOME, MPLCONFIGDIR, TMPDIR
```

## 3. 本地 `.venv` 构建

### 3.1 构建命令（实际执行）

```bash
cd ADTL
mkdir -p .cache/{uv,pip,hf,modelscope,xdg,torch,tmp} scripts/env logs
export UV_CACHE_DIR="$PWD/.cache/uv" PIP_CACHE_DIR="$PWD/.cache/pip" \
       HF_HOME="$PWD/.cache/hf" MODELSCOPE_CACHE="$PWD/.cache/modelscope" \
       XDG_CACHE_HOME="$PWD/.cache/xdg" TMPDIR="$PWD/.cache/tmp"
uv venv --python /usr/local/bin/python3 --seed .venv          # -> Python 3.12.5, pip 26.3.1

# 一次装核心 + 研究栈（uv 默认 index = pypi.org；完整列表见 logs/env-install-core.log）
uv pip install --python .venv/bin/python \
  torch==2.2.2 torchvision==0.17.2 transformers==4.49.0 numpy==1.26.4 timm==1.0.25 \
  accelerate==1.12.0 datasets==4.8.5 safetensors==0.7.0 tokenizers==0.21.4 huggingface_hub==0.36.0 \
  pillow scipy==1.15.3 pyyaml==6.0.2 tqdm==4.67.1 pytest==8.3.5 networkx==3.4.2 einops==0.8.1 \
  addict==2.4.0 yapf==0.40.1 termcolor==2.5.0 opencv-python-headless==4.10.0.84 pycocotools==2.0.8 \
  onnx==1.17.0 onnxruntime==1.20.1 peft==0.17.1 trl==0.17.0 torch-geometric==2.6.1 \
  gymnasium==0.29.1 stable-baselines3==2.3.2

# 两处后续修正（原因见 §7）：
uv pip install --python .venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  datasets==3.6.0 pyarrow==19.0.1                               # 替代 datasets 4.8.5 + 自动拉的 pyarrow 26
uv pip install --python .venv/bin/python --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  opencv-python-headless==4.11.0.86                             # 替代 4.10.0.84，与 libreyolo 声明的 >=4.11 对齐

# 最终冻结（88 包；含 2026-12-17 晚 Lead 为 CLEVR 大 JSON 流式读取安装的 ijson==3.6.0）：
.venv/bin/python -m pip freeze > logs/env-freeze.txt              # -> env/requirements-local.txt（已同步 88 包）
```

未使用 `--system-site-packages`；系统 Python 的 transformers 5.12.1 **不可见**于 `.venv`（venv 内实测 4.49.0）。
`ijson==3.6.0` 不在最初 87 包安装清单里，是晚间由 Lead 装入 `.venv` 的本地数据准备依赖（Cloud train 原先不含；
2026-12-18 因 `scripts/verify_datasets.py` 顶层 `import ijson`，按 Lead 要求补入 `requirements-cloud-train.txt`，仅数据校验用）；
已补入 `requirements-local.txt` 与 `logs/env-freeze.txt`（88 包）。

### 3.2 关键精确版本（完整 88 包见 `requirements-local.txt`）

| 包 | 版本 | 说明 |
| --- | --- | --- |
| torch | 2.2.2 | Intel mac 最后可用版本（本报告实测 `torch.version.cuda=None`，CPU） |
| torchvision | 0.17.2 | 与 torch 2.2.2 配对 |
| transformers | **4.49.0** | CountGD++ 要求 `<4.50`；与 torch 2.2.2 兼容（`is_torch_available()==True`） |
| timm | 1.0.25 | A 组小/中档、CountGD++ 需要 |
| numpy | 1.26.4 | `<2`（torch 2.2.2 与 pyarrow/py3.12 约束下的选择） |
| datasets | **3.6.0** | 不是系统里的 4.8.5；原因见 §7.3 |
| pyarrow | **19.0.1** | 与 numpy 1.26.4 兼容；4.8.5 要 `>=21`，而 26 拒绝 numpy<2 |
| fsspec / dill / multiprocess | 2025.3.0 / 0.3.8 / 0.70.16 | 由 datasets 3.6.0 的约束降级 |
| accelerate | 1.12.0 | — |
| safetensors / tokenizers / huggingface-hub | 0.7.0 / 0.21.4 / 0.36.0 | 4.49.0 要求 hub `>=0.26,<1.0` |
| pillow / scipy / pyyaml / tqdm | 13.0.0 / 1.15.3 / 6.0.2 / 4.67.1 | — |
| pytest / networkx / einops / addict / yapf / termcolor | 8.3.5 / 3.4.2 / 0.8.1 / 2.4.0 / **0.40.1** / 2.5.0 | CountGD++ 需要 yapf==0.40.1 |
| opencv-python-headless | **4.11.0.86** | 4.12+ 要求 numpy≥2；4.11 与 libreyolo 声明的 `opencv-python>=4.11` 对齐（本地只用 headless） |
| pycocotools | 2.0.8 | — |
| peft / trl | 0.17.1 / 0.17.0 | 与 transformers 4.49 同期；仅 import/小模型 LoRA 冒烟，未训练 SLM |
| torch-geometric | 2.6.1 | 纯 PyTorch 扩展；GCN 前向通过 |
| gymnasium / stable-baselines3 | 0.29.1 / 2.3.2 | CartPole + PPO(32 步) 冒烟通过 |
| onnx / onnxruntime | 1.17.0 / 1.20.1 | 仅 tiny Linear 导出 + CPU session 冒烟；C 组推理实际不需要 onnx（code-deps 读码） |
| 其他 | pandas 3.0.6, matplotlib 3.11.2, protobuf 7.37.0, rich 15.0.0, sympy 1.14.0, networkx 3.4.2 … | 见 `requirements-local.txt` |

磁盘：`ADTL/.venv` ≈ **1.5GB**；`ADTL/.cache` ≈ **1.9GB**（uv/pip/HF 缓存，可删/可再生，不影响版本清单）；`ADTL/models` ≈ 5.6GB（下载队友产出，不属本任务）。

## 4. 实测证据（命令与输出摘要）

原始日志全部在 `logs/`。

### 4.1 import / torch / transformers（`logs/env-verify-models.log`）

```
$ source scripts/env/env.sh
$ .venv/bin/python scripts/env/verify_env.py --models --slm-dir .../models/slm/Qwen2.5-1.5B-Instruct

python: 3.12.5 ... | platform: macOS-15.7.3-x86_64-i386-64bit | x86_64 | cpu_count: 16
OK  torch 2.2.2 | torchvision 0.17.2 | transformers 4.49.0 | timm 1.0.25 | numpy 1.26.4
OK  safetensors 0.7.0 | tokenizers 0.21.4 | huggingface_hub 0.36.0 | accelerate 1.12.0
OK  datasets 3.6.0 | PIL 13.0.0 | scipy 1.15.3 | yaml 6.0.2 | tqdm 4.67.1 | pytest 8.3.5
OK  networkx 3.4.2 | einops 0.8.1 | addict 2.4.0 | yapf 0.40.1 | termcolor ? | cv2 4.10.0* | pycocotools ?
OK  peft 0.17.1 | trl 0.17.0 | torch_geometric 2.6.1 | gymnasium 0.29.1 | stable_baselines3 2.3.2
OK  onnx 1.17.0 | onnxruntime 1.20.1
torch: 2.2.2 | torch.version.cuda: None | mps.is_available: True | cuda.is_available: False | device: cpu
matmul smoke: -9.748 | threads: 8
transformers: 4.49.0 | transformers.utils.is_torch_available(): True
SLM tokenizer: Qwen2TokenizerFast, vocab 151643, input_ids (1,23), chat_template yes
B-shape/small: SegformerForImageClassification, input (1,3,512,512), logits (1,6), softmax sum 1.0
ALL CHECKS PASSED
```

\* 该次运行在把 opencv 升到 4.11.0.86 之前；升级后单独实测：`cv2 4.11.0 | numpy 1.26.4`，`cv2.resize` 正常（`logs/env-install-cv2.log`）。全量复跑见 §4.7（`logs/env-smoke-test-entry.log` 会重新打印 cv2 4.11.0）。

### 4.2 A 组三档 CPU 前向（`logs/env-smoke-a-group.log`，`scripts/env/smoke_a_group.py`）

```
torch: 2.2.2
A/small: timm arch=mobilenetv3_small_100 strict_load=OK input=(1,3,224,224) logits=(1,1000) top1=623 t=1.2s
A/medium: timm arch=resnet50 strict_load=OK input=(1,3,224,224) logits=(1,1000) top1=111 t=2.6s
A/large: transformers arch=['ViTForImageClassification'] input=(1,3,224,224) logits=(1,1000) top1=557 t=5.1s
A-GROUP SMOKE OK
```

说明：A 组三档是**通用视觉骨干**（ImageNet 1000 类），不是颜色专家；只能证明"权重严格加载 + 前向可跑"，**不构成颜色分类准确率证据**。输出类别是 ImageNet 类（与颜色无关），这是预期的。Lead 亦独立实测过 A 组三档加载/前向通过（task 内消息）。

### 4.3 B 组三档 CPU 前向（`logs/env-smoke-local-models.log`，`scripts/env/smoke_local_models.py`）

```
B-shape/small : SegformerForImageClassification  input=(1,3,512,512) logits=(1,6) top1=0 (None)   t=3.8s
B-shape/medium: ResNetForImageClassification     input=(1,3,224,224) logits=(1,6) top1=1 (Circle) t=0.8s
B-shape/large : ViTForImageClassification        input=(1,3,224,224) logits=(1,6) top1=1 (Circle) t=1.7s
```

- 输入是脚本里合成的"白底红色圆"图（512×512 再经各自 preprocessor 缩放）。**只验证前向通路**，不是准确率评估；B-small 用 512 输入（其 `preprocessor_config.json` 的 size=512），medium/large 用 224。
- **标签映射坑（已核实）**：三档 `config.json` 的 `id2label` 是 `0..5 → "1".."6"`（错位）；真实标签顺序应取 README：
  `0=None, 1=Circle, 2=Triangle, 3=Square, 4=Pentagon, 5=Hexagon`。medium/large 对圆形合成图 top1=1→Circle 与 README 一致；小档对合成图的 top1 没有语义评估意义。**Lead 另用 6 张真实示例图验证 B 三档 argmax 与真实类别一致**（small/medium 置信度 0.55–1.0；large 0.998–1.0；见项目 `AGENTS.md` 已核实事实）——注意那是 Lead 的验证记录，本报告的合成图只作环境前向证据。
- transformers 4.49 对"保存的是 slow processor"给出提示（`use_fast` 未设置）。不影响加载；如果后续需要与训练时完全一致的 fast preprocessing，可显式 `use_fast=True`（未做精度对比）。

### 4.4 Qwen2.5（`logs/env-smoke-local-models.log`、`logs/env-smoke-qwen-1.5b.log`）

```
Qwen2.5-1.5B-Instruct tokenizer: Qwen2TokenizerFast, vocab 151643, input_ids (1,40), chat_template=yes
Qwen2.5-0.5B-Instruct tokenizer: Qwen2TokenizerFast, vocab 151643, input_ids (1,40), chat_template=yes
0.5B fp32 CPU greedy (max_new_tokens=24): 5.1s -> '红色圆形位于蓝色方形的左侧。'
1.5B fp32 CPU greedy (max_new_tokens=24): 45.8s -> '红色圆形位于蓝色方形的左侧。'
```

- 两个模型都用 `AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float32)` 完整加载 + 贪心生成 24 tokens；`chat_template` 可用。
- 1.5B 生成时有 `Sliding Window Attention is enabled but not implemented for sdpa` 提示与 `do_sample=False` 但配置含 temperature/top_p/top_k 的 warning（来自模型 `generation_config.json`），输出正常；未改模型配置。
- 未测：4-bit/8-bit 量化、bf16、批量、LoRA/全参微调、GPU 吞吐、更长上下文。**不报告"SLM 可训练"**——只验证了本地加载/生成。

### 4.5 研究栈最小冒烟（`logs/env-smoke-research-stack.log`，`scripts/env/smoke_research_stack.py`）

```
[1] datasets 3.6.0 + pyarrow 19.0.1: rows=3 row0={'text': 'A', 'label': 0} pa_array=[0, 1, 2, 3]
[2] torch_geometric 2.6.1: GCN forward output=(4, 4)
[3] gymnasium 0.29.1 + stable_baselines3 2.3.2: PPO learn(32 steps) OK in 0.1s
[4] peft 0.17.1 + transformers 4.49.0: LoRA tiny-BERT forward (2, 8, 32), trainable params=512
[5] trl 0.17.0: import + SFTConfig OK（未跑训练循环）
[6] onnx 1.17.0 + onnxruntime 1.20.1: export+CPU session OK, allclose=True
RESEARCH-STACK SMOKE OK
```

- GNN：`GCNConv(8,4)` 在 4 节点图上前向通过（torch-geometric 2.6.1 纯 torch 路径）。
- RL：gymnasium CartPole + SB3 PPO 只跑 32 步，验证训练闭环能走（CPU 0.1s）；不是实验结果。
- peft：从零 1 层 BERT（hidden 32）上做 LoRA（r=4，target query/value），可训练参数量 512，前向通过。**没有**在 Qwen 上做 LoRA 微调。
- trl：仅 import + `SFTConfig` 存在性；训练循环留给云上。
- onnx：`torch.onnx.export` tiny Linear + onnxruntime CPU session 输出与 torch allclose。

### 4.6 BERT 与 CountGD++（依赖权重）

- **BERT**（`models/deps/bert-base-uncased/`，8 文件 441,170,320 B，manifest status=complete；`model.safetensors` sha256 `68d45e23…9169d3` 与 tree lfs.oid 一致）：code-deps 在**同一个 `.venv`**（torch 2.2.2 / transformers 4.49.0 / huggingface_hub 0.36.0）里离线实测：
  `AutoTokenizer → BertTokenizerFast`（strawberry→[101,16876,102]）、`BertModel` 109,482,240 参数、`last_hidden_state (1,3,768)` OK。
  加载时把 `cfg["text_encoder_type"]` 设成本地 BERT 目录绝对路径（见 `third_party/LOADING.md` §4.3）。
- **CountGD++（D-count medium）**：权重与代码已由 models-hf 落盘并校验（`manifests/agents/parts/D-count-medium.json`：**76/76 文件**、941,542,569 B、status=complete；`model.safetensors` 937,560,192 B，sha256 `94eabe4e2595dac1e04cc1703641458b13c1c624ce10072ba57dd96b625a41f5`，我本地 `shasum` 复核一致；revision `06bd674e…`）。**本地 CPU 冒烟已通过**（`logs/env-smoke-countgd.log`）：

  ```
  final text_encoder_type: .../ADTL/models/deps/bert-base-uncased
  load tokenizer done.
  Loading weights from local directory
  loaded in 4.0s
  count=16 | boxes=(16, 4) | scores=(16,) | forward t=33.2s
  CPU forward: OK
  ```

  - 命令：`.venv/bin/python scripts/env/smoke_local_models.py --countgd --skip-b --skip-slm`；按 `LOADING.md` §4.3：repo 目录加入 `sys.path`、`cfg["text_encoder_type"]` 设为本地 BERT 绝对路径、`count(model, repo/img/336.jpg, "strawberry", negative_texts=["blueberry"])`。
  - 环境侧证据：torch 2.2.2 CPU / transformers 4.49.0 / numpy 1.26.4；日志出现 `Custom CUDA ops not found; using the pure-PyTorch deformable attention (works on CPU and GPU)` → 走**纯 PyTorch fallback**，未编译自定义 CUDA/CPU 扩展；另有 timm `timm.models.layers` 弃用 warning、`torch.meshgrid` indexing warning，不影响结果。
  - **这不是准确率/性能评估**：`count=16` 只是 `img/336.jpg` + `"strawberry"` 这次前向的输出记录，没有与真值对照；未调阈值、未跑数据集。`--countgd` 验证的是"环境 + 权重 + BERT 本地注入 + 前向"通路。
  - 首次尝试（18:27，权重已落盘但仓库小文件未下完）报 `ModuleNotFoundError: No module named 'util'`（`countgdpp.py` 顶层 `from util.slconfig import SLConfig`）；18:29:54 仓库 76 文件齐后重跑通过。Lead 随后独立复跑同一脚本（`logs/smoke_countgd.out`）：`loaded in 6.1s`、`count=16 | boxes=(16, 4) | scores=(16,) | forward t=35.2s`——与本次一致。脚本已加"完整仓库检查"（需 `util/slconfig.py` + `models/GroundingDINO/groundingdino.py`）并在导入前 `sys.dont_write_bytecode=True`，避免把 `__pycache__` 写进只读权重目录（首次失败留下的 `__pycache__` 已清理）。
  - `config.json` 的默认 `text_encoder_type="bert-base-uncased"` 必须用本地 BERT 路径覆盖（`countgdpp.default_config()` 会硬写，见 LOADING.md）；依赖（timm/addict/yapf==0.40.1/termcolor/scipy/matplotlib/opencv-python-headless/pycocotools/pyyaml/huggingface_hub/safetensors）均在 `.venv`；未做额外 pip 安装。

### 4.7 一键入口（README 第 68 行）

`scripts/env/smoke_test.py` 是兼容/汇总入口（调用 `verify_env.py` + `smoke_local_models.py`），实测日志 `logs/env-smoke-test-entry.log`；JSON 摘要写到 `logs/smoke_test_models.json`（运行后生成）。C 组 / D 小 / D 大没有放进本机入口（本机做不了），云上验证命令见 `third_party/LOADING.md` §6 与 `env/setup_cloud.sh` 的 verify。

## 5. 本地 vs 云能力矩阵（12 智能体 + 2 SLM + BERT）

| 组 | 档位 | 本地 `.venv`（torch 2.2.2 / transformers 4.49.0 / numpy 1.26.4） | 云 venv | 证据 / 说明 |
| --- | --- | --- | --- | --- |
| A 颜色 | small（timm mobilenetv3_small_100） | ✅ 加载+前向（通用骨干） | main | `logs/env-smoke-a-group.log`；需颜色微调 |
| A 颜色 | medium（timm resnet50） | ✅ 加载+前向（通用骨干） | main | 同上 |
| A 颜色 | large（google/vit-base-patch16-224） | ✅ 加载+前向（通用骨干） | main | 同上；权重 346MB |
| B 形状 | small（0-ma/mit-b0-geometric-shapes） | ✅ 前向（SegFormer，512 输入） | main | `logs/env-smoke-local-models.log`；标签用 README 顺序 |
| B 形状 | medium（0-ma/resnet-geometric-shapes） | ✅ 前向（ResNet，224） | main | 同上 |
| B 形状 | large（0-ma/vit-geometric-shapes-base） | ✅ 前向（ViT，224） | main | 同上 |
| C 空间 | small/medium/large（relsgg） | ❌ **不可**（需 transformers 5.x + torch≥2.4；DINOv3 骨干；上游钉 torch 2.13/tv 0.28/tf 5.14/numpy 2.5） | **relsgg** | `third_party/LOADING.md` §1；权重已落盘且 manifest complete（small 13/13、medium 13/13、large 12/12；`manifests/agents/parts/C-spatial-*.json`），云上加载待验证 |
| D 计数 | small（libreyolo LibreFOMOs-point） | ❌ **不可**（libreyolo 1.8.0 需 torch≥2.4；torch 2.2.2 报 `cannot import name 'GradScaler' from 'torch.amp'`） | main（`--no-deps` 安装） | 权重已就绪；architecture-only 随机初始化，需微调；加载必须 `LibreFOMO(path, size="s")` |
| D 计数 | medium（CountGD++） | ✅ 加载+CPU 前向（纯 PyTorch fallback；加载 4.0s、前向 33.2s；`count=16` 仅记录，非准确率） | main | 见 §4.6；`logs/env-smoke-countgd.log`；权重 76/76 校验通过 |
| D 计数 | large（count-anything） | ❌ **不可**（vendored SAM3 顶层 `import triton`；`decord` 无 py3.12 mac wheel；上游 numpy>=1.26,<2 与 CUDA 需求） | main | `third_party/LOADING.md` §2；推理只需 `count_anything.pt`+代码，不需 SAM3 预训练权重；权重已落盘并校验通过（7/7 文件、3,624,005,640 B；`count_anything.pt` 3,565,313,633 B，sha256 `2f84be3c…0f92`，`manifests/agents/download_manifest_hf.json` D-count-large status=complete）；本地不做前向 |
| SLM | Qwen2.5-1.5B-Instruct | ✅ tokenizer + 完整 fp32 加载 + 24-token 贪心生成（45.8s CPU） | main | `logs/env-smoke-qwen-1.5b.log` |
| SLM | Qwen2.5-0.5B-Instruct | ✅ tokenizer + 完整 fp32 加载 + 24-token 贪心生成（5.1s CPU） | main | `logs/env-smoke-local-models.log` |
| 依赖 | bert-base-uncased | ✅ 离线 tokenizer+BertModel 加载（code-deps 在本 `.venv` 实测） | main | `models/deps/bert-base-uncased`；CountGD++ 必用 |
| 研究栈 | peft/trl/torch-geometric/gymnasium/SB3/onnx | ✅ 最小冒烟（见 §4.5） | main | — |

**明确不成立的写法**：不要把 12 个模型都写成"本地已加载通过"；不要把 A 组前向写成"颜色识别可用"（未微调）；不要把 B 组合成图 top1 写成准确率；不要把云规格写成"已 GPU 实测"。

## 6. 云环境规格与依据

### 6.1 为什么旧方案是两套 venv + 默认 torch 2.13.0+cu129（新方案的 train 见 §11）

- CountGD++ 要求 `transformers<4.50`（官方 README/requirements；`requirements-extra.txt` [1]）。
- relsgg 上游 `third_party/RelateAnything/pyproject.toml`（Maelic/RelateAnything@e4f65cc）钉：
  `torch~=2.13, torchvision~=0.28, transformers~=5.14, numpy~=2.5, Pillow~=12.3, opencv-python-headless~=5.0, scipy~=1.18, safetensors~=0.8, tqdm~=4.68, pycocotools~=2.0`。
  两者不能共存 → `requirements-cloud-main.txt`（transformers 4.49.0 + numpy 1.26.4）与 `requirements-cloud-relsgg.txt`（transformers 5.14.1 + numpy 2.5.1）。
- libreyolo 1.8.0 需 torch≥2.4 / torchvision≥0.19（PyPI METADATA + code-deps 实测）；count-anything 的 triton/decord 需要 Linux；CountGD++ 在 torch 2.13 上只依赖 transformers 4.49 的兼容性（**运行期未验证**）。
- 为什么本地 2.2.2、云上 2.13.0：torch 2.2.2 是 Intel mac 最后可用 wheel（且无 cu124/cu126）；torch 2.13.0 是 relsgg 上游钉的版本，同时满足 libreyolo（≥2.4）。因此云上默认 `torch==2.13.0+cu129` / `torchvision==0.28.0+cu129`。
- 风险声明：**transformers 4.49.0 + torch 2.13.0 的组合没有在 GPU（甚至没有在可运行环境）实测过**；PyPI 解析通过不等于运行期兼容。上云第一步必须跑 `setup_cloud.sh` 的 verify；若 `import transformers`/模型加载在 main 环境失败，退路是 `--cuda cu124 --target main`（torch 2.5.1+cu124 / torchvision 0.20.1+cu124，其他钉子不变，脚本会自动放开 torch 耦合传递依赖），但 relsgg 仍需 torch 2.13 环境。

### 6.2 wheel 存在性核对（2026-12-17，curl `download.pytorch.org/whl/<idx>/{torch,torchvision}/` + PyPI JSON/metadata）

| profile | torch wheel（Linux x86_64） | torchvision wheel | 结论 |
| --- | --- | --- | --- |
| cu129（默认） | `torch-2.13.0+cu129-cp312-cp312-manylinux_2_28_x86_64.whl` ✅ | `torchvision-0.28.0+cu129-cp312-cp312-manylinux_2_28_x86_64.whl` ✅ | 用于 main + relsgg + **train** |
| cu126 | `torch-2.13.0+cu126-…manylinux_2_28_x86_64.whl` ✅ | `torchvision-0.28.0+cu126-…manylinux_2_28_x86_64.whl` ✅ | 老驱动备选 |
| cu130 | `torch-2.13.0+cu130-…manylinux_2_28_x86_64.whl` ✅ | `torchvision-0.28.0+cu130-…manylinux_2_28_x86_64.whl` ✅ | 新驱动/Blackwell 方向 |
| cu124 | `torch-2.5.1+cu124-cp312-cp312-linux_x86_64.whl` ✅；**无 2.13.0**（该 index 最高 2.6.0） | `torchvision-0.20.1+cu124-…linux_x86_64.whl` ✅ | 老驱动退路（仅 main） |
| cu121 | `torch-2.5.1+cu121-cp312-cp312-linux_x86_64.whl` ✅ | `torchvision-0.20.1+cu121-…linux_x86_64.whl` ✅ | 更老驱动退路（仅 main） |
| cpu | `torch-2.13.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl` ✅ | `torchvision-0.28.0+cpu-…manylinux_2_28_x86_64.whl` ✅ | 无 GPU Linux |

- `cu128`：**没有** `torch 2.13.0`（索引 grep 为空；2.13.0 只出现在 cu126/cu129/cu130，另有 aarch64 版本）。这就是不写 cu128 的原因。
- PyPI 上 `torch==2.13.0` 的 Linux wheel 依赖 `cuda-toolkit==13.0.3`（CUDA 13 构建），而 `+cu129` wheel 的依赖由 cu129 index 解析为 CUDA 12.9 一组包（见解析结果 `cuda-toolkit==12.9.1`、`nvidia-*-cu12`）。**混用 PyPI 的 torch 与 `--cuda cu129` 的钉版本会冲突**，所以装 torch 必须走对应 index（`setup_cloud.sh` 已这样做）。
- 驱动建议值（≥575 / ≥560 / ≥580 / ≥550 / ≥525）是 CUDA 12.x/13.x 对应驱动系列的参考提示（脚本只 warn，不阻断）；**未在真实 GPU 上验证**，以 NVIDIA 官方 release notes 为准。

### 6.3 Linux 依赖解析验证（只解析，不是安装）

对两份 requirements（加 `--extra-index-url https://download.pytorch.org/whl/cu129`、PyPI 主 index）执行：

```bash
uv pip compile --python-platform x86_64-manylinux_2_28 --python-version 3.12 \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match <input>
```

- **main**：解析成功，**143 个包**（`logs/cloud-main-resolved.txt`；日志 `logs/cloud-main-compile.log`）。关键钉子：
  `torch==2.13.0+cu129`, `torchvision==0.28.0+cu129`, `transformers==4.49.0`, `numpy==1.26.4`,
  `timm==1.0.25`, `datasets==3.6.0`, `pyarrow==19.0.1`, `accelerate==1.12.0`, `peft==0.17.1`,
  `trl==0.17.0`, `torch-geometric==2.6.1`, `gymnasium==0.29.1`, `stable-baselines3==2.3.2`,
  `fsspec==2025.3.0`, `huggingface-hub==0.36.0`, `tokenizers==0.21.4`, `safetensors==0.7.0`,
  `setuptools==80.9.0`, `sympy==1.14.0`, `triton==3.7.1`（由 torch 带入），`cuda-toolkit==12.9.1`,
  `opencv-python-headless==4.11.0.86`, `pycocotools==2.0.8`, `decord==0.6.0`, `fairscale==0.4.13`,
  `hydra-core==1.3.8`, `torchmetrics==1.9.0`, `scikit-image==0.26.0`, `scikit-learn==1.10.0`,
  `tensorboard==2.22.0`, `fvcore==0.1.5.post20221221`, `typer==0.28.0`, `mss==10.2.0`, `cloudpickle==3.1.3` 等。
- **relsgg**：解析成功，**62 个包**（`logs/cloud-relsgg-resolved.txt`；`logs/cloud-relsgg-compile.log`）。关键：
  `torch==2.13.0+cu129`, `torchvision==0.28.0+cu129`, `transformers==5.14.1`, `numpy==2.5.1`,
  `pillow==12.3.0`, `opencv-python-headless==5.1.0.95`, `scipy==1.18.1`, `safetensors==0.8.0`,
  `tqdm==4.70.2`, `pycocotools==2.0.11`, `huggingface-hub==1.33.0`, `tokenizers==0.22.2`,
  `typer==0.29.4`, `setuptools==84.2.1`, `sympy==1.14.0`, `triton==3.7.1`, `cuda-toolkit==12.9.1`。
- 解析通过**不代表**实际安装/运行通过：尚未在 Linux 上 `pip install`，也未在 GPU 上跑任何模型。
- 解析工具坑：uv 默认"首个含该包的 index 优先"策略在 `--extra-index-url` 下会把 `certifi` 等解析成 torch index 里的旧版本并报错/找不到 `certifi==2026.11.20`；加 `--index-strategy unsafe-best-match` 后正常（pip 无此限制；`setup_cloud.sh` 用 pip）。清华源当时未同步到 `certifi==2026.11.20`，所以解析用 `pypi.org` 主 index。
- requirements-cloud 里本地与云同样的 `opencv-python-headless==4.11.0.86`：4.12+ 的 wheel 元数据要求 `numpy>=2`；4.11 是 numpy 1.26 下最后可用版本，也与 libreyolo 的 `opencv-python>=4.11.0.86` 声明对齐。libreyolo 本体的 `opencv-python` 被 `--no-deps` 绕开；若将来真的需要 4.12，则主环境必须放弃 numpy<2（会牵动 CountGD++），不要这么做。

### 6.4 transformers 5.14.1 的 DINOv3 核对

- 下载 PyPI 的 `transformers-5.14.1-py3-none-any.whl`（11,625,234 B）到内存并解包检查（未安装到本机 .venv）：
  - `transformers/models/dinov3_vit/modeling_dinov3_vit.py` 含 `class DINOv3ViTModel`；
  - `transformers/models/dinov3_convnext/modeling_dinov3_convnext.py` 含 `class DINOv3ConvNextModel`；
  - 另有 `eomt_dinov3` 等 12 个 dinov3 相关文件。
- 上游注释写明 `>=5.14: ships DINOv3ConvNextModel (ConvNeXt family)`；本地系统 transformers 5.12.1 也有两类，但拒绝 torch<2.4。故 relsgg 环境用 **5.14.1**（`~=5.14` 允许）。
- relsgg 推理实际 import 只有 torch/torchvision/transformers/numpy/Pillow（+ hub 仅 `from_pretrained`）；我们仍按上游 pyproject 宽依赖把 Pillow/opencv/scipy/safetensors/tqdm/pycocotools 全部钉进 relsgg 环境，便于直接跑上游 benchmark/训练脚本。

### 6.5 与 code-deps `requirements-extra.txt` 的对应

| extra 段 | 本地 `.venv` | 云 main | 说明 |
| --- | --- | --- | --- |
| [1] CountGD++ 依赖 | ✅ 已装 | ✅ 已并入 main | timm/addict/yapf==0.40.1/termcolor/scipy/matplotlib/opencv-python-headless/pycocotools/pyyaml/safetensors/huggingface_hub |
| [2] count-anything 依赖 | ❌ 未装（本机无 triton/decord wheel，装了也 import 不了） | ✅ 已并入 main（除 `triton` 由 torch 带入 3.7.1、`setuptools==80.9.0<81`） | hydra-core/omegaconf/submitit/tensorboard/torchmetrics/fvcore/fairscale/scikit-image/scikit-learn/decord/nibabel/zstandard/iopath/ftfy==6.1.1/regex/psutil 等；按上游保留 fairscale/nibabel（读码零 import，一并装上以贴上游） |
| [3] libreyolo 依赖 | ❌ 未装（torch 2.2.2 不支持） | ✅ 依赖已并入 main；本体由 `setup_cloud.sh` 以 `libreyolo==1.8.0 --no-deps` 安装 | 避免拉 `opencv-python>=4.11` 与 headless 冲突；`typer<0.29`、`mss`、`cloudpickle`、`click` 均在 main |
| 冲突处理 | — | opencv 统一 headless 4.11.0.86；libreyolo --no-deps；triton 由 torch 决定；`setuptools<81` | 已写进脚本与 `REPORT` |

`env/requirements-cloud.txt` 是兼容入口（`-r requirements-cloud-main.txt`），供只认单个文件名的旧命令；旧方案两套正式规格是 `-main` / `-relsgg`；新训练环境为 `-train`（§11）。

### 6.6 `setup_cloud.sh` 行为与验证

- 子命令/参数：`--target main|relsgg|train|all`（**默认 main**；新训练 `train` 见 §11.6）、`--cuda cu129|cu126|cu130|cu124|cu121|cpu`（默认 **cu129**）、`--torch-version/--torchvision-version`（成对覆盖）、`--torch-index-url`、`--venv-main/--venv-relsgg/--venv-train`、`--python`、`--index-url`、`--with-extra`、`--extra-file`、`--no-libreyolo`、`--no-relsgg-pkg`、`--skip-verify`、`--dry-run`。
- 流程：GPU/驱动检测（无 `nvidia-smi` 且非 `--cpu` → 报错退出；driver 低于建议值只 warn）→ Python 3.12 校验 → 建/复用 venv → `pip install --upgrade pip` → 从 torch index 装 `torch==2.13.0+cu129`/`torchvision==0.28.0+cu129` → 装其余钉子（自动去掉 torch/torchvision 行与 `--extra-index-url`；非默认 profile 时再放开 sympy/triton/nvidia-*/cuda-*，由所选 torch 决定）→ main 安装 `libreyolo --no-deps` / relsgg `editable -e --no-deps` → main 检查 transformers 4.49.x/numpy/timm/datasets/pyarrow/peft/trl/torch_geometric/cv2/libreyolo import；relsgg 检查 transformers 5.x、DINOv3 两类、cv2/scipy/pycocotools、relsgg import → CUDA 可用性（CUDA 版 torch 但 `cuda.is_available()==False` → 退出码 2；import 失败 → 退出码 3）。**不启动训练**。
- 脚本已做的验证（全部在 mac，无 GPU）：`bash -n` 通过；`--cpu --target all --dry-run` 通过（日志 `logs/setup-cloud-dryrun-cpu.log`）；为演练 cu129/cu126/cu124 分支，用**伪造的 `nvidia-smi`（明确标为 DRYRUN-FAKE-GPU，仅 PATH 里存在）** 跑了 `--dry-run`（`logs/setup-cloud-dryrun-cu129.log`、`-cu126.log`、`-cu124.log`），确认保留钉子数（cu129：main 141 / relsgg 60；cu126：main 122 / relsgg 41；见 `logs/setup-cloud-dryrun-cu129-all.log`，该文件是 train target 加入前的旧版记录，当时 all=main+relsgg；现 all 含 train → 见 §11.6）与报错分支（`--cuda cu124 --target all` 报 relsgg 需 torch 2.13 并退出）。这些都是**参数/命令构造验证，不是安装或 GPU 验证**。
- 已知脚本细节：
  - 默认 `--target main`；旧 C 组用 `--target relsgg`；**新训练用 `--target train`**；`--target all` = main + relsgg + train 三个 venv（§11.6）。
  - `--cuda cu124/cu121` 默认 torch 2.5.1，不能和 relsgg/train 一起装（脚本会拒绝并提示）。
  - 在 Linux 上若 `pip` 访问 PyPI 慢，可 `--index-url https://pypi.tuna.tsinghua.edu.cn/simple`；但 CUDA torch 仍必须来自 `download.pytorch.org`（脚本的 `--extra-index-url` 不受 `--index-url` 影响）。
  - `--venv-main/--venv-relsgg/--venv-train` 为相对路径时相对 `ADTL/`。默认 `.venv-cloud` / `.venv-cloud-relsgg` / `.venv-train`（不覆盖本机 `.venv`）。

## 7. 坑与决策记录（症状 → 原因 → 处理）

1. **系统 `transformers 5.12.1` 报 "PyTorch was not found"**
   → 5.x 要求 torch≥2.4，系统 torch 2.2.2 不满足；本机 Intel mac 又无法装更高 torch。
   → 处理：隔离 `.venv` + `transformers==4.49.0`（CountGD++ 也要求 <4.50）。系统 Python 一律不用。
2. **写 `~/.cache`/`~/.modelscope` 报 Operation not permitted**
   → 沙箱只允许工作区写。
   → 处理：`scripts/env/env.sh` 把所有缓存/临时目录指向 `ADTL/.cache/`；脚本自身 `os.environ.setdefault`。
3. **`import datasets` 报 `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`**
   → 本机系统里的 datasets 4.8.5 要求 `pyarrow>=21`，而 pyarrow 26 的运行时检查拒绝 numpy 1.26.4；本项目 numpy 必须 <2（torch 2.2.2 / 4.49 栈）。
   → 处理：`datasets==3.6.0` + `pyarrow==19.0.1`（连带 `fsspec==2025.3.0`、`dill==0.3.8`、`multiprocess==0.70.16`）。实测 `Dataset.from_dict/map` 正常。**不要**升级到 4.x 或 pyarrow≥21。
   → 另：尝试 `pyarrow==21.0.0` 的下载在 pypi 很慢且未验证 numpy 1.26 兼容，已放弃（`logs/env-install-pyarrow21.log` 为中断记录）。
4. **opencv 版本与 numpy 冲突**
   → `opencv-python-headless 4.12.0.88` 元数据要求 `numpy>=2`；4.11.0.86 要求 `numpy>=1.26` 且与 libreyolo 声明的 `opencv-python>=4.11.0.86` 对齐。
   → 处理：本地与云统一 `opencv-python-headless==4.11.0.86`；libreyolo 用 `--no-deps` 避免拉 `opencv-python`（两个 cv2 提供者会互相覆盖）。
5. **uv compile 在 `--extra-index-url` 下报 `certifi==2026.11.20` 不可满足**
   → uv 默认只取首个含该包的 index；torch index 镜像里有旧 certifi；清华镜像当时还没同步到 2026.11.20。
   → 处理：解析时加 `--index-strategy unsafe-best-match`、主 index 用 pypi.org；cloud 脚本用 pip（无此问题），默认 `--index-url https://pypi.org/simple`。
6. **B 组标签错位**
   → `config.json` 的 `id2label` 是 `0..5→"1".."6"`；README 才是 `0..5→None/Circle/Triangle/Square/Pentagon/Hexagon`。
   → 处理：脚本统一用 README 顺序（`B_LABELS`），并注明不要用 `config.id2label`。medium/large 对圆形合成图 top1=1→Circle 与 README 一致；B-small 由 Lead 用真实示例图核对。
7. **B-small 输入是 512×512，不是 224**
   → 其 `preprocessor_config.json` 的 `size=512`；medium/large 为 224。按各自 processor 走即可；不要硬编码 224。
   → transformers 4.49 提示 slow processor / `use_fast` 未设；不影响加载。是否 `use_fast=True` 与训练时一致未验证（若做精度对比要固定）。
8. **CountGD++ 的 `text_encoder_type` 被硬写为 `"bert-base-uncased"`**
   → `countgdpp.default_config()` 覆盖 config；离线时必须 `cfg["text_encoder_type"] = BERT 绝对路径` 再 `from_pretrained(..., config=cfg)`；并设 `HF_HUB_OFFLINE=1`。
   → 处理：`smoke_local_models.py --countgd` 按此实现（权重/仓库不完整时 SKIP）；完整后已实测通过（§4.6）；详见 LOADING.md §4.3。
9. **libreyolo 的 `size` 默认是 "m"**
   → 权重是 LibreFOMOs-point（size="s"）；不传 `size="s"` 会 shape mismatch（code-deps 实测）。
   → 处理：云上加载用 `LibreFOMO("<path>/LibreFOMOs-point.pt", size="s")`；不在 env 脚本里固化（属加载代码）。
10. **云上 torch 2.13.0 的 CUDA 构建与 PyPI 默认不同**
    → PyPI 的 torch 2.13.0 依赖 CUDA 13 组件；cu126/cu129/cu130 是 download.pytorch.org 的独立构建。
    → 处理：torch/torchvision 必须从所选 `--cuda` index 装并带 `+cuXXX` tag（脚本已做）；换 profile 时放开 requirements 里 torch 耦合的传递依赖（sympy/triton/nvidia-*/cuda-*），否则会把 cu129 的 nvidia 包钉到 cu126 环境里。
11. **`setuptools` 既不能太新也不能太旧**
    → torch 2.13.0 要求 `setuptools>=77.0.3`；count-anything 的 `sam3/model_builder.py` `import pkg_resources`，setuptools≥81 不再提供。
    → 处理：cloud-main 钉 `setuptools==80.9.0`；relsgg 无此约束（解析为 84.2.1）。
12. **Qwen 生成 warning**（`Sliding Window Attention ... sdpa`、`do_sample=False` 但配置有 temperature/top_p/top_k）
    → 来自模型 generation_config 与 4.49 的 sdpa 实现提示；不影响本次贪心输出。
    → 处理：未改模型配置；若云上要稳定复现，显式设置 generation 参数。
13. **torch 2.2.2 的 `torch.onnx.export` 没有 `dynamo` 参数**
    → 研究栈冒烟脚本最初传了 `dynamo=False` 报 TypeError；改为不传（legacy exporter 默认）后通过。这是脚本开发坑，不是环境问题。
14. **bash 3.2 在 `$VAR` 后直接跟中文字符时会吞字符**
    → `$TORCH_INDEX_URL）` 被当成变量名一部分（`TORCH_INDEX_URL�: unbound variable`）。脚本里已全部改成 `${VAR}`；写 bash 脚本时注意。
    → 这不是环境使用问题，但会影响脚本在任何机器上的可执行性（已在 mac 上实际暴露并修正）。
15. **CountGD++：权重落盘 ≠ 仓库完整；CPU 走 pure-PyTorch fallback**
    → 首次 18:27 时 `model.safetensors` 已在，但仓库小文件未下齐，`import countgdpp` 报 `ModuleNotFoundError: No module named 'util'`（顶层 `from util.slconfig import SLConfig`）；等 76/76 文件齐（18:29:54）后重跑通过。日志提示 `Custom CUDA ops not found; using the pure-PyTorch deformable attention`，即未编译自定义 deformable attention 扩展时自动走纯 PyTorch 实现，CPU 前向可跑。
    → 处理：smoke 脚本先检查 `util/slconfig.py` + `models/GroundingDINO/groundingdino.py` 才加载；只读权重目录时导入前 `sys.dont_write_bytecode=True`（否则会在 `models/` 下生成 `__pycache__`）；判断"仓库就绪"看 manifest 的 76/76，而不是只看权重文件。

## 8. 未验证项（明确清单）

- **GPU 相关（全部未验证）**：CUDA 版 torch 安装、`torch.cuda.is_available()`、cu129/cu126/cu130/cu124/cu121 驱动兼容、显存/速度、多卡、bf16/AMP、flash-attn/xformers（未装）、GPU 训练/推理。
- **云 main 运行期**：`transformers 4.49.0 + torch 2.13.0` 的真实 import/模型加载/前向；`peft`/`trl` 训练循环（本地仅 import/小模型 LoRA）；`count-anything` 的 import 与前向（依赖 Linux triton/decord）；`libreyolo` 的 import / `LibreFOMO(size="s")` / 前向；CountGD++ 在云上的加载与 `count()`；BERT 路径注入（本地 BERT 已由 code-deps 实测）。
- **relsgg**：DINOv3 两类在 5.14.1 中仅做了 wheel 文件级核对；relsgg `from_checkpoint` / `predict` 在真实 C 权重上未跑（C 权重已落盘且 manifest complete，但本机无可行 torch/transformers 组合，需云上 `.venv-cloud-relsgg` 验证）；`scipy 1.18.1`/`opencv 5.1.0.95`/`pycocotools 2.0.11` 等只在 Linux 解析级验证。
- **CountGD++**：本地 CPU 加载+前向已通过（§4.6，2026-12-17 权重落盘后补测）；**云上**（torch 2.13.0 + transformers 4.49.0）加载/前向未验证；`count=16` 不是准确率评测，未做数据集评估/阈值调参。
- **权重就绪度（本报告最后更新时，2026-12-17 18:36）**：A3/B3/SLM2/BERT/D 中（CountGD++ 76/76）/C3（13/13、13/13、12/12）/D 小（LibreFOMOs-point.pt）/D 大（7/7 文件、3,624,005,640 B；`count_anything.pt` 3,565,313,633 B，sha256 `2f84be3c…0f92`，`manifests/agents/download_manifest_hf.json` 记录 complete）均已落盘并校验；models-hf check-only 复核 18:36:40 全 8 模型 137/137 文件通过。**权重完整 ≠ 云上加载通过**：C3、D 小、D 大仍需在云端对应 venv 验证（本地不可加载，D 大不做前向）。
- **精度/性能**：A/B 的合成图前向不是准确率；B 三档真实示例图由 Lead 验证（small/medium 置信度 0.55–1.0、large 0.998–1.0；见项目 `AGENTS.md`）；CountGD++ `count=16` 为单张图单 prompt 输出、未对真值；未做完整测试集评估；Qwen 生成未做质量评测；CPU 时延（0.5B 5.1s/24tok、1.5B 45.8s/24tok、CountGD++ 加载 4.0s + 前向 33.2s）仅本机单次观测。
- **数据集**：`datasets 3.6.0` 只做了内存小表 `from_dict/map`；未下载/加载任何真实训练数据集；`datasets` 与 `pyyaml`/`fsspec` 等版本与实验脚本的兼容性以实验代码为准。
- **部署/云平台**：`setup_cloud.sh` 未在 Docker/Kubernetes/租用 GPU 上跑过；`nvidia-smi` 字段解析按常见格式编写，若平台输出异常需调整（脚本有 `|| true` 与 warn 兜底）。
- **许可/合规**：本报告不评估模型/代码许可；relsgg 代码 AGPL-3.0、DINOv3 权重许可、SAM3 gated 等见 `third_party/LOADING.md` 与 `docs/06`。
- **本报告未验证**：任何"12 个模型全部本地加载通过"或"GPU 实测"的说法均不成立。

## 9. 复现命令

```bash
# 本地（Intel mac，沙箱禁止写 home）
cd ADTL && source scripts/env/env.sh
.venv/bin/python scripts/env/verify_env.py            # import 检查
.venv/bin/python scripts/env/smoke_test.py            # import + B 三档 + Qwen tokenizer
.venv/bin/python scripts/env/smoke_test.py --generate # + Qwen-0.5B 生成
.venv/bin/python scripts/env/smoke_a_group.py         # A 三档
.venv/bin/python scripts/env/smoke_research_stack.py  # 研究栈
.venv/bin/python scripts/env/smoke_local_models.py --countgd  # CountGD++（已就绪，本地 CPU 前向通过）
.venv/bin/python -m pip freeze                        # 当前精确版本

# 云上（Linux GPU；默认 main；新训练用 --target train；旧 C 组用 --target relsgg；--target all = 三个都装）
bash env/setup_cloud.sh --dry-run --cpu               # 先看命令
bash env/setup_cloud.sh --target train                # 新 12 节点训练环境 .venv-train（不训练）
bash env/setup_cloud.sh --target all                  # 安装 main + relsgg + train（不训练）
bash env/setup_cloud.sh --cuda cu126 --target all     # 驱动较旧时
bash env/setup_cloud.sh --cuda cu124 --target main    # 驱动更旧、只要旧 main 时

# 云规格解析复现（在任意能装 uv 的机器上；不需要 GPU）
uv pip compile --python-platform x86_64-manylinux_2_28 --python-version 3.12 \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match <input.in> -o resolved.txt
```

云上首次运行后请把 `setup_cloud.sh` 输出、`pip freeze`、以及各模型的加载/前向日志存到 `logs/`，并回填本报告的"未验证项"。

## 11. 新 12 节点训练环境（train，2026-12-17 晚新增；task-7）

> 背景：2026-12-17 晚用户确认新方案（权威：`docs/10_模型复用统一接口与数据方案.md`、`docs/12_云GPU选型与训练环境建议.md`；
> 数据确认见 `docs/11`）。新 12 节点：A/B/D 用 ResNet-18/50/ViT-B（ImageNet 初始化/自训），B 中/大复用 0-ma，C 只复用 relsgg
> 视觉 backbone，统一四头接口；旧 main/relsgg 保留给旧资产/旧 D 基线/旧 C 全模型。
>
> **本节所有"验证"都是依赖解析级 / wheel 级 / 静态键名与类核对级 / 旧 .venv 机制演练；没有任何 GPU 实测，也没有在 `.venv-train` 里运行过。**
> 关键结论（静态/解析级）：
> 1. **C 的 q/v bias 问题可用 transformers 5.16.1 的 DINOv3ViT 忠实保留**（`query_bias/value_bias=True`、`key_bias=False`
>    与 checkpoint 的 q/v/o bias、无 k bias 逐项一致）；**不要用 timm 的 DINOv3 ViT 直接映射**（qkv 无 bias → 丢参数）；也不必装 relsgg 代码（AGPL）。
> 2. **A/B/D**：timm（ResNet-18/50）与 transformers（ViT/ResNet）的加载机制在旧 `.venv`（timm 1.0.25 / transformers 4.49）里演练通过；
>    transformers 5.16.1 的类存在性静态核对通过；**5.16.1 下的实际加载待云上探针确认**（旧环境成功不能直接外推）。
> 3. **Qwen tokenizer 类名变了（静态核对）**：transformers 5.16.1 的 wheel 里 qwen2 只有 `Qwen2Tokenizer`（统一 fast 后端，`TokenizersBackend`），
>    **没有 `Qwen2TokenizerFast` 类**；训练代码用 `AutoTokenizer` + `apply_chat_template`，不要做类名断言。
> 4. peft 0.22.0 / trl 1.20.0 的元数据与源码版本门允许 transformers 5.16.1；**运行期（LoRA/SFT）未验证**。

### 11.1 交付物（本轮新增/更新）

- `env/requirements-cloud-train.txt`：**112 pins**（2026-12-18 +`ijson==3.6.0` 数据校验用；见 §11.11），`--target train` → `.venv-train`（Linux x86_64 / py3.12 / cu129）。
- `env/setup_cloud.sh`：新增 `--target train`（以及 `--venv-train`）；`--target all` 现在是 **main + relsgg + train 三个 venv**；
  **默认 target 仍是 main**（兼容旧文档；新训练请显式 `--target train`）。新增 train 的 import/版本/CUDA verify 分支。
- `scripts/env/verify_train_env.py`：上云自检 + 模型加载路径探针（见 §11.7；**未在 .venv-train 实跑**）。2026-12-18 import 检查加入 `ijson`（数据校验用）。
- `env/requirements-local.txt`：补入 `ijson==3.6.0`（Lead 为 CLEVR 大 JSON 流式读取装在本地 `.venv`；**88 pins**）；`logs/env-freeze.txt` 已重生成。
- 日志：`logs/env-train-*.log`、`logs/env-train-resolved.txt` 等，见 §10 列表（解析、轮子/键名核对、timm 检查、旧环境探针演练、dry-run/回归）；
  2026-12-18 补 ijson 的新增日志见 §11.11（`logs/env-train-ijson-*.log` 等）。
- 未改动：`env/requirements-cloud-main.txt`、`env/requirements-cloud-relsgg.txt`、`env/requirements-extra.txt`、旧 `.venv`、
  `configs/`、`docs/`、`README.md`、`AGENTS.md`、`models/`、`datasets/`。旧 main/relsgg target 行为保持。

### 11.2 依赖规格（train，112 pins）与理由

解析：`uv pip compile --python-platform x86_64-manylinux_2_28 --python-version 3.12 --index-url https://pypi.org/simple
--extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match temp_work/env-train-compile/train.in`
→ 111 pins，通过（`logs/env-train-compile.log`、`logs/env-train-resolved.txt`；**只解析，未在 Linux 安装**）。
2026-12-18 补入 `ijson==3.6.0` 后为 **112 pins**；重新解析/静态核对见 §11.11（`logs/env-train-ijson-resolve.log`、`logs/env-train-ijson-resolved.txt`）。

| 包 | train 版本 | 理由 / 证据 |
| --- | --- | --- |
| torch / torchvision | **2.13.0+cu129 / 0.28.0+cu129** | relsgg 上游钉 `torch~=2.13`；C 权重按 transformers 5.16.1 训练；cu126/cu129/cu130 有 2.13.0+0.28.0 cp312 wheel，cu128 没有（§6.2）；默认 cu129（建议驱动 ≥575，未 GPU 验证）。`--cuda cu126/cu130` 为备选；cu124/cu121 不支持 train/relsgg。 |
| transformers | **5.16.1** | 含 DINOv3ViT/ConvNext；**C 的 ViT backbone_config 记录 `transformers_version=5.16.1`**；与 5.14.1 的 DINOv3 配置代码完全相同、modeling 仅 `register_buffer→nn.Buffer` 与 `@auto_docstring` 两处非参数改动；5.16.1 在 relsgg 上游 `~=5.14` 内。旧 relsgg venv 仍 5.14.1（未改）。 |
| numpy | **2.5.1** | transformers 5.x/DINOv3 训练栈；与 main 的 1.26.4 不同（main 保留给 CountGD++）。 |
| timm | 1.0.32 | A/D 的 ResNet-18/50（timm 格式权重）；本机旧 .venv 用 1.0.25 做格式验证（§11.4）。 |
| peft / trl | 0.22.0 / 1.20.0 | peft 0.22 源码要求 transformers≥5.6（有 ≥5.15/≥5.17 分支）；trl 1.20 元数据要求 `transformers!=5.25.0,>=4.56.2`、`datasets>=4.7.0`、`pyarrow>=21.0.0`、`torch>=2.6.0`。见 §11.5。 |
| accelerate / datasets | 1.16.0 / 5.2.0 | accelerate 要求 torch≥2.6；datasets 5.2 要求 pyarrow≥24、hub≥1.31,<3。 |
| tokenizers / huggingface-hub / safetensors | 0.23.3 / 1.33.0 / 0.8.0 | transformers 5.16.1 要求 tokenizers≥0.23.1,<0.24、hub≥1.5,<2.0、safetensors≥0.8.0。 |
| torch-geometric / gymnasium / stable-baselines3 | 2.8.1 / 1.4.0 / 2.9.2 | SB3 2.9.2 要求 torch≥2.8,<3.0、numpy<3.0、gymnasium<2.0,≥0.29.1。 |
| tensorboard / matplotlib / scikit-learn / networkx / einops / pytest | 2.22.0 / 3.11.2 / 1.10.0 / 3.7 / 0.8.2 / 9.2.0 | 训练日志/画图/指标/拓扑与 GNN/测试。 |
| bitsandbytes | 0.51.0 | 24GB 卡 QLoRA 可选（Linux x86_64 有 `py3-none-manylinux_2_24` wheel）；**未验证 GPU 端可用性**。48GB 全参/LoRA 不需要。 |
| pyarrow / pandas / scipy / pillow / pyyaml / tqdm | 26.0.1 / 3.1.2 / 1.18.1 / 13.0.0 / 6.0.5 / 4.70.2 | 数据/指标/图像/配置。 |
| ijson | 3.6.0 | **2026-12-18 补入（数据校验用，不参与训练）**：`scripts/verify_datasets.py` 与 `prepare_datasets.py` 顶层 `import ijson`；与本地 `.venv` 同版本；云上按 runbook 跑数据校验需要。见 §11.11。 |
| setuptools / sympy / triton / cuda-* / nvidia-* | 84.2.1 / 1.14.0 / 3.7.1 / cu12.9 组 | 由 cu129 的 torch 2.13 wheel 解析得到；非 cu129 profile 时脚本会放开这些钉子由所选 torch 决定。 |

**与 main / relsgg 的差异**

| | main（旧） | relsgg（旧） | **train（新）** |
| --- | --- | --- | --- |
| 用途 | 旧资产/旧 D 参考（CountGD++、libreyolo、count-anything…） | 旧 C 组完整 relsgg 模型 | **新 12 节点训练主环境**（A/B/D + C backbone + SLM + 训练栈） |
| transformers / numpy | 4.49.0 / 1.26.4 | 5.14.1 / 2.5.1 | **5.16.1 / 2.5.1** |
| torch/torchvision | 2.13.0+cu129 / 0.28.0+cu129 | 同左 | 同左 |
| 特有内容 | count-anything/libreyolo/opencv/pycocotools/onnx + libreyolo --no-deps | relsgg editable + opencv 5.1/scipy 1.18/pycocotools | peft 0.22/trl 1.20/accelerate 1.16/datasets 5.2/SB3 2.9.2/tensorboard/sklearn/bitsandbytes；**不含 relsgg、CountGD++、libreyolo、opencv、onnx**；含 ijson 3.6.0（仅数据校验用） |

不包含：`flash-attn`/`xformers`/`deepspeed`（未装；Qwen 用 sdpa/eager）；`opencv`/`pycocotools`/`onnx`（新四头训练不依赖）；
relsgg 代码（AGPL；C 只用 backbone 权重）。**ijson 已补入（2026-12-18，数据校验用，不参与训练）**。

### 11.3 C 的 DINOv3 忠实加载：证据与方案

从 `models/agents/C-spatial/{small,medium,large}/model.pth`（旧 ref 权重，**只读**）读出 `backbone_config` 与 `model` state dict：

| 新节点 | 旧 ref checkpoint | backbone_config.model_type | transformers_version | 配置 | HF backbone tensors | q/v/k bias | 仅 relsgg 的参数（应丢弃） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C-small | `ref-C-spatial-medium`（vits16plus） | `dinov3_vit` | **5.16.1** | hidden 384, 12 层, 6 头, patch16, 4 registers, gated MLP | 235 | **q=12, v=12, k=0** | `backbone.layer_weights` |
| C-medium | `ref-C-spatial-small`（convnext-tiny） | `dinov3_convnext` | 4.56.0.dev0 | hidden_sizes [96,192,384,768], depths [3,3,9,3] | 180 | 无 attention bias | `backbone.layer_weights`、`backbone.stage_proj.*`、`backbone.stage_norm.*` |
| C-large | `ref-C-spatial-large`（vitb16） | `dinov3_vit` | **5.16.1** | hidden 768, 12 层, 12 头, patch16, 4 registers, 非 gated MLP | 211 | **q=12, v=12, k=0** | `backbone.layer_weights` |

- 5.16.1 **wheel 源码核对**（`logs/env-train-wheel-compat.log`）：`DINOv3ViTConfig` 默认 `query_bias=True, key_bias=False,
  value_bias=True, proj_bias=True`；`DINOv3ViTAttention` 的 `q_proj/k_proj/v_proj/o_proj` 分别用这四个开关；
  与 checkpoint 中 `q_proj.bias/v_proj.bias/o_proj.bias` 存在、`k_proj.bias` 缺失**逐项一致**。
- 5.16.1 的 DINOv3 属性名与 checkpoint 键名逐项对齐：ViT `embeddings.{cls_token,mask_token,register_tokens,patch_embeddings}`、
  `model.layer.N.{norm1, attention.{q,k,v,o}_proj, layer_scale1/2.lambda1, norm2, mlp.{up,down,gate}_proj}`、`norm`；
  ConvNeXt `model.stages.N.{downsample_layers, layers}`、顶层 `layer_norm`。丢弃 relsgg 的多层融合参数后，HF backbone 应可
  `missing=0, unexpected=0` 加载（**键名/形状静态核对；运行未验证**）。
- 加载方案（探针已实现；若写训练代码可复用）：
  ```python
  ck = torch.load(ckpt, map_location="cpu", weights_only=False)
  # 将 ck["backbone_config"] 写成临时 config.json；cfg = AutoConfig.from_pretrained(tmpdir)
  # model = DINOv3ViTModel(cfg) 或 DINOv3ConvNextModel(cfg)   # 按 cfg.model_type
  sd = {k[len("backbone.model."):]: v for k, v in ck["model"].items() if k.startswith("backbone.model.")}
  missing, unexpected = model.load_state_dict(sd, strict=False)   # 期望 0/0
  ```
- **不采用 timm DINOv3 映射**：timm 的 DINOv3 ViT qkv 无 bias（AGENTS 初探），而本 checkpoint 的 q/v/o bias 是训练参数，
  直接映射会丢参数；transformers 5.16.1 的 DINOv3ViT 原生支持这些 bias。**不安装 relsgg 代码**（AGPL）：新方案只复用视觉 backbone
  权重；DINOv3 权重许可约束仍在（见 docs/10/06）。多层特征（relsgg 的 layer_weights/stage_proj）如何融合由四头接口自行实现，
  不属于环境任务。
- 待云上验证：`AutoConfig.from_pretrained` 能否读入 checkpoint 内嵌的旧 config（ViT 5.16.1 / ConvNeXt 4.56.0.dev0）；
  `load_state_dict` 是否 0/0；前向是否可跑；`verify_train_env.py --load-models` 就是为此写的。

### 11.4 A/B/D 加载路径评估

| 新节点 | 权重（只读已落盘资产） | 加载器 | 已有证据 | 5.16.1 状态 |
| --- | --- | --- | --- | --- |
| A-small / B-small / D-small | `models/initializers/timm-resnet18.a1_in1k` | timm `create_model('resnet18')` + `load_state_dict` | 旧 .venv（timm 1.0.25）strict 0/0，前向 (1,1000)（`logs/env-train-timm-init-check.log`） | 旧环境成功；**train 的 timm 1.0.32 待云上探针** |
| A-medium / D-medium | `models/agents/A-color/medium`（resnet50 timm） | timm | 旧 .venv 0/0，前向 (1,1000) | 同上 |
| A-large / D-large | `models/agents/A-color/large`（ViT-B/16 ImageNet，1000 类） | transformers `AutoModelForImageClassification` | 旧 .venv（4.49）加载/前向 OK（`logs/env-train-probe-local-oldenv.log`）；5.16.1 wheel 有 `ViTForImageClassification`（`modeling_vit.py`）与映射 | **待云上探针** |
| B-medium | `models/agents/B-shape/medium`（0-ma ResNet-50，6 类头） | transformers `AutoModelForImageClassification` | 旧 .venv 加载/前向 (1,6)；5.16.1 wheel 有 `ResNetForImageClassification` | **待云上探针**；6 类头需换 3 类头（训练/接口代码） |
| B-large | `models/agents/B-shape/large`（0-ma ViT-B，6 类头） | transformers `AutoModelForImageClassification` | 旧 .venv 加载/前向 (1,6) | 同上 |
| C 三档 | 见 §11.3 | transformers DINOv3ViT/ConvNext | 键名/偏置/类存在性静态核对通过 | **待云上探针** |
| Qwen2.5 0.5B/1.5B | `models/slm/Qwen2.5-*` | `AutoTokenizer` / `AutoModelForCausalLM` | 旧 .venv（4.49）tokenizer+生成通过（§4.4）；5.16.1 有 `qwen2`（`Qwen2ForCausalLM`/`Qwen2Tokenizer`）与映射 | **待云上探针**；静态核对：tokenizer 类名为 `Qwen2Tokenizer`（无 `Qwen2TokenizerFast` 类） |

- 旧 A-small（mobilenetv3）与 B-small（mit-b0）被新 ResNet-18 替换，仅作为 reference_agents 保留；B 的 0-ma 6 类头不沿用（新 3 类头）。
- 说明：旧 .venv 的 4.49 实测**只证明权重文件与加载方式本身可用**，不能证明 5.16.1 下可用；5.16.1 的实际加载由
  `verify_train_env.py --load-models` 在云上确认。

### 11.5 peft / trl / 研究栈 与 transformers 5.16.1 的兼容性（静态）

- **peft 0.22.0**：`peft/import_utils.py` 有 `is_transformers_ge_v5_6_0` 版本门，低于 5.6 直接报错；并有 ≥5.15（`per_layer_config` 等）、
  ≥5.17 分支。5.16.1 ≥ 5.6 且其 >=5.15 分支相关（MoE/多头注意力的兼容处理）——**import 层面的门可通过；LoRA 运行期待云上验证**。
- **trl 1.20.0**：METADATA `transformers!=5.25.0,>=4.56.2`、`datasets>=4.7.0`、`pyarrow>=21.0.0`、`torch>=2.6.0`、`accelerate>=1.12.0`；
  源码对 5.0/5.3/5.4/5.8/5.13/5.15/5.18/5.23 等有分支（部分特性如 assistant-only loss 需 ≥5.18；纯文本 SFT 不受该条限制）。
  5.16.1 在声明范围内；**SFTTrainer 运行期未验证**。
- **accelerate 1.16.0**（torch≥2.6）、**datasets 5.2.0**（pyarrow≥24、hub≥1.31,<3）、**SB3 2.9.2**（torch≥2.8,<3.0、numpy<3.0、gymnasium<2.0）、
  **gymnasium 1.4.0**、**torch-geometric 2.8.1**、**tensorboard 2.22.0**：元数据约束与 torch 2.13.0/numpy 2.5.1 兼容，Linux 解析通过。
- 旧 main 的 peft 0.17.1/trl 0.17.0 是给 transformers 4.49 的，**不用于 train**；train 的 SLM 微调应用 peft 0.22/trl 1.20（或自写训练循环）。
- **全部为元数据/源码静态核对 + 依赖解析；没有跑过任何 LoRA/SFT/RL 训练**。

### 11.6 setup_cloud.sh 的 train target 与 dry-run 证据

- `--target main|relsgg|train|all`；**默认 main 不变**；`all` = main + relsgg + train 三个 venv；新增 `--venv-train`（默认 `.venv-train`）。
- train 与 relsgg 一样要求 profile 对应 torch 2.13.*（cu129/cu126/cu130/cpu）；`--cuda cu124/cu121 --target train|relsgg|all` 会报错并提示。
- 非 cu129 profile 时自动放开 requirements 中 torch 耦合钉子（sympy/triton/nvidia-*/cuda-*）；cu129+2.13.0 保留全部精确钉子
  （train：**110** 个；main：141；relsgg：60）。cu126/cpu：train **91**、main 122、relsgg 41。
  （2026-12-18 补 ijson 后 train 保留钉 +1：109→110、90→91；已重跑下面全部 dry-run 日志。）
- train 的 verify 分支：import 训练栈、断言 transformers≥5.6、DINOv3/ViT/ResNet/Qwen2 类可导入、bitsandbytes 仅告警、CUDA 检查（exit 2/3）。
- **dry-run 证据**（均在 mac；cu129/cu126 分支用**伪造的 `nvidia-smi`（DRYRUN-FAKE-GPU，仅 PATH 中存在）**演练参数，不代表 GPU 验证）：
  - `logs/env-train-dryrun-cpu.log`（`--cpu --target train`：保留 91 钉）、`logs/env-train-dryrun-cu129.log`（保留 110）、
    `logs/env-train-dryrun-cu126.log`（cu126：保留 91）、`logs/env-train-cu124-reject.log`（cu124 被拒绝，exit 1）；
  - `logs/env-train-dryrun-all-cpu.log`（三个 venv：122/41/91）、`logs/env-train-dryrun-cu129-all.log`（141/60/110）；
  - 旧 target 回归：`logs/env-train-regression-main-cpu.log`（122）、`logs/env-train-regression-relsgg-cpu.log`（41），行为未变；
  - `--cuda cu124 --target train` 报错文案已人工验证（exit 1，提示仅 cu129/cu126/cu130 或 `--target main`）。
- **未在真实 Linux/GPU 上运行**；`setup_cloud.sh` 仍只做过 `bash -n` 与 `--dry-run`。

### 11.7 探针脚本 `scripts/env/verify_train_env.py`

- 用途：`--load-models` 时依次检查：训练栈 import（含 2026-12-18 新加的 `ijson`，数据校验用）、timm ResNet-18 初始化、timm ResNet-50、HF ViT-B（A-large）、HF ResNet-50（B-medium）、
  HF ViT-B（B-large）、C 三档 backbone（`backbone_config` → AutoConfig → DINOv3ViT/ConvNext → 只取 `backbone.model.*` →
  断言 missing/unexpected=0、ViT q/v bias 保留 → CPU 前向）、Qwen2.5 tokenizer（+ `--load-slm` 可选加载 0.5B 生成 8 tokens）。
  缺文件会 SKIP；其它失败计入 FAILURES 并退出 1。
- 本机验证程度：`py_compile` 通过；在**旧 `.venv`（torch 2.2.2 / transformers 4.49.0）**里跑过一次 `--load-models` 作机制演练
  （`logs/env-train-probe-local-oldenv.log`）：timm ResNet-18/50、HF ViT-B（A-large）、HF ResNet-50/ViT-B（B-medium/large）、
  Qwen tokenizer 均通过；C 因 4.49 没有 DINOv3 模块而按预期失败；旧 .venv 缺 sklearn/tensorboard 也被如实记录。
  **这不是 train 环境的结果**；`.venv-train` 下未运行过本脚本。
- 上云运行（装完 train 后）：
  ```bash
  .venv-train/bin/python scripts/env/verify_train_env.py --load-models
  .venv-train/bin/python scripts/env/verify_train_env.py --load-models --load-slm
  ```
  建议把输出存到 `logs/env-train-cloud-*.log` 并回填本节（尤其 C 的 AutoConfig/加载结果与 A/B/D 在 5.16.1 下的加载结果）。

### 11.8 未验证项（新训练环境；不得写成已验证）

- 真实安装：`bash env/setup_cloud.sh --target train` 在 Linux + GPU 上的实际执行（本机无 GPU；Intel mac 无法装 torch 2.13）。
- CUDA/驱动：cu129（建议 ≥575）/ cu126 / cu130 与真实 GPU 驱动、显存、bf16、多卡。
- **transformers 5.16.1 + torch 2.13.0 运行期**：import、A/B/D 加载与前向、Qwen2.5 加载/生成、DINOv3 加载/前向。
- **C backbone 转换**：`AutoConfig.from_pretrained` 读入 ViT（5.16.1）与 ConvNeXt（4.56.0.dev0）内嵌 config 的实际表现；
  `load_state_dict` 0/0；forward 形状；多层特征融合实现（接口任务）。
- **peft/trl 运行期**：Qwen LoRA/SFT、torch-geometric GNN 训练、SB3 RL 训练；bitsandbytes QLoRA（24GB 卡）。
- 四头接口原型的前向/反传、显存/时长（docs/12 的估算未实测）；数据加载与训练脚本（尚未实现）。
- 新 12 节点最终权重尚未训练；`models/` 里的新节点权重只有初始化/复用源。
- `Qwen2Tokenizer` 在 5.16.1 下的 `apply_chat_template`/生成行为（仅静态确认类与 tokenizer 文件存在）。
- `--target all` 会建 3 个 venv（旧 main+relsgg+train）；旧文档写"all=两个"的地方需 Lead 更新（我未改 README/AGENTS/docs）。

### 11.9 上云第一步（建议顺序，未执行）

```bash
cd ADTL
bash env/setup_cloud.sh --target train 2>&1 | tee logs/env-train-cloud-install.log
.venv-train/bin/python scripts/env/verify_train_env.py --load-models 2>&1 | tee logs/env-train-cloud-probe.log
# 可选
.venv-train/bin/python scripts/env/verify_train_env.py --load-models --load-slm 2>&1 | tee logs/env-train-cloud-probe-slm.log
# 然后才是 docs/07/12 的 E0/E1：verify_models.py、数据校验、四头接口/容量探针
```

若 C 的探针失败：优先看是否 `AutoConfig` 拒绝旧 config 键（记录报错，反馈 Lead；可评估用 5.14.1/清理 config kwargs 等方案，**不要**
改用 timm 丢 bias 映射或静默丢参数）。若 A/B/D 在 5.16.1 下加载失败：保留报错信息；旧 main 4.49 成功不可作为 5.16.1 通过的证据。

### 11.10 本地 pin 计数与文档联动

- pin 数：**local 88**（+ijson）、main 143、relsgg 62、**train 112**（+ijson 数据校验，2026-12-18）。
- 需要 Lead/research-docs 更新的旧文档数字（我未改 `README.md`/`AGENTS.md`/`docs/*`）：本地 `.venv` 87→**88**（ijson 3.6.0）；
  `--target all` 从"两个 venv"改为**三个**（main+relsgg+train）；新训练入口 `--target train` / `.venv-train`；
  `docs/12` §3 的"新训练环境名字待定"可写为 `train`（`.venv-train`）；docs/04/06/07 里旧两套 venv 的表述可补一句 train；
  **train pin 数 111→112**（+ijson，数据校验用；如旧文档/runbook 写 111 或不含 ijson 请同步）。

### 11.11 2026-12-18 补入 `ijson==3.6.0`（cloud-train；Lead 要求：云上数据校验 runbook 可跑）

- **缺口**：`scripts/verify_datasets.py` 顶层 `import ijson`（并 `from prepare_datasets import ...`；`prepare_datasets.py` 也 `import ijson`），
  而 `env/requirements-cloud-train.txt` 原先不含 ijson（注释写"数据预处理已本地完成，训练不需要"）→ 云上 `.venv-train` 按 runbook 跑
  `verify_datasets.py` 会 `ModuleNotFoundError: ijson`。Lead 2026-12-18 要求补入；`setup_cloud.sh` **未改逻辑**（它直接安装 requirements 文件）。
- **改动**：
  - `env/requirements-cloud-train.txt`：+`ijson==3.6.0`（与本地 `.venv` 同版本）→ **112 pins**；头部/注释更新（"不包含"移除 ijson，注明仅数据校验用）；
  - `scripts/env/verify_train_env.py`：训练栈 import 检查加入 `ijson`（云上探针会打印版本；非训练依赖）；
  - `env/README.md`、`env/REPORT.md`：pin 数 111→112、`不含 ijson`/`云 train 不需要` 表述更新；`logs/env-files.sha256` 重新生成。
- **静态核对（本机 mac；只做解析/下载/静态扫描；未在 Linux/GPU 安装或运行）**：
  - **依赖解析**：`uv pip compile`（目标 `x86_64-manylinux_2_28` / Python 3.12 / cu129，`--index-strategy unsafe-best-match`）：
    - 从 `train-ijson.in`（= `train.in` + `ijson==3.6.0`）fresh 解析 → **112 pins**；结果 `temp_work/env-train-ijson/resolved-from-inputs.txt`；
    - 把 `env/requirements-cloud-train.txt` 自身（112 个钉）作为输入 compile → **112 pins，与文件逐项完全一致**（证明整套钉子相容、均可解析）；
    - fresh 与文件差异：**只有 `filelock` 4.6.1→4.6.2**（12-17 之后 PyPI 上游更新；文件保留原钉 4.6.1，它仍在当前索引可解析）；与 12-17 的
      `logs/env-train-resolved.txt`（111 pins）相比差异 = +ijson、filelock 4.6.1→4.6.2。ijson 本身无 Requires-Dist（仅 Requires-Python>=3.10），
      不引入新的传递依赖。日志 `logs/env-train-ijson-resolve.log`、结果 `logs/env-train-ijson-resolved.txt`。
  - **wheel 存在性**：`pip download --no-deps --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12
    --implementation cp --abi cp312 ijson==3.6.0` → 下载成功
    `ijson-3.6.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl`（150,188 B；
    sha256 `c14d568d31a322e8ed7e9735f6e355608a23cc6ff4b5da843515089dae4cbf5f`，与 PyPI JSON 记录一致；28 个文件）。
    日志 `logs/env-train-ijson-wheel.log`；wheel 留在 `temp_work/env-train-ijson/wheel/`（可删）。
  - **依赖覆盖**：AST 扫描：`verify_datasets.py` 第三方/本地 import = `PIL`、`ijson`、`prepare_datasets`；`prepare_datasets.py` 第三方 = `ijson`；
    cloud-train 已有 `pillow==13.0.0` + 新增 `ijson==3.6.0` → 覆盖；其余为 stdlib/本地模块。日志 `logs/env-train-ijson-imports.log`。
  - **dry-run**：`setup_cloud.sh --dry-run` 重跑（不安装；cu profile 用 `.cache/tmp/bin/nvidia-smi` 伪造仅演练参数）：
    train 保留钉 109→**110**（cu129）/90→**91**（cpu/cu126）；`--target all` → 141/60/**110**（cu129）、122/41/**91**（cpu）；
    main/relsgg 回归不变（122/41）；`--cuda cu124 --target train` 仍 exit 1 拒绝。日志见 §11.6 列表（均已重生成）。
  - **本地旁证（非 train）**：`.venv`（88 包，含 ijson 3.6.0 / pillow 13.0.0）中 `verify_datasets.py --help` → exit 0；仅说明脚本 import 需求可满足。
  - `bash -n env/setup_cloud.sh` exit 0；`py_compile scripts/env/verify_train_env.py` 通过。
- **替代方案**：可把 `verify_datasets.py` 改用标准库 `json`（CLEVR 大 JSON 全量读内存）以避免 ijson；但会改变流式验证语义/内存占用，
  并与本地/数据准备脚本不一致。按 Lead 要求用最小改动加 `ijson==3.6.0`（与 local 同版本）；若后续不允许新依赖再评估 stdlib 改写。
- **仍未验证**：Linux `.venv-train` 实际安装、`verify_datasets.py` 在 cloud-train（py3.12 / numpy 2.5.1 / pyarrow 26）下全量运行（数据在云上）、
  GPU。wheel/解析通过 ≠ 安装/运行验证。上云后建议：
  ```bash
  .venv-train/bin/python -c "import ijson, PIL; print('ijson', ijson.__version__, 'pillow', PIL.__version__)"
  .venv-train/bin/python scripts/verify_datasets.py --help
  # 然后按 runbook 跑全量数据校验
  ```

## 10. 文件清单与校验

- 环境/脚本（sha256 见 `logs/env-files.sha256`，**2026-12-18 因 ijson 补入重新生成**，含本文件自身；若之后有改动请重新生成）：
  `env/README.md`, `env/REPORT.md`, `env/requirements-local.txt`, `env/requirements-cloud-main.txt`,
  `env/requirements-cloud-relsgg.txt`, `env/requirements-cloud-train.txt`, `env/requirements-cloud.txt`, `env/setup_cloud.sh`,
  `scripts/env/env.sh`, `scripts/env/verify_env.py`, `scripts/env/verify_train_env.py`, `scripts/env/smoke_local_models.py`,
  `scripts/env/smoke_a_group.py`, `scripts/env/smoke_research_stack.py`, `scripts/env/smoke_test.py`。
- 证据日志：`logs/env-freeze.txt`、`logs/env-install-core.log`、`logs/env-install-datasets.log`、
  `logs/env-install-cv2.log`、`logs/env-verify-models.log`、
  `logs/env-smoke-a-group.log`、`logs/env-smoke-local-models.log`、`logs/env-smoke-qwen-1.5b.log`、
  `logs/env-smoke-research-stack.log`、`logs/env-smoke-test-entry.log`、`logs/env-smoke-countgd.log`、
  `logs/cloud-main-compile.log`、`logs/cloud-main-resolved.txt`、`logs/cloud-relsgg-compile.log`、
  `logs/cloud-relsgg-resolved.txt`、`logs/setup-cloud-dryrun-*.log`、`logs/smoke_test_models.json`。
  （另：Lead 独立复跑的 CountGD++ 日志 `logs/smoke_countgd.out` 亦可作旁证。）
- **新训练环境（task-7）证据日志**：`logs/env-train-resolved.txt`、`logs/env-train-compile.log`（Linux 依赖解析 111 pins；历史）；
  **2026-12-18 +ijson（112 pins）**：`logs/env-train-ijson-resolve.log`、`logs/env-train-ijson-resolved.txt`、
  `logs/env-train-ijson-wheel.log`、`logs/env-train-ijson-imports.log`（§11.11）、
  `logs/env-train-wheel-compat.log`（transformers 5.16.1/5.14.1、DINOv3 类/偏置、peft/trl 门、C checkpoint 键名核对）、
  `logs/env-train-timm-init-check.log`（旧 .venv timm 初始化/ResNet-50 加载）、`logs/env-train-probe-local-oldenv.log`
  （探针脚本在旧 .venv 的机制演练；非 train 结果）、`logs/env-train-dryrun-cpu.log`、`logs/env-train-dryrun-cu129.log`、
  `logs/env-train-dryrun-all-cpu.log`、`logs/env-train-dryrun-cu129-all.log`、`logs/env-train-regression-main-cpu.log`、
  `logs/env-train-regression-relsgg-cpu.log`（dry-run/回归；cu129/cu126 用伪造 nvidia-smi 演练）、
  `logs/env-train-dryrun-cu126.log`、`logs/env-train-cu124-reject.log`（2026-12-18 已按 112 pins 重跑；train 保留钉 110/91）。
  上云后应新生成 `logs/env-train-cloud-install.log` / `logs/env-train-cloud-probe.log`（§11.9 命令；本机不存在——不要当已有证据）。
  轮子文件留在 `temp_work/env-train-wheel/`（transformers 5.14.1/5.16.1、peft 0.22.0、trl 1.20.0 的 wheel，共约 25MB；
  仅用于源码核对，不属于运行时依赖；可删，删后 `env-train-wheel-compat.log` 仍是记录）。
- 上游证据：`third_party/LOADING.md`、`third_party/RelateAnything/pyproject.toml`、`third_party/SOURCES.json`、
  `manifests/agent*/…`、`manifests/slm/…`、`manifests/deps/…`（code-deps / 下载队友产出）。
- 维护边界：task-3 写范围为 `ADTL/.venv`、`ADTL/env`、`ADTL/scripts/env`、`ADTL/.cache`、`ADTL/logs`；
  task-7 写范围为 `env/**`、`scripts/env/**`、`logs/env*`、`temp_work/env-train-*`。两轮均未改动
  `models/`、`third_party/`、`configs/`、`docs/`、`README.md`、`AGENTS.md`、`datasets/`；`env/requirements-extra.txt` 归 code-deps。
