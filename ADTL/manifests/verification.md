# ADTL 模型库校验报告

- 生成时间（UTC）：2026-12-18T09:30:34Z
- 校验对象：16 个资产条目（reference_agents 12、initializers 1、SLM、依赖）
- 新 12 节点初始化源就绪：12/12（最终自训权重待 GPU 阶段产出）
- 资产结论：✅ 全部完整且校验通过

| ID | 类型 | 来源 | Repo | 文件 | 字节 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| ref-A-color-small | reference_agents | modelscope | `timm/mobilenetv3_small_100.lamb_in1k` | 5/5 | 10248495 | ✅ complete |
| ref-A-color-medium | reference_agents | modelscope | `timm/resnet50.a1_in1k` | 5/5 | 102510573 | ✅ complete |
| ref-A-color-large | reference_agents | modelscope | `google/vit-base-patch16-224` | 6/6 | 346371518 | ✅ complete |
| ref-B-shape-small | reference_agents | huggingface_mirror | `0-ma/mit-b0-geometric-shapes` | 6/6 | 13311160 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| ref-B-shape-medium | reference_agents | huggingface_mirror | `0-ma/resnet-geometric-shapes` | 5/5 | 94340058 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| ref-B-shape-large | reference_agents | huggingface_mirror | `0-ma/vit-geometric-shapes-base` | 5/5 | 343240528 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| ref-C-spatial-small | reference_agents | huggingface_mirror | `maelic/relsgg-convnext-tiny` | 13/13 | 575025795 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| ref-C-spatial-medium | reference_agents | huggingface_mirror | `maelic/relsgg-vits16plus` | 13/13 | 532288508 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| ref-C-spatial-large | reference_agents | huggingface_mirror | `maelic/relsgg-vitb16` | 12/12 | 566647693 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| ref-D-count-small | reference_agents | modelscope | `LibreYOLO/LibreFOMOs-point` | 5/5 | 118818 | ✅ complete |
| ref-D-count-medium | reference_agents | huggingface_mirror | `nikigoli/CountGDPlusPlus` | 76/76 | 941542569 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| ref-D-count-large | reference_agents | huggingface_mirror | `MengqiLei/count-anything` | 7/7 | 3624005640 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |
| resnet18-a1-in1k | initializers | modelscope | `timm/resnet18.a1_in1k` | 5/5 | 46848172 | ✅ complete |
| SLM-Qwen2.5-1.5B-Instruct | slm | modelscope | `Qwen/Qwen2.5-1.5B-Instruct` | 11/11 | 3098973449 | ✅ complete |
| SLM-Qwen2.5-0.5B-Instruct | slm | modelscope | `Qwen/Qwen2.5-0.5B-Instruct` | 11/11 | 999604128 | ✅ complete |
| bert-base-uncased | deps | huggingface_mirror | `bert-base-uncased` | 8/8 | 441170320 | ✅ complete (sha256 computed & recorded; not exposed by HF tree for git blobs) |

## 新 12 节点（cluster_nodes）

> 这些是新研究方案的节点定义；最终权重需在 GPU 阶段训练/适配后产出。下表校验其**初始化来源**是否已在本地完整就绪。

| 节点 | 别名 | 档位 | 主干参数(M) | 初始化来源 | 来源就绪 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| A-color-small | Ben | small | 11.69 | initializer:resnet18-a1-in1k | ✅ ok | initializer_ready_self_train_pending |
| A-color-medium | Tom | medium | 25.56 | reference:ref-A-color-medium | ✅ ok | init_ready_self_train_pending |
| A-color-large | Alice | large | 86.57 | reference:ref-A-color-large | ✅ ok | init_ready_self_train_pending |
| B-shape-small | Joe | small | 11.69 | initializer:resnet18-a1-in1k | ✅ ok | initializer_ready_self_train_pending |
| B-shape-medium | Amy | medium | 23.57 | reference:ref-B-shape-medium | ✅ ok | reference_ready_native_head_pending |
| B-shape-large | Jack | large | 85.8 | reference:ref-B-shape-large | ✅ ok | reference_ready_native_head_pending |
| C-spatial-small | Kevin | small | 28.69 | reference:ref-C-spatial-medium | ✅ ok | reference_ready_backbone_extract_head_pending |
| C-spatial-medium | Leo | medium | 30.48 | reference:ref-C-spatial-small | ✅ ok | reference_ready_backbone_extract_head_pending |
| C-spatial-large | Mike | large | 85.66 | reference:ref-C-spatial-large | ✅ ok | reference_ready_backbone_extract_head_pending |
| D-count-small | Frank | small | 11.69 | initializer:resnet18-a1-in1k | ✅ ok | initializer_ready_self_train_pending |
| D-count-medium | Emily | medium | 25.56 | reference:ref-A-color-medium | ✅ ok | init_ready_self_train_pending |
| D-count-large | Sam | large | 86.57 | reference:ref-A-color-large | ✅ ok | init_ready_self_train_pending |

说明：

- 新 12 节点是研究节点，不是已下载完成的最终权重；最终自训/适配产物在 GPU 阶段生成。
- `reference_agents` 是原先 12 个已下载/校验的参考权重（ID 前缀 `ref-`）；`initializers` 是共享通用初始化权重。
- `sha256_expected` 来自模型仓库 tree 缓存：HF 为 LFS `oid`，ModelScope 为 API 的 `Sha256`。
- HF 小文件（git blob）tree API 不提供 sha256，本脚本计算并记录，尺寸仍按 tree 校验。
- 丢弃的重复权重格式（如 `pytorch_model.bin`）只登记、不要求存在。
- 详细逐文件记录见 `manifests/verification.json`。
