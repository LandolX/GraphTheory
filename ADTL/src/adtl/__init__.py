"""ADTL E1/E2 训练与评测最小闭环核心包（task-8）。

模块：
  labels   统一标签空间与 program 词表
  config   路径 / configs/train/nodes.yaml
  backbone 本地 backbone 加载（timm/HF/C-DINOv3/mock）
  program  结构化 program 编码器
  model    CapabilityExpert 统一四头 + 256-d embedding + head/adapter/full
  data     CLEVR 派生数据流、K-shot episodes、probe、collate
  metrics  E1/E2 原生指标
  train    训练/评测/保存重载工具
  smoke    CPU 小样本冒烟编排器
"""
__version__ = "0.1.0"
