#!/usr/bin/env python3
"""ADTL 本地研究栈冒烟（CPU，最小可运行步骤，不下载模型/数据）。

覆盖：datasets+pyarrow、torch-geometric（GCN 前向）、gymnasium+stable-baselines3（PPO 32 步）、
peft（从零小 BERT 上做 LoRA 并前向）、trl（import/SFTConfig）、onnx+onnxruntime（tiny 导出+推理）。
不覆盖：真实 LoRA 微调 SLM、TRL 训练循环、真实数据集训练（这些留给云上 E2+，未在本机验证）。

用法：ADTL/.venv/bin/python ADTL/scripts/env/smoke_research_stack.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ADTL_ROOT = Path(__file__).resolve().parents[2]
_CACHE = ADTL_ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE / "xdg"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "xdg" / "matplotlib"))


def main() -> int:
    import numpy as np
    import torch

    print("torch:", torch.__version__, "| numpy:", np.__version__)

    # 1) datasets + pyarrow
    import pyarrow as pa
    from datasets import Dataset

    arr = pa.array(np.arange(4))
    ds = Dataset.from_dict({"text": ["a", "b", "c"], "label": [0, 1, 2]}).map(lambda x: {"text": x["text"].upper()})
    print(f"[1] datasets {__import__('datasets').__version__} + pyarrow {pa.__version__}: rows={len(ds)} row0={ds[0]} pa_array={arr.to_pylist()}")

    # 2) torch-geometric GCN forward
    import torch_geometric
    from torch_geometric.nn import GCNConv

    x = torch.randn(4, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 1]])
    out = GCNConv(8, 4)(x, edge_index)
    print(f"[2] torch_geometric {torch_geometric.__version__}: GCN forward output={tuple(out.shape)}")

    # 3) gymnasium + stable-baselines3 PPO (32 steps)
    import gymnasium as gym
    import stable_baselines3
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=0)
    env.step(env.action_space.sample())
    env.close()
    t0 = time.time()
    vec = make_vec_env("CartPole-v1", n_envs=1, seed=0)
    model = PPO("MlpPolicy", vec, n_steps=16, batch_size=8, n_epochs=1, verbose=0, device="cpu")
    model.learn(total_timesteps=32)
    print(f"[3] gymnasium {gym.__version__} + stable_baselines3 {stable_baselines3.__version__}: PPO learn(32 steps) OK in {time.time()-t0:.1f}s")

    # 4) peft LoRA on a tiny from-scratch BERT
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import BertConfig, BertModel

    cfg = BertConfig(vocab_size=128, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    base = BertModel(cfg)
    lora = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["query", "value"], task_type="FEATURE_EXTRACTION"))
    ids = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        hidden = lora(input_ids=ids).last_hidden_state
    trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    print(f"[4] peft {peft.__version__} + transformers {transformers.__version__}: LoRA tiny-BERT forward {tuple(hidden.shape)}, trainable params={trainable}")

    # 5) trl import/config only (训练循环留云上)
    import trl

    _ = trl.SFTConfig
    print(f"[5] trl {trl.__version__}: import + SFTConfig OK（未跑训练循环）")

    # 6) onnx export + onnxruntime CPU session
    import onnx
    import onnxruntime as ort

    lin = torch.nn.Linear(4, 2).eval()
    dummy = torch.randn(1, 4)
    with tempfile.TemporaryDirectory(dir=str(_CACHE / "tmp")) as td:
        path = os.path.join(td, "lin.onnx")
        # torch 2.2.2 的 torch.onnx.export 没有 dynamo 参数（legacy exporter 为默认）；不能传 dynamo=False
        torch.onnx.export(lin, dummy, path, input_names=["x"], output_names=["y"], opset_version=14)
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = sess.run(None, {"x": dummy.numpy()})[0]
        ref = lin(dummy).detach().numpy()
        ok = bool(np.allclose(got, ref, atol=1e-5))
    print(f"[6] onnx {onnx.__version__} + onnxruntime {ort.__version__}: export+CPU session OK, allclose={ok}")

    print("RESEARCH-STACK SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
