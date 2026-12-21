#!/usr/bin/env python3
"""ADTL 本地环境一键冒烟（兼容入口 / 汇总入口）。

README 与 docs 里提到的 `scripts/env/smoke_test.py` 即本文件。它本身不重复实现检查逻辑，只按顺序调用
两个已实测脚本：

  1) scripts/env/verify_env.py             —— import 全量检查（torch/transformers/timm/研究栈…）
  2) scripts/env/smoke_local_models.py     —— B 组三档真实权重 CPU 前向 + Qwen2.5 tokenizer（1.5B/0.5B）

用法（推荐在 ADTL/ 下，用项目 .venv 的 python）：
  ADTL/.venv/bin/python scripts/env/smoke_test.py                 # 默认：import + B 三档 + Qwen tokenizer
  ADTL/.venv/bin/python scripts/env/smoke_test.py --generate      # 额外跑 Qwen2.5-0.5B 贪心生成（fp32 CPU，约 5s）
  ADTL/.venv/bin/python scripts/env/smoke_test.py --countgd       # 若 CountGD++ 权重已就绪，追加前向尝试
  ADTL/.venv/bin/python scripts/env/smoke_test.py --imports-only  # 只跑 import 检查

不包含（本机做不了 / 云上待验证）：
  * C 组 relsgg（需 transformers 5.x + torch>=2.4，见 third_party/LOADING.md §1 与 env/setup_cloud.sh --target relsgg）
  * D 大 count-anything（需 Linux + triton/decord，见 LOADING.md §2）
  * D 小 libreyolo（需 torch>=2.4；云上 --target main 自动安装，见 env/REPORT.md 能力矩阵）
云端装完环境后的 import/CUDA 检查由 `bash env/setup_cloud.sh` 内置的 verify 完成。

退出码：0 = 全部通过；非 0 = 有失败（见子脚本输出）。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADTL_ROOT = HERE.parents[1]


def run(script: str, extra: list[str]) -> int:
    cmd = [sys.executable, "-u", str(HERE / script), *extra]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="ADTL 本地环境一键冒烟（验证 + B 组/SLM 模型）")
    ap.add_argument("--generate", action="store_true", help="额外跑 Qwen2.5-0.5B 贪心生成（约 5s）")
    ap.add_argument("--countgd", action="store_true", help="若 CountGD++/BERT 权重就绪则追加前向尝试")
    ap.add_argument("--imports-only", action="store_true", help="只跑 import 检查")
    ap.add_argument("--models-only", action="store_true", help="只跑 B 组/SLM 模型冒烟")
    args = ap.parse_args()

    rc = 0
    if not args.models_only:
        rc |= run("verify_env.py", [])
        if rc != 0:
            print("\n[smoke_test] import 检查失败，停止。")
            return rc
    if not args.imports_only:
        sm = ["--json", str(ADTL_ROOT / "logs" / "smoke_test_models.json")]
        if args.generate:
            sm.append("--generate")
        if args.countgd:
            sm.append("--countgd")
        rc |= run("smoke_local_models.py", sm)

    print("\n[smoke_test] 全部通过" if rc == 0 else f"\n[smoke_test] 有失败，退出码 {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
