#!/usr/bin/env bash
# ADTL 本地环境变量（source 使用）
# 本机沙箱禁止写 home（~/.cache、~/.modelscope 会 OSError/Operation not permitted），
# 因此所有缓存都重定向到 ADTL/.cache 下。
# 用法：source ADTL/scripts/env/env.sh
# 之后：source ADTL/.venv/bin/activate

# resolve ADTL root from this script's location, without depending on caller cwd
_ADTL_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export ADTL_ROOT="$(cd "$_ADTL_SCRIPT_DIR/../.." && pwd)"
unset _ADTL_SCRIPT_DIR

mkdir -p "$ADTL_ROOT/.cache"/{uv,pip,hf,modelscope,xdg,torch,tmp} "$ADTL_ROOT/logs"

export UV_CACHE_DIR="$ADTL_ROOT/.cache/uv"
export PIP_CACHE_DIR="$ADTL_ROOT/.cache/pip"
export HF_HOME="$ADTL_ROOT/.cache/hf"
export HF_HUB_CACHE="$ADTL_ROOT/.cache/hf/hub"
export HUGGINGFACE_HUB_CACHE="$ADTL_ROOT/.cache/hf/hub"
export MODELSCOPE_CACHE="$ADTL_ROOT/.cache/modelscope"
export XDG_CACHE_HOME="$ADTL_ROOT/.cache/xdg"
export TORCH_HOME="$ADTL_ROOT/.cache/torch"
export MPLCONFIGDIR="$ADTL_ROOT/.cache/xdg/matplotlib"
export TMPDIR="$ADTL_ROOT/.cache/tmp"

# 离线/复现辅助：
#   ADTL_HF_ENDPOINT 覆盖 HuggingFace 端点（默认 hf-mirror.com，见 scripts/fetch_models.py）
#   HF_HUB_OFFLINE=1 时只用本地缓存（实测模型时建议打开，防止意外联网）
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# 明确禁用 GPU-only 包自动探测；本地 CPU 冒烟不装 flash-attn/xformers
export ADTL_LOCAL_CPU_ENV=1

echo "[env.sh] ADTL_ROOT=$ADTL_ROOT"
echo "[env.sh] caches -> $ADTL_ROOT/.cache (uv/pip/hf/modelscope/xdg/torch)"
