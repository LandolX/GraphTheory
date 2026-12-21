#!/usr/bin/env bash
# ============================================================================
# ADTL 云端 GPU 环境安装脚本（Linux x86_64 + NVIDIA CUDA，Python 3.12）
# ----------------------------------------------------------------------------
# 状态声明（2026-12-17）：
#   * 本脚本只在 Intel macOS 上做过 `bash -n` 与 `--cpu --dry-run` 参数推演；
#     没有在真实 Linux/GPU 上运行过，也没有做 GPU 训练。所有"云上已验证"仅指：
#        - PyPI / download.pytorch.org 上对应 cp312 wheel 存在（curl 索引核对）；
#        - `uv pip compile --python-platform x86_64-manylinux_2_28` 依赖解析通过。
#   * 默认行为：只建 venv + 装依赖 + import/CUDA 可用性检查；【不会】自动训练。
#   * 本机本地环境见 env/REPORT.md 与 env/requirements-local.txt。
#
# 三套 venv（原因见 env/REPORT.md）：
#   main  (.venv-cloud)        旧资产/旧 D 参考：A/B/SLM、CountGD++、libreyolo、count-anything
#                               -> requirements-cloud-main.txt（transformers 4.49.0 + numpy 1.26.4）
#   relsgg(.venv-cloud-relsgg)  旧 C 组 3 个完整 relsgg 模型（含 AGPL 代码 + DINOv3 骨干）
#                               -> requirements-cloud-relsgg.txt（transformers 5.14.1 + numpy 2.5.1 + torch 2.13）
#   train (.venv-train)         【新 12 节点训练主环境】A/B/D（timm+transformers）、C（仅 DINOv3 视觉 backbone）、
#                               Qwen2.5 SLM、peft/trl、torch-geometric、SB3/gymnasium、tensorboard
#                               -> requirements-cloud-train.txt（transformers 5.16.1 + numpy 2.5.1 + torch 2.13）
#   2026-12-17 晚用户确认新方案后：新训练用 --target train；main/relsgg 保留给旧资产/旧 D 基线与旧 C 全模型。
#   CountGD++ 要求 transformers<4.50、C 的 DINOv3 backbone 需要 transformers 5.x → 不能共用 venv；
#   新 train 环境不装 relsgg 代码（C 只用视觉 backbone），也不装 CountGD++/libreyolo/count-anything。
#
# torch profile（默认 cu129；注意 torch 2.13.0 没有 cu128 wheel，已实测索引为空）：
#   --cuda cu129  -> torch 2.13.0+cu129  / torchvision 0.28.0+cu129  建议驱动 >= 575  （默认；main + relsgg + train 均可用）
#   --cuda cu126  -> torch 2.13.0+cu126  / torchvision 0.28.0+cu126  建议驱动 >= 560  （main + relsgg + train 均可用）
#   --cuda cu130  -> torch 2.13.0+cu130  / torchvision 0.28.0+cu130  建议驱动 >= 580  （main + relsgg + train 均可用）
#   --cuda cu124  -> torch 2.5.1+cu124   / torchvision 0.20.1+cu124  建议驱动 >= 550  （老驱动退路；仅 --target main）
#   --cuda cu121  -> torch 2.5.1+cu121   / torchvision 0.20.1+cu121  建议驱动 >= 525  （更老驱动退路；仅 --target main）
#   --cpu         -> torch 2.13.0+cpu    / torchvision 0.28.0+cpu    （无 GPU 的 Linux 调试/冒烟）
#   说明：torch 2.5.1 也满足 libreyolo 的 torch>=2.4 与 CountGD++/count-anything；但 relsgg 上游钉 torch~=2.13，
#   新 train 环境需要 transformers 5.16（DINOv3）+ torch 2.13；cu124/cu121（torch 2.5.1）不能装 relsgg/train。
#   自定义：--torch-version X --torchvision-version Y（必须成对，且要对该 --cuda index 真实存在）。
#           覆盖后脚本会自动放开 requirements 里与 torch 耦合的传递依赖（sympy/triton/nvidia-*/cuda-*），
#           由所选 torch wheel 的依赖决定；其余钉版本不变。
#   CUDA wheel 只能来自 https://download.pytorch.org/whl/<cuXXX>；PyPI 上的 Linux torch 默认是 CUDA 13 构建，
#   不要用 PyPI 的 torch 来满足 --cuda 选项（PIP_INDEX_URL 只用于其余包）。
#
# 用法（在任意 cwd 执行均可；脚本会 cd 到 ADTL/）：
#   bash env/setup_cloud.sh                        # 默认：旧 main venv（.venv-cloud），cu129，装完做 import/CUDA 检查
#   bash env/setup_cloud.sh --target train         # 【新 12 节点训练】只建 .venv-train（transformers 5.16.1 + DINOv3）
#   bash env/setup_cloud.sh --target relsgg        # 只建旧 C 组完整 relsgg 环境 .venv-cloud-relsgg（editable 安装 third_party/RelateAnything）
#   bash env/setup_cloud.sh --target all           # 三个 venv 都建（main + relsgg + train）
#   bash env/setup_cloud.sh --cuda cu126           # 驱动较旧；换 cu126 index（torch 2.13.0+cu126）
#   bash env/setup_cloud.sh --cpu                  # 无 GPU 的 Linux
#   bash env/setup_cloud.sh --cuda cu124 --target main   # 驱动 <575 的退路（torch 2.5.1+cu124；仅 main）
#   bash env/setup_cloud.sh --dry-run              # 只打印命令（不碰 GPU 也可验证参数；建议配合 --cpu 或 --target 使用）
#   ★ 默认 target 仍是 main（兼容旧文档）；新方案训练/验证请显式用 --target train（或 --target all）。
#   可选：
#     --with-extra            额外安装 env/requirements-extra.txt（主体已并入 requirements-cloud-main.txt，
#                             此开关主要处理后续新增项；libreyolo 行会以 --no-deps 安装）
#     --extra-file PATH       指定 extra 文件（默认 env/requirements-extra.txt）
#     --no-libreyolo          不装 libreyolo==1.8.0（默认装，--no-deps，避免拉 opencv-python 与 headless 冲突）
#     --no-relsgg-pkg         不 editable 安装 third_party/RelateAnything
#     --venv-main PATH        默认 $ADTL_ROOT/.venv-cloud
#     --venv-relsgg PATH      默认 $ADTL_ROOT/.venv-cloud-relsgg
#     --venv-train PATH       默认 $ADTL_ROOT/.venv-train
#     --python BIN            默认 python3.12（回退 python3 且校验 3.12）
#     --index-url URL         其余包 index，默认 $PIP_INDEX_URL 或 https://pypi.org/simple（国内可设清华源）
#     --skip-verify           跳过安装后 import/CUDA 检查
#     --dry-run               只打印
# ============================================================================
set -euo pipefail

ADTL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ADTL_ROOT"

REQ_MAIN="${ADTL_ROOT}/env/requirements-cloud-main.txt"
REQ_RELSGG="${ADTL_ROOT}/env/requirements-cloud-relsgg.txt"
REQ_TRAIN="${ADTL_ROOT}/env/requirements-cloud-train.txt"
REQ_EXTRA_DEFAULT="${ADTL_ROOT}/env/requirements-extra.txt"
RELSGG_CODE_DIR="${ADTL_ROOT}/third_party/RelateAnything"

TARGET="main"
PROFILE="cu129"
TORCH_VERSION=""
TORCHVISION_VERSION=""
TORCH_INDEX_URL=""
VENV_MAIN="${ADTL_ROOT}/.venv-cloud"
VENV_RELSGG="${ADTL_ROOT}/.venv-cloud-relsgg"
VENV_TRAIN="${ADTL_ROOT}/.venv-train"
PYTHON_BIN="python3.12"
PIP_INDEX="${PIP_INDEX_URL:-https://pypi.org/simple}"
WITH_EXTRA=0
EXTRA_FILE="$REQ_EXTRA_DEFAULT"
SKIP_LIBREYOLO=0
SKIP_RELSGG_PKG=0
DO_VERIFY=1
DRY_RUN=0

usage() { sed -n '2,62p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "ERROR: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || die "--target 需要参数（main|relsgg|train|all）"
            TARGET="$2"; shift 2 ;;
        --cuda)
            [[ $# -ge 2 ]] || die "--cuda 需要参数（cu129|cu126|cu130|cu124|cu121|cpu）"
            PROFILE="$2"; shift 2 ;;
        --cpu) PROFILE="cpu"; shift ;;
        --torch-version)
            [[ $# -ge 2 ]] || die "--torch-version 需要参数"
            TORCH_VERSION="$2"; shift 2 ;;
        --torchvision-version)
            [[ $# -ge 2 ]] || die "--torchvision-version 需要参数"
            TORCHVISION_VERSION="$2"; shift 2 ;;
        --torch-index-url)
            [[ $# -ge 2 ]] || die "--torch-index-url 需要参数"
            TORCH_INDEX_URL="$2"; shift 2 ;;
        --venv-main)
            [[ $# -ge 2 ]] || die "--venv-main 需要参数"
            VENV_MAIN="$2"; shift 2 ;;
        --venv-relsgg)
            [[ $# -ge 2 ]] || die "--venv-relsgg 需要参数"
            VENV_RELSGG="$2"; shift 2 ;;
        --venv-train)
            [[ $# -ge 2 ]] || die "--venv-train 需要参数"
            VENV_TRAIN="$2"; shift 2 ;;
        --python)
            [[ $# -ge 2 ]] || die "--python 需要参数"
            PYTHON_BIN="$2"; shift 2 ;;
        --index-url)
            [[ $# -ge 2 ]] || die "--index-url 需要参数"
            PIP_INDEX="$2"; shift 2 ;;
        --with-extra) WITH_EXTRA=1; shift ;;
        --extra-file)
            [[ $# -ge 2 ]] || die "--extra-file 需要参数"
            EXTRA_FILE="$2"; WITH_EXTRA=1; shift 2 ;;
        --no-libreyolo) SKIP_LIBREYOLO=1; shift ;;
        --no-relsgg-pkg) SKIP_RELSGG_PKG=1; shift ;;
        --skip-verify) DO_VERIFY=0; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "未知参数：$1（用 --help 查看用法）" ;;
    esac
done

case "$TARGET" in
    main|relsgg|train|all) ;;
    *) die "不支持的 --target：${TARGET}（可选 main|relsgg|train|all）" ;;
esac

# --- 1. 解析 torch profile ---------------------------------------------------
if [[ -n "$TORCH_VERSION" || -n "$TORCHVISION_VERSION" ]]; then
    [[ -n "$TORCH_VERSION" && -n "$TORCHVISION_VERSION" ]] \
        || die "--torch-version 与 --torchvision-version 必须成对指定（版本须互相匹配）"
    CUSTOM_TORCH=1
else
    CUSTOM_TORCH=0
fi

CUDA_TAG=""
RECOMMENDED_DRIVER=""
PROFILE_DEFAULT_TORCH=""
case "$PROFILE" in
    cu129)
        CUDA_TAG="cu129"; RECOMMENDED_DRIVER="575"; PROFILE_DEFAULT_TORCH="2.13.0"
        TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu129}"
        TORCH_VERSION="${TORCH_VERSION:-2.13.0}"; TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.28.0}" ;;
    cu126)
        CUDA_TAG="cu126"; RECOMMENDED_DRIVER="560"; PROFILE_DEFAULT_TORCH="2.13.0"
        TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
        TORCH_VERSION="${TORCH_VERSION:-2.13.0}"; TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.28.0}" ;;
    cu130)
        CUDA_TAG="cu130"; RECOMMENDED_DRIVER="580"; PROFILE_DEFAULT_TORCH="2.13.0"
        TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
        TORCH_VERSION="${TORCH_VERSION:-2.13.0}"; TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.28.0}" ;;
    cu124)
        CUDA_TAG="cu124"; RECOMMENDED_DRIVER="550"; PROFILE_DEFAULT_TORCH="2.5.1"
        TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
        TORCH_VERSION="${TORCH_VERSION:-2.5.1}"; TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.1}" ;;
    cu121)
        CUDA_TAG="cu121"; RECOMMENDED_DRIVER="525"; PROFILE_DEFAULT_TORCH="2.5.1"
        TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
        TORCH_VERSION="${TORCH_VERSION:-2.5.1}"; TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.1}" ;;
    cpu)
        CUDA_TAG="cpu"; RECOMMENDED_DRIVER=""; PROFILE_DEFAULT_TORCH="2.13.0"
        TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
        TORCH_VERSION="${TORCH_VERSION:-2.13.0}"; TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.28.0}" ;;
    *) die "不支持的 profile：${PROFILE}（可选 cu129|cu126|cu130|cu124|cu121|cpu）" ;;
esac

# relsgg 上游钉 torch~=2.13；新 train 环境需 transformers 5.16 + DINOv3（torch 2.13）。
# cu124/cu121 profile 默认 torch 2.5.1 → 不能装 relsgg/train（train 的 transformers 5.16 + C DINOv3 未在该组合验证/不支持）。
if [[ "$TARGET" != "main" && "$TORCH_VERSION" != 2.13.* ]]; then
    die "relsgg 上游钉 torch~=2.13，新 train 环境（transformers 5.16 + DINOv3）也按 torch 2.13 准备；当前 profile=${PROFILE} 对应 torch=${TORCH_VERSION}，不能装 ${TARGET}。
  请用 --cuda cu129|cu126|cu130（torch 2.13.0），或改用 --target main 只装旧主环境（CountGD++/旧 D 基线）。"
fi
if [[ "$TARGET" != "relsgg" ]] && [[ "$TORCH_VERSION" == 2.2.* || "$TORCH_VERSION" == 2.3.* ]]; then
    echo "WARN: 主环境的 libreyolo 1.8.0 需要 torch>=2.4（torch=${TORCH_VERSION} 下会 ImportError）；仅装基础栈时可用。"
fi

# 默认 cu129 + 2.13.0 时完整保留 requirements 里的 torch 耦合钉子；否则放开让 pip 按所选 torch 解析
KEEP_COUPLED_PINS=0
if [[ "$PROFILE" == "cu129" && "$TORCH_VERSION" == "2.13.0" ]]; then
    KEEP_COUPLED_PINS=1
fi

make_spec() {  # $1=pkg  $2=version  $3=tag
    if [[ "$2" == *"+"* ]]; then echo "${1}==${2}"; else echo "${1}==${2}+${3}"; fi
}
TORCH_SPEC="$(make_spec torch "$TORCH_VERSION" "$CUDA_TAG")"
TORCHVISION_SPEC="$(make_spec torchvision "$TORCHVISION_VERSION" "$CUDA_TAG")"

echo "== ADTL 云端环境安装 =="
echo "ADTL_ROOT   : $ADTL_ROOT"
echo "target      : $TARGET"
echo "profile     : $PROFILE (torch index: $TORCH_INDEX_URL)"
echo "torch spec  : $TORCH_SPEC / $TORCHVISION_SPEC"
echo "PyPI index  : $PIP_INDEX"
echo "venv(main)  : $VENV_MAIN"
echo "venv(relsgg): $VENV_RELSGG"
echo "venv(train) : $VENV_TRAIN"

# --- 2. GPU / 驱动检查 --------------------------------------------------------
if [[ "$PROFILE" != "cpu" ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        die "未找到 nvidia-smi：当前机器没有可用的 NVIDIA 驱动/GPU。
  若确实要在无 GPU 机器上装 CPU 版，请显式运行：bash env/setup_cloud.sh --cpu
  若在容器里，请确认以 --gpus all 启动或平台已挂载 GPU（/dev/nvidia* 可见）。"
    fi
    echo "== NVIDIA GPU 检测（只读）=="
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
    DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d '[:space:]' || true)"
    if [[ -n "$DRIVER" && -n "$RECOMMENDED_DRIVER" ]]; then
        if printf '%s\n' "$RECOMMENDED_DRIVER" "$DRIVER" | sort -V >/dev/null 2>&1; then
            LOWEST="$(printf '%s\n' "$RECOMMENDED_DRIVER" "$DRIVER" | sort -V | head -1)"
            if [[ "$LOWEST" != "$RECOMMENDED_DRIVER" ]]; then
                echo "WARN: 检测到驱动 ${DRIVER}，CUDA ${CUDA_TAG} 建议 >= ${RECOMMENDED_DRIVER} 系列驱动。"
                echo "      若安装后 torch.cuda.is_available()=False，请升级驱动，或改用 cu126/cu130（train/relsgg 仅支持 torch 2.13 的 cu126/cu129/cu130；cu124/cu121 仅 --target main）。"
            fi
        fi
        echo "driver      : $DRIVER (CUDA ${CUDA_TAG} 建议 >= ${RECOMMENDED_DRIVER}；参考值，以 NVIDIA 官方为准，未在 GPU 验证)"
    else
        echo "WARN: 未能解析驱动版本；继续安装。"
    fi
else
    echo "== CPU profile：跳过 nvidia-smi / CUDA 检测 =="
fi

ARCH="$(uname -m)"
if [[ "$PROFILE" != "cpu" && "$ARCH" != "x86_64" ]]; then
    echo "WARN: 当前架构 ${ARCH}；本脚本核对过的 wheel 参数按 x86_64 Linux 索引核对（cu126/cu129/cu130 另有 aarch64 wheel 存在，但 torchvision/其余包请自行确认）。"
fi

# --- 3. Python 3.12 检查 ------------------------------------------------------
PY="$PYTHON_BIN"
if ! command -v "$PY" >/dev/null 2>&1; then
    if command -v python3 >/dev/null 2>&1; then
        PY="python3"
        echo "WARN: 未找到 ${PYTHON_BIN}，回退到 $(command -v python3)"
    else
        die "未找到 Python 3.12；请先安装（例如 apt-get install -y python3.12 python3.12-venv）。"
    fi
fi
PYVER="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[[ "$PYVER" == "3.12" ]] || die "需要 Python 3.12，当前 $PY 是 ${PYVER}。请安装 python3.12 后重试。"
echo "python      : $("$PY" -V 2>&1) @ $(command -v "$PY")"

# --- 4. 缓存/临时目录指向 ADTL/.cache（与原环境约定一致）----------------------
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ADTL_ROOT/.cache/pip}"
export HF_HOME="${HF_HOME:-$ADTL_ROOT/.cache/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TORCH_HOME="${TORCH_HOME:-$ADTL_ROOT/.cache/torch}"
export TMPDIR="${TMPDIR:-$ADTL_ROOT/.cache/tmp}"
mkdir -p "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$TMPDIR"
echo "caches      : PIP_CACHE_DIR=$PIP_CACHE_DIR HF_HOME=$HF_HOME TMPDIR=$TMPDIR"

run() {
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[dry-run] '; printf '%q ' "$@"; printf '\n'
    else
        printf '+ '; printf '%q ' "$@"; printf '\n'
        "$@"
    fi
}

# 过滤 requirements 中的 torch/torchvision 行、torch index 行；非默认 profile 时同时放开 torch 耦合传递依赖
filter_req() {  # $1=src  $2=dst
    local base='^(torch|torchvision)==|^--extra-index-url https://download\.pytorch\.org/whl/'
    local coupled='^(torch|torchvision|sympy|triton|nvidia-[a-z0-9-]+|cuda-toolkit|cuda-bindings)==|^--extra-index-url https://download\.pytorch\.org/whl/'
    if [[ "$KEEP_COUPLED_PINS" == "1" ]]; then
        grep -vE "$base" "$1" > "$2" || true
    else
        grep -vE "$coupled" "$1" > "$2" || true
    fi
}

install_env() {  # $1=label  $2=venv  $3=requirements
    local label="$1" venv="$2" req="$3"
    echo
    echo "========== [$label] 安装 (venv=$venv) =========="
    [[ -f "$req" ]] || die "找不到 requirements：$req"
    if [[ ! -x "$venv/bin/python" ]]; then
        run "$PY" -m venv "$venv"
    else
        echo "复用已有 venv：$venv"
    fi
    run "$venv/bin/python" -m pip install --upgrade pip

    echo "-- 1/2 先装 ${TORCH_SPEC} / ${TORCHVISION_SPEC}（来自 ${TORCH_INDEX_URL}）"
    run "$venv/bin/python" -m pip install \
        --index-url "$PIP_INDEX" \
        --extra-index-url "$TORCH_INDEX_URL" \
        "$TORCH_SPEC" "$TORCHVISION_SPEC"

    echo "-- 2/2 再装其余钉版本包（${req}）"
    local tmp_req
    tmp_req="$(mktemp "${TMPDIR}/adtl-cloud-req.XXXXXX")"
    filter_req "$req" "$tmp_req"
    echo "   保留 $(grep -cE '^[A-Za-z0-9_.-]+==' "$tmp_req" || true) 个精确钉子（torch 耦合项由所选 torch 决定）"
    run "$venv/bin/python" -m pip install --index-url "$PIP_INDEX" -r "$tmp_req"
    rm -f "$tmp_req"
}

verify_env() {  # $1=main|relsgg|train  $2=venv
    local label="$1" venv="$2"
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[dry-run] 跳过 [$label] 的 python import/CUDA 检查"
        return 0
    fi
    if [[ "$DO_VERIFY" != "1" ]]; then
        echo "[skip-verify] 跳过 [$label] 检查"
        return 0
    fi
    echo
    echo "========== [$label] 安装后检查（import + CUDA 可用性；不是训练）=========="
    ADTL_ENV_LABEL="$label" ADTL_TORCH_PROFILE="$PROFILE" "$venv/bin/python" - <<'PY'
import os
import platform
import sys

label = os.environ.get("ADTL_ENV_LABEL", "?")
profile = os.environ.get("ADTL_TORCH_PROFILE", "?")
import torch
import torchvision

print(f"[{label}] python      : {sys.version.split()[0]} | {platform.platform()} | {platform.machine()}")
print(f"[{label}] torch       : {torch.__version__} | torch.version.cuda={torch.version.cuda} | torchvision {torchvision.__version__}")

failures: list[str] = []
cuda_ok = torch.cuda.is_available()
if cuda_ok:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"[{label}] gpu{i}        : {p.name} | capability {torch.cuda.get_device_capability(i)} | {p.total_memory/1e9:.1f} GB")
    x = torch.randn(256, 256, device="cuda")
    print(f"[{label}] cuda matmul : OK {round((x @ x).sum().item(), 3)} | bf16 supported={torch.cuda.is_bf16_supported()}")
else:
    x = torch.randn(256, 256)
    print(f"[{label}] cpu matmul  : OK {round((x @ x).sum().item(), 3)}")

if label == "main":
    try:
        import cv2
        import datasets
        import numpy
        import pyarrow
        import timm
        import transformers
        import accelerate
        import peft
        import trl
        import torch_geometric
        print(f"[{label}] transformers={transformers.__version__} numpy={numpy.__version__} timm={timm.__version__} datasets={datasets.__version__} pyarrow={pyarrow.__version__}")
        print(f"[{label}] accelerate={accelerate.__version__} peft={peft.__version__} trl={trl.__version__} torch_geometric={torch_geometric.__version__} cv2={cv2.__version__}")
        if not transformers.__version__.startswith("4.49."):
            print(f"[{label}] WARN transformers 应为 4.49.x（CountGD++ 要求 <4.50），当前 {transformers.__version__}")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"main imports: {type(exc).__name__}: {exc}")
        print(f"[{label}] FAIL main imports: {type(exc).__name__}: {exc}")
    try:
        import libreyolo
        from libreyolo import LibreFOMO  # noqa: F401
        print(f"[{label}] libreyolo   : import OK (v{getattr(libreyolo, '__version__', '?')})")
    except Exception as exc:  # noqa: BLE001
        print(f"[{label}] WARN libreyolo import: {type(exc).__name__}: {exc}")
        print(f"[{label}]      （若为 --no-libreyolo 或网络问题可忽略；否则检查 torch>=2.4 与 opencv 冲突）")
elif label == "relsgg":
    try:
        import numpy
        import transformers
        if not transformers.__version__.startswith("5."):
            failures.append(f"relsgg needs transformers 5.x, got {transformers.__version__}")
        print(f"[{label}] transformers={transformers.__version__} numpy={numpy.__version__}")
        from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel  # noqa: F401
        from transformers.models.dinov3_convnext.modeling_dinov3_convnext import DINOv3ConvNextModel  # noqa: F401
        print(f"[{label}] DINOv3ViTModel / DINOv3ConvNextModel: OK")
        import cv2
        import scipy
        import pycocotools  # noqa: F401
        print(f"[{label}] cv2={cv2.__version__} scipy={scipy.__version__}")
        import relsgg
        from relsgg import RelateAnything  # noqa: F401
        print(f"[{label}] relsgg     : import OK ({relsgg.__file__})")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"relsgg imports: {type(exc).__name__}: {exc}")
        print(f"[{label}] FAIL relsgg imports: {type(exc).__name__}: {exc}")
        print(f"[{label}]      （relsgg 代码需 pip install --no-deps -e third_party/RelateAnything；C 组权重见 models/agents/C-spatial）")
else:  # train（新 12 节点训练环境）
    try:
        import accelerate
        import datasets
        import gymnasium
        import numpy
        import pandas
        import peft
        import pyarrow
        import scipy
        import sklearn
        import stable_baselines3
        import tensorboard
        import timm
        import torch_geometric
        import transformers
        import trl
        from packaging.version import Version

        print(f"[{label}] transformers={transformers.__version__} numpy={numpy.__version__} timm={timm.__version__}")
        print(f"[{label}] accelerate={accelerate.__version__} datasets={datasets.__version__} peft={peft.__version__} trl={trl.__version__}")
        print(f"[{label}] torch_geometric={torch_geometric.__version__} gymnasium={gymnasium.__version__} stable_baselines3={stable_baselines3.__version__} tensorboard={tensorboard.__version__}")
        print(f"[{label}] pyarrow={pyarrow.__version__} pandas={pandas.__version__} scipy={scipy.__version__} scikit-learn={sklearn.__version__}")
        if Version(transformers.__version__) < Version("5.6"):
            failures.append(f"train needs transformers>=5.6 (peft 0.22 guard), got {transformers.__version__}")
        if not transformers.__version__.startswith("5.16."):
            print(f"[{label}] WARN transformers 预期 5.16.1（C backbone_config 记录的版本），当前 {transformers.__version__}")
        if not str(torch.__version__).startswith("2.13."):
            print(f"[{label}] WARN torch 预期 2.13.x（train 规格），当前 {torch.__version__}")
        from transformers.models.auto.modeling_auto import AutoModelForCausalLM, AutoModelForImageClassification  # noqa: F401
        from transformers.models.dinov3_convnext.modeling_dinov3_convnext import DINOv3ConvNextModel  # noqa: F401
        from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel  # noqa: F401
        from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM  # noqa: F401
        from transformers.models.resnet.modeling_resnet import ResNetForImageClassification  # noqa: F401
        from transformers.models.vit.modeling_vit import ViTForImageClassification  # noqa: F401
        print(f"[{label}] DINOv3ViTModel/DINOv3ConvNextModel/ResNetForImageClassification/ViTForImageClassification/Qwen2ForCausalLM: imports OK")
        try:
            import bitsandbytes
            print(f"[{label}] bitsandbytes={bitsandbytes.__version__}（QLoRA 可选；GPU 可用性未验证）")
        except Exception as exc:  # noqa: BLE001
            print(f"[{label}] WARN bitsandbytes import: {type(exc).__name__}: {exc}（仅 24GB 卡 QLoRA 需要；不影响其余栈）")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"train imports: {type(exc).__name__}: {exc}")
        print(f"[{label}] FAIL train imports: {type(exc).__name__}: {exc}")

if torch.version.cuda is not None and not cuda_ok:
    print(f"[{label}] ERROR: 已安装 CUDA 版 torch，但 torch.cuda.is_available() == False。")
    print(f"[{label}]        常见原因：驱动过旧 / 容器未 --gpus all / /dev/nvidia* 不可见。依赖已装好，修好驱动后重跑检查即可。")
    sys.exit(2)
if failures:
    print(f"[{label}] FAILURES: {failures}")
    sys.exit(3)
print(f"[{label}] VERIFY OK (profile={profile})")
PY
}

# --- 5. 按 target 安装 ---------------------------------------------------------
if [[ "$TARGET" == "main" || "$TARGET" == "all" ]]; then
    install_env main "$VENV_MAIN" "$REQ_MAIN"

    # libreyolo 本体：--no-deps（它声明 opencv-python>=4.11，会与 headless 冲突；依赖已在本文件里）
    if [[ "$SKIP_LIBREYOLO" != "1" ]]; then
        LIBREYOLO_SPEC="libreyolo==1.8.0"
        if [[ -f "$REQ_EXTRA_DEFAULT" ]]; then
            _spec="$(grep -E '^libreyolo==' "$REQ_EXTRA_DEFAULT" | head -1 || true)"
            [[ -n "$_spec" ]] && LIBREYOLO_SPEC="$_spec"
        fi
        echo "-- 安装 libreyolo（--no-deps，避免拉 opencv-python）：$LIBREYOLO_SPEC"
        run "$VENV_MAIN/bin/python" -m pip install --index-url "$PIP_INDEX" --no-deps "$LIBREYOLO_SPEC"
    else
        echo "-- 跳过 libreyolo（--no-libreyolo）"
    fi

    # 可选：requirements-extra.txt（过滤 libreyolo 行，用 --no-deps 单独装）
    if [[ "$WITH_EXTRA" == "1" ]]; then
        if [[ -f "$EXTRA_FILE" ]]; then
            echo "== 安装第三方依赖（过滤 libreyolo 行）：$EXTRA_FILE =="
            _tmp_extra="$(mktemp "${TMPDIR}/adtl-extra.XXXXXX")"
            grep -vE '^libreyolo==' "$EXTRA_FILE" > "$_tmp_extra" || true
            run "$VENV_MAIN/bin/python" -m pip install --index-url "$PIP_INDEX" -r "$_tmp_extra"
            rm -f "$_tmp_extra"
        else
            echo "WARN: --with-extra 但找不到 ${EXTRA_FILE}；跳过。"
        fi
    fi

    verify_env main "$VENV_MAIN"
fi

if [[ "$TARGET" == "relsgg" || "$TARGET" == "all" ]]; then
    install_env relsgg "$VENV_RELSGG" "$REQ_RELSGG"

    if [[ "$SKIP_RELSGG_PKG" != "1" ]]; then
        if [[ -d "$RELSGG_CODE_DIR" ]]; then
            echo "-- 安装 relsgg 本体（--no-deps -e，避免上游 ~= 钉升级 torch/numpy）：$RELSGG_CODE_DIR"
            run "$VENV_RELSGG/bin/python" -m pip install --index-url "$PIP_INDEX" --no-deps -e "$RELSGG_CODE_DIR"
        else
            echo "WARN: 找不到 ${RELSGG_CODE_DIR}；跳过 relsgg editable 安装（可设 PYTHONPATH=third_party/RelateAnything 代替）"
        fi
    fi

    verify_env relsgg "$VENV_RELSGG"
fi

if [[ "$TARGET" == "train" || "$TARGET" == "all" ]]; then
    install_env train "$VENV_TRAIN" "$REQ_TRAIN"
    verify_env train "$VENV_TRAIN"
fi

echo
echo "== 完成：依赖已安装（本脚本没有启动任何训练/蒸馏任务）=="
echo "main  venv : source \"$VENV_MAIN/bin/activate\"     # 旧资产/CountGD++ 基线"
echo "relsgg venv: source \"$VENV_RELSGG/bin/activate\"  # 旧 C 完整模型（AGPL relsgg）"
echo "train venv : source \"$VENV_TRAIN/bin/activate\"   # 新 12 节点训练主环境"
echo "下一步（新训练环境，上云第一件事）："
echo "  \"$VENV_TRAIN/bin/python\" scripts/env/verify_train_env.py --load-models"
echo "  （导入/版本检查 + 模型加载路径探针：timm ResNet-18/50、transformers ViT/ResNet、C 的 DINOv3 backbone 忠实加载；"
echo "   本脚本未在真实 GPU 验证过，探针脚本在 Intel mac 上只做过语法检查，见 env/REPORT.md 新训练环境章节）"
echo "之后按 docs/12（云 GPU 选型与训练环境建议）与 env/README.md 的『新训练环境』章节进入 E0/E1。"
