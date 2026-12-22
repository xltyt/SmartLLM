#!/bin/bash

set -exo pipefail
CUR_DIR=$(dirname "$(readlink -f "$0")")
ROOT=$(readlink -f "$CUR_DIR/../../../..")
DST=$ROOT/${PLATFORM:-amd64}/local
TORCH=${TORCH_ROOT:-$DST/torch/hip/2.16}
SRC=$CUR_DIR/pkg/csrc/flash_attn_ck
CK=$CUR_DIR/pkg/csrc/composable_kernel
FMHA=$CK/example/ck_tile/01_fmha
ROCM_HOME=${ROCM_HOME:-${ROCM_PATH:-/opt/rocm}}
HIPCC=${HIPCC:-$ROCM_HOME/bin/hipcc}
PYTHON=${PYTHON:-python3}
ARCH=${PYTORCH_ROCM_ARCH:-gfx950}
CPU_COUNT=64
test -x "$HIPCC"
test -s "$TORCH/lib/libtorch_hip.a"
test -f "$FMHA/generate.py"

# 只编译 Qwen3.5 使用的 FA2 前向和 KV Cache 路径，不引入 Python 注册入口。
mkdir -p "$ROOT/build/flash-attention/hip" "$DST/flash-attention/hip/2.16/lib"
cd "$(mktemp -d "$ROOT/build/flash-attention/hip/ck.XXXXXX")"
mkdir api
sed 's|#include <torch/python.h>|#include <torch/types.h>|' "$SRC/flash_common.hpp" > api/flash_common.hpp
cp "$SRC/mha_fwd_head_grouping_utils.hpp" api/
for file in flash_common mha_fwd mha_fwd_kvcache; do
  cp "$SRC/$file.cpp" "api/$file.cu"
done
# 使用同版本 Torch 源码中的 HIPify，无需安装 torch wheel。
export PYTHONDONTWRITEBYTECODE=1
PYTHONPATH="$ROOT/src/3rd_party/torch/hip/pkg/torch/utils" "$PYTHON" - <<'PY'
from hipify import hipify_python
import os
src = os.path.abspath('api')
hipify_python.hipify(project_directory=src, output_directory=src, is_pytorch_extension=True)
PY
for direction in fwd fwd_appendkv fwd_splitkv; do
  "$PYTHON" "$FMHA/generate.py" --targets "${ARCH//;/,}" --receipt 2 --optdim 256 -d "$direction" -o .
done

FLAGS=(-std=c++20 -O3 -fPIC -fno-gpu-rdc -fclang-abi-compat=17 -fbracket-depth=1024
  -DUSE_ROCM=1 -D__HIP_PLATFORM_AMD__=1 -D_GLIBCXX_USE_CXX11_ABI="${TORCH_CXX11_ABI:-1}"
  -DCK_TILE_FMHA_FWD_FAST_EXP2=1 -DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=3 -fgpu-flush-denormals-to-zero
  -DCK_ENABLE_{BF16,BF8,FP16,FP32,FP64,FP8,INT8} -DCK_USE_XDL -DUSE_PROF_API=1
  -I"$CK/include" -I"$CK/library/include" -I"$FMHA"
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include")
for arch in ${ARCH//;/ }; do FLAGS+=("--offload-arch=$arch"); done
printf '%s\0' api/{flash_common,mha_fwd,mha_fwd_kvcache}.hip fmha_fwd*.cpp |
  xargs -0 -P "$CPU_COUNT" -n 1 "$HIPCC" "${FLAGS[@]}" -x hip -c
ar rcs libfa2_hip.a *.o
mv libfa2_hip.a "$DST/flash-attention/hip/2.16/lib/"
