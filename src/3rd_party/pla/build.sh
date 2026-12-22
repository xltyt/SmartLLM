#!/bin/bash

set -ex
CUR_FILE=$(readlink -f "$0")
CUR_DIR=$(dirname "$CUR_FILE")
DST=$CUR_DIR/../../../${PLATFORM}/local
TORCH=$DST/torch/sail/include
SRC=$CUR_DIR/sail/src
DEC=$SRC/decode/v-last
PRE=$SRC/prefill/flashqla/kernels
PPU_SDK=${PPU_SDK:-/usr/local/PPU_SDK}
CPU_COUNT=4

mkdir -p "$CUR_DIR/../../../build/pla/torch" "$DST/pla/sail/lib"
cd "$CUR_DIR/../../../build/pla"
FLAGS=(-std=c++20 -O3 -DNDEBUG -DUSE_PPU -DUSE_AIU=1 -DUSE_HGGC -DUSE_SAIL -D_GLIBCXX_USE_CXX11_ABI=1
  -I. -I$TORCH -I$TORCH/.ppu_compat -I$TORCH/torch/csrc/api/include
  -I$PPU_SDK/include -I$PPU_SDK/targets/x86_64-linux/include -I$SRC)
HGCC=("$PPU_SDK/bin/hgcc" -arch=${SAIL_ARCH:-ppu_15} -Xcompiler -fPIC --use_fast_math
  --expt-relaxed-constexpr --expt-extended-lambda "${FLAGS[@]}")

# Decode 保留原生入口和环境变量初始化，去掉 pybind11。
echo '#include <torch/torch.h>' > torch/extension.h
sed -e '/^PYBIND11_MODULE/,$d' -e '/^#include <pybind11/d' -e '/^namespace py = pybind11/d' \
  "$DEC/fused_sigmoid_gating_v_last.cpp" > decode.cpp
echo 'static const bool initialized = (pla::bypass::enabled(), pla::instrument::show_params(), init_env_variables(), true);' >> decode.cpp
${CXX:-g++} -fPIC "${FLAGS[@]}" -I$DEC -c decode.cpp -o decode.o
printf '%s\n' "$DEC"/fused_sigmoid_gating_*_h*.cu |
  xargs -P "$CPU_COUNT" -n 1 "${HGCC[@]}" -I$DEC \
    -mllvm -ppu-patch-fence-ppu=false -mllvm -wno-loop-miss-transform -mllvm -ppu-cg-to-kp1=true \
    -mllvm -ppu-fix-uninit=true -mllvm -ppu-force-warpage=true -mllvm -sort-copy-before-coalesce=true \
    -mllvm -ppu-eliminate-early-v2s=true -mllvm -ppu-pref-fma-reuse=true -c

# Prefill 使用 FlashQLA。
printf '%s\n' "$PRE"/{chunk_cumsum_cute,kkt_solve_cute,kkt_solve_cute_tc01,kkt_solve_cute_tc02,fused_fwd_cute}.cu |
  xargs -P "$CPU_COUNT" -n 1 "${HGCC[@]}" -I$PRE -I$SRC/../3rdparty/actlize/include -I$SRC/../3rdparty/actlize/tools \
    -D_USE_MATH_DEFINES -DFF_GEMM_REORDER=1 -DCUTE_USE_PACKED_TUPLE=1 -DCUTLASS_VERSIONS_GENERATED \
    -DCUTLASS_TEST_LEVEL=0 -DCUTLASS_TEST_ENABLE_CACHED_RESULTS=1 -DCUTLASS_DEBUG_TRACE_LEVEL=0 \
    -mllvm -ppu-max-vreg-count=256 -mllvm -ppu-sink-matrix-addr=true -mllvm -ppu-sink-async-addr=true \
    -mllvm -ppu-sink-load-addr=true -mllvm -ppu-sink-store-addr=true -mllvm -ppu-alloca-half-ldst-simplify=true \
    -mllvm -ppu-max-alloca-byte-size=1024 -mllvm -ppu-force-warpage=true -mllvm -ppu-force-vregrr=true -c
ar rcs "$DST/pla/sail/lib/libpla_sail.a" *.o
