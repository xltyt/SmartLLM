#!/bin/bash

set -ex
CUR_FILE=$(readlink -f "$0")
CUR_DIR=$(dirname "$CUR_FILE")
ROOT=$(readlink -f "$CUR_DIR/../../../..")
DST=$ROOT/${PLATFORM}/local
TORCH=$DST/torch/sail/include
SRC=$CUR_DIR/pkg/hopper
PPU_SDK=${PPU_SDK:-/usr/local/PPU_SDK}
CPU_COUNT=4

mkdir -p "$ROOT/build/flash-attention/sail" "$DST/flash-attention/sail/lib"
cd "$ROOT/build/flash-attention/sail"

# 保留 TORCH_LIBRARY 注册，只去掉 Python 模块入口。
sed '/^#define CHECK_DEVICE/,$!s/^#ifndef FA3_HLLM_BUILD/#if 0/' "$SRC/flash_api.cpp" > flash_api.cpp
FLAGS=(-std=c++20 -O3 -DNDEBUG -DUSE_PPU -DUSE_AIU=1 -DUSE_HGGC -DUSE_SAIL -D_GLIBCXX_USE_CXX11_ABI=1
  -I$TORCH -I$TORCH/.ppu_compat -I$TORCH/torch/csrc/api/include
  -I$PPU_SDK/include -I$PPU_SDK/targets/x86_64-linux/include
  -I$SRC -I$SRC/../csrc/actlize/include -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
  -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTLASS_DEBUG_TRACE_LEVEL=0
  -DFLASHATTENTION_DISABLE_{BACKWARD,PAGEDKV,APPENDKV,LOCAL,SOFTCAP,FP8,CLUSTER,HDIM64,HDIM96,HDIM128,HDIM192,SM86,SM90})
${CXX:-g++} -fPIC "${FLAGS[@]}" -c flash_api.cpp -o flash_api.o

# Qwen3.5 只用 head_dim=256 的前向内核。
printf '%s\n' "$SRC"/{flash_fwd_combine,flash_prepare_scheduler}.cu \
  "$SRC"/instantiations/flash_fwd_hdim256_{bf16,fp16}{,_split,_packgqa}_sm80.cu |
  xargs -P "$CPU_COUNT" -n 1 "$PPU_SDK/bin/hgcc" -arch=${SAIL_ARCH:-ppu_15} -Xcompiler -fPIC \
    --use_fast_math --expt-relaxed-constexpr --expt-extended-lambda "${FLAGS[@]}" \
    -mllvm -ppu-max-vreg-count=256 -mllvm -ppu-sink-matrix-addr=true -mllvm -ppu-sink-async-addr=true \
    -mllvm -ppu-sink-load-addr=true -mllvm -ppu-sink-store-addr=true -mllvm -ppu-alloca-half-ldst-simplify=true \
    -mllvm -ppu-max-alloca-byte-size=320 -mllvm -ppu-volatile-yield=false -mllvm -sort-copy-before-coalesce=true -c
ar rcs "$DST/flash-attention/sail/lib/libfa3_sail.a" *.o
