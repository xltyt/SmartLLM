#!/bin/bash

set -eux
CUR_DIR=$(dirname "$(readlink -f "$0")")
TORCH=$1/torch/sail/include
DG=$1/deepgemm/sail/include
OUT=$2/model/qwen3_5/deepgemm/sail
PPU_SDK=${PPU_SDK:-/usr/local/PPU_SDK}

mkdir -p "$OUT"
cd "$OUT"
# 重新选型后，旧分组不能混入新归档。
rm -f gemm_*.cu gemm_*.o libqwen35_deepgemm_sail.a.tmp
FLAGS=(-std=c++20 -O3 -fPIC -DNDEBUG -DUSE_PPU -DUSE_HGGC -DUSE_SAIL -D_GLIBCXX_USE_CXX11_ABI=1
  -I. -I$TORCH -I$TORCH/.ppu_compat -I$TORCH/torch/csrc/api/include
  -I$PPU_SDK/include -I$PPU_SDK/targets/x86_64-linux/include)

# 上游选型头文件包含 torch/python.h，生成器只依赖整数运算。
mkdir -p torch
echo '#pragma once' > torch/python.h
${CXX:-g++} "${FLAGS[@]}" -I"$DG" "$CUR_DIR/generate_sail.cpp" -o generate_sail
./generate_sail
${CXX:-g++} "${FLAGS[@]}" -c "$CUR_DIR/sail_linear.cpp" -o sail_linear.o

printf '%s\n' gemm_*.cu | xargs -P 4 -n 1 "$PPU_SDK/bin/hgcc" -arch=ppu_15 -dopt 3 -O3 -std=c++17 \
  -DUSE_HGGC -DUSE_CLANG -DUSE_ACWRAPPER -DNDEBUG -Xcompiler -fPIC \
  -I"$CUR_DIR" -I"$DG" -ftemplate-depth=8192 --expt-relaxed-constexpr --expt-extended-lambda \
  -Xllvm -ppu-patch-fence-ppu=false -Xllvm -wno-loop-miss-transform -Xllvm -ppu-cg-to-kp1=true \
  -Xllvm -ppu-fix-uninit=true -Xllvm -ppu-simt-branch=false -Xllvm -ppu-pref-mma-reuse=true -c
ar rcs libqwen35_deepgemm_sail.a.tmp sail_linear.o gemm_*.o
mv libqwen35_deepgemm_sail.a.tmp libqwen35_deepgemm_sail.a
