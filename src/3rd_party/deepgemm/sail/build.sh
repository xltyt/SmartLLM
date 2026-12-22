#!/bin/bash

set -eux
CUR_DIR=$(dirname "$(readlink -f "$0")")
ROOT=$(readlink -f "$CUR_DIR/../../../..")
DST=$ROOT/${PLATFORM}/local/deepgemm/sail/include

# 只安装上游头文件，具体内核由模型实例化。
cd "$CUR_DIR/pkg"
mkdir -p "$DST/csrc"
cp -r csrc/{utils,jit,jit_kernels} "$DST/csrc/"
cp -r third-party/actlize_v1.0.0/include/. "$DST/"
cp -r deep_gemm/include/deep_gemm "$DST/"
