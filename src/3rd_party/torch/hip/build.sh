#!/bin/bash

set -exo pipefail
CUR_DIR=$(dirname "$(readlink -f "$0")")
ROOT=$(readlink -f "$CUR_DIR/../../../..")
DST=$ROOT/${PLATFORM:-amd64}/local/torch/hip/2.16
BUILD=$ROOT/build/torch/hip/2.16
export MAX_JOBS=64
export CMAKE_BUILD_PARALLEL_LEVEL=64
export ROCM_PATH=${ROCM_HOME:-${ROCM_PATH:-/opt/rocm}}
export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx950}
export PATH=$ROCM_PATH/bin:$PATH
PYTHON=${PYTHON:-python3}
test -x "$ROCM_PATH/bin/hipcc"
test -f "$CUR_DIR/pkg/third_party/protobuf/cmake/CMakeLists.txt"
grep -q '^2\.16\.' "$CUR_DIR/pkg/version.txt"
if [ -f "$ROCM_PATH/lib/host-math/lib/librocm-openblas.so" ]; then
  export OpenBLAS_HOME="$ROCM_PATH/lib/host-math"
  export OpenBLAS_LIB_NAME=rocm-openblas
fi

# HIPify 会改写源码，只在构建副本中执行，保留失败后的 Ninja 增量构建。
mkdir -p "$BUILD"
cd "$BUILD"
if [ ! -f source/.hipified ]; then
  mkdir -p source
  tar -C "$CUR_DIR/pkg" --exclude=.git -cf - . | tar -C source -xf -
  (cd source && "$PYTHON" tools/amd_build/build_amd.py)
  # HIPHooks 默认延迟加载 libcaffe2_nvrtc.so。直接将驱动入口编入 libtorch_hip.a。
  sed -i '/^  # See NOTE \[ ATen NVRTC Stub and HIP \]/,/^  install(TARGETS caffe2_nvrtc/c\  list(APPEND Caffe2_HIP_SRCS ${ATen_NVRTC_STUB_SRCS})' source/caffe2/CMakeLists.txt
  sed -i 's/^#if defined(USE_DIRECT_NVRTC)$/#if defined(USE_DIRECT_NVRTC) || defined(USE_ROCM)/' source/aten/src/ATen/hip/detail/HIPHooks.cpp
  touch source/.hipified
fi
# Qwen3 持有 c10d::Backend 指针。2.16 将引用计数方法移到了源文件中。
if ! grep -q 'c10d/Backend.cpp' source/caffe2/CMakeLists.txt; then
  echo 'target_sources(torch_cpu PRIVATE
    ${TORCH_SRC_DIR}/csrc/distributed/c10d/Backend.cpp
    ${TORCH_SRC_DIR}/csrc/distributed/c10d/debug.cpp
    ${TORCH_SRC_DIR}/csrc/distributed/c10d/logging.cpp
  )' >>source/caffe2/CMakeLists.txt
fi
export CC="$ROCM_PATH/bin/amdclang"
export CXX="$ROCM_PATH/bin/amdclang++"

cmake \
  -S source \
  -B build \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$BUILD/install" \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DPython_EXECUTABLE="$(command -v "$PYTHON")" \
  -DGLIBCXX_USE_CXX11_ABI="${TORCH_CXX11_ABI:-1}" \
  -DPYTORCH_ROCM_ARCH="$PYTORCH_ROCM_ARCH" \
  -DGPU_TARGETS="$PYTORCH_ROCM_ARCH" \
  -DUSE_ROCM=ON \
  -DUSE_CUDA=OFF \
  -DUSE_XPU=OFF \
  -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_PYTHON=OFF \
  -DBUILD_TEST=OFF \
  -DBUILD_BINARY=OFF \
  -DBUILD_ONNX_PYTHON=OFF \
  -DUSE_DISTRIBUTED=OFF \
  -DUSE_NUMPY=OFF \
  -DUSE_KINETO=OFF \
  -DUSE_GLOG=OFF \
  -DUSE_ITT=OFF \
  -DUSE_FBGEMM=OFF \
  -DUSE_FBGEMM_GENAI=OFF \
  -DUSE_NNPACK=OFF \
  -DUSE_PYTORCH_QNNPACK=OFF \
  -DUSE_XNNPACK=OFF \
  -DUSE_MKL=OFF \
  -DUSE_MKLDNN=OFF \
  -DBLAS=OpenBLAS \
  -DBUILD_CUSTOM_PROTOBUF=ON \
  -DUSE_FLASH_ATTENTION=OFF \
  -DUSE_MEM_EFF_ATTENTION=OFF \
  -DUSE_ROCM_CK_GEMM=OFF \
  -DUSE_MSLK=OFF \
  -DUSE_MAGMA=OFF
grep -q '^USE_ROCM:BOOL=ON$' build/CMakeCache.txt

cmake \
  --build build \
  --parallel "$MAX_JOBS" \
  --target \
    onnx \
    install
test -s build/lib/libtorch_hip.a
test -s build/lib/libc10_hip.a
cp build/lib/*.a install/lib/

# 与 SAIL 一样隔离 Torch 内置 protobuf，避免与 brpc 的 protobuf 重复注册。
nm --defined-only build/lib/libprotobuf.a |
  awk 'NF == 3 && $2 ~ /[A-Zun]/ && $3 ~ /6google8protobuf|descriptor_table_google_|protobuf_google_/ {print $3, "hip_" $3}' |
  sort -u > protobuf.syms
test -s protobuf.syms
for lib in protobuf onnx_proto onnx torch_cpu torch torch_hip; do
  objcopy --redefine-syms=protobuf.syms "build/lib/lib$lib.a" "install/lib/lib$lib.a"
done
mkdir -p "$DST"
cp -a install/. "$DST/"
