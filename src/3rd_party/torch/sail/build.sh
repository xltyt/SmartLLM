#!/bin/bash

set -ex
CUR_FILE=$(readlink -f "$0")
CUR_DIR=$(dirname "$CUR_FILE")
ROOT=$(readlink -f "$CUR_DIR/../../../..")
DST=$ROOT/${PLATFORM}/local/torch/sail
BUILD=$ROOT/build/torch/sail
export MAX_JOBS=${MAX_JOBS:-4}
export CMAKE_BUILD_PARALLEL_LEVEL=$MAX_JOBS

export PPU_SDK=${PPU_SDK:-/usr/local/PPU_SDK}
export PATH=$PPU_SDK/bin:$PATH
export PCCL_INCLUDE_DIR=${PCCL_INCLUDE_DIR:-/usr/local/pccl/include}
export PCCL_LIB_DIR=${PCCL_LIB_DIR:-/usr/local/pccl/lib}
export USE_SAIL=1 USE_PPU=1 PYTORCH_SAIL_ARCH=${SAIL_ARCH:-ppu_15}
export SAILIFY_OUTPUT_DIR=$BUILD/converted
export SAILIFY_IGNORES='**/third_party/cutlass2/examples/common/accutlass.h'
export PYTORCH_BUILD_VERSION=2.13.0 PYTORCH_BUILD_NUMBER=0
unset TORCH_CUDA_ARCH_LIST

mkdir -p "$BUILD"
cd "$CUR_DIR/pkg"
if [ ! -f third_party/ideep/mkl-dnn/CMakeLists.txt ]; then
  git submodule update --init --recursive third_party/ideep
fi
"${PYTHON:-python3}" setup.py sailify
cd "$BUILD"
# 只修改转换后的源码，关闭 Kineto 后仍需要 ActivityType.h。
if ! grep -q 'using Sm80 = PPU0010;' converted/third_party/cutlass/include/cutlass/arch/arch.h; then
  patch -d converted/third_party/cutlass -p1 < converted/third_party/cutlass_platform_numeric_limits_and_arch_aliases.patch
fi
cp -u "$CUR_DIR/pkg/third_party/kineto/libkineto/include/ActivityType.h" converted/
# SAIL 2.13 关闭内置高效注意力时仍会进入 CUDA 分支，PPU 使用独立 FA3。
sed -i '/^#else$/{N;s|#else\n  // CUDA Implementation|#elif !defined(USE_PPU)\n  // CUDA Implementation|;P;D;}' \
  converted/aten/src/ATen/native/transformers/cuda/attention.cu

cmake -S converted -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$DST" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DPython_EXECUTABLE="$(command -v "${PYTHON:-python3}")" -DGLIBCXX_USE_CXX11_ABI=1 \
  -DUSE_SAIL=ON -DUSE_PPU=ON -DUSE_CUDA=ON -DUSE_ROCM=OFF -DUSE_XPU=OFF -DPYTORCH_SAIL_ARCH="$PYTORCH_SAIL_ARCH" \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_PYTHON=OFF -DBUILD_TEST=OFF -DBUILD_BINARY=OFF -DBUILD_LAZY_CUDA_LINALG=OFF \
  -DUSE_DISTRIBUTED=OFF -DUSE_NUMPY=OFF -DUSE_KINETO=OFF -DUSE_GLOG=OFF -DUSE_ITT=OFF -DUSE_PCH=ON \
  -DUSE_FBGEMM=OFF -DUSE_NNPACK=OFF -DUSE_PYTORCH_QNNPACK=OFF -DUSE_XNNPACK=OFF \
  -DUSE_MKL=OFF -DUSE_MKLDNN=ON -DBLAS=OpenBLAS -DBUILD_CUSTOM_PROTOBUF=ON \
  -DUSE_FLASH_ATTENTION=OFF -DUSE_MEM_EFF_ATTENTION=OFF -DUSE_CUDNN=OFF -DUSE_MAGMA=OFF \
  -DUSE_CUSPARSELT=OFF -DUSE_CUDSS=OFF -DUSE_CUFILE=OFF -DUSE_CUSOLVER=OFF
grep -q '^#define AT_MKLDNN_ENABLED() 1' converted/aten/src/ATen/Config.h
cmake --build build --parallel "$MAX_JOBS" --target onnx install
cp -r converted/.ppu_compat "$DST/include/"
cp build/lib/*.a "$DST/lib/"
test -s "$DST/lib/libdnnl.a"

# 同时重命名全局符号和本地 COMDAT 组签名 (n)，避免链接器合并两版 protobuf 的析构函数。
nm --defined-only build/lib/libprotobuf.a |
  awk 'NF == 3 && $2 ~ /[A-Zun]/ && $3 ~ /6google8protobuf|descriptor_table_google_|protobuf_google_/ {print $3, "sail_" $3}' |
  sort -u > protobuf.syms
test -s protobuf.syms
for lib in protobuf onnx_proto onnx torch_cpu torch_cuda torch; do
  objcopy --redefine-syms=protobuf.syms "build/lib/lib$lib.a" "$DST/lib/lib$lib.a"
done
