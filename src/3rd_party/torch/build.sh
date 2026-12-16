#!/bin/bash

set -x
set -e

CUR_FILE=`readlink -f $0`
CUR_DIR=`dirname $CUR_FILE`
set -e
set -x

DST=$CUR_DIR/../../../${PLATFORM}/local
DST_C=$(echo $DST | sed 's/\//\\\//g')
if [ "$(uname -s)" = "Darwin" ]; then
  CPU_COUNT=2
else
  CPU_COUNT=$(cat /proc/cpuinfo | grep "processor" | awk -F": " '{print $2}' | wc -l)
  #CPU_COUNT=12
fi
ARCH=$(uname -m)

mkdir -p ${CUR_DIR}/../../../build
cd ${CUR_DIR}/../../../build

export PATH=$DST/bin:$PATH
export LD_LIBRARY_PATH=$DST/lib:$LD_LIBRARY_PATH
export PKG_CONFIG_PATH=$DST/lib/pkgconfig:$PKG_CONFIG_PATH
. $CUR_DIR/../build_conf.sh

# Build ROCm separately from the existing CPU/CUDA installations. Run on the
# target Linux host after initializing pkg and its recursive submodules.
if [ "${MODE:-}" = "hip" ]; then
  ROCM_HOME=${ROCM_HOME:-${ROCM_PATH:-/opt/rocm}}
  HIP_PREFIX=${TORCH_HIP_PREFIX:-$DST/torch/hip}
  HIP_SOURCE=${TORCH_HIP_SOURCE:-$CUR_DIR/../../../build/pytorch-hip}
  HIP_BUILD=${TORCH_HIP_BUILD:-$CUR_DIR/../../../build/libtorch-hip}
  PYTHON=${PYTHON:-python3}
  export PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH:-gfx950}
  export ROCM_PATH=$ROCM_HOME
  export USE_ROCM=ON
  export USE_CUDA=OFF
  if [ ! -d "$ROCM_HOME/include" ] || [ ! -f "$CUR_DIR/pkg/CMakeLists.txt" ]; then
    echo "HIP build requires ROCM_HOME and initialized PyTorch submodules" >&2
    exit 1
  fi
  if [ ! -d "$HIP_SOURCE" ]; then
    cp -a "$CUR_DIR/pkg" "$HIP_SOURCE"
  fi
  cd "$HIP_SOURCE"
  "$PYTHON" tools/amd_build/build_amd.py
  cmake -S "$HIP_SOURCE" -B "$HIP_BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$HIP_PREFIX" \
    -DCMAKE_PREFIX_PATH="$ROCM_HOME;$DST" \
    -DROCM_PATH="$ROCM_HOME" \
    -DPYTORCH_ROCM_ARCH="$PYTORCH_ROCM_ARCH" \
    -DUSE_ROCM=ON \
    -DUSE_CUDA=OFF \
    -DBUILD_PYTHON=OFF \
    -DBUILD_TEST=OFF \
    -DBUILD_SHARED_LIBS=ON \
    -DUSE_GLOG=OFF \
    -DUSE_DISTRIBUTED=ON \
    -DUSE_NCCL=ON \
    -DGLIBCXX_USE_CXX11_ABI="${TORCH_CXX11_ABI:-1}"
  cmake --build "$HIP_BUILD" --parallel "${MAX_JOBS:-4}"
  cmake --install "$HIP_BUILD"
  exit 0
fi

export TORCH_VERSION=2.10.0
#tar zxf $CUR_DIR/pkg/pytorch-${TORCH_VERSION}-git.tar.gz
if [ "$(uname -s)" = "Darwin" ]; then
  cp -RP "$CUR_DIR/pkg/." pytorch
else
  cp -r "$CUR_DIR/pkg/." pytorch
fi
cd pytorch
#export TORCH_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=0"
#export GLIBCXX_USE_CXX11_ABI=0
#sed -i '71aset(GLIBCXX_USE_CXX11_ABI 0)' CMakeLists.txt
#sed -i 's/PYTHON_EXECUTABLE={sys.executable}/PYTHON_EXECUTABLE=python3/g' third_party/onnx/setup.py
#sed -i 's/add_library/#add_library/g' cmake/public/glog.cmake

if [ ! -d $DST/torch/cpu/lib ]; then
  mkdir -p build_cpu
  cd build_cpu
  #USE_CUDA=False \
  #BUILD_TEST=False \
  #BUILD_ONNX_PYTHON=False \
  #BUILD_SHARED_LIBS=True \
  #MAX_JOBS=8 \
  #BUILD_CUSTOM_PROTOBUF=OFF \
  #CMAKE_PREFIX_PATH=$DST \
  #CMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
  #CMAKE_MODULE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
  #CMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
  #python3 ../tools/build_libtorch.py
  #rm -rf $DST/torch/cpu
  #mkdir -p $DST/torch/cpu/lib
  #cp -r ../torch/include $DST/torch/cpu/include
  #cp build/lib/*.so $DST/torch/cpu/lib
  #mkdir -p $DST/torch/cpu/share
  #cp -r ../torch/share/cmake/ $DST/torch/cpu/share/cmake
  #mkdir -p $DST/torch/cpu/bin
  #cp -f build/sleef/bin/* $DST/torch/cpu/bin/
  if [ "$PLATFORM" = "arm" ]; then
    #sed -i '545,546s/^/#/' ../CMakeLists.txt
    
    if [ "$(uname -s)" = "Darwin" ]; then
      cmake --fresh \
      -DUSE_CUDA=OFF \
      -DUSE_ROCM=OFF \
      -DUSE_MPS=OFF \
      -DBUILD_TEST=OFF \
      -DBUILD_PYTHON=OFF \
      -DBUILD_ONNX_PYTHON=OFF \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_CUSTOM_PROTOBUF=OFF \
      -DUSE_GLOG=OFF \
      -DCMAKE_PREFIX_PATH="$DST" \
      -DCMAKE_INSTALL_PREFIX="$DST/torch/cpu" \
      -DPython_EXECUTABLE="$(which python3)" \
      -DProtobuf_PROTOC_EXECUTABLE="$DST/bin/protoc" \
        ..
    elif [ "$ARCH" = "aarch64" ]; then
      cmake \
      -DUSE_CUDA=False \
      -DUSE_ROCM=OFF \
      -DBUILD_TEST=False \
      -DBUILD_PYTHON=False \
      -DBUILD_ONNX_PYTHON=False \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_CUSTOM_PROTOBUF=OFF \
      -DUSE_GLOG=OFF \
      -DCMAKE_PREFIX_PATH=$DST \
      -DCMAKE_EXE_LINKER_FLAGS="-L$DST/lib -static-libstdc++ -static-libgcc -lprotobuf -l:libgfortran.a -Wl,--no-as-needed -lgfortran" \
      -DCMAKE_MODULE_LINKER_FLAGS="-L$DST/lib -static-libstdc++ -static-libgcc -lprotobuf -l:libgfortran.a -Wl,--no-as-needed -lgfortran" \
      -DCMAKE_SHARED_LINKER_FLAGS="-L$DST/lib -static-libstdc++ -static-libgcc -lprotobuf -l:libgfortran.a -Wl,--no-as-needed -lgfortran" \
      -DCMAKE_INSTALL_PREFIX=$DST/torch/cpu \
      -DPython_EXECUTABLE=$(which python3) \
      ..
    else
      cmake \
      -DUSE_CUDA=False \
      -DUSE_ROCM=OFF \
      -DBUILD_TEST=False \
      -DBUILD_PYTHON=False \
      -DBUILD_ONNX_PYTHON=False \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_CUSTOM_PROTOBUF=OFF \
      -DUSE_GLOG=OFF \
      -DCMAKE_PREFIX_PATH=$DST \
      -DCMAKE_EXE_LINKER_FLAGS="-L$DST/lib -static-libstdc++ -static-libgcc -lprotobuf -l:libgfortran.a -Wl,--no-as-needed -lgfortran" \
      -DCMAKE_MODULE_LINKER_FLAGS="-L$DST/lib -static-libstdc++ -static-libgcc -lprotobuf -l:libgfortran.a -Wl,--no-as-needed -lgfortran" \
      -DCMAKE_SHARED_LINKER_FLAGS="-L$DST/lib -static-libstdc++ -static-libgcc -lprotobuf -l:libgfortran.a -Wl,--no-as-needed -lgfortran" \
      -DCMAKE_INSTALL_PREFIX=$DST/torch/cpu \
      -DCMAKE_C_COMPILER=${CROSS_COMPILE}gcc \
      -DCMAKE_CXX_COMPILER=${CROSS_COMPILE}g++ \
      -DCMAKE_LINKER=${CROSS_COMPILE}ld \
      -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
      -DCMAKE_SYSTEM_NAME=Linux \
      -DGLIBCXX_USE_CXX11_ABI=1 \
      -DNATIVE_BUILD_DIR=$DST/../../amd64/local/torch/cpu/ \
      -DONNX_CUSTOM_PROTOC_EXECUTABLE=$DST/../../amd64/local/bin/protoc \
      -DProtobuf_PROTOC_EXECUTABLE=$DST/../../amd64/local/bin/protoc \
      ..
    fi
    make VERBOSE=1 -j${CPU_COUNT}
    make install
    #cp lib/libgloo.a $DST/torch/cpu/lib/
    #cp lib/libonnx_proto.a $DST/torch/cpu/lib/
    #cp lib/libonnx.a $DST/torch/cpu/lib/
    #cp lib/libclog.a $DST/torch/cpu/lib/
  else
    source $DST/intel/setvars.sh
    source $DST/intel/mkl/latest/env/vars.sh
    echo $MKLROOT 
    cmake \
    -DUSE_CUDA=False \
    -DUSE_ROCM=OFF \
    -DBUILD_TEST=False \
    -DBUILD_PYTHON=False \
    -DBUILD_ONNX_PYTHON=False \
    -DBUILD_SHARED_LIBS=ON \
    -DBUILD_CUSTOM_PROTOBUF=OFF \
    -DUSE_GLOG=OFF \
    -DCMAKE_PREFIX_PATH=$DST \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
    -DCMAKE_MODULE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
    -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
    -DCMAKE_INSTALL_PREFIX=$DST/torch/cpu \
    -DUSE_STATIC_MKL=ON \
    -DUSE_MKLDNN=ON \
    -DUSE_MKL=ON \
    -DUSE_XPU=OFF \
    -DUSE_MPI=OFF \
    -DMKL_ROOT=$DST/intel/mkl/latest \
    ..
    make VERBOSE=1 -j${CPU_COUNT}
    make install
    #cp lib/libgloo.a $DST/torch/cpu/lib/
    #cp lib/libonnx_proto.a $DST/torch/cpu/lib/
    #cp lib/libonnx.a $DST/torch/cpu/lib/
    #cp lib/libclog.a $DST/torch/cpu/lib/
    mkdir -p $DST/torch/cpu/bin
    cp -f sleef/bin/* $DST/torch/cpu/bin/
  fi
  cd ..
  rm -rf build_cpu
fi

CUDA_VERSIONS=(12.2)
if [ "${MODE:-}" = "cpu" ]; then
  CUDA_VERSIONS=()
fi
for CUDA_VERSION in "${CUDA_VERSIONS[@]}"; do
  if [ ! -d $DST/torch/gpu/${CUDA_VERSION}/lib ]; then
    mkdir -p build_${CUDA_VERSION}
    cd build_${CUDA_VERSION}
    ##-DTORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a"
    ##CUDA_HOST_COMPILER=cc
    #PYTHON_EXECUTABLE=/usr/bin/python3 \
    #LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/lib64:/usr/local/lib:$LD_LIBRARY_PATH \
    #PATH=/usr/local/cuda-${CUDA_VERSION}/bin:$PATH \
    #CUDA_BIN_PATH=/usr/local/cuda-${CUDA_VERSION}/bin \
    #CUDA_HOME=/usr/local/cuda-${CUDA_VERSION}/ \
    #CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-${CUDA_VERSION}/ \
    #CUDNN_LIB_DIR=/usr/local/cuda-${CUDA_VERSION}/lib64 \
    #USE_CUDA=True \
    #BUILD_TEST=False \
    #TORCH_CUDA_ARCH_LIST="7.0 7.2 7.5 8.0 8.6 8.7 8.9 9.0 9.0a" \
    #TORCH_NVCC_FLAGS="-Xfatbin -compress-all" \
    #USE_SYSTEM_NCCL=False \
    #USE_NCCL=False \
    #BUILD_ONNX_PYTHON=False \
    #BUILD_SHARED_LIBS=True \
    #MAX_JOBS=2 \
    #python3 ../tools/build_libtorch.py
    #rm -rf $DST/torch/gpu/${CUDA_VERSION}
    #mkdir -p $DST/torch/gpu/${CUDA_VERSION}/lib
    #cp -r ../torch/include $DST/torch/gpu/${CUDA_VERSION}/include
    #cp build/lib/*.so $DST/torch/gpu/${CUDA_VERSION}/lib
    #mkdir -p $DST/torch/gpu/${CUDA_VERSION}/share
    #cp -r ../torch/share/cmake/ $DST/torch/gpu/${CUDA_VERSION}/share/cmake
    if [ "$PLATFORM" = "arm" ]; then
      echo "ARM"
    else
      LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VERSION}/lib64:/usr/local/lib:$LD_LIBRARY_PATH \
      PATH=/usr/local/cuda-${CUDA_VERSION}/bin:$PATH \
      cmake \
      -DCUDA_BIN_PATH=/usr/local/cuda-${CUDA_VERSION}/bin \
      -DCUDA_HOME=/usr/local/cuda-${CUDA_VERSION}/ \
      -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-${CUDA_VERSION}/ \
      -DCUDNN_LIB_DIR=/usr/local/cuda-${CUDA_VERSION}/lib64 \
      -DTORCH_CUDA_ARCH_LIST="8.0 8.6 8.7 8.9 9.0 9.0a" \
      -DTORCH_NVCC_FLAGS="-Xfatbin -compress-all" \
      -DUSE_SYSTEM_NCCL=False \
      -DUSE_NCCL=False \
      -DUSE_CUDA=True \
      -DBUILD_TEST=False \
      -DBUILD_PYTHON=False \
      -DBUILD_ONNX_PYTHON=False \
      -DBUILD_SHARED_LIBS=ON \
      -DBUILD_CUSTOM_PROTOBUF=OFF \
      -DUSE_GLOG=OFF \
      -DCMAKE_PREFIX_PATH=$DST \
      -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
      -DCMAKE_MODULE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
      -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
      -DCMAKE_INSTALL_PREFIX=$DST/torch/gpu/${CUDA_VERSION} \
      ..
    make VERBOSE=1 -j4
    make install
    fi
    cd ..
    rm -rf build_${CUDA_VERSION}
  fi
done

cd ..
rm -rf pytorch

# vim: set expandtab ts=4 sw=4 sts=4:
