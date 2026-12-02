#!/bin/bash
# Examples (additional gtest flags are forwarded to each test binary):
#   bash run_test.sh --decode_graph=false --gtest_filter=RunnerTest.Perf
#   bash run_test.sh --decode_graph=true --gtest_filter=RunnerTest.Perf

CUR_FILE=`readlink -f $0`
CUR_DIR=`dirname $CUR_FILE`
ROOT_DIR=${CUR_DIR}/../../
ARCH=$(uname -m)
if [ "$ARCH" = "x86_64" ]; then
  ARCH_NAME=amd64
else
  ARCH_NAME=arm
fi
BASE=0

set -x
source /data/local/conda_env.sh
conda activate test
cd ${ROOT_DIR}/${ARCH_NAME}/test/

MODEL_NAMES=(Qwen3-0.6B)
for MODEL_NAME in "${MODEL_NAMES[@]}"; do
  mkdir -p ${MODEL_NAME}
  cd ${MODEL_NAME}
  # Runner correctness/perf uses the existing model-specific reference generator.
  if [ ! -f ./test_runner.pt ] || [ ! -f ./test_runner_logits.pt ]; then
    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/model/qwen3/test_runner.py || exit 1
  fi
  export OMP_NUM_THREADS=1
  if [ $BASE -eq 1 ]; then
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_runner "$@" || exit $?
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_kv_cache "$@" || exit $?
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_graph "$@" || exit $?
  fi
  which nvidia-smi &> /dev/null
  if [ $? -eq 0 ]; then
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/gpu/12.2/lib/:$LD_LIBRARY_PATH ../test_runner_gpu_12.2 "$@" || exit $?
  fi
  which npu-smi &> /dev/null
  if [ $? -eq 0 ]; then
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch_npu/lib/:${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_runner_npu_9.0.0 "$@" || exit $?
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch_npu/lib/:${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_kv_cache_npu_9.0.0 "$@" || exit $?
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch_npu/lib/:${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_graph_npu_9.0.0 "$@" || exit $?
  fi
  cd ..
done

# vim: set expandtab ts=4 sw=4 sts=4:
