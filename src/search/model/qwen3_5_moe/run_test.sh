#!/bin/bash

CUR_FILE=`readlink -f "$0"`
CUR_DIR=`dirname "$CUR_FILE"`
ROOT_DIR=${CUR_DIR}/../../../../
ARCH=$(uname -m)
if [ "$ARCH" = "x86_64" ]; then
  ARCH_NAME=amd64
else
  ARCH_NAME=arm
fi
export BASE=${BASE:-1}
export FULL=${FULL:-1}

set -x
set -e

if [ -f "$HOME/work/local/conda_env.sh" ]; then
  source "$HOME/work/local/conda_env.sh"
  conda activate dev
fi
TEST_DIR=${ROOT_DIR}/${ARCH_NAME}/test/
TEST_BIN=${ROOT_DIR}/${ARCH_NAME}/test/test_model_qwen3_5_moe

MODEL_NAMES=(Qwen3.6-35B-A3B)
for MODEL_NAME in "${MODEL_NAMES[@]}"; do
  mkdir -p "${TEST_DIR}/${MODEL_NAME}"
  cd "${TEST_DIR}/${MODEL_NAME}"
  if [ $BASE -eq 1 ]; then
    export OMP_NUM_THREADS=32
    if [ "$FULL" = "1" ]; then
      MODEL_NAME=${MODEL_NAME} python "${CUR_DIR}/test_model_load.py"
      MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35MoeModelLoad "$@"

      MODEL_NAME=${MODEL_NAME} python "${CUR_DIR}/test_router.py"
      MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35MoeRouter "$@"
    fi
  fi
  cd ..
done

# vim: set expandtab ts=4 sw=4 sts=4:
