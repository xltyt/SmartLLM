#!/bin/bash
# Examples (additional gtest flags are forwarded to each test binary):
#   bash run_test.sh --gtest_filter=Qwen3Batch.*

CUR_FILE=`readlink -f $0`
CUR_DIR=`dirname $CUR_FILE`
ROOT_DIR=${CUR_DIR}/../../../../
ARCH=$(uname -m)
if [ "$ARCH" = "x86_64" ]; then
  ARCH_NAME=amd64
else
  ARCH_NAME=arm
fi
BASE=1
export FULL=${FULL:-1}

set -x

if [ -f "$HOME/work/local/conda_env.sh" ]; then
  source "$HOME/work/local/conda_env.sh"
  conda activate dev
fi
TEST_BIN=${ROOT_DIR}/${ARCH_NAME}/test/test_model_qwen3_5
TEST_DIR=${ROOT_DIR}/../SmartLLM_Study/logs/qwen35-$(date +%Y%m%d)

MODEL_NAMES=(Qwen3.8-27B)
for MODEL_NAME in "${MODEL_NAMES[@]}"; do
  mkdir -p "${TEST_DIR}/${MODEL_NAME}" || exit $?
  cd "${TEST_DIR}/${MODEL_NAME}" || exit $?
  if [ $BASE -eq 1 ]; then
    export OMP_NUM_THREADS=32
    
    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_emb.py || exit $?
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelEmb "$@" || exit $?
    
    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_input_layernorm.py 0 || exit $?
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelLayerInputLayer0 "$@" || exit $?

    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_gdn.py 0 || exit $?
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelLayerGDN0 "$@" || exit $?
    
    #MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_self_attn.py 0
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3ModelLayerAttn0 "$@" || exit $?
    #
    #MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_layer.py 0
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3ModelLayer0 "$@" || exit $?
    #
    #MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_layer.py 1
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3ModelLayer1 "$@" || exit $?
    #
    #MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_rotary_emb.py
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3RotaryEmb "$@" || exit $?
    #
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3AttentionMask "$@" || exit $?
    #
    #MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_model.py
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3Model "$@" || exit $?
    #
    #MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_lm.py
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3Lm "$@" || exit $?
    #
    #MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_runner.py
    #MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3 --gtest_filter=Model.Qwen3Runner "$@" || exit $?
    
  fi
  #export OMP_NUM_THREADS=1
  #which npu-smi &> /dev/null
  #if [ $? -eq 0 ]; then
  #  MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch_npu/lib/:${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH ../test_model_qwen3_npu_9.0.0 --gtest_filter='Qwen3Batch.*' "$@" || exit $?
  #fi
  cd ..
done

# vim: set expandtab ts=4 sw=4 sts=4:
