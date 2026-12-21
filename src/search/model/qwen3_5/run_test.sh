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
export BASE=${BASE:-1}
export FULL=${FULL:-1}

set -x
set -e

if [ -f "$HOME/work/local/conda_env.sh" ]; then
  source "$HOME/work/local/conda_env.sh"
  conda activate dev
fi
TEST_DIR=${ROOT_DIR}/${ARCH_NAME}/test/
TEST_BIN=${ROOT_DIR}/${ARCH_NAME}/test/test_model_qwen3_5

MODEL_NAMES=(Qwen3.8-27B)
for MODEL_NAME in "${MODEL_NAMES[@]}"; do
  mkdir -p "${TEST_DIR}/${MODEL_NAME}"
  cd "${TEST_DIR}/${MODEL_NAME}"
  if [ $BASE -eq 1 ]; then
    export OMP_NUM_THREADS=32
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter='Qwen35CacheTest.*' "$@"
    
    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_emb.py
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelEmb "$@"
    
    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_input_layernorm.py 0
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelLayerInputLayer0 "$@"

    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_gdn.py 0
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter='Model.Qwen35ModelLayerGDN0*' "$@"
    
    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_self_attn.py 3
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelLayerAttn3:Model.Qwen35ModelLayerAttn3Cache:Model.Qwen35AttentionCacheIndices "$@"

    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_layer.py 0
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelLayer0 "$@"

    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_layer.py 3
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelLayer3 "$@"
    #
    MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_rotary_emb.py
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35RotaryEmb "$@"
    #
    MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35AttentionMask "$@"
    #
    if [ "$FULL" = "1" ]; then
      MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_model.py
      MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35Model "$@"
      MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35ModelCache "$@"
      
      MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_lm.py
      MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35Lm "$@"
      MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35LmCache "$@"
      
      MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_runner.py --max-new-tokens 8
      MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${TEST_BIN}" --gtest_filter=Model.Qwen35Runner:Model.Qwen35RunnerCache "$@"
      
      NPU_TEST_BIN=${TEST_BIN}_npu_${CANN_VERSION:-9.0.0}
      if command -v npu-smi >/dev/null && [ -x "${NPU_TEST_BIN}" ]; then
        MODEL_NAME=${MODEL_NAME} python ${CUR_DIR}/test_runner.py --npu
        MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch_npu/lib/:${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${NPU_TEST_BIN}" --gtest_filter=Model.Qwen35Runner "$@"
        MODEL_NAME=${MODEL_NAME} LD_LIBRARY_PATH=${ROOT_DIR}/${ARCH_NAME}/local/torch_npu/lib/:${ROOT_DIR}/${ARCH_NAME}/local/torch/cpu/lib/:$LD_LIBRARY_PATH "${NPU_TEST_BIN}" --gtest_filter=Model.Qwen35RunnerCache "$@"
      fi
    fi
  fi
  cd ..
done

# vim: set expandtab ts=4 sw=4 sts=4:
