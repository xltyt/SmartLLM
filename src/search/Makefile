CURRENT_PATH := $(abspath $(lastword $(MAKEFILE_LIST)))
CURRENT_DIR := $(shell dirname $(CURRENT_PATH))
DATE = $(shell date "+%Y%m%d%H")
ARCH := $(shell uname -m)

MODE ?= cpu
SAIL_MODE := $(filter sail ppu,$(MODE))
CUDA_VERSION ?= 12.2
CANN_VERSION ?= 9.0.0
CANN_HOME ?= $(if $(ASCEND_HOME_PATH),$(ASCEND_HOME_PATH),/usr/local/Ascend/ascend-toolkit/latest)
OS := $(shell uname -s)
PLATFORM ?= amd64

VERSION=$(shell awk -F'|' '{print $$2}' ../../README.md | sed '/^ *$$/d' | awk -F'`' '{print $$2}' | tail -1)
ifeq ($(PLATFORM),arm)
  ifeq ($(MODE),npu)
    BUILD_MODULE_NAME=llm_service_arm_npu_$(CANN_VERSION)
  else
    BUILD_MODULE_NAME=llm_service_arm
  endif
else
  ifneq ($(SAIL_MODE),)
    BUILD_MODULE_NAME=llm_service_sail
  else ifeq ($(MODE),hip)
    BUILD_MODULE_NAME=llm_service_hip
  else ifeq ($(MODE),gpu)
	BUILD_MODULE_NAME=llm_service_gpu_$(CUDA_VERSION)
  else
    BUILD_MODULE_NAME=llm_service
  endif
endif

ifeq ($(OS),Darwin)
  CC=clang
  CXX=clang++
  AR=ar
  STRIP=strip -x
else ifeq ($(PLATFORM),arm)
	CC=aarch64-linux-gnu-gcc
	CXX=aarch64-linux-gnu-g++
	STRIP=aarch64-linux-gnu-strip
else
	STRIP=strip
endif

MAJOR=2
MINOR=3

APP_DIR := $(CURRENT_DIR)/../../$(PLATFORM)/bin
OBJS_DIR := $(CURRENT_DIR)/../../$(PLATFORM)/build/$(BUILD_MODULE_NAME)
THIRD_DIR := $(CURRENT_DIR)/../../$(PLATFORM)/local
TEST_DIR := $(CURRENT_DIR)/../../$(PLATFORM)/test
ifeq ($(PLATFORM),arm)
  ifeq ($(ARCH), x86_64)
    THIRD_HOST_DIR := $(THIRD_DIR)/../../amd64/local
  else
    THIRD_HOST_DIR := $(THIRD_DIR)
  endif
else
  THIRD_HOST_DIR := $(THIRD_DIR)
endif

TORCH_INCLUDE =
ifneq ($(SAIL_MODE),)
  # Prefer the local SAIL installation, then the active Python environment.
  PYTHON ?= python3
  ifeq ($(filter clean distclean,$(MAKECMDGOALS)),)
    ifneq ($(wildcard $(THIRD_DIR)/torch/sail/lib/libtorch_cuda.so),)
      TORCH_ROOT ?= $(THIRD_DIR)/torch/sail
    endif
    ifndef TORCH_ROOT
      TORCH_ROOT := $(shell $(PYTHON) -c 'import os, torch; print(os.path.dirname(torch.__file__) if getattr(torch.version, "ppu", None) else "")')
    endif
    ifeq ($(wildcard $(TORCH_ROOT)/lib/libtorch_cuda.so),)
      $(error MODE=sail requires PyTorch-for-SAIL. Set PYTHON or TORCH_ROOT)
    endif
  endif
  TORCH_CXX11_ABI ?= 1
  SAIL_CUDA_HOME ?= $(if $(CUDA_HOME),$(CUDA_HOME),/usr/local/PPU_SDK/CUDA_SDK)
  SAIL_NVCC ?= $(SAIL_CUDA_HOME)/bin/nvcc
  TORCH_INCLUDE = -I$(SAIL_CUDA_HOME)/include
  QWEN35_GPU_OBJ := $(OBJS_DIR)/model/qwen3_5/qwen35_rms.o
  TORCH_LIB = -Wl,--no-as-needed -ltorch_cuda -lc10_cuda -Wl,--as-needed -lc10 -ltorch_cpu -ltorch
  TORCH_LIB += -L$(SAIL_CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(SAIL_CUDA_HOME)/lib64 -Wl,-rpath,$(TORCH_ROOT)/lib
  # PLA 1.1 exports the native FlashQLA and v-last entry points from its Torch extensions.
  SAIL_SITE := $(abspath $(TORCH_ROOT)/..)
  SAIL_PLA ?= $(if $(wildcard $(SAIL_SITE)/pla-1.1.0*.dist-info),1,0)
  ifeq ($(SAIL_PLA),1)
    PLA_LIBS := $(wildcard $(SAIL_SITE)/pla/prefill/flashqla/_C*.so $(SAIL_SITE)/pla/decode/gdn/v_last/_C*.so)
    ifneq ($(words $(PLA_LIBS)),2)
      $(error SAIL_PLA=1 requires PLA 1.1 FlashQLA and v-last in $(SAIL_SITE))
    endif
    CFLAGS += -DUSE_SAIL_PLA=1
    PLA_PYTHON := $(abspath $(SAIL_SITE)/../../lib$(notdir $(abspath $(SAIL_SITE)/..)).so)
    TORCH_LIB += $(PLA_LIBS) -Wl,--no-as-needed -ltorch_python $(PLA_PYTHON) -Wl,--as-needed
    TORCH_LIB += -Wl,-rpath,$(SAIL_SITE)/../..
  endif
else ifeq ($(MODE),hip)
  ROCM_HOME ?= $(if $(ROCM_PATH),$(ROCM_PATH),/opt/rocm)
  HIPCC ?= $(ROCM_HOME)/bin/hipcc
  HIP_ARCH_FLAGS ?= $(addprefix --offload-arch=,$(subst ;, ,$(PYTORCH_ROCM_ARCH)))
  QWEN35_GPU_OBJ := $(OBJS_DIR)/model/qwen3_5/qwen35_rms.o
  TORCH_ROOT ?= $(THIRD_DIR)/torch/hip
  PYTHON ?= python3
  AITER_GDN_DIR := $(abspath $(TORCH_ROOT)/../aiter/ops/triton/_triton_kernels/gated_delta_net/decode)
  AITER_GDN_SOURCES := $(addprefix $(AITER_GDN_DIR)/,fused_recurrent.py fused_sigmoid_gating_recurrent.py)
  HIP_AITER_GDN ?= $(if $(and $(filter gfx950,$(PYTORCH_ROCM_ARCH)),$(filter 2,$(words $(wildcard $(AITER_GDN_SOURCES))))),1,0)
  ifeq ($(HIP_AITER_GDN),1)
    CFLAGS += -DUSE_HIP_AITER_GDN=1
  endif
  TORCH_CXX11_ABI ?= 1
  TORCH_INCLUDE = -I$(ROCM_HOME)/include
  TORCH_LIB = -Wl,--no-as-needed -ltorch_hip -lc10_hip -Wl,--as-needed -lc10 -ltorch_cpu -ltorch
  TORCH_LIB += -L$(ROCM_HOME)/lib -lamdhip64 -Wl,-rpath,$(ROCM_HOME)/lib -Wl,-rpath,$(TORCH_ROOT)/lib
else ifeq ($(MODE),gpu)
  TORCH_ROOT = $(THIRD_DIR)/torch/gpu/$(CUDA_VERSION)
  TORCH_LIB = -Wl,--no-as-needed -ltorch_cuda -lc10_cuda -Wl,--as-needed -lc10 -ltorch_cpu -ltorch
else 
  ifeq ($(MODE),npu)
    TORCH_ROOT = $(THIRD_DIR)/torch_npu/
    TORCH_LIB = -L$(THIRD_DIR)/torch/cpu/lib/ -Wl,--no-as-needed -ltorch_npu -Wl,--as-needed -ltorch_cpu -ltorch -lc10
    TORCH_LIB += -L$(CANN_HOME)/lib64 -lascendcl -lmsprofiler
    TORCH_INCLUDE = -I$(THIRD_DIR)/torch/cpu/include
    TORCH_INCLUDE += -I$(THIRD_DIR)/torch/cpu/include/torch/csrc/api/include/
    TORCH_INCLUDE += -I$(THIRD_DIR)/torch/cpu/include/torch/csrc/distributed
    # Use ACL headers from the same CANN installation as the linked libraries.
    TORCH_INCLUDE += -I$(CANN_HOME)/include
  else
    TORCH_ROOT = $(THIRD_DIR)/torch/cpu
    TORCH_LIB = -ltorch_cpu -ltorch -lc10 -Wl,-rpath,'$(if $(filter Darwin,$(OS)),@loader_path,$$ORIGIN)/../local/torch/cpu/lib'
  endif
endif

# Use the compiled FlashAttention extension matching the active LibTorch.
ifneq ($(SAIL_MODE)$(filter hip,$(MODE)),)
  FA_SITE := $(abspath $(TORCH_ROOT)/..)
  FA_PKG := $(CURRENT_DIR)/../3rd_party/flash-attention/pkg
  ifneq ($(SAIL_MODE),)
    FA_LIB ?= $(firstword $(wildcard $(FA_SITE)/flash_attn_3/_C*.so))
  else
    FA_LIB ?= $(firstword $(wildcard $(FA_PKG)/flash_attn_2_cuda*.so $(FA_SITE)/flash_attn_2_cuda*.so))
  endif
  ifneq ($(FA_LIB),)
    FA_PYTHON_NAME := $(notdir $(abspath $(FA_SITE)/..))
    FA_PYTHON ?= $(or $(wildcard $(FA_SITE)/../../lib$(FA_PYTHON_NAME).so),-l$(FA_PYTHON_NAME))
    CFLAGS += -DUSE_QWEN35_FA=1
    TORCH_LIB += -Wl,--no-as-needed -ltorch $(FA_LIB) $(FA_PYTHON) -Wl,--as-needed -Wl,-rpath,$(FA_SITE)/../..
    ifeq ($(MODE),hip)
      TORCH_LIB += -Wl,--no-as-needed -ltorch_python -Wl,--as-needed
    endif
  endif
endif

CUDA_INCLUDE ?= 
ifeq ($(MODE),gpu)
  CUDA_INCLUDE = -I/usr/local/cuda-$(CUDA_VERSION)/include
endif
CUDA_LIB ?= 
ifeq ($(MODE),gpu)
  CUDA_LIB = -L/usr/local/cuda-$(CUDA_VERSION)/lib64/ -lcudart_static -lcublas_static -lcublasLt_static
  ifeq ($(CUDA_VERSION),11.3)
    CUDA_LIB += -lculibos
  else ifeq ($(CUDA_VERSION),11.4)
    CUDA_LIB += -lculibos
  else ifeq ($(CUDA_VERSION),12.4)
    CUDA_LIB += -lculibos
  endif
  CUDA_LIB += -Wl,-rpath,/usr/local/cuda-$(CUDA_VERSION)/lib64/ 
  #CUDA_LIB += /usr/local/cuda-$(CUDA_VERSION)/lib64/stubs/libnvidia-ml.so
endif
INCLUDES += \
  -I. \
  -I../common \
  -I$(OBJS_DIR) \
  -I$(TORCH_ROOT)/include/ \
  -I$(TORCH_ROOT)/include/torch/csrc/api/include/ \
  $(TORCH_INCLUDE) \
  $(CUDA_INCLUDE) \
  -I$(THIRD_DIR)/include/eigen3/ \
  -I$(THIRD_DIR)/include/

ABSL_LIB = -labsl_cord -labsl_cordz_info -labsl_cord_internal -labsl_cordz_functions -labsl_cordz_handle -labsl_crc_cord_state -labsl_crc32c -labsl_crc_internal -labsl_crc_cpu_detect -labsl_str_format_internal -labsl_raw_hash_set -labsl_hash -labsl_city -labsl_bad_variant_access -labsl_low_level_hash -labsl_hashtablez_sampler -labsl_exponential_biased -labsl_synchronization -labsl_graphcycles_internal -labsl_kernel_timeout_internal -labsl_stacktrace -labsl_symbolize -labsl_debugging_internal -labsl_demangle_internal -labsl_malloc_internal -labsl_time -labsl_civil_time -labsl_strings -labsl_strings_internal -labsl_string_view -labsl_base -lrt -labsl_spinlock_wait -labsl_int128 -labsl_time_zone -labsl_bad_optional_access -labsl_throw_delegate -labsl_raw_logging_internal -labsl_log_severity

BASE_LIBS += $(THIRD_DIR)/../lib/libmycommon.a
BASE_LIBS += \
  -L$(TORCH_ROOT)/lib $(TORCH_LIB) \
  $(CUDA_LIB) \
  -L$(THIRD_DIR)/lib -L$(THIRD_DIR)/lib64 \
  $(ABSL_LIB) \
  -lsafetensors_cpp \
  -lboost_system -lboost_filesystem -lboost_regex \
  -lpcre2-32 -lpcre2-16 -lpcre2-8 \
  -licuuc -licuio -licudata \
  -lprotoc -lprotobuf \
  -lleveldb -llz4 -lsnappy \
  -lglog \
  -lgtest \
  -lgflags \
  -lcurl \
  -lssl -lcrypto \
  -lz \
  -lm \
  -lrt \
  -ldl \
  -lpthread

ifeq ($(OS),Darwin)
  BASE_LIBS := $(filter-out -lrt,$(BASE_LIBS))
endif

LIBS += \
  -L. \
  $(BASE_LIBS)

ifeq ($(MODE),gpu)
  CFLAGS += -DUSE_GPU=1 -DMY_CUDA_VERSION=\"$(CUDA_VERSION)\" -DGLIBCXX_USE_CXX11_ABI=1
endif
ifeq ($(MODE),npu)
  # torch_npu also includes bundled ACL files by explicit relative paths.
  # Load CANN's declarations first so their shared include guards prevent mixing.
  CFLAGS += -include $(CANN_HOME)/include/acl/acl.h
  CFLAGS += -DUSE_NPU=1 -DMY_CANN_VERSION=\"$(CANN_VERSION)\" -DGLIBCXX_USE_CXX11_ABI=1
endif
CXX_STANDARD ?= $(if $(filter hip sail ppu,$(MODE)),c++20,c++17)
CFLAGS    += -O2 -g -std=$(CXX_STANDARD)
ifeq ($(OS),Darwin)
  OMP_ROOT := $(shell brew --prefix libomp)
  CFLAGS += -Xclang -fopenmp
  CFLAGS += -D_LIBCPP_ENABLE_CXX17_REMOVED_UNARY_BINARY_FUNCTION
  INCLUDES += -I$(OMP_ROOT)/include
  LIBS += -L$(OMP_ROOT)/lib -lomp
else
  CFLAGS += -fopenmp
endif
ifneq ($(SAIL_MODE),)
  # Select glog before torch/cuda.h includes c10/util/Exception.h.
  CFLAGS += -DUSE_SAIL=1 -DC10_USE_GLOG= -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_CXX11_ABI)
else ifeq ($(MODE),hip)
  CFLAGS += -DUSE_HIP=1 -DUSE_ROCM=1 -D__HIP_PLATFORM_AMD__=1 -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_CXX11_ABI)
else ifneq ($(OS),Darwin)
  CFLAGS += -static-libstdc++ -static-libgcc
endif
ifeq ($(PLATFORM),amd64)
  CFLAGS += -mavx -mavx2
  #CFLAGS += -march=native
endif
CFLAGS	  += -DNDEBUG -DFORTIFY_SOURCE=2 -fPIC
CFLAGS	  += -Wno-deprecated-declarations
#CFLAGS    += -DMKL_ILP64 -m64 -I${MKLROOT}/include
LIBPATHS  +=
CPPFLAGS  = $(CFLAGS) -std=$(CXX_STANDARD)
CXXFLAGS  = $(CFLAGS) -std=$(CXX_STANDARD)

SOURCES += \
  utils/model_utils.o \
  layers/activation.o \
  layers/layer_norm.o \
  layers/rotary_embedding.o \
  layers/sampler.o \
  model/model.o \
  model/qwen3/qwen3.o \
  model/qwen3_5/qwen3_5.o \
  model/qwen3_5/qwen3_5_utils.o \
  graph.o \
  runner.o \
  engine.o \
  kv_cache.o \
  token/core_bpe.cpp \
  token/tiktoken.cpp \
  token/qwen_token.cpp \
  flags.cpp \
  main.cpp
OBJS := $(addprefix $(OBJS_DIR)/,$(patsubst %.cpp,%.o,$(SOURCES)))
OBJS := $(patsubst %.c,%.o,$(OBJS)) $(QWEN35_GPU_OBJ)

OBJS_PB := \
    $(OBJS_DIR)/search.pb.o

BINS = \
	$(APP_DIR)/$(BUILD_MODULE_NAME)

all : prep $(BINS) test

.PHONY: prep

prep:
	@mkdir -p $(OBJS_DIR)

ifeq ($(OS),Darwin)
  $(BINS): LIBS += -Wl,-dead_strip \
    -Wl,-U,_MallocExtension_ReleaseFreeMemory \
    -Wl,-U,_ProfilerStart \
    -Wl,-U,_ProfilerStop
endif

$(APP_DIR)/$(BUILD_MODULE_NAME) : $(OBJS_PB) $(OBJS) $(OBJS_DIR)/main.o
ifeq ($(MODE),gpu)
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(THIRD_DIR)/lib/libbrpc.a $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -Wl,-rpath,/usr/local/cuda-$(CUDA_VERSION)/lib64/
else
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(THIRD_DIR)/lib/libbrpc.a $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib
endif
	$(STRIP) $@
  
ifeq ($(MODE),gpu)
  TEST_LAYERS_MODULE_NAME=test_layers_gpu_$(CUDA_VERSION)
  TEST_MODEL_QWEN3_MODULE_NAME=test_model_qwen3_gpu_$(CUDA_VERSION)
  TEST_MODEL_QWEN3_5_MODULE_NAME=test_model_qwen3_5_gpu_$(CUDA_VERSION)
  TEST_GDN_MODULE_NAME=test_gdn_gpu_$(CUDA_VERSION)
  TEST_RUNNER_MODULE_NAME=test_runner_gpu_$(CUDA_VERSION)
  TEST_KV_CACHE_MODULE_NAME=test_kv_cache_gpu_$(CUDA_VERSION)
  TEST_GRAPH_MODULE_NAME=test_graph_gpu_$(CUDA_VERSION)
else
  ifeq ($(MODE),npu)
    TEST_LAYERS_MODULE_NAME=test_layers_npu_$(CANN_VERSION)
    TEST_MODEL_QWEN3_MODULE_NAME=test_model_qwen3_npu_$(CANN_VERSION)
    TEST_MODEL_QWEN3_5_MODULE_NAME=test_model_qwen3_5_npu_$(CANN_VERSION)
    TEST_GDN_MODULE_NAME=test_gdn_npu_$(CANN_VERSION)
    TEST_RUNNER_MODULE_NAME=test_runner_npu_$(CANN_VERSION)
    TEST_KV_CACHE_MODULE_NAME=test_kv_cache_npu_$(CANN_VERSION)
    TEST_GRAPH_MODULE_NAME=test_graph_npu_$(CANN_VERSION)
  else
    TEST_LAYERS_MODULE_NAME=test_layers
    TEST_MODEL_QWEN3_MODULE_NAME=test_model_qwen3
    TEST_MODEL_QWEN3_5_MODULE_NAME=test_model_qwen3_5
    TEST_GDN_MODULE_NAME=test_gdn
    TEST_RUNNER_MODULE_NAME=test_runner
    TEST_KV_CACHE_MODULE_NAME=test_kv_cache
    TEST_GRAPH_MODULE_NAME=test_graph
  endif
endif
TEST_MODEL_UTILS_MODULE_NAME=test_module_utils
TEST_TOKEN_MODULE_NAME=test_token
ifneq ($(SAIL_MODE),)
  TEST_LAYERS_MODULE_NAME=test_layers_sail
  TEST_MODEL_UTILS_MODULE_NAME=test_module_utils_sail
  TEST_MODEL_QWEN3_MODULE_NAME=test_model_qwen3_sail
  TEST_MODEL_QWEN3_5_MODULE_NAME=test_model_qwen3_5_sail
  TEST_GDN_MODULE_NAME=test_gdn_sail
  TEST_RUNNER_MODULE_NAME=test_runner_sail
  TEST_KV_CACHE_MODULE_NAME=test_kv_cache_sail
  TEST_GRAPH_MODULE_NAME=test_graph_sail
  TEST_TOKEN_MODULE_NAME=test_token_sail
else ifeq ($(MODE),hip)
  TEST_LAYERS_MODULE_NAME=test_layers_hip
  TEST_MODEL_QWEN3_MODULE_NAME=test_model_qwen3_hip
  TEST_MODEL_QWEN3_5_MODULE_NAME=test_model_qwen3_5_hip
  TEST_GDN_MODULE_NAME=test_gdn_hip
  TEST_RUNNER_MODULE_NAME=test_runner_hip
  TEST_KV_CACHE_MODULE_NAME=test_kv_cache_hip
  TEST_GRAPH_MODULE_NAME=test_graph_hip
endif

test: \
	$(TEST_DIR)/$(TEST_LAYERS_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_MODEL_UTILS_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_MODEL_QWEN3_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_GDN_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_RUNNER_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_KV_CACHE_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_GRAPH_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_TOKEN_MODULE_NAME)

$(TEST_DIR)/$(TEST_LAYERS_MODULE_NAME) : \
	$(OBJS_DIR)/layers/test_layers.o \
	$(OBJS_DIR)/layers/activation.o \
	$(OBJS_DIR)/layers/layer_norm.o \
	$(OBJS_DIR)/layers/rotary_embedding.o \
	$(OBJS_DIR)/layers/sampler.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

$(TEST_DIR)/$(TEST_MODEL_UTILS_MODULE_NAME) : \
	$(OBJS_DIR)/utils/test_model_utils.o \
	$(OBJS_DIR)/utils/model_utils.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

$(TEST_DIR)/$(TEST_MODEL_QWEN3_MODULE_NAME) : \
	$(OBJS_DIR)/model/qwen3/test_qwen3.o \
	$(OBJS_DIR)/model/qwen3/qwen3.o \
	$(OBJS_DIR)/kv_cache.o \
	$(OBJS_DIR)/layers/layer_norm.o \
	$(OBJS_DIR)/utils/model_utils.o \
	$(OBJS_DIR)/token/core_bpe.o \
	$(OBJS_DIR)/token/tiktoken.o \
	$(OBJS_DIR)/token/qwen_token.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

$(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MODULE_NAME) : \
	$(OBJS_DIR)/model/qwen3_5/test_qwen3_5.o \
	$(OBJS_DIR)/model/qwen3_5/qwen3_5.o \
	$(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o \
	$(OBJS_DIR)/kv_cache.o \
	$(OBJS_DIR)/utils/model_utils.o \
	$(OBJS_DIR)/token/core_bpe.o \
	$(OBJS_DIR)/token/tiktoken.o \
	$(OBJS_DIR)/token/qwen_token.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

$(TEST_DIR)/$(TEST_GDN_MODULE_NAME) : \
	$(OBJS_DIR)/model/qwen3_5/test_gdn.o \
	$(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o \
	$(OBJS_DIR)/utils/model_utils.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

$(TEST_DIR)/$(TEST_RUNNER_MODULE_NAME) : \
	$(OBJS_DIR)/test_runner.o \
	$(OBJS_DIR)/model/model.o \
	$(OBJS_DIR)/model/qwen3/qwen3.o \
	$(OBJS_DIR)/model/qwen3_5/qwen3_5.o \
	$(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o \
	$(OBJS_DIR)/graph.o \
	$(OBJS_DIR)/runner.o \
	$(OBJS_DIR)/kv_cache.o \
	$(OBJS_DIR)/layers/layer_norm.o \
	$(OBJS_DIR)/utils/model_utils.o \
	$(OBJS_DIR)/token/core_bpe.o \
	$(OBJS_DIR)/token/tiktoken.o \
	$(OBJS_DIR)/token/qwen_token.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

$(TEST_DIR)/$(TEST_KV_CACHE_MODULE_NAME) : \
	$(OBJS_DIR)/test_kv_cache.o \
	$(OBJS_DIR)/kv_cache.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

$(TEST_DIR)/$(TEST_GRAPH_MODULE_NAME) : \
	$(OBJS_DIR)/test_graph.o \
	$(OBJS_DIR)/graph.o \
	$(OBJS_DIR)/model/qwen3/qwen3.o \
	$(OBJS_DIR)/kv_cache.o \
	$(OBJS_DIR)/layers/layer_norm.o \
	$(OBJS_DIR)/utils/model_utils.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

# Use the Protobuf headers matching the project's protoc and brpc before Torch's copy.
$(OBJS_DIR)/search.pb.o $(OBJS_DIR)/main.o: INCLUDES := -I$(THIRD_DIR)/include/ $(INCLUDES)

ifneq ($(QWEN35_GPU_OBJ),)
$(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MODULE_NAME) $(TEST_DIR)/$(TEST_RUNNER_MODULE_NAME): $(QWEN35_GPU_OBJ)
$(OBJS_DIR)/model/qwen3_5/qwen3_5.o: Makefile $(OBJS_DIR)/.flash-attn-$(if $(FA_LIB),1,0)
$(OBJS_DIR)/.flash-attn-$(if $(FA_LIB),1,0):
	@mkdir -p $(@D)
	@rm -f $(@D)/.flash-attn-0 $(@D)/.flash-attn-1
	@touch $@
$(QWEN35_GPU_OBJ): model/qwen3_5/qwen35_rms.cu model/qwen3_5/qwen3_5_utils.h
	@mkdir -p $(@D)
ifeq ($(MODE),hip)
	$(HIPCC) -x hip $(HIP_ARCH_FLAGS) $(filter-out -fopenmp,$(CXXFLAGS)) $(INCLUDES) -c $< -o $@
else
	$(SAIL_NVCC) -std=$(CXX_STANDARD) -O2 -arch=sm_80 -Xcompiler -fPIC $(filter -D%,$(CXXFLAGS)) -I$(SAIL_CUDA_HOME)/include/cccl $(INCLUDES) -c $< -o $@
endif
endif

$(OBJS_DIR)/search.pb.o: proto/search.proto
	$(THIRD_HOST_DIR)/bin/protoc --cpp_out=$(OBJS_DIR) --proto_path=$(CURRENT_DIR)/proto $(CURRENT_DIR)/proto/search.proto
	$(CC) $(CPPFLAGS) $(INCLUDES) -c $(OBJS_DIR)/search.pb.cc -o $(OBJS_DIR)/search.pb.o

$(TEST_DIR)/$(TEST_TOKEN_MODULE_NAME) : \
	$(OBJS_DIR)/token/test_token.o \
	$(OBJS_DIR)/token/core_bpe.o \
	$(OBJS_DIR)/token/tiktoken.o \
	$(OBJS_DIR)/token/qwen_token.o
	$(CXX) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LIBS) $(WEB_LIBPATHS) $(WEB_LIBS) -Wl,-rpath,../lib -Wl,-rpath,lib -lgtest
	$(STRIP) $@

ifeq ($(MODE),hip)
# Rebuild both sides of the dispatch when switching between AITER and the reference.
$(OBJS_DIR)/model/qwen3_5/qwen3_5.o $(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o: $(OBJS_DIR)/.aiter-gdn-$(HIP_AITER_GDN)
$(OBJS_DIR)/.aiter-gdn-$(HIP_AITER_GDN):
	@mkdir -p $(@D)
	@rm -f $(@D)/.aiter-gdn-0 $(@D)/.aiter-gdn-1
	@touch $@
ifeq ($(HIP_AITER_GDN),1)
$(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o: $(OBJS_DIR)/qwen35_aiter_gdn.inc
$(OBJS_DIR)/qwen35_aiter_gdn.inc: model/qwen3_5/compile_aiter_gdn.py $(AITER_GDN_SOURCES)
	@mkdir -p $(@D)
	$(PYTHON) $< $@
endif
endif

# Shared cache and model declarations are used across directory boundaries.
$(OBJS_DIR)/model/qwen3_5/test_qwen3_5.o $(OBJS_DIR)/model/qwen3_5/qwen3_5.o: model/qwen3_5/qwen3_5.h model/qwen3_5/qwen3_5_utils.h kv_cache.h model/model.h
$(OBJS_DIR)/model/qwen3_5/test_qwen3_5.o: utils/model_utils.h token/core_bpe.h token/tiktoken.h token/qwen_token.h
$(OBJS_DIR)/model/qwen3_5/test_gdn.o $(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o: model/qwen3_5/qwen3_5_utils.h
$(OBJS_DIR)/model/qwen3_5/test_gdn.o: utils/model_utils.h
$(OBJS_DIR)/kv_cache.o $(OBJS_DIR)/model/qwen3/qwen3.o $(OBJS_DIR)/graph.o $(OBJS_DIR)/runner.o $(OBJS_DIR)/engine.o $(OBJS_DIR)/model/qwen3/test_qwen3.o $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/test_kv_cache.o $(OBJS_DIR)/test_graph.o: kv_cache.h
$(OBJS_DIR)/model/qwen3/qwen3.o $(OBJS_DIR)/graph.o $(OBJS_DIR)/runner.o $(OBJS_DIR)/engine.o $(OBJS_DIR)/model/qwen3/test_qwen3.o $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/test_graph.o: model/qwen3/qwen3.h

# Model interface and generic decode context cross component boundaries.
$(OBJS_DIR)/model/model.o $(OBJS_DIR)/model/qwen3/qwen3.o $(OBJS_DIR)/graph.o $(OBJS_DIR)/runner.o $(OBJS_DIR)/engine.o $(OBJS_DIR)/kv_cache.o $(OBJS_DIR)/model/qwen3/test_qwen3.o $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/test_graph.o $(OBJS_DIR)/test_kv_cache.o: model/model.h
$(OBJS_DIR)/model/model.o: model/qwen3/qwen3.h model/qwen3_5/qwen3_5.h
$(OBJS_DIR)/runner.o: model/qwen3_5/qwen3_5.h

# Rebuild graph users when its class layout changes.
$(OBJS_DIR)/graph.o $(OBJS_DIR)/runner.o $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/test_graph.o: graph.h
$(OBJS_DIR)/runner.o $(OBJS_DIR)/test_runner.o: runner.h

# Weight-loader signatures are shared by model, runner and utility tests.
$(OBJS_DIR)/utils/model_utils.o $(OBJS_DIR)/utils/test_model_utils.o $(OBJS_DIR)/model/qwen3/qwen3.o $(OBJS_DIR)/model/qwen3/test_qwen3.o $(OBJS_DIR)/runner.o $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/test_graph.o: utils/model_utils.h

$(OBJS_DIR)/engine.o: engine.h runner.h graph.h token/qwen_token.h
$(OBJS_DIR)/main.o: engine.h flags.h
$(OBJS_DIR)/flags.o: flags.h

# Tokenizer constructor signatures and slot layout are shared with test callers.
$(OBJS_DIR)/engine.o $(OBJS_DIR)/token/core_bpe.o $(OBJS_DIR)/token/tiktoken.o $(OBJS_DIR)/token/qwen_token.o $(OBJS_DIR)/token/test_token.o $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/model/qwen3/test_qwen3.o: token/core_bpe.h token/tiktoken.h token/qwen_token.h

$(OBJS_DIR)/%.o:%.cpp
	@mkdir -p $(shell dirname $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
$(OBJS_DIR)/%.o:%.cc
	@mkdir -p $(shell dirname $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $? -o $@

clean:
	rm -f $(OBJS)
	rm -f $(OBJS_DIR)/search.pb.*
	rm -f $(OBJS_DIR)/main.o
	rm -f $(OBJS_DIR)/layers/test_layers.o
	rm -f $(OBJS_DIR)/token/test_token.o
	rm -f $(OBJS_DIR)/utils/test_model_utils.o
	rm -f $(OBJS_DIR)/model/qwen3/test_qwen3.o
	rm -f $(OBJS_DIR)/model/qwen3_5/test_qwen3_5.o $(OBJS_DIR)/model/qwen3_5/qwen3_5.o
	rm -f $(OBJS_DIR)/model/qwen3_5/test_gdn.o $(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o
	rm -f $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/test_kv_cache.o $(OBJS_DIR)/test_graph.o
	rm -rf rpc_data

distclean:
	make clean
	rm -rf $(APP_DIR)
