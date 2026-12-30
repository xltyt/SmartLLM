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
  PPU_SDK ?= /usr/local/PPU_SDK
  PCCL_LIB_DIR ?= /usr/local/pccl/lib
  SAIL_ARCH ?= ppu_15
  # The existing PPU safetensors and Abseil archives contain non-PIE objects.
  LDFLAGS ?= -no-pie
  override TORCH_ROOT := $(THIRD_DIR)/torch/sail
  TORCH_CXX11_ABI := 1
  FA_LIB := $(THIRD_DIR)/flash-attention/sail/lib/libfa3_sail.a
  PLA_LIB := $(THIRD_DIR)/pla/sail/lib/libpla_sail.a
  OBJS_DIR := $(OBJS_DIR)-static-$(SAIL_ARCH)
  QWEN35_DG_DIR := model/qwen3_5/deepgemm/sail
  QWEN35_DG_LIB := $(OBJS_DIR)/$(QWEN35_DG_DIR)/libqwen35_deepgemm_sail.a
  QWEN35_GPU_OBJ := $(OBJS_DIR)/model/qwen3_5/qwen35_rms.o
  CFLAGS += -DUSE_PPU=1 -DUSE_HGGC=1 -DUSE_SAIL_PLA=1 -DUSE_QWEN35_FA=1
  TORCH_INCLUDE = -I$(TORCH_ROOT)/include/.ppu_compat
  TORCH_INCLUDE += -I$(PPU_SDK)/include -I$(PPU_SDK)/targets/x86_64-linux/include
  # Keep operator registration objects even when no direct C++ symbol refers to them.
  TORCH_LIB = -Wl,--start-group $(PLA_LIB)
  TORCH_LIB += -Wl,--whole-archive $(FA_LIB) $(addprefix $(TORCH_ROOT)/lib/lib,torch.a torch_cpu.a torch_cuda.a c10_cuda.a) -Wl,--no-whole-archive
  TORCH_LIB += $(addprefix $(TORCH_ROOT)/lib/lib,c10.a cpuinfo.a dnnl.a)
  TORCH_LIB += $(wildcard $(addprefix $(TORCH_ROOT)/lib/lib,Caffe2_perfkernels_*.a caffe2_protos.a sleef.a fmt.a clog.a pthreadpool.a))
  TORCH_LIB += $(addprefix $(TORCH_ROOT)/lib/lib,onnx.a onnx_proto.a protobuf.a) -Wl,--end-group
  TORCH_LIB += -L$(PPU_SDK)/lib -Wl,-rpath,$(PPU_SDK)/lib -L$(PCCL_LIB_DIR) -Wl,-rpath,$(PCCL_LIB_DIR)
  TORCH_LIB += -lhggcrt1 -lhggc -lhgrtc -lacblas -lacblasLt -lacrand -lacfft -lacsolver -lacsparse -lhgToolsExt -lpccl -lopenblas -lnuma
  SAIL_ARCHIVES := $(filter %.a,$(TORCH_LIB))
else ifeq ($(MODE),hip)
  ROCM_HOME ?= $(if $(ROCM_PATH),$(ROCM_PATH),/opt/rocm)
  HIPCC ?= $(ROCM_HOME)/bin/hipcc
  # 仅显式指定外部动态 LibTorch 时沿用 wheel 路径。
  HIP_STATIC := $(if $(TORCH_ROOT),$(wildcard $(TORCH_ROOT)/lib/libtorch_hip.a),local)
  ifneq ($(HIP_STATIC),)
    PYTORCH_ROCM_ARCH ?= gfx950
    OBJS_DIR := $(OBJS_DIR)-static-2.16-$(subst ;,-,$(PYTORCH_ROCM_ARCH))
  endif
  HIP_ARCH_FLAGS ?= $(addprefix --offload-arch=,$(subst ;, ,$(PYTORCH_ROCM_ARCH)))
  QWEN35_GPU_OBJ := $(OBJS_DIR)/model/qwen3_5/qwen35_rms.o
  TORCH_ROOT ?= $(THIRD_DIR)/torch/hip/2.16
  PYTHON ?= python3
  ifneq ($(HIP_STATIC),)
    # 静态 LibTorch 与构建时使用的 AITER 不再位于同一个 site-packages。
    AITER_ROOT ?= $(shell $(PYTHON) -c 'import importlib.util as u; s=u.find_spec("aiter"); print(s.submodule_search_locations[0] if s and s.submodule_search_locations else "")')
  else
    AITER_ROOT ?= $(abspath $(TORCH_ROOT)/../aiter)
  endif
  AITER_GDN_DIR := $(AITER_ROOT)/ops/triton/_triton_kernels/gated_delta_net/decode
  AITER_GDN_SOURCES := $(addprefix $(AITER_GDN_DIR)/,fused_recurrent.py fused_sigmoid_gating_recurrent.py)
  HIP_AITER_GDN ?= $(if $(and $(filter gfx950,$(PYTORCH_ROCM_ARCH)),$(filter 2,$(words $(wildcard $(AITER_GDN_SOURCES))))),1,0)
  ifeq ($(HIP_AITER_GDN),1)
    CFLAGS += -DUSE_HIP_AITER_GDN=1
  endif
  TORCH_CXX11_ABI ?= 1
  TORCH_INCLUDE = -I$(ROCM_HOME)/include
  ifneq ($(HIP_STATIC),)
    FA_LIB ?= $(THIRD_DIR)/flash-attention/hip/2.16/lib/libfa2_hip.a
    CFLAGS += -DUSE_QWEN35_FA=1 -DUSE_HIPBLASLT=1 -DC10_USE_GLOG=
    TORCH_LIB = -Wl,--start-group $(FA_LIB)
    TORCH_LIB += -Wl,--whole-archive $(addprefix $(TORCH_ROOT)/lib/lib,torch.a torch_cpu.a torch_hip.a c10_hip.a) -Wl,--no-whole-archive
    TORCH_LIB += $(addprefix $(TORCH_ROOT)/lib/lib,c10.a cpuinfo.a)
    TORCH_LIB += $(wildcard $(addprefix $(TORCH_ROOT)/lib/lib,Caffe2_perfkernels_*.a caffe2_protos.a sleef.a fmt.a clog.a pthreadpool.a))
    TORCH_LIB += $(addprefix $(TORCH_ROOT)/lib/lib,onnx.a onnx_proto.a protobuf.a) -Wl,--end-group
    TORCH_LIB += -L$(ROCM_HOME)/lib -Wl,-rpath,$(ROCM_HOME)/lib -lamdhip64 -lMIOpen -lhiprtc -lroctx64
    TORCH_LIB += -lhipblas -lrocblas -lhipfft -lhiprand -lhipsparse -lhipsolver -lhipblaslt -lrocsolver
    TORCH_LIB += $(if $(wildcard $(ROCM_HOME)/lib/libhipsparselt.so),-lhipsparselt) -lnuma
    ifneq ($(wildcard $(ROCM_HOME)/lib/llvm/lib/libomp.so),)
      TORCH_LIB += -L$(ROCM_HOME)/lib/llvm/lib -Wl,-rpath,$(ROCM_HOME)/lib/llvm/lib -lomp
    endif
    ifneq ($(wildcard $(ROCM_HOME)/lib/host-math/lib/librocm-openblas.so),)
      TORCH_LIB += -L$(ROCM_HOME)/lib/host-math/lib -Wl,-rpath,$(ROCM_HOME)/lib/host-math/lib -lrocm-openblas
    else
      TORCH_LIB += -lopenblas
    endif
    HIP_ARCHIVES := $(filter %.a,$(TORCH_LIB))
  else
    TORCH_LIB = -Wl,--no-as-needed -ltorch_hip -lc10_hip -Wl,--as-needed -lc10 -ltorch_cpu -ltorch
    TORCH_LIB += -L$(ROCM_HOME)/lib -lamdhip64 -Wl,-rpath,$(ROCM_HOME)/lib -Wl,-rpath,$(TORCH_ROOT)/lib
  endif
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
ifeq ($(MODE)$(HIP_STATIC),hip)
  FA_SITE := $(abspath $(TORCH_ROOT)/..)
  FA_PKG := $(CURRENT_DIR)/../3rd_party/flash-attention/pkg
  FA_LIB ?= $(firstword $(wildcard $(FA_PKG)/flash_attn_2_cuda*.so $(FA_SITE)/flash_attn_2_cuda*.so))
  ifneq ($(FA_LIB),)
    FA_PYTHON_NAME := $(notdir $(abspath $(FA_SITE)/..))
    FA_PYTHON ?= $(or $(wildcard $(FA_SITE)/../../lib$(FA_PYTHON_NAME).so),-l$(FA_PYTHON_NAME))
    CFLAGS += -DUSE_QWEN35_FA=1
    TORCH_LIB += -Wl,--no-as-needed -ltorch $(FA_LIB) $(FA_PYTHON) -Wl,--as-needed -Wl,-rpath,$(FA_SITE)/../..
    TORCH_LIB += -Wl,--no-as-needed -ltorch_python -Wl,--as-needed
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

ifneq ($(SAIL_MODE)$(HIP_STATIC),)
  # Keep brpc on the project protobuf and protoc. Torch archives use absolute paths.
  BASE_LIBS := $(filter-out -L$(TORCH_ROOT)/lib,$(BASE_LIBS))
endif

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
  TEST_MODEL_UTILS_MODULE_NAME=test_module_utils_hip
  TEST_TOKEN_MODULE_NAME=test_token_hip
  TEST_MODEL_QWEN3_MODULE_NAME=test_model_qwen3_hip
  TEST_MODEL_QWEN3_5_MODULE_NAME=test_model_qwen3_5_hip
  TEST_GDN_MODULE_NAME=test_gdn_hip
  TEST_RUNNER_MODULE_NAME=test_runner_hip
  TEST_KV_CACHE_MODULE_NAME=test_kv_cache_hip
  TEST_GRAPH_MODULE_NAME=test_graph_hip
endif

TEST_MODEL_QWEN3_5_MOE_MODULE_NAME := $(subst test_model_qwen3_5,test_model_qwen3_5_moe,$(TEST_MODEL_QWEN3_5_MODULE_NAME))
test: \
	$(TEST_DIR)/$(TEST_LAYERS_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_MODEL_UTILS_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_MODEL_QWEN3_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MOE_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_GDN_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_RUNNER_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_KV_CACHE_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_GRAPH_MODULE_NAME) \
	$(TEST_DIR)/$(TEST_TOKEN_MODULE_NAME)

ifneq ($(HIP_STATIC),)
  $(OBJS_DIR)/model/qwen3_5/qwen3_5.o $(OBJS_DIR)/model/qwen3_5/test_qwen3_5.o: model/qwen3_5/deepgemm/hip/hip_linear.h
  HIP_TESTS := $(addprefix $(TEST_DIR)/,test_layers_hip test_module_utils_hip test_model_qwen3_hip \
               test_model_qwen3_5_hip test_model_qwen3_5_moe_hip test_gdn_hip test_runner_hip test_kv_cache_hip test_graph_hip test_token_hip)
  $(BINS) $(HIP_TESTS): .EXTRA_PREREQS := $(wildcard $(HIP_ARCHIVES))
  $(OBJS_DIR)/search.pb.o: | prep
  $(OBJS_DIR)/main.o: $(OBJS_DIR)/search.pb.o
.PHONY: check-hip
check-hip: all
	@set -e; for bin in $(BINS) $(HIP_TESTS); do \
	  deps=$$(ldd "$$bin") || exit 1; \
	  if echo "$$deps" | grep -E 'not found|lib(torch|c10|python|fa2_hip|caffe2_nvrtc)[^/ ]*\.so|flash_attn[^/ ]*\.so' || grep -aqF libcaffe2_nvrtc.so "$$bin"; then \
	    echo "Unexpected runtime dependencies in $$bin" >&2; exit 1; \
	  fi; \
	  echo "Checked $$bin"; \
	done
endif

ifneq ($(SAIL_MODE),)
  # GNU Make 4.3+ tracks the archives without adding them to $^ a second time.
  $(BINS): .EXTRA_PREREQS := $(wildcard $(SAIL_ARCHIVES))
  $(TEST_DIR)/%_sail: .EXTRA_PREREQS := $(wildcard $(SAIL_ARCHIVES))
  $(OBJS_DIR)/search.pb.o: | prep
  $(OBJS_DIR)/main.o: $(OBJS_DIR)/search.pb.o
  $(OBJS_DIR)/model/qwen3_5/qwen3_5.o $(OBJS_DIR)/model/qwen3_5/test_qwen3_5.o: $(QWEN35_DG_DIR)/sail_linear.h
.PHONY: check-sail
check-sail: all
	@set -e; for bin in $(BINS) $(TEST_DIR)/test_*_sail; do \
	  deps=$$(ldd "$$bin") || exit 1; \
	  if echo "$$deps" | grep -E 'not found|lib(torch|c10|python|deepgemm|pla_sail|fa3_sail)[^/ ]*\.so|site-packages/|_C[^/ ]*\.so'; then \
	    echo "Unexpected runtime dependencies in $$bin" >&2; exit 1; \
	  fi; \
	  echo "Checked $$bin"; \
	done
endif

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

$(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MOE_MODULE_NAME) : \
	$(OBJS_DIR)/model/qwen3_5_moe/test_qwen3_5_moe.o \
	$(OBJS_DIR)/model/qwen3_5_moe/qwen3_5_moe.o \
	$(OBJS_DIR)/model/qwen3_5/qwen3_5.o \
	$(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o \
	$(OBJS_DIR)/kv_cache.o \
	$(OBJS_DIR)/utils/model_utils.o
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

ifneq ($(SAIL_MODE),)
  QWEN35_TARGETS := $(BINS) $(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MODULE_NAME) \
                    $(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MOE_MODULE_NAME) $(TEST_DIR)/$(TEST_RUNNER_MODULE_NAME)
  $(QWEN35_TARGETS): $(QWEN35_DG_LIB)
  # Run the four hgcc jobs before the main parallel build.
  ifneq ($(filter all test check-sail $(QWEN35_TARGETS),$(or $(MAKECMDGOALS),all)),)
    SAIL_BUILD_FIRST := $(QWEN35_DG_LIB)
    $(OBJS_PB) $(QWEN35_GPU_OBJ): | $(SAIL_BUILD_FIRST)
  endif
$(QWEN35_DG_LIB): $(addprefix $(QWEN35_DG_DIR)/,build.sh generate_sail.cpp sail_kernel.cuh sail_linear.cpp sail_linear.h) \
                 $(wildcard $(THIRD_DIR)/deepgemm/sail/include/deep_gemm/impls/bf16_gemm_cute_free.cuh)
	PPU_SDK="$(PPU_SDK)" CXX="$(CXX)" bash $< "$(THIRD_DIR)" "$(abspath $(OBJS_DIR))"
endif

ifneq ($(QWEN35_GPU_OBJ),)
$(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MODULE_NAME) $(TEST_DIR)/$(TEST_MODEL_QWEN3_5_MOE_MODULE_NAME) \
$(TEST_DIR)/$(TEST_RUNNER_MODULE_NAME): $(QWEN35_GPU_OBJ)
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
	$(PPU_SDK)/bin/hgcc -std=$(CXX_STANDARD) -O2 -arch=$(SAIL_ARCH) -Xcompiler -fPIC $(filter -D%,$(CXXFLAGS)) $(INCLUDES) -c $< -o $@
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
$(OBJS_DIR)/model/qwen3_5_moe/qwen3_5_moe.o $(OBJS_DIR)/model/qwen3_5_moe/test_qwen3_5_moe.o: \
	model/qwen3_5_moe/qwen3_5_moe.h model/qwen3_5/qwen3_5.h model/model.h utils/model_utils.h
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

$(OBJS_DIR)/%.o:%.cpp | $(SAIL_BUILD_FIRST)
	@mkdir -p $(shell dirname $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@
$(OBJS_DIR)/%.o:%.cc
	@mkdir -p $(shell dirname $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $? -o $@

clean:
ifneq ($(SAIL_MODE),)
	rm -rf $(OBJS_DIR)/$(QWEN35_DG_DIR)
endif
	rm -f $(OBJS)
	rm -f $(OBJS_DIR)/search.pb.*
	rm -f $(OBJS_DIR)/main.o
	rm -f $(OBJS_DIR)/layers/test_layers.o
	rm -f $(OBJS_DIR)/token/test_token.o
	rm -f $(OBJS_DIR)/utils/test_model_utils.o
	rm -f $(OBJS_DIR)/model/qwen3/test_qwen3.o
	rm -f $(OBJS_DIR)/model/qwen3_5/test_qwen3_5.o $(OBJS_DIR)/model/qwen3_5/qwen3_5.o
	rm -f $(OBJS_DIR)/model/qwen3_5_moe/test_qwen3_5_moe.o $(OBJS_DIR)/model/qwen3_5_moe/qwen3_5_moe.o
	rm -f $(OBJS_DIR)/model/qwen3_5/test_gdn.o $(OBJS_DIR)/model/qwen3_5/qwen3_5_utils.o
	rm -f $(OBJS_DIR)/test_runner.o $(OBJS_DIR)/test_kv_cache.o $(OBJS_DIR)/test_graph.o
	rm -rf rpc_data

distclean:
	make clean
	rm -rf $(APP_DIR)
