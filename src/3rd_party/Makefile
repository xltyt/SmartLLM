CURRENT_PATH := $(abspath $(lastword $(MAKEFILE_LIST)))
CURRENT_DIR := $(shell dirname $(CURRENT_PATH))
ARCH := $(shell uname -m)

THIRD_DIR := $(CURRENT_DIR)/../../local

all : prep

.PHONY: prep

PLATFORM ?= $(if $(filter aarch64 arm64,$(ARCH)),arm,amd64)
MODE ?= cpu

prep:
	@mkdir -p ../../$(PLATFORM)/bin
	@mkdir -p ../../$(PLATFORM)/lib
	@if [ ! -d ../../$(PLATFORM)/local/include/openssl ]; then            cd openssl && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -f ../../$(PLATFORM)/local/bin/cmake ]; then                  cd cmake && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/rapidjson ]; then          cd rapidjson && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -f ../../$(PLATFORM)/local/include/zlib.h ]; then             cd zlib && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/unicode ]; then            cd icu && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/curl ]; then               cd curl && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -f ../../$(PLATFORM)/local/include/pcre2.h ]; then            cd pcre && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/boost ]; then              cd boost && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/gtest ]; then              cd gtest && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/glog ]; then               cd glog && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/google/protobuf ]; then    cd protobuf && PLATFORM=$(PLATFORM) sh build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/brpc ]; then               cd brpc && PLATFORM=$(PLATFORM) bash build.sh; fi
ifneq ($(filter cpu gpu npu,$(MODE)),)
ifeq ($(PLATFORM),amd64)
	@if [ ! -d ../../$(PLATFORM)/local/intel ]; then                      cd blas && PLATFORM=$(PLATFORM) bash build.sh; fi
else
	@if [ ! -d ../../$(PLATFORM)/local/include/openblas ]; then           cd blas && PLATFORM=$(PLATFORM) bash build.sh; fi
endif
ifneq ($(filter gpu,$(MODE)),)
	@if [ ! -d ../../$(PLATFORM)/local/torch/cpu/include ] || [ ! -d ../../$(PLATFORM)/local/torch/gpu/12.2/include ]; then cd torch && MODE=gpu PLATFORM=$(PLATFORM) bash build.sh; fi
else
	@if [ ! -d ../../$(PLATFORM)/local/torch/cpu/include ]; then          cd torch && MODE=cpu PLATFORM=$(PLATFORM) bash build.sh; fi
endif
endif
ifneq ($(filter sail ppu,$(MODE)),)
	@if [ ! -s ../../$(PLATFORM)/local/torch/sail/lib/libtorch_cuda.a ] || \
	    [ ! -s ../../$(PLATFORM)/local/torch/sail/lib/libdnnl.a ] || \
	    ! grep -qs '^#define AT_MKLDNN_ENABLED() 1' ../../$(PLATFORM)/local/torch/sail/include/ATen/Config.h; then \
	  cd torch/sail && PLATFORM=$(PLATFORM) bash build.sh; \
	fi
	@if [ ! -f ../../$(PLATFORM)/local/deepgemm/sail/include/deep_gemm/impls/bf16_gemm_cute_free.cuh ]; then cd deepgemm/sail && PLATFORM=$(PLATFORM) bash build.sh; fi
	@if [ ! -f ../../$(PLATFORM)/local/flash-attention/sail/lib/libfa3_sail.a ]; then cd flash-attention/sail && PLATFORM=$(PLATFORM) bash build.sh; fi
	@if [ ! -f ../../$(PLATFORM)/local/pla/sail/lib/libpla_sail.a ]; then cd pla && PLATFORM=$(PLATFORM) bash build.sh; fi
endif
ifneq ($(filter hip,$(MODE)),)
ifndef TORCH_ROOT
	@if [ ! -s ../../$(PLATFORM)/local/torch/hip/2.16/lib/libtorch_hip.a ]; then cd torch/hip && PLATFORM=$(PLATFORM) bash build.sh; fi
endif
ifndef FA_LIB
ifneq ($(if $(TORCH_ROOT),$(wildcard $(TORCH_ROOT)/lib/libtorch_hip.a),local),)
	@if [ ! -s ../../$(PLATFORM)/local/flash-attention/hip/2.16/lib/libfa2_hip.a ]; then cd flash-attention/hip && PLATFORM=$(PLATFORM) bash build.sh; fi
endif
endif
endif
ifneq ($(filter npu,$(MODE)),)
	@if [ ! -d ../../$(PLATFORM)/local/torch_npu/include ]; then          cd torch_npu && PLATFORM=$(PLATFORM) bash build.sh; fi
endif
	@if [ ! -d ../../$(PLATFORM)/local/include/eigen3 ]; then             cd eigen && PLATFORM=$(PLATFORM) bash build.sh; fi
	@if [ ! -f ../../$(PLATFORM)/local/include/safetensors.hh ]; then     cd safetensors-cpp && PLATFORM=$(PLATFORM) bash build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/absl/ ]; then              cd abseil && PLATFORM=$(PLATFORM) bash build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/nlohmann/ ]; then          cd nlohmann && PLATFORM=$(PLATFORM) bash build.sh; fi
	@if [ ! -d ../../$(PLATFORM)/local/include/minja/ ]; then             cd minja && PLATFORM=$(PLATFORM) bash build.sh; fi
	@rm -rf ../../build

clean:
	rm -rf ../../$(PLATFORM)/local
