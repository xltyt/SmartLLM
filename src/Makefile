CURRENT_PATH := $(abspath $(lastword $(MAKEFILE_LIST)))
CURRENT_DIR := $(shell dirname $(CURRENT_PATH))
ARCH := $(shell uname -m)
CPU_COUNT := 16

all : prep

.PHONY: prep

# apt install lrzsz git vim git-lfs build-essential cmake perl autoconf libtool pip python-is-python3 gcc-aarch64-linux-gnu g++-aarch64-linux-gnu gfortran-aarch64-linux-gnu libssl-dev tcl
# pip install setuptools PyYAML typing_extensions --index-url https://mirrors.aliyun.com/pypi/simple/
# apt install clang-tidy

PLATFORM ?= $(if $(filter aarch64 arm64,$(ARCH)),arm,amd64)
MODE ?= auto

# Accept either the runtime tools or a development kit on a build host.
AVAILABLE := cpu
ifeq ($(PLATFORM),amd64)
  CUDA_HOME ?= $(or $(CUDA_PATH),/usr/local/cuda-12.2)
  ROCM_HOME ?= $(or $(ROCM_PATH),/opt/rocm)
  # SAIL also provides nvcc. Select the native PPU build before probing CUDA.
  ifneq ($(shell command -v ppu-smi || command -v hgcc)$(wildcard /usr/local/PPU_SDK/bin/hgcc),)
    AVAILABLE := sail
  else ifneq ($(shell command -v nvidia-smi || command -v nvcc)$(wildcard $(CUDA_HOME)/bin/nvcc $(CUDA_HOME)/include/cuda_runtime.h /usr/local/cuda/bin/nvcc),)
    AVAILABLE += gpu
  endif
  ifneq ($(shell command -v amd-smi || command -v hipcc)$(wildcard $(ROCM_HOME)/bin/hipcc $(ROCM_HOME)/include/hip/hip_runtime.h $(TORCH_ROOT)/lib/libtorch_hip.so $(TORCH_ROOT)/lib/libtorch_hip.a),)
    AVAILABLE += hip
  endif
else ifneq ($(filter aarch64 arm64,$(ARCH)),)
  CANN_HOME ?= $(or $(ASCEND_HOME_PATH),$(ASCEND_TOOLKIT_HOME),/usr/local/Ascend/ascend-toolkit/latest)
  ifneq ($(shell command -v npu-smi || command -v atc)$(wildcard $(CANN_HOME)/include/acl/acl.h $(CANN_HOME)/bin/atc),)
    AVAILABLE += npu
  endif
endif

ifeq ($(MODE),auto)
  BUILD_MODES := $(AVAILABLE)
else ifneq ($(filter sail ppu,$(MODE)),)
  BUILD_MODES := sail
else ifeq ($(MODE),hip)
  BUILD_MODES := hip
else
  BUILD_MODES := $(or $(filter $(MODE),$(AVAILABLE)),cpu)
endif

ifneq ($(filter sail ppu,$(BUILD_MODES)),)
  override CPU_COUNT := 4
else ifneq ($(filter hip,$(BUILD_MODES)),)
  override CPU_COUNT := 64
endif

prep:
	$(MAKE) -C 3rd_party PLATFORM=$(PLATFORM) MODE="$(BUILD_MODES)"
	$(MAKE) -C common PLATFORM=$(PLATFORM) -j$(CPU_COUNT)
	@set -e; for mode in $(BUILD_MODES); do \
	  $(MAKE) -C search PLATFORM=$(PLATFORM) MODE=$$mode -j$(CPU_COUNT); \
	done
	@echo "\033[32m=====> Build Done\033[0m"

clean:
	make clean -C common
	make clean -C search
	MODE=gpu make clean -C search
	MODE=sail make clean -C search
	PLATFORM=arm make clean -C common
	PLATFORM=arm make clean -C search
ifeq ($(ARCH), aarch64)
	MODE=npu PLATFORM=arm make clean -C search
endif

distclean:
	make clean
	make clean -C 3rd_party
	PLATFORM=arm make clean -C 3rd_party
