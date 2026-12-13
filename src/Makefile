CURRENT_PATH := $(abspath $(lastword $(MAKEFILE_LIST)))
CURRENT_DIR := $(shell dirname $(CURRENT_PATH))
ARCH := $(shell uname -m)
CPU_COUNT := 16

all : prep

.PHONY: prep

# apt install lrzsz git vim git-lfs build-essential cmake perl autoconf libtool pip python-is-python3 gcc-aarch64-linux-gnu g++-aarch64-linux-gnu gfortran-aarch64-linux-gnu libssl-dev tcl
# pip install setuptools PyYAML typing_extensions --index-url https://mirrors.aliyun.com/pypi/simple/
# apt install clang-tidy

prep:
ifeq ($(MODE),hip)
	$(MAKE) -C 3rd_party MODE=hip
	$(MAKE) -C common -j$(CPU_COUNT)
	$(MAKE) -C search MODE=hip -j$(CPU_COUNT)
else
ifeq ($(ARCH), x86_64)
	@echo "\033[32m=====> Build amd64...\033[0m"
	make -C 3rd_party
	make -C common -j$(CPU_COUNT)
	make -C search -j$(CPU_COUNT)
	MODE=gpu make -j16 -C search -j$(CPU_COUNT)
endif
	@echo "\033[32m=====> Build arm...\033[0m"
	PLATFORM=arm make -C 3rd_party
	PLATFORM=arm make -C common -j$(CPU_COUNT)
	PLATFORM=arm make -C search -j$(CPU_COUNT)
ifeq ($(ARCH), aarch64)
	MODE=npu PLATFORM=arm make -j16 -C search -j$(CPU_COUNT)
endif
	@echo "\033[32m=====> Build Done\033[0m"
endif

clean:
	make clean -C common
	make clean -C search
	MODE=gpu make clean -C search
	PLATFORM=arm make clean -C common
	PLATFORM=arm make clean -C search
ifeq ($(ARCH), aarch64)
	MODE=npu PLATFORM=arm make clean -C search
endif

distclean:
	make clean
	make clean -C 3rd_party
	PLATFORM=arm make clean -C 3rd_party
