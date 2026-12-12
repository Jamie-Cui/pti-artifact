CXX       ?= g++
NVCC      ?= nvcc
CUDA_ARCH ?= compute_86
BUILD_DIR ?= build

UNAME_S := $(shell uname -s)
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Werror -Iinclude -Isrc
ifeq ($(UNAME_S),Linux)
  CXXFLAGS += -march=native -fopenmp -pthread
else ifeq ($(UNAME_S),Darwin)
  CXXFLAGS += -mcpu=native -pthread
endif

HEADERS := $(wildcard include/gdn2pc/*.hpp) src/cuda/gpu_backend.h

.PHONY: all cpu gpu test verify-proofs ledger reconcile clean help

all: cpu

help:
	@echo "Targets:"
	@echo "  make cpu            Build CPU 2PC binary ($(BUILD_DIR)/gdn2pc_cpu)"
	@echo "  make gpu            Build CUDA-accelerated binary ($(BUILD_DIR)/gdn2pc_gpu)"
	@echo "  make test           Run full automated smoke & bit-exact verification suite"
	@echo "  make verify-proofs  Run algebraic/range/rounding diagnostic proof checker"
	@echo "  make ledger         Recompute 24-layer linked communication ledger"
	@echo "  make reconcile      Reconcile paper tables directly from results/"
	@echo "  make clean          Remove build outputs"

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

cpu: $(BUILD_DIR)/gdn2pc_cpu

$(BUILD_DIR)/gdn2pc_cpu: src/main.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@

gpu: $(BUILD_DIR)/gdn2pc_gpu

$(BUILD_DIR)/gpu_backend.o: src/cuda/gpu_backend.cu src/cuda/gpu_backend.h | $(BUILD_DIR)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -c src/cuda/gpu_backend.cu -o $@

$(BUILD_DIR)/gdn2pc_gpu: src/main.cpp $(BUILD_DIR)/gpu_backend.o $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DUSE_CUDA src/main.cpp $(BUILD_DIR)/gpu_backend.o 	  -L/usr/local/cuda/lib64 -L/usr/lib/x86_64-linux-gnu -lcudart -o $@

verify-proofs:
	python3 verification/verify_proofs.py

ledger:
	python3 ledger/full_model_ledger.py

reconcile:
	python3 verification/reconcile_tables.py

test: cpu
	bash tests/smoke_test.sh

clean:
	rm -rf $(BUILD_DIR)
