# GTX 1050 Ti = Pascal, compute capability 6.1
CUDA_HOME ?= /usr/local/cuda-12.9
# CUDA 12.9 accepts at most GCC 14; use g++-14 when available (Ubuntu 26.04 ships GCC 15)
HOST_CXX  ?= $(shell command -v g++-14 2>/dev/null || echo g++)
NVCC      := $(CUDA_HOME)/bin/nvcc -ccbin $(HOST_CXX)
ARCH      := -gencode arch=compute_61,code=sm_61
# -lineinfo: source lines in compute-sanitizer reports and nvprof source correlation
NVFLAGS   := -O3 -std=c++17 $(ARCH) -lineinfo -Wno-deprecated-gpu-targets -Xcompiler -Wall,-O3
DBGFLAGS  := -O0 -g -G -std=c++17 $(ARCH) -Wno-deprecated-gpu-targets

BIN := bin

.PHONY: all check lookup selftest stats debug memcheck clean

all: lookup

$(BIN):
	mkdir -p $(BIN)

# Environment check
$(BIN)/check_gpu: src/check_gpu.cu src/cuda_utils.cuh | $(BIN)
	$(NVCC) $(NVFLAGS) $< -o $@

check: $(BIN)/check_gpu
	./$(BIN)/check_gpu

# Main program
$(BIN)/ip_lookup: src/main.cu src/*.cuh | $(BIN)
	$(NVCC) $(NVFLAGS) src/main.cu -o $@

lookup: $(BIN)/ip_lookup

# Built-in correctness tests (hash vectors, hand-written tables). Needs no data files.
selftest: $(BIN)/ip_lookup
	./$(BIN)/ip_lookup --selftest

# Instrumented build: in-kernel software counters (see docs/MEASUREMENT.md).
# Never use this binary for timing.
$(BIN)/ip_lookup_stats: src/main.cu src/*.cuh | $(BIN)
	$(NVCC) $(NVFLAGS) -DIPBF_STATS src/main.cu -o $@

stats: $(BIN)/ip_lookup_stats

debug: src/main.cu src/*.cuh | $(BIN)
	$(NVCC) $(DBGFLAGS) src/main.cu -o $(BIN)/ip_lookup_dbg

# Detects out-of-bounds accesses / race conditions (works on Pascal under WSL)
memcheck: debug
	$(CUDA_HOME)/bin/compute-sanitizer --tool memcheck ./$(BIN)/ip_lookup_dbg $(ARGS)

clean:
	rm -rf $(BIN)
