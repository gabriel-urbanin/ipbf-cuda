# GTX 1050 Ti = Pascal, compute capability 6.1
CUDA_HOME ?= /usr/local/cuda-12.9
# CUDA 12.9 aceita no máximo GCC 14; usa g++-14 se existir (Ubuntu 26.04 vem com GCC 15)
HOST_CXX  ?= $(shell command -v g++-14 2>/dev/null || echo g++)
NVCC      := $(CUDA_HOME)/bin/nvcc -ccbin $(HOST_CXX)
ARCH      := -gencode arch=compute_61,code=sm_61
# -lineinfo permite correlacionar métricas com linhas de código no profiler
NVFLAGS   := -O3 -std=c++17 $(ARCH) -lineinfo -Wno-deprecated-gpu-targets -Xcompiler -Wall,-O3
DBGFLAGS  := -O0 -g -G -std=c++17 $(ARCH) -Wno-deprecated-gpu-targets

BIN := bin

.PHONY: all check lookup debug memcheck clean

all: lookup

$(BIN):
	mkdir -p $(BIN)

# Verificação do ambiente
$(BIN)/check_gpu: src/check_gpu.cu | $(BIN)
	$(NVCC) $(NVFLAGS) $< -o $@

check: $(BIN)/check_gpu
	./$(BIN)/check_gpu

# Programa principal do TP
$(BIN)/ip_lookup: src/main.cu src/*.cuh | $(BIN)
	$(NVCC) $(NVFLAGS) src/main.cu -o $@

lookup: $(BIN)/ip_lookup

debug: src/main.cu src/*.cuh | $(BIN)
	$(NVCC) $(DBGFLAGS) src/main.cu -o $(BIN)/ip_lookup_dbg

# Detecta acessos fora dos limites / condições de corrida (funciona em Pascal no WSL)
memcheck: debug
	$(CUDA_HOME)/bin/compute-sanitizer --tool memcheck ./$(BIN)/ip_lookup_dbg $(ARGS)

clean:
	rm -rf $(BIN)
