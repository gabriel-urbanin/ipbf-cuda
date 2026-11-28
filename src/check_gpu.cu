// Verificação do ambiente: propriedades da GPU, kernel simples e banda de memória.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "cuda_utils.cuh"

__global__ void saxpy(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { fprintf(stderr, "Nenhuma GPU CUDA encontrada.\n"); return 1; }

    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);

    int memClockKHz = 0, busWidth = 0;
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&busWidth, cudaDevAttrGlobalMemoryBusWidth, 0);
    double peakBW = 2.0 * memClockKHz * 1e3 * (busWidth / 8) / 1e9;

    printf("=== GPU 0: %s ===\n", p.name);
    printf("Compute capability     : %d.%d\n", p.major, p.minor);
    printf("SMs                    : %d\n", p.multiProcessorCount);
    printf("Memória global         : %.2f GiB\n", p.totalGlobalMem / (1024.0 * 1024 * 1024));
    printf("Shared mem / bloco     : %zu KiB\n", p.sharedMemPerBlock / 1024);
    printf("L2 cache               : %d KiB\n", p.l2CacheSize / 1024);
    printf("Max threads / bloco    : %d\n", p.maxThreadsPerBlock);
    printf("Max threads / SM       : %d\n", p.maxThreadsPerMultiProcessor);
    printf("Banda teórica (pico)   : %.1f GB/s\n", peakBW);
    printf("Driver CUDA / Runtime  : %d.%d / %d.%d\n", drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);

    if (p.major != 6 || p.minor != 1)
        printf("AVISO: esperado CC 6.1; ajuste ARCH no Makefile.\n");

    // Teste funcional + banda efetiva
    const int n = 1 << 24;  // 16M floats = 64 MiB por vetor
    std::vector<float> hx(n, 1.0f), hy(n, 2.0f);
    float *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const int threads = 256, blocks = (n + threads - 1) / threads;
    saxpy<<<blocks, threads>>>(n, 3.0f, dx, dy);  // aquecimento
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    GpuTimer t;
    t.start();
    saxpy<<<blocks, threads>>>(n, 3.0f, dx, dy);
    float ms = t.stop();
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        if (hy[i] != 5.0f) { fprintf(stderr, "ERRO: resultado incorreto em %d (%f)\n", i, hy[i]); return 1; }

    double gbs = 3.0 * n * sizeof(float) / (ms * 1e6);
    printf("SAXPY (16M)            : %.3f ms, banda efetiva %.1f GB/s (%.0f%% do pico)\n", ms, gbs, 100.0 * gbs / peakBW);
    printf("\nAmbiente CUDA OK.\n");

    cudaFree(dx);
    cudaFree(dy);
    return 0;
}
