// Environment check: GPU properties, a simple kernel and memory bandwidth.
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
    if (count == 0) { fprintf(stderr, "No CUDA GPU found.\n"); return 1; }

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
    printf("Global memory          : %.2f GiB\n", p.totalGlobalMem / (1024.0 * 1024 * 1024));
    printf("Shared mem / block     : %zu KiB\n", p.sharedMemPerBlock / 1024);
    printf("L2 cache               : %d KiB\n", p.l2CacheSize / 1024);
    printf("Max threads / block    : %d\n", p.maxThreadsPerBlock);
    printf("Max threads / SM       : %d\n", p.maxThreadsPerMultiProcessor);
    printf("Peak bandwidth (theor.): %.1f GB/s\n", peakBW);
    printf("CUDA driver / runtime  : %d.%d / %d.%d\n", drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);

    if (p.major != 6 || p.minor != 1)
        printf("WARNING: expected CC 6.1; adjust ARCH in the Makefile.\n");

    // Functional test + effective bandwidth
    const int n = 1 << 24;  // 16M floats = 64 MiB per vector
    std::vector<float> hx(n, 1.0f), hy(n, 2.0f);
    float *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const int threads = 256, blocks = (n + threads - 1) / threads;
    saxpy<<<blocks, threads>>>(n, 3.0f, dx, dy);  // warm-up
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    GpuTimer t;
    t.start();
    saxpy<<<blocks, threads>>>(n, 3.0f, dx, dy);
    float ms = t.stop();
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i)
        if (hy[i] != 5.0f) { fprintf(stderr, "ERROR: wrong result at %d (%f)\n", i, hy[i]); return 1; }

    double gbs = 3.0 * n * sizeof(float) / (ms * 1e6);
    printf("SAXPY (16M)            : %.3f ms, effective bandwidth %.1f GB/s (%.0f%% of peak)\n", ms, gbs, 100.0 * gbs / peakBW);
    printf("\nCUDA environment OK.\n");

    cudaFree(dx);
    cudaFree(dy);
    return 0;
}
