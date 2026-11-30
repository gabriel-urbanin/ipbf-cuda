// Environment check: GPU properties, a simple kernel, memory bandwidth for
// sequential access (SAXPY) and throughput of random 8-byte reads (gather).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "cuda_utils.cuh"

__global__ void saxpy(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

// Random-read benchmark: each thread does `reads` 8-byte loads at pseudo-random
// positions of a buffer, one after the other. This is the access pattern of
// the lookup kernels (hashed positions in large filters and in the table), so
// its rate is the ceiling that matters for them; SAXPY measures the ceiling
// for sequential streaming, which they never do.
//  - chained == 0: positions depend only on the thread number;
//  - chained == 1: each position also depends on the value just read, as in
//    the lookup, where the next read is decided by the previous one.
__global__ void gather(const uint64_t* __restrict__ buf, uint32_t words, int n, int reads, int chained,
                       uint64_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u + 12345u;
    uint64_t acc = 0;
    for (int r = 0; r < reads; ++r) {
        x ^= x >> 16; x *= 0x85ebca6bu; x ^= x >> 13; x *= 0xc2b2ae35u; x ^= x >> 16;   // scramble
        const uint64_t value = buf[(static_cast<uint64_t>(x) * words) >> 32];           // position in [0, words)
        acc += value;
        x += chained ? static_cast<uint32_t>(value) : 0x9E3779B9u;
    }
    out[i] = acc;
}

// Median kernel time of the gather benchmark over a buffer of `mib` MiB.
static double gather_ms(double mib, int n, int reads, int chained) {
    const uint32_t words = static_cast<uint32_t>(mib * 1048576.0 / sizeof(uint64_t));
    std::vector<uint64_t> host(words);
    uint64_t v = 0x9E3779B97F4A7C15ull;
    for (uint64_t& w : host) { v = v * 6364136223846793005ull + 1442695040888963407ull; w = v >> 16; }
    uint64_t *d_buf, *d_out;
    CUDA_CHECK(cudaMalloc(&d_buf, words * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(n) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemcpy(d_buf, host.data(), words * sizeof(uint64_t), cudaMemcpyHostToDevice));
    const int threads = 256, blocks = (n + threads - 1) / threads;
    std::vector<double> ms;
    GpuTimer t;
    for (int rep = 0; rep < 9; ++rep) {          // 2 warm-ups + 7 timed
        t.start();
        gather<<<blocks, threads>>>(d_buf, words, n, reads, chained, d_out);
        const float m = t.stop();
        CUDA_CHECK(cudaGetLastError());
        if (rep >= 2) ms.push_back(m);
    }
    cudaFree(d_buf);
    cudaFree(d_out);
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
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

    // Random 8-byte reads: the ceiling for the lookup kernels.
    printf("\nRandom 8-byte reads (4M threads x 8 reads each, median of 7 runs)\n");
    printf("  %-12s %22s %22s\n", "buffer", "independent positions", "chained positions");
    const int gn = 1 << 22, greads = 8;
    for (double mib : {0.5, 4.0, 32.0, 128.0, 256.0}) {
        double rate[2];
        for (int chained = 0; chained < 2; ++chained)
            rate[chained] = static_cast<double>(gn) * greads / (gather_ms(mib, gn, greads, chained) * 1e-3) / 1e9;
        printf("  %7.1f MiB  %8.2f G reads/s (%5.1f GB/s)  %8.2f G reads/s (%5.1f GB/s)\n", mib, rate[0],
               rate[0] * 32.0, rate[1], rate[1] * 32.0);
    }
    printf("  (GB/s counts one 32-byte memory sector per read)\n");

    printf("\nCUDA environment OK.\n");

    cudaFree(dx);
    cudaFree(dy);
    return 0;
}
