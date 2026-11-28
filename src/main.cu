// Entry point: IP lookup with ipBF (3D Bloom Filter) in CUDA.
// Skeleton: loads prefixes and query IPs, allocates GPU memory and
// times the kernel. The filter structure and the kernel are still TODO.
//
// Usage: ./bin/ip_lookup data/processed/prefixes.txt data/processed/queries.bin
#include <cstdio>
#include <cstdint>
#include <vector>
#include "cuda_utils.cuh"
#include "io.cuh"

// TODO: define the ipBF layout (see docs/ipBF.md)
// TODO: build the filters and the resolution hash table from the prefixes

__global__ void lookup_kernel(const uint32_t* __restrict__ ips, int n,
                              uint32_t* __restrict__ out /*, filters... */) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // TODO: query the filters and write the result (next hop or NO_ROUTE)
    out[i] = NO_ROUTE;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <prefixes.txt> <queries.bin>\n", argv[0]);
        return 1;
    }
    std::vector<Prefix> prefixes = load_prefixes(argv[1]);
    std::vector<uint32_t> queries = load_queries(argv[2]);
    printf("Prefixes: %zu | Queries: %zu\n", prefixes.size(), queries.size());

    const int n = static_cast<int>(queries.size());
    uint32_t* d_ips;
    uint32_t* d_out;
    CUDA_CHECK(cudaMalloc(&d_ips, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_ips, queries.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    const int threads = 256, blocks = (n + threads - 1) / threads;
    lookup_kernel<<<blocks, threads>>>(d_ips, n, d_out);  // warm-up
    CUDA_CHECK(cudaGetLastError());

    GpuTimer t;
    t.start();
    lookup_kernel<<<blocks, threads>>>(d_ips, n, d_out);
    float ms = t.stop();
    CUDA_CHECK(cudaGetLastError());

    printf("Kernel: %.3f ms | Throughput: %.2f Mlookups/s\n", ms, n / (ms * 1e3));

    cudaFree(d_ips);
    cudaFree(d_out);
    return 0;
}
