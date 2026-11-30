#pragma once
// GPU path (v1, naive): the filters and the table live in global memory, one
// thread looks up one query, and the kernel calls the same ipbf_lookup as the
// serial version. Nothing here is tuned; later versions start from this.
//
// Release build: lookup_kernel, the timed kernel.
// Instrumented build (-DIPBF_STATS): lookup_kernel_stats, the same lookup with
// the software counters of docs/MEASUREMENT.md section 5. Never timed.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "cuda_utils.cuh"
#include "ipbf.cuh"
#include "ipbf_build.cuh"

#ifndef IPBF_STATS

// One thread per query. `view` is passed by value; its pointers are device
// pointers. Threads past the end of the batch (last block) do nothing.
__global__ void lookup_kernel(const uint32_t* __restrict__ ips, int n,
                              uint32_t* __restrict__ out, IpbfView view) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = ipbf_lookup(view, ips[i]);
}

// Theoretical occupancy of lookup_kernel for a block size: how many blocks fit
// on one multiprocessor at once, and which fraction of its thread slots that fills.
struct Occupancy {
    int blocks_per_sm = 0;
    int max_threads_per_sm = 0;
    double fraction = 0.0;
};

inline Occupancy kernel_occupancy(int threads_per_block) {
    Occupancy o;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o.blocks_per_sm, lookup_kernel, threads_per_block, 0));
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    o.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    o.fraction = static_cast<double>(o.blocks_per_sm) * threads_per_block / o.max_threads_per_sm;
    return o;
}

#else  // IPBF_STATS

constexpr int IPBF_STATS_WORDS = static_cast<int>(sizeof(LookupStats) / sizeof(uint64_t));

// Same lookup, with counters. All threads of a block count into one
// LookupStats in shared memory (atomically, see ipbf_stat_add); when the block
// is done, each counter is added once to the global totals. Threads past the
// end of the batch skip the lookup but must still reach both barriers.
__global__ void lookup_kernel_stats(const uint32_t* __restrict__ ips, int n, uint32_t* __restrict__ out,
                                    IpbfView view, uint64_t* totals) {
    __shared__ LookupStats block_stats;
    uint64_t* words = reinterpret_cast<uint64_t*>(&block_stats);
    for (int w = threadIdx.x; w < IPBF_STATS_WORDS; w += blockDim.x) words[w] = 0;
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ipbf_lookup(view, ips[i], &block_stats);
    __syncthreads();

    for (int w = threadIdx.x; w < IPBF_STATS_WORDS; w += blockDim.x)
        if (words[w] != 0) ipbf_stat_add(&totals[w], words[w]);
}

#endif  // IPBF_STATS

// Copy of a built index in device memory. Uploaded once; read-only afterwards.
struct DeviceIndex {
    uint64_t*  d_words = nullptr;
    TableSlot* d_table = nullptr;
    IpbfView   view;     // same dims, capacity and seeds as the host view, device pointers

    explicit DeviceIndex(const IpbfIndex& index) : view(index.view()) {
        const size_t words_bytes = index.filter_bytes();
        const size_t table_bytes = index.table_bytes();
        CUDA_CHECK(cudaMalloc(&d_words, words_bytes));
        CUDA_CHECK(cudaMalloc(&d_table, table_bytes));
        CUDA_CHECK(cudaMemcpy(d_words, index.words.data(), words_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_table, index.table.data(), table_bytes, cudaMemcpyHostToDevice));
        view.words = d_words;
        view.table = d_table;
    }
    ~DeviceIndex() {
        cudaFree(d_words);
        cudaFree(d_table);
    }
    DeviceIndex(const DeviceIndex&) = delete;
    DeviceIndex& operator=(const DeviceIndex&) = delete;
};

// Times of one batch, in milliseconds (cudaEvent).
struct GpuTimes {
    float h2d = 0, kernel = 0, d2h = 0, total = 0;
};

// Device buffers for one batch of queries and its results, reused across runs.
struct GpuRun {
    uint32_t* d_ips = nullptr;
    uint32_t* d_out = nullptr;
    int n;
    int threads_per_block;

    GpuRun(size_t batch, int threads) : n(static_cast<int>(batch)), threads_per_block(threads) {
        CUDA_CHECK(cudaMalloc(&d_ips, batch * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, batch * sizeof(uint32_t)));
    }
    ~GpuRun() {
        cudaFree(d_ips);
        cudaFree(d_out);
    }
    GpuRun(const GpuRun&) = delete;
    GpuRun& operator=(const GpuRun&) = delete;

#ifndef IPBF_STATS
    // H2D copy of the queries, kernel, D2H copy of the results. Each phase is
    // timed on its own, and `total` covers the three together.
    GpuTimes run(const DeviceIndex& index, const uint32_t* ips, uint32_t* out) {
        const size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
        const int blocks = (n + threads_per_block - 1) / threads_per_block;
        GpuTimes t;
        GpuTimer whole, phase;

        whole.start();
        phase.start();
        CUDA_CHECK(cudaMemcpy(d_ips, ips, bytes, cudaMemcpyHostToDevice));
        t.h2d = phase.stop();

        phase.start();
        lookup_kernel<<<blocks, threads_per_block>>>(d_ips, n, d_out, index.view);
        CUDA_CHECK(cudaGetLastError());
        t.kernel = phase.stop();
        CUDA_CHECK(cudaGetLastError());

        phase.start();
        CUDA_CHECK(cudaMemcpy(out, d_out, bytes, cudaMemcpyDeviceToHost));
        t.d2h = phase.stop();
        t.total = whole.stop();
        return t;
    }
#else
    // Instrumented run: same batch through lookup_kernel_stats. Returns the
    // counters summed over all blocks. Not timed.
    LookupStats run_stats(const DeviceIndex& index, const uint32_t* ips, uint32_t* out) {
        const size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
        const int blocks = (n + threads_per_block - 1) / threads_per_block;
        uint64_t* d_totals = nullptr;
        CUDA_CHECK(cudaMalloc(&d_totals, sizeof(LookupStats)));
        CUDA_CHECK(cudaMemset(d_totals, 0, sizeof(LookupStats)));
        CUDA_CHECK(cudaMemcpy(d_ips, ips, bytes, cudaMemcpyHostToDevice));
        lookup_kernel_stats<<<blocks, threads_per_block>>>(d_ips, n, d_out, index.view, d_totals);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(out, d_out, bytes, cudaMemcpyDeviceToHost));
        LookupStats totals;
        CUDA_CHECK(cudaMemcpy(&totals, d_totals, sizeof(LookupStats), cudaMemcpyDeviceToHost));
        cudaFree(d_totals);
        return totals;
    }
#endif
};
