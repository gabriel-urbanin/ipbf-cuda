#pragma once
// GPU path. One thread looks up one query and calls the same ipbf_lookup as
// the serial version; the kernel versions differ only in the optimizations
// switched on (feature flags of ipbf.cuh) and in where the small data lives.
//
//   v1          naive: everything in global memory
//   v2          + read-only loads (__ldg)
//   v3a         + parameters, F4 and R4 in constant memory
//   v3a-shared  + parameters in constant memory, F4 and R4 copied to shared memory (E8 alternative)
//   v3b         + remainders by multiplication
//   v3c         + compaction of the surviving queries inside each block (lookup_kernel_compact)
//   v4          v3b at the block size chosen by the E5 sweep (256: block size made no difference)
//   v5a         v4 + pinned host buffers
//   v5b         v5a + the batch split into chunks and pipelined over several streams
//   v1-table    ablation baseline, not an ipBF version (decision D11): v1 without the
//               filter tests, every round probes the hash table directly
//
// v3c is kept for measurement but is not part of the later versions: it was slower.
//
// Every version tests the same filters in the same order (decision D9).
// The instrumented build (-DIPBF_STATS) compiles the same kernels with the
// software counters of docs/MEASUREMENT.md section 5; it is never timed.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "cuda_utils.cuh"
#include "ipbf.cuh"
#include "ipbf_build.cuh"

// ---------------------------------------------------------------------------
// Device-side data
// ---------------------------------------------------------------------------

// Where the lookup parameters and the two tiny filters (F4, R4) live.
enum { PLACE_ARGS = 0, PLACE_CONST = 1, PLACE_SHARED = 2 };

constexpr int IPBF_SMALL_CAPACITY = 2048;        // 64-bit words reserved in constant memory (16 KiB)
constexpr uint32_t IPBF_NO_SMALL = 0xFFFFFFFFu;  // small_base[0] when F4 + R4 do not fit

__constant__ IpbfView c_view;                    // parameters with device pointers
__constant__ uint64_t c_small[IPBF_SMALL_CAPACITY];   // F4 words, then R4 words

// The view a kernel works with, according to the placement.
//  - PLACE_ARGS:   the by-value kernel argument, nothing in fast memory;
//  - PLACE_CONST:  parameters and F4/R4 from constant memory;
//  - PLACE_SHARED: parameters from constant memory, F4/R4 from `shared_small`,
//    which the caller has filled (see IPBF_KERNEL_SMALL_TO_SHARED).
template <int PLACE>
__device__ inline IpbfView kernel_view(const IpbfView& arg, const uint64_t* shared_small) {
    if (PLACE == PLACE_ARGS) return arg;
    IpbfView v = c_view;
    const bool fits = v.small_base[0] != IPBF_NO_SMALL;
    v.small = !fits ? nullptr : (PLACE == PLACE_CONST ? c_small : shared_small);
    return v;
}

// Counter plumbing of the instrumented build: one LookupStats per block in
// shared memory, zeroed at the start and added to the global totals at the end.
// Threads past the end of the batch must still reach both barriers.
#ifdef IPBF_STATS
constexpr int IPBF_STATS_WORDS = static_cast<int>(sizeof(LookupStats) / sizeof(uint64_t));
#define IPBF_KERNEL_STATS_PARAM , uint64_t* totals
#define IPBF_KERNEL_STATS_ARG   , totals
#define IPBF_KERNEL_STATS_BEGIN                                                                   \
    __shared__ LookupStats block_stats;                                                           \
    LookupStats* st = &block_stats;                                                               \
    for (int w_ = threadIdx.x; w_ < IPBF_STATS_WORDS; w_ += blockDim.x)                           \
        reinterpret_cast<uint64_t*>(st)[w_] = 0;                                                  \
    __syncthreads();
#define IPBF_KERNEL_STATS_END                                                                     \
    __syncthreads();                                                                              \
    for (int w_ = threadIdx.x; w_ < IPBF_STATS_WORDS; w_ += blockDim.x)                           \
        if (reinterpret_cast<uint64_t*>(st)[w_] != 0)                                             \
            ipbf_stat_add(&totals[w_], reinterpret_cast<uint64_t*>(st)[w_]);
#else
#define IPBF_KERNEL_STATS_PARAM
#define IPBF_KERNEL_STATS_ARG
#define IPBF_KERNEL_STATS_BEGIN
#define IPBF_KERNEL_STATS_END
#endif

// ---------------------------------------------------------------------------
// Kernel: one thread per query
// ---------------------------------------------------------------------------

// `arg` is passed by value; its pointers are device pointers. Threads past the
// end of the batch (last block) do no lookup.
template <unsigned FEAT, int PLACE>
__global__ void lookup_kernel(const uint32_t* __restrict__ ips, int n, uint32_t* __restrict__ out,
                              IpbfView arg IPBF_KERNEL_STATS_PARAM) {
    extern __shared__ uint64_t dyn_shared[];   // sized at launch; used by PLACE_SHARED only
    if (PLACE == PLACE_SHARED && c_view.small_base[0] != IPBF_NO_SMALL) {
        // Each block copies F4 and R4 from global memory into its shared memory.
        const uint32_t f4 = c_view.small_base[1];   // number of F4 words
        const uint32_t total = f4 + c_view.dims[7].x * c_view.dims[7].y * c_view.dims[7].z;
        for (uint32_t w = threadIdx.x; w < total; w += blockDim.x)
            dyn_shared[w] = w < f4 ? c_view.words[c_view.dims[3].offset + w]
                                   : c_view.words[c_view.dims[7].offset + (w - f4)];
        __syncthreads();
    }
    const IpbfView v = kernel_view<PLACE>(arg, dyn_shared);
    IPBF_KERNEL_STATS_BEGIN

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ipbf_lookup<FEAT>(v, ips[i] IPBF_STATS_ARG);

    IPBF_KERNEL_STATS_END
}

// ---------------------------------------------------------------------------
// Kernel with block-level compaction (v3c)
// ---------------------------------------------------------------------------

// In lookup_kernel a warp executes a filter test even when only one or two of
// its 32 threads still need it: most queries are rejected by F1, and queries
// finish in different rounds. Here the threads of a block cooperate instead.
// Each round has two phases, and before each one the queries that are still
// in play are packed into a list in shared memory, so the first threads of
// the block take one query each and the remaining warps do nothing:
//
//   phase A   F1 for every query still unresolved;
//   phase B   F2..F4, R1..R4 and the table probe for the queries that passed F1.
//
// A query that is rejected, or passes the filters but is not in the table,
// goes to the list of the next round. Every query still goes through F1..F4,
// R1..R4 and the table in that order with early exit, exactly as in
// ipbf_lookup (decision D9); only the thread that runs it changes. The
// instrumented build checks this: its counters must equal the serial ones.
//
// Shared memory: three lists of blockDim.x query numbers (16 bits each).
template <unsigned FEAT, int PLACE>
__global__ void lookup_kernel_compact(const uint32_t* __restrict__ ips, int n, uint32_t* __restrict__ out,
                                      IpbfView arg IPBF_KERNEL_STATS_PARAM) {
    extern __shared__ uint16_t lists[];
    __shared__ uint32_t count[3];      // [0] unresolved at the start of the round, [1] passed F1, [2] next round
    const IpbfView v = kernel_view<PLACE>(arg, nullptr);
    IPBF_KERNEL_STATS_BEGIN

    const uint32_t tid = threadIdx.x;
    const int base = blockIdx.x * blockDim.x;
    const uint32_t valid = static_cast<uint32_t>(n - base) < blockDim.x ? static_cast<uint32_t>(n - base) : blockDim.x;
    uint16_t* live = lists;                       // unresolved queries of this round (unused in round 0)
    uint16_t* pass = lists + blockDim.x;          // queries that passed F1 in this round
    uint16_t* next = lists + 2 * blockDim.x;      // unresolved queries for the next round

    if (tid == 0) { count[0] = valid; count[1] = 0; count[2] = 0; }
    __syncthreads();

    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        const uint32_t len = ipbf_round_len(r);

        // Phase A: F1. In round 0 thread t simply takes query t.
        if (tid < count[0]) {
            const uint32_t q = r == 0 ? tid : live[tid];
            const uint32_t addr = ipbf_round_addr(ips[base + q], r);
            IPBF_COUNT(rounds_run[r]);
            IPBF_COUNT(filters_tested[r][0]);
            IPBF_LANES(r, 0);
            if (ipbf_filter_pass<FEAT>(v, addr, len, 0)) {
                pass[atomicAdd(&count[1], 1u)] = static_cast<uint16_t>(q);
            } else {
                IPBF_COUNT(exit_level[r][0]);
                next[atomicAdd(&count[2], 1u)] = static_cast<uint16_t>(q);
            }
        }
        __syncthreads();

        // Phase B: the rest of the chains and the table, for the F1 survivors.
        if (tid < count[1]) {
            const uint32_t q = pass[tid];
            const uint32_t addr = ipbf_round_addr(ips[base + q], r);
            int f = 1;
            for (; f < IPBF_NUM_FILTERS; ++f) {
                IPBF_COUNT(filters_tested[r][f]);
                IPBF_LANES(r, f);
                if (!ipbf_filter_pass<FEAT>(v, addr, len, f)) break;
            }
            IPBF_COUNT(exit_level[r][f]);
            bool resolved = false;
            if (f == IPBF_NUM_FILTERS) {
                IPBF_COUNT(filter_passes);
                IPBF_COUNT(table_lookups[r]);
                IPBF_LANES(r, IPBF_NUM_FILTERS);
                uint32_t next_hop;
                if (table_find<FEAT>(v, addr, len, &next_hop IPBF_STATS_ARG)) {
                    IPBF_COUNT(table_hits);
                    IPBF_COUNT(rounds[r]);
                    out[base + q] = next_hop;
                    resolved = true;
                }
            }
            if (!resolved) next[atomicAdd(&count[2], 1u)] = static_cast<uint16_t>(q);
        }
        __syncthreads();

        // The next-round list becomes the live list. Every thread swaps its own
        // pointers the same way; thread 0 moves the counters.
        if (tid == 0) { count[0] = count[2]; count[1] = 0; count[2] = 0; }
        uint16_t* swap = live; live = next; next = swap;
        __syncthreads();
    }

    // Whatever is still unresolved after the /8 round has no route.
    if (tid < count[0]) {
        IPBF_COUNT(rounds[IPBF_NUM_ROUNDS]);
        out[base + live[tid]] = NO_ROUTE;
    }

    IPBF_KERNEL_STATS_END
}

// ---------------------------------------------------------------------------
// Versions
// ---------------------------------------------------------------------------

enum GpuKernel { K_V1, K_V2, K_V3A, K_V3A_SHARED, K_V3B, K_V3C, K_V1_TABLE };

struct GpuVersion {
    const char* label;      // --gpu value and CSV version
    GpuKernel   kernel;
    int         threads;    // default threads per block
    bool        pinned;     // host buffers allocated with cudaHostAlloc
    bool        pipeline;   // chunks over several streams with asynchronous copies
    bool        table_only; // ablation baseline: no filter tests (IPBF_NOFILTER)
    const char* summary;
};

inline const GpuVersion* gpu_versions(int* count) {
    static const GpuVersion versions[] = {
        {"v1", K_V1, 256, false, false, false, "naive: everything in global memory"},
        {"v2", K_V2, 256, false, false, false, "v1 + read-only loads (__ldg)"},
        {"v3a", K_V3A, 256, false, false, false, "v2 + parameters, F4 and R4 in constant memory"},
        {"v3a-shared", K_V3A_SHARED, 256, false, false, false, "v2 + parameters in constant memory, F4 and R4 in shared memory"},
        {"v3b", K_V3B, 256, false, false, false, "v3a + remainders by multiplication"},
        {"v3c", K_V3C, 256, false, false, false, "v3b + compaction of surviving queries inside each block (slower; not kept)"},
        {"v4", K_V3B, 256, false, false, false, "v3b at the chosen block size (256, as before: block size made no difference)"},
        {"v5a", K_V3B, 256, true, false, false, "v4 + pinned host buffers"},
        {"v5b", K_V3B, 256, true, true, false, "v5a + chunks pipelined over several streams"},
        {"v1-table", K_V1_TABLE, 256, false, false, true, "ablation baseline: v1 without the filters, table probed in every round"},
    };
    *count = static_cast<int>(sizeof versions / sizeof versions[0]);
    return versions;
}

inline const GpuVersion* find_gpu_version(const std::string& label) {
    int count = 0;
    const GpuVersion* v = gpu_versions(&count);
    for (int i = 0; i < count; ++i)
        if (label == v[i].label) return &v[i];
    return nullptr;
}

// Copy of a built index in device memory. Uploaded once; read-only afterwards.
struct DeviceIndex {
    uint64_t*  d_words = nullptr;
    TableSlot* d_table = nullptr;
    IpbfView   view;              // same dims, capacity and seeds as the host view, device pointers
    size_t     small_bytes = 0;   // size of F4 + R4, or 0 when they do not fit in fast memory

    explicit DeviceIndex(const IpbfIndex& index) : view(index.view()) {
        const size_t words_bytes = index.filter_bytes();
        const size_t table_bytes = index.table_bytes();
        CUDA_CHECK(cudaMalloc(&d_words, words_bytes));
        CUDA_CHECK(cudaMalloc(&d_table, table_bytes));
        CUDA_CHECK(cudaMemcpy(d_words, index.words.data(), words_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_table, index.table.data(), table_bytes, cudaMemcpyHostToDevice));
        view.words = d_words;
        view.table = d_table;

        // F4 then R4 for the fast-memory placements, and the parameters themselves.
        const size_t f4 = index.info[3].words, r4 = index.info[7].words;
        if (f4 + r4 <= static_cast<size_t>(IPBF_SMALL_CAPACITY)) {
            view.small_base[0] = 0;
            view.small_base[1] = static_cast<uint32_t>(f4);
            small_bytes = (f4 + r4) * sizeof(uint64_t);
            CUDA_CHECK(cudaMemcpyToSymbol(c_small, index.words.data() + index.dims[3].offset, f4 * sizeof(uint64_t), 0));
            CUDA_CHECK(cudaMemcpyToSymbol(c_small, index.words.data() + index.dims[7].offset, r4 * sizeof(uint64_t),
                                          f4 * sizeof(uint64_t)));
        } else {
            view.small_base[0] = view.small_base[1] = IPBF_NO_SMALL;
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_view, &view, sizeof view));
    }
    ~DeviceIndex() {
        cudaFree(d_words);
        cudaFree(d_table);
    }
    DeviceIndex(const DeviceIndex&) = delete;
    DeviceIndex& operator=(const DeviceIndex&) = delete;
};

// Launches (or, with `occupancy` set, only queries the occupancy of) the
// kernel of a version. Template arguments must be constants, hence the switch.
inline void gpu_kernel_dispatch(GpuKernel kernel, const DeviceIndex& index, int threads, int* occupancy,
                                cudaStream_t stream, const uint32_t* d_ips, int n,
                                uint32_t* d_out IPBF_KERNEL_STATS_PARAM) {
    const int blocks = (n + threads - 1) / threads;
#define IPBF_DISPATCH(FEAT, PLACE, SHARED_BYTES)                                                                   \
    if (occupancy) {                                                                                               \
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(occupancy, lookup_kernel<FEAT, PLACE>, threads,   \
                                                                 static_cast<size_t>(SHARED_BYTES)));              \
    } else {                                                                                                       \
        lookup_kernel<FEAT, PLACE><<<blocks, threads, static_cast<size_t>(SHARED_BYTES), stream>>>(                \
            d_ips, n, d_out, index.view IPBF_KERNEL_STATS_ARG);                                                    \
    }
    switch (kernel) {
        case K_V1:         IPBF_DISPATCH(IPBF_BASE, PLACE_ARGS, 0) break;
        case K_V2:         IPBF_DISPATCH(IPBF_LDG, PLACE_ARGS, 0) break;
        case K_V1_TABLE:   IPBF_DISPATCH(IPBF_NOFILTER, PLACE_ARGS, 0) break;
        case K_V3A:        IPBF_DISPATCH(IPBF_LDG | IPBF_SMALL, PLACE_CONST, 0) break;
        case K_V3A_SHARED: IPBF_DISPATCH(IPBF_LDG | IPBF_SMALL, PLACE_SHARED, index.small_bytes) break;
        case K_V3B:        IPBF_DISPATCH(IPBF_LDG | IPBF_SMALL | IPBF_FASTMOD, PLACE_CONST, 0) break;
        case K_V3C: {
            // Compaction kernel: three lists of `threads` 16-bit query numbers in shared memory.
            const size_t list_bytes = 3 * static_cast<size_t>(threads) * sizeof(uint16_t);
            if (occupancy) {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    occupancy, lookup_kernel_compact<IPBF_LDG | IPBF_SMALL | IPBF_FASTMOD, PLACE_CONST>, threads, list_bytes));
            } else {
                lookup_kernel_compact<IPBF_LDG | IPBF_SMALL | IPBF_FASTMOD, PLACE_CONST><<<blocks, threads, list_bytes, stream>>>(
                    d_ips, n, d_out, index.view IPBF_KERNEL_STATS_ARG);
            }
            break;
        }
    }
#undef IPBF_DISPATCH
}

// Theoretical occupancy of a version's kernel for a block size: how many
// blocks fit on one multiprocessor at once, and which fraction of its thread
// slots that fills.
struct Occupancy {
    int blocks_per_sm = 0;
    int max_threads_per_sm = 0;
    double fraction = 0.0;
};

inline Occupancy kernel_occupancy(GpuKernel kernel, const DeviceIndex& index, int threads) {
    Occupancy o;
#ifdef IPBF_STATS
    gpu_kernel_dispatch(kernel, index, threads, &o.blocks_per_sm, 0, nullptr, 0, nullptr, nullptr);
#else
    gpu_kernel_dispatch(kernel, index, threads, &o.blocks_per_sm, 0, nullptr, 0, nullptr);
#endif
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    o.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    o.fraction = static_cast<double>(o.blocks_per_sm) * threads / o.max_threads_per_sm;
    return o;
}

// Page-locked ("pinned") host memory. The driver can copy from and to it
// directly, without first staging the data in a buffer of its own, and only
// pinned memory allows asynchronous copies.
struct PinnedBuffer {
    uint32_t* data = nullptr;
    explicit PinnedBuffer(size_t count) {
        CUDA_CHECK(cudaHostAlloc(&data, count * sizeof(uint32_t), cudaHostAllocDefault));
    }
    ~PinnedBuffer() { cudaFreeHost(data); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
};

// Times of one batch, in milliseconds. In a pipelined run the three phases
// overlap, so only `total` is meaningful and the others stay negative.
struct GpuTimes {
    float h2d = -1, kernel = -1, d2h = -1, total = 0;
};

// Device buffers for one batch of queries and its results, reused across runs.
struct GpuRun {
    uint32_t* d_ips = nullptr;
    uint32_t* d_out = nullptr;
    int n;
    GpuKernel kernel;
    int threads_per_block;
    std::vector<cudaStream_t> streams_;   // created on the first pipelined run

    GpuRun(size_t batch, GpuKernel k, int threads)
        : n(static_cast<int>(batch)), kernel(k), threads_per_block(threads) {
        CUDA_CHECK(cudaMalloc(&d_ips, batch * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_out, batch * sizeof(uint32_t)));
    }
    ~GpuRun() {
        for (cudaStream_t s : streams_) cudaStreamDestroy(s);
        cudaFree(d_ips);
        cudaFree(d_out);
    }
    GpuRun(const GpuRun&) = delete;
    GpuRun& operator=(const GpuRun&) = delete;

#ifndef IPBF_STATS
    // v5b. The batch is cut into chunks and each chunk goes through its own
    // H2D copy, kernel and D2H copy on one of `num_streams` streams. Work on
    // different streams can overlap, so the copies of one chunk run while the
    // kernel of another is busy. `ips` and `out` must be pinned memory.
    // The time is wall-clock, from the first call until everything is done.
    GpuTimes run_pipeline(const DeviceIndex& index, const uint32_t* ips, uint32_t* out, int chunk, int num_streams) {
        if (streams_.empty() || static_cast<int>(streams_.size()) != num_streams) {
            for (cudaStream_t s : streams_) cudaStreamDestroy(s);
            streams_.assign(num_streams, nullptr);
            for (cudaStream_t& s : streams_) CUDA_CHECK(cudaStreamCreate(&s));
        }
        GpuTimes t;
        const auto t0 = std::chrono::steady_clock::now();
        int k = 0;
        for (int first = 0; first < n; first += chunk, ++k) {
            const int count = n - first < chunk ? n - first : chunk;
            const size_t bytes = static_cast<size_t>(count) * sizeof(uint32_t);
            const cudaStream_t s = streams_[k % num_streams];
            CUDA_CHECK(cudaMemcpyAsync(d_ips + first, ips + first, bytes, cudaMemcpyHostToDevice, s));
            gpu_kernel_dispatch(kernel, index, threads_per_block, nullptr, s, d_ips + first, count, d_out + first);
            CUDA_CHECK(cudaMemcpyAsync(out + first, d_out + first, bytes, cudaMemcpyDeviceToHost, s));
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        t.total = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return t;
    }

    // H2D copy of the queries, kernel, D2H copy of the results. Each phase is
    // timed on its own, and `total` covers the three together.
    GpuTimes run(const DeviceIndex& index, const uint32_t* ips, uint32_t* out) {
        const size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
        GpuTimes t;
        GpuTimer whole, phase;

        whole.start();
        phase.start();
        CUDA_CHECK(cudaMemcpy(d_ips, ips, bytes, cudaMemcpyHostToDevice));
        t.h2d = phase.stop();

        phase.start();
        gpu_kernel_dispatch(kernel, index, threads_per_block, nullptr, 0, d_ips, n, d_out);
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
    // Instrumented run: same batch through the counting kernel. Returns the
    // counters summed over all blocks. Not timed.
    LookupStats run_stats(const DeviceIndex& index, const uint32_t* ips, uint32_t* out) {
        const size_t bytes = static_cast<size_t>(n) * sizeof(uint32_t);
        uint64_t* d_totals = nullptr;
        CUDA_CHECK(cudaMalloc(&d_totals, sizeof(LookupStats)));
        CUDA_CHECK(cudaMemset(d_totals, 0, sizeof(LookupStats)));
        CUDA_CHECK(cudaMemcpy(d_ips, ips, bytes, cudaMemcpyHostToDevice));
        gpu_kernel_dispatch(kernel, index, threads_per_block, nullptr, 0, d_ips, n, d_out, d_totals);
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
