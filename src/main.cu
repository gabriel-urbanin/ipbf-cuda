// Entry point: IPv4 lookup with ipBF (3D Bloom Filter).
//
// v0: serial CPU implementation, validated against an exact LPM ground truth
// and timed with the protocol of docs/MEASUREMENT.md. The CUDA kernel is still
// a stub (v1); it only runs with --gpu-stub.
//
// Usage: ./bin/ip_lookup <prefixes.txt> <queries.bin> [options]
//        ./bin/ip_lookup --selftest
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "cuda_utils.cuh"
#include "io.cuh"
#include "ipbf.cuh"
#include "ipbf_build.cuh"
#include "lpm_ref.cuh"
#include "bench.cuh"
#include "selftest.cuh"

// ---------------------------------------------------------------------------
// GPU (v1 starting point)
// ---------------------------------------------------------------------------

// TODO(v1): take an IpbfView with device pointers and call ipbf_lookup.
__global__ void lookup_kernel(const uint32_t* __restrict__ ips, int n,
                              uint32_t* __restrict__ out /*, filters... */) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = NO_ROUTE;
}

static void run_gpu_stub(const std::vector<uint32_t>& queries) {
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

    printf("GPU stub kernel (writes NO_ROUTE, not a lookup): %.3f ms\n", ms);
    cudaFree(d_ips);
    cudaFree(d_out);
}

// ---------------------------------------------------------------------------
// Serial ipBF (v0)
// ---------------------------------------------------------------------------

static void serial_lookup(const IpbfView& view, const std::vector<uint32_t>& ips,
                          std::vector<uint32_t>& out IPBF_STATS_PARAM) {
    const size_t n = ips.size();
    for (size_t q = 0; q < n; ++q) out[q] = ipbf_lookup(view, ips[q] IPBF_STATS_ARG);
}

#ifndef IPBF_STATS   // only the timed build uses it
// Same loop shape as serial_lookup, over the ground-truth trie (--time-truth).
static void trie_lookup_all(const LpmTrie& trie, const std::vector<uint32_t>& ips, std::vector<uint32_t>& out) {
    const size_t n = ips.size();
    for (size_t q = 0; q < n; ++q) out[q] = trie.lookup(ips[q]);
}
#endif

#ifdef IPBF_STATS
static void print_stats(const LookupStats& st, size_t lookups) {
    static const char* const round_name[IPBF_NUM_ROUNDS] = {"/32", "/24", "/16", "/8"};
    const double n = static_cast<double>(lookups);

    printf("Software counters (-DIPBF_STATS), %zu lookups\n", lookups);
    printf("  filters_tested: lookups that reached each filter, per round\n");
    printf("    %-5s", "round");
    for (int f = 0; f < IPBF_NUM_FILTERS; ++f) printf(" %10s", filter_name(f));
    printf("\n");
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        printf("    %-5s", round_name[r]);
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f)
            printf(" %10llu", static_cast<unsigned long long>(st.filters_tested[r][f]));
        printf("\n");
    }
    printf("  exit_level: where the chains stopped, per round (last column = passed all eight)\n");
    printf("    %-5s", "round");
    for (int f = 0; f < IPBF_NUM_FILTERS; ++f) printf(" %10s", filter_name(f));
    printf(" %10s\n", "passed");
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        printf("    %-5s", round_name[r]);
        for (int f = 0; f <= IPBF_NUM_FILTERS; ++f)
            printf(" %10llu", static_cast<unsigned long long>(st.exit_level[r][f]));
        printf("\n");
    }
    printf("  rounds: where each lookup ended\n   ");
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r)
        printf(" %s: %llu (%.2f%%) ", round_name[r], static_cast<unsigned long long>(st.rounds[r]),
               100.0 * static_cast<double>(st.rounds[r]) / n);
    printf(" no route: %llu (%.2f%%)\n", static_cast<unsigned long long>(st.rounds[IPBF_NUM_ROUNDS]),
           100.0 * static_cast<double>(st.rounds[IPBF_NUM_ROUNDS]) / n);

    uint64_t filter_reads = 0;
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r)
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f) filter_reads += st.filters_tested[r][f];
    const uint64_t false_pos = st.filter_passes - st.table_hits;
    printf("  filter words read per lookup: %.3f\n", static_cast<double>(filter_reads) / n);
    printf("  filter passes: %llu | table hits: %llu | false positives: %llu\n",
           static_cast<unsigned long long>(st.filter_passes), static_cast<unsigned long long>(st.table_hits),
           static_cast<unsigned long long>(false_pos));
    printf("  FP rate (false positives / filter passes): %.6f%%\n",
           st.filter_passes ? 100.0 * static_cast<double>(false_pos) / static_cast<double>(st.filter_passes) : 0.0);
    printf("  table probes: %llu (%.4f per lookup)\n", static_cast<unsigned long long>(st.table_probes),
           static_cast<double>(st.table_probes) / n);
}
#endif

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

struct Options {
    const char* prefixes = nullptr;
    const char* queries = nullptr;
    BuildParams build;
    size_t limit = 0;             // use only the first N queries (0 = all)
    int reps = 30;
    int warmup = 3;
    std::string workload = "unspecified";
    std::string experiment = "adhoc";
    std::string csv;
    size_t check_truth = 0;       // brute-force check of the trie on N queries
    bool unique_ids = false;
    bool time_truth = false;      // time the ground-truth trie instead of the serial ipBF
    bool selftest = false;
    bool gpu_stub = false;
};

static void usage(const char* prog) {
    fprintf(stderr,
            "usage: %s <prefixes.txt> <queries.bin> [options]\n"
            "       %s --selftest\n"
            "  --bits-per-item C   filter bits per distinct key (default 16, may be fractional)\n"
            "  --load-factor F     hash table load factor, 0 < F < 1 (default 0.5)\n"
            "  --seed S            filter hash seed (default 42)\n"
            "  --table-seed S      hash table seed (default 1042)\n"
            "  --dims Fn=x,y,z     explicit dimensions for one filter (F1..F4, R1..R4), repeatable\n"
            "  --limit N           use only the first N queries (batch size)\n"
            "  --reps N            timed repetitions (default 30)\n"
            "  --warmup N          untimed warm-up runs (default 3)\n"
            "  --workload NAME     label for the CSV: synthetic, random, caida\n"
            "  --experiment ID     label for the CSV (E1, E3, ...)\n"
            "  --csv PATH          append one row per timed repetition to PATH\n"
            "  --check-truth N     check the ground truth by brute force on N queries\n"
            "  --unique-ids        replace each next hop with its prefix index (stricter validation)\n"
            "  --time-truth        time the ground-truth trie instead of the serial ipBF (CSV version: trie)\n"
            "  --gpu-stub          also run the placeholder CUDA kernel\n",
            prog, prog);
}

static bool parse_dims(const char* arg, BuildParams& b) {
    char kind;
    unsigned level, x, y, z;
    if (sscanf(arg, "%c%u=%u,%u,%u", &kind, &level, &x, &y, &z) != 5) return false;
    if ((kind != 'F' && kind != 'R') || level < 1 || level > 4 || x == 0 || y == 0 || z == 0) return false;
    const int f = (kind == 'F' ? 0 : 4) + static_cast<int>(level) - 1;
    b.dims_given[f] = true;
    b.dims[f] = Primes3{x, y, z};
    if (x == y || y == z || x == z || x % 2 == 0 || y % 2 == 0 || z % 2 == 0)
        fprintf(stderr, "warning: --dims %s: dimensions should be distinct odd primes, "
                        "otherwise part of the filter is never used\n", arg);
    return true;
}

static Options parse_args(int argc, char** argv) {
    Options o;
    int positional = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); usage(argv[0]); exit(1); }
            return argv[++i];
        };
        if (a == "--selftest") o.selftest = true;
        else if (a == "--unique-ids") o.unique_ids = true;
        else if (a == "--time-truth") o.time_truth = true;
        else if (a == "--gpu-stub") o.gpu_stub = true;
        else if (a == "--bits-per-item") o.build.bits_per_item = atof(value());
        else if (a == "--load-factor") o.build.load_factor = atof(value());
        else if (a == "--seed") o.build.filter_seed = static_cast<uint32_t>(strtoul(value(), nullptr, 0));
        else if (a == "--table-seed") o.build.table_seed = static_cast<uint32_t>(strtoul(value(), nullptr, 0));
        else if (a == "--dims") {
            const char* v = value();
            if (!parse_dims(v, o.build)) { fprintf(stderr, "bad --dims '%s' (expected e.g. F1=101,103,107)\n", v); exit(1); }
        }
        else if (a == "--limit") o.limit = strtoull(value(), nullptr, 0);
        else if (a == "--reps") o.reps = atoi(value());
        else if (a == "--warmup") o.warmup = atoi(value());
        else if (a == "--workload") o.workload = value();
        else if (a == "--experiment") o.experiment = value();
        else if (a == "--csv") o.csv = value();
        else if (a == "--check-truth") o.check_truth = strtoull(value(), nullptr, 0);
        else if (a == "-h" || a == "--help") { usage(argv[0]); exit(0); }
        else if (!a.empty() && a[0] == '-') { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); exit(1); }
        else if (positional == 0) { o.prefixes = argv[i]; ++positional; }
        else if (positional == 1) { o.queries = argv[i]; ++positional; }
        else { fprintf(stderr, "unexpected argument %s\n", a.c_str()); usage(argv[0]); exit(1); }
    }
    if (!o.selftest && positional < 2) { usage(argv[0]); exit(1); }
    if (o.reps < 1 || o.warmup < 0) { fprintf(stderr, "--reps must be >= 1 and --warmup >= 0\n"); exit(1); }
    return o;
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    const Options opt = parse_args(argc, argv);
    if (opt.selftest) return run_selftest();

    // 1. Load.
    LoadStats load_stats;
    std::vector<Prefix> prefixes = load_prefixes(opt.prefixes, &load_stats);
    std::vector<uint32_t> queries = load_queries(opt.queries);
    if (opt.limit && opt.limit < queries.size()) queries.resize(opt.limit);
    printf("Prefixes: %zu (from %zu lines) | Queries: %zu | workload: %s\n", prefixes.size(), load_stats.lines,
           queries.size(), opt.workload.c_str());
    if (queries.empty()) { fprintf(stderr, "no queries\n"); return 1; }
    if (opt.unique_ids) {
        for (size_t i = 0; i < prefixes.size(); ++i) prefixes[i].next_hop = static_cast<uint32_t>(i);
        printf("--unique-ids: next hops replaced by prefix indices\n");
    }

    // 2. Expand to /8, /16, /24, /32 and build filters + table from the expanded count.
    ExpansionStats exp_stats;
    IpbfIndex index;
    {
        const std::vector<Entry> entries = expand_prefixes(prefixes, &exp_stats);
        printf("Expansion (D1b): %zu prefixes -> %zu raw -> %zu unique entries (x%.2f)\n", exp_stats.prefixes,
               exp_stats.raw, exp_stats.unique,
               exp_stats.prefixes ? static_cast<double>(exp_stats.unique) / static_cast<double>(exp_stats.prefixes) : 0.0);
        printf("  /8: %zu | /16: %zu | /24: %zu | /32: %zu\n", exp_stats.per_len[0], exp_stats.per_len[1],
               exp_stats.per_len[2], exp_stats.per_len[3]);
        index = build_index(entries, opt.build);
    }
    print_build_report(index, opt.build);
    const IpbfView view = index.view();

    // 3. Ground truth from the ORIGINAL prefixes.
    std::vector<uint32_t> truth(queries.size());
    const LpmTrie trie = build_trie(prefixes);
    {
        for (size_t q = 0; q < queries.size(); ++q) truth[q] = trie.lookup(queries[q]);
        printf("Ground truth: binary trie with %zu nodes\n", trie.nodes.size());

        if (opt.check_truth) {
            const size_t n = std::min(opt.check_truth, queries.size());
            const size_t step = queries.size() / n;
            size_t bad = 0;
            for (size_t i = 0; i < n; ++i) {
                const size_t q = i * step;
                if (lpm_bruteforce(prefixes, queries[q]) != truth[q]) ++bad;
            }
            printf("Ground-truth check: trie vs brute force on %zu queries: %zu mismatch(es)\n", n, bad);
            if (bad) return 1;
        }
    }

    // 4. Serial ipBF, validated before anything is measured.
    std::vector<uint32_t> out(queries.size());
#ifdef IPBF_STATS
    LookupStats stats{};
    serial_lookup(view, queries, out, &stats);
#else
    serial_lookup(view, queries, out);
#endif
    size_t mismatches = 0, no_route = 0;
    for (size_t q = 0; q < queries.size(); ++q) {
        if (truth[q] == NO_ROUTE) ++no_route;
        if (out[q] == truth[q]) continue;
        if (++mismatches <= 10) {
            const uint32_t ip = queries[q];
            fprintf(stderr, "  mismatch at query %zu: %u.%u.%u.%u -> ipBF %u, ground truth %u\n", q, ip >> 24,
                    (ip >> 16) & 255u, (ip >> 8) & 255u, ip & 255u, out[q], truth[q]);
        }
    }
    printf("Validation: serial ipBF vs ground truth: %zu / %zu identical (%.4f%%) | no route: %zu (%.2f%%)\n",
           queries.size() - mismatches, queries.size(),
           100.0 * static_cast<double>(queries.size() - mismatches) / static_cast<double>(queries.size()), no_route,
           100.0 * static_cast<double>(no_route) / static_cast<double>(queries.size()));
    if (mismatches) {
        fprintf(stderr, "VALIDATION FAILED: %zu mismatch(es); nothing is measured\n", mismatches);
        return 1;
    }

    CsvRow row;
    row.experiment = opt.experiment;
    row.version = "serial";
    row.workload = opt.workload;
    row.batch_size = queries.size();
    row.bits_per_item = opt.build.bits_per_item;
    row.load_factor = opt.build.load_factor;
    row.num_entries = index.num_entries;
    row.filter_bytes = index.filter_bytes();

#ifdef IPBF_STATS
    // 5a. Instrumented build: counters only, never timings.
    print_stats(stats, queries.size());
    printf("Stats build: timings are not measured (use `make` for timing).\n");
    if (!opt.csv.empty()) {
        const uint64_t false_pos = stats.filter_passes - stats.table_hits;
        row.fp_rate = stats.filter_passes ? static_cast<double>(false_pos) / static_cast<double>(stats.filter_passes) : 0.0;
        row.probes_per_lookup = static_cast<double>(stats.table_probes) / static_cast<double>(queries.size());
        CsvWriter(opt.csv).write(row);
    }
#else
    // 5b. Release build: warm-ups, then timed repetitions (median and IQR).
    // --time-truth measures the exact trie with the same protocol, as a CPU
    // reference point for the serial ipBF. It writes into `out` as well.
    if (opt.time_truth) {
        row.version = "trie";       // filter and table parameters do not apply to the trie
        row.bits_per_item = CsvRow::NA;
        row.load_factor = CsvRow::NA;
        row.filter_bytes = 0;
    }
    const std::vector<double> ms = opt.time_truth
        ? time_repetitions([&] { trie_lookup_all(trie, queries, out); }, opt.warmup, opt.reps)
        : time_repetitions([&] { serial_lookup(view, queries, out); }, opt.warmup, opt.reps);
    const TimingSummary ts = summarize(ms);
    printf("%s: median", opt.time_truth ? "Ground-truth trie" : "Serial ipBF");
    printf(" %.3f ms (IQR %.3f, min %.3f, max %.3f) over %d runs after %d warm-up(s)\n",
           ts.median, ts.iqr(), ts.min, ts.max, opt.reps, opt.warmup);
    printf("Throughput: %.3f Mlookups/s\n", static_cast<double>(queries.size()) / (ts.median * 1e3));
    if (!opt.csv.empty()) {
        CsvWriter csv(opt.csv);
        for (size_t r = 0; r < ms.size(); ++r) {
            row.rep = static_cast<int>(r);
            row.total_ms = ms[r];
            row.mlookups_s = static_cast<double>(queries.size()) / (ms[r] * 1e3);
            csv.write(row);
        }
    }
#endif

    if (opt.gpu_stub) run_gpu_stub(queries);
    return 0;
}
