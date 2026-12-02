// Entry point: IPv4 lookup with ipBF (3D Bloom Filter).
//
// Builds the filters and the hash table on the CPU, validates the serial
// lookup against an exact LPM ground truth, and then times one version with
// the protocol of docs/MEASUREMENT.md:
//   (default)      v0, serial ipBF on the CPU
//   --gpu          v1, naive CUDA kernel (src/gpu.cuh)
//   --time-truth   the ground-truth trie, as a CPU reference point
//   --table-only   serial lookup without the filters (ablation baseline, decision D11);
//                  its GPU counterpart is --gpu v1-table
//
// Usage: ./bin/ip_lookup <prefixes.txt> <queries.bin> [options]
//        ./bin/ip_lookup --selftest
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
#include "cuda_utils.cuh"
#include "io.cuh"
#include "ipbf.cuh"
#include "ipbf_build.cuh"
#include "lpm_ref.cuh"
#include "bench.cuh"
#include "gpu.cuh"
#include "selftest.cuh"

// CSV label of a version. A binary built with 16-byte table slots says so,
// because the slot layout is a compile-time choice shared by CPU and GPU.
static std::string layout_label(const std::string& version) {
    return IPBF_SLOT_BYTES == 16 ? version + "+s16" : version;
}

// ---------------------------------------------------------------------------
// Serial ipBF (v0)
// ---------------------------------------------------------------------------

// FEAT is IPBF_BASE for the serial ipBF and IPBF_NOFILTER for the table-only baseline.
template <unsigned FEAT>
static void serial_lookup(const IpbfView& view, const std::vector<uint32_t>& ips,
                          std::vector<uint32_t>& out IPBF_STATS_PARAM) {
    const size_t n = ips.size();
    for (size_t q = 0; q < n; ++q) out[q] = ipbf_lookup<FEAT>(view, ips[q] IPBF_STATS_ARG);
}

#ifndef IPBF_STATS   // only the timed build uses it
// Same loop shape as serial_lookup, over the ground-truth trie (--time-truth).
static void trie_lookup_all(const LpmTrie& trie, const std::vector<uint32_t>& ips, std::vector<uint32_t>& out) {
    const size_t n = ips.size();
    for (size_t q = 0; q < n; ++q) out[q] = trie.lookup(ips[q]);
}
#endif

#ifdef IPBF_STATS
static void print_stats(const LookupStats& st, size_t lookups, const char* who) {
    static const char* const round_name[IPBF_NUM_ROUNDS] = {"/32", "/24", "/16", "/8"};
    const double n = static_cast<double>(lookups);

    printf("Software counters (-DIPBF_STATS), %s, %zu lookups\n", who, lookups);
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
    uint64_t rounds_run = 0, table_lookups = 0, large_filter_reads = 0;
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        rounds_run += st.rounds_run[r];
        table_lookups += st.table_lookups[r];
        // F1, R1 and R2 are the filters that do not fit in the GPU's 1 MiB cache.
        large_filter_reads += st.filters_tested[r][0] + st.filters_tested[r][4] + st.filters_tested[r][5];
    }
    printf("  rounds run: %llu (%.4f per lookup) | table searches: %llu (%.4f per lookup)\n",
           static_cast<unsigned long long>(rounds_run), static_cast<double>(rounds_run) / n,
           static_cast<unsigned long long>(table_lookups), static_cast<double>(table_lookups) / n);
    printf("  table slots read per search: %.4f | memory sectors touched per search: %.4f\n",
           table_lookups ? static_cast<double>(st.table_probes) / static_cast<double>(table_lookups) : 0.0,
           table_lookups ? static_cast<double>(st.table_sectors) / static_cast<double>(table_lookups) : 0.0);
    printf("  out-of-cache reads per lookup: %.4f large-filter words (F1, R1, R2) + %.4f table sectors = %.4f\n",
           static_cast<double>(large_filter_reads) / n, static_cast<double>(st.table_sectors) / n,
           static_cast<double>(large_filter_reads + st.table_sectors) / n);
    printf("  FP rate (false positives / filter passes): %.6f%%\n",
           st.filter_passes ? 100.0 * static_cast<double>(false_pos) / static_cast<double>(st.filter_passes) : 0.0);
    printf("  table probes: %llu (%.4f per lookup)\n", static_cast<unsigned long long>(st.table_probes),
           static_cast<double>(st.table_probes) / n);
}
#endif

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

// Pipeline setting of v5b, chosen from the tuning sweep (results/e6p.csv):
// large chunks, because every extra chunk adds launch and copy overhead.
constexpr int DEFAULT_CHUNK = 2500000;
constexpr int DEFAULT_STREAMS = 2;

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
    size_t prefix_sample = 1;     // keep one prefix in K (1 = all)
    std::string facts_csv;        // long-format companion file (counters, sizes, occupancy)
    bool time_truth = false;      // time the ground-truth trie instead of the serial ipBF
    bool table_only = false;      // time the serial table-only baseline instead of the serial ipBF
    bool selftest = false;
    bool gpu = false;             // time a CUDA kernel instead of the serial ipBF
    std::string gpu_version = "v1";
    int threads_per_block = 0;    // 0 = the version's default
    int chunk = DEFAULT_CHUNK;    // queries per chunk in the pipelined version (v5b)
    int streams = DEFAULT_STREAMS;  // streams used by the pipelined version (v5b)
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
            "  --facts-csv PATH    append counters, per-filter sizes and occupancy in long format to PATH\n"
            "  --prefix-sample K   keep only one prefix in K (smaller table; default 1 = all)\n"
            "  --check-truth N     check the ground truth by brute force on N queries\n"
            "  --unique-ids        replace each next hop with its prefix index (stricter validation)\n"
            "  --time-truth        time the ground-truth trie instead of the serial ipBF (CSV version: trie)\n"
            "  --table-only        time the serial lookup without the filters, an ablation baseline\n"
            "                      (CSV version: serial-table); on the GPU use --gpu v1-table\n"
            "  --gpu [VERSION]     time a CUDA kernel instead of the serial ipBF: v1 (default), v2, v3a,\n"
            "                      v3a-shared, v3b, v3c, v4, v5a, v5b, or the table-only baseline v1-table. Same label in the CSV.\n"
            "  --threads-per-block N   threads per block for --gpu (default: the version's own, at most 1024)\n"
            "  --chunk N, --streams N  chunk size and stream count of the pipelined version v5b (2500000, 2)\n",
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
        else if (a == "--table-only") o.table_only = true;
        else if (a == "--gpu") {
            o.gpu = true;   // optional version label: --gpu v2
            if (i + 1 < argc && find_gpu_version(argv[i + 1])) o.gpu_version = argv[++i];
        }
        else if (a == "--threads-per-block") o.threads_per_block = atoi(value());
        else if (a == "--chunk") o.chunk = atoi(value());
        else if (a == "--streams") o.streams = atoi(value());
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
        else if (a == "--facts-csv") o.facts_csv = value();
        else if (a == "--prefix-sample") o.prefix_sample = strtoull(value(), nullptr, 0);
        else if (a == "--check-truth") o.check_truth = strtoull(value(), nullptr, 0);
        else if (a == "-h" || a == "--help") { usage(argv[0]); exit(0); }
        else if (!a.empty() && a[0] == '-') { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); exit(1); }
        else if (positional == 0) { o.prefixes = argv[i]; ++positional; }
        else if (positional == 1) { o.queries = argv[i]; ++positional; }
        else { fprintf(stderr, "unexpected argument %s\n", a.c_str()); usage(argv[0]); exit(1); }
    }
    if (!o.selftest && positional < 2) { usage(argv[0]); exit(1); }
    if (o.reps < 1 || o.warmup < 0) { fprintf(stderr, "--reps must be >= 1 and --warmup >= 0\n"); exit(1); }
    if (o.threads_per_block < 0 || o.threads_per_block > 1024) { fprintf(stderr, "--threads-per-block must be 1..1024\n"); exit(1); }
    if (o.threads_per_block == 0) o.threads_per_block = find_gpu_version(o.gpu_version)->threads;
    if (o.prefix_sample < 1) { fprintf(stderr, "--prefix-sample must be >= 1\n"); exit(1); }
    if (o.chunk < 1 || o.streams < 1 || o.streams > 64) { fprintf(stderr, "--chunk must be >= 1 and --streams 1..64\n"); exit(1); }
    if (o.gpu && o.time_truth) { fprintf(stderr, "--gpu and --time-truth are exclusive\n"); exit(1); }
    if (o.table_only && (o.gpu || o.time_truth)) {
        fprintf(stderr, "--table-only times the serial baseline; it cannot be combined with --gpu (use --gpu v1-table) or --time-truth\n");
        exit(1);
    }
    return o;
}

#ifdef IPBF_STATS
// Writes every counter of `st` as facts. The divergence counters exist only for GPU runs.
static void write_counter_facts(FactsWriter& fw, const LookupStats& st, bool with_lanes) {
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f)
            fw.write("filters_tested", r, f, static_cast<double>(st.filters_tested[r][f]));
        for (int f = 0; f <= IPBF_NUM_FILTERS; ++f) fw.write("exit_level", r, f, static_cast<double>(st.exit_level[r][f]));
    }
    for (int r = 0; r <= IPBF_NUM_ROUNDS; ++r) fw.write("rounds", r, -1, static_cast<double>(st.rounds[r]));
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        fw.write("rounds_run", r, -1, static_cast<double>(st.rounds_run[r]));
        fw.write("table_lookups", r, -1, static_cast<double>(st.table_lookups[r]));
    }
    fw.write("filter_passes", -1, -1, static_cast<double>(st.filter_passes));
    fw.write("table_probes", -1, -1, static_cast<double>(st.table_probes));
    if (!with_lanes) fw.write("table_sectors", -1, -1, static_cast<double>(st.table_sectors));   // counted on the CPU only
    fw.write("table_hits", -1, -1, static_cast<double>(st.table_hits));
    if (!with_lanes) return;
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        for (int g = 0; g < IPBF_NUM_STAGES; ++g) {
            fw.write("active_lanes", r, g, static_cast<double>(st.active_lanes[r][g]));
            fw.write("warp_visits", r, g, static_cast<double>(st.warp_visits[r][g]));
        }
    }
}

// Instrumented GPU run (experiment E4): same batch through the counting
// kernel. The result is validated, and the counters are cross-checked in two
// ways before they are trusted:
//  1. every counter that also exists on the CPU must be equal to the CPU's
//     (same lookups, same code);
//  2. the active lanes attributed to a stage must add up to the lookups that
//     reached it, which holds only if the active threads of a warp are all at
//     the same round and filter when the probe runs.
static int run_v1_stats(const Options& opt, const IpbfIndex& index, const std::vector<uint32_t>& queries,
                        const std::vector<uint32_t>& truth, const LookupStats& cpu, const CsvRow& row) {
    static const char* const round_name[IPBF_NUM_ROUNDS] = {"/32", "/24", "/16", "/8"};
    const size_t n = queries.size();
    if (n > 0x7FFFFFFFull) { fprintf(stderr, "batch too large for one kernel launch\n"); return 1; }
    const GpuVersion* version = find_gpu_version(opt.gpu_version);
    const DeviceIndex device(index);
    GpuRun gpu(n, version->kernel, opt.threads_per_block);
    std::vector<uint32_t> out(n, 0u);
    const LookupStats g = gpu.run_stats(device, queries.data(), out.data());

    size_t mismatches = 0;
    for (size_t q = 0; q < n; ++q) mismatches += out[q] != truth[q];
    printf("Validation: GPU %s (stats kernel) vs ground truth: %zu / %zu identical | %d threads per block\n",
           version->label, n - mismatches, n, opt.threads_per_block);
    if (mismatches) { fprintf(stderr, "VALIDATION FAILED: %zu mismatch(es)\n", mismatches); return 1; }

    const bool counters_equal = std::memcmp(&g, &cpu, offsetof(LookupStats, active_lanes)) == 0;
    printf("GPU counters vs CPU counters: %s\n", counters_equal ? "identical" : "DIFFERENT");
    if (!counters_equal) {
        print_stats(g, n, version->label);
        fprintf(stderr, "COUNTER CHECK FAILED: the GPU instrumentation disagrees with the CPU\n");
        return 1;
    }

    bool lanes_consistent = true;
    uint64_t lanes_total = 0, visits_total = 0;
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        for (int s = 0; s < IPBF_NUM_STAGES; ++s) {
            const uint64_t reached = s < IPBF_NUM_FILTERS ? g.filters_tested[r][s] : g.table_lookups[r];
            if (g.active_lanes[r][s] != reached) lanes_consistent = false;
            lanes_total += g.active_lanes[r][s];
            visits_total += g.warp_visits[r][s];
        }
    }
    printf("Divergence (GPU): average active lanes per warp, of 32, at each stage\n");
    printf("    %-5s", "round");
    for (int f = 0; f < IPBF_NUM_FILTERS; ++f) printf(" %7s", filter_name(f));
    printf(" %7s\n", "table");
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        printf("    %-5s", round_name[r]);
        for (int s = 0; s < IPBF_NUM_STAGES; ++s) {
            if (g.warp_visits[r][s] == 0) printf(" %7s", "-");
            else printf(" %7.2f", static_cast<double>(g.active_lanes[r][s]) / static_cast<double>(g.warp_visits[r][s]));
        }
        printf("\n");
    }
    printf("  warp visits per stage (how many warps executed each stage)\n");
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        printf("    %-5s", round_name[r]);
        for (int s = 0; s < IPBF_NUM_STAGES; ++s) printf(" %7llu", static_cast<unsigned long long>(g.warp_visits[r][s]));
        printf("\n");
    }
    printf("  overall: %.2f active lanes per warp visit (%.1f%% of 32)\n",
           visits_total ? static_cast<double>(lanes_total) / static_cast<double>(visits_total) : 0.0,
           visits_total ? 100.0 * static_cast<double>(lanes_total) / (32.0 * static_cast<double>(visits_total)) : 0.0);
    printf("Lane attribution check (lanes per stage == lookups that reached it): %s\n",
           lanes_consistent ? "consistent" : "INCONSISTENT");

    if (!opt.facts_csv.empty()) {
        FactsWriter fw(opt.facts_csv, row);
        fw.set_version(layout_label(version->label), opt.threads_per_block);
        write_counter_facts(fw, g, true);
        fw.write("lanes_consistent", -1, -1, lanes_consistent ? 1.0 : 0.0);
    }
    if (!lanes_consistent) {
        fprintf(stderr, "LANE CHECK FAILED: active lanes of a warp are not all at the same stage; "
                        "the per-stage divergence table cannot be trusted\n");
        return 1;
    }
    return 0;
}
#endif

#ifndef IPBF_STATS
// v1: uploads the index once, validates the kernel output against the ground
// truth and only then times H2D, kernel and D2H over the whole batch.
static int run_v1(const Options& opt, const IpbfIndex& index, const std::vector<uint32_t>& queries,
                  const std::vector<uint32_t>& truth, CsvRow row) {
    const size_t n = queries.size();
    if (n > 0x7FFFFFFFull) { fprintf(stderr, "batch too large for one kernel launch\n"); return 1; }
    const GpuVersion* version = find_gpu_version(opt.gpu_version);
    const std::string label = layout_label(version->label);
    const DeviceIndex device(index);
    GpuRun gpu(n, version->kernel, opt.threads_per_block);
    std::vector<uint32_t> out(n, 0u);
    printf("GPU %s: %s\n", label.c_str(), version->summary);
    const Occupancy occ = kernel_occupancy(version->kernel, device, opt.threads_per_block);
    printf("Theoretical occupancy: %d block(s) of %d threads per SM = %.0f%% of %d thread slots\n",
           occ.blocks_per_sm, opt.threads_per_block, 100.0 * occ.fraction, occ.max_threads_per_sm);
    if (!opt.facts_csv.empty()) {
        FactsWriter fw(opt.facts_csv, row);
        fw.set_version(label, opt.threads_per_block);
        fw.write("occupancy_blocks_per_sm", -1, -1, occ.blocks_per_sm);
        fw.write("occupancy_fraction", -1, -1, occ.fraction);
    }

    // v5a and v5b copy from and to pinned host memory; earlier versions use the
    // ordinary (pageable) vectors. Filling the pinned buffer is not timed, just
    // as loading the query file is not.
    PinnedBuffer pinned_in(version->pinned ? n : 1), pinned_out(version->pinned ? n : 1);
    const uint32_t* src = queries.data();
    uint32_t* dst = out.data();
    if (version->pinned) {
        std::memcpy(pinned_in.data, queries.data(), n * sizeof(uint32_t));
        std::memset(pinned_out.data, 0, n * sizeof(uint32_t));
        src = pinned_in.data;
        dst = pinned_out.data;
    }
    // A chunk-size/stream-count setting other than the default is part of the label.
    std::string run_label = label;
    if (version->pipeline) {
        printf("Pipeline: chunks of %d queries over %d stream(s)\n", opt.chunk, opt.streams);
        if (opt.chunk != DEFAULT_CHUNK || opt.streams != DEFAULT_STREAMS)
            run_label += "/c" + std::to_string(opt.chunk) + "/s" + std::to_string(opt.streams);
    }
    auto run_once = [&]() {
        return version->pipeline ? gpu.run_pipeline(device, src, dst, opt.chunk, opt.streams) : gpu.run(device, src, dst);
    };

    run_once();
    size_t mismatches = 0;
    for (size_t q = 0; q < n; ++q) {
        if (dst[q] == truth[q]) continue;
        if (++mismatches <= 10) {
            const uint32_t ip = queries[q];
            fprintf(stderr, "  mismatch at query %zu: %u.%u.%u.%u -> GPU %u, ground truth %u\n", q, ip >> 24,
                    (ip >> 16) & 255u, (ip >> 8) & 255u, ip & 255u, dst[q], truth[q]);
        }
    }
    printf("Validation: GPU %s vs ground truth: %zu / %zu identical (%.4f%%) | %d threads per block\n", label.c_str(),
           n - mismatches, n, 100.0 * static_cast<double>(n - mismatches) / static_cast<double>(n),
           opt.threads_per_block);
    if (mismatches) {
        fprintf(stderr, "VALIDATION FAILED: %zu mismatch(es); nothing is measured\n", mismatches);
        return 1;
    }

    for (int i = 0; i < opt.warmup; ++i) run_once();
    std::vector<GpuTimes> times;
    std::vector<double> h2d, kernel, d2h, total;
    for (int i = 0; i < opt.reps; ++i) {
        const GpuTimes t = run_once();
        times.push_back(t);
        h2d.push_back(t.h2d);
        kernel.push_back(t.kernel);
        d2h.push_back(t.d2h);
        total.push_back(t.total);
    }
    const TimingSummary sh = summarize(h2d), sk = summarize(kernel), sd = summarize(d2h), st = summarize(total);
    printf("GPU %s over %d runs after %d warm-up(s), median ms (IQR):\n", run_label.c_str(), opt.reps, opt.warmup);
    if (version->pipeline) {
        printf("  total %.3f (%.3f)   [H2D, kernel and D2H overlap and are not timed separately]\n", st.median, st.iqr());
        printf("Throughput: end to end %.3f Mlookups/s\n", static_cast<double>(n) / (st.median * 1e3));
    } else {
        printf("  H2D %.3f (%.3f) | kernel %.3f (%.3f) | D2H %.3f (%.3f) | total %.3f (%.3f)\n", sh.median, sh.iqr(),
               sk.median, sk.iqr(), sd.median, sd.iqr(), st.median, st.iqr());
        printf("Throughput: kernel %.3f Mlookups/s | end to end %.3f Mlookups/s\n",
               static_cast<double>(n) / (sk.median * 1e3), static_cast<double>(n) / (st.median * 1e3));
    }

    if (version->table_only) {   // the filters are built but not read
        row.bits_per_item = CsvRow::NA;
        row.filter_bytes = 0;
    }
    if (!opt.csv.empty()) {
        CsvWriter csv(opt.csv);
        row.version = run_label;
        row.threads_per_block = opt.threads_per_block;
        for (size_t r = 0; r < times.size(); ++r) {
            row.rep = static_cast<int>(r);
            row.h2d_ms = times[r].h2d < 0 ? CsvRow::NA : times[r].h2d;
            row.kernel_ms = times[r].kernel < 0 ? CsvRow::NA : times[r].kernel;
            row.d2h_ms = times[r].d2h < 0 ? CsvRow::NA : times[r].d2h;
            row.total_ms = times[r].total;
            row.mlookups_s = static_cast<double>(n) / (times[r].total * 1e3);   // end to end
            csv.write(row);
        }
    }
    return 0;
}
#endif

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
    if (opt.prefix_sample > 1) {
        // Smaller routing table for the size sweeps. Everything downstream,
        // ground truth included, is built from the sampled prefixes.
        std::vector<Prefix> kept;
        for (size_t i = 0; i < prefixes.size(); i += opt.prefix_sample) kept.push_back(prefixes[i]);
        prefixes.swap(kept);
        printf("--prefix-sample %zu: %zu prefixes kept\n", opt.prefix_sample, prefixes.size());
    }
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
    serial_lookup<IPBF_BASE>(view, queries, out, &stats);
#else
    serial_lookup<IPBF_BASE>(view, queries, out);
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

    // 4b. Table-only baseline (decision D11), when it is the version being
    // measured on the CPU or on the GPU: validated the same way.
    const bool table_only = opt.table_only || (opt.gpu && find_gpu_version(opt.gpu_version)->table_only);
#ifdef IPBF_STATS
    LookupStats stats_table{};
#endif
    if (table_only) {
#ifdef IPBF_STATS
        serial_lookup<IPBF_NOFILTER>(view, queries, out, &stats_table);
#else
        serial_lookup<IPBF_NOFILTER>(view, queries, out);
#endif
        size_t bad = 0;
        for (size_t q = 0; q < queries.size(); ++q) {
            if (out[q] == truth[q]) continue;
            if (++bad <= 10) {
                const uint32_t ip = queries[q];
                fprintf(stderr, "  mismatch at query %zu: %u.%u.%u.%u -> table-only %u, ground truth %u\n", q, ip >> 24,
                        (ip >> 16) & 255u, (ip >> 8) & 255u, ip & 255u, out[q], truth[q]);
            }
        }
        printf("Validation: serial table-only vs ground truth: %zu / %zu identical (%.4f%%)\n", queries.size() - bad,
               queries.size(), 100.0 * static_cast<double>(queries.size() - bad) / static_cast<double>(queries.size()));
        if (bad) {
            fprintf(stderr, "VALIDATION FAILED: %zu mismatch(es); nothing is measured\n", bad);
            return 1;
        }
    }

    CsvRow row;
    row.experiment = opt.experiment;
    row.version = layout_label("serial");
    row.workload = opt.workload;
    row.batch_size = queries.size();
    row.bits_per_item = opt.build.bits_per_item;
    row.load_factor = opt.build.load_factor;
    row.num_entries = index.num_entries;
    row.filter_bytes = index.filter_bytes();

    if (opt.gpu) row.version = layout_label(opt.gpu_version);
    if (!opt.facts_csv.empty()) {
        // Sizes that the plots and the false-positive estimates need.
        FactsWriter fw(opt.facts_csv, row);
        fw.write("num_prefixes", -1, -1, static_cast<double>(prefixes.size()));
        fw.write("table_capacity", -1, -1, static_cast<double>(index.table.size()));
        fw.write("table_bytes", -1, -1, static_cast<double>(index.table_bytes()));
        fw.write("filter_bytes", -1, -1, static_cast<double>(index.filter_bytes()));
        fw.write("no_route", -1, -1, static_cast<double>(no_route));
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
            fw.write("filter_distinct_keys", -1, f, static_cast<double>(index.info[f].distinct_keys));
            fw.write("filter_words", -1, f, static_cast<double>(index.info[f].words));
            fw.write("filter_bits_set", -1, f, static_cast<double>(index.info[f].bits_set));
        }
    }
    row.version = layout_label("serial");

#ifdef IPBF_STATS
    // 5a. Instrumented build: counters only, never timings.
    print_stats(stats, queries.size(), "serial");
    if (table_only) print_stats(stats_table, queries.size(), "serial-table");
    printf("Stats build: timings are not measured (use `make` for timing).\n");
    if (!opt.facts_csv.empty()) {
        FactsWriter fw(opt.facts_csv, row);
        write_counter_facts(fw, stats, false);
        if (table_only) {
            fw.set_version(layout_label("serial-table"));
            write_counter_facts(fw, stats_table, false);
        }
    }
    if (!opt.csv.empty()) {
        const uint64_t false_pos = stats.filter_passes - stats.table_hits;
        row.fp_rate = stats.filter_passes ? static_cast<double>(false_pos) / static_cast<double>(stats.filter_passes) : 0.0;
        row.probes_per_lookup = static_cast<double>(stats.table_probes) / static_cast<double>(queries.size());
        CsvWriter(opt.csv).write(row);
    }
    // The GPU counters are checked against the CPU counters of the same variant.
    if (opt.gpu) return run_v1_stats(opt, index, queries, truth, table_only ? stats_table : stats, row);
#else
    // 5b. Release build: warm-ups, then timed repetitions (median and IQR).
    if (opt.gpu) return run_v1(opt, index, queries, truth, row);

    // --time-truth measures the exact trie with the same protocol, as a CPU
    // reference point for the serial ipBF. It writes into `out` as well.
    if (opt.time_truth) {
        row.version = "trie";       // filter and table parameters do not apply to the trie
        row.bits_per_item = CsvRow::NA;
        row.load_factor = CsvRow::NA;
        row.filter_bytes = 0;
    }
    if (opt.table_only) {
        row.version = layout_label("serial-table");   // the filters are built but not read
        row.bits_per_item = CsvRow::NA;
        row.filter_bytes = 0;
    }
    const std::vector<double> ms = opt.time_truth
        ? time_repetitions([&] { trie_lookup_all(trie, queries, out); }, opt.warmup, opt.reps)
        : opt.table_only
            ? time_repetitions([&] { serial_lookup<IPBF_NOFILTER>(view, queries, out); }, opt.warmup, opt.reps)
            : time_repetitions([&] { serial_lookup<IPBF_BASE>(view, queries, out); }, opt.warmup, opt.reps);
    const TimingSummary ts = summarize(ms);
    printf("%s: median", opt.time_truth ? "Ground-truth trie" : opt.table_only ? "Serial table-only" : "Serial ipBF");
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

    return 0;
}
