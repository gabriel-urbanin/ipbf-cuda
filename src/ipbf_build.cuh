#pragma once
// Host-only construction of the ipBF index: prefix expansion (D1(b)), filter
// sizing (D3), filter fill and the resolution hash table (D4, D7, D8).
// The lookup side is in ipbf.cuh.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "io.cuh"
#include "ipbf.cuh"

// One expanded prefix: the key of both the filters and the hash table.
struct Entry {
    uint32_t addr;      // octets after the prefix are zero
    uint32_t len;       // 8, 16, 24 or 32
    uint32_t next_hop;
};

struct ExpansionStats {
    size_t prefixes = 0;               // original prefixes
    size_t raw = 0;                    // entries generated, before removing collisions
    size_t unique = 0;                 // entries kept
    size_t per_len[4] = {0, 0, 0, 0};  // unique entries with length 8, 16, 24, 32
};

// Next length in {8, 16, 24, 32} at or above `len`.
inline uint32_t expansion_boundary(uint32_t len) {
    return len <= 8u ? 8u : len <= 16u ? 16u : len <= 24u ? 24u : 32u;
}

// Expands every /L prefix into 2^(B-L) entries of length B = expansion_boundary(L).
// When several prefixes generate the same entry, the one with the longest
// original length keeps the next hop: that is the prefix LPM would pick for
// every address of the entry. Output is sorted by (length, address).
inline std::vector<Entry> expand_prefixes(const std::vector<Prefix>& prefixes,
                                          ExpansionStats* stats = nullptr) {
    // Sort key: boundary | address | (32 - original length). Ascending order
    // groups equal entries together with the longest original prefix first.
    struct Raw {
        uint64_t key;
        uint32_t next_hop;
        uint32_t index;   // position in `prefixes`, tie-break for determinism
    };
    ExpansionStats st;
    st.prefixes = prefixes.size();
    for (const Prefix& p : prefixes) st.raw += size_t{1} << (expansion_boundary(p.len) - p.len);

    std::vector<Raw> raw;
    raw.reserve(st.raw);
    for (size_t i = 0; i < prefixes.size(); ++i) {
        const Prefix& p = prefixes[i];
        const uint32_t boundary = expansion_boundary(p.len);
        const uint32_t count = 1u << (boundary - p.len);
        const uint32_t base = p.addr & prefix_mask(p.len);
        for (uint32_t t = 0; t < count; ++t) {
            const uint32_t addr = base + (t << (32u - boundary));
            const uint64_t key = (static_cast<uint64_t>(boundary) << 40) |
                                 (static_cast<uint64_t>(addr) << 8) | (32u - p.len);
            raw.push_back(Raw{key, p.next_hop, static_cast<uint32_t>(i)});
        }
    }
    std::sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) {
        return a.key != b.key ? a.key < b.key : a.index < b.index;
    });

    std::vector<Entry> entries;
    entries.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i > 0 && (raw[i].key >> 8) == (raw[i - 1].key >> 8)) continue;  // shorter original lost
        const uint32_t len = static_cast<uint32_t>(raw[i].key >> 40);
        entries.push_back(Entry{static_cast<uint32_t>(raw[i].key >> 8), len, raw[i].next_hop});
        ++st.per_len[len / 8u - 1u];
    }
    st.unique = entries.size();
    if (stats) *stats = st;
    return entries;
}

// ---------------------------------------------------------------------------
// Filter sizing
// ---------------------------------------------------------------------------

struct Primes3 {
    uint32_t x, y, z;
};

// The hash has 32 bits, so a filter can address at most 2^32 bits = 2^26 words.
constexpr uint64_t IPBF_MAX_FILTER_WORDS = 1ull << 26;

inline std::vector<uint32_t> odd_primes_up_to(uint32_t limit) {
    std::vector<bool> composite(limit + 1, false);
    std::vector<uint32_t> primes;
    for (uint32_t n = 3; n <= limit; n += 2) {
        if (composite[n]) continue;
        primes.push_back(n);
        for (uint64_t m = static_cast<uint64_t>(n) * n; m <= limit; m += 2ull * n) composite[m] = true;
    }
    return primes;
}

// Three distinct, odd, consecutive primes with the smallest product that
// reaches `target_words` (floor 3*5*7).
//  - distinct: with x == y the indices h % x and h % y are always equal, and
//    most of the cube is never used;
//  - odd: rho = h % 64 already uses the low bits of h, so a factor of 2 would
//    tie one index to the bit position.
// Returns false when the filter would exceed IPBF_MAX_FILTER_WORDS.
inline bool choose_primes(uint64_t target_words, Primes3* out) {
    static const std::vector<uint32_t> primes = odd_primes_up_to(2000);
    for (size_t a = 0; a + 2 < primes.size(); ++a) {
        const uint64_t product = static_cast<uint64_t>(primes[a]) * primes[a + 1] * primes[a + 2];
        if (product < target_words) continue;
        if (product > IPBF_MAX_FILTER_WORDS) return false;
        *out = Primes3{primes[a], primes[a + 1], primes[a + 2]};
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Index build
// ---------------------------------------------------------------------------

// Experiment parameters (kept configurable for the sweeps in docs/MEASUREMENT.md).
struct BuildParams {
    double   bits_per_item = 16.0;   // c: target filter bits per distinct key
    double   load_factor   = 0.5;    // hash table: entries / capacity
    uint32_t filter_seed   = 42;
    uint32_t table_seed    = 1042;
    bool     dims_given[IPBF_NUM_FILTERS] = {};  // explicit x,y,z instead of the prime rule
    Primes3  dims[IPBF_NUM_FILTERS] = {};
};

struct FilterInfo {
    size_t   distinct_keys = 0;
    size_t   words = 0;
    uint64_t bits_set = 0;
};

// Owns the memory that IpbfView points into.
struct IpbfIndex {
    std::vector<uint64_t>  words;
    std::vector<TableSlot> table;
    FilterDims dims[IPBF_NUM_FILTERS] = {};
    FilterInfo info[IPBF_NUM_FILTERS];
    size_t   num_entries = 0;
    uint32_t filter_seed = 0;
    uint32_t table_seed = 0;
    uint64_t probe_sum = 0;   // slots visited to find each stored key, summed
    uint32_t max_probe = 0;
    size_t   wrapped = 0;     // entries stored before their home slot (probe wrapped around)

    IpbfView view() const {
        IpbfView v;
        v.words = words.data();
        v.table = table.data();
        v.small = nullptr;            // only the GPU keeps a copy of F4 and R4 in fast memory
        v.small_base[0] = v.small_base[1] = 0;
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f) v.dims[f] = dims[f];
        v.capacity = static_cast<uint32_t>(table.size());
        v.capacity_m = ipbf_reciprocal(v.capacity);
        v.filter_seed = filter_seed;
        v.table_seed = table_seed;
        return v;
    }
    size_t filter_bytes() const { return words.size() * sizeof(uint64_t); }
    size_t table_bytes() const { return table.size() * sizeof(TableSlot); }
};

// Portable bit count (the Windows profiling build uses MSVC, which has no __builtin_popcountll).
inline uint32_t popcount64(uint64_t v) {
    uint32_t n = 0;
    for (; v != 0; v &= v - 1) ++n;   // clears the lowest set bit each step
    return n;
}

inline const char* filter_name(int f) {
    static const char* const names[IPBF_NUM_FILTERS] = {"F1", "F2", "F3", "F4", "R1", "R2", "R3", "R4"};
    return names[f];
}

inline IpbfIndex build_index(const std::vector<Entry>& entries, const BuildParams& params) {
    IpbfIndex idx;
    idx.num_entries = entries.size();
    idx.filter_seed = params.filter_seed;
    idx.table_seed = params.table_seed;

    if (!(params.bits_per_item > 0.0)) {
        fprintf(stderr, "bits per item must be positive\n");
        exit(1);
    }
    if (!(params.load_factor > 0.0 && params.load_factor < 1.0)) {
        fprintf(stderr, "load factor must be between 0 and 1 (exclusive)\n");
        exit(1);
    }

    // 1. Size each filter from its number of DISTINCT keys (D3).
    uint64_t total_words = 0;
    {
        std::vector<uint64_t> keys(entries.size());
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
            for (size_t e = 0; e < entries.size(); ++e)
                keys[e] = ipbf_filter_key(entries[e].addr, entries[e].len, f);
            std::sort(keys.begin(), keys.end());
            const size_t distinct = static_cast<size_t>(std::unique(keys.begin(), keys.end()) - keys.begin());
            idx.info[f].distinct_keys = distinct;

            Primes3 p;
            if (params.dims_given[f]) {
                p = params.dims[f];
            } else {
                const double target = std::ceil(params.bits_per_item * static_cast<double>(distinct) / 64.0);
                if (target > static_cast<double>(IPBF_MAX_FILTER_WORDS) ||
                    !choose_primes(static_cast<uint64_t>(std::max(target, 1.0)), &p)) {
                    fprintf(stderr, "filter %s: %.0f words do not fit a 32-bit hash; lower the bits per item\n",
                            filter_name(f), target);
                    exit(1);
                }
            }
            const uint64_t words = static_cast<uint64_t>(p.x) * p.y * p.z;
            if (words == 0 || words > IPBF_MAX_FILTER_WORDS || total_words + words > 0xFFFFFFFFull) {
                fprintf(stderr, "filter %s: invalid dimensions %u x %u x %u\n", filter_name(f), p.x, p.y, p.z);
                exit(1);
            }
            idx.dims[f] = FilterDims{p.x, p.y, p.z, static_cast<uint32_t>(total_words),
                                     ipbf_reciprocal(p.x), ipbf_reciprocal(p.y), ipbf_reciprocal(p.z)};
            idx.info[f].words = static_cast<size_t>(words);
            total_words += words;
        }
    }

    // 2. Fill: one bit per entry in each of the eight filters.
    idx.words.assign(static_cast<size_t>(total_words), 0ull);
    for (const Entry& e : entries) {
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
            const uint32_t h = murmur3_32(ipbf_filter_key(e.addr, e.len, f), ipbf_key_bytes(f), params.filter_seed);
            bf3d_set(idx.words.data(), idx.dims[f], h);
        }
    }
    for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
        const uint64_t* w = idx.words.data() + idx.dims[f].offset;
        for (size_t i = 0; i < idx.info[f].words; ++i)
            idx.info[f].bits_set += popcount64(w[i]);
    }

    // 3. Hash table (D8): exact capacity, always at least one empty slot.
    const double want = std::ceil(static_cast<double>(entries.size()) / params.load_factor);
    const uint64_t capacity = std::max<uint64_t>(static_cast<uint64_t>(want), entries.size() + 1);
    if (capacity > 0xFFFFFFFFull) {
        fprintf(stderr, "hash table too large (%llu slots)\n", static_cast<unsigned long long>(capacity));
        exit(1);
    }
    idx.table.assign(static_cast<size_t>(capacity), TableSlot{});
    const uint32_t cap = static_cast<uint32_t>(capacity);
    for (const Entry& e : entries) {
        const uint32_t home = table_home(e.addr, e.len, params.table_seed, cap);
        uint32_t p = home;
        uint32_t probes = 1;
        while (idx.table[p].len != 0u) {
            if (++p == cap) p = 0u;
            ++probes;
        }
        idx.table[p].addr = e.addr;
        idx.table[p].len = e.len;
        idx.table[p].next_hop = e.next_hop;
        idx.probe_sum += probes;
        idx.max_probe = std::max(idx.max_probe, probes);
        if (p < home) ++idx.wrapped;
    }
    return idx;
}

inline void print_build_report(const IpbfIndex& idx, const BuildParams& params) {
    printf("ipBF filters (target %.2f bits/item, filter seed %u):\n", params.bits_per_item, idx.filter_seed);
    printf("  %-6s %13s %5s %5s %5s %12s %10s %10s %10s\n", "filter", "distinct keys", "x", "y", "z",
           "bytes", "bits/item", "fill", "expected");
    for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
        const FilterInfo& fi = idx.info[f];
        const double bits = 64.0 * static_cast<double>(fi.words);
        const double n = static_cast<double>(fi.distinct_keys);
        printf("  %-6s %13zu %5u %5u %5u %12zu %10.2f %9.4f%% %9.4f%%\n", filter_name(f), fi.distinct_keys,
               idx.dims[f].x, idx.dims[f].y, idx.dims[f].z, fi.words * sizeof(uint64_t),
               fi.distinct_keys ? bits / n : 0.0, 100.0 * static_cast<double>(fi.bits_set) / bits,
               100.0 * (1.0 - std::exp(-n / bits)));
    }
    printf("  total filter bytes: %zu (%.2f MiB)\n", idx.filter_bytes(), idx.filter_bytes() / 1048576.0);
    const double cap = static_cast<double>(idx.table.size());
    printf("Hash table (table seed %u): %zu slots x %zu B = %zu bytes (%.2f MiB), load factor %.4f\n",
           idx.table_seed, idx.table.size(), sizeof(TableSlot), idx.table_bytes(), idx.table_bytes() / 1048576.0,
           static_cast<double>(idx.num_entries) / cap);
    printf("  probes to find a stored key: average %.3f, maximum %u\n",
           idx.num_entries ? static_cast<double>(idx.probe_sum) / static_cast<double>(idx.num_entries) : 0.0,
           idx.max_probe);
}
