#pragma once
// ipBF lookup code shared by the serial version and the CUDA kernels:
// filter keys, 3D Bloom filter indexing, hash-table probe and the 4-round
// longest prefix match. See docs/ipBF.md (sections 1, 2 and decisions D1-D8).
//
// Everything here is __host__ __device__ and only reads through an IpbfView,
// so the CPU and the GPU run the same code over the same memory layout.
#include <cstdint>
#include "io.cuh"       // NO_ROUTE
#include "murmur3.cuh"

constexpr int IPBF_NUM_FILTERS = 8;  // 0..3 = F1..F4 (forward), 4..7 = R1..R4 (reverse)
constexpr int IPBF_NUM_ROUNDS  = 4;  // round r tests length 32 - 8r: /32, /24, /16, /8

// One 3D Bloom filter: x*y*z words of 64 bits, stored x-major starting at
// word `offset` of the buffer that holds all eight filters.
struct FilterDims {
    uint32_t x, y, z;
    uint32_t offset;
};

// Hash-table slot (decision D7). len == 0 marks an empty slot.
struct TableSlot {
    uint32_t addr;
    uint32_t len;
    uint32_t next_hop;
};

// Read-only view of a built index. Plain data, so it can be passed by value
// to a kernel once `words` and `table` point to device memory.
struct IpbfView {
    const uint64_t*  words;     // the eight filters, back to back
    const TableSlot* table;     // `capacity` slots
    FilterDims       dims[IPBF_NUM_FILTERS];
    uint32_t         capacity;
    uint32_t         filter_seed;  // one seed for all eight filters (D2)
    uint32_t         table_seed;   // different seed for the table slot
};

// In-lookup software counters (docs/MEASUREMENT.md section 5). They exist only
// in the -DIPBF_STATS build, so the timed build is not affected.
#ifdef IPBF_STATS
struct LookupStats {
    uint64_t filters_tested[IPBF_NUM_ROUNDS][IPBF_NUM_FILTERS];  // lookups that reached each filter
    uint64_t exit_level[IPBF_NUM_ROUNDS][IPBF_NUM_FILTERS + 1];  // rejected at filter f, or [8] = passed all
    uint64_t rounds[IPBF_NUM_ROUNDS + 1];                        // round that confirmed, or [4] = no route
    uint64_t filter_passes;                                      // rounds where all eight filters said yes
    uint64_t table_probes;                                       // slots read
    uint64_t table_hits;                                         // confirmed matches
};
#define IPBF_STATS_PARAM , LookupStats* st
#define IPBF_STATS_ARG   , st
#define IPBF_COUNT(expr) (expr)
#else
#define IPBF_STATS_PARAM
#define IPBF_STATS_ARG
#define IPBF_COUNT(expr) ((void)0)
#endif

IPBF_HD inline uint32_t ipbf_bswap32(uint32_t v) {
    return (v >> 24) | ((v >> 8) & 0x0000FF00u) | ((v << 8) & 0x00FF0000u) | (v << 24);
}

// Number of bytes hashed for filter f: 4, 3, 2 or 1 octets plus the length byte.
IPBF_HD inline uint32_t ipbf_key_bytes(int f) {
    return 5u - static_cast<uint32_t>(f & 3);
}

// Key of filter f for the entry (addr, len), packed for murmur3_32.
// With addr = o1.o2.o3.o4 the byte strings are:
//   F1: o1 o2 o3 o4 len    R1: o4 o3 o2 o1 len
//   F2: o2 o3 o4 len       R2: o3 o2 o1 len
//   F3: o3 o4 len          R3: o2 o1 len
//   F4: o4 len             R4: o1 len
IPBF_HD inline uint64_t ipbf_filter_key(uint32_t addr, uint32_t len, int f) {
    const uint32_t level = static_cast<uint32_t>(f & 3);            // octets dropped from the front
    const uint32_t src = (f < 4) ? ipbf_bswap32(addr) : addr;       // first hashed octet in the low byte
    const uint32_t octets = src >> (8u * level);
    return static_cast<uint64_t>(octets) | (static_cast<uint64_t>(len) << (8u * (4u - level)));
}

// Flat word index of hash h in a filter: B[i][j][k] with i = h % x, j = h % y, k = h % z.
IPBF_HD inline uint32_t bf3d_word_index(const FilterDims& d, uint32_t h) {
    return d.offset + ((h % d.x) * d.y + (h % d.y)) * d.z + (h % d.z);
}

// Bit test (erratum E1: the conventional test, not the paper's eq. 2). rho = h % 64.
IPBF_HD inline bool bf3d_test(const uint64_t* words, const FilterDims& d, uint32_t h) {
    return ((words[bf3d_word_index(d, h)] >> (h & 63u)) & 1u) != 0u;
}

// Build-time only (the filters are built on the CPU).
inline void bf3d_set(uint64_t* words, const FilterDims& d, uint32_t h) {
    words[bf3d_word_index(d, h)] |= 1ull << (h & 63u);
}

// Home slot of the key (addr, len): Murmur over the bytes o1 o2 o3 o4 len (D8).
IPBF_HD inline uint32_t table_home(uint32_t addr, uint32_t len, uint32_t seed, uint32_t capacity) {
    const uint64_t key = static_cast<uint64_t>(ipbf_bswap32(addr)) | (static_cast<uint64_t>(len) << 32);
    return murmur3_32(key, 5u, seed) % capacity;
}

// Linear probing with wrap-around (D4). The table always has at least one
// empty slot, so the walk ends. Returns true and the next hop on a match.
IPBF_HD inline bool table_find(const IpbfView& v, uint32_t addr, uint32_t len,
                               uint32_t* next_hop IPBF_STATS_PARAM) {
    uint32_t p = table_home(addr, len, v.table_seed, v.capacity);
    for (;;) {
        const TableSlot s = v.table[p];
        IPBF_COUNT(st->table_probes++);
        if (s.len == 0u) return false;
        if (s.addr == addr && s.len == len) {
            *next_hop = s.next_hop;
            return true;
        }
        if (++p == v.capacity) p = 0u;
    }
}

// Longest prefix match by prefix expansion (D1(b)): up to four rounds, from
// /32 down to /8. Each round runs the forward chain F1..F4 and then the
// reverse chain R1..R4, stopping at the first "no". Only when all eight
// filters say "yes" is the hash table probed; a table miss there is a filter
// false positive and the next round runs.
IPBF_HD inline uint32_t ipbf_lookup(const IpbfView& v, uint32_t ip IPBF_STATS_PARAM) {
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        const uint32_t len  = 32u - 8u * static_cast<uint32_t>(r);
        const uint32_t addr = ip & (0xFFFFFFFFu << (8u * static_cast<uint32_t>(r)));

        int f = 0;
        for (; f < IPBF_NUM_FILTERS; ++f) {
            IPBF_COUNT(st->filters_tested[r][f]++);
            const uint32_t h = murmur3_32(ipbf_filter_key(addr, len, f), ipbf_key_bytes(f), v.filter_seed);
            if (!bf3d_test(v.words, v.dims[f], h)) break;
        }
        IPBF_COUNT(st->exit_level[r][f]++);
        if (f < IPBF_NUM_FILTERS) continue;

        IPBF_COUNT(st->filter_passes++);
        uint32_t next_hop;
        if (table_find(v, addr, len, &next_hop IPBF_STATS_ARG)) {
            IPBF_COUNT(st->table_hits++);
            IPBF_COUNT(st->rounds[r]++);
            return next_hop;
        }
    }
    IPBF_COUNT(st->rounds[IPBF_NUM_ROUNDS]++);
    return NO_ROUTE;
}
