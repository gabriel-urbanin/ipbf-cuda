#pragma once
// ipBF lookup code shared by the serial version and the CUDA kernels:
// filter keys, 3D Bloom filter indexing, hash-table probe and the 4-round
// longest prefix match. See docs/ipBF.md (sections 1, 2 and decisions D1-D10).
//
// Everything here is __host__ __device__ and only reads through an IpbfView,
// so the CPU and the GPU run the same code over the same memory layout.
//
// The lookup functions are templates on a set of feature flags (FEAT). Each
// flag switches on one optimization of the roadmap, decided at compile time,
// so every version stays in the binary and a version is exactly "the baseline
// plus these changes". None of the optimization flags changes which tests a
// query goes through (decision D9). The serial version and the v1 kernel use
// IPBF_BASE. IPBF_NOFILTER is the one exception, and it is a baseline for
// comparison, not a version of ipBF.
#include <cstdint>
#include "io.cuh"       // NO_ROUTE
#include "murmur3.cuh"

constexpr int IPBF_NUM_FILTERS = 8;  // 0..3 = F1..F4 (forward), 4..7 = R1..R4 (reverse)
constexpr int IPBF_NUM_ROUNDS  = 4;  // round r tests length 32 - 8r: /32, /24, /16, /8

constexpr unsigned IPBF_BASE    = 0u;  // v0 and v1
constexpr unsigned IPBF_LDG     = 1u;  // v2: read-only loads (__ldg) for filter words and table slots
constexpr unsigned IPBF_SMALL   = 2u;  // v3a: F4 and R4 are read from IpbfView::small when it is set
constexpr unsigned IPBF_FASTMOD = 4u;  // v3b: remainders by multiplication instead of division
// Not an optimization of ipBF but an ablation baseline (decision D11): the
// filter tests are left out and every round probes the hash table directly.
// It exists to measure what the filters cost or save; v1 to v5 never set it.
constexpr unsigned IPBF_NOFILTER = 8u;

// One 3D Bloom filter: x*y*z words of 64 bits, stored x-major starting at
// word `offset` of the buffer that holds all eight filters. mx, my, mz are
// the reciprocals used by ipbf_fastmod.
struct FilterDims {
    uint32_t x, y, z;
    uint32_t offset;
    uint32_t mx, my, mz;
};

// Hash-table slot (decision D7). len == 0 marks an empty slot.
// IPBF_SLOT_BYTES=16 adds padding so that a slot never straddles a 32-byte
// memory sector (the layout variant measured in v2).
#ifndef IPBF_SLOT_BYTES
#define IPBF_SLOT_BYTES 12
#endif
struct TableSlot {
    uint32_t addr;
    uint32_t len;
    uint32_t next_hop;
#if IPBF_SLOT_BYTES == 16
    uint32_t pad;
#endif
};
static_assert(sizeof(TableSlot) == IPBF_SLOT_BYTES, "IPBF_SLOT_BYTES must be 12 or 16");

// Read-only view of a built index. Plain data, so it can be passed by value
// to a kernel once `words` and `table` point to device memory.
struct IpbfView {
    const uint64_t*  words;     // the eight filters, back to back
    const TableSlot* table;     // `capacity` slots
    const uint64_t*  small;     // copy of F4 then R4 in fast memory, or nullptr (IPBF_SMALL)
    FilterDims       dims[IPBF_NUM_FILTERS];
    uint32_t         small_base[2];  // first word of F4 and of R4 inside `small`
    uint32_t         capacity;
    uint32_t         capacity_m;     // reciprocal of capacity for ipbf_fastmod
    uint32_t         filter_seed;    // one seed for all eight filters (D2)
    uint32_t         table_seed;     // different seed for the table slot
};

// In-lookup software counters (docs/MEASUREMENT.md section 5). They exist only
// in the -DIPBF_STATS build, so the timed build is not affected.
#ifdef IPBF_STATS
constexpr int IPBF_NUM_STAGES = IPBF_NUM_FILTERS + 1;   // the eight filter tests, then the table probe

// All fields are 64-bit so the struct can be handled as an array of words
// (the kernel zeroes and flushes it that way).
struct LookupStats {
    uint64_t filters_tested[IPBF_NUM_ROUNDS][IPBF_NUM_FILTERS];  // lookups that reached each filter
    uint64_t exit_level[IPBF_NUM_ROUNDS][IPBF_NUM_FILTERS + 1];  // rejected at filter f, or [8] = passed all
    uint64_t rounds[IPBF_NUM_ROUNDS + 1];                        // round that confirmed, or [4] = no route
    uint64_t filter_passes;                                      // rounds where all eight filters said yes
    uint64_t rounds_run[IPBF_NUM_ROUNDS];                        // lookups that started each round
    uint64_t table_lookups[IPBF_NUM_ROUNDS];                     // table searches made in each round
    uint64_t table_probes;                                       // slots read
    uint64_t table_hits;                                         // confirmed matches
    // Divergence, GPU only (stay zero on the CPU). At each stage of each round:
    // active_lanes sums the number of active threads of every warp that got
    // there, warp_visits counts those warps. Their ratio is the average
    // number of active lanes, out of 32.
    uint64_t active_lanes[IPBF_NUM_ROUNDS][IPBF_NUM_STAGES];
    uint64_t warp_visits[IPBF_NUM_ROUNDS][IPBF_NUM_STAGES];
    // CPU only (stays zero on the GPU): distinct 32-byte memory sectors touched
    // by the table searches. It is a property of the lookups, not of where they
    // run, and counting it inside the kernel changed how the compiler laid out
    // the search loop, which changed the divergence being measured.
    uint64_t table_sectors;
};

// On the GPU all threads of a block count into one LookupStats in shared
// memory, so the increment has to be atomic. On the CPU it is a plain add.
IPBF_HD inline void ipbf_stat_add(uint64_t* counter, uint64_t value) {
#ifdef __CUDA_ARCH__
    atomicAdd(reinterpret_cast<unsigned long long*>(counter), static_cast<unsigned long long>(value));
#else
    *counter += value;
#endif
}

// Divergence probe. __activemask() has one bit per thread of the warp that is
// executing this instruction right now. The warp is counted once, by its
// first active lane (blocks are one-dimensional, so the lane is threadIdx.x % 32).
IPBF_HD inline void ipbf_stat_lanes(LookupStats* st, int round, int stage) {
#ifdef __CUDA_ARCH__
    const unsigned mask = __activemask();
    if ((threadIdx.x & 31u) == static_cast<unsigned>(__ffs(static_cast<int>(mask)) - 1)) {
        ipbf_stat_add(&st->active_lanes[round][stage], static_cast<uint64_t>(__popc(mask)));
        ipbf_stat_add(&st->warp_visits[round][stage], 1);
    }
#else
    (void)st; (void)round; (void)stage;
#endif
}

#define IPBF_STATS_PARAM , LookupStats* st
#define IPBF_STATS_ARG   , st
#define IPBF_COUNT(counter)      ipbf_stat_add(&(st->counter), 1)
#define IPBF_LANES(round, stage) ipbf_stat_lanes(st, round, stage)
#else
#define IPBF_STATS_PARAM
#define IPBF_STATS_ARG
#define IPBF_COUNT(counter)      ((void)0)
#define IPBF_LANES(round, stage) ((void)0)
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

// ---------------------------------------------------------------------------
// Remainder without division (IPBF_FASTMOD)
// ---------------------------------------------------------------------------

// High 32 bits of the 64-bit product a * b.
IPBF_HD inline uint32_t ipbf_mulhi32(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
    return __umulhi(a, b);
#else
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32);
#endif
}

// Reciprocal of a divisor for ipbf_fastmod: floor(2^32 / d). For d == 1 the
// exact value does not fit in 32 bits; 2^32 - 1 works there as well.
inline uint32_t ipbf_reciprocal(uint32_t d) {
    return d <= 1u ? 0xFFFFFFFFu : static_cast<uint32_t>(0x100000000ull / d);
}

// a % d for any 32-bit a, with m = ipbf_reciprocal(d). The estimated quotient
// mulhi(a, m) is the true quotient or one less, never more, so the estimated
// remainder is in [0, 2d) and one conditional subtraction makes it exact.
// Two multiplications instead of a division by a run-time divisor.
IPBF_HD inline uint32_t ipbf_fastmod(uint32_t a, uint32_t d, uint32_t m) {
    const uint32_t r = a - ipbf_mulhi32(a, m) * d;
    return r >= d ? r - d : r;
}

// ---------------------------------------------------------------------------
// 3D Bloom filter
// ---------------------------------------------------------------------------

// Word index of hash h inside one filter: B[i][j][k] with i = h % x, j = h % y, k = h % z.
template <unsigned FEAT>
IPBF_HD inline uint32_t bf3d_local_index(const FilterDims& d, uint32_t h) {
    if (FEAT & IPBF_FASTMOD)
        return (ipbf_fastmod(h, d.x, d.mx) * d.y + ipbf_fastmod(h, d.y, d.my)) * d.z + ipbf_fastmod(h, d.z, d.mz);
    return ((h % d.x) * d.y + (h % d.y)) * d.z + (h % d.z);
}

// Flat word index in the buffer of all filters (baseline arithmetic; used by the build).
IPBF_HD inline uint32_t bf3d_word_index(const FilterDims& d, uint32_t h) {
    return d.offset + bf3d_local_index<IPBF_BASE>(d, h);
}

// Bit test (erratum E1: the conventional test, not the paper's eq. 2). rho = h % 64.
IPBF_HD inline bool bf3d_test(const uint64_t* words, const FilterDims& d, uint32_t h) {
    return ((words[bf3d_word_index(d, h)] >> (h & 63u)) & 1u) != 0u;
}

// Build-time only (the filters are built on the CPU).
inline void bf3d_set(uint64_t* words, const FilterDims& d, uint32_t h) {
    words[bf3d_word_index(d, h)] |= 1ull << (h & 63u);
}

// One 64-bit word of the global filter buffer. With IPBF_LDG the kernel uses
// a read-only load, which tells the compiler the data cannot change under it.
template <unsigned FEAT>
IPBF_HD inline uint64_t ipbf_load_word(const uint64_t* words, uint32_t index) {
#ifdef __CUDA_ARCH__
    if (FEAT & IPBF_LDG) return __ldg(reinterpret_cast<const unsigned long long*>(words) + index);
#endif
    return words[index];
}

template <unsigned FEAT>
IPBF_HD inline uint32_t ipbf_load_u32(const uint32_t* p) {
#ifdef __CUDA_ARCH__
    if (FEAT & IPBF_LDG) return __ldg(p);
#endif
    return *p;
}

// Does filter f say "maybe" for the entry (addr, len)? One hash, one word read.
template <unsigned FEAT>
IPBF_HD inline bool ipbf_filter_pass(const IpbfView& v, uint32_t addr, uint32_t len, int f) {
    const uint32_t h = murmur3_32(ipbf_filter_key(addr, len, f), ipbf_key_bytes(f), v.filter_seed);
    const FilterDims& d = v.dims[f];
    const uint32_t local = bf3d_local_index<FEAT>(d, h);
    uint64_t word;
    if ((FEAT & IPBF_SMALL) && (f & 3) == 3 && v.small != nullptr)
        word = v.small[v.small_base[f >> 2] + local];   // F4 or R4 from fast memory
    else
        word = ipbf_load_word<FEAT>(v.words, d.offset + local);
    return ((word >> (h & 63u)) & 1u) != 0u;
}

// ---------------------------------------------------------------------------
// Hash table
// ---------------------------------------------------------------------------

// Hash of the key (addr, len): Murmur over the bytes o1 o2 o3 o4 len (D8).
IPBF_HD inline uint32_t table_hash(uint32_t addr, uint32_t len, uint32_t seed) {
    const uint64_t key = static_cast<uint64_t>(ipbf_bswap32(addr)) | (static_cast<uint64_t>(len) << 32);
    return murmur3_32(key, 5u, seed);
}

// Home slot of the key (baseline arithmetic; used by the build).
IPBF_HD inline uint32_t table_home(uint32_t addr, uint32_t len, uint32_t seed, uint32_t capacity) {
    return table_hash(addr, len, seed) % capacity;
}

// Counts, in the instrumented CPU run, the 32-byte memory sectors that one
// table search touches. Slots visited by linear probing are neighbours, so
// several of them usually share a sector: sectors, not slots, are what the
// memory system has to fetch. Only the bytes actually read are counted (len
// always, addr when the length matches, next_hop on a hit). Host code only:
// see LookupStats::table_sectors.
#if defined(IPBF_STATS) && !defined(__CUDA_ARCH__)
struct TableSectorSpan {
    uint32_t lo = 0xFFFFFFFFu, hi = 0;
    void touch(uint32_t slot, uint32_t byte) {
        const uint32_t sector = (slot * static_cast<uint32_t>(sizeof(TableSlot)) + byte) / 32u;
        if (sector < lo) lo = sector;
        if (sector > hi) hi = sector;
    }
    // Adds the sectors seen so far to the counter and starts over (end of the
    // search, or the probe wrapping around to slot 0).
    void flush(LookupStats* st) {
        if (lo <= hi) st->table_sectors += hi - lo + 1u;
        lo = 0xFFFFFFFFu;
        hi = 0;
    }
};
#define IPBF_SECTOR(expr) (expr)
#else
#define IPBF_SECTOR(expr) ((void)0)
#endif

// Linear probing with wrap-around (D4). The table always has at least one
// empty slot, so the walk ends. Returns true and the next hop on a match.
template <unsigned FEAT>
IPBF_HD inline bool table_find(const IpbfView& v, uint32_t addr, uint32_t len,
                               uint32_t* next_hop IPBF_STATS_PARAM) {
    const uint32_t h = table_hash(addr, len, v.table_seed);
    uint32_t p = (FEAT & IPBF_FASTMOD) ? ipbf_fastmod(h, v.capacity, v.capacity_m) : h % v.capacity;
#if defined(IPBF_STATS) && !defined(__CUDA_ARCH__)
    TableSectorSpan span;
#endif
    for (;;) {
        const uint32_t* slot = reinterpret_cast<const uint32_t*>(v.table + p);   // addr, len, next_hop
        const uint32_t slot_len = ipbf_load_u32<FEAT>(slot + 1);
        IPBF_COUNT(table_probes);
        IPBF_SECTOR(span.touch(p, 4u));
        if (slot_len == 0u) {
            IPBF_SECTOR(span.flush(st));
            return false;
        }
        if (slot_len == len) {
            IPBF_SECTOR(span.touch(p, 0u));
            if (ipbf_load_u32<FEAT>(slot) == addr) {
                *next_hop = ipbf_load_u32<FEAT>(slot + 2);
                IPBF_SECTOR(span.touch(p, 8u));
                IPBF_SECTOR(span.flush(st));
                return true;
            }
        }
        if (++p == v.capacity) {
            p = 0u;
            IPBF_SECTOR(span.flush(st));
        }
    }
}

// ---------------------------------------------------------------------------
// Lookup
// ---------------------------------------------------------------------------

// Key of round r for an address: length 32 - 8r, and the address with the
// octets after that length zeroed.
IPBF_HD inline uint32_t ipbf_round_len(int r) {
    return 32u - 8u * static_cast<uint32_t>(r);
}
IPBF_HD inline uint32_t ipbf_round_addr(uint32_t ip, int r) {
    return ip & (0xFFFFFFFFu << (8u * static_cast<uint32_t>(r)));
}

// Longest prefix match by prefix expansion (D1(b)): up to four rounds, from
// /32 down to /8. Each round runs the forward chain F1..F4 and then the
// reverse chain R1..R4, stopping at the first "no". Only when all eight
// filters say "yes" is the hash table probed; a table miss there is a filter
// false positive and the next round runs.
//
// With IPBF_NOFILTER the filter chains are skipped and every round goes
// straight to the table: same rounds, same keys, same table and table_find.
// The answer is the same, because the table alone decides; a round is run
// until the first table hit in both variants.
template <unsigned FEAT>
IPBF_HD inline uint32_t ipbf_lookup(const IpbfView& v, uint32_t ip IPBF_STATS_PARAM) {
    for (int r = 0; r < IPBF_NUM_ROUNDS; ++r) {
        const uint32_t len  = ipbf_round_len(r);
        const uint32_t addr = ipbf_round_addr(ip, r);
        IPBF_COUNT(rounds_run[r]);

        if (!(FEAT & IPBF_NOFILTER)) {
            int f = 0;
            for (; f < IPBF_NUM_FILTERS; ++f) {
                IPBF_COUNT(filters_tested[r][f]);
                IPBF_LANES(r, f);
                if (!ipbf_filter_pass<FEAT>(v, addr, len, f)) break;
            }
            IPBF_COUNT(exit_level[r][f]);
            if (f < IPBF_NUM_FILTERS) continue;
            IPBF_COUNT(filter_passes);
        }

        IPBF_COUNT(table_lookups[r]);
        IPBF_LANES(r, IPBF_NUM_FILTERS);
        uint32_t next_hop;
        if (table_find<FEAT>(v, addr, len, &next_hop IPBF_STATS_ARG)) {
            IPBF_COUNT(table_hits);
            IPBF_COUNT(rounds[r]);
            return next_hop;
        }
    }
    IPBF_COUNT(rounds[IPBF_NUM_ROUNDS]);
    return NO_ROUTE;
}
