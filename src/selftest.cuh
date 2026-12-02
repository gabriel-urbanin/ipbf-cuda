#pragma once
// Built-in self-test (`--selftest`): small, hand-written cases with known
// answers, including the corner cases that the synthetic and random workloads
// do not reach. Every lookup is compared three ways: ipBF, trie, brute force.
// Host only.
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "io.cuh"
#include "ipbf.cuh"
#include "ipbf_build.cuh"
#include "lpm_ref.cuh"

struct SelfTest {
    int checks = 0;
    int failures = 0;

    void expect(bool ok, const char* fmt, ...) {
        ++checks;
        if (ok) return;
        ++failures;
        if (failures > 20) return;   // keep the output readable
        va_list ap;
        va_start(ap, fmt);
        fputs("  FAIL: ", stderr);
        vfprintf(stderr, fmt, ap);
        fputc('\n', stderr);
        va_end(ap);
    }
};

// The stats build adds a counter argument to the lookup functions.
template <unsigned FEAT>
inline uint32_t selftest_lookup(const IpbfView& v, uint32_t ip) {
#ifdef IPBF_STATS
    LookupStats st{};
    return ipbf_lookup<FEAT>(v, ip, &st);
#else
    return ipbf_lookup<FEAT>(v, ip);
#endif
}

inline bool selftest_table_find(const IpbfView& v, uint32_t addr, uint32_t len, uint32_t* next_hop) {
#ifdef IPBF_STATS
    LookupStats st{};
    return table_find<IPBF_BASE>(v, addr, len, next_hop, &st);
#else
    return table_find<IPBF_BASE>(v, addr, len, next_hop);
#endif
}

inline uint32_t st_ip(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return (a << 24) | (b << 16) | (c << 8) | d;
}

inline Prefix st_prefix(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t len, uint32_t next_hop) {
    return Prefix{st_ip(a, b, c, d), static_cast<uint8_t>(len), next_hop};
}

struct StExpected {
    uint32_t ip;
    uint32_t next_hop;
};

// --- 1. MurmurHash3_x86_32 against reference vectors ------------------------
inline void selftest_murmur(SelfTest& t) {
    struct Vec {
        unsigned char bytes[8];
        uint32_t n, seed, expected;
    };
    static const Vec vecs[] = {
        {{0}, 0, 0x00000000u, 0x00000000u},
        {{0}, 0, 0x00000001u, 0x514E28B7u},
        {{0}, 0, 0xFFFFFFFFu, 0x81F16F39u},
        {{0xFF, 0xFF, 0xFF, 0xFF}, 4, 0, 0x76293B50u},
        {{0x21, 0x43, 0x65, 0x87}, 4, 0, 0xF55B516Bu},
        {{0x21, 0x43, 0x65, 0x87}, 4, 0x5082EDEEu, 0x2362F9DEu},
        {{0x21, 0x43, 0x65}, 3, 0, 0x7E4A8634u},
        {{0x21, 0x43}, 2, 0, 0xA0F7B07Au},
        {{0x21}, 1, 0, 0x72661CF4u},
        {{0, 0, 0, 0}, 4, 0, 0x2362F9DEu},
        {{0, 0, 0}, 3, 0, 0x85F0B427u},
        {{0, 0}, 2, 0, 0x30F4C306u},
        {{0}, 1, 0, 0x514E28B7u},
        {{'t', 'e', 's', 't'}, 4, 0, 0xBA6BD213u},
        {{'t', 'e', 's', 't'}, 4, 0x9747B28Cu, 0x704B81DCu},
        // 5 to 8 bytes: the key sizes ipBF uses, plus the two-block path.
        {{10, 1, 5, 0, 24}, 5, 42, 0x63894776u},
        {{10, 1, 5, 1, 24}, 5, 42, 0xE40A8C84u},
        {{10, 1, 5, 0, 24}, 5, 43, 0xEDACB26Eu},
        {{1, 2, 3, 4, 5, 6}, 6, 42, 0x0FC78DC9u},
        {{1, 2, 3, 4, 5, 6, 7}, 7, 42, 0xE7831CF2u},
        {{1, 2, 3, 4, 5, 6, 7, 8}, 8, 42, 0x469C56C9u},
        {{1, 2, 3, 4, 5, 6, 7, 8}, 8, 0, 0x0D4B1FBBu},
    };
    for (const Vec& v : vecs) {
        uint64_t packed = 0;
        for (uint32_t i = 0; i < v.n; ++i) packed |= static_cast<uint64_t>(v.bytes[i]) << (8u * i);
        const uint32_t got = murmur3_32(packed, v.n, v.seed);
        t.expect(got == v.expected, "murmur3_32: %u bytes, seed 0x%08X: got 0x%08X, expected 0x%08X",
                 v.n, v.seed, got, v.expected);
    }
    // Stray bytes above the key must not change the hash.
    t.expect(murmur3_32(0xAABBCC0000ull | 0x4321ull, 2, 0) == 0xA0F7B07Au, "murmur3_32 ignores bytes past the key");
}

// --- 2. Filter keys: byte order of the eight filters -------------------------
inline void selftest_keys(SelfTest& t) {
    const uint32_t addr = st_ip(10, 1, 6, 77);
    const uint32_t len = 32;
    static const unsigned char expected[IPBF_NUM_FILTERS][5] = {
        {10, 1, 6, 77, 32}, {1, 6, 77, 32}, {6, 77, 32}, {77, 32},   // F1..F4
        {77, 6, 1, 10, 32}, {6, 1, 10, 32}, {1, 10, 32}, {10, 32},   // R1..R4
    };
    for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
        const uint32_t n = ipbf_key_bytes(f);
        uint64_t want = 0;
        for (uint32_t i = 0; i < n; ++i) want |= static_cast<uint64_t>(expected[f][i]) << (8u * i);
        t.expect(n == 5u - static_cast<uint32_t>(f % 4), "%s: key has %u bytes", filter_name(f), n);
        t.expect(ipbf_filter_key(addr, len, f) == want, "%s: wrong key bytes", filter_name(f));
    }
    // Worked example of docs/LEARNING_GUIDE.md, section 8.
    const uint32_t h = murmur3_32(ipbf_filter_key(st_ip(10, 1, 6, 0), 24, 0), ipbf_key_bytes(0), 42);
    t.expect(h == 1330374382u, "guide example: F1 hash of (10.1.6.0, 24) is %u", h);
    const FilterDims d{3, 5, 7, 0, ipbf_reciprocal(3), ipbf_reciprocal(5), ipbf_reciprocal(7)};
    t.expect(bf3d_word_index(d, h) == 50u && (h & 63u) == 46u, "guide example: F1 word %u, bit %u",
             bf3d_word_index(d, h), h & 63u);
    t.expect(table_home(st_ip(10, 1, 6, 0), 24, 1042, 12) == 9u, "guide example: table home slot");
}

// --- 2b. Remainder by multiplication must equal the remainder by division ---
inline void selftest_fastmod(SelfTest& t) {
    // Divisors the program can use: every filter dimension the prime rule can
    // pick, small values, and table capacities of all sizes.
    std::vector<uint32_t> divisors = odd_primes_up_to(2000);
    for (uint32_t d = 1; d <= 64; ++d) divisors.push_back(d);
    for (uint32_t d : {105u, 1000u, 65535u, 65536u, 65537u, 9291102u, 4890054u, 0x7FFFFFFFu, 0x80000000u,
                       0x80000001u, 0xFFFFFFFEu, 0xFFFFFFFFu})
        divisors.push_back(d);
    uint32_t x = 0x9E3779B9u;
    int bad = 0;
    for (uint32_t d : divisors) {
        const uint32_t m = ipbf_reciprocal(d);
        auto check = [&](uint32_t a) {
            if (ipbf_fastmod(a, d, m) != a % d && ++bad <= 5)
                fprintf(stderr, "  FAIL: fastmod(%u, %u) = %u, expected %u\n", a, d, ipbf_fastmod(a, d, m), a % d);
        };
        for (uint32_t a : {0u, 1u, d - 1u, d, d + 1u, 2u * d - 1u, 2u * d, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu})
            check(a);
        const uint32_t top = 0xFFFFFFFFu / d * d;     // largest multiple of d, and its neighbours
        check(top - 1u); check(top); check(top + 1u);
        for (int i = 0; i < 20000; ++i) {
            x = x * 1664525u + 1013904223u;
            check(x);
        }
    }
    t.expect(bad == 0, "ipbf_fastmod differs from %% in %d case(s)", bad);
}

// --- 3. Prime chooser ---------------------------------------------------------
inline void selftest_primes(SelfTest& t) {
    auto is_prime = [](uint32_t n) {
        if (n < 2) return false;
        for (uint32_t d = 2; static_cast<uint64_t>(d) * d <= n; ++d)
            if (n % d == 0) return false;
        return true;
    };
    Primes3 prev{0, 0, 0};
    // 397 * 401 * 409 = 65,111,573 is the largest triple that fits in 2^26 words.
    for (uint64_t target = 1; target <= 65111573ull; target += 1 + target / 7) {
        Primes3 p{0, 0, 0};
        const bool ok = choose_primes(target, &p);
        t.expect(ok, "choose_primes(%llu) failed", static_cast<unsigned long long>(target));
        if (!ok) continue;
        const uint64_t product = static_cast<uint64_t>(p.x) * p.y * p.z;
        t.expect(is_prime(p.x) && is_prime(p.y) && is_prime(p.z), "choose_primes(%llu): not primes",
                 static_cast<unsigned long long>(target));
        t.expect(p.x % 2 == 1 && p.x < p.y && p.y < p.z, "choose_primes(%llu): not distinct odd increasing",
                 static_cast<unsigned long long>(target));
        t.expect(product >= target && product <= IPBF_MAX_FILTER_WORDS, "choose_primes(%llu): product %llu",
                 static_cast<unsigned long long>(target), static_cast<unsigned long long>(product));
        t.expect(p.x >= prev.x, "choose_primes(%llu): not monotonic", static_cast<unsigned long long>(target));
        prev = p;
    }
    Primes3 p{0, 0, 0};
    t.expect(choose_primes(0, &p) && p.x == 3 && p.y == 5 && p.z == 7, "smallest filter is 3 x 5 x 7");
    t.expect(choose_primes(106, &p) && p.x == 5 && p.y == 7 && p.z == 11, "106 words need 5 x 7 x 11");
    t.expect(!choose_primes((1ull << 26) + 1, &p), "filters above 2^26 words are rejected");
}

// --- 4. Lookup scenarios ------------------------------------------------------

// Queries that probe the edges of every prefix, plus fixed and pseudo-random ones.
inline std::vector<uint32_t> selftest_queries(const std::vector<Prefix>& prefixes,
                                              const std::vector<StExpected>& expected) {
    std::vector<uint32_t> q = {0x00000000u, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x80000000u, st_ip(1, 2, 2, 1)};
    for (const StExpected& e : expected) q.push_back(e.ip);
    for (const Prefix& p : prefixes) {
        const uint32_t first = p.addr;
        const uint32_t last = p.addr | ~prefix_mask(p.len);
        q.push_back(first);
        q.push_back(last);
        q.push_back(first - 1u);       // just outside, below (wraps at 0.0.0.0)
        q.push_back(last + 1u);        // just outside, above (wraps at 255.255.255.255)
        q.push_back(first + (last - first) / 2u);
        for (uint32_t shift = 0; shift < 32; shift += 8) q.push_back(first ^ (1u << shift));  // one octet changed
    }
    uint32_t x = 0x12345678u;          // fixed-seed LCG
    for (int i = 0; i < 4000; ++i) {
        x = x * 1664525u + 1013904223u;
        q.push_back(x);
    }
    return q;
}

// Builds the three implementations for one table and compares them on every query.
// Returns the built index statistics through `built` when requested.
inline void selftest_scenario(SelfTest& t, const char* name, const std::vector<Prefix>& prefixes,
                              const BuildParams& params, const std::vector<StExpected>& expected,
                              IpbfIndex* built = nullptr) {
    const int failures_before = t.failures;
    const LpmTrie trie = build_trie(prefixes);
    ExpansionStats es;
    const std::vector<Entry> entries = expand_prefixes(prefixes, &es);
    const IpbfIndex index = build_index(entries, params);
    const IpbfView view = index.view();

    // No false negatives: every stored entry passes all eight filters and is in the table.
    for (const Entry& e : entries) {
        bool all = true;
        for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
            const uint32_t h = murmur3_32(ipbf_filter_key(e.addr, e.len, f), ipbf_key_bytes(f), view.filter_seed);
            all = all && bf3d_test(view.words, view.dims[f], h);
        }
        uint32_t nh = NO_ROUTE;
        const bool found = selftest_table_find(view, e.addr, e.len, &nh);
        t.expect(all, "%s: entry 0x%08X/%u rejected by a filter", name, e.addr, e.len);
        t.expect(found && nh == e.next_hop, "%s: entry 0x%08X/%u missing from the table", name, e.addr, e.len);
        t.expect(e.len == 8 || e.len == 16 || e.len == 24 || e.len == 32, "%s: entry length %u", name, e.len);
        t.expect((e.addr & ~prefix_mask(e.len)) == 0u, "%s: entry 0x%08X/%u has host bits", name, e.addr, e.len);
    }

    for (const StExpected& e : expected) {
        const uint32_t got = selftest_lookup<IPBF_BASE>(view, e.ip);
        t.expect(got == e.next_hop, "%s: ip 0x%08X: ipBF %u, expected %u", name, e.ip, got, e.next_hop);
    }
    for (uint32_t ip : selftest_queries(prefixes, expected)) {
        const uint32_t a = selftest_lookup<IPBF_BASE>(view, ip);
        const uint32_t b = trie.lookup(ip);
        const uint32_t c = lpm_bruteforce(prefixes, ip);
        t.expect(a == b && b == c, "%s: ip 0x%08X: ipBF %u, trie %u, brute force %u", name, ip, a, b, c);
        // The optimized arithmetic and load paths must give the baseline's answer (host side).
        const uint32_t o = selftest_lookup<IPBF_LDG | IPBF_SMALL | IPBF_FASTMOD>(view, ip);
        t.expect(o == a, "%s: ip 0x%08X: optimized lookup %u, baseline %u", name, ip, o, a);
        // The table-only baseline skips the filters and must still give the exact answer
        // (the table alone decides), with either arithmetic.
        const uint32_t tb = selftest_lookup<IPBF_NOFILTER>(view, ip);
        const uint32_t tf = selftest_lookup<IPBF_NOFILTER | IPBF_FASTMOD>(view, ip);
        t.expect(tb == b && tf == b, "%s: ip 0x%08X: table-only %u / %u, trie %u", name, ip, tb, tf, b);
    }
    printf("  %-34s %4zu prefixes -> %5zu entries  %s\n", name, prefixes.size(), entries.size(),
           t.failures == failures_before ? "ok" : "FAILED");
    if (built) *built = index;
}

inline int run_selftest() {
    SelfTest t;
    printf("Self-test\n");
    selftest_murmur(t);
    selftest_keys(t);
    selftest_fastmod(t);
    selftest_primes(t);
    printf("  hash vectors, filter keys, remainders, prime chooser: %s\n", t.failures == 0 ? "ok" : "FAILED");

    const BuildParams defaults;

    // The toy table of docs/LEARNING_GUIDE.md. The /23 lies inside the /22:
    // both expand to 10.1.6.0/24 and 10.1.7.0/24, and the /23 must win.
    const std::vector<Prefix> toy = {
        st_prefix(10, 0, 0, 0, 8, 100), st_prefix(10, 1, 0, 0, 16, 200),
        st_prefix(10, 1, 4, 0, 22, 300), st_prefix(10, 1, 6, 0, 23, 400),
    };
    const std::vector<StExpected> toy_expected = {
        {st_ip(10, 1, 6, 77), 400},  {st_ip(10, 1, 5, 0), 300},     {st_ip(10, 1, 9, 9), 200},
        {st_ip(10, 200, 1, 1), 100}, {st_ip(11, 2, 3, 4), NO_ROUTE}, {st_ip(10, 1, 7, 255), 400},
        {st_ip(10, 1, 4, 0), 300},   {st_ip(10, 1, 8, 0), 200},     {st_ip(10, 1, 3, 255), 200},
        {st_ip(9, 255, 255, 255), NO_ROUTE},
    };
    IpbfIndex toy_index;
    selftest_scenario(t, "guide toy table", toy, defaults, toy_expected, &toy_index);
    t.expect(toy_index.num_entries == 6 && toy_index.table.size() == 12, "toy table: %zu entries, %zu slots",
             toy_index.num_entries, toy_index.table.size());

    // Same prefixes in the opposite file order: the collision rule must not depend on it.
    selftest_scenario(t, "toy table, reversed order", std::vector<Prefix>(toy.rbegin(), toy.rend()), defaults,
                      toy_expected);

    // Every awkward length, next hop 0 and an ASN above 2^31.
    const std::vector<Prefix> lengths = {
        st_prefix(0, 0, 0, 0, 0, 1),            // default route: 256 /8 entries
        st_prefix(64, 0, 0, 0, 7, 2),           // shorter than /8
        st_prefix(100, 0, 0, 0, 9, 3),
        st_prefix(200, 1, 2, 128, 25, 4),
        st_prefix(200, 1, 2, 254, 31, 5),
        st_prefix(200, 1, 2, 255, 32, 6),
        st_prefix(8, 8, 8, 0, 24, 0),           // next hop 0 is a valid value
        st_prefix(9, 9, 9, 0, 24, 4000000000u), // does not fit a signed 32-bit integer
    };
    const std::vector<StExpected> lengths_expected = {
        {st_ip(1, 2, 3, 4), 1},       {st_ip(65, 255, 255, 255), 2}, {st_ip(66, 0, 0, 0), 1},
        {st_ip(100, 127, 255, 255), 3}, {st_ip(100, 128, 0, 0), 1},  {st_ip(200, 1, 2, 127), 1},
        {st_ip(200, 1, 2, 128), 4},   {st_ip(200, 1, 2, 253), 4},    {st_ip(200, 1, 2, 254), 5},
        {st_ip(200, 1, 2, 255), 6},   {st_ip(8, 8, 8, 8), 0},        {st_ip(9, 9, 9, 9), 4000000000u},
        {st_ip(255, 255, 255, 255), 1},
    };
    selftest_scenario(t, "lengths /0 /7 /9 /25 /31 /32", lengths, defaults, lengths_expected);

    // The length byte in the key: 10.0.0.0/24 must not answer for 10.0.1.5,
    // whose /16 and /8 keys have the same address 10.0.0.0.
    selftest_scenario(t, "zero-octet aliasing", {st_prefix(10, 0, 0, 0, 24, 7)}, defaults,
                      {{st_ip(10, 0, 0, 5), 7}, {st_ip(10, 0, 1, 5), NO_ROUTE}, {st_ip(10, 1, 0, 0), NO_ROUTE},
                       {st_ip(10, 0, 0, 0), 7}});

    selftest_scenario(t, "empty table", {}, defaults, {{st_ip(1, 2, 3, 4), NO_ROUTE}, {0u, NO_ROUTE}});
    selftest_scenario(t, "single /32", {st_prefix(255, 255, 255, 255, 32, 9)}, defaults,
                      {{0xFFFFFFFFu, 9}, {0xFFFFFFFEu, NO_ROUTE}});

    // Saturated filters: one word per filter, so nearly every key passes and
    // the hash table alone has to give the right answer.
    BuildParams saturated;
    for (int f = 0; f < IPBF_NUM_FILTERS; ++f) {
        saturated.dims_given[f] = true;
        saturated.dims[f] = Primes3{1, 1, 1};
    }
    selftest_scenario(t, "saturated filters (table decides)", lengths, saturated, lengths_expected);

    // Other seeds and a fractional bits-per-item value.
    BuildParams other;
    other.filter_seed = 7;
    other.table_seed = 99;
    other.bits_per_item = 0.5;
    selftest_scenario(t, "other seeds, c = 0.5", lengths, other, lengths_expected);

    // Nearly full table: long probe chains, and at least one that wraps around
    // the last slot. Table seeds are tried until a build wraps.
    bool wrapped = false;
    for (uint32_t seed = 1; seed <= 64 && !wrapped; ++seed) {
        BuildParams full;
        full.load_factor = 0.97;
        full.table_seed = seed;
        const IpbfIndex probe = build_index(expand_prefixes(lengths), full);
        if (probe.wrapped == 0) continue;
        wrapped = true;
        selftest_scenario(t, "load factor 0.97, probe wraps", lengths, full, lengths_expected);
    }
    t.expect(wrapped, "no table seed produced a wrap-around probe");

    // The same address stored at all four lengths with different next hops:
    // X.0.0.0/8, /16, /24 and /32. With saturated filters and a nearly full
    // table, entries that differ only in length sit in the same probe chains,
    // so the table must compare the length as well as the address.
    std::vector<Prefix> same_addr;
    std::vector<StExpected> same_addr_expected;
    for (uint32_t x = 1; x <= 200; ++x) {
        for (uint32_t len = 8; len <= 32; len += 8) same_addr.push_back(st_prefix(x, 0, 0, 0, len, x * 10 + len / 8));
        same_addr_expected.push_back({st_ip(x, 0, 0, 0), x * 10 + 4});   // the /32
        same_addr_expected.push_back({st_ip(x, 0, 0, 1), x * 10 + 3});   // the /24
        same_addr_expected.push_back({st_ip(x, 0, 1, 0), x * 10 + 2});   // the /16
        same_addr_expected.push_back({st_ip(x, 1, 0, 0), x * 10 + 1});   // the /8
    }
    BuildParams crowded = saturated;
    crowded.load_factor = 0.97;
    selftest_scenario(t, "same address at four lengths", same_addr, crowded, same_addr_expected);
    selftest_scenario(t, "same address, default parameters", same_addr, defaults, same_addr_expected);

    printf("Self-test: %d checks, %d failure(s)\n", t.checks, t.failures);
    return t.failures == 0 ? 0 : 1;
}
