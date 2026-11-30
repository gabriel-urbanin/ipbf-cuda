#pragma once
// Readers for the files produced by the scripts in scripts/.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

// Output value for a query with no matching prefix (decision D6). ASN 4294967295
// is reserved (RFC 7300) and never a real origin; 0 is not safe because
// extract_prefixes.sh emits origin 0 when the AS path is empty.
constexpr uint32_t NO_ROUTE = 0xFFFFFFFFu;

struct Prefix {
    uint32_t addr;     // network address, host byte order
    uint8_t  len;      // 0..32
    uint32_t next_hop; // next-hop index/ID (here: origin ASN)
};

// Network mask of a /len prefix. Shifting a 32-bit value by 32 is undefined,
// hence the special case for len 0.
inline uint32_t prefix_mask(uint32_t len) {
    return len == 0u ? 0u : 0xFFFFFFFFu << (32u - len);
}

// What load_prefixes had to fix or drop.
struct LoadStats {
    size_t lines = 0;              // non-blank lines read
    size_t malformed = 0;          // dropped: not "a.b.c.d/len next_hop", or out of range
    size_t reserved_next_hop = 0;  // dropped: next hop equal to NO_ROUTE
    size_t host_bits_fixed = 0;    // kept, with the bits after the prefix cleared
    size_t duplicates = 0;         // dropped: same prefix seen before (first one wins)
};

// Format: one "a.b.c.d/len next_hop" per line (produced by extract_prefixes.sh).
// The result is normalized: host bits cleared and no repeated prefix, so that
// the ipBF build and the ground truth start from the same clean table.
inline std::vector<Prefix> load_prefixes(const char* path, LoadStats* stats = nullptr) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "Could not open %s\n", path); exit(1); }
    std::vector<Prefix> v;
    std::unordered_set<uint64_t> seen;
    LoadStats st;
    std::string line;
    while (std::getline(f, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        ++st.lines;
        unsigned a, b, c, d, len;
        unsigned long long nh;
        if (sscanf(line.c_str(), "%u.%u.%u.%u/%u %llu", &a, &b, &c, &d, &len, &nh) != 6 ||
            a > 255 || b > 255 || c > 255 || d > 255 || len > 32 || nh > 0xFFFFFFFFull) {
            ++st.malformed;
            continue;
        }
        if (nh == NO_ROUTE) { ++st.reserved_next_hop; continue; }
        const uint32_t raw = (a << 24) | (b << 16) | (c << 8) | d;
        const uint32_t addr = raw & prefix_mask(len);
        if (addr != raw) ++st.host_bits_fixed;
        if (!seen.insert((static_cast<uint64_t>(addr) << 8) | len).second) {
            ++st.duplicates;
            continue;
        }
        v.push_back(Prefix{addr, static_cast<uint8_t>(len), static_cast<uint32_t>(nh)});
    }
    if (st.malformed || st.reserved_next_hop || st.host_bits_fixed || st.duplicates) {
        fprintf(stderr,
                "warning: %s: %zu malformed line(s) dropped, %zu with reserved next hop dropped, "
                "%zu with host bits cleared, %zu duplicate(s) dropped\n",
                path, st.malformed, st.reserved_next_hop, st.host_bits_fixed, st.duplicates);
    }
    if (stats) *stats = st;
    return v;
}

// Format: binary, sequence of little-endian uint32 (produced by pcap_to_queries.py)
inline std::vector<uint32_t> load_queries(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Could not open %s\n", path); exit(1); }
    std::streamsize sz = f.tellg();
    f.seekg(0);
    std::vector<uint32_t> v(sz / sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(uint32_t));
    return v;
}
