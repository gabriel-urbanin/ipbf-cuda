#pragma once
// Readers for the files produced by the scripts in scripts/.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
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

inline bool parse_ipv4(const std::string& s, uint32_t& out) {
    unsigned a, b, c, d;
    if (sscanf(s.c_str(), "%u.%u.%u.%u", &a, &b, &c, &d) != 4) return false;
    if (a > 255 || b > 255 || c > 255 || d > 255) return false;
    out = (a << 24) | (b << 16) | (c << 8) | d;
    return true;
}

// Format: one "a.b.c.d/len next_hop" per line (produced by extract_prefixes.sh)
inline std::vector<Prefix> load_prefixes(const char* path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "Could not open %s\n", path); exit(1); }
    std::vector<Prefix> v;
    std::string cidr;
    uint32_t nh;
    while (f >> cidr >> nh) {
        auto slash = cidr.find('/');
        if (slash == std::string::npos) continue;
        Prefix p;
        if (!parse_ipv4(cidr.substr(0, slash), p.addr)) continue;
        p.len = static_cast<uint8_t>(std::stoi(cidr.substr(slash + 1)));
        p.next_hop = nh;
        v.push_back(p);
    }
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
