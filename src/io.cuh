#pragma once
// Leitura dos arquivos gerados pelos scripts em scripts/.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

struct Prefix {
    uint32_t addr;     // endereço de rede, host order
    uint8_t  len;      // 0..32
    uint32_t next_hop; // índice/ID do próximo salto (aqui: ASN de origem)
};

static inline bool parse_ipv4(const std::string& s, uint32_t& out) {
    unsigned a, b, c, d;
    if (sscanf(s.c_str(), "%u.%u.%u.%u", &a, &b, &c, &d) != 4) return false;
    if (a > 255 || b > 255 || c > 255 || d > 255) return false;
    out = (a << 24) | (b << 16) | (c << 8) | d;
    return true;
}

// Formato: "a.b.c.d/len next_hop" por linha (gerado por extract_prefixes.sh)
static std::vector<Prefix> load_prefixes(const char* path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "Não abriu %s\n", path); exit(1); }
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

// Formato: binário, sequência de uint32 little-endian (gerado por pcap_to_queries.py)
static std::vector<uint32_t> load_queries(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Não abriu %s\n", path); exit(1); }
    std::streamsize sz = f.tellg();
    f.seekg(0);
    std::vector<uint32_t> v(sz / sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(uint32_t));
    return v;
}
