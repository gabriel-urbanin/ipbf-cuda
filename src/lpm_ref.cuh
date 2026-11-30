#pragma once
// Ground truth: exact longest prefix match over the ORIGINAL prefixes
// (decision D5). It deliberately shares no code with the ipBF path: no hash,
// no prefix expansion, no octet logic. That way it also checks the expansion
// and the "longest original prefix wins" rule. Host only.
#include <cstdint>
#include <vector>
#include "io.cuh"

// Binary trie: one level per address bit, starting at the top bit. A prefix of
// length L is the node reached after L steps from the root.
struct LpmTrie {
    struct Node {
        uint32_t child[2];   // index into `nodes`, 0 = no child (the root is never a child)
        uint32_t next_hop;   // NO_ROUTE = no prefix ends at this node
    };
    std::vector<Node> nodes;

    LpmTrie() : nodes(1, Node{{0u, 0u}, NO_ROUTE}) {}

    void insert(uint32_t addr, uint32_t len, uint32_t next_hop) {
        uint32_t n = 0;
        for (uint32_t depth = 0; depth < len; ++depth) {
            const uint32_t bit = (addr >> (31u - depth)) & 1u;
            if (nodes[n].child[bit] == 0u) {
                const uint32_t created = static_cast<uint32_t>(nodes.size());
                nodes.push_back(Node{{0u, 0u}, NO_ROUTE});
                nodes[n].child[bit] = created;
            }
            n = nodes[n].child[bit];
        }
        if (nodes[n].next_hop == NO_ROUTE) nodes[n].next_hop = next_hop;  // first one wins
    }

    // Walks down following the bits of `ip` and keeps the last next hop seen,
    // which belongs to the longest matching prefix.
    uint32_t lookup(uint32_t ip) const {
        uint32_t n = 0;
        uint32_t best = nodes[0].next_hop;
        for (uint32_t depth = 0; depth < 32u; ++depth) {
            n = nodes[n].child[(ip >> (31u - depth)) & 1u];
            if (n == 0u) break;
            if (nodes[n].next_hop != NO_ROUTE) best = nodes[n].next_hop;
        }
        return best;
    }
};

inline LpmTrie build_trie(const std::vector<Prefix>& prefixes) {
    LpmTrie trie;
    trie.nodes.reserve(prefixes.size() * 3 + 1);
    for (const Prefix& p : prefixes) trie.insert(p.addr, p.len, p.next_hop);
    return trie;
}

// Third, slowest implementation, used only to check the trie: scan every
// prefix and keep the longest one that covers the address.
inline uint32_t lpm_bruteforce(const std::vector<Prefix>& prefixes, uint32_t ip) {
    int best_len = -1;
    uint32_t best = NO_ROUTE;
    for (const Prefix& p : prefixes) {
        const bool covers = p.len == 0 || (ip >> (32u - p.len)) == (p.addr >> (32u - p.len));
        if (covers && static_cast<int>(p.len) > best_len) {
            best_len = p.len;
            best = p.next_hop;
        }
    }
    return best;
}
