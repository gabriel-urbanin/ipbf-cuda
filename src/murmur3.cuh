#pragma once
// MurmurHash3_x86_32 for short keys, shared by the CPU and the GPU (decision D2).
//
// The key is passed packed in a uint64_t instead of through a pointer: byte 0
// of the message is the lowest byte of `packed`. This needs no arrays and no
// unaligned loads, so the same function compiles for host and device and
// gives the same result as the reference implementation over the byte string.
#include <cstdint>

// Host + device qualifier. Empty when the header is compiled without nvcc.
#ifdef __CUDACC__
#define IPBF_HD __host__ __device__
#else
#define IPBF_HD
#endif

IPBF_HD inline uint32_t murmur3_rotl32(uint32_t v, uint32_t r) {
    return (v << r) | (v >> (32u - r));
}

// Hash of the `nbytes` (0..8) low-order bytes of `packed`.
IPBF_HD inline uint32_t murmur3_32(uint64_t packed, uint32_t nbytes, uint32_t seed) {
    const uint32_t c1 = 0xcc9e2d51u, c2 = 0x1b873593u;
    uint32_t h = seed;
    uint32_t left = nbytes;

    // Body: full 4-byte blocks, read little-endian (at most two of them).
    while (left >= 4u) {
        uint32_t k = static_cast<uint32_t>(packed);
        packed >>= 32;
        left -= 4u;
        k *= c1;
        k = murmur3_rotl32(k, 15u);
        k *= c2;
        h ^= k;
        h = murmur3_rotl32(h, 13u);
        h = h * 5u + 0xe6546b64u;
    }

    // Tail: the remaining 1..3 bytes. The mask drops any stray higher bytes.
    if (left != 0u) {
        uint32_t k = static_cast<uint32_t>(packed) & ((1u << (8u * left)) - 1u);
        k *= c1;
        k = murmur3_rotl32(k, 15u);
        k *= c2;
        h ^= k;
    }

    // Finalization (fmix32): forces every input bit to affect every output bit.
    h ^= nbytes;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}
