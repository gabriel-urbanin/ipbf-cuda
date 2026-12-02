# Base paper: ipBF (IP lookup with a 3D Bloom Filter)

> Patgiri, R.; Borgohain, S. K.; Nayak, S. **"ipBF: A Fast and Accurate IP Address Lookup Using 3D Bloom Filter."** In: *Intelligent Systems Design and Applications (ISDA 2018)*, AISC 941, Springer, 2020, pp. 182–191. doi:10.1007/978-3-030-16660-1_18
>
> The original PDF is in `docs/ref/ipBF.pdf` (for human reference only, not versioned). **Use this file as the source of the algorithm.** Text extracted from the PDF loses the marks that distinguish forward from reverse filters (B1 vs. B1′), and the equations contain errors (section 3).

Project goal: implement ipBF **serially (CPU)**, faithful to this document, and the **same logic in CUDA**, and compare the two.

---

## 1. 3D Bloom Filter (3DBF)

- The filter is a 3D array `B[x][y][z]` of **β-bit** words (in the paper β = 64, i.e. `uint64_t`), all initialized to zero.
- `x`, `y` and `z` are **prime numbers**. Total size is `m = x·y·z·β` bits.
- Each item κ takes **a single bit** (it is a Bloom filter with k = 1):
  ```
  h = Murmur(κ)
  i = h % x ;  j = h % y ;  k = h % z ;  ρ = h % β
  insert:  B[i][j][k] |= (1ULL << ρ)
  test:    (B[i][j][k] >> ρ) & 1        // see erratum E1
  ```

## 2. ipBF: eight 3DBFs

An address `o1.o2.o3.o4` is inserted into **8 filters**: four in forward order (F1 to F4, called B1 to B4 in the paper) and four in reverse order (R1 to R4, called B1′ to B4′ in the paper). Each level drops the leading octet.

| Level | Forward filter | Key | Reverse filter | Key |
|---|---|---|---|---|
| 1 | F1 | `o1.o2.o3.o4` | R1 | `o4.o3.o2.o1` |
| 2 | F2 | `o2.o3.o4` | R2 | `o3.o2.o1` |
| 3 | F3 | `o3.o4` | R3 | `o2.o1` |
| 4 | F4 | `o4` | R4 | `o1` |

The cost is 8 bits per address, one in each filter.

**Lookup** (eqs. 3 and 4 in the paper):
```
flagF = F1(o1o2o3o4) && F2(o2o3o4) && F3(o3o4) && F4(o4)      // stops at the first "no"
flagR = R1(o4o3o2o1) && R2(o3o2o1) && R3(o2o1) && R4(o1)
present = flagF && flagR
```
The two chains are evaluated **serially**, forward first, then reverse. If `present` is true, the **hash table** holding the routing information (next hop) is queried. If it is false, the table is not accessed. The filter exists to avoid unnecessary table accesses.

## 3. Errata and issues in the paper

- **E1 (inverted test):** the paper's eq. (2), `Flag = (B ⊕ (1<<ρ)) AND (1<<ρ)`, is non-zero when the bit is **clear**. Implement the conventional test `(B >> ρ) & 1`.
- **E2 (notation):** the text writes `i = h%x, y = h%y`. Read it as `j = h%y`.
- **E3:** "an IPv4 address is 32 bytes" should be 32 **bits**.
- **E4 (false positives):** the paper claims an ipBF false positive is "impractical", without experiments. The 8 filters are not independent (their keys derive from the same address). **Measure the FP rate empirically.**
- **E5:** the paper has **no experimental evaluation** (no performance numbers to reproduce) and gives no values for x, y, z or the Murmur variant used.
- **E6:** the hash table is described as "on-chip" but without details (key, size, collisions). For about 1 million routes it does not fit in on-chip memory. See D4.

## 4. Implementation decisions (closed)

**D1. Exact match vs. longest prefix match**
As described, ipBF tests **membership of an exact address** and does not define LPM over CIDR prefixes. Using the RouteViews table requires choosing an adaptation:
- [ ] **(a) Faithful / exact:** insert addresses (e.g. the network address of each prefix) and query the exact IP. Simple, but it does not model real routing.
- [x] **(b) Expansion to octet boundaries (suggested):** every `/L` prefix is expanded to the next length in {8, 16, 24, 32}; a /19, for example, becomes 32 /24 prefixes. Entries are inserted as an address with the remaining octets zeroed, plus the length. At lookup, the mask is tested at /32, then /24, /16 and /8, running ipBF for each and confirming in the hash table. The first hit is the LPM. This fits ipBF's per-octet structure: the reverse chain already walks exactly the /32, /24, /16 and /8 prefixes. Expansion increases the number of entries, and that number must be measured.
- [ ] **(c)** One ipBF per prefix length (up to 33 instances). Uses more memory.

**D2. Hash function.**
- [x] Use MurmurHash3_x86_32 (easy to port to CUDA, same implementation on CPU and GPU) over the key **bytes**: 1 to 4 octets, plus the length under D1(b). Do not hash the dotted string.
- One shared seed by all 8 filters.
- Note: i, j, k and ρ all come from the same 32-bit `h`. With prime x, y and z and β = 64 the spread is acceptable, but the distribution of set bits should be checked.

**D3. Dimensions.**
- [x] Choose primes x, y and z per filter to reach about `c` bits per item (c between 8 and 16, for example), based on each level's number of **distinct** keys.
- Note: F4 and R4 have **at most 256** possible keys, and F3 and R3 at most 65,536. With about 1 million entries, F4 and R4 will likely **saturate** (always "yes") and filter almost nothing. Measure and discuss in the report.
- Measured in v0 (2026-11-01 RIB, 4,645,551 entries). With the length byte in the key (D1(b), D2) the bounds above become 259 for F4, 1,024 for R4, 65,794 for F3 and 196,864 for R3. Distinct keys found:

  | F1 | F2 | F3 | F4 | R1 | R2 | R3 | R4 |
  |---|---|---|---|---|---|---|---|
  | 4,645,551 | 179,037 | 54,312 | 259 | 4,645,551 | 4,533,593 | 61,576 | 541 |

  The large filters are therefore F1, R1 and R2 (about 9.6 MB each at c = 16). F2 is small because 97% of the entries are /24, where `o4` is 0.

**D4. Resolution hash table.**
- [x] Open addressing (linear probing) in a flat array, with key `(address, length)` and value next hop (origin ASN). The **same structure** on CPU and GPU so the comparison is fair (no `std::unordered_map` in the serial version only).

**D5. Correctness.**
- [x] Ground truth from an independent exact LPM (hash per length or a trie) to count filter false positives and to guarantee the final answer (after the table) matches in 100% of cases.

**D6. Output contract.**
- [x] One `uint32_t` per query: the next hop (origin ASN), or `NO_ROUTE = 0xFFFFFFFF` (`src/io.cuh`). ASNs are 32-bit, so an `int32_t` with `-1` would overflow for ASNs ≥ 2^31. ASN 4294967295 is reserved (RFC 7300); 0 is not a safe sentinel because an empty AS path yields origin 0.

**D7. Table slot layout.**
- [x] 12-byte slot `{uint32 addr, uint32 len, uint32 next_hop}`. `len == 0` marks an empty slot (no real entry has length 0). Other layouts (16-byte padded slot, separate key and value arrays) are left to v2, where they can be measured.

- Outcome of the v2 measurement (2026-11-30, final campaign): with 16-byte padded slots the GPU kernel is about 3% faster on both workloads (run-to-run spread under 0.2% in that session), the serial version is 2 to 4% slower, and the table grows from 106 to 142 MiB. A 12-byte slot straddles a 32-byte memory sector in 2 of every 8 positions; padding removes those extra fetches. The 16-byte layout is available as a build option (`make slot16`, CSV labels get `+s16`). The default stays at 12 bytes so that every recorded comparison between versions uses one layout. Separate key and value arrays were not measured.

**D8. Table capacity.**
- [x] Exact: `capacity = ceil(entries / load_factor)`, slot `= hash % capacity`, linear probing with wrap-around. Not rounded to a power of two, so a load-factor sweep hits the requested values. Default load factor 0.5.

**D9. Fidelity of the optimized versions.**
- [x] Every version tests all eight filters in every round, in the paper's order (F1 to F4, then R1 to R4), with early exit, and probes the table only when all eight pass. No filter test is skipped, including the ones that the measurements show never reject (F2 to F4 in the /24, /16 and /8 rounds). Optimizations may change where data lives, how an index is computed and which thread runs a query, but not which tests a query goes through. The software counters make this checkable: an optimized kernel must produce exactly the counters of the serial version.

**D10. Parameter setting for version comparisons.**
- [x] All versions are compared at 16 bits per item and load factor 0.5, the setting v1 was measured at, so that every speedup comes from the code change alone. Experiment E3 showed that smaller filters are faster on this GPU (2 bits per item: 18 to 25% faster kernel with 0.4 to 3% false positives); that is reported as a separate tuning result, not folded into the versions.

**D11. Table-only baseline.**
- [x] Decided by the author on 2026-12-01: a lookup that skips the filter tests and probes the hash table directly in every round exists as an **ablation baseline**, to measure what the filters cost or save. Same four rounds, same key `(address, length)`, same table, `table_find` and memory layout; the first round found in the table is the answer. It is not an ipBF version: D9 stays in force for v1 to v5, which still test all eight filters. Labels: `serial-table` on the CPU (`--table-only`) and `v1-table` on the GPU (`--gpu v1-table`, v1's placement and block size). In the code it is the `IPBF_NOFILTER` flag of `ipbf_lookup`. Result in `docs/MEASUREMENT.md` section 9.

### 4.1 Implementation notes (v0)

Choices made inside the freedom that D2 and D3 leave. They are fixed in `src/ipbf.cuh` and `src/ipbf_build.cuh`.

- **Key bytes.** The octets in the order of the table in section 2, followed by one trailing byte with the raw length (8, 16, 24 or 32). The hash-table key is `o1 o2 o3 o4 len`.
- **Seeds.** One seed for the eight filters (default 42) and a different one for the table slot (default 1042), so table position and filter position do not come from the same hash value.
- **Prime rule.** Per filter, `ceil(c · n / 64)` words with `n` the number of distinct keys, then the three distinct, odd, consecutive primes with the smallest product that reaches it (floor 3·5·7). `c` is a floating-point value. `--dims` overrides the rule for one filter.
- **Why distinct and odd.** With `x == y` the indices `h % x` and `h % y` are always equal and only `1/x` of the words is reachable. A factor of 2 would tie one index to `ρ = h % 64`. With distinct odd primes, `h → (i, j, k, ρ)` is a bijection on `h mod 64xyz` (Chinese remainder theorem): the 3DBF is a 1D Bloom filter with `k = 1` under a fixed permutation. Only the product `x·y·z` affects the false-positive rate, not the shape.
- **Hash limit.** The hash has 32 bits, so a filter is limited to 2^26 words (2^32 bits).
- **What limits the GPU kernel.** At the real table size the kernel is bound by random memory reads, not by arithmetic or divergence: the card delivers about 0.9 billion random 8-byte reads per second outside the cache (`make check`), and v1 already performs 82 to 93% of that counting only F1, R1, R2 and the table. Read-only loads, constant memory, division-free indexing and compaction therefore change nothing at full size, although they halve the kernel time when the table is small enough to be cached. Only fewer uncached reads help: smaller filters (experiment E3) and 16-byte slots.
- **Constant keys.** Zeroed octets make some forward keys constant: F4 in the /24 round, F3 and F4 in /16, F2 to F4 in /8. v0 still tests all eight filters in every round, as the paper does. Skipping them would be an optimization and a documented deviation.

## 5. Serial vs. CUDA

- **Serial (CPU):** a loop over the queries implementing sections 1 and 2 with the decisions in section 4. This is the comparison baseline.
- **CUDA:** one thread per query, with the same hash function, parameters and memory layout. Filters and table are built on the CPU and copied to the GPU once.
- **GPU memory:** the large filters (F1, R1 and R2, see the measured key counts under D3) and the table (about 106 MiB at load factor 0.5) live in global memory with random access. The 1050 Ti's L2 is only 1 MiB.
- **Possible optimized variant** (document it as a deviation from the paper if used): the small filters fit **whole and exact** (one bit per possible key, no false positives) in shared or constant memory. With the length byte in the key that is 259 bits for F4, 1,024 for R4, 65,794 for F3 (about 8 KiB) and 196,864 for R3 (about 24 KiB).
- Metrics and measurement protocol: see `docs/PROPOSAL.md`, section 5, and `docs/MEASUREMENT.md`.
