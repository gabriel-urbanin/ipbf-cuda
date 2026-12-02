# Measurement plan

How every performance claim in the report is backed by data. Read this before writing benchmarks, instrumentation or plotting scripts.

## 1. Tool status on this machine (GTX 1050 Ti, Pascal)

| Tool | Status | Use |
|---|---|---|
| `cudaEvent` timing (`GpuTimer`) in WSL | ✅ works | **All reported timings** |
| `std::chrono::steady_clock` in WSL | ✅ works | Serial (CPU) timings |
| `compute-sanitizer` in WSL | ✅ works | Correctness (`make memcheck`) |
| `nvprof` **trace** on Windows (`METRICS=trace scripts/win_profile.sh ...`) | ✅ works | Per-kernel and per-copy GPU time, independent cross-check of `cudaEvent` |
| `nvprof` **metrics/events** on Windows, driver 582.78 | ❌ fails | `--query-events` lists nothing for the device, even as admin (`CUDA profiling error`). The R580 counter interface is broken for Pascal. |
| `nvprof` metrics with an R575 driver (576.xx) | ❔ untested | Possible one-off session near the end; see README §5.3 |
| Nsight Compute / any profiler inside WSL | ❌ unsupported | Do not try |

**Consequence:** the analysis must not depend on hardware counters. Every question in §3 is answered with timing experiments and in-kernel software counters. `nvprof` metrics are a bonus if the 576.xx session works.

## 2. Ground rules

- **Builds:** timing uses the release build (`make`). Software counters use the instrumented build (`make stats`, `-DIPBF_STATS`). **Never report timings from the stats build or from any profiled run.**
- **Protocol:** 1–3 warm-up runs, then **N = 30** timed repetitions. Report the **median** and the interquartile range (IQR).
- **Correctness first:** a version is measured only after it matches the CPU reference on 100% of queries.
- **GPU isolation:** no other GPU work during runs (no `win_profile.sh`, browser video, games). Laptop plugged in.
- **Workloads:** every row records which one was used: `synthetic` (IPs inside prefixes, `pcap_to_queries.py --synthetic N`), `random` (uniform 32-bit IPs, 26.85% without a route, `--random N`). CAIDA traces were never obtained, so these two are the definitive workloads.

## 3. Experiments

Each experiment writes `results/<experiment>.csv` (schema in §5) and has a plotting script in `scripts/plots/`.

| ID | Question | Vary | Record | Expected plot |
|---|---|---|---|---|
| **E1** | How much faster is CUDA than serial? | version (serial, v1…v5), batch size 10^4–10^7 | time, Mlookups/s, speedup | throughput vs batch size (log x), one line per version |
| **E2** | Is the kernel bandwidth-bound or latency-bound? | version | bytes per lookup (from the model in §4), effective GB/s | effective GB/s per version vs the **92 GB/s** SAXPY ceiling and the 112 GB/s peak |
| **E3** | Does it matter whether the filters fit in cache? | bits per item `c` (which sets the primes x, y, z of each filter), so the total size goes from ≪ 1 MiB to ≫ 1 MiB | total filter bytes, Mlookups/s, measured FP rate | throughput vs filter size (log x), vertical line at L2 = 1 MiB. FP rate on a second axis: the speed vs accuracy trade-off |
| **E4** | How much do warps diverge because of early exits? | workload (synthetic / random), version | `make stats` counters: exit-level histogram, average active lanes per warp at each level | stacked bars of exit levels per workload, and active lanes per level |
| **E5** | Which block size is best, and why? | threads per block 64–1024 | Mlookups/s, theoretical occupancy (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`), registers/thread (`-Xptxas -v`) | throughput and occupancy vs block size |
| **E6** | Where does end-to-end time go? | version (especially v5 with streams), batch size | H2D, kernel, D2H, total (cudaEvent). Cross-check with `METRICS=trace` nvprof | stacked bars per version |
| **E7** | Is the paper's false-positive claim true? | number of inserted entries, filter dimensions | measured FP rate (filter "yes" not confirmed by the table), theoretical estimate | measured vs theoretical FP rate |
| **E8** | Is it worth moving small filters (levels 3–4) on chip? | placement: global vs shared vs constant | Mlookups/s | bars per placement |
| **E10** | Do the filters pay for themselves? | lookup with and without the filter tests (table-only ablation), CPU and GPU; table size | time, counters: rounds, table searches, slots and memory sectors read | kernel time against table size for both: where the lines cross |
| **E9** *(optional)* | Hardware confirmation | — | `nvprof` metrics from `docs/PROPOSAL.md` §5.3 (only if the 576.xx driver works) | table that confirms or refutes the conclusions of E2–E5 |

## 4. Analytic model (needed by E2)

For each lookup, count the **bytes actually requested** from global memory:
- 4 B to read the query IP + 4 B to write the result;
- one 8-byte filter word per filter tested: up to 8 per round and up to 4 rounds (/32, /24, /16, /8) under D1(b), so up to 32 per lookup (use the averages from the E4 counters);
- the hash-table probes of every round where the filters answered "yes" (key + value per probe).

`effective GB/s = (lookups × average bytes per lookup) / kernel time`. Also report the **transaction-level** estimate: every random 8-byte read costs at least one 32-byte sector, so `sector bytes = 32 × filter reads`. The ratio between the two estimates is the expected load efficiency that `gld_efficiency` would have measured.

## 5. Software counters (`-DIPBF_STATS`)

All instrumentation is behind `#ifdef IPBF_STATS`, so the release kernel is unchanged. Collect per launch:

- `filters_tested[round][1..8]`: how many lookups reached each filter (forward F1–F4, reverse R1–R4) in each round (/32, /24, /16, /8);
- `exit_level[round]`: per round, histogram of where the chains stopped (rejected at F1…F4, at R1…R4, or passed all);
- `rounds`: histogram of the round where each lookup ended (confirmed at /32, /24, /16, /8, or no route);
- `table_probes` and `table_hits`: hash-table probes and confirmed matches; the FP rate is `(filter passes − true matches) / filter passes`;
- `active_lanes[round][stage]` and `warp_visits[round][stage]` (GPU only; stage = one of the eight filter tests or the table probe): `__popc(__activemask())` summed per warp, counted once per warp by its first active lane, and the number of warps that executed that stage. Their ratio is the average number of active lanes, which is the divergence measure.

Aggregate counts in shared memory per block, then with one `atomicAdd` per block to global memory, and print or save them at the end. These counters are the substitute for `branch_efficiency`, `warp_execution_efficiency` and `gld_transactions_per_request`.

## 6. CSV schema

One row per run (each timed repetition, or one aggregated row with median and IQR). Columns:

```
experiment,version,workload,batch_size,threads_per_block,bits_per_item,load_factor,num_entries,filter_bytes,
rep,h2d_ms,kernel_ms,d2h_ms,total_ms,mlookups_s,eff_gbs,fp_rate,probes_per_lookup,
git_commit,driver,timestamp
```

`mlookups_s` is always **end to end** (batch size ÷ `total_ms`), for the serial version and for the kernels alike; kernel-only throughput follows from `kernel_ms`. `eff_gbs` is filled at analysis time, because the bytes-per-lookup average comes from the counters of the stats build. `num_entries` is the entry count after prefix expansion. The per-filter primes x, y, z follow from `bits_per_item` and are printed by the program, not stored per row. Fields that don't apply to an experiment stay empty. `git_commit` identifies the code: the short hash of the last commit that changed `src/` or the `Makefile`, plus `-dirty` when either has uncommitted changes (commit code before recording results; commits that only touch docs, scripts or results keep the tag), and `driver` from `nvidia-smi --query-gpu=driver_version --format=csv,noheader`.

## 7. Sweeps, the facts file and the figures

### Runner

`python3 scripts/sweep.py {e1,e3,e3b,e4,e5,all}` runs the sweeps and appends to `results/<experiment>.csv`. It is resumable: each finished point is logged in `results/sweep_manifest.jsonl` with the code tag, and points already logged for the current tag are skipped. `--dry-run` lists the grid, `--budget S` stops cleanly before starting a new point after S seconds. It refuses to run when `src/` or the `Makefile` has uncommitted changes. Run nothing else on the machine meanwhile.

| Sweep | Grid | Runs per point |
|---|---|---|
| `e5` | threads per block 64, 128, 256, 512, 1024 | v1 |
| `e1` | batch 10^4, 3·10^4, 10^5, 3·10^5, 10^6, 3·10^6, 10^7 | v1, serial, trie, back to back |
| `e3` | bits per item 1/16 … 64 (factors of 2) | v1 at 10^7, serial at 10^6, counters |
| `e3b` | `--prefix-sample` 1, 4, 16, 64, 256, 1024 at c = 16 | v1 at 10^7, serial at 10^6, counters |
| `e4` | defaults | counters |

### E3 needs E3b

Shrinking the filters (E3) also raises the false-positive rate, so every lookup does more table probes, and the table never fits in cache. E3 therefore answers "which filter size is fastest overall", not "is the kernel memory-bound". E3b shrinks the routing table itself (`--prefix-sample K` keeps one prefix in K), so filters and table shrink together. The analysis divides kernel time by the number of warp-stage executions (`warp_visits`) and serial time by the number of memory reads, both taken from the counters of the same configuration.

### Facts file (`--facts-csv`)

Long format, one value per row, for everything that is not one number per run:

```
experiment,version,workload,batch_size,threads_per_block,bits_per_item,load_factor,num_entries,
fact,round,filter,value,git_commit,timestamp
```

`round` is 0..3 for /32, /24, /16, /8 (4 = no route in `rounds`); `filter` is 0..7 for F1..F4, R1..R4, and 8 for "passed all eight" (`exit_level`) or the table-probe stage (`active_lanes`, `warp_visits`). Both are empty when they do not apply.

| Fact | Meaning | Written by |
|---|---|---|
| `filters_tested`, `exit_level`, `rounds`, `filter_passes`, `table_probes`, `table_hits` | the counters of §5; `version` says whether they come from the CPU (`serial`) or the kernel (`v1`) | stats build |
| `rounds_run`, `table_lookups` | per round: lookups that started the round, and table searches made in it | stats build |
| `table_sectors` | distinct 32-byte memory sectors touched by the table searches (bytes actually read). CPU rows only: counting it inside the kernel changed the divergence being measured | stats build |
| `active_lanes`, `warp_visits` | per round and stage: active threads summed over the warps that executed the stage, and the number of those warps | stats build with `--gpu` |
| `lanes_consistent` | 1 when the lanes of every stage add up to the lookups that reached it | stats build with `--gpu` |
| `filter_distinct_keys`, `filter_words`, `filter_bits_set` | per filter | both builds |
| `num_prefixes`, `table_capacity`, `table_bytes`, `filter_bytes`, `no_route` | per run | both builds |
| `occupancy_blocks_per_sm`, `occupancy_fraction` | from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | release build with `--gpu` |

### Checks built into the instrumented GPU run

The stats build with `--gpu` exits with an error unless (1) the kernel output matches the ground truth, (2) every counter that also exists on the CPU is equal to the CPU's, and (3) the active lanes attributed to each stage add up to the lookups that reached it. Check 3 holds only if all active threads of a warp are at the same round and filter when the probe runs, which is what makes a per-stage divergence table meaningful.

### Figures

`make plots` regenerates `results/plots/*.pdf` and `.png` from the CSVs. It needs only Python, so it also works on a machine without the GPU. Scripts are in `scripts/plots/`, labels are in Portuguese for the report. Rules they follow: one y-scale per panel (a second measure gets its own panel), the two workloads side by side, colours fixed per version (v1 blue, serial orange, trie aqua).

## 8. Versions, the random-read ceiling and what they taught

### More sweeps

| Sweep | Grid | Runs per point |
|---|---|---|
| `versions` | v1, v2, v3a, v3a-shared, v3b, v3c, v5a, v5b, v2+s16, v5a+s16 at 10^7, in three interleaved rounds | plus serial and trie at 10^7 once, and serial at 10^6 for both slot layouts |
| `e3v` | `--prefix-sample` 1 … 1024 × v1, v2, v3a, v3b, v3c | kernel time against table size per version |
| `e5v` | threads per block 64 … 1024 × v3b, v3c | block size on the v3 kernels |
| `e6p` | chunk 250k, 1M, 2.5M, 5M × streams 1, 2, 4 | pipeline tuning for v5b, with v5a as reference |

`python3 scripts/sweep.py all` is the v1 campaign (E1, E3, E3b, E4, E5); the sweeps above, and `e10`, `e10s`, `e10x` (section 9), are run by name.

### Rounds

Kernel time differs between program runs of the same version by more than the spread inside one run, and both the CPU and the GPU change speed between sessions (the v1 kernel took 84 ms in one session and 76 ms in another on the same day). So versions are compared only within one session, in interleaved rounds; a round is identified in the CSV by its timestamp. An effect smaller than the spread between rounds is reported as "no measurable effect".

### The right ceiling: random reads

`make check` measures two ceilings. SAXPY gives the bandwidth for sequential streaming (about 92 GB/s). The gather benchmark gives the rate of random 8-byte reads over buffers from 0.5 to 256 MiB: about 10 G reads/s when the buffer fits in the cache and about 0.9 G reads/s when it does not, whether or not each position depends on the previous value. The lookup kernels read at hashed positions, so the second number is their ceiling. The output of the session is kept in `results/check_gpu.txt`.

Experiment E2 as first run compared the kernel with the SAXPY ceiling and concluded it was not memory-bound. That was the wrong reference. Against the random-read ceiling, counting the reads that miss the cache (F1, R1, R2 and table probes, from the counters), v1 is at 82 to 93%.

### Two interpretations that the later measurements refuted

Kept here so they are not repeated:

- **"Kernel time = arithmetic + memory".** E3b showed about 5 ns per warp-stage when everything is cached, and more at full size, and the first analysis split the full-size time into those two parts. The parts do not add: halving the arithmetic (v3b) and halving the warp-stage executions (v3c) left the full-size time unchanged. While some threads wait for memory others compute, so at full size only the memory side shows.
- **"Fewer warp-stage executions means less time".** Compaction raised the active lanes from 33% to 80% on random and cut warp-stage executions by 58%, with counters identical to the serial version, and the kernel got slower. An intermediate metric improving is not evidence that time will.

## 9. E10: table-only ablation (2026-12-01)

**Question.** At the real table size the large filters (F1, R1, R2: 9.6 MB each) do not fit in the GPU's 1 MiB cache, so reading a filter word costs about as much as reading a table slot. Would a lookup that skips the filters and probes the hash table directly be faster on this card?

**Method.** `ipbf_lookup` with the `IPBF_NOFILTER` flag (decision D11 in `docs/ipBF.md`): the same four rounds, keys, table and `table_find`, no filter tests. Labels `serial-table` (CPU, `--table-only`) and `v1-table` (GPU, `--gpu v1-table`, global memory, 256 threads per block, pageable buffers, exactly like v1). Validated like every version: self-test, 100% identical to the ground truth on both workloads with real next hops and with unique IDs, `compute-sanitizer`, CPU and GPU counters identical. Sanity check: both lookups run the same number of rounds (30,479,940 on random, 20,102,068 on synthetic), because a round is run until the first table hit in both.

**Rows.** Code tag `9c14cc7`, one session.

| Sweep | File | Content |
|---|---|---|
| `e10` | `results/e10.csv`, `e10_facts.csv` | 10^7 queries: `serial`, `serial-table`, `trie` (two interleaved rounds), `v1`, `v1-table` (three); counters of both lookups on CPU and GPU |
| `e10s` | `results/e10s.csv`, `e10s_facts.csv` | `v1` and `v1-table` at six table sizes (`--prefix-sample` 1 … 1024) |
| `e10x` | `results/e10.csv` (labels with `+s16`) | the GPU pair on the 16-byte-slot build, three rounds; serial rows at 10^6 |

Logs: `results/logs/run_v1-table_*.txt`, `run_serial-table_*.txt`, `run_v1_*_e10.txt`, `stats_v1-table_*.txt`, `stats_v1_*_e10.txt`, `check_gpu_e10.txt`.

**Result.** Median over the rounds, 10^7 queries, times in ms (GPU: kernel / end to end).

| | synthetic | random |
|---|---|---|
| `serial` (ipBF) | 5,522 | 4,979 |
| `serial-table` | 1,390 | 2,314 |
| `trie` | 3,336 | 1,446 |
| `v1` | 75.8 / 99.9 | 65.9 / 90.3 |
| `v1-table` | 38.9 / 65.0 | 64.8 / 87.2 |

Per lookup, from the counters:

| | synthetic: v1 | synthetic: table-only | random: v1 | random: table-only |
|---|---|---|---|---|
| Rounds run | 2.01 | 2.01 | 3.05 | 3.05 |
| Table searches | 1.00 | 2.01 | 0.73 | 3.05 |
| Table slots read | 1.49 | 4.02 | 0.86 | 6.75 |
| Memory sectors touched by the table | 1.43 | 3.01 | 0.96 | 4.66 |
| Large-filter words read (F1, R1, R2) | 4.01 | 0 | 4.58 | 0 |
| **Out-of-cache reads** (large-filter words + table sectors) | **5.45** | **3.01** | **5.55** | **4.66** |
| Active lanes per warp, instrumented kernel | 22.3 | 7.6 | 10.7 | 3.2 |

- **Synthetic: the hypothesis holds.** 45% fewer out-of-cache reads and a kernel 49% faster (1.95×); end to end 35% faster.
- **Random: it does not, in practice.** 16% fewer out-of-cache reads, kernel 1.7% faster. The difference is larger than the spread between rounds (0.2%) but negligible.
- **The premise "about one read per round" was too optimistic.** A table search reads 2.0 to 2.2 slots and touches 1.5 sectors: unsuccessful searches at load factor 0.5 walk about 2.5 slots, and most searches of the table-only lookup are unsuccessful.
- **On the CPU the filters cost far more than they save.** `serial-table` is 4.0× faster than the serial ipBF on synthetic and 2.2× on random. It also beats the trie on synthetic (2.4×); on random the trie stays 1.6× faster.
- **There is a crossover in table size.** With small tables v1 is 3 to 4 times faster than table-only (12.6 against 52.4 ms at 5,363 entries); the lines meet only at the full size.
- **16-byte slots do nothing for the table-only kernel** (38.5 against 38.9 ms, 65.0 against 64.8 ms), although its reads are all table reads.

Rate of out-of-cache reads against the ceiling of the session (0.89 G random reads/s): v1 0.72 (synthetic) and 0.84 (random); table-only 0.78 and 0.72. Both kernels work at 81 to 95% of the ceiling, so the time follows the number of out-of-cache reads, and the kernel that is further from the ceiling on each workload (table-only on random) loses part of its advantage.

**Not verified.** Why table-only is so slow with small tables, and why its time peaks at intermediate sizes. The likely cause is divergence: its instrumented kernel keeps 3 to 8 of 32 lanes active, because threads leave the search loop after different numbers of slots and continue to the next round separately. That figure is fragile, see below.

### Lessons from E10

- **Check a hypothesis's arithmetic with a counter before trusting it.** "One read per round" became 1.5 sectors per search once it was counted.
- **Instrumentation can change what it measures.** Counting memory sectors inside the kernel made the compiler lay out the search loop differently, and the average active lanes of the table-only kernel went from 3.2 to 24 of 32 on random with identical lookups and identical counters. The sector counter is therefore CPU-only. The divergence table of an instrumented kernel describes that binary; for the timed kernel it is an indication, not a measurement.
- **A filter is worth having when it is cheap and usually says no.** With the structure in the cache, a filter rejection costs one read and no loop, and v1 is several times faster. At the real size each filter word is a memory fetch, and three of them plus the table cost more than searching the table twice.
- **One distracted round is enough to spoil a median of 30.** A round of v1 on synthetic had its copy times disturbed by other activity (H2D 62.8 ms instead of 11.7). Its kernel time was unaffected, and the median over the three rounds is, too; a single round would not have shown that.
