[简体中文](README.md) · **English** · [Project README](../README.en.md)

# Benchmarking real conversations

[dialog.py](dialog.py) uses the Python standard library to talk to the server. It passes each full reply into the next turn. The [prompts](prompts.json) change the location, deadline and person collecting a parcel. The [reference data](reference.json) contains only the synthetic task’s replies and measurement fields.

```sh
python3 bench/dialog.py --reference
python3 bench/dialog.py brief --base http://127.0.0.1:8080
python3 bench/dialog.py handoff
```

The first command recalculates historical results offline. The other commands explicitly request `reasoning_effort=off` to match the original runs. The UI and API default to `high`. The tests keep the server’s current speed profile and cache state without restarting it. The client checks for a complete stream and a visible token count. The `brief` and `handoff` limits are 128 and 384 tokens per turn. Hitting a limit counts as an incomplete answer.

## Timing

1. **Time to first text** runs from sending the request to receiving the first visible text chunk.
2. **Decode time** runs from that chunk to the end of the stream. The server’s `visible_decode_tokens` count excludes the first chunk, stop markers and rejected drafts.
3. **Throughput** equals the sum of visible decode tokens divided by the sum of decode seconds. A simple mean of per-turn speeds gives short and long turns the same weight.
4. **Maximum gap** is the longest interval between consecutive text chunks. Check the last answer for stale details even when all turns stop naturally.

The archived runs used an Orange Pi 4 Pro with 4 GB of RAM, Linux `6.6.98-sun60iw2` and a 16 GB Intel Optane drive. The host collected output. The board used seven compute threads, a 384 MiB compressed expert cache, a 96 MiB KV pool, a 64 MiB expanded cache, a prefill batch of 16, native MTP, Turbo and board-specific plugins. Each workload began with an empty conversation. Existing file caches can still affect results.

| Workload | Visible tokens | Decode seconds | Tokens/s | Maximum gap | Natural stops |
| --- | ---: | ---: | ---: | ---: | ---: |
| `brief` | 61 | 15.9034 | 3.836 | 1.169 s | 3/3 |
| `handoff` | 357 | 90.3707 | 3.950 | 1.673 s | 3/3 |

## Optane reads

The drive was an Intel Optane 16 GB (`MEMPEK1J016GA`) with an ext4 partition on PCIe 3.0 ×1. These three experiments answer different questions.

| Experiment | Result | Scope |
| --- | --- | --- |
| Read-only `fio` | About 628 MB/s at queue depth 1 and 690 MB/s at depths 4–8 | Requests of 794,624 bytes against actual cold-expert files |
| One inference trace | About 391 MB/s before first text and 238 MB/s during decode | Average NVMe reads over 9.12 s and 41.83 s, respectively |
| Experimental kernel read queue | Explicit read wait fell from 499.67 to 452.08 ms. Decode throughput fell from 3.798 to 3.666 tokens/s. | One short three-turn conversation per version, with 61 visible tokens and identical replies in both runs |

Less time in an I/O wait counter can coincide with slower generation. Report the bytes read, wait time and visible tokens/s together. The public runtime uses `io_uring`. The experimental kernel module is excluded from this repository.

[File placement on the board](../README.en.md#how-optane-fits-in) · [Read and cache code](../src/direct_io.cpp) · [Scheduling](../src/flow.hpp)

## Hardware profile

An earlier single-turn run produced 167 visible tokens in the 41.83-second decode window above. It was separate from the archived three-turn benchmarks. Collect a fresh trace for any new build.

| Component | Measurement | Method |
| --- | ---: | --- |
| PowerVR GPU | **8.91%** | Time-weighted average of 184 complete `pvr/status` load samples at 400 MHz |
| VIPCore NPU | **2.52%** | Device cycles for 1,720 shared-expert calls at 852 MHz, equivalent to 1.054 s in 41.83 s |
| Cortex-A55 | 38.7% | Load-stall cycles on compute threads on cores 1–5 |
| Cortex-A76 | 56.5% | Backend-stall cycles on cores 6–7, including resource stalls unrelated to memory |
| Optane NVMe | 238 MB/s | Average device reads across the decode window |

The NPU figure measures execution time as a fraction of the window. It cannot tell us how much peak arithmetic throughput was used. These devices overlap, and their counters have different denominators. Adding the percentages or extrapolating a speedup from idle time would be misleading.

In that trace the engine recorded 17.20 s of MoE work, 15.74 s of dense work and 3.79 s of drafting. The 3.01 s of expert wait may overlap other timers. Compare end-to-end conversations when testing weight reuse, asynchronous prefetch or batched verification.

## Changes already tried

Each row is a separate comparison in visible tokens/s. Compare the two numbers within a row only.

| Change | Baseline | Trial | Observation |
| --- | ---: | ---: | --- |
| Reduce CPU frequency by about 30% | 3.71 | 3.30 | Same reply in an A/B/A test |
| Reserve CPU 0 for two inference I/O threads | 3.72 | 3.68 | Less explicit I/O wait, more routing wait |
| Increase INT8 offload and GPU routing batch size | 3.84 | 3.85 | End-to-end time rose by about two seconds. No clear win. |
| Experimental kernel read queue | 3.80 | 3.67 | Identical output, lower explicit wait |
| Offload 30 DFP16 GDN trunk graphs to NPU (`LAMQ_TRUNK=1`) | 776 ms/rnd | +20 ms/rnd | 83 MiB DMA buffer pressure caused 7.6× more major page faults and DRAM amplification |
| NVMe `rq_affinity=2` / `nomerges=2` | baseline | `expert_wait +39 ms/rnd` | NVMe IRQs crowded `cpu0`, delaying async GPU/NPU/`io_uring` workers |
| Raise `--cold-cache-mb 640` + `LAMQ_PACK_MB=160` on 4 GB board | 5.95 | 3.66–3.91 | Anon RSS hit 1,000 MiB and evicted resident 2.48 GB dense mmap panels (315K `majflt`) |
| Lower `rankpack` admission threshold (`merit 5→3`) | `made=16` | `made=33–327` | On-the-fly repacking storm added ~250 ms/rnd on short turns |
| Push LPDDR5 to `5760 / 5952 / 6144 MT/s` | `5568` (200 GB 0 err) | Byte 6 bit 54/55 flips | Single-bit `1→0` flips at 84/22/7 GB at stock voltage; `6336` fails to boot |
| Run `A76 ≥ 2392 MHz` under real 3-chip+DMA | `2236 @ 1.18V` | `2392` reset / `2444` drop | Synthetic passes `2548`, but real load adds ~0% speed and trips droop/`D3cold` |
| `MBUS=852` (`pll-npu/1`) / `NSI=800` | `MBUS=696` (`790.5 MB/s`) | reset / `NonFatalErr+` | `MBUS=852` fails at fixed `0.90V`; `NSI=800` adds +0% to Optane |
| Force `PCIe MPS=256B` / `MRRS=4096B` | `128B / 512B` | `789.6 / 789.2 MB/s` | Root port `MPS=256B` sets `NonFatalErr+`; zero gain |

> Integrity note: GNU `dd iflag=direct bs=4M` piped to `sha256sum` shows random corruption at `384 KB` even at stock clocks on this board, while C `pread(O_DIRECT)`, buffered reads, and `dd bs=1M` all match 100% (`bad=0`). Use C `pread(O_DIRECT)` or `bs=1M` for NVMe checks.

## Latest v7.1 + A733 full-subsystem limits

Building on v6 stock (`776–809 ms/round`, Turbo avg `5.21 tok/s`, strict `4.12–4.61 tok/s`), v7.1 adds the zero-spill `B=5..8` 2-row wide NEON kernel, A76/A55 RTR3 routing, and **adaptive A76-first `panel_sdot` thread limiting** (2×A76 beats 7 threads by **15%–27%** on ≥4 MiB LM8 panels for `B≤4`; all 7 threads win by **7%–12%** for `B≥8`). Locked at the zero-error full-subsystem limit (**`LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2210` + `MBUS 696` + `NSI 600`**, active cooling 52–54 °C, kernel `nvme_core.default_ps_max_latency_us=0 pcie_aspm=off pcie_port_pm=off`):

- **Bandwidth & integrity**: 2×A76 DRAM `9.51 → 14.76–14.98 GB/s` (+55%–57%), 7-core DRAM `7.44 → 10.82–11.19 GB/s`; L3 `18.34/26.54 → 40.9–48.1 / 43.5 GB/s` (peak stream `65.2 GB/s`); Optane `QD=2/4` **`689.4 → 790.5 MB/s` (+14.7%)**; **200 GB PRNG + 1.5 GB `QD=4`: 0 errors**.
- **End-to-end throughput (broke 10 tok/s)**:
  - **Final 3-chip `plan=3` (`5568 + 1820 + 2236 + 2210 + MBUS 696`)**: `ECHO-2` (`acc=100%`, `13.21 t/r`) hit **`10.36 tok/s`** (`moe 472 / d 616 / h 56 / dr 13 / `**`w 30 ms`**, down **65.1%** from `86 ms` on old `9.91`); 3-turn `handoff` avg **`7.32 tok/s`** (`6.16 / 7.97 / 7.83`, 3/3 natural stops); fresh `brief`/prose/code **`5.37–6.05 tok/s`**.
  - **2.45 h endurance soak**: `5568 + 1820 + 2236 + 2158 + NSI 800` generated **`65,489 tok / 8,809.3 s` (`7.43 tok/s` avg)**, `228K` GPU + `345K` NPU calls, 0 crashes.
  - **Historical comparisons**: `5376 + 1768` (`plan=3`) `handoff` `7.20` (peak `9.91`), `brief` `5.95–6.20`; `5568 + 1820` CPU-only `peak=5` `brief` **`6.38`** (`572 ms/rnd`), `handoff` `6.09`. [Share a reproducible result](../CONTRIBUTING.md#english).
