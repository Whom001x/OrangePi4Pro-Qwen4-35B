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

These experiments do not establish a physical DRAM bandwidth limit. Load stalls, cache misses, SSD latency and memory bandwidth measure different things. Experimental INT8 graphs are outside the default build.

A separate strict run reached about 3.16 tokens/s. Our open targets are 4 tokens/s in strict mode and 8 in Turbo. [Share a reproducible result](../CONTRIBUTING.md#english).
