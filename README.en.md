[简体中文](README.md) · **English**

# Running a 35B model on 4 GB RAM and 16 GB Intel Optane at 7.32 tok/s (10.36 peak)

![Orange Pi 4 Pro running Qwen4-35B-A3B with 4 GB of RAM and 16 GB of Intel Optane. v7.1 + LPDDR5-5568 + MBUS-696 reached 7.32 tok/s avg (10.36 tok/s peak).](docs/orange-pi.svg)

<p align="center">
  <a href="#measured-benchmarks">Results</a> ·
  <a href="#bandwidth-and-overclocking">Bandwidth & OC</a> ·
  <a href="#reasoning-modes">Reasoning</a> ·
  <a href="#how-optane-fits-in">Storage layout</a> ·
  <a href="#optimization-progress-and-hardware-evolution">Optimization stack</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/voice.md#installation">Offline voice</a> ·
  <a href="bench/README.en.md">Benchmarks</a> ·
  <a href="accelerator/README.en.md">GPU & NPU</a>
</p>

**Qwen4-35B-A3B runs offline on an Orange Pi 4 Pro (Allwinner A733, 4 GB RAM).** Resident weights stay in RAM while cold experts stream on demand via `io_uring` from a **16 GB Intel Optane NVMe** drive. All inference runs locally with a web UI, CLI, and OpenAI-compatible streaming API (**64K context / up to 64K output**).

> [!IMPORTANT]
> **Highlights (v7.1 NEON & adaptive panel scheduling + A733 full-subsystem limits, active cooling @ 40–54 °C):**
> - **End-to-end throughput (broke 10 tok/s)**: 3-chip (`plan=3`) `handoff` 3-turn avg **`7.32 tok/s`** (`6.16 / 7.97 / 7.83`, 3/3 natural stops); high-acceptance copy `ECHO-2` (`acc=100%`, `13.21 tok/round`) peaked at **`10.36 tok/s`** (up from `9.91`); fresh prose/code steady speed **`5.4–6.1 tok/s`**; CPU-only (`LPDDR5-5568`) `brief` avg **`6.38 tok/s`** (**`572 ms/round`**, `VmSwap=0`).
> - **Memory, L3 & Optane SSD breakthrough**: On-board **LPDDR5** (`dram_type=9`, stock `3600 MT/s`) unlocked to **`5568 MT/s` (+54.7%, 200 GB multi-threaded PRNG: 0 errors)** + **DSU (L3) `1820 MHz` (2.33×)** + **`MBUS 696 MHz` (`pll-ddr/4`, zero overvolt)** — lifting **2×A76 DRAM `9.51 → 14.76–14.98 GB/s` (+55%–57%)**, **7-core DRAM `7.44 → 10.82–11.19 GB/s` (+45%–50%)**, **L3 `18.34/26.54 → 40.9–48.1 / 43.5 GB/s`**, and **Optane `O_DIRECT` (`QD=2/4`) `689.4 → 790.5 MB/s` (+14.7%)**, slashing `B=15` cold-expert wait **`86 → 30 ms` (-65.1%)**.
> - **Stock clocks & endurance**: Stock v6 hits **5.21 tok/s** Turbo and **4.12–4.61 tok/s** strict `quality`; deep reasoning (`high`) hits **`5.15–5.83 tok/s`** overclocked; completed a **2.45-hour (8,809 s / 65,489 tok, `7.43 tok/s` avg)** soak with zero crashes and zero OOM.
> - **Long-context ready**: `64K` context (`max_seq=65536`), default `max_tokens=65,536` (**64K**), built-in fuzzy reasoning loop circuit breaker (`SIGUSR1 → </think> →` 100% KV-reused continuation), auto-logged to `logs/live_stream.txt` and `logs/chat_history.jsonl`.

## Measured benchmarks

### Latest build (v7.1 kernel & dispatch tuning + A733 full-subsystem limits)

Measured on the same Orange Pi 4 Pro 4 GB + 16 GB Intel Optane with active cooling:

| Build & Clock Config | Workload (`effort=off` unless noted) | 3-Turn / Avg Throughput | Peak / Breakdown & Checks |
| :--- | :--- | ---: | :--- |
| **v7.1 final · `5568` + `DSU 1820` + `A76 2236` + `A55 2210` + `MBUS 696`** (3-chip `plan=3`) | **`ECHO-2` verbatim copy (`acc=100%`)** | **`10.36 tok/s`** (`vis=10.357`) | `383t/29r` (`13.21 t/r`), `moe 472 / d 616 / h 56 / dr 13 / `**`w 30 ms`** (old `9.91`: `w=86 ms`) |
| **v7.1 final · `5568` + `DSU 1820` + `A76 2236` + `A55 2210` + `MBUS 696`** (3-chip `plan=3`) | **`handoff` 3-turn (732 tok)** | **`7.32 tok/s`** (`6.16/7.97/7.83`) | 3/3 natural stops, 52–54 °C load, new record (old `7.20`) |
| **v7.1 final · `5568` + `DSU 1820` + `A76 2236` + `A55 2210` + `MBUS 696`** (3-chip `plan=3`) | Fresh output (`brief` / prose 511t / code 511t) | **`5.37–6.05 tok/s`** | `moe 254–333 / d 244–264 / h 23–28 / w 23–56 ms`, 51.8–52.1 °C |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158` + `NSI 800`** (2.45 h soak) | 65,489-tok continuous `effort=high` | **`7.43 tok/s`** (8,809.3 s) | GPU `228K` + NPU `345K` calls, `179K` KV writes, RSS `3289.9 MiB`, 0 crashes |
| **v7.1 · `LPDDR5-5568` + `DSU 1820` + `A76 2236` + `A55 2158`** (CPU-only `peak=5`) | `brief` / `handoff` 3-turn | **6.38** / **6.09 tok/s** (peak `7.25`) | **`572 ms/rnd`**, `VmSwap=0`, 3/3 natural stops |
| **v7.1 · `LPDDR5-5376` + `DSU 1768` + `A76 2236` + `A55 2106`** (3-chip `plan=3`) | `handoff` (800 tok) / `brief` | **7.20** (peak `9.91`) / **5.95–6.20 tok/s** | Historical ref (+13%–18% over v6 same-clock; 1,149-tok avg `7.56`) |
| **v7.1 · `LPDDR5-5568` + `DSU 1820`** (Deep reasoning `effort=high`) | Real Chinese QA (326 / 68 tok) | **5.15–5.83 tok/s** | **+25%–35%** over stock `high` (3.85–4.30), `retry=0` |
| **v6 stock · `LPDDR5-3600` + `DSU 780` + `A76 2002` + `A55 1794`** (3-chip `plan=3`) | Turbo / strict `quality` / reasoning | **5.21** / **4.12–4.61** / **3.85–4.30 tok/s** | Python LRU 5/5 tests PASS; `776–809 ms/rnd` (baseline `908 ms`) |

## Bandwidth and overclocking

### 1. Measured DRAM, L3 & Optane SSD bandwidth scaling (same board)

| Bandwidth Metric | Stock (`3600 / DSU 780 / MBUS 600`) | Tier 1 (`5376 / DSU 1768 / MBUS 600`) | Final Limit (`5568 / DSU 1820 / MBUS 696`) | Total Gain |
| :--- | ---: | ---: | ---: | ---: |
| **DRAM Read (2×A76)** | `9.51 GB/s` | `13.72 GB/s` | **`14.76–14.98 GB/s`** | **`+55.2%–57.5%`** |
| **DRAM Read (4-core)** | `8.63 GB/s` | `11.90 GB/s` | **`12.41–12.93 GB/s`** | **`+43.8%–49.8%`** |
| **DRAM Read (7-core)** | `7.44 GB/s` | `10.37 GB/s` | **`10.82–11.19 GB/s`** | **`+45.4%–50.4%`** |
| **L3 Read (2×A76)** | `18.34 GB/s` | `33.74 GB/s` | **`40.94–48.12 GB/s`** | **`+123%–162%`** |
| **L3 Read (7-core)** | `26.54 GB/s` | `45.00 GB/s` | **`43.46 GB/s`** (peak stream `65.2 GB/s`) | **`+63.8%+`** |
| **Optane `O_DIRECT` (`QD=2/4`)** | `689.4 MB/s` | `689.4 MB/s` | **`790.5 MB/s`** (~80% PCIe 3.0 ×1 line rate) | **`+14.7%`** |
| **Optane `wait` (`B=15` peak rnd)** | — | `86 ms/rnd` | **`30 ms/rnd`** | **`-65.1%`** |
| **Integrity Check** | PASS | 2 GB 0 errors | **200 GB PRNG + 1.5 GB `QD=4`: 0 errors** | **100% clean** |

> **Key architectural takeaway (why hardware OC needed v7.1 software dispatch):**
> Two Cortex-A76 cores alone saturate **`14.8–15.0 GB/s`** from LPDDR5-5568, whereas letting 5×A55 cores contend on large (≥4 MiB) LM8 matrices drops aggregate DRAM bandwidth to `10.8–11.2 GB/s` (-20%+). v7.1 restricts ≥4 MiB LM8 panels to 2×A76 for `B≤4` (**-15% to -27%** latency) and unleashes all 7 cores for compute-bound wide verify `B≥8` (**-7% to -12%**), paired with zero-spill 2-row wide `B=5..8` MoE NEON kernels.

### 2. Verified Allwinner A733 limits & clocks (`vf0400`, active cooling)

| Subsystem | Stock | Verified Stable Limit | Gain | Failure Wall & Safety Notes |
| :--- | ---: | ---: | ---: | :--- |
| **LPDDR5 RAM** | `3600 MT/s` (`1800 MHz`) | **`5568 MT/s`** (`2784 MHz`) | **`+54.7%`** | Boot0 patch; **200 GB PRNG `errs=0`**. `5760/5952/6144` flip Byte 6 bit 54/55; `6336` fails to boot |
| **DSU (L3 Cache)** | `780 MHz` | **`1820 MHz`** @ `1.22 V` (`dcdc5`) | **`2.33×`** | [a733_tune.c](tools/a733_tune/a733_tune.c) (`16s SDOT8c + 105 GB PRNG errs=0`); `1872 MHz` hit `errs=2` |
| **Cortex-A76 ×2** | `2002 MHz` (`1.05 V`) | **`2236 MHz`** @ `1.18 V` (`dcdc3`) | **`+11.7%`** | Raw PLL unlocked past `.n.max=86` (synthetic `2548`), but real 3-chip+DMA resets at `2392@1.22V` and drops Optane at `2444` (~0% gain over `2236`) |
| **Cortex-A55 ×6** | `1794 MHz` (`1.00 V`) | **`2210 MHz`** @ `1.22 V` (`dcdc5`) | **`+23.2%`** | Shares `dcdc5` with DSU (`16s SDOT8c + 30 GB PRNG errs=0`); `2314@1.24V` hit `errs=4` |
| **MBUS Crossbar** | `600 MHz` | **`696 MHz`** (`pll-ddr/4`, 0 overvolt) | **`+16.0%`** | Real Optane bottleneck (`689.4→790.5 MB/s`, `QD=4 1.5 GB bad=0`); `852 MHz` (`pll-npu/1`) resets at `vdd_sys=0.90V` |
| **Intel Optane** | `689.4 MB/s` | **`790.5 MB/s`** (`QD=2/4`) | **`+14.7%`** | Physical PCIe 3.0 ×1 slot; `MPS=256B` sets `NonFatalErr+` (0 gain), `MRRS=4K` gives 0 gain. Add `nvme_core.default_ps_max_latency_us=0 pcie_aspm=off pcie_port_pm=off` to prevent `D3cold` |
| **NSI Interconnect** | `600 MHz` | **`600 MHz`** (stock) | — | `NSI=800` gave **+0%** Optane speed and set root-port `NonFatalErr+` |
| **PowerVR GPU** | Dynamic | **`1008 MHz`** (`performance`) | Max OPP | Stock top OPP locked |
| **VIP9000 NPU** | `852 MHz` | **`852 MHz`** (stock) | — | **Never overclock NPU or touch `dcdc2`** (`vf0400` omits 1008 OPP & shares `dcdc2` with HDMI0) |

> Tip: Read live clocks from `/proc/a733_clocks`. **Never read `cpufreq/cpuinfo_cur_freq`** — Linux `cpufreq` will detect `cur > policy->max` and clamp CPU frequencies back to stock. Switch `cpufreq` to `performance` before writing `/proc/a733_ctl` (which enforces regulator voltage-readback guards).

### Archived baseline (`bench/reference.json`, three-turn dialog)

We asked for a parcel pickup reminder, changed the location and deadline, then changed who would collect it. Each request included the model’s actual earlier replies. These archived baseline logs remain unchanged for offline verification via `bench/dialog.py --reference`.

| Archived Turbo baseline | Visible tokens | Decode time | Tokens/s | Time to first text per turn (s) | Natural stops |
| :--- | ---: | ---: | ---: | :--- | ---: |
| Open-ended (`handoff`) | 357 | 90.37 s | **3.95** | 7.82 / 5.75 / 5.07 | 3/3 |
| One sentence (`brief`) | 61 | 15.90 s | **3.84** | 8.43 / 6.75 / 6.47 | 3/3 |

<details>
<summary><strong>Read the archived notes & short conversation</strong> · Original replies with English translations</summary>

The archived longer run produced **357 visible tokens in 90.37 seconds** after the first chunk of each turn, using [precomputed caches and optional accelerator plugins](accelerator/README.en.md). The repository does not yet include the full build procedure for `hidden2048.nb`.

**Turn 1** · Write a one-sentence WeChat reminder for Xiao Zhou. The parcel is at the first-floor front desk. Pick it up by the end of work on Friday and bring an employee badge.

> 小周，包裹在一楼前台，周五下班前记得取，记得带工牌。
>
> Xiao Zhou, your parcel is at the first-floor front desk. Remember to collect it before you leave work on Friday and bring your badge.

**Turn 2** · Change the location to the second-floor records room and the deadline to noon on Thursday. Keep the other requirements.

> 小周，包裹在二楼资料室，最晚周四中午去取，记得带工牌。
>
> Xiao Zhou, your parcel is in the second-floor records room. Pick it up by noon on Thursday and remember your badge.

**Turn 3** · I’m picking it up for Xiao Zhou now. Write one sentence in the first person with the latest place, deadline and item to bring.

> 我替小周去取包裹，地点在二楼资料室，最晚周四中午，记得带工牌。
>
> I’m picking up the parcel for Xiao Zhou in the second-floor records room by noon on Thursday, and I need to remember my badge.

</details>

[Exact prompts](bench/prompts.json) · [Raw replies and timings](bench/reference.json) · [Measurement method](bench/README.en.md)

## Reasoning modes

The web UI and chat API default to **`high`**. Pick a level above the chat input. The next message uses it without restarting the engine. Switching levels can trigger a fresh prefill of the conversation. The speed profile is independent of this setting.

| Off | Light | Deep (default) | Extra deep |
| --- | --- | --- | --- |
| `off` | `low` | `high` | `xhigh` |

Click the disclosure above a reply to expand or collapse reasoning during and after generation. Collapsing it only changes what you see. Reasoning and the answer share `max_tokens` (default **`65,536 / 64K`**). Time to first answer includes reasoning. Answer throughput excludes reasoning and the first visible answer chunk. The UI skips speed estimates for fewer than two remaining answer tokens or a measurement window under 100 ms.

Set `"reasoning_effort":"low"` or another level in a request to override the default. Streaming responses use `delta.reasoning_content` for reasoning and `delta.content` for the answer. Non-streaming responses use `message.reasoning_content` and `message.content`. Send the complete assistant message back on the next turn for context reuse. If the token limit interrupts reasoning, the answer remains empty.

## How Optane fits in

The test board uses an **Intel Optane 16 GB** module (`MEMPEK1J016GA`) on a PCIe 3.0 ×1 link. Linux reports a 13.4 GiB block device. The NVMe partition uses ext4.

| Tier | What lives there |
| --- | --- |
| **4 GB RAM** | Resident weights, activations and caches. Turbo with Bucket-10 verify frees 149 MiB to support a **512 MiB** compressed expert cache (384 MiB default in strict mode) plus a 96 MiB in-memory KV pool. |
| **16 GB Intel Optane** | All 40 cold-expert files (**9.20 GB** on disk, **9,596 indexed entries**), plus LM8, panel and quad caches. |
| **SD card** | The model directory, layer metadata and packed layer weights. Each of the 40 cold files is a symlink to the NVMe partition. |

A mixture-of-experts model uses a subset of experts at each step. When the router selects an expert, the runtime can start work on cache hits while [`io_uring` reads](src/direct_io.cpp) fetch missing weights into aligned RAM buffers. [Ready experts](src/flow.hpp) can run as reads complete. `O_DIRECT` bypasses the filesystem page cache. The SSD still transfers data into system memory.

**What does the drive deliver?** A read-only test on the cold files reached about **628 MB/s** at queue depth 1 and **690 MB/s** at depths 4–8. A separate decode trace averaged **238 MB/s**. Layer dependencies make demand bursty, so individual reads can still delay a token. [See the storage measurements](bench/README.en.md#optane-reads).

Other local NVMe drives with direct I/O support can be used. The 9.20 GB figure covers the cold files on this particular board. Budget additional storage for the other weights, caches and KV backing file.

## Optimization progress and hardware evolution

Building on the archived baseline (`reference.json`, 3.95 tok/s Turbo / 3.16 tok/s strict), this release includes:

| Area | Implemented changes | Measured impact |
| --- | --- | --- |
| **Unified 3-chip runtime** | [tri.cpp](tri.cpp), [src/lanes.hpp](src/lanes.hpp), [src/flow.hpp](src/flow.hpp): dedicated async `cpu0` worker threads for PowerVR GPU router forecasting and VIP9000 NPU (40× shared + 40× top-hot INT8 experts + exact DFP16 MTP `fc_hidden`), lock-free atomic harvest (`tri_ready`), and 256-entry cached CPU `fc_embedding` | Per-round hardware time `908 ms → 776–809 ms`; Draft `90 → 70–74 ms` |
| **Bit-exact ARM NEON** | [src/sdot_pairs.hpp](src/sdot_pairs.hpp) / [src/directdot.hpp](src/directdot.hpp) 2-row dual-accumulator RTR2/RTR3 MoE kernels; [src/panel.hpp](src/panel.hpp) / [src/panel.cpp](src/panel.cpp) / [src/splitdot.hpp](src/splitdot.hpp) LM5/LM6/LM8 prefetch & `splitdot` dispatch; [src/lamq_kernels.cpp](src/lamq_kernels.cpp) pipelined `vrecpeq`+NR reciprocal and A76 tail-reserve | MoE `400 → 325–350 ms`, Dense `325 → 305–313 ms` (bit-exact) |
| **Memory & cache budget** | [src/qwen4_spec.cpp](src/qwen4_spec.cpp) zero-malloc TLS scratch, Bucket-10 Turbo verify (freeing 149 MiB for `--cold-cache-mb 512` while keeping 2.48 GB resident dense mmap panels eviction-free on 4 GB RAM), and relaxed elastic Turbo drafts | Head `54 → 31 ms`; stock Turbo **5.21 tok/s**, strict `quality` **4.12–4.61 tok/s** |
| **v7.1 wide NEON & panel dispatch** | [src/directdot.hpp](src/directdot.hpp) zero-spill 2-row wide `B=5..8` MoE kernel + `vpaddq_s32` reduction; [src/lamq_kernels.cpp](src/lamq_kernels.cpp) A76 `B=1` / A55 `B≥6` RTR3 routing; [src/qwen4_spec.cpp](src/qwen4_spec.cpp) & [src/qwen4_engine.cpp](src/qwen4_engine.cpp) adaptive A76-first panel thread limits (2×A76 hits `13.76 GB/s` for `B≤4`, all 7 threads for `B≥8`); [src/rankpack.hpp](src/rankpack.hpp) 128-slot cap | **+13%–18%** same-clock `brief` speedup (`5.25 → 5.95–6.20`), **-15% to -27%** on large LM8 panels, bit-exact |
| **A733 full-subsystem OC & BW** | [tools/a733_tune/a733_tune.c](tools/a733_tune/a733_tune.c): live `/proc/a733_ctl` + voltage-readback guard (A76 2236 / A55 2210 / DSU 1820 / MBUS 696 / NSI 600) + `/proc/a733_clocks`; Boot0 unlocks LPDDR5 (`3600 → 5568 MT/s`, 200 GB 0 errs) | 2×A76 DRAM `9.51 → 14.98 GB/s`, 7-core `7.44 → 11.19 GB/s`, Optane `689.4 → 790.5 MB/s` (**+14.7%**), `B=15` wait `86 → 30 ms` (**-65.1%**) |
| **Server & logging** | [server.py](server.py) default `max_tokens=65536` (64K) + fuzzy reasoning loop circuit breaker (`SIGUSR1 → </think> →` KV-reused continuation), live `logs/live_stream.txt` and `logs/chat_history.jsonl` | Loop-safe long reasoning and full 64K output archival |

At stock clocks, the Allwinner A733 was bound by its underclocked shared LPDDR bus (~`8.5 GB/s`). After locking LPDDR5 at `5568 MT/s`, DSU at `1820 MHz`, and `MBUS` at `696 MHz` alongside v7.1 dispatch, every physical subsystem on the board is saturated: fresh outputs run at **`5.4–6.1 tok/s`**, multi-turn `handoff` averages **`7.32 tok/s`**, and verbatim high-acceptance copy breaks 10 tok/s at **`10.36 tok/s`**. [See full profiling notes and negative results](bench/README.en.md#changes-already-tried)

**We welcome hardware measurements and small, reproducible PRs.** Run the same prompts before and after the change. Share the configuration, time to first text, visible throughput, natural stops and at least one complete public reply. No board handy? You can [check the benchmark math offline](#reproduce-the-results) or add tests for strict decoding.

[Open an issue](https://github.com/Whom001x/OrangePi4Pro-Qwen4-35B/issues/new) · [Contribution guide](CONTRIBUTING.md#english) · [Accelerator setup](accelerator/README.en.md)

## Quick start

The reference board uses an Allwinner A733 with two Cortex-A76 cores and six Cortex-A55 cores. Use 64-bit Linux with ARMv8.2-A, FP16 and dot-product instructions, a kernel with `io_uring` enabled, and local storage supporting direct I/O. The CPU build works without vendor GPU or NPU SDKs.

### 1. Build the CPU engine

On a Debian-based board with a C++20-capable GCC and libstdc++, run the following commands. A single build job keeps peak memory down. The synthetic self-test needs no model files.

```sh
git clone https://github.com/Whom001x/OrangePi4Pro-Qwen4-35B.git
cd OrangePi4Pro-Qwen4-35B
sudo apt-get install build-essential liburing-dev nlohmann-json3-dev python3
make -j1
make check-rankpack
```

### 2. Prepare the weights

Download the checkpoint separately and follow its license. This runtime expects the split LookAtMyQuant layout. It cannot load a GGUF file or a standard BF16 checkpoint directly.

| Example location | Model files |
| --- | --- |
| `$HOME/qwen4-3.5gb` | [Qwen4-35B-A3B LookAtMyQuant 3.5+17.1 GB split checkpoint](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB) |
| `$HOME/qwen4-mtp` | [Native MTP head](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp), optional |

The model directory must expose all 40 layers’ metadata, packed weights, cold files, tokenizer files and PLE tables. You can symlink cold files to the SSD as described in the [storage layout](#how-optane-fits-in). The checker validates metadata, file sizes and index ranges without loading all weights.

```sh
MODEL="$HOME/qwen4-3.5gb"
MTP="$HOME/qwen4-mtp"
python3 tools/check_model.py "$MODEL" --mtp "$MTP"
```

Without an MTP head, omit `--mtp "$MTP"` from the check and pass `--mtp-dir ""` to the server to disable drafting.

### 3. Start a local chat

```sh
mkdir -p "$HOME/.cache/lamq-opi"
python3 server.py --model "$MODEL" --mtp-dir "$MTP" \
  --host 127.0.0.1 --port 8080 --threads 7 --speed-profile quality \
  --cold-cache-mb 512 --kv-cache-mb 96 --max-tokens 65536 \
  --kv-swap-path "$HOME/.cache/lamq-opi/kv.bin"
```

Open the [local chat UI](http://127.0.0.1:8080/) on the board or forward the loopback port over SSH. The server has no built-in authentication and listens on loopback by default. The KV backing file needs a writable parent directory. To use NVMe for KV, point `--kv-swap-path` to a writable location on that drive. Each request streams live output to `logs/live_stream.txt` and appends full prompts, reasoning, answers, and hardware stats to `logs/chat_history.jsonl`.

From a second terminal on the board, check the active engine and stream a reply.

```sh
curl http://127.0.0.1:8080/api/device
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-lamq","messages":[{"role":"user","content":"Introduce yourself in one sentence."}],"reasoning_effort":"high","max_tokens":1024,"stream":true}'
```

- `quality` uses full expert verification and strict draft matching against this quantized engine.
- `turbo` allows expert pruning and approximate draft acceptance. Switching profiles in the UI can require reprocessing the conversation.
- `/api/device` reports the active accelerator, fallbacks, caches and temperature. Verify the CPU path before adding plugins.

## Reproduce the results

```sh
python3 bench/dialog.py --reference
python3 bench/dialog.py brief
python3 bench/dialog.py handoff
```

The first command recalculates the archived numbers offline. The other two send real three-turn conversations to the local server with reasoning explicitly off. The example server starts in strict mode. To compare with the archived Turbo data, select Turbo and check which accelerators and caches are active. Keep prompts, history, hardware and cache state matched across builds.

| Source | Responsibility |
| --- | --- |
| [tri.cpp](tri.cpp) | Unified 3-chip plugin (async GPU router + NPU shared/hot experts + DFP16 MTP) |
| [src/direct_io.cpp](src/direct_io.cpp) | Asynchronous reads, cache admission and KV paging |
| [src/qwen4_spec.cpp](src/qwen4_spec.cpp) | Draft generation, batched verification, Bucket-10 Turbo verify and rollback |
| [src/flow.hpp](src/flow.hpp) | Overlap ready experts and atomic NPU hot-expert harvest with storage reads |
| [src/dispatch.hpp](src/dispatch.hpp) | Adapt prefetching to hit rates and wait time |
| [src/lamq_kernels.cpp](src/lamq_kernels.cpp) | Low-bit lookup tables, ARM NEON dot products, A76 tail-reserve and thread pool |
| [server.py](server.py) | Web UI, streaming API and JSONL session logger built with the Python standard library |

## License and attribution

This independent project is released under the [MIT license](LICENSE). The tensor layout and quantization code build on [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant). The original copyright notice is preserved. Weights, vendor SDKs, drivers and compiled graphs have separate terms. See [NOTICE](NOTICE.md).
