#include "lamq_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#ifdef __aarch64__
#include <arm_neon.h>
#include "sdot_pairs.hpp"
#include "fanout.hpp"
#include "directdot.hpp"
#include "fwht_fast.hpp"
#endif

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace lamq {

// ============================================================================
// Helpers: FP16 <-> FP32 & CPU pinning
// ============================================================================
static inline float fp16_bits_to_f32(uint16_t h) {
#ifdef __aarch64__
    __fp16 f;
    std::memcpy(&f, &h, 2);
    return static_cast<float>(f);
#else
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
#endif
}

static inline uint16_t f32_to_fp16_bits(float v) {
#ifdef __aarch64__
    __fp16 f = static_cast<__fp16>(v);
    uint16_t h;
    std::memcpy(&h, &f, 2);
    return h;
#else
    uint32_t x;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
#endif
}

static inline void pin_current_thread(int cpu_id) {
#ifdef __linux__
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

static std::vector<int> discover_cpus_big_first() {
    std::vector<std::pair<int, int>> cap_cpu;
#ifdef __linux__
    int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    if (ncpu <= 0) ncpu = 8;
    for (int i = 0; i < ncpu; ++i) {
        int cap = 512;
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpu_capacity");
        if (f.is_open()) f >> cap;
        cap_cpu.push_back({cap, i});
    }
    // Sort big cores (1024) first, then little cores (385)
    std::sort(cap_cpu.begin(), cap_cpu.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
#endif
    std::vector<int> res;
    for (const auto& p : cap_cpu) res.push_back(p.second);
    return res;
}

// ============================================================================
// HeteroThreadPool Implementation
// ============================================================================
static thread_local bool g_is_big_core = true;

static bool cpu_is_big_core(int cpu_id) {
#ifdef __linux__
    if (cpu_id < 0) return false;
    int cap = 512;
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/cpu_capacity");
    if (f.is_open()) f >> cap;
    return cap >= 800;
#else
    (void)cpu_id;
    return true;
#endif
}

HeteroThreadPool::HeteroThreadPool(int total_threads) {
    if (total_threads < 1) total_threads = 1;
    auto cpus = discover_cpus_big_first();
    // When total_threads < ncpu (e.g., --threads 7 on 8 cores), reserve the lowest-id
    // little core (cpu0) exclusively for DirectColdStore's async I/O thread so compute
    // workers never suffer OS preemption during io_uring_submit / CQE reaping.
    if (static_cast<int>(cpus.size()) > total_threads) {
        int reserved_io_cpu = -1;
        for (int c : cpus) {
            if (!cpu_is_big_core(c) && (reserved_io_cpu < 0 || c < reserved_io_cpu)) {
                reserved_io_cpu = c;
            }
        }
        if (reserved_io_cpu >= 0) {
            cpus.erase(std::remove(cpus.begin(), cpus.end(), reserved_io_cpu), cpus.end());
        }
    }
    thread_cpu_.resize(total_threads, -1);
    thread_is_big_.resize(total_threads, false);
    prof_stats_.resize(total_threads);
    if (!cpus.empty()) {
        thread_cpu_[0] = cpus[0];
        thread_is_big_[0] = cpu_is_big_core(cpus[0]);
        pin_current_thread(cpus[0]);  // Pin main thread to first A76 (cpu6 on A733)
        g_is_big_core = thread_is_big_[0];
    }
    prof_stats_[0].cpu_id = thread_cpu_[0];
    prof_stats_[0].is_big = thread_is_big_[0];
    int n_workers = total_threads - 1;
    workers_.reserve(n_workers);
    for (int i = 0; i < n_workers; ++i) {
        int cpu_id = (i + 1 < static_cast<int>(cpus.size())) ? cpus[i + 1] : -1;
        thread_cpu_[i + 1] = cpu_id;
        thread_is_big_[i + 1] = cpu_is_big_core(cpu_id);
        prof_stats_[i + 1].cpu_id = cpu_id;
        prof_stats_[i + 1].is_big = thread_is_big_[i + 1];
        workers_.emplace_back([this, i, cpu_id]() { worker_loop(i, cpu_id); });
    }
}

void HeteroThreadPool::set_profile(bool on) {
    profile_on_ = on;
    if (on) reset_profile();
}

void HeteroThreadPool::reset_profile() {
    prof_calls_ = 0;
    prof_wall_ns_ = 0;
    for (auto& s : prof_stats_) {
        s.rows = 0; s.chunks = 0; s.compute_ns = 0; s.wait_ns = 0;
    }
}

void HeteroThreadPool::dump_profile() const {
    double wall_ms = static_cast<double>(prof_wall_ns_) / 1e6;
    std::fprintf(stderr, "\n=== HETEROTHREADPOOL PROFILE (%llu calls, total parallel_for wall=%.1f ms) ===\n",
                 static_cast<unsigned long long>(prof_calls_), wall_ms);
    uint64_t tot_rows = 0;
    for (const auto& s : prof_stats_) tot_rows += s.rows;
    for (size_t i = 0; i < prof_stats_.size(); ++i) {
        const auto& s = prof_stats_[i];
        double comp_ms = static_cast<double>(s.compute_ns) / 1e6;
        double wait_ms = static_cast<double>(s.wait_ns) / 1e6;
        double util = wall_ms > 0.0 ? (100.0 * comp_ms / wall_ms) : 0.0;
        double share = tot_rows > 0 ? (100.0 * static_cast<double>(s.rows) / static_cast<double>(tot_rows)) : 0.0;
        std::fprintf(stderr, "  T%zu (cpu%d %s): rows=%8llu (%5.1f%%) | chunks=%6llu | active=%6.1f ms (%5.1f%%) | tail_wait=%6.1f ms\n",
                     i, s.cpu_id, s.is_big ? "A76" : "A55",
                     static_cast<unsigned long long>(s.rows), share,
                     static_cast<unsigned long long>(s.chunks), comp_ms, util, wait_ms);
    }
}

HeteroThreadPool::~HeteroThreadPool() {
    stop_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_release);
    epoch_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void HeteroThreadPool::parallel_for(int total_rows, int chunk_size,
                                    const std::function<void(int r0, int r1)>& fn,int limit) {
    if (total_rows <= 0) return;
    if (workers_.empty() || total_rows <= chunk_size) {
        fn(0, total_rows);
        return;
    }
    using clk = std::chrono::steady_clock;
    clk::time_point tw0;
    if (profile_on_) tw0 = clk::now();

    task_fn_ = &fn;
    limit_=limit;
    total_items_ = total_rows;
    chunk_size_ = chunk_size;
    next_item_.store(0, std::memory_order_relaxed);
    active_workers_.store(static_cast<int>(workers_.size()), std::memory_order_release);

    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        epoch_.notify_all();
    }

    drain_chunks(0);

    clk::time_point tb0;
    if (profile_on_) tb0 = clk::now();
    while (active_workers_.load(std::memory_order_acquire) > 0) {
#ifdef __aarch64__
        asm volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }
    if (profile_on_) {
        auto tw1 = clk::now();
        prof_calls_ += 1;
        prof_wall_ns_ += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tw1 - tw0).count());
        prof_stats_[0].wait_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(tw1 - tb0).count());
    }
}

void HeteroThreadPool::parallel_team(const std::function<void(int, bool)>& fn) {
    if (workers_.empty()) { fn(0, thread_is_big_[0]); return; }
    parallel_for(num_threads(), -1, [&](int i, int) { fn(i, thread_is_big_[i]); });
}

void HeteroThreadPool::drain_chunks(int tid) {
    using clk = std::chrono::steady_clock;
    const bool is_big = thread_is_big_[tid];
    const int tot = total_items_;
    const int base_c = chunk_size_;
    if (base_c == -1) {
        if (!profile_on_) { (*task_fn_)(tid, tid+1); return; }
        auto begin = clk::now();
        (*task_fn_)(tid, tid+1);
        prof_stats_[tid].compute_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now()-begin).count();
        return;
    }
    const int min_c = (base_c <= 2) ? 1 : (is_big ? 4 : 1);
    const int max_c = is_big ? base_c : std::max(min_c, (base_c / 3) & ~1);
    const int tail_thresh = tot / 3;
    const int big_reserve = (!is_big && tot >= 24) ? std::min(4, std::max(2, base_c / 4)) : 0;

    auto claim = [&](int& r0, int& r1) -> bool {
        int cur = next_item_.load(std::memory_order_relaxed);
        while (cur < tot) {
            int rem = tot - cur;
            if (big_reserve && rem <= big_reserve) return false;
            int c;
            if (rem > tail_thresh) {
                c = max_c;
            } else {
                int guided = is_big ? ((rem * 3) >> 4) : (rem >> 5);
                if (guided >= 4) guided &= ~1;
                c = std::max(min_c, std::min(max_c, guided));
                if (big_reserve && rem - c < big_reserve) c = std::max(1, rem - big_reserve);
            }
            int nxt = std::min(tot, cur + c);
            if (next_item_.compare_exchange_weak(cur, nxt, std::memory_order_relaxed, std::memory_order_relaxed)) {
                r0 = cur;
                r1 = nxt;
                return true;
            }
        }
        return false;
    };

    if (!profile_on_) {
        int r0, r1;
        while (claim(r0, r1)) {
            (*task_fn_)(r0, r1);
        }
        return;
    }
    auto t0 = clk::now();
    uint64_t rsum = 0, csum = 0;
    int r0, r1;
    while (claim(r0, r1)) {
        (*task_fn_)(r0, r1);
        rsum += static_cast<uint64_t>(r1 - r0);
        ++csum;
    }
    auto t1 = clk::now();
    prof_stats_[tid].rows += rsum;
    prof_stats_[tid].chunks += csum;
    prof_stats_[tid].compute_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
}

void HeteroThreadPool::worker_loop(int worker_idx, int cpu_id) {
    pin_current_thread(cpu_id);
    g_is_big_core = thread_is_big_[worker_idx + 1];
    uint64_t seen = 0;
    while (true) {
        // Hybrid spin (stays awake across tight layer GEMVs -> zero futex syscalls!)
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            for (int spin = 0; spin < 40000; ++spin) {
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen) break;
#ifdef __aarch64__
                asm volatile("yield" ::: "memory");
#endif
            }
        }
        if (cur == seen) {
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_seq_cst);
            if (cur == seen) {
                epoch_.wait(seen, std::memory_order_acquire);
                cur = epoch_.load(std::memory_order_acquire);
            }
            sleeping_workers_.fetch_sub(1, std::memory_order_release);
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) return;
        if (!limit_ || worker_idx+1 < limit_) drain_chunks(worker_idx + 1);
        active_workers_.fetch_sub(1, std::memory_order_release);
    }
}

// ============================================================================
// Format Metadata
// ============================================================================
QuantFmt parse_fmt(const char* name) {
    std::string s(name);
    if (s == "rtr1") return QuantFmt::RTR1;
    if (s == "rtr2") return QuantFmt::RTR2;
    if (s == "rtr3") return QuantFmt::RTR3;
    if (s == "rtr4") return QuantFmt::RTR4;
    if (s == "rtr5") return QuantFmt::RTR5;
    if (s == "rtr1p5") return QuantFmt::RTR1P5;
    if (s == "rtr2p25") return QuantFmt::RTR2P25;
    if (s == "rtr2p5") return QuantFmt::RTR2P5;
    if (s == "rtr2p75") return QuantFmt::RTR2P75;
    if (s == "rtr3p5") return QuantFmt::RTR3P5;
    if (s == "lm4") return QuantFmt::LM4;
    if (s == "lm5") return QuantFmt::LM5;
    if (s == "lm6") return QuantFmt::LM6;
    if (s == "lm8") return QuantFmt::LM8;
    if (s == "nvfp4r") return QuantFmt::NVFP4R;
    if (s == "fp16") return QuantFmt::FP16;
    if (s == "mean") return QuantFmt::MEAN;
    throw std::runtime_error("Unknown format: " + s);
}

static void get_rtr_steps(QuantFmt fmt, int steps[4], int& period, int& sum_steps) {
    switch (fmt) {
        case QuantFmt::RTR1:    period = 1; steps[0] = 1; sum_steps = 1; return;
        case QuantFmt::RTR2:    period = 1; steps[0] = 2; sum_steps = 2; return;
        case QuantFmt::RTR3:    period = 1; steps[0] = 3; sum_steps = 3; return;
        case QuantFmt::RTR4:    period = 1; steps[0] = 4; sum_steps = 4; return;
        case QuantFmt::RTR5:    period = 1; steps[0] = 5; sum_steps = 5; return;
        case QuantFmt::RTR1P5:  period = 2; steps[0] = 1; steps[1] = 2; sum_steps = 3; return;
        case QuantFmt::RTR2P5:  period = 2; steps[0] = 2; steps[1] = 3; sum_steps = 5; return;
        case QuantFmt::RTR3P5:  period = 2; steps[0] = 3; steps[1] = 4; sum_steps = 7; return;
        case QuantFmt::RTR2P25: period = 4; steps[0] = 2; steps[1] = 2; steps[2] = 2; steps[3] = 3; sum_steps = 9; return;
        case QuantFmt::RTR2P75: period = 4; steps[0] = 2; steps[1] = 3; steps[2] = 3; steps[3] = 3; sum_steps = 11; return;
        default: throw std::runtime_error("Not an RTR format");
    }
}

int rtr_wpr(int n, QuantFmt fmt) {
    int steps[4], period = 1, sum_steps = 0;
    get_rtr_steps(fmt, steps, period, sum_steps);
    return ((n / period) * sum_steps) / 32;
}

// ============================================================================
// NEON Sylvester FWHT (bit-exact with LookAtMyQuant fwht_pow2_np / rht_in)
// ============================================================================
static void fwht_pow2_inplace_neon(float* y, int n) {
#ifdef __aarch64__
#if defined(__GNUC__) && !defined(__clang__)
    if(n>=32 && n<=8192 && (n&(n-1))==0) {
        fwht::transform<16>(y,n);
        return;
    }
#endif
    // Stage h = 1 (stride 2)
    for (int i = 0; i < n; i += 8) {
        float32x4_t v0 = vld1q_f32(y + i);
        float32x4_t v1 = vld1q_f32(y + i + 4);
        float32x4_t evens = vuzp1q_f32(v0, v1);
        float32x4_t odds  = vuzp2q_f32(v0, v1);
        float32x4_t s = vaddq_f32(evens, odds);
        float32x4_t d = vsubq_f32(evens, odds);
        vst1q_f32(y + i,     vzip1q_f32(s, d));
        vst1q_f32(y + i + 4, vzip2q_f32(s, d));
    }
    // Stage h = 2 (stride 4)
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(y + i);
        float32x2_t lo = vget_low_f32(v);
        float32x2_t hi = vget_high_f32(v);
        vst1q_f32(y + i, vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi)));
    }
    // Stage h >= 4
    for (int h = 4; h < n; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < n; i += step) {
            float* p0 = y + i;
            float* p1 = y + i + h;
            for (int j = 0; j < h; j += 4) {
                float32x4_t a = vld1q_f32(p0 + j);
                float32x4_t b = vld1q_f32(p1 + j);
                vst1q_f32(p0 + j, vaddq_f32(a, b));
                vst1q_f32(p1 + j, vsubq_f32(a, b));
            }
        }
    }
    float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    float32x4_t vs = vdupq_n_f32(inv_sqrt);
    for (int i = 0; i < n; i += 4) {
        vst1q_f32(y + i, vmulq_f32(vld1q_f32(y + i), vs));
    }
#else
    for (int h = 1; h < n; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < h; ++j) {
                float a = y[i + j];
                float b = y[i + j + h];
                y[i + j] = a + b;
                y[i + j + h] = a - b;
            }
        }
    }
    float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) y[i] *= inv_sqrt;
#endif
}

void rht_in_f32(const float* x, const int8_t* signs, float* y, int n) {
    if (signs != nullptr) {
#ifdef __aarch64__
        const uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);
        for (int i = 0; i < n; i += 8) {
            int8x8_t s8 = vld1_s8(signs + i);
            int16x8_t s16 = vmovl_s8(s8);
            int32x4_t s_lo = vmovl_s16(vget_low_s16(s16));
            int32x4_t s_hi = vmovl_s16(vget_high_s16(s16));
            uint32x4_t m_lo = vandq_u32(vreinterpretq_u32_s32(s_lo), sign_bit);
            uint32x4_t m_hi = vandq_u32(vreinterpretq_u32_s32(s_hi), sign_bit);
            uint32x4_t v_lo = vreinterpretq_u32_f32(vld1q_f32(x + i));
            uint32x4_t v_hi = vreinterpretq_u32_f32(vld1q_f32(x + i + 4));
            vst1q_f32(y + i,     vreinterpretq_f32_u32(veorq_u32(v_lo, m_lo)));
            vst1q_f32(y + i + 4, vreinterpretq_f32_u32(veorq_u32(v_hi, m_hi)));
        }
#else
        for (int i = 0; i < n; ++i) y[i] = signs[i] < 0 ? -x[i] : x[i];
#endif
    } else if (y != x) {
        std::memcpy(y, x, static_cast<size_t>(n) * sizeof(float));
    }
    fwht_pow2_inplace_neon(y, n);
}

void rht_out_f32(const float* x, const int8_t* signs, float* y, int n) {
    if (y != x) std::memcpy(y, x, static_cast<size_t>(n) * sizeof(float));
    fwht_pow2_inplace_neon(y, n);
    if (signs != nullptr) {
        for (int i = 0; i < n; ++i) {
            if (signs[i] < 0) y[i] = -y[i];
        }
    }
}

void unpack_signs_bits(const uint8_t* packed, int8_t* out, int n) {
    int bytes = n >> 3;
    for (int i = 0; i < bytes; ++i) {
        uint8_t b = packed[i];
        int base = i << 3;
        out[base + 0] = (b & 0x01) ? 1 : -1;
        out[base + 1] = (b & 0x02) ? 1 : -1;
        out[base + 2] = (b & 0x04) ? 1 : -1;
        out[base + 3] = (b & 0x08) ? 1 : -1;
        out[base + 4] = (b & 0x10) ? 1 : -1;
        out[base + 5] = (b & 0x20) ? 1 : -1;
        out[base + 6] = (b & 0x40) ? 1 : -1;
        out[base + 7] = (b & 0x80) ? 1 : -1;
    }
}

void convert_f32_to_f16(const float* src, uint16_t* dst, int n) {
    int i = 0;
#ifdef __aarch64__
    for (; i + 8 <= n; i += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_fp16_bits(src[i]);
}

void convert_bf16_to_f32(const uint16_t* src, float* dst, int n) {
    int i = 0;
#ifdef __aarch64__
    for (; i + 8 <= n; i += 8) {
        uint16x8_t v = vld1q_u16(src + i);
        uint32x4_t lo = vshll_n_u16(vget_low_u16(v), 16);
        uint32x4_t hi = vshll_n_u16(vget_high_u16(v), 16);
        vst1q_f32(dst + i,     vreinterpretq_f32_u32(lo));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(hi));
    }
#endif
    for (; i < n; ++i) {
        uint32_t u = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(dst + i, &u, 4);
    }
}

void convert_f16_to_f32(const uint16_t* src, float* dst, int n) {
    int i = 0;
#ifdef __aarch64__
    for (; i + 8 <= n; i += 8) {
        float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(v)));
    }
#endif
    for (; i < n; ++i) dst[i] = fp16_bits_to_f32(src[i]);
}

QuantLutI8 quantize_lut_i8(const float* lut_f32, int n) {
    QuantLutI8 out;
    float amax = 1e-12f;
    for (int i = 0; i < n; ++i) {
        float a = std::fabs(lut_f32[i]);
        if (a > amax) amax = a;
    }
    out.scale = amax / 127.0f;
    float inv = 127.0f / amax;
    int padded = std::max(16, n);
    out.table.assign(padded, 0);
    for (int i = 0; i < n; ++i) {
        int v = static_cast<int>(std::nearbyint(lut_f32[i] * inv));
        int8_t s = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        out.table[i] = static_cast<uint8_t>(s);
    }
    if (n == 4096) {
        out.pair_rtr2.resize(16384);
        for (int p = 0; p < 16384; ++p) {
            uint16_t lo = static_cast<uint16_t>(out.table[p & 0xFFF]);
            uint16_t hi = static_cast<uint16_t>(out.table[(p >> 2) & 0xFFF]);
            out.pair_rtr2[p] = static_cast<uint16_t>(lo | (hi << 8));
        }
        out.pair_rtr3.resize(32768);
        for (int p = 0; p < 32768; ++p) {
            uint16_t lo = static_cast<uint16_t>(out.table[p & 0xFFF]);
            uint16_t hi = static_cast<uint16_t>(out.table[(p >> 3) & 0xFFF]);
            out.pair_rtr3[p] = static_cast<uint16_t>(lo | (hi << 8));
        }
    }
    return out;
}

void quantize_x_q8_blk64(const float* x, int8_t* x_q8, float* x_scales, int n) {
    int nb = n >> 6;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 6);
        int8_t* qb = x_q8 + (b << 6);
#ifdef __aarch64__
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; i += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xb + i)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xb + i + 4)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        x_scales[b] = sc;
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < 64; i += 16) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
            int16x8_t p0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t p1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(qb + i, vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
        }
#else
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
        x_scales[b] = sc;
        for (int i = 0; i < 64; ++i) {
            int v = static_cast<int>(std::nearbyint(xb[i] * inv));
            qb[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
#endif
    }
}

void prepare_x_rev(const float* x_hat, float* x_rev_f32, uint16_t* x_rev_f16, int n) {
    for (int j = 0; j < n; ++j) {
        x_rev_f32[j] = x_hat[n - 1 - j];
    }
    if (x_rev_f16 != nullptr) {
        convert_f32_to_f16(x_rev_f32, x_rev_f16, n);
    }
}

void prepare_x_rev_q8_blk64(const float* x_hat, int8_t* x_rev_q8, float* x_rev_scales, int n) {
    alignas(64) float tmp[8192];
    for (int j = 0; j < n; ++j) tmp[j] = x_hat[n - 1 - j];
    quantize_x_q8_blk64(tmp, x_rev_q8, x_rev_scales, n);
}

// ============================================================================
// Single-row decoders (exact parity with codec.py, used by PLE & tests)
// ============================================================================
void decode_rtr_row_f32(const uint32_t* row_u32, float scale, const float* lut_f32,
                        float* out, int n, QuantFmt fmt) {
    int steps[4], period = 1, sum_steps = 0;
    get_rtr_steps(fmt, steps, period, sum_steps);
    int wpr = ((n / period) * sum_steps) / 32;
    int per_off[4];
    for (int i = 0; i < period; ++i) {
        int s = 0;
        for (int k = i + 1; k < period; ++k) s += steps[k];
        per_off[i] = s;
    }
    int n_periods = n / period;
    for (int p = 0; p < n_periods; ++p) {
        int base_bp = (n_periods - 1 - p) * sum_steps;
        for (int j = 0; j < period; ++j) {
            int bp = base_bp + per_off[j];
            int wi = bp >> 5;
            int off = bp & 31;
            uint64_t w0 = static_cast<uint64_t>(row_u32[wi]);
            uint64_t w1 = (wi + 1 < wpr) ? static_cast<uint64_t>(row_u32[wi + 1]) : 0ULL;
            uint64_t pair = w0 | (w1 << 32);
            uint32_t st = static_cast<uint32_t>((pair >> off) & 4095ULL);
            out[p * period + j] = lut_f32[st] * scale;
        }
    }
}

void decode_lm_row_f32(const uint8_t* row_bytes, float scale, const float* lut_f32,
                       float* out, int n, int bits) {
    if (bits == 8) {
        for (int i = 0; i < n; ++i) out[i] = lut_f32[row_bytes[i]] * scale;
    } else if (bits == 4) {
        for (int i = 0; i < n; i += 2) {
            uint8_t b = row_bytes[i >> 1];
            out[i]     = lut_f32[b & 15] * scale;
            out[i + 1] = lut_f32[b >> 4] * scale;
        }
    } else if (bits == 6) {
        for (int i = 0, p = 0; i < n; i += 4, p += 3) {
            uint32_t v = static_cast<uint32_t>(row_bytes[p])
                       | (static_cast<uint32_t>(row_bytes[p + 1]) << 8)
                       | (static_cast<uint32_t>(row_bytes[p + 2]) << 16);
            out[i + 0] = lut_f32[v & 63] * scale;
            out[i + 1] = lut_f32[(v >> 6) & 63] * scale;
            out[i + 2] = lut_f32[(v >> 12) & 63] * scale;
            out[i + 3] = lut_f32[(v >> 18) & 63] * scale;
        }
    } else if (bits == 5) {
        // Every 8 weights = 40 bits = 5 exact bytes!
        for (int i = 0, p = 0; i < n; i += 8, p += 5) {
            uint64_t v = static_cast<uint64_t>(row_bytes[p])
                       | (static_cast<uint64_t>(row_bytes[p + 1]) << 8)
                       | (static_cast<uint64_t>(row_bytes[p + 2]) << 16)
                       | (static_cast<uint64_t>(row_bytes[p + 3]) << 24)
                       | (static_cast<uint64_t>(row_bytes[p + 4]) << 32);
            out[i + 0] = lut_f32[(v >>  0) & 31] * scale;
            out[i + 1] = lut_f32[(v >>  5) & 31] * scale;
            out[i + 2] = lut_f32[(v >> 10) & 31] * scale;
            out[i + 3] = lut_f32[(v >> 15) & 31] * scale;
            out[i + 4] = lut_f32[(v >> 20) & 31] * scale;
            out[i + 5] = lut_f32[(v >> 25) & 31] * scale;
            out[i + 6] = lut_f32[(v >> 30) & 31] * scale;
            out[i + 7] = lut_f32[(v >> 35) & 31] * scale;
        }
    }
}

// ============================================================================
// High-Speed Reverse-Streamed NEON RTR GEMV (K = 1, 2, 3, 4, 5)
//   Since bp[n - 1 - j] = j * K, scanning j = 0 .. n-1 with x_rev[j] = x_hat[n - 1 - j]
//   advances monotonically through the bit stream with ZERO branches!
//   4-row tiling shares x_rev register loads across 4 output rows!
// ============================================================================
template <int K>
static inline uint64_t load_rtr_bits_safe(const uint8_t* row_b, int bit_pos, int total_bytes) {
    int byte_pos = bit_pos >> 3;
    int bit_off  = bit_pos & 7;
    if (__builtin_expect(byte_pos + 8 <= total_bytes, 1)) {
        uint64_t raw;
        std::memcpy(&raw, row_b + byte_pos, 8);
        return raw >> bit_off;
    }
    uint64_t raw = 0;
    int rem = total_bytes - byte_pos;
    if (rem > 0) std::memcpy(&raw, row_b + byte_pos, static_cast<size_t>(rem));
    return raw >> bit_off;
}

template <int K, bool FAST_F16>
static void gemv_rtr_uniform_kernel(
    const uint32_t* __restrict codes,
    const uint16_t* __restrict scales_f16,
    const float* __restrict lut_f32,
    const uint16_t* __restrict lut_f16,
    const float* __restrict x_rev_f32,
    const uint16_t* __restrict x_rev_f16,
    float* __restrict y,
    int r0, int r1, int n,
    bool accumulate, float weight_mul) {

    const int wpr = (n * K) / 32;
    const int row_bytes = wpr * 4;
    const uint8_t* base_b = reinterpret_cast<const uint8_t*>(codes);
    constexpr uint64_t M12 = 0xFFFu;
    // Safe fast-loop bound: bit_pos + 7*K + 12 <= row_bytes*8 AND (bit_pos>>3) + 8 <= row_bytes
    // For K<=4, 8 elements consume 8*K bits, max span is 7*K + 12 + 7 <= 47 <= 64 bits.
    // For K=5, 8 elements span 7*5 + 12 + 7 = 54 <= 64 bits! ALL K=1..5 fit in ONE uint64_t!
    const int safe_limit_bytes = row_bytes - 8;

#ifdef __aarch64__
    const __fp16* lut16 = reinterpret_cast<const __fp16*>(lut_f16);
    const __fp16* x16   = reinterpret_cast<const __fp16*>(x_rev_f16);

    int r = r0;
    // 4-row unrolled hot loop (reuses x_rev in registers across 4 rows!)
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t* p1 = base_b + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t* p2 = base_b + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t* p3 = base_b + static_cast<size_t>(r + 3) * row_bytes;

        float32x4_t a0_lo = vdupq_n_f32(0.0f), a0_hi = vdupq_n_f32(0.0f);
        float32x4_t a1_lo = vdupq_n_f32(0.0f), a1_hi = vdupq_n_f32(0.0f);
        float32x4_t a2_lo = vdupq_n_f32(0.0f), a2_hi = vdupq_n_f32(0.0f);
        float32x4_t a3_lo = vdupq_n_f32(0.0f), a3_hi = vdupq_n_f32(0.0f);

        if constexpr (FAST_F16) {
            for (int blk = 0; blk < n; blk += 256) {
                int blk_end = std::min(blk + 256, n);
                float16x8_t h0 = vdupq_n_f16(0);
                float16x8_t h1 = vdupq_n_f16(0);
                float16x8_t h2 = vdupq_n_f16(0);
                float16x8_t h3 = vdupq_n_f16(0);

                for (int j = blk; j < blk_end; j += 8) {
                    const int bp = j * K;
                    const int by = bp >> 3;
                    const int sh = bp & 7;
                    float16x8_t vx = vld1q_f16(x16 + j);

                    uint64_t b0, b1, b2, b3;
                    if (__builtin_expect(by <= safe_limit_bytes, 1)) {
                        uint64_t r0w, r1w, r2w, r3w;
                        std::memcpy(&r0w, p0 + by, 8);
                        std::memcpy(&r1w, p1 + by, 8);
                        std::memcpy(&r2w, p2 + by, 8);
                        std::memcpy(&r3w, p3 + by, 8);
                        b0 = r0w >> sh; b1 = r1w >> sh; b2 = r2w >> sh; b3 = r3w >> sh;
                    } else {
                        b0 = load_rtr_bits_safe<K>(p0, bp, row_bytes);
                        b1 = load_rtr_bits_safe<K>(p1, bp, row_bytes);
                        b2 = load_rtr_bits_safe<K>(p2, bp, row_bytes);
                        b3 = load_rtr_bits_safe<K>(p3, bp, row_bytes);
                    }

                    auto gather8 = [&](uint64_t b) -> float16x8_t {
                        alignas(16) __fp16 t[8] = {
                            lut16[(b >> (0 * K)) & M12], lut16[(b >> (1 * K)) & M12],
                            lut16[(b >> (2 * K)) & M12], lut16[(b >> (3 * K)) & M12],
                            lut16[(b >> (4 * K)) & M12], lut16[(b >> (5 * K)) & M12],
                            lut16[(b >> (6 * K)) & M12], lut16[(b >> (7 * K)) & M12],
                        };
                        return vld1q_f16(t);
                    };

                    h0 = vfmaq_f16(h0, gather8(b0), vx);
                    h1 = vfmaq_f16(h1, gather8(b1), vx);
                    h2 = vfmaq_f16(h2, gather8(b2), vx);
                    h3 = vfmaq_f16(h3, gather8(b3), vx);
                }
                a0_lo = vaddq_f32(a0_lo, vcvt_f32_f16(vget_low_f16(h0)));
                a0_hi = vaddq_f32(a0_hi, vcvt_f32_f16(vget_high_f16(h0)));
                a1_lo = vaddq_f32(a1_lo, vcvt_f32_f16(vget_low_f16(h1)));
                a1_hi = vaddq_f32(a1_hi, vcvt_f32_f16(vget_high_f16(h1)));
                a2_lo = vaddq_f32(a2_lo, vcvt_f32_f16(vget_low_f16(h2)));
                a2_hi = vaddq_f32(a2_hi, vcvt_f32_f16(vget_high_f16(h2)));
                a3_lo = vaddq_f32(a3_lo, vcvt_f32_f16(vget_low_f16(h3)));
                a3_hi = vaddq_f32(a3_hi, vcvt_f32_f16(vget_high_f16(h3)));
            }
        } else {
            for (int j = 0; j < n; j += 8) {
                const int bp = j * K;
                const int by = bp >> 3;
                const int sh = bp & 7;
                float32x4_t xlo = vld1q_f32(x_rev_f32 + j);
                float32x4_t xhi = vld1q_f32(x_rev_f32 + j + 4);

                uint64_t b0, b1, b2, b3;
                if (__builtin_expect(by <= safe_limit_bytes, 1)) {
                    uint64_t r0w, r1w, r2w, r3w;
                    std::memcpy(&r0w, p0 + by, 8);
                    std::memcpy(&r1w, p1 + by, 8);
                    std::memcpy(&r2w, p2 + by, 8);
                    std::memcpy(&r3w, p3 + by, 8);
                    b0 = r0w >> sh; b1 = r1w >> sh; b2 = r2w >> sh; b3 = r3w >> sh;
                } else {
                    b0 = load_rtr_bits_safe<K>(p0, bp, row_bytes);
                    b1 = load_rtr_bits_safe<K>(p1, bp, row_bytes);
                    b2 = load_rtr_bits_safe<K>(p2, bp, row_bytes);
                    b3 = load_rtr_bits_safe<K>(p3, bp, row_bytes);
                }

                auto mac_f32 = [&](uint64_t b, float32x4_t& lo, float32x4_t& hi) {
                    alignas(16) float t0[4] = {
                        lut_f32[(b >> (0 * K)) & M12], lut_f32[(b >> (1 * K)) & M12],
                        lut_f32[(b >> (2 * K)) & M12], lut_f32[(b >> (3 * K)) & M12],
                    };
                    alignas(16) float t1[4] = {
                        lut_f32[(b >> (4 * K)) & M12], lut_f32[(b >> (5 * K)) & M12],
                        lut_f32[(b >> (6 * K)) & M12], lut_f32[(b >> (7 * K)) & M12],
                    };
                    lo = vfmaq_f32(lo, vld1q_f32(t0), xlo);
                    hi = vfmaq_f32(hi, vld1q_f32(t1), xhi);
                };
                mac_f32(b0, a0_lo, a0_hi);
                mac_f32(b1, a1_lo, a1_hi);
                mac_f32(b2, a2_lo, a2_hi);
                mac_f32(b3, a3_lo, a3_hi);
            }
        }

        float d0 = vaddvq_f32(vaddq_f32(a0_lo, a0_hi)) * fp16_bits_to_f32(scales_f16[r + 0]) * weight_mul;
        float d1 = vaddvq_f32(vaddq_f32(a1_lo, a1_hi)) * fp16_bits_to_f32(scales_f16[r + 1]) * weight_mul;
        float d2 = vaddvq_f32(vaddq_f32(a2_lo, a2_hi)) * fp16_bits_to_f32(scales_f16[r + 2]) * weight_mul;
        float d3 = vaddvq_f32(vaddq_f32(a3_lo, a3_hi)) * fp16_bits_to_f32(scales_f16[r + 3]) * weight_mul;
        if (accumulate) {
            y[r + 0] += d0; y[r + 1] += d1; y[r + 2] += d2; y[r + 3] += d3;
        } else {
            y[r + 0] = d0; y[r + 1] = d1; y[r + 2] = d2; y[r + 3] = d3;
        }
    }

    // Remainder rows
    for (; r < r1; ++r) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r) * row_bytes;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < n; j += 8) {
            uint64_t b = load_rtr_bits_safe<K>(p0, j * K, row_bytes);
            alignas(16) float t0[4] = {
                lut_f32[(b >> (0 * K)) & M12], lut_f32[(b >> (1 * K)) & M12],
                lut_f32[(b >> (2 * K)) & M12], lut_f32[(b >> (3 * K)) & M12],
            };
            alignas(16) float t1[4] = {
                lut_f32[(b >> (4 * K)) & M12], lut_f32[(b >> (5 * K)) & M12],
                lut_f32[(b >> (6 * K)) & M12], lut_f32[(b >> (7 * K)) & M12],
            };
            a0 = vfmaq_f32(a0, vld1q_f32(t0), vld1q_f32(x_rev_f32 + j));
            a1 = vfmaq_f32(a1, vld1q_f32(t1), vld1q_f32(x_rev_f32 + j + 4));
        }
        float d = vaddvq_f32(vaddq_f32(a0, a1)) * fp16_bits_to_f32(scales_f16[r]) * weight_mul;
        if (accumulate) y[r] += d; else y[r] = d;
    }
#else
    (void)lut_f16; (void)x_rev_f16;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r) * row_bytes;
        float acc = 0.0f;
        for (int j = 0; j < n; j += 8) {
            uint64_t b = load_rtr_bits_safe<K>(p0, j * K, row_bytes);
            for (int k = 0; k < 8; ++k) {
                acc += lut_f32[(b >> (k * K)) & M12] * x_rev_f32[j + k];
            }
        }
        float d = acc * fp16_bits_to_f32(scales_f16[r]) * weight_mul;
        if (accumulate) y[r] += d; else y[r] = d;
    }
#endif
}

// General periodic fractional RTR GEMV (rtr1p5, rtr2p25, rtr2p5, rtr2p75, rtr3p5)
static void gemv_rtr_periodic_kernel(
    const uint32_t* codes, const uint16_t* scales_f16, const float* lut_f32,
    const float* x_rev_f32, float* y, int r0, int r1, int n, QuantFmt fmt,
    bool accumulate, float weight_mul) {
    int steps[4], period = 1, sum_steps = 0;
    get_rtr_steps(fmt, steps, period, sum_steps);
    int wpr = ((n / period) * sum_steps) / 32;
    int row_bytes = wpr * 4;
    const uint8_t* base_b = reinterpret_cast<const uint8_t*>(codes);
    // In reverse column order (j = 0..n-1, col = n-1-j):
    // Within each reversed period q = 0 .. (n/period - 1), bit offsets from q*sum_steps are:
    //   rev_off[0] = 0 (last col of period)
    //   rev_off[1] = steps[period - 1]
    //   rev_off[2] = steps[period - 1] + steps[period - 2], ...
    int rev_off[4];
    int acc_b = 0;
    for (int t = 0; t < period; ++t) {
        rev_off[t] = acc_b;
        acc_b += steps[period - 1 - t];
    }
    int n_periods = n / period;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r) * row_bytes;
        float dot = 0.0f;
        for (int q = 0; q < n_periods; ++q) {
            int base_bp = q * sum_steps;
            uint64_t b = load_rtr_bits_safe<4>(p0, base_bp, row_bytes);
            const float* xp = x_rev_f32 + q * period;
            for (int t = 0; t < period; ++t) {
                dot += lut_f32[(b >> rev_off[t]) & 0xFFFu] * xp[t];
            }
        }
        float d = dot * fp16_bits_to_f32(scales_f16[r]) * weight_mul;
        if (accumulate) y[r] += d; else y[r] = d;
    }
}

void gemv_rtr_rows(
    const uint32_t* codes, const uint16_t* scales_f16,
    const float* lut_f32, const uint16_t* lut_f16,
    const float* x_rev_f32, const uint16_t* x_rev_f16,
    float* y, int r0, int r1, int n,
    QuantFmt fmt, bool fast_f16, bool accumulate, float weight_mul) {

    bool use_f16 = fast_f16 && (lut_f16 != nullptr) && (x_rev_f16 != nullptr);
    switch (fmt) {
        case QuantFmt::RTR1:
            if (use_f16) gemv_rtr_uniform_kernel<1, true>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_rtr_uniform_kernel<1, false>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        case QuantFmt::RTR2:
            if (use_f16) gemv_rtr_uniform_kernel<2, true>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_rtr_uniform_kernel<2, false>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        case QuantFmt::RTR3:
            if (use_f16) gemv_rtr_uniform_kernel<3, true>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_rtr_uniform_kernel<3, false>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        case QuantFmt::RTR4:
            if (use_f16) gemv_rtr_uniform_kernel<4, true>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_rtr_uniform_kernel<4, false>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        case QuantFmt::RTR5:
            if (use_f16) gemv_rtr_uniform_kernel<5, true>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_rtr_uniform_kernel<5, false>(codes, scales_f16, lut_f32, lut_f16, x_rev_f32, x_rev_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        default:
            gemv_rtr_periodic_kernel(codes, scales_f16, lut_f32, x_rev_f32, y, r0, r1, n, fmt, accumulate, weight_mul);
            return;
    }
}

// ============================================================================
// High-Speed 4-Row Unrolled NEON Lloyd-Max GEMV (lm4, lm5, lm6, lm8)
// ============================================================================
template <int BITS, bool FAST_F16>
static void gemv_lm_kernel(
    const uint8_t* __restrict codes,
    const uint16_t* __restrict scales_f16,
    const float* __restrict lut_f32,
    const uint16_t* __restrict lut_f16,
    const float* __restrict x_f32,
    const uint16_t* __restrict x_f16,
    float* __restrict y,
    int r0, int r1, int n,
    bool accumulate, float weight_mul) {

    const int row_bytes = (n * BITS) / 8;

#ifdef __aarch64__
    const __fp16* lut16 = reinterpret_cast<const __fp16*>(lut_f16);
    const __fp16* x16   = reinterpret_cast<const __fp16*>(x_f16);

    auto load8_f16 = [&](const uint8_t* p, int c) -> float16x8_t {
        if constexpr (BITS == 8) {
            const uint8_t* q = p + c;
            alignas(16) __fp16 t[8] = {
                lut16[q[0]], lut16[q[1]], lut16[q[2]], lut16[q[3]],
                lut16[q[4]], lut16[q[5]], lut16[q[6]], lut16[q[7]],
            };
            return vld1q_f16(t);
        } else if constexpr (BITS == 6) {
            const uint8_t* q = p + ((c >> 2) * 3);
            uint32_t v0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) | (static_cast<uint32_t>(q[2]) << 16);
            uint32_t v1 = static_cast<uint32_t>(q[3]) | (static_cast<uint32_t>(q[4]) << 8) | (static_cast<uint32_t>(q[5]) << 16);
            alignas(16) __fp16 t[8] = {
                lut16[v0 & 63], lut16[(v0 >> 6) & 63], lut16[(v0 >> 12) & 63], lut16[(v0 >> 18) & 63],
                lut16[v1 & 63], lut16[(v1 >> 6) & 63], lut16[(v1 >> 12) & 63], lut16[(v1 >> 18) & 63],
            };
            return vld1q_f16(t);
        } else if constexpr (BITS == 5) {
            const uint8_t* q = p + ((c >> 3) * 5);
            uint64_t v = static_cast<uint64_t>(q[0])
                       | (static_cast<uint64_t>(q[1]) << 8)
                       | (static_cast<uint64_t>(q[2]) << 16)
                       | (static_cast<uint64_t>(q[3]) << 24)
                       | (static_cast<uint64_t>(q[4]) << 32);
            alignas(16) __fp16 t[8] = {
                lut16[(v >>  0) & 31], lut16[(v >>  5) & 31], lut16[(v >> 10) & 31], lut16[(v >> 15) & 31],
                lut16[(v >> 20) & 31], lut16[(v >> 25) & 31], lut16[(v >> 30) & 31], lut16[(v >> 35) & 31],
            };
            return vld1q_f16(t);
        } else { // BITS == 4
            const uint8_t* q = p + (c >> 1);
            alignas(16) __fp16 t[8] = {
                lut16[q[0] & 15], lut16[q[0] >> 4], lut16[q[1] & 15], lut16[q[1] >> 4],
                lut16[q[2] & 15], lut16[q[2] >> 4], lut16[q[3] & 15], lut16[q[3] >> 4],
            };
            return vld1q_f16(t);
        }
    };

    auto mac8_f32 = [&](const uint8_t* p, int c, float32x4_t xlo, float32x4_t xhi,
                        float32x4_t& alo, float32x4_t& ahi) {
        alignas(16) float t0[4], t1[4];
        if constexpr (BITS == 8) {
            const uint8_t* q = p + c;
            t0[0] = lut_f32[q[0]]; t0[1] = lut_f32[q[1]]; t0[2] = lut_f32[q[2]]; t0[3] = lut_f32[q[3]];
            t1[0] = lut_f32[q[4]]; t1[1] = lut_f32[q[5]]; t1[2] = lut_f32[q[6]]; t1[3] = lut_f32[q[7]];
        } else if constexpr (BITS == 6) {
            const uint8_t* q = p + ((c >> 2) * 3);
            uint32_t v0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) | (static_cast<uint32_t>(q[2]) << 16);
            uint32_t v1 = static_cast<uint32_t>(q[3]) | (static_cast<uint32_t>(q[4]) << 8) | (static_cast<uint32_t>(q[5]) << 16);
            t0[0] = lut_f32[v0 & 63]; t0[1] = lut_f32[(v0 >> 6) & 63]; t0[2] = lut_f32[(v0 >> 12) & 63]; t0[3] = lut_f32[(v0 >> 18) & 63];
            t1[0] = lut_f32[v1 & 63]; t1[1] = lut_f32[(v1 >> 6) & 63]; t1[2] = lut_f32[(v1 >> 12) & 63]; t1[3] = lut_f32[(v1 >> 18) & 63];
        } else if constexpr (BITS == 5) {
            const uint8_t* q = p + ((c >> 3) * 5);
            uint64_t v = static_cast<uint64_t>(q[0]) | (static_cast<uint64_t>(q[1]) << 8)
                       | (static_cast<uint64_t>(q[2]) << 16) | (static_cast<uint64_t>(q[3]) << 24)
                       | (static_cast<uint64_t>(q[4]) << 32);
            t0[0] = lut_f32[(v >>  0) & 31]; t0[1] = lut_f32[(v >>  5) & 31]; t0[2] = lut_f32[(v >> 10) & 31]; t0[3] = lut_f32[(v >> 15) & 31];
            t1[0] = lut_f32[(v >> 20) & 31]; t1[1] = lut_f32[(v >> 25) & 31]; t1[2] = lut_f32[(v >> 30) & 31]; t1[3] = lut_f32[(v >> 35) & 31];
        } else {
            const uint8_t* q = p + (c >> 1);
            t0[0] = lut_f32[q[0] & 15]; t0[1] = lut_f32[q[0] >> 4]; t0[2] = lut_f32[q[1] & 15]; t0[3] = lut_f32[q[1] >> 4];
            t1[0] = lut_f32[q[2] & 15]; t1[1] = lut_f32[q[2] >> 4]; t1[2] = lut_f32[q[3] & 15]; t1[3] = lut_f32[q[3] >> 4];
        }
        alo = vfmaq_f32(alo, vld1q_f32(t0), xlo);
        ahi = vfmaq_f32(ahi, vld1q_f32(t1), xhi);
    };

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* p0 = codes + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t* p1 = codes + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t* p2 = codes + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t* p3 = codes + static_cast<size_t>(r + 3) * row_bytes;

        float32x4_t a0_lo = vdupq_n_f32(0.0f), a0_hi = vdupq_n_f32(0.0f);
        float32x4_t a1_lo = vdupq_n_f32(0.0f), a1_hi = vdupq_n_f32(0.0f);
        float32x4_t a2_lo = vdupq_n_f32(0.0f), a2_hi = vdupq_n_f32(0.0f);
        float32x4_t a3_lo = vdupq_n_f32(0.0f), a3_hi = vdupq_n_f32(0.0f);

        if constexpr (FAST_F16) {
            for (int blk = 0; blk < n; blk += 256) {
                int blk_end = std::min(blk + 256, n);
                float16x8_t h0 = vdupq_n_f16(0), h1 = vdupq_n_f16(0);
                float16x8_t h2 = vdupq_n_f16(0), h3 = vdupq_n_f16(0);
                for (int c = blk; c < blk_end; c += 8) {
                    float16x8_t vx = vld1q_f16(x16 + c);
                    h0 = vfmaq_f16(h0, load8_f16(p0, c), vx);
                    h1 = vfmaq_f16(h1, load8_f16(p1, c), vx);
                    h2 = vfmaq_f16(h2, load8_f16(p2, c), vx);
                    h3 = vfmaq_f16(h3, load8_f16(p3, c), vx);
                }
                a0_lo = vaddq_f32(a0_lo, vcvt_f32_f16(vget_low_f16(h0)));
                a0_hi = vaddq_f32(a0_hi, vcvt_f32_f16(vget_high_f16(h0)));
                a1_lo = vaddq_f32(a1_lo, vcvt_f32_f16(vget_low_f16(h1)));
                a1_hi = vaddq_f32(a1_hi, vcvt_f32_f16(vget_high_f16(h1)));
                a2_lo = vaddq_f32(a2_lo, vcvt_f32_f16(vget_low_f16(h2)));
                a2_hi = vaddq_f32(a2_hi, vcvt_f32_f16(vget_high_f16(h2)));
                a3_lo = vaddq_f32(a3_lo, vcvt_f32_f16(vget_low_f16(h3)));
                a3_hi = vaddq_f32(a3_hi, vcvt_f32_f16(vget_high_f16(h3)));
            }
        } else {
            for (int c = 0; c < n; c += 8) {
                float32x4_t xlo = vld1q_f32(x_f32 + c);
                float32x4_t xhi = vld1q_f32(x_f32 + c + 4);
                mac8_f32(p0, c, xlo, xhi, a0_lo, a0_hi);
                mac8_f32(p1, c, xlo, xhi, a1_lo, a1_hi);
                mac8_f32(p2, c, xlo, xhi, a2_lo, a2_hi);
                mac8_f32(p3, c, xlo, xhi, a3_lo, a3_hi);
            }
        }

        float d0 = vaddvq_f32(vaddq_f32(a0_lo, a0_hi)) * fp16_bits_to_f32(scales_f16[r + 0]) * weight_mul;
        float d1 = vaddvq_f32(vaddq_f32(a1_lo, a1_hi)) * fp16_bits_to_f32(scales_f16[r + 1]) * weight_mul;
        float d2 = vaddvq_f32(vaddq_f32(a2_lo, a2_hi)) * fp16_bits_to_f32(scales_f16[r + 2]) * weight_mul;
        float d3 = vaddvq_f32(vaddq_f32(a3_lo, a3_hi)) * fp16_bits_to_f32(scales_f16[r + 3]) * weight_mul;
        if (accumulate) {
            y[r + 0] += d0; y[r + 1] += d1; y[r + 2] += d2; y[r + 3] += d3;
        } else {
            y[r + 0] = d0; y[r + 1] = d1; y[r + 2] = d2; y[r + 3] = d3;
        }
    }

    for (; r < r1; ++r) {
        const uint8_t* p0 = codes + static_cast<size_t>(r) * row_bytes;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < n; c += 8) {
            mac8_f32(p0, c, vld1q_f32(x_f32 + c), vld1q_f32(x_f32 + c + 4), a0, a1);
        }
        float d = vaddvq_f32(vaddq_f32(a0, a1)) * fp16_bits_to_f32(scales_f16[r]) * weight_mul;
        if (accumulate) y[r] += d; else y[r] = d;
    }
#else
    (void)lut_f16; (void)x_f16;
    std::vector<float> tmp(n);
    for (int r = r0; r < r1; ++r) {
        decode_lm_row_f32(codes + static_cast<size_t>(r) * row_bytes,
                          fp16_bits_to_f32(scales_f16[r]), lut_f32, tmp.data(), n, BITS);
        float acc = 0.0f;
        for (int c = 0; c < n; ++c) acc += tmp[c] * x_f32[c];
        float d = acc * weight_mul;
        if (accumulate) y[r] += d; else y[r] = d;
    }
#endif
}

void gemv_lm_rows(
    const uint8_t* codes, const uint16_t* scales_f16,
    const float* lut_f32, const uint16_t* lut_f16,
    const float* x_f32, const uint16_t* x_f16,
    float* y, int r0, int r1, int n, int bits,
    bool fast_f16, bool accumulate, float weight_mul) {

    bool use_f16 = fast_f16 && (lut_f16 != nullptr) && (x_f16 != nullptr);
    switch (bits) {
        case 8:
            if (use_f16) gemv_lm_kernel<8, true>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_lm_kernel<8, false>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        case 6:
            if (use_f16) gemv_lm_kernel<6, true>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_lm_kernel<6, false>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        case 5:
            if (use_f16) gemv_lm_kernel<5, true>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_lm_kernel<5, false>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        case 4:
            if (use_f16) gemv_lm_kernel<4, true>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            else         gemv_lm_kernel<4, false>(codes, scales_f16, lut_f32, lut_f16, x_f32, x_f16, y, r0, r1, n, accumulate, weight_mul);
            return;
        default:
            throw std::runtime_error("Unsupported LM bits");
    }
}

// ============================================================================
// ROUND 2: Zero-STLF GPR-Packed 4KB-LUT + ARM64 SDOT (vdotq_s32) RTR GEMV
//   - Eliminates 100% of stack Store-To-Load Forwarding (STLF) stalls
//   - 4 KB INT8 LUT fits in 1/8 of Cortex-A55 L1d (32 KB) and 1/16 of A76 L1d
//   - 16 MACs per vdotq_s32 instruction, 4-row unrolled sharing vx registers
// ============================================================================
template <int K>
static void gemv_rtr_sdot_kernel(
    const uint32_t* __restrict codes,
    const uint16_t* __restrict scales_f16,
    const uint8_t* __restrict lut_u8,
    float lut_scale,
    const int8_t* __restrict x_rev_q8,
    const float* __restrict x_rev_scales,
    float* __restrict y,
    int r0, int r1, int n,
    bool accumulate, float weight_mul,
    const uint16_t* __restrict pair_rtr2 = nullptr,
    const uint16_t* __restrict pair_rtr3 = nullptr) {

    const int wpr = (n * K) / 32;
    const int row_bytes = wpr * 4;
    const uint8_t* base_b = reinterpret_cast<const uint8_t*>(codes);
    const int safe_limit_bytes = row_bytes - 8;
    constexpr uint64_t M12 = 0xFFFu;
    constexpr uint64_t M14 = 0x3FFFu;
    constexpr uint64_t M15 = 0x7FFFu;
    const float global_mul = lut_scale * weight_mul;

#ifdef __aarch64__
    // Core-aware Pair-LUT: A76 (64KB L1d) wins +33% with 64KB pair_rtr3; A55 (32KB L1d) wins with 4KB lut_u8!
    [[maybe_unused]] const bool use_pair3 = (K == 3) && g_is_big_core && (pair_rtr3 != nullptr);

    auto pack8_u64 = [&](uint64_t b) -> uint64_t {
        if constexpr (K == 2) {
            if (pair_rtr2 != nullptr) {
                uint64_t r = static_cast<uint64_t>(pair_rtr2[(b >>  0) & M14]);
                r |= static_cast<uint64_t>(pair_rtr2[(b >>  4) & M14]) << 16;
                r |= static_cast<uint64_t>(pair_rtr2[(b >>  8) & M14]) << 32;
                r |= static_cast<uint64_t>(pair_rtr2[(b >> 12) & M14]) << 48;
                return r;
            }
        } else if constexpr (K == 3) {
            if (use_pair3) {
                uint64_t r = static_cast<uint64_t>(pair_rtr3[(b >>  0) & M15]);
                r |= static_cast<uint64_t>(pair_rtr3[(b >>  6) & M15]) << 16;
                r |= static_cast<uint64_t>(pair_rtr3[(b >> 12) & M15]) << 32;
                r |= static_cast<uint64_t>(pair_rtr3[(b >> 18) & M15]) << 48;
                return r;
            }
        }
        uint64_t r = static_cast<uint64_t>(lut_u8[(b >> (0 * K)) & M12]);
        r |= static_cast<uint64_t>(lut_u8[(b >> (1 * K)) & M12]) << 8;
        r |= static_cast<uint64_t>(lut_u8[(b >> (2 * K)) & M12]) << 16;
        r |= static_cast<uint64_t>(lut_u8[(b >> (3 * K)) & M12]) << 24;
        r |= static_cast<uint64_t>(lut_u8[(b >> (4 * K)) & M12]) << 32;
        r |= static_cast<uint64_t>(lut_u8[(b >> (5 * K)) & M12]) << 40;
        r |= static_cast<uint64_t>(lut_u8[(b >> (6 * K)) & M12]) << 48;
        r |= static_cast<uint64_t>(lut_u8[(b >> (7 * K)) & M12]) << 56;
        return r;
    };

    auto load16_s8 = [&](const uint8_t* p, int j) -> int8x16_t {
        if constexpr (K == 2 || K == 3) {
            // K=2: 15*2+12+7 = 49 <= 64 bits; K=3: 15*3+12+7 = 64 <= 64 bits -> ONE load!
            const int bp = j * K;
            const int by = bp >> 3;
            uint64_t b;
            if (__builtin_expect(by <= safe_limit_bytes, 1)) {
                uint64_t rw; std::memcpy(&rw, p + by, 8);
                b = rw >> (bp & 7);
            } else {
                b = load_rtr_bits_safe<K>(p, bp, row_bytes);
            }
            uint64_t lo = pack8_u64(b);
            uint64_t hi = pack8_u64(b >> (8 * K));
            return vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
        } else {
            const int bp0 = j * K;
            const int bp1 = (j + 8) * K;
            const int by0 = bp0 >> 3;
            const int by1 = bp1 >> 3;
            uint64_t b0, b1;
            if (__builtin_expect(by1 <= safe_limit_bytes, 1)) {
                uint64_t rw0, rw1;
                std::memcpy(&rw0, p + by0, 8);
                std::memcpy(&rw1, p + by1, 8);
                b0 = rw0 >> (bp0 & 7);
                b1 = rw1 >> (bp1 & 7);
            } else {
                b0 = load_rtr_bits_safe<K>(p, bp0, row_bytes);
                b1 = load_rtr_bits_safe<K>(p, bp1, row_bytes);
            }
            uint64_t lo = pack8_u64(b0);
            uint64_t hi = pack8_u64(b1);
            return vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
        }
    };

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t* p1 = base_b + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t* p2 = base_b + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t* p3 = base_b + static_cast<size_t>(r + 3) * row_bytes;

        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        int nb = n >> 6;
        for (int b = 0; b < nb; ++b) {
            const int j0 = b << 6;
            const int8_t* xp = x_rev_q8 + j0;
            int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
            int32x4_t s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);

            int pfb = ((j0 + 64) * K) >> 3;
            if (pfb < row_bytes) {
                __builtin_prefetch(p0 + pfb, 0, 0);
                __builtin_prefetch(p1 + pfb, 0, 0);
                __builtin_prefetch(p2 + pfb, 0, 0);
                __builtin_prefetch(p3 + pfb, 0, 0);
            }

            for (int off = 0; off < 64; off += 16) {
                int8x16_t vx = vld1q_s8(xp + off);
                s0 = vdotq_s32(s0, load16_s8(p0, j0 + off), vx);
                s1 = vdotq_s32(s1, load16_s8(p1, j0 + off), vx);
                s2 = vdotq_s32(s2, load16_s8(p2, j0 + off), vx);
                s3 = vdotq_s32(s3, load16_s8(p3, j0 + off), vx);
            }
            float xs = x_rev_scales[b];
            f0 += static_cast<float>(vaddvq_s32(s0)) * xs;
            f1 += static_cast<float>(vaddvq_s32(s1)) * xs;
            f2 += static_cast<float>(vaddvq_s32(s2)) * xs;
            f3 += static_cast<float>(vaddvq_s32(s3)) * xs;
        }

        float d0 = f0 * fp16_bits_to_f32(scales_f16[r + 0]) * global_mul;
        float d1 = f1 * fp16_bits_to_f32(scales_f16[r + 1]) * global_mul;
        float d2 = f2 * fp16_bits_to_f32(scales_f16[r + 2]) * global_mul;
        float d3 = f3 * fp16_bits_to_f32(scales_f16[r + 3]) * global_mul;
        if (accumulate) {
            y[r + 0] += d0; y[r + 1] += d1; y[r + 2] += d2; y[r + 3] += d3;
        } else {
            y[r + 0] = d0; y[r + 1] = d1; y[r + 2] = d2; y[r + 3] = d3;
        }
    }

    for (; r < r1; ++r) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r) * row_bytes;
        float f0 = 0.0f;
        int nb = n >> 6;
        for (int b = 0; b < nb; ++b) {
            const int j0 = b << 6;
            int32x4_t s0 = vdupq_n_s32(0);
            for (int off = 0; off < 64; off += 16) {
                s0 = vdotq_s32(s0, load16_s8(p0, j0 + off), vld1q_s8(x_rev_q8 + j0 + off));
            }
            f0 += static_cast<float>(vaddvq_s32(s0)) * x_rev_scales[b];
        }
        float d0 = f0 * fp16_bits_to_f32(scales_f16[r]) * global_mul;
        if (accumulate) y[r] += d0; else y[r] = d0;
    }
#else
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r) * row_bytes;
        float f0 = 0.0f;
        int nb = n >> 6;
        for (int b = 0; b < nb; ++b) {
            int j0 = b << 6;
            int32_t acc = 0;
            for (int off = 0; off < 64; off += 8) {
                uint64_t bits = load_rtr_bits_safe<K>(p0, (j0 + off) * K, row_bytes);
                for (int k = 0; k < 8; ++k) {
                    int8_t w = static_cast<int8_t>(lut_u8[(bits >> (k * K)) & M12]);
                    acc += static_cast<int32_t>(w) * static_cast<int32_t>(x_rev_q8[j0 + off + k]);
                }
            }
            f0 += static_cast<float>(acc) * x_rev_scales[b];
        }
        float d0 = f0 * fp16_bits_to_f32(scales_f16[r]) * global_mul;
        if (accumulate) y[r] += d0; else y[r] = d0;
    }
#endif
}

void gemv_rtr_sdot_rows(
    const uint32_t* codes, const uint16_t* scales_f16,
    const uint8_t* lut_u8, float lut_scale,
    const int8_t* x_rev_q8, const float* x_rev_scales,
    float* y, int r0, int r1, int n, QuantFmt fmt,
    bool accumulate, float weight_mul,
    const uint16_t* pair_rtr2,
    const uint16_t* pair_rtr3) {
    switch (fmt) {
        case QuantFmt::RTR1: gemv_rtr_sdot_kernel<1>(codes, scales_f16, lut_u8, lut_scale, x_rev_q8, x_rev_scales, y, r0, r1, n, accumulate, weight_mul); return;
        case QuantFmt::RTR2: gemv_rtr_sdot_kernel<2>(codes, scales_f16, lut_u8, lut_scale, x_rev_q8, x_rev_scales, y, r0, r1, n, accumulate, weight_mul, pair_rtr2, nullptr); return;
        case QuantFmt::RTR3: gemv_rtr_sdot_kernel<3>(codes, scales_f16, lut_u8, lut_scale, x_rev_q8, x_rev_scales, y, r0, r1, n, accumulate, weight_mul, nullptr, pair_rtr3); return;
        case QuantFmt::RTR4: gemv_rtr_sdot_kernel<4>(codes, scales_f16, lut_u8, lut_scale, x_rev_q8, x_rev_scales, y, r0, r1, n, accumulate, weight_mul); return;
        case QuantFmt::RTR5: gemv_rtr_sdot_kernel<5>(codes, scales_f16, lut_u8, lut_scale, x_rev_q8, x_rev_scales, y, r0, r1, n, accumulate, weight_mul); return;
        default: throw std::runtime_error("gemv_rtr_sdot_rows supports uniform rtr1..rtr5");
    }
}

// ============================================================================
// ROUND 3/5: Batched B-token RTR SDOT GEMM (decodes weights ONCE for B tokens!)
// ============================================================================
template <int K, int BS>
static void gemm_rtr_sdot_batch_kernel(
    const uint32_t* __restrict codes,
    const uint16_t* __restrict scales_f16,
    const uint8_t* __restrict lut_u8,
    const uint16_t* __restrict pair_rtr2,
    const uint16_t* __restrict pair_rtr3,
    float lut_scale,
    const int8_t* const* x_rev_q8_ptrs,
    const float* const* x_rev_scale_ptrs,
    float* const* y_ptrs,
    const float* weight_muls,
    int r0, int r1, int n,
    bool accumulate) {

    const int wpr = (n * K) / 32;
    const int row_bytes = wpr * 4;
    const uint8_t* base_b = reinterpret_cast<const uint8_t*>(codes);
    const int safe_limit_bytes = row_bytes - 8;
    constexpr uint64_t M12 = 0xFFFu;
    constexpr uint64_t M14 = 0x3FFFu;
    constexpr uint64_t M15 = 0x7FFFu;

#ifdef __aarch64__
    [[maybe_unused]] const bool use_pair3 = (K == 3) && g_is_big_core && (pair_rtr3 != nullptr);

    auto pack8_u64 = [&](uint64_t b) -> uint64_t {
        if constexpr (K == 2) {
            if (pair_rtr2 != nullptr) {
                uint64_t r = static_cast<uint64_t>(pair_rtr2[(b >>  0) & M14]);
                r |= static_cast<uint64_t>(pair_rtr2[(b >>  4) & M14]) << 16;
                r |= static_cast<uint64_t>(pair_rtr2[(b >>  8) & M14]) << 32;
                r |= static_cast<uint64_t>(pair_rtr2[(b >> 12) & M14]) << 48;
                return r;
            }
        } else if constexpr (K == 3) {
            if (use_pair3) {
                uint64_t r = static_cast<uint64_t>(pair_rtr3[(b >>  0) & M15]);
                r |= static_cast<uint64_t>(pair_rtr3[(b >>  6) & M15]) << 16;
                r |= static_cast<uint64_t>(pair_rtr3[(b >> 12) & M15]) << 32;
                r |= static_cast<uint64_t>(pair_rtr3[(b >> 18) & M15]) << 48;
                return r;
            }
        }
        uint64_t r = static_cast<uint64_t>(lut_u8[(b >> (0 * K)) & M12]);
        r |= static_cast<uint64_t>(lut_u8[(b >> (1 * K)) & M12]) << 8;
        r |= static_cast<uint64_t>(lut_u8[(b >> (2 * K)) & M12]) << 16;
        r |= static_cast<uint64_t>(lut_u8[(b >> (3 * K)) & M12]) << 24;
        r |= static_cast<uint64_t>(lut_u8[(b >> (4 * K)) & M12]) << 32;
        r |= static_cast<uint64_t>(lut_u8[(b >> (5 * K)) & M12]) << 40;
        r |= static_cast<uint64_t>(lut_u8[(b >> (6 * K)) & M12]) << 48;
        r |= static_cast<uint64_t>(lut_u8[(b >> (7 * K)) & M12]) << 56;
        return r;
    };

    auto load16_s8 = [&](const uint8_t* p, int j) -> int8x16_t {
        if constexpr (K == 2 || K == 3) {
            const int bp = j * K;
            const int by = bp >> 3;
            uint64_t b;
            if (__builtin_expect(by <= safe_limit_bytes, 1)) {
                uint64_t rw; std::memcpy(&rw, p + by, 8);
                b = rw >> (bp & 7);
            } else {
                b = load_rtr_bits_safe<K>(p, bp, row_bytes);
            }
            uint64_t lo = pack8_u64(b);
            uint64_t hi = pack8_u64(b >> (8 * K));
            return vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
        } else {
            const int bp0 = j * K;
            const int bp1 = (j + 8) * K;
            const int by0 = bp0 >> 3;
            const int by1 = bp1 >> 3;
            uint64_t b0, b1;
            if (__builtin_expect(by1 <= safe_limit_bytes, 1)) {
                uint64_t rw0, rw1;
                std::memcpy(&rw0, p + by0, 8);
                std::memcpy(&rw1, p + by1, 8);
                b0 = rw0 >> (bp0 & 7);
                b1 = rw1 >> (bp1 & 7);
            } else {
                b0 = load_rtr_bits_safe<K>(p, bp0, row_bytes);
                b1 = load_rtr_bits_safe<K>(p, bp1, row_bytes);
            }
            uint64_t lo = pack8_u64(b0);
            uint64_t hi = pack8_u64(b1);
            return vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
        }
    };

    const int nb = n >> 6;
    float wmul_arr[BS];
    for (int t = 0; t < BS; ++t) wmul_arr[t] = (weight_muls ? weight_muls[t] : 1.0f) * lut_scale;

    int r = r0;
    if constexpr (BS <= 5) {
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* p0 = base_b + static_cast<size_t>(r + 0) * row_bytes;
            const uint8_t* p1 = base_b + static_cast<size_t>(r + 1) * row_bytes;
            float f0[BS] = {}, f1[BS] = {};
            for (int b = 0; b < nb; ++b) {
                const int j0 = b << 6;
                int pfb = ((j0 + 64) * K) >> 3;
                if (pfb < row_bytes) {
                    __builtin_prefetch(p0 + pfb, 0, 0);
                    __builtin_prefetch(p1 + pfb, 0, 0);
                }
                int32x4_t s0[BS], s1[BS];
                for (int t = 0; t < BS; ++t) { s0[t] = vdupq_n_s32(0); s1[t] = vdupq_n_s32(0); }
                for (int off = 0; off < 64; off += 16) {
                    int8x16_t w0 = load16_s8(p0, j0 + off);
                    int8x16_t w1 = load16_s8(p1, j0 + off);
                    for (int t = 0; t < BS; ++t) {
                        int8x16_t vx = vld1q_s8(x_rev_q8_ptrs[t] + j0 + off);
                        s0[t] = vdotq_s32(s0[t], w0, vx);
                        s1[t] = vdotq_s32(s1[t], w1, vx);
                    }
                }
                for (int t = 0; t < BS; ++t) {
                    float xs = x_rev_scale_ptrs[t][b];
                    f0[t] += static_cast<float>(vaddvq_s32(s0[t])) * xs;
                    f1[t] += static_cast<float>(vaddvq_s32(s1[t])) * xs;
                }
            }
            float sc0 = fp16_bits_to_f32(scales_f16[r + 0]);
            float sc1 = fp16_bits_to_f32(scales_f16[r + 1]);
            for (int t = 0; t < BS; ++t) {
                float d0 = f0[t] * sc0 * wmul_arr[t];
                float d1 = f1[t] * sc1 * wmul_arr[t];
                if (accumulate) { y_ptrs[t][r + 0] += d0; y_ptrs[t][r + 1] += d1; }
                else            { y_ptrs[t][r + 0]  = d0; y_ptrs[t][r + 1]  = d1; }
            }
        }
    }

    for (; r < r1; ++r) {
        const uint8_t* p0 = base_b + static_cast<size_t>(r) * row_bytes;
        float f0[BS] = {};
        for (int b = 0; b < nb; ++b) {
            const int j0 = b << 6;
            int pfb = ((j0 + 64) * K) >> 3;
            if (pfb < row_bytes) __builtin_prefetch(p0 + pfb, 0, 0);
            int32x4_t s0[BS];
            for (int t = 0; t < BS; ++t) s0[t] = vdupq_n_s32(0);
            for (int off = 0; off < 64; off += 16) {
                int8x16_t w0 = load16_s8(p0, j0 + off);
                for (int t = 0; t < BS; ++t) {
                    s0[t] = vdotq_s32(s0[t], w0, vld1q_s8(x_rev_q8_ptrs[t] + j0 + off));
                }
            }
            for (int t = 0; t < BS; ++t) {
                f0[t] += static_cast<float>(vaddvq_s32(s0[t])) * x_rev_scale_ptrs[t][b];
            }
        }
        float sc0 = fp16_bits_to_f32(scales_f16[r]);
        for (int t = 0; t < BS; ++t) {
            float d0 = f0[t] * sc0 * wmul_arr[t];
            if (accumulate) y_ptrs[t][r] += d0; else y_ptrs[t][r] = d0;
        }
    }
#else
    for (int t = 0; t < BS; ++t) {
        gemv_rtr_sdot_kernel<K>(codes, scales_f16, lut_u8, lut_scale,
                                x_rev_q8_ptrs[t], x_rev_scale_ptrs[t], y_ptrs[t],
                                r0, r1, n, accumulate, weight_muls ? weight_muls[t] : 1.0f);
    }
#endif
}

template <int K>
static void dispatch_rtr_sdot_batch_k(
    const uint32_t* codes, const uint16_t* scales_f16,
    const uint8_t* lut_u8, const uint16_t* pair_rtr2, const uint16_t* pair_rtr3, float lut_scale,
    const int8_t* const* x_ptrs, const float* const* sc_ptrs,
    float* const* y_ptrs, const float* wmuls, int B,
    int r0, int r1, int n, bool accumulate) {
    int off = 0;
    while (off < B) {
        int rem = B - off;
        if (rem >= 5) {
            gemm_rtr_sdot_batch_kernel<K, 5>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale,
                                             x_ptrs + off, sc_ptrs + off, y_ptrs + off,
                                             wmuls ? wmuls + off : nullptr, r0, r1, n, accumulate);
            off += 5;
        } else if (rem == 4) {
            gemm_rtr_sdot_batch_kernel<K, 4>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale,
                                             x_ptrs + off, sc_ptrs + off, y_ptrs + off,
                                             wmuls ? wmuls + off : nullptr, r0, r1, n, accumulate);
            off += 4;
        } else if (rem == 3) {
            gemm_rtr_sdot_batch_kernel<K, 3>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale,
                                             x_ptrs + off, sc_ptrs + off, y_ptrs + off,
                                             wmuls ? wmuls + off : nullptr, r0, r1, n, accumulate);
            off += 3;
        } else if (rem == 2) {
            gemm_rtr_sdot_batch_kernel<K, 2>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale,
                                             x_ptrs + off, sc_ptrs + off, y_ptrs + off,
                                             wmuls ? wmuls + off : nullptr, r0, r1, n, accumulate);
            off += 2;
        } else {
            gemv_rtr_sdot_kernel<K>(codes, scales_f16, lut_u8, lut_scale,
                                    x_ptrs[off], sc_ptrs[off], y_ptrs[off],
                                    r0, r1, n, accumulate, wmuls ? wmuls[off] : 1.0f, pair_rtr2, pair_rtr3);
            off += 1;
        }
    }
}

void gemm_rtr_sdot_rows_batch(
    const uint32_t* codes, const uint16_t* scales_f16,
    const uint8_t* lut_u8, const uint16_t* pair_rtr2, float lut_scale,
    const int8_t* const* x_rev_q8_ptrs, const float* const* x_rev_scale_ptrs,
    float* const* y_ptrs, const float* weight_muls, int B,
    int r0, int r1, int n, QuantFmt fmt, bool accumulate,
    const uint16_t* pair_rtr3) {
    if (B <= 0) return;
#if defined(__aarch64__) && !defined(LAMQ_REFERENCE_PAIRS)
#if !defined(LAMQ_FANOUT_REFERENCE)
    // Two independent SDOT chains per token. The wider table is reserved
    // for A76, whose L1 can accommodate the three-bit trellis.
    if (B>=1 && B<=8 && (n==512 || n==2048)){
        if (fmt==QuantFmt::RTR2 && pair_rtr2 && B>=2) {
            stream::run<2>(codes,scales_f16,pair_rtr2,lut_scale,
                x_rev_q8_ptrs,x_rev_scale_ptrs,y_ptrs,weight_muls,B,r0,r1,n,accumulate);
            return;
        }
        if (fmt==QuantFmt::RTR3 && pair_rtr3 && (g_is_big_core || B>=6)) {
            stream::run<3>(codes,scales_f16,pair_rtr3,lut_scale,
                x_rev_q8_ptrs,x_rev_scale_ptrs,y_ptrs,weight_muls,B,r0,r1,n,accumulate);
            return;
        }
    }
    // The five-token kernel must decode a shared expert twice at B=6..8.
    // The four-lane reduction avoids this, but is slower for small RTR3 groups.
    if ((B>=6 && B<=8) || (B>=11 && B<=16) || (B>=4 && B<=5 && n==512 && fmt==QuantFmt::RTR2)) {
        if (fmt==QuantFmt::RTR2 && fanout::dispatch<2>(codes,scales_f16,pair_rtr2,lut_scale,
            x_rev_q8_ptrs,x_rev_scale_ptrs,y_ptrs,weight_muls,B,r0,r1,n,accumulate))return;
        if (fmt==QuantFmt::RTR3 && fanout::dispatch<3>(codes,scales_f16,pair_rtr3,lut_scale,
            x_rev_q8_ptrs,x_rev_scale_ptrs,y_ptrs,weight_muls,B,r0,r1,n,accumulate))return;
    }
#endif
    // Pair tables fit differently on A55 and A76. Keep the existing
    // scalar-lookup path on A55 for the larger 64 KiB RTR3 table.
    if (B <= 2 && fmt == QuantFmt::RTR2 && pair_rtr2 && n % 64 == 0) {
        pair_kernel::dispatch<2>(codes, scales_f16, pair_rtr2, lut_scale,
            x_rev_q8_ptrs, x_rev_scale_ptrs, y_ptrs, weight_muls, B, r0, r1, n, accumulate);
        return;
    }
    if (B <= 5 && fmt == QuantFmt::RTR3 && pair_rtr3 && g_is_big_core && n % 64 == 0) {
        pair_kernel::dispatch<3>(codes, scales_f16, pair_rtr3, lut_scale,
            x_rev_q8_ptrs, x_rev_scale_ptrs, y_ptrs, weight_muls, B, r0, r1, n, accumulate);
        return;
    }
#endif
    if (B == 1) {
        gemv_rtr_sdot_rows(codes, scales_f16, lut_u8, lut_scale,
                           x_rev_q8_ptrs[0], x_rev_scale_ptrs[0], y_ptrs[0],
                           r0, r1, n, fmt, accumulate, weight_muls ? weight_muls[0] : 1.0f, pair_rtr2, pair_rtr3);
        return;
    }
    switch (fmt) {
        case QuantFmt::RTR1: dispatch_rtr_sdot_batch_k<1>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale, x_rev_q8_ptrs, x_rev_scale_ptrs, y_ptrs, weight_muls, B, r0, r1, n, accumulate); return;
        case QuantFmt::RTR2: dispatch_rtr_sdot_batch_k<2>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale, x_rev_q8_ptrs, x_rev_scale_ptrs, y_ptrs, weight_muls, B, r0, r1, n, accumulate); return;
        case QuantFmt::RTR3: dispatch_rtr_sdot_batch_k<3>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale, x_rev_q8_ptrs, x_rev_scale_ptrs, y_ptrs, weight_muls, B, r0, r1, n, accumulate); return;
        case QuantFmt::RTR4: dispatch_rtr_sdot_batch_k<4>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale, x_rev_q8_ptrs, x_rev_scale_ptrs, y_ptrs, weight_muls, B, r0, r1, n, accumulate); return;
        case QuantFmt::RTR5: dispatch_rtr_sdot_batch_k<5>(codes, scales_f16, lut_u8, pair_rtr2, pair_rtr3, lut_scale, x_rev_q8_ptrs, x_rev_scale_ptrs, y_ptrs, weight_muls, B, r0, r1, n, accumulate); return;
        default: throw std::runtime_error("gemm_rtr_sdot_rows_batch supports uniform rtr1..rtr5");
    }
}

// ============================================================================
// ROUND 2: Pure NEON Register-LUT (vqtbl1/2/4q) + ARM64 SDOT (vdotq_s32) LM GEMV
//   - lm4: 16B LUT in 1 NEON reg  (vqtbl1q_s8)
//   - lm5: 32B LUT in 2 NEON regs (vqtbl2q_s8) + 10B->16x5b NEON shuffle unpack
//   - lm6: 64B LUT in 4 NEON regs (vqtbl4q_s8) + 12B->16x6b NEON shuffle unpack
//   - lm8: 256B LUT in 16 NEON regs (4x vqtbl4q_u8 + 3x vorr) -> 0 memory LUT loads!
// ============================================================================
template <int BITS>
static void gemv_lm_sdot_kernel(
    const uint8_t* __restrict codes,
    const uint16_t* __restrict scales_f16,
    const uint8_t* __restrict lut_u8,
    float lut_scale,
    const int8_t* __restrict x_q8,
    const float* __restrict x_scales,
    float* __restrict y,
    int r0, int r1, int n,
    bool accumulate, float weight_mul) {

    const int row_bytes = (n * BITS) / 8;
    const float global_mul = lut_scale * weight_mul;

#ifdef __aarch64__
    // Preload ENTIRE LUT into NEON registers ONCE outside the row loop!
    const int8_t* lut_s8 = reinterpret_cast<const int8_t*>(lut_u8);
    int8x16_t tbl1{};
    int8x16x2_t tbl2{};
    int8x16x4_t tbl4{};
    uint8x16x4_t t8_0{}, t8_1{}, t8_2{}, t8_3{};
    if constexpr (BITS == 4) {
        tbl1 = vld1q_s8(lut_s8);
    } else if constexpr (BITS == 5) {
        tbl2.val[0] = vld1q_s8(lut_s8 + 0);
        tbl2.val[1] = vld1q_s8(lut_s8 + 16);
    } else if constexpr (BITS == 6) {
        tbl4.val[0] = vld1q_s8(lut_s8 + 0);
        tbl4.val[1] = vld1q_s8(lut_s8 + 16);
        tbl4.val[2] = vld1q_s8(lut_s8 + 32);
        tbl4.val[3] = vld1q_s8(lut_s8 + 48);
    } else if constexpr (BITS == 8) {
        for (int k = 0; k < 4; ++k) {
            t8_0.val[k] = vld1q_u8(lut_u8 +   0 + k * 16);
            t8_1.val[k] = vld1q_u8(lut_u8 +  64 + k * 16);
            t8_2.val[k] = vld1q_u8(lut_u8 + 128 + k * 16);
            t8_3.val[k] = vld1q_u8(lut_u8 + 192 + k * 16);
        }
    }

    // Constants for branchless NEON 5-bit and 6-bit bit-unpacking
    static constexpr uint8_t kLm5Shuf0[16] = {0,1, 0,1, 1,2, 1,2, 2,3, 3,4, 3,4, 4,4};
    static constexpr uint8_t kLm5Shuf1[16] = {5,6, 5,6, 6,7, 6,7, 7,8, 8,9, 8,9, 9,9};
    static constexpr int16_t kLm5Shift[8]  = {0, -5, -2, -7, -4, -1, -6, -3};

    static constexpr uint8_t kLm6Shuf0[16] = {0,1, 0,1, 1,2, 2,2, 3,4, 3,4, 4,5, 5,5};
    static constexpr uint8_t kLm6Shuf1[16] = {6,7, 6,7, 7,8, 8,8, 9,10, 9,10, 10,11, 11,11};
    static constexpr int16_t kLm6Shift[8]  = {0, -6, -4, -2, 0, -6, -4, -2};

    const uint8x16_t sh5_0 = vld1q_u8(kLm5Shuf0);
    const uint8x16_t sh5_1 = vld1q_u8(kLm5Shuf1);
    const int16x8_t  rs5   = vld1q_s16(kLm5Shift);
    const uint8x16_t sh6_0 = vld1q_u8(kLm6Shuf0);
    const uint8x16_t sh6_1 = vld1q_u8(kLm6Shuf1);
    const int16x8_t  rs6   = vld1q_s16(kLm6Shift);
    const uint8x16_t m31   = vdupq_n_u8(31);
    const uint8x16_t m63   = vdupq_n_u8(63);
    const uint8x8_t  m15_8 = vdup_n_u8(15);
    const uint8x16_t v64   = vdupq_n_u8(64);
    const uint8x16_t v128  = vdupq_n_u8(128);
    const uint8x16_t v192  = vdupq_n_u8(192);

    // Decode 16 weights from row pointer p at column c (exact_tail=true avoids reading past row_bytes)
    auto decode16 = [&](const uint8_t* p, int c, bool exact_tail) -> int8x16_t {
        if constexpr (BITS == 8) {
            uint8x16_t idx = vld1q_u8(p + c);
            uint8x16_t w0 = vqtbl4q_u8(t8_0, idx);
            uint8x16_t w1 = vqtbl4q_u8(t8_1, vsubq_u8(idx, v64));
            uint8x16_t w2 = vqtbl4q_u8(t8_2, vsubq_u8(idx, v128));
            uint8x16_t w3 = vqtbl4q_u8(t8_3, vsubq_u8(idx, v192));
            return vreinterpretq_s8_u8(vorrq_u8(vorrq_u8(w0, w1), vorrq_u8(w2, w3)));
        } else if constexpr (BITS == 6) {
            const uint8_t* q = p + ((c >> 2) * 3);
            uint8x16_t raw;
            if (!exact_tail) {
                raw = vld1q_u8(q);
            } else {
                uint64_t lo = 0; uint32_t hi = 0;
                std::memcpy(&lo, q, 8);
                std::memcpy(&hi, q + 8, 4);
                raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(static_cast<uint64_t>(hi))));
            }
            uint16x8_t u0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh6_0)), rs6);
            uint16x8_t u1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh6_1)), rs6);
            uint8x16_t idx = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(u0), vreinterpretq_u8_u16(u1)), m63);
            return vqtbl4q_s8(tbl4, idx);
        } else if constexpr (BITS == 5) {
            const uint8_t* q = p + ((c >> 3) * 5);
            uint8x16_t raw;
            if (!exact_tail) {
                raw = vld1q_u8(q);
            } else {
                uint64_t lo = 0; uint16_t hi = 0;
                std::memcpy(&lo, q, 8);
                std::memcpy(&hi, q + 8, 2);
                raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(static_cast<uint64_t>(hi))));
            }
            uint16x8_t u0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh5_0)), rs5);
            uint16x8_t u1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh5_1)), rs5);
            uint8x16_t idx = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(u0), vreinterpretq_u8_u16(u1)), m31);
            return vqtbl2q_s8(tbl2, idx);
        } else { // BITS == 4
            uint8x8_t raw = vld1_u8(p + (c >> 1));
            uint8x8_t lo = vand_u8(raw, m15_8);
            uint8x8_t hi = vshr_n_u8(raw, 4);
            uint8x8x2_t z = vzip_u8(lo, hi);
            uint8x16_t idx = vcombine_u8(z.val[0], z.val[1]);
            return vqtbl1q_s8(tbl1, idx);
        }
    };

    int r = r0;
    const int nb = n >> 6;
    // 4-row unrolled hot loop (note: for lm8, 16 NEON regs hold LUT, so 2-row unroll avoids register spills!)
    if constexpr (BITS == 8) {
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* p0 = codes + static_cast<size_t>(r + 0) * row_bytes;
            const uint8_t* p1 = codes + static_cast<size_t>(r + 1) * row_bytes;
            float f0 = 0.0f, f1 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const int c0 = b << 6;
                if (c0 + 128 <= row_bytes) {
                    __builtin_prefetch(p0 + c0 + 128, 0, 0);
                    __builtin_prefetch(p1 + c0 + 128, 0, 0);
                }
                int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
                for (int off = 0; off < 64; off += 16) {
                    int8x16_t vx = vld1q_s8(x_q8 + c0 + off);
                    s0 = vdotq_s32(s0, decode16(p0, c0 + off, false), vx);
                    s1 = vdotq_s32(s1, decode16(p1, c0 + off, false), vx);
                }
                float xs = x_scales[b];
                f0 += static_cast<float>(vaddvq_s32(s0)) * xs;
                f1 += static_cast<float>(vaddvq_s32(s1)) * xs;
            }
            float d0 = f0 * fp16_bits_to_f32(scales_f16[r + 0]) * global_mul;
            float d1 = f1 * fp16_bits_to_f32(scales_f16[r + 1]) * global_mul;
            if (accumulate) { y[r] += d0; y[r + 1] += d1; }
            else            { y[r]  = d0; y[r + 1]  = d1; }
        }
    } else {
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* p0 = codes + static_cast<size_t>(r + 0) * row_bytes;
            const uint8_t* p1 = codes + static_cast<size_t>(r + 1) * row_bytes;
            const uint8_t* p2 = codes + static_cast<size_t>(r + 2) * row_bytes;
            const uint8_t* p3 = codes + static_cast<size_t>(r + 3) * row_bytes;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const int c0 = b << 6;
                const bool last_blk = (b == nb - 1);
                int pfb = ((c0 + 64) * BITS) >> 3;
                if (pfb < row_bytes) {
                    __builtin_prefetch(p0 + pfb, 0, 0);
                    __builtin_prefetch(p1 + pfb, 0, 0);
                    __builtin_prefetch(p2 + pfb, 0, 0);
                    __builtin_prefetch(p3 + pfb, 0, 0);
                }
                int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
                int32x4_t s2 = vdupq_n_s32(0), s3 = vdupq_n_s32(0);

                // First 3x16=48 elements: always safe for full 16-byte vld1q_u8!
                for (int off = 0; off < 48; off += 16) {
                    int8x16_t vx = vld1q_s8(x_q8 + c0 + off);
                    s0 = vdotq_s32(s0, decode16(p0, c0 + off, false), vx);
                    s1 = vdotq_s32(s1, decode16(p1, c0 + off, false), vx);
                    s2 = vdotq_s32(s2, decode16(p2, c0 + off, false), vx);
                    s3 = vdotq_s32(s3, decode16(p3, c0 + off, false), vx);
                }
                // Last 16 elements of block: exact_tail only on last block of last row (safe everywhere!)
                {
                    int8x16_t vx = vld1q_s8(x_q8 + c0 + 48);
                    s0 = vdotq_s32(s0, decode16(p0, c0 + 48, false), vx);
                    s1 = vdotq_s32(s1, decode16(p1, c0 + 48, false), vx);
                    s2 = vdotq_s32(s2, decode16(p2, c0 + 48, false), vx);
                    s3 = vdotq_s32(s3, decode16(p3, c0 + 48, last_blk), vx);
                }
                float xs = x_scales[b];
                f0 += static_cast<float>(vaddvq_s32(s0)) * xs;
                f1 += static_cast<float>(vaddvq_s32(s1)) * xs;
                f2 += static_cast<float>(vaddvq_s32(s2)) * xs;
                f3 += static_cast<float>(vaddvq_s32(s3)) * xs;
            }
            float d0 = f0 * fp16_bits_to_f32(scales_f16[r + 0]) * global_mul;
            float d1 = f1 * fp16_bits_to_f32(scales_f16[r + 1]) * global_mul;
            float d2 = f2 * fp16_bits_to_f32(scales_f16[r + 2]) * global_mul;
            float d3 = f3 * fp16_bits_to_f32(scales_f16[r + 3]) * global_mul;
            if (accumulate) {
                y[r + 0] += d0; y[r + 1] += d1; y[r + 2] += d2; y[r + 3] += d3;
            } else {
                y[r + 0] = d0; y[r + 1] = d1; y[r + 2] = d2; y[r + 3] = d3;
            }
        }
    }

    for (; r < r1; ++r) {
        const uint8_t* p0 = codes + static_cast<size_t>(r) * row_bytes;
        float f0 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const int c0 = b << 6;
            const bool last_blk = (b == nb - 1);
            int32x4_t s0 = vdupq_n_s32(0);
            for (int off = 0; off < 48; off += 16) {
                s0 = vdotq_s32(s0, decode16(p0, c0 + off, false), vld1q_s8(x_q8 + c0 + off));
            }
            s0 = vdotq_s32(s0, decode16(p0, c0 + 48, last_blk), vld1q_s8(x_q8 + c0 + 48));
            f0 += static_cast<float>(vaddvq_s32(s0)) * x_scales[b];
        }
        float d0 = f0 * fp16_bits_to_f32(scales_f16[r]) * global_mul;
        if (accumulate) y[r] += d0; else y[r] = d0;
    }
#else
    (void)codes; (void)scales_f16; (void)lut_u8; (void)lut_scale;
    (void)x_q8; (void)x_scales; (void)y; (void)r0; (void)r1; (void)n;
    (void)accumulate; (void)weight_mul; (void)row_bytes; (void)global_mul;
    throw std::runtime_error("gemv_lm_sdot_kernel requires aarch64");
#endif
}

void gemv_lm_sdot_rows(
    const uint8_t* codes, const uint16_t* scales_f16,
    const uint8_t* lut_u8, float lut_scale,
    const int8_t* x_q8, const float* x_scales,
    float* y, int r0, int r1, int n, int bits,
    bool accumulate, float weight_mul) {
    switch (bits) {
        case 8: gemv_lm_sdot_kernel<8>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, r0, r1, n, accumulate, weight_mul); return;
        case 6: gemv_lm_sdot_kernel<6>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, r0, r1, n, accumulate, weight_mul); return;
        case 5: gemv_lm_sdot_kernel<5>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, r0, r1, n, accumulate, weight_mul); return;
        case 4: gemv_lm_sdot_kernel<4>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, r0, r1, n, accumulate, weight_mul); return;
        default: throw std::runtime_error("Unsupported LM bits for SDOT");
    }
}

// ============================================================================
// ROUND 3: Batched B-token Pure-Register vqtbl + SDOT LM GEMM
//   Loads & vqtbl-decodes weights ONCE per 16 cols -> 4x weight bandwidth efficiency!
// ============================================================================
template <int BITS, int BS>
static void gemm_lm_sdot_batch_kernel(
    const uint8_t* __restrict codes,
    const uint16_t* __restrict scales_f16,
    const uint8_t* __restrict lut_u8,
    float lut_scale,
    const int8_t* __restrict x_q8,      // [BS, n]
    const float* __restrict x_scales,   // [BS, n/64]
    float* __restrict y,                // [BS, y_stride]
    int y_stride,
    const float* weight_muls,           // [BS] or nullptr
    int r0, int r1, int n,
    bool accumulate) {

    const int row_bytes = (n * BITS) / 8;
    const int nb = n >> 6;

#ifdef __aarch64__
    const int8_t* lut_s8 = reinterpret_cast<const int8_t*>(lut_u8);
    int8x16_t tbl1{};
    int8x16x2_t tbl2{};
    int8x16x4_t tbl4{};
    uint8x16x4_t t8_0{}, t8_1{}, t8_2{}, t8_3{};
    if constexpr (BITS == 4) {
        tbl1 = vld1q_s8(lut_s8);
    } else if constexpr (BITS == 5) {
        tbl2.val[0] = vld1q_s8(lut_s8 + 0);
        tbl2.val[1] = vld1q_s8(lut_s8 + 16);
    } else if constexpr (BITS == 6) {
        tbl4.val[0] = vld1q_s8(lut_s8 + 0);
        tbl4.val[1] = vld1q_s8(lut_s8 + 16);
        tbl4.val[2] = vld1q_s8(lut_s8 + 32);
        tbl4.val[3] = vld1q_s8(lut_s8 + 48);
    } else if constexpr (BITS == 8) {
        for (int k = 0; k < 4; ++k) {
            t8_0.val[k] = vld1q_u8(lut_u8 +   0 + k * 16);
            t8_1.val[k] = vld1q_u8(lut_u8 +  64 + k * 16);
            t8_2.val[k] = vld1q_u8(lut_u8 + 128 + k * 16);
            t8_3.val[k] = vld1q_u8(lut_u8 + 192 + k * 16);
        }
    }

    static constexpr uint8_t kLm5Shuf0[16] = {0,1, 0,1, 1,2, 1,2, 2,3, 3,4, 3,4, 4,4};
    static constexpr uint8_t kLm5Shuf1[16] = {5,6, 5,6, 6,7, 6,7, 7,8, 8,9, 8,9, 9,9};
    static constexpr int16_t kLm5Shift[8]  = {0, -5, -2, -7, -4, -1, -6, -3};

    static constexpr uint8_t kLm6Shuf0[16] = {0,1, 0,1, 1,2, 2,2, 3,4, 3,4, 4,5, 5,5};
    static constexpr uint8_t kLm6Shuf1[16] = {6,7, 6,7, 7,8, 8,8, 9,10, 9,10, 10,11, 11,11};
    static constexpr int16_t kLm6Shift[8]  = {0, -6, -4, -2, 0, -6, -4, -2};

    const uint8x16_t sh5_0 = vld1q_u8(kLm5Shuf0);
    const uint8x16_t sh5_1 = vld1q_u8(kLm5Shuf1);
    const int16x8_t  rs5   = vld1q_s16(kLm5Shift);
    const uint8x16_t sh6_0 = vld1q_u8(kLm6Shuf0);
    const uint8x16_t sh6_1 = vld1q_u8(kLm6Shuf1);
    const int16x8_t  rs6   = vld1q_s16(kLm6Shift);
    const uint8x16_t m31   = vdupq_n_u8(31);
    const uint8x16_t m63   = vdupq_n_u8(63);
    const uint8x8_t  m15_8 = vdup_n_u8(15);
    const uint8x16_t v64   = vdupq_n_u8(64);
    const uint8x16_t v128  = vdupq_n_u8(128);
    const uint8x16_t v192  = vdupq_n_u8(192);

    auto decode16 = [&](const uint8_t* p, int c, bool exact_tail) -> int8x16_t {
        if constexpr (BITS == 8) {
            uint8x16_t idx = vld1q_u8(p + c);
            uint8x16_t w0 = vqtbl4q_u8(t8_0, idx);
            uint8x16_t w1 = vqtbl4q_u8(t8_1, vsubq_u8(idx, v64));
            uint8x16_t w2 = vqtbl4q_u8(t8_2, vsubq_u8(idx, v128));
            uint8x16_t w3 = vqtbl4q_u8(t8_3, vsubq_u8(idx, v192));
            return vreinterpretq_s8_u8(vorrq_u8(vorrq_u8(w0, w1), vorrq_u8(w2, w3)));
        } else if constexpr (BITS == 6) {
            const uint8_t* q = p + ((c >> 2) * 3);
            uint8x16_t raw;
            if (!exact_tail) {
                raw = vld1q_u8(q);
            } else {
                uint64_t lo = 0; uint32_t hi = 0;
                std::memcpy(&lo, q, 8);
                std::memcpy(&hi, q + 8, 4);
                raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(static_cast<uint64_t>(hi))));
            }
            uint16x8_t u0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh6_0)), rs6);
            uint16x8_t u1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh6_1)), rs6);
            uint8x16_t idx = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(u0), vreinterpretq_u8_u16(u1)), m63);
            return vqtbl4q_s8(tbl4, idx);
        } else if constexpr (BITS == 5) {
            const uint8_t* q = p + ((c >> 3) * 5);
            uint8x16_t raw;
            if (!exact_tail) {
                raw = vld1q_u8(q);
            } else {
                uint64_t lo = 0; uint16_t hi = 0;
                std::memcpy(&lo, q, 8);
                std::memcpy(&hi, q + 8, 2);
                raw = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(static_cast<uint64_t>(hi))));
            }
            uint16x8_t u0 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh5_0)), rs5);
            uint16x8_t u1 = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, sh5_1)), rs5);
            uint8x16_t idx = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(u0), vreinterpretq_u8_u16(u1)), m31);
            return vqtbl2q_s8(tbl2, idx);
        } else {
            uint8x8_t raw = vld1_u8(p + (c >> 1));
            uint8x8_t lo = vand_u8(raw, m15_8);
            uint8x8_t hi = vshr_n_u8(raw, 4);
            uint8x8x2_t z = vzip_u8(lo, hi);
            uint8x16_t idx = vcombine_u8(z.val[0], z.val[1]);
            return vqtbl1q_s8(tbl1, idx);
        }
    };

    float wmul_arr[BS];
    for (int t = 0; t < BS; ++t) wmul_arr[t] = (weight_muls ? weight_muls[t] : 1.0f) * lut_scale;

    int r = r0;
    if constexpr (BITS != 8 && BS <= 5) {
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* p0 = codes + static_cast<size_t>(r + 0) * row_bytes;
            const uint8_t* p1 = codes + static_cast<size_t>(r + 1) * row_bytes;
            float f0[BS] = {}, f1[BS] = {};
            for (int b = 0; b < nb; ++b) {
                const int c0 = b << 6;
                const bool last_blk = (b == nb - 1);
                int pfb = ((c0 + 64) * BITS) >> 3;
                if (pfb < row_bytes) {
                    __builtin_prefetch(p0 + pfb, 0, 0);
                    __builtin_prefetch(p1 + pfb, 0, 0);
                }
                int32x4_t s0[BS], s1[BS];
                for (int t = 0; t < BS; ++t) { s0[t] = vdupq_n_s32(0); s1[t] = vdupq_n_s32(0); }
                for (int off = 0; off < 48; off += 16) {
                    int8x16_t w0 = decode16(p0, c0 + off, false);
                    int8x16_t w1 = decode16(p1, c0 + off, false);
                    for (int t = 0; t < BS; ++t) {
                        int8x16_t vx = vld1q_s8(x_q8 + static_cast<size_t>(t) * n + c0 + off);
                        s0[t] = vdotq_s32(s0[t], w0, vx);
                        s1[t] = vdotq_s32(s1[t], w1, vx);
                    }
                }
                {
                    int8x16_t w0 = decode16(p0, c0 + 48, false);
                    int8x16_t w1 = decode16(p1, c0 + 48, last_blk);
                    for (int t = 0; t < BS; ++t) {
                        int8x16_t vx = vld1q_s8(x_q8 + static_cast<size_t>(t) * n + c0 + 48);
                        s0[t] = vdotq_s32(s0[t], w0, vx);
                        s1[t] = vdotq_s32(s1[t], w1, vx);
                    }
                }
                for (int t = 0; t < BS; ++t) {
                    float xs = x_scales[t * nb + b];
                    f0[t] += static_cast<float>(vaddvq_s32(s0[t])) * xs;
                    f1[t] += static_cast<float>(vaddvq_s32(s1[t])) * xs;
                }
            }
            float sc0 = fp16_bits_to_f32(scales_f16[r + 0]);
            float sc1 = fp16_bits_to_f32(scales_f16[r + 1]);
            for (int t = 0; t < BS; ++t) {
                float d0 = f0[t] * sc0 * wmul_arr[t];
                float d1 = f1[t] * sc1 * wmul_arr[t];
                float* yt = y + static_cast<size_t>(t) * y_stride;
                if (accumulate) { yt[r + 0] += d0; yt[r + 1] += d1; }
                else            { yt[r + 0]  = d0; yt[r + 1]  = d1; }
            }
        }
    }

    for (; r < r1; ++r) {
        const uint8_t* p0 = codes + static_cast<size_t>(r) * row_bytes;
        float f0[BS] = {};
        for (int b = 0; b < nb; ++b) {
            const int c0 = b << 6;
            const bool last_blk = (b == nb - 1);
            int pfb = ((c0 + 64) * BITS) >> 3;
            if (pfb < row_bytes) __builtin_prefetch(p0 + pfb, 0, 0);
            int32x4_t s0[BS];
            for (int t = 0; t < BS; ++t) s0[t] = vdupq_n_s32(0);
            for (int off = 0; off < 48; off += 16) {
                int8x16_t w0 = decode16(p0, c0 + off, false);
                for (int t = 0; t < BS; ++t) {
                    s0[t] = vdotq_s32(s0[t], w0, vld1q_s8(x_q8 + static_cast<size_t>(t) * n + c0 + off));
                }
            }
            {
                int8x16_t w0 = decode16(p0, c0 + 48, last_blk);
                for (int t = 0; t < BS; ++t) {
                    s0[t] = vdotq_s32(s0[t], w0, vld1q_s8(x_q8 + static_cast<size_t>(t) * n + c0 + 48));
                }
            }
            for (int t = 0; t < BS; ++t) {
                f0[t] += static_cast<float>(vaddvq_s32(s0[t])) * x_scales[t * nb + b];
            }
        }
        float sc0 = fp16_bits_to_f32(scales_f16[r]);
        for (int t = 0; t < BS; ++t) {
            float d0 = f0[t] * sc0 * wmul_arr[t];
            float* yt = y + static_cast<size_t>(t) * y_stride;
            if (accumulate) yt[r] += d0; else yt[r] = d0;
        }
    }
#else
    (void)codes; (void)scales_f16; (void)lut_u8; (void)lut_scale;
    (void)x_q8; (void)x_scales; (void)y; (void)y_stride; (void)weight_muls;
    (void)r0; (void)r1; (void)n; (void)accumulate; (void)row_bytes; (void)nb;
    throw std::runtime_error("gemm_lm_sdot_batch_kernel requires aarch64");
#endif
}

template <int BITS>
static void dispatch_lm_sdot_batch_bits(
    const uint8_t* codes, const uint16_t* scales_f16,
    const uint8_t* lut_u8, float lut_scale,
    const int8_t* x_q8, const float* x_scales,
    float* y, int y_stride, const float* wmuls, int B,
    int r0, int r1, int n, bool accumulate) {
    const int nb = n >> 6;
    int off = 0;
    while (off < B) {
        int rem = B - off;
        const int8_t* xp = x_q8 + static_cast<size_t>(off) * n;
        const float* sp = x_scales + static_cast<size_t>(off) * nb;
        float* yp = y + static_cast<size_t>(off) * y_stride;
        const float* wp = wmuls ? wmuls + off : nullptr;
        if (rem >= 5) {
            gemm_lm_sdot_batch_kernel<BITS, 5>(codes, scales_f16, lut_u8, lut_scale, xp, sp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 5;
        } else if (rem == 4) {
            gemm_lm_sdot_batch_kernel<BITS, 4>(codes, scales_f16, lut_u8, lut_scale, xp, sp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 4;
        } else if (rem == 3) {
            gemm_lm_sdot_batch_kernel<BITS, 3>(codes, scales_f16, lut_u8, lut_scale, xp, sp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 3;
        } else if (rem == 2) {
            gemm_lm_sdot_batch_kernel<BITS, 2>(codes, scales_f16, lut_u8, lut_scale, xp, sp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 2;
        } else {
            gemv_lm_sdot_kernel<BITS>(codes, scales_f16, lut_u8, lut_scale, xp, sp, yp, r0, r1, n, accumulate, wp ? wp[0] : 1.0f);
            off += 1;
        }
    }
}

void gemm_lm_sdot_rows_batch(
    const uint8_t* codes, const uint16_t* scales_f16,
    const uint8_t* lut_u8, float lut_scale,
    const int8_t* x_q8, const float* x_scales,
    float* y, int y_stride, const float* weight_muls, int B,
    int r0, int r1, int n, int bits, bool accumulate) {
    if (B <= 0) return;
    if (B == 1) {
        gemv_lm_sdot_rows(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y,
                          r0, r1, n, bits, accumulate, weight_muls ? weight_muls[0] : 1.0f);
        return;
    }
    switch (bits) {
        case 8: dispatch_lm_sdot_batch_bits<8>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, y_stride, weight_muls, B, r0, r1, n, accumulate); return;
        case 6: dispatch_lm_sdot_batch_bits<6>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, y_stride, weight_muls, B, r0, r1, n, accumulate); return;
        case 5: dispatch_lm_sdot_batch_bits<5>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, y_stride, weight_muls, B, r0, r1, n, accumulate); return;
        case 4: dispatch_lm_sdot_batch_bits<4>(codes, scales_f16, lut_u8, lut_scale, x_q8, x_scales, y, y_stride, weight_muls, B, r0, r1, n, accumulate); return;
        default: throw std::runtime_error("Unsupported LM bits for batched SDOT");
    }
}

// ============================================================================
// BF16 & FP16 Dense NEON GEMV
// ============================================================================
void gemv_bf16_rows(const uint16_t* w_bf16, const float* x_f32, float* y,
                    int r0, int r1, int n, bool accumulate, float weight_mul) {
#ifdef __aarch64__
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint16_t* p0 = w_bf16 + static_cast<size_t>(r + 0) * n;
        const uint16_t* p1 = w_bf16 + static_cast<size_t>(r + 1) * n;
        const uint16_t* p2 = w_bf16 + static_cast<size_t>(r + 2) * n;
        const uint16_t* p3 = w_bf16 + static_cast<size_t>(r + 3) * n;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0), b3 = vdupq_n_f32(0);
        for (int c = 0; c < n; c += 8) {
            float32x4_t xlo = vld1q_f32(x_f32 + c);
            float32x4_t xhi = vld1q_f32(x_f32 + c + 4);
            auto mac = [&](const uint16_t* p, float32x4_t& lo, float32x4_t& hi) {
                uint16x8_t v = vld1q_u16(p + c);
                lo = vfmaq_f32(lo, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), xlo);
                hi = vfmaq_f32(hi, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16)), xhi);
            };
            mac(p0, a0, b0); mac(p1, a1, b1); mac(p2, a2, b2); mac(p3, a3, b3);
        }
        float d0 = vaddvq_f32(vaddq_f32(a0, b0)) * weight_mul;
        float d1 = vaddvq_f32(vaddq_f32(a1, b1)) * weight_mul;
        float d2 = vaddvq_f32(vaddq_f32(a2, b2)) * weight_mul;
        float d3 = vaddvq_f32(vaddq_f32(a3, b3)) * weight_mul;
        if (accumulate) { y[r]+=d0; y[r+1]+=d1; y[r+2]+=d2; y[r+3]+=d3; }
        else            { y[r]=d0;  y[r+1]=d1;  y[r+2]=d2;  y[r+3]=d3;  }
    }
    for (; r < r1; ++r) {
        const uint16_t* p0 = w_bf16 + static_cast<size_t>(r) * n;
        float32x4_t a0 = vdupq_n_f32(0), b0 = vdupq_n_f32(0);
        for (int c = 0; c < n; c += 8) {
            uint16x8_t v = vld1q_u16(p0 + c);
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), vld1q_f32(x_f32 + c));
            b0 = vfmaq_f32(b0, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16)), vld1q_f32(x_f32 + c + 4));
        }
        float d = vaddvq_f32(vaddq_f32(a0, b0)) * weight_mul;
        if (accumulate) y[r] += d; else y[r] = d;
    }
#else
    for (int r = r0; r < r1; ++r) {
        const uint16_t* p0 = w_bf16 + static_cast<size_t>(r) * n;
        float acc = 0.0f;
        for (int c = 0; c < n; ++c) {
            uint32_t u = static_cast<uint32_t>(p0[c]) << 16;
            float w; std::memcpy(&w, &u, 4);
            acc += w * x_f32[c];
        }
        float d = acc * weight_mul;
        if (accumulate) y[r] += d; else y[r] = d;
    }
#endif
}

template <int BS>
static void gemm_bf16_rows_batch_kernel(const uint16_t* __restrict w_bf16,
                                        const float* __restrict x_f32,
                                        float* __restrict y,
                                        int y_stride, const float* weight_muls,
                                        int r0, int r1, int n, bool accumulate) {
#ifdef __aarch64__
    for (int r = r0; r < r1; ++r) {
        const uint16_t* p = w_bf16 + static_cast<size_t>(r) * n;
        float32x4_t a[BS], b[BS];
        for (int t = 0; t < BS; ++t) {
            a[t] = vdupq_n_f32(0.0f);
            b[t] = vdupq_n_f32(0.0f);
        }
        for (int c = 0; c < n; c += 8) {
            uint16x8_t raw = vld1q_u16(p + c);
            float32x4_t wlo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
            float32x4_t whi = vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16));
            for (int t = 0; t < BS; ++t) {
                const float* xt = x_f32 + static_cast<size_t>(t) * n + c;
                a[t] = vfmaq_f32(a[t], wlo, vld1q_f32(xt));
                b[t] = vfmaq_f32(b[t], whi, vld1q_f32(xt + 4));
            }
        }
        for (int t = 0; t < BS; ++t) {
            float wm = weight_muls ? weight_muls[t] : 1.0f;
            float d = vaddvq_f32(vaddq_f32(a[t], b[t])) * wm;
            float* yt = y + static_cast<size_t>(t) * y_stride;
            if (accumulate) yt[r] += d; else yt[r] = d;
        }
    }
#else
    for (int t = 0; t < BS; ++t) {
        gemv_bf16_rows(w_bf16, x_f32 + static_cast<size_t>(t) * n,
                       y + static_cast<size_t>(t) * y_stride,
                       r0, r1, n, accumulate, weight_muls ? weight_muls[t] : 1.0f);
    }
#endif
}

void gemm_bf16_rows_batch(const uint16_t* w_bf16, const float* x_f32, float* y,
                          int y_stride, const float* weight_muls, int B,
                          int r0, int r1, int n, bool accumulate) {
    if (B <= 0) return;
    if (B == 1) {
        gemv_bf16_rows(w_bf16, x_f32, y, r0, r1, n, accumulate, weight_muls ? weight_muls[0] : 1.0f);
        return;
    }
    int off = 0;
    while (off < B) {
        int rem = B - off;
        const float* xp = x_f32 + static_cast<size_t>(off) * n;
        float* yp = y + static_cast<size_t>(off) * y_stride;
        const float* wp = weight_muls ? weight_muls + off : nullptr;
        if (rem >= 5) {
            gemm_bf16_rows_batch_kernel<5>(w_bf16, xp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 5;
        } else if (rem == 4) {
            gemm_bf16_rows_batch_kernel<4>(w_bf16, xp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 4;
        } else if (rem == 3) {
            gemm_bf16_rows_batch_kernel<3>(w_bf16, xp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 3;
        } else if (rem == 2) {
            gemm_bf16_rows_batch_kernel<2>(w_bf16, xp, yp, y_stride, wp, r0, r1, n, accumulate);
            off += 2;
        } else {
            gemv_bf16_rows(w_bf16, xp, yp, r0, r1, n, accumulate, wp ? wp[0] : 1.0f);
            off += 1;
        }
    }
}

void gemv_f16_rows(const uint16_t* w_f16, const float* x_f32, float* y,
                   int r0, int r1, int n, bool accumulate, float weight_mul) {
    for (int r = r0; r < r1; ++r) {
        const uint16_t* p0 = w_f16 + static_cast<size_t>(r) * n;
#ifdef __aarch64__
        float32x4_t a0 = vdupq_n_f32(0), b0 = vdupq_n_f32(0);
        for (int c = 0; c < n; c += 8) {
            float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(p0 + c));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(v)), vld1q_f32(x_f32 + c));
            b0 = vfmaq_f32(b0, vcvt_f32_f16(vget_high_f16(v)), vld1q_f32(x_f32 + c + 4));
        }
        float d = vaddvq_f32(vaddq_f32(a0, b0)) * weight_mul;
#else
        float acc = 0.0f;
        for (int c = 0; c < n; ++c) acc += fp16_bits_to_f32(p0[c]) * x_f32[c];
        float d = acc * weight_mul;
#endif
        if (accumulate) y[r] += d; else y[r] = d;
    }
}

void gemm_f16_rows_batch(const uint16_t* w_f16, const float* x_f32, float* y,
                         int y_stride, const float* weight_muls, int B,
                         int r0, int r1, int n, bool accumulate) {
    if (B <= 0) return;
    if (B == 1) {
        gemv_f16_rows(w_f16, x_f32, y, r0, r1, n, accumulate, weight_muls ? weight_muls[0] : 1.0f);
        return;
    }
    int off = 0;
    while (off < B) {
        int bs = std::min(5, B - off);
#ifdef __aarch64__
        for (int r = r0; r < r1; ++r) {
            const uint16_t* p = w_f16 + static_cast<size_t>(r) * n;
            float32x4_t a[5] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
            float32x4_t b[5] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
            for (int c = 0; c < n; c += 8) {
                float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(p + c));
                float32x4_t wlo = vcvt_f32_f16(vget_low_f16(v));
                float32x4_t whi = vcvt_f32_f16(vget_high_f16(v));
                for (int t = 0; t < bs; ++t) {
                    const float* xt = x_f32 + static_cast<size_t>(off + t) * n + c;
                    a[t] = vfmaq_f32(a[t], wlo, vld1q_f32(xt));
                    b[t] = vfmaq_f32(b[t], whi, vld1q_f32(xt + 4));
                }
            }
            for (int t = 0; t < bs; ++t) {
                float wm = weight_muls ? weight_muls[off + t] : 1.0f;
                float d = vaddvq_f32(vaddq_f32(a[t], b[t])) * wm;
                float* yt = y + static_cast<size_t>(off + t) * y_stride;
                if (accumulate) yt[r] += d; else yt[r] = d;
            }
        }
#else
        for (int t = 0; t < bs; ++t) {
            gemv_f16_rows(w_f16, x_f32 + static_cast<size_t>(off + t) * n,
                          y + static_cast<size_t>(off + t) * y_stride,
                          r0, r1, n, accumulate, weight_muls ? weight_muls[off + t] : 1.0f);
        }
#endif
        off += bs;
    }
}

// ============================================================================
// Qwen4 RMSNorm (1 + weight) & GatedDeltaNet Head Step (NEON)
// ============================================================================
void qwen4_rms_norm_f32(const float* x, const float* w, float* y,
                        int total_dim, int group_size, float eps) {
    int g = (group_size > 0) ? group_size : total_dim;
    for (int base = 0; base < total_dim; base += g) {
        const float* xg = x + base;
        const float* wg = w + base;
        float* yg = y + base;
#ifdef __aarch64__
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 8 <= g; i += 8) {
            float32x4_t v0 = vld1q_f32(xg + i);
            float32x4_t v1 = vld1q_f32(xg + i + 4);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
        }
        float ss = vaddvq_f32(vaddq_f32(s0, s1));
        for (; i < g; ++i) ss += xg[i] * xg[i];
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(g) + eps);
        float32x4_t vr = vdupq_n_f32(inv_rms);
        float32x4_t vone = vdupq_n_f32(1.0f);
        i = 0;
        for (; i + 4 <= g; i += 4) {
            float32x4_t xv = vld1q_f32(xg + i);
            float32x4_t wv = vaddq_f32(vone, vld1q_f32(wg + i));
            vst1q_f32(yg + i, vmulq_f32(vmulq_f32(xv, vr), wv));
        }
        for (; i < g; ++i) yg[i] = xg[i] * inv_rms * (1.0f + wg[i]);
#else
        float ss = 0.0f;
        for (int i = 0; i < g; ++i) ss += xg[i] * xg[i];
        float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(g) + eps);
        for (int i = 0; i < g; ++i) yg[i] = xg[i] * inv_rms * (1.0f + wg[i]);
#endif
    }
}

void hc_combine_inplace_neon(float* h_wide, const float* delta, const float* inj, int C, int H) {
#ifdef __aarch64__
    for (int c = 0; c < C; ++c) {
        float* hc = h_wide + static_cast<size_t>(c) * H;
        float32x4_t vw = vdupq_n_f32(inj[c]);
        int i = 0;
        for (; i + 16 <= H; i += 16) {
            vst1q_f32(hc + i +  0, vfmaq_f32(vld1q_f32(hc + i +  0), vld1q_f32(delta + i +  0), vw));
            vst1q_f32(hc + i +  4, vfmaq_f32(vld1q_f32(hc + i +  4), vld1q_f32(delta + i +  4), vw));
            vst1q_f32(hc + i +  8, vfmaq_f32(vld1q_f32(hc + i +  8), vld1q_f32(delta + i +  8), vw));
            vst1q_f32(hc + i + 12, vfmaq_f32(vld1q_f32(hc + i + 12), vld1q_f32(delta + i + 12), vw));
        }
        for (; i < H; ++i) hc[i] += delta[i] * inj[c];
    }
#else
    for (int c = 0; c < C; ++c) {
        float w = inj[c];
        float* hc = h_wide + static_cast<size_t>(c) * H;
        for (int i = 0; i < H; ++i) hc[i] += delta[i] * w;
    }
#endif
}

#ifdef __aarch64__
static inline float32x4_t fast_exp_f32x4(float32x4_t x) {
    // Clamp to avoid overflow/underflow
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t z = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, z, ln2_hi), z, ln2_lo);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), vfmaq_f32(vdupq_n_f32(1.0f), p, r), r);
    int32x4_t zi = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(z), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(zi));
}
#endif

#ifdef __aarch64__
static inline float32x4_t fast_rcp_f32x4(float32x4_t d) {
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return r;
}
#endif

void hc_silu_scale_inplace_neon(float* x, int n, float scale) {
#ifdef __aarch64__
    const float32x4_t vsc = vdupq_n_f32(scale);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vmulq_f32(vld1q_f32(x + i), vsc);
        float32x4_t denom = vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(v)));
        vst1q_f32(x + i, vmulq_f32(v, fast_rcp_f32x4(denom)));
    }
    for (; i < n; ++i) {
        float v = x[i] * scale;
        x[i] = v / (1.0f + std::exp(-v));
    }
#else
    for (int i = 0; i < n; ++i) {
        float v = x[i] * scale;
        x[i] = v / (1.0f + std::exp(-v));
    }
#endif
}

void hc_gated_mix_neon(const float* hnorm, const float* up, float* mixed_out, int C, int H) {
    const float inv_c = 1.0f / static_cast<float>(C);
#ifdef __aarch64__
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const float32x4_t vinv = vdupq_n_f32(inv_c);
    if (C == 4) {
        const float* h0 = hnorm + 0 * H; const float* u0 = up + 0 * H;
        const float* h1 = hnorm + 1 * H; const float* u1 = up + 1 * H;
        const float* h2 = hnorm + 2 * H; const float* u2 = up + 2 * H;
        const float* h3 = hnorm + 3 * H; const float* u3 = up + 3 * H;
        int i = 0;
        for (; i + 4 <= H; i += 4) {
            float32x4_t d0 = vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(vld1q_f32(u0 + i))));
            float32x4_t d1 = vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(vld1q_f32(u1 + i))));
            float32x4_t d2 = vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(vld1q_f32(u2 + i))));
            float32x4_t d3 = vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(vld1q_f32(u3 + i))));
            float32x4_t s0 = fast_rcp_f32x4(d0);
            float32x4_t s1 = fast_rcp_f32x4(d1);
            float32x4_t s2 = fast_rcp_f32x4(d2);
            float32x4_t s3 = fast_rcp_f32x4(d3);
            float32x4_t acc = vmulq_f32(vld1q_f32(h0 + i), s0);
            acc = vfmaq_f32(acc, vld1q_f32(h1 + i), s1);
            acc = vfmaq_f32(acc, vld1q_f32(h2 + i), s2);
            acc = vfmaq_f32(acc, vld1q_f32(h3 + i), s3);
            vst1q_f32(mixed_out + i, vmulq_f32(acc, vinv));
        }
        for (; i < H; ++i) {
            float acc = h0[i] / (1.0f + std::exp(-u0[i])) + h1[i] / (1.0f + std::exp(-u1[i]))
                      + h2[i] / (1.0f + std::exp(-u2[i])) + h3[i] / (1.0f + std::exp(-u3[i]));
            mixed_out[i] = acc * inv_c;
        }
        return;
    }
    int i = 0;
    for (; i + 4 <= H; i += 4) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int c = 0; c < C; ++c) {
            float32x4_t s = vdivq_f32(vone, vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(vld1q_f32(up + c * H + i)))));
            acc = vfmaq_f32(acc, vld1q_f32(hnorm + c * H + i), s);
        }
        vst1q_f32(mixed_out + i, vmulq_f32(acc, vinv));
    }
    for (; i < H; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) acc += hnorm[c * H + i] / (1.0f + std::exp(-up[c * H + i]));
        mixed_out[i] = acc * inv_c;
    }
#else
    for (int i = 0; i < H; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < C; ++c) acc += hnorm[c * H + i] / (1.0f + std::exp(-up[c * H + i]));
        mixed_out[i] = acc * inv_c;
    }
#endif
}

void silu_mul_f32_neon(const float* gate, const float* up, float* out, int n) {
#ifdef __aarch64__
    const float32x4_t vone = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t g = vld1q_f32(gate + i);
        float32x4_t u = vld1q_f32(up + i);
        float32x4_t s = vdivq_f32(g, vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(g))));
        vst1q_f32(out + i, vmulq_f32(s, u));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
#else
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
#endif
}

void gdn_conv_silu_neon(float* cbuf, const float* cw, const float* x_new, float* y_out, int dim) {
    float* c0p = cbuf;
    float* c1p = cbuf + dim;
    float* c2p = cbuf + 2 * dim;
    const float* w0p = cw;
    const float* w1p = cw + dim;
    const float* w2p = cw + 2 * dim;
    const float* w3p = cw + 3 * dim;
#ifdef __aarch64__
    const float32x4_t vone = vdupq_n_f32(1.0f);
    int i = 0;
    for (; i + 4 <= dim; i += 4) {
        float32x4_t c0 = vld1q_f32(c0p + i);
        float32x4_t c1 = vld1q_f32(c1p + i);
        float32x4_t c2 = vld1q_f32(c2p + i);
        float32x4_t c3 = vld1q_f32(x_new + i);
        vst1q_f32(c0p + i, c1);
        vst1q_f32(c1p + i, c2);
        vst1q_f32(c2p + i, c3);
        float32x4_t acc = vmulq_f32(c0, vld1q_f32(w0p + i));
        acc = vfmaq_f32(acc, c1, vld1q_f32(w1p + i));
        acc = vfmaq_f32(acc, c2, vld1q_f32(w2p + i));
        acc = vfmaq_f32(acc, c3, vld1q_f32(w3p + i));
        float32x4_t denom = vaddq_f32(vone, fast_exp_f32x4(vnegq_f32(acc)));
        vst1q_f32(y_out + i, vdivq_f32(acc, denom));
    }
    for (; i < dim; ++i) {
        float c0 = c0p[i], c1 = c1p[i], c2 = c2p[i], c3 = x_new[i];
        c0p[i] = c1; c1p[i] = c2; c2p[i] = c3;
        float acc = c0 * w0p[i] + c1 * w1p[i] + c2 * w2p[i] + c3 * w3p[i];
        y_out[i] = acc / (1.0f + std::exp(-acc));
    }
#else
    for (int i = 0; i < dim; ++i) {
        float c0 = c0p[i], c1 = c1p[i], c2 = c2p[i], c3 = x_new[i];
        c0p[i] = c1; c1p[i] = c2; c2p[i] = c3;
        float acc = c0 * w0p[i] + c1 * w1p[i] + c2 * w2p[i] + c3 * w3p[i];
        y_out[i] = acc / (1.0f + std::exp(-acc));
    }
#endif
}

void quantize_q8_blk32_f16(const float* x, int8_t* q, uint16_t* sc_f16, int dim) {
    int nb = dim >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        int8_t* qb = q + (b << 5);
#ifdef __aarch64__
        float32x4_t vmaxv = vdupq_n_f32(1e-8f);
        for (int i = 0; i < 32; i += 8) {
            vmaxv = vmaxq_f32(vmaxv, vabsq_f32(vld1q_f32(xb + i)));
            vmaxv = vmaxq_f32(vmaxv, vabsq_f32(vld1q_f32(xb + i + 4)));
        }
        float amax = vmaxvq_f32(vmaxv);
        float scale = amax * (1.0f / 127.0f);
        float inv = 127.0f / amax;
        __fp16 hsc = static_cast<__fp16>(scale);
        std::memcpy(sc_f16 + b, &hsc, 2);
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < 32; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(qb + i, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
#else
        float amax = 1e-8f;
        for (int i = 0; i < 32; ++i) {
            float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        float scale = amax / 127.0f;
        float inv = 1.0f / scale;
        convert_f32_to_f16(&scale, sc_f16 + b, 1);
        for (int i = 0; i < 32; ++i) {
            int v = static_cast<int>(std::nearbyint(xb[i] * inv));
            qb[i] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
#endif
    }
}

void qsa_score_q8_sdot_neon(const float* iq_f32, const int8_t* k_cmp_q8,
                            const uint16_t* k_cmp_sc, float* out_scores,
                            int g0, int g1, int idx_nh, int idx_d) {
    if (g0 >= g1) return;
    int nb = idx_d >> 5;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (idx_nh == 4 && idx_d == 128) {
        alignas(64) int8_t q_q8[4][128];
        alignas(16) float q_sc_by_blk[4][4];  // [blk][head] for direct float32x4 load
        for (int h = 0; h < 4; ++h) {
            const float* qh = iq_f32 + h * 128;
            for (int b = 0; b < 4; ++b) {
                const float* qb = qh + (b << 5);
                float32x4_t vmaxv = vdupq_n_f32(1e-8f);
                for (int i = 0; i < 32; i += 8) {
                    vmaxv = vmaxq_f32(vmaxv, vabsq_f32(vld1q_f32(qb + i)));
                    vmaxv = vmaxq_f32(vmaxv, vabsq_f32(vld1q_f32(qb + i + 4)));
                }
                float amax = vmaxvq_f32(vmaxv);
                q_sc_by_blk[b][h] = amax * (1.0f / 127.0f);
                float32x4_t vinv = vdupq_n_f32(127.0f / amax);
                int8_t* dst = q_q8[h] + (b << 5);
                for (int i = 0; i < 32; i += 16) {
                    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qb + i +  0), vinv));
                    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qb + i +  4), vinv));
                    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qb + i +  8), vinv));
                    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(qb + i + 12), vinv));
                    int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                    int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                    vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
                }
            }
        }
        const int32x4_t vzero_i = vdupq_n_s32(0);
        const float32x4_t vzero_f = vdupq_n_f32(0.0f);
        const float32x4_t qsc[4] = {
            vld1q_f32(q_sc_by_blk[0]),
            vld1q_f32(q_sc_by_blk[1]),
            vld1q_f32(q_sc_by_blk[2]),
            vld1q_f32(q_sc_by_blk[3])
        };

        for (int g = g0; g < g1; ++g) {
            const int8_t* kg = k_cmp_q8 + static_cast<size_t>(g) * 128;
            const uint16_t* ksg = k_cmp_sc + static_cast<size_t>(g) * 4;
            float32x4_t dh = vzero_f;
            for (int b = 0; b < 4; ++b) {
                const int boff = b << 5;
                int8x16_t k0 = vld1q_s8(kg + boff);
                int8x16_t k1 = vld1q_s8(kg + boff + 16);
                int32x4_t a0 = vdotq_s32(vdotq_s32(vzero_i, vld1q_s8(q_q8[0] + boff), k0), vld1q_s8(q_q8[0] + boff + 16), k1);
                int32x4_t a1 = vdotq_s32(vdotq_s32(vzero_i, vld1q_s8(q_q8[1] + boff), k0), vld1q_s8(q_q8[1] + boff + 16), k1);
                int32x4_t a2 = vdotq_s32(vdotq_s32(vzero_i, vld1q_s8(q_q8[2] + boff), k0), vld1q_s8(q_q8[2] + boff + 16), k1);
                int32x4_t a3 = vdotq_s32(vdotq_s32(vzero_i, vld1q_s8(q_q8[3] + boff), k0), vld1q_s8(q_q8[3] + boff + 16), k1);
                int32x4_t s01 = vpaddq_s32(a0, a1);
                int32x4_t s23 = vpaddq_s32(a2, a3);
                int32x4_t dots = vpaddq_s32(s01, s23);
                float ksc = fp16_bits_to_f32(ksg[b]);
                dh = vfmaq_f32(dh, vcvtq_f32_s32(dots), vmulq_n_f32(qsc[b], ksc));
            }
            out_scores[g] = vaddvq_f32(vmaxq_f32(dh, vzero_f));
        }
        return;
    }
#endif
    for (int g = g0; g < g1; ++g) {
        const int8_t* kg = k_cmp_q8 + static_cast<size_t>(g) * idx_d;
        const uint16_t* ksg = k_cmp_sc + static_cast<size_t>(g) * nb;
        float sc = 0.0f;
        for (int h = 0; h < idx_nh; ++h) {
            float d = dot_f32_q8_neon(iq_f32 + h * idx_d, kg, ksg, idx_d);
            if (d > 0.0f) sc += d;
        }
        out_scores[g] = sc;
    }
}

float dot_f32_q8_neon(const float* q, const int8_t* k_q8, const uint16_t* k_sc_f16, int dim) {
    float total = 0.0f;
#ifdef __aarch64__
    for (int b = 0; b < (dim >> 5); ++b) {
        float sc = fp16_bits_to_f32(k_sc_f16[b]);
        const float* qb = q + (b << 5);
        const int8_t* kb = k_q8 + (b << 5);
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        for (int off = 0; off < 32; off += 16) {
            int8x16_t kv = vld1q_s8(kb + off);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(kv));
            int16x8_t hi16 = vmovl_high_s8(kv);
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(qb + off + 0));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_high_s16(lo16)),           vld1q_f32(qb + off + 4));
            a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(qb + off + 8));
            a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_high_s16(hi16)),           vld1q_f32(qb + off + 12));
        }
        total += vaddvq_f32(vaddq_f32(a0, a1)) * sc;
    }
#else
    for (int b = 0; b < (dim >> 5); ++b) {
        float sc = fp16_bits_to_f32(k_sc_f16[b]);
        float acc = 0.0f;
        const float* qb = q + (b << 5);
        const int8_t* kb = k_q8 + (b << 5);
        for (int i = 0; i < 32; ++i) acc += qb[i] * static_cast<float>(kb[i]);
        total += acc * sc;
    }
#endif
    return total;
}

void axpy_q8_neon(float* out, float weight, const int8_t* v_q8, const uint16_t* v_sc_f16, int dim) {
#ifdef __aarch64__
    for (int b = 0; b < (dim >> 5); ++b) {
        float32x4_t vws = vdupq_n_f32(weight * fp16_bits_to_f32(v_sc_f16[b]));
        float* ob = out + (b << 5);
        const int8_t* vb = v_q8 + (b << 5);
        for (int off = 0; off < 32; off += 16) {
            int8x16_t vv = vld1q_s8(vb + off);
            int16x8_t lo16 = vmovl_s8(vget_low_s8(vv));
            int16x8_t hi16 = vmovl_high_s8(vv);
            vst1q_f32(ob + off +  0, vfmaq_f32(vld1q_f32(ob + off +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vws));
            vst1q_f32(ob + off +  4, vfmaq_f32(vld1q_f32(ob + off +  4), vcvtq_f32_s32(vmovl_high_s16(lo16)),           vws));
            vst1q_f32(ob + off +  8, vfmaq_f32(vld1q_f32(ob + off +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vws));
            vst1q_f32(ob + off + 12, vfmaq_f32(vld1q_f32(ob + off + 12), vcvtq_f32_s32(vmovl_high_s16(hi16)),           vws));
        }
    }
#else
    for (int b = 0; b < (dim >> 5); ++b) {
        float ws = weight * fp16_bits_to_f32(v_sc_f16[b]);
        float* ob = out + (b << 5);
        const int8_t* vb = v_q8 + (b << 5);
        for (int i = 0; i < 32; ++i) ob[i] += ws * static_cast<float>(vb[i]);
    }
#endif
}

// L1d-resident 32-column-strip GDN head step (16 KB strip stays in A55/A76 L1d!)
void gdn_head_step_batch_neon(
    const float* S_in,
    float* S_out,
    const float* __restrict q, int q_stride,
    const float* __restrict k, int k_stride,
    const float* __restrict v, int v_stride,
    const float* __restrict dec,
    const float* __restrict beta,
    float* __restrict out_v, int out_stride,
    int B, int dk) {
    if (B <= 0) return;
#ifdef __aarch64__
    for (int j0 = 0; j0 < dk; j0 += 32) {
        for (int t = 0; t < B; ++t) {
            const float* qt = q + static_cast<size_t>(t) * q_stride;
            const float* kt = k + static_cast<size_t>(t) * k_stride;
            const float* vt = v + static_cast<size_t>(t) * v_stride + j0;
            float* ot = out_v + static_cast<size_t>(t) * out_stride + j0;
            const float* S_src = (t == 0) ? S_in : S_out;
            float32x4_t vdec = vdupq_n_f32(dec[t]);
            float32x4_t vbeta = vdupq_n_f32(beta[t]);

            float32x4_t km0 = vdupq_n_f32(0), km1 = vdupq_n_f32(0), km2 = vdupq_n_f32(0), km3 = vdupq_n_f32(0);
            float32x4_t km4 = vdupq_n_f32(0), km5 = vdupq_n_f32(0), km6 = vdupq_n_f32(0), km7 = vdupq_n_f32(0);
            for (int i = 0; i < dk; ++i) {
                const float* rs = S_src + i * dk + j0;
                float* rd = S_out + i * dk + j0;
                float32x4_t vki = vdupq_n_f32(kt[i]);
                float32x4_t s0 = vmulq_f32(vld1q_f32(rs +  0), vdec); vst1q_f32(rd +  0, s0); km0 = vfmaq_f32(km0, s0, vki);
                float32x4_t s1 = vmulq_f32(vld1q_f32(rs +  4), vdec); vst1q_f32(rd +  4, s1); km1 = vfmaq_f32(km1, s1, vki);
                float32x4_t s2 = vmulq_f32(vld1q_f32(rs +  8), vdec); vst1q_f32(rd +  8, s2); km2 = vfmaq_f32(km2, s2, vki);
                float32x4_t s3 = vmulq_f32(vld1q_f32(rs + 12), vdec); vst1q_f32(rd + 12, s3); km3 = vfmaq_f32(km3, s3, vki);
                float32x4_t s4 = vmulq_f32(vld1q_f32(rs + 16), vdec); vst1q_f32(rd + 16, s4); km4 = vfmaq_f32(km4, s4, vki);
                float32x4_t s5 = vmulq_f32(vld1q_f32(rs + 20), vdec); vst1q_f32(rd + 20, s5); km5 = vfmaq_f32(km5, s5, vki);
                float32x4_t s6 = vmulq_f32(vld1q_f32(rs + 24), vdec); vst1q_f32(rd + 24, s6); km6 = vfmaq_f32(km6, s6, vki);
                float32x4_t s7 = vmulq_f32(vld1q_f32(rs + 28), vdec); vst1q_f32(rd + 28, s7); km7 = vfmaq_f32(km7, s7, vki);
            }
            float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(vt +  0), km0), vbeta);
            float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(vt +  4), km1), vbeta);
            float32x4_t d2 = vmulq_f32(vsubq_f32(vld1q_f32(vt +  8), km2), vbeta);
            float32x4_t d3 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 12), km3), vbeta);
            float32x4_t d4 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 16), km4), vbeta);
            float32x4_t d5 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 20), km5), vbeta);
            float32x4_t d6 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 24), km6), vbeta);
            float32x4_t d7 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 28), km7), vbeta);

            float32x4_t ov0 = vdupq_n_f32(0), ov1 = vdupq_n_f32(0), ov2 = vdupq_n_f32(0), ov3 = vdupq_n_f32(0);
            float32x4_t ov4 = vdupq_n_f32(0), ov5 = vdupq_n_f32(0), ov6 = vdupq_n_f32(0), ov7 = vdupq_n_f32(0);
            for (int i = 0; i < dk; ++i) {
                float* rd = S_out + i * dk + j0;
                float32x4_t vki = vdupq_n_f32(kt[i]);
                float32x4_t vqi = vdupq_n_f32(qt[i]);
                float32x4_t s0 = vfmaq_f32(vld1q_f32(rd +  0), vki, d0); vst1q_f32(rd +  0, s0); ov0 = vfmaq_f32(ov0, s0, vqi);
                float32x4_t s1 = vfmaq_f32(vld1q_f32(rd +  4), vki, d1); vst1q_f32(rd +  4, s1); ov1 = vfmaq_f32(ov1, s1, vqi);
                float32x4_t s2 = vfmaq_f32(vld1q_f32(rd +  8), vki, d2); vst1q_f32(rd +  8, s2); ov2 = vfmaq_f32(ov2, s2, vqi);
                float32x4_t s3 = vfmaq_f32(vld1q_f32(rd + 12), vki, d3); vst1q_f32(rd + 12, s3); ov3 = vfmaq_f32(ov3, s3, vqi);
                float32x4_t s4 = vfmaq_f32(vld1q_f32(rd + 16), vki, d4); vst1q_f32(rd + 16, s4); ov4 = vfmaq_f32(ov4, s4, vqi);
                float32x4_t s5 = vfmaq_f32(vld1q_f32(rd + 20), vki, d5); vst1q_f32(rd + 20, s5); ov5 = vfmaq_f32(ov5, s5, vqi);
                float32x4_t s6 = vfmaq_f32(vld1q_f32(rd + 24), vki, d6); vst1q_f32(rd + 24, s6); ov6 = vfmaq_f32(ov6, s6, vqi);
                float32x4_t s7 = vfmaq_f32(vld1q_f32(rd + 28), vki, d7); vst1q_f32(rd + 28, s7); ov7 = vfmaq_f32(ov7, s7, vqi);
            }
            vst1q_f32(ot +  0, ov0); vst1q_f32(ot +  4, ov1); vst1q_f32(ot +  8, ov2); vst1q_f32(ot + 12, ov3);
            vst1q_f32(ot + 16, ov4); vst1q_f32(ot + 20, ov5); vst1q_f32(ot + 24, ov6); vst1q_f32(ot + 28, ov7);
        }
    }
#else
    if (S_out != S_in) std::memcpy(S_out, S_in, static_cast<size_t>(dk) * dk * sizeof(float));
    for (int t = 0; t < B; ++t) {
        const float* qt = q + static_cast<size_t>(t) * q_stride;
        const float* kt = k + static_cast<size_t>(t) * k_stride;
        const float* vt = v + static_cast<size_t>(t) * v_stride;
        float* ot = out_v + static_cast<size_t>(t) * out_stride;
        alignas(64) float kv_mem[256] = {};
        alignas(64) float delta[256];
        std::memset(ot, 0, static_cast<size_t>(dk) * sizeof(float));
        for (int i = 0; i < dk; ++i) {
            float* row = S_out + i * dk;
            for (int j = 0; j < dk; ++j) { row[j] *= dec[t]; kv_mem[j] += row[j] * kt[i]; }
        }
        for (int j = 0; j < dk; ++j) delta[j] = (vt[j] - kv_mem[j]) * beta[t];
        for (int i = 0; i < dk; ++i) {
            float* row = S_out + i * dk;
            for (int j = 0; j < dk; ++j) { row[j] += kt[i] * delta[j]; ot[j] += row[j] * qt[i]; }
        }
    }
#endif
}

void gdn_head_step_neon(
    float* __restrict S, const float* __restrict q, const float* __restrict k,
    const float* __restrict v, float dec, float beta, float* __restrict out_v, int dk) {
    gdn_head_step_batch_neon(S, S, q, dk, k, dk, v, dk, &dec, &beta, out_v, dk, 1, dk);
}

void gdn_head_replay_neon(
    float* __restrict S, const float* __restrict k, const float* __restrict v,
    const float* __restrict dec, const float* __restrict beta, int n_keep, int dk) {
    if (n_keep <= 0) return;
#ifdef __aarch64__
    for (int j0 = 0; j0 < dk; j0 += 32) {
        for (int t = 0; t < n_keep; ++t) {
            const float* kt = k + static_cast<size_t>(t) * dk;
            const float* vt = v + static_cast<size_t>(t) * dk + j0;
            float32x4_t vdec = vdupq_n_f32(dec[t]);
            float32x4_t vbeta = vdupq_n_f32(beta[t]);
            float32x4_t km0 = vdupq_n_f32(0), km1 = vdupq_n_f32(0), km2 = vdupq_n_f32(0), km3 = vdupq_n_f32(0);
            float32x4_t km4 = vdupq_n_f32(0), km5 = vdupq_n_f32(0), km6 = vdupq_n_f32(0), km7 = vdupq_n_f32(0);
            for (int i = 0; i < dk; ++i) {
                float* rd = S + i * dk + j0;
                float32x4_t vki = vdupq_n_f32(kt[i]);
                float32x4_t s0 = vmulq_f32(vld1q_f32(rd +  0), vdec); vst1q_f32(rd +  0, s0); km0 = vfmaq_f32(km0, s0, vki);
                float32x4_t s1 = vmulq_f32(vld1q_f32(rd +  4), vdec); vst1q_f32(rd +  4, s1); km1 = vfmaq_f32(km1, s1, vki);
                float32x4_t s2 = vmulq_f32(vld1q_f32(rd +  8), vdec); vst1q_f32(rd +  8, s2); km2 = vfmaq_f32(km2, s2, vki);
                float32x4_t s3 = vmulq_f32(vld1q_f32(rd + 12), vdec); vst1q_f32(rd + 12, s3); km3 = vfmaq_f32(km3, s3, vki);
                float32x4_t s4 = vmulq_f32(vld1q_f32(rd + 16), vdec); vst1q_f32(rd + 16, s4); km4 = vfmaq_f32(km4, s4, vki);
                float32x4_t s5 = vmulq_f32(vld1q_f32(rd + 20), vdec); vst1q_f32(rd + 20, s5); km5 = vfmaq_f32(km5, s5, vki);
                float32x4_t s6 = vmulq_f32(vld1q_f32(rd + 24), vdec); vst1q_f32(rd + 24, s6); km6 = vfmaq_f32(km6, s6, vki);
                float32x4_t s7 = vmulq_f32(vld1q_f32(rd + 28), vdec); vst1q_f32(rd + 28, s7); km7 = vfmaq_f32(km7, s7, vki);
            }
            float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(vt +  0), km0), vbeta);
            float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(vt +  4), km1), vbeta);
            float32x4_t d2 = vmulq_f32(vsubq_f32(vld1q_f32(vt +  8), km2), vbeta);
            float32x4_t d3 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 12), km3), vbeta);
            float32x4_t d4 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 16), km4), vbeta);
            float32x4_t d5 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 20), km5), vbeta);
            float32x4_t d6 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 24), km6), vbeta);
            float32x4_t d7 = vmulq_f32(vsubq_f32(vld1q_f32(vt + 28), km7), vbeta);
            for (int i = 0; i < dk; ++i) {
                float* rd = S + i * dk + j0;
                float32x4_t vki = vdupq_n_f32(kt[i]);
                vst1q_f32(rd +  0, vfmaq_f32(vld1q_f32(rd +  0), vki, d0));
                vst1q_f32(rd +  4, vfmaq_f32(vld1q_f32(rd +  4), vki, d1));
                vst1q_f32(rd +  8, vfmaq_f32(vld1q_f32(rd +  8), vki, d2));
                vst1q_f32(rd + 12, vfmaq_f32(vld1q_f32(rd + 12), vki, d3));
                vst1q_f32(rd + 16, vfmaq_f32(vld1q_f32(rd + 16), vki, d4));
                vst1q_f32(rd + 20, vfmaq_f32(vld1q_f32(rd + 20), vki, d5));
                vst1q_f32(rd + 24, vfmaq_f32(vld1q_f32(rd + 24), vki, d6));
                vst1q_f32(rd + 28, vfmaq_f32(vld1q_f32(rd + 28), vki, d7));
            }
        }
    }
#else
    for (int t = 0; t < n_keep; ++t) {
        const float* kt = k + static_cast<size_t>(t) * dk;
        const float* vt = v + static_cast<size_t>(t) * dk;
        alignas(64) float kv_mem[256] = {};
        alignas(64) float delta[256];
        for (int i = 0; i < dk; ++i) {
            float* row = S + i * dk;
            for (int j = 0; j < dk; ++j) { row[j] *= dec[t]; kv_mem[j] += row[j] * kt[i]; }
        }
        for (int j = 0; j < dk; ++j) delta[j] = (vt[j] - kv_mem[j]) * beta[t];
        for (int i = 0; i < dk; ++i) {
            float* row = S + i * dk;
            for (int j = 0; j < dk; ++j) row[j] += kt[i] * delta[j];
        }
    }
#endif
}

}  // namespace lamq
