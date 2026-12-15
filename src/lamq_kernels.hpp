#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace lamq {

// ============================================================================
// Big.LITTLE Dynamic Work-Stealing ThreadPool for Orange Pi 4 Pro (A733)
//   cpu6, cpu7: 2x Cortex-A76 @ 2.002 GHz (capacity 1024)
//   cpu0..cpu5: 6x Cortex-A55 @ 1.794 GHz (capacity 385)
// Main thread pinned to cpu6 (A76); 7 workers pinned to cpu7 + cpu0..cpu5.
// Dynamic atomic chunk stealing ensures A76 cores process ~2.7-3x more rows
// than A55 cores with zero straggler tail.
// ============================================================================
class HeteroThreadPool {
public:
    explicit HeteroThreadPool(int total_threads = 8);
    ~HeteroThreadPool();

    HeteroThreadPool(const HeteroThreadPool&) = delete;
    HeteroThreadPool& operator=(const HeteroThreadPool&) = delete;

    int num_threads() const { return static_cast<int>(workers_.size()) + 1; }

    // Execute fn(r0, r1) across [0, total_rows) in dynamic chunks.
    void parallel_for(int total_rows, int chunk_size,
                      const std::function<void(int r0, int r1)>& fn,int limit=0);

    // Call fn once on each pinned worker. The caller supplies its own queue.
    // No nested parallel_for calls inside fn. Exceptions must stay on the caller.
    void parallel_team(const std::function<void(int, bool)>& fn);

    struct ThreadProfStat {
        int cpu_id = -1;
        bool is_big = false;
        uint64_t rows = 0;
        uint64_t chunks = 0;
        uint64_t compute_ns = 0;
        uint64_t wait_ns = 0;
    };
    void set_profile(bool on);
    void reset_profile();
    void dump_profile() const;

private:
    void drain_chunks(int tid);
    void worker_loop(int worker_idx, int cpu_id);

    std::vector<std::thread> workers_;
    std::vector<int> thread_cpu_;
    std::vector<bool> thread_is_big_;
    bool profile_on_{false};
    uint64_t prof_calls_{0};
    uint64_t prof_wall_ns_{0};
    std::vector<ThreadProfStat> prof_stats_;

    std::atomic<bool> stop_{false};
    // Keep idle polls off the queue's hot cache line.
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> next_item_{0};
    alignas(64) std::atomic<int> active_workers_{0};
    std::atomic<int> sleeping_workers_{0};
    alignas(64) const std::function<void(int, int)>* task_fn_{nullptr};
    int limit_{0};
    int total_items_{0};
    int chunk_size_{8};
};

// ============================================================================
// Format IDs matching LookAtMyQuant Qwen4 codec.py
// ============================================================================
enum class QuantFmt : int {
    RTR1 = 0,
    RTR2 = 1,
    RTR3 = 2,
    RTR4 = 3,
    LM4  = 4,
    LM5  = 5,
    LM6  = 6,
    LM8  = 7,
    NVFP4R = 8,
    FP16 = 9,   // Note: LookAtMyQuant "fp16" dense matrices are stored as BF16 or F16
    MEAN = 10,
    RTR1P5  = 11,
    RTR2P25 = 12,
    RTR2P5  = 13,
    RTR2P75 = 14,
    RTR3P5  = 15,
    RTR5    = 16,
    BF16    = 100,
    F16     = 101,
    F32     = 102,
};

QuantFmt parse_fmt(const char* name);
int rtr_wpr(int n, QuantFmt fmt);

// ============================================================================
// NEON / SIMD Primitives (bit-exact parity with LookAtMyQuant codec.py)
// ============================================================================

// Input-side RHT: y = H @ (x * signs) / sqrt(n). signs is int8[n] (+1/-1) or nullptr.
void rht_in_f32(const float* x, const int8_t* signs, float* y, int n);

// Output-side RHT: y = (H @ x) * signs / sqrt(n). (Sylvester H is symmetric.)
void rht_out_f32(const float* x, const int8_t* signs, float* y, int n);

// Unpack bit-packed +/-1 signs: uint8[n/8] (LSB-first) -> int8[n] (+1/-1)
void unpack_signs_bits(const uint8_t* packed, int8_t* out, int n);

// Convert float32 LUT [size] -> uint16_t IEEE-754 fp16 [size]
void convert_f32_to_f16(const float* src, uint16_t* dst, int n);

// Convert BF16 [n] -> FP32 [n]
void convert_bf16_to_f32(const uint16_t* src, float* dst, int n);

// Convert FP16 [n] -> FP32 [n]
void convert_f16_to_f32(const uint16_t* src, float* dst, int n);

// Decode single row of RTR/LM into float32[n] (used by PLETableReader & parity tests)
void decode_rtr_row_f32(const uint32_t* row_u32, float scale, const float* lut_f32,
                        float* out, int n, QuantFmt fmt);
void decode_lm_row_f32(const uint8_t* row_bytes, float scale, const float* lut_f32,
                       float* out, int n, int bits);

// ============================================================================
// High-Performance Fused GEMV Kernels (y[r0..r1] = x_hat @ W[r0..r1]^T)
//   - fast_f16=true uses ARMv8.2-A FP16 NEON vfmaq_f16 with periodic FP32 flush
//     (2x FMA throughput on Cortex-A76/A55, L1-resident 8KB FP16 LUT).
//   - fast_f16=false uses exact FP32 accumulation.
//   - For RTR formats, caller passes x_rev[j] = x_hat[n - 1 - j] (and optional
//     x_rev_f16) so both bit stream and input vector scan monotonically forward!
// ============================================================================

// Quantized INT8 LUT for ARMv8.2-A NEON vqtbl + SDOT (vdotq_s32) acceleration
struct QuantLutI8 {
    std::vector<uint8_t> table;     // two's-complement int8 bytes (padded to >= 16/32/64/256/4096)
    std::vector<uint16_t> pair_rtr2;// 16384-entry (32 KB) 2-weight pair table for K=2 RTR
    std::vector<uint16_t> pair_rtr3;// 32768-entry (64 KB) 2-weight pair table for K=3 RTR (A76 L1d)
    float scale = 1.0f;             // lut_f32[k] ~= int8(table[k]) * scale
};

QuantLutI8 quantize_lut_i8(const float* lut_f32, int n);

// Quantize post-RHT activation vector x[n] (n % 64 == 0) into 64-element INT8 blocks
void quantize_x_q8_blk64(const float* x, int8_t* x_q8, float* x_scales, int n);

// Prepare reversed activation vectors once per input vector (shared across all experts)
void prepare_x_rev(const float* x_hat, float* x_rev_f32, uint16_t* x_rev_f16, int n);

// Prepare reversed + block-64 INT8 quantized activation for SDOT RTR GEMV
void prepare_x_rev_q8_blk64(const float* x_hat, int8_t* x_rev_q8, float* x_rev_scales, int n);

// Round 2/3/5: Zero-STLF GPR-packed 4KB/pair-LUT + ARM64 SDOT (vdotq_s32) RTR GEMV/GEMM
void gemv_rtr_sdot_rows(
    const uint32_t* codes,
    const uint16_t* scales_f16,
    const uint8_t* lut_u8,      // [4096] int8 bytes (4 KB -> 100% L1d resident)
    float lut_scale,
    const int8_t* x_rev_q8,     // [N] reversed post-RHT activation in int8
    const float* x_rev_scales,  // [N/64] per-64-element block scales
    float* y,
    int r0, int r1, int n,
    QuantFmt fmt,
    bool accumulate,
    float weight_mul = 1.0f,
    const uint16_t* pair_rtr2 = nullptr,
    const uint16_t* pair_rtr3 = nullptr);

// Round 3/5: Batched B-token RTR SDOT GEMM (decodes weights ONCE for all B tokens!)
void gemm_rtr_sdot_rows_batch(
    const uint32_t* codes,
    const uint16_t* scales_f16,
    const uint8_t* lut_u8,
    const uint16_t* pair_rtr2,  // optional 16384-entry pair table for RTR2
    float lut_scale,
    const int8_t* const* x_rev_q8_ptrs,    // [B] pointers to [N]
    const float* const* x_rev_scale_ptrs,  // [B] pointers to [N/64]
    float* const* y_ptrs,                  // [B] pointers to [M]
    const float* weight_muls,              // [B] per-token multiplier (e.g. router weight)
    int B,
    int r0, int r1, int n,
    QuantFmt fmt,
    bool accumulate,
    const uint16_t* pair_rtr3 = nullptr);

// Round 2/3: Pure NEON Register-LUT (vqtbl1/2/4q) + ARM64 SDOT (vdotq_s32) LM GEMV/GEMM
void gemv_lm_sdot_rows(
    const uint8_t* codes,
    const uint16_t* scales_f16,
    const uint8_t* lut_u8,      // [16/32/64/256] int8 bytes loaded ONCE into NEON registers
    float lut_scale,
    const int8_t* x_q8,         // [N] post-RHT activation in int8
    const float* x_scales,      // [N/64] per-64-element block scales
    float* y,
    int r0, int r1, int n,
    int bits,                   // 4, 5, 6, 8
    bool accumulate,
    float weight_mul = 1.0f);

// Round 3: Batched B-token LM SDOT GEMM (loads & vqtbl-unpacks weights ONCE for all B tokens!)
void gemm_lm_sdot_rows_batch(
    const uint8_t* codes,
    const uint16_t* scales_f16,
    const uint8_t* lut_u8,
    float lut_scale,
    const int8_t* x_q8,         // [B, N] contiguous
    const float* x_scales,      // [B, N/64] contiguous
    float* y,                   // [B, y_stride]
    int y_stride,
    const float* weight_muls,   // [B] or nullptr (= 1.0f)
    int B,
    int r0, int r1, int n,
    int bits,
    bool accumulate);

void gemv_rtr_rows(
    const uint32_t* codes,     // [M, wpr]
    const uint16_t* scales_f16,// [M] IEEE fp16
    const float* lut_f32,      // [4096]
    const uint16_t* lut_f16,   // [4096] (8 KB, L1 resident)
    const float* x_rev_f32,    // [N] reversed x_hat
    const uint16_t* x_rev_f16, // [N] reversed x_hat in fp16 (may be nullptr if !fast_f16)
    float* y,                  // [M]
    int r0, int r1, int n,
    QuantFmt fmt,
    bool fast_f16,
    bool accumulate,
    float weight_mul = 1.0f);

void gemv_lm_rows(
    const uint8_t* codes,      // packed lm4/lm5/lm6/lm8
    const uint16_t* scales_f16,// [M] IEEE fp16
    const float* lut_f32,      // [2^bits]
    const uint16_t* lut_f16,   // [2^bits]
    const float* x_f32,        // [N] already RHT-transformed
    const uint16_t* x_f16,     // [N] fp16 of x_f32
    float* y,                  // [M]
    int r0, int r1, int n,
    int bits,                  // 4, 5, 6, 8
    bool fast_f16,
    bool accumulate,
    float weight_mul = 1.0f);

void gemv_bf16_rows(
    const uint16_t* w_bf16,    // [M, N]
    const float* x_f32,        // [N]
    float* y,                  // [M]
    int r0, int r1, int n,
    bool accumulate = false,
    float weight_mul = 1.0f);

void gemm_bf16_rows_batch(
    const uint16_t* w_bf16,    // [M, N]
    const float* x_f32,        // [B, N]
    float* y,                  // [B, y_stride]
    int y_stride,
    const float* weight_muls,  // [B] or nullptr
    int B,
    int r0, int r1, int n,
    bool accumulate = false);

void gemv_f16_rows(
    const uint16_t* w_f16,     // [M, N]
    const float* x_f32,        // [N]
    float* y,                  // [M]
    int r0, int r1, int n,
    bool accumulate = false,
    float weight_mul = 1.0f);

void gemm_f16_rows_batch(
    const uint16_t* w_f16,     // [M, N]
    const float* x_f32,        // [B, N]
    float* y,                  // [B, y_stride]
    int y_stride,
    const float* weight_muls,  // [B] or nullptr
    int B,
    int r0, int r1, int n,
    bool accumulate = false);

// ============================================================================
// Qwen4 Elementwise / Recurrence NEON Kernels
// ============================================================================

// Qwen4 RMSNorm: (x / rms(x)) * (1 + weight), grouped by group_size (default = dim)
void qwen4_rms_norm_f32(const float* x, const float* w, float* y, int total_dim, int group_size, float eps);

// NEON HC combine: h_wide[c*H + i] += delta[i] * inj[c]
void hc_combine_inplace_neon(float* h_wide, const float* delta, const float* inj, int C, int H);

// NEON HC & MoE activations (vectorized fast_exp_f32x4, zero scalar expf32!)
void hc_silu_scale_inplace_neon(float* x, int n, float scale);
void hc_gated_mix_neon(const float* hnorm, const float* up, float* mixed_out, int C, int H);
void silu_mul_f32_neon(const float* gate, const float* up, float* out, int n);

// NEON GDN conv1d(k=4) + SiLU for one token (updates 3-slot cbuf in place)
void gdn_conv_silu_neon(float* cbuf, const float* cw, const float* x_new, float* y_out, int dim);

// NEON Q8_0 KV cache quantize / dot product / axpy (32-elem blocks)
void quantize_q8_blk32_f16(const float* x, int8_t* q, uint16_t* sc_f16, int dim);
float dot_f32_q8_neon(const float* q, const int8_t* k_q8, const uint16_t* k_sc_f16, int dim);
void axpy_q8_neon(float* out, float weight, const int8_t* v_q8, const uint16_t* v_sc_f16, int dim);

// NEON SDOT QSA Indexer group scorer: scores[g] = sum_h ReLU(dot(iq[h], k_cmp[g])) for g in [g0, g1)
void qsa_score_q8_sdot_neon(
    const float* iq_f32,          // [idx_nh, idx_d]
    const int8_t* k_cmp_q8,       // [n_groups, idx_d]
    const uint16_t* k_cmp_sc,     // [n_groups, idx_d / 32] fp16 scales
    float* out_scores,            // [n_groups] (writes [g0, g1))
    int g0, int g1,
    int idx_nh = 4, int idx_d = 128);

// GatedDeltaNet single-token step for one value head h (128x128 FP32 state S)
void gdn_head_step_neon(
    float* S,           // [128, 128] FP32 in-place
    const float* q,     // [128] normalized & scaled by 1/sqrt(128)
    const float* k,     // [128] normalized
    const float* v,     // [128]
    float dec,          // exp(A_exp_neg[h] * softplus(a + dt_bias))
    float beta,         // sigmoid(b)
    float* out_v,       // [128]
    int dk = 128);

// Round 3: L1/L2-cached B-token GDN head step (reads S_in once, writes S_out once!)
void gdn_head_step_batch_neon(
    const float* S_in,  // [128, 128]
    float* S_out,       // [128, 128] (may alias S_in!)
    const float* q,     // [B, q_stride]
    int q_stride,
    const float* k,     // [B, k_stride]
    int k_stride,
    const float* v,     // [B, v_stride]
    int v_stride,
    const float* dec,   // [B]
    const float* beta,  // [B]
    float* out_v,       // [B, out_stride]
    int out_stride,
    int B,
    int dk = 128);

// Replay n_keep GDN steps in-place on S (for exact speculative rollback)
void gdn_head_replay_neon(
    float* S,           // [128, 128] in-place
    const float* k,     // [n_keep, dk]
    const float* v,     // [n_keep, dk]
    const float* dec,   // [n_keep]
    const float* beta,  // [n_keep]
    int n_keep,
    int dk = 128);

}  // namespace lamq
