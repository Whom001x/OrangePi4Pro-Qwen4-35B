// C API for Python parity testing against upstream LookAtMyQuant codec.py
// and micro-benchmarking ARM64 NEON kernels directly on Orange Pi 4 Pro.
#include "lamq_kernels.hpp"
#include <cstdint>
#include <vector>

using namespace lamq;

extern "C" {

void lamq_rht_in_f32(const float* x, const int8_t* signs, float* y, int n) {
    rht_in_f32(x, signs, y, n);
}

void lamq_rht_out_f32(const float* x, const int8_t* signs, float* y, int n) {
    rht_out_f32(x, signs, y, n);
}

void lamq_decode_rtr_row(const uint32_t* row_u32, float scale, const float* lut_f32,
                         float* out, int n, const char* fmt_name) {
    decode_rtr_row_f32(row_u32, scale, lut_f32, out, n, parse_fmt(fmt_name));
}

void lamq_gemv_rtr(const uint32_t* codes, const uint16_t* scales_f16,
                   const float* lut_f32, const float* x_hat,
                   float* y, int m, int n, const char* fmt_name, int fast_f16) {
    QuantFmt fmt = parse_fmt(fmt_name);
    std::vector<float> x_rev(n);
    std::vector<uint16_t> x_rev_f16(n);
    std::vector<uint16_t> lut_f16(4096);
    prepare_x_rev(x_hat, x_rev.data(), fast_f16 ? x_rev_f16.data() : nullptr, n);
    if (fast_f16) convert_f32_to_f16(lut_f32, lut_f16.data(), 4096);
    gemv_rtr_rows(codes, scales_f16, lut_f32, fast_f16 ? lut_f16.data() : nullptr,
                  x_rev.data(), fast_f16 ? x_rev_f16.data() : nullptr,
                  y, 0, m, n, fmt, fast_f16 != 0, false, 1.0f);
}

void lamq_gemv_lm(const uint8_t* codes, const uint16_t* scales_f16,
                  const float* lut_f32, const float* x_hat,
                  float* y, int m, int n, int bits, int fast_f16) {
    int lut_n = 1 << bits;
    std::vector<uint16_t> x_f16(n), lut_f16(lut_n);
    if (fast_f16) {
        convert_f32_to_f16(x_hat, x_f16.data(), n);
        convert_f32_to_f16(lut_f32, lut_f16.data(), lut_n);
    }
    gemv_lm_rows(codes, scales_f16, lut_f32, fast_f16 ? lut_f16.data() : nullptr,
                 x_hat, fast_f16 ? x_f16.data() : nullptr,
                 y, 0, m, n, bits, fast_f16 != 0, false, 1.0f);
}

void lamq_gemv_bf16(const uint16_t* w_bf16, const float* x, float* y, int m, int n) {
    gemv_bf16_rows(w_bf16, x, y, 0, m, n, false, 1.0f);
}

void lamq_gemv_rtr_sdot(const uint32_t* codes, const uint16_t* scales_f16,
                        const float* lut_f32, const float* x_hat,
                        float* y, int m, int n, const char* fmt_name) {
    QuantFmt fmt = parse_fmt(fmt_name);
    auto qlut = quantize_lut_i8(lut_f32, 4096);
    std::vector<int8_t> x_rev_q8(n);
    std::vector<float> x_rev_sc(n / 64);
    prepare_x_rev_q8_blk64(x_hat, x_rev_q8.data(), x_rev_sc.data(), n);
    gemv_rtr_sdot_rows(codes, scales_f16, qlut.table.data(), qlut.scale,
                       x_rev_q8.data(), x_rev_sc.data(), y, 0, m, n, fmt, false, 1.0f,
                       qlut.pair_rtr2.empty() ? nullptr : qlut.pair_rtr2.data(),
                       qlut.pair_rtr3.empty() ? nullptr : qlut.pair_rtr3.data());
}

void lamq_gemv_rtr_sdot_nopair(const uint32_t* codes, const uint16_t* scales_f16,
                               const float* lut_f32, const float* x_hat,
                               float* y, int m, int n, const char* fmt_name) {
    QuantFmt fmt = parse_fmt(fmt_name);
    auto qlut = quantize_lut_i8(lut_f32, 4096);
    std::vector<int8_t> x_rev_q8(n);
    std::vector<float> x_rev_sc(n / 64);
    prepare_x_rev_q8_blk64(x_hat, x_rev_q8.data(), x_rev_sc.data(), n);
    gemv_rtr_sdot_rows(codes, scales_f16, qlut.table.data(), qlut.scale,
                       x_rev_q8.data(), x_rev_sc.data(), y, 0, m, n, fmt, false, 1.0f,
                       nullptr, nullptr);
}

void lamq_gemv_lm_sdot(const uint8_t* codes, const uint16_t* scales_f16,
                       const float* lut_f32, const float* x_hat,
                       float* y, int m, int n, int bits) {
    auto qlut = quantize_lut_i8(lut_f32, 1 << bits);
    std::vector<int8_t> x_q8(n);
    std::vector<float> x_sc(n / 64);
    quantize_x_q8_blk64(x_hat, x_q8.data(), x_sc.data(), n);
    gemv_lm_sdot_rows(codes, scales_f16, qlut.table.data(), qlut.scale,
                      x_q8.data(), x_sc.data(), y, 0, m, n, bits, false, 1.0f);
}

void lamq_gemm_rtr_sdot_batch(const uint32_t* codes, const uint16_t* scales_f16,
                              const float* lut_f32, const float* x_hat_batch,
                              float* y_batch, int B, int m, int n, const char* fmt_name) {
    QuantFmt fmt = parse_fmt(fmt_name);
    auto qlut = quantize_lut_i8(lut_f32, 4096);
    int nb = n / 64;
    std::vector<int8_t> x_q8(static_cast<size_t>(B) * n);
    std::vector<float> x_sc(static_cast<size_t>(B) * nb);
    std::vector<const int8_t*> xptrs(B);
    std::vector<const float*> sptrs(B);
    std::vector<float*> yptrs(B);
    for (int t = 0; t < B; ++t) {
        prepare_x_rev_q8_blk64(x_hat_batch + static_cast<size_t>(t) * n,
                               x_q8.data() + static_cast<size_t>(t) * n,
                               x_sc.data() + static_cast<size_t>(t) * nb, n);
        xptrs[t] = x_q8.data() + static_cast<size_t>(t) * n;
        sptrs[t] = x_sc.data() + static_cast<size_t>(t) * nb;
        yptrs[t] = y_batch + static_cast<size_t>(t) * m;
    }
    gemm_rtr_sdot_rows_batch(codes, scales_f16, qlut.table.data(),
                             qlut.pair_rtr2.empty() ? nullptr : qlut.pair_rtr2.data(),
                             qlut.scale, xptrs.data(), sptrs.data(), yptrs.data(),
                             nullptr, B, 0, m, n, fmt, false,
                             qlut.pair_rtr3.empty() ? nullptr : qlut.pair_rtr3.data());
}

void lamq_gemm_lm_sdot_batch(const uint8_t* codes, const uint16_t* scales_f16,
                             const float* lut_f32, const float* x_hat_batch,
                             float* y_batch, int B, int m, int n, int bits) {
    auto qlut = quantize_lut_i8(lut_f32, 1 << bits);
    int nb = n / 64;
    std::vector<int8_t> x_q8(static_cast<size_t>(B) * n);
    std::vector<float> x_sc(static_cast<size_t>(B) * nb);
    for (int t = 0; t < B; ++t) {
        quantize_x_q8_blk64(x_hat_batch + static_cast<size_t>(t) * n,
                            x_q8.data() + static_cast<size_t>(t) * n,
                            x_sc.data() + static_cast<size_t>(t) * nb, n);
    }
    gemm_lm_sdot_rows_batch(codes, scales_f16, qlut.table.data(), qlut.scale,
                            x_q8.data(), x_sc.data(), y_batch, m, nullptr, B, 0, m, n, bits, false);
}

void lamq_gdn_step(float* S, const float* q, const float* k, const float* v,
                   float dec, float beta, float* out_v, int dk) {
    gdn_head_step_neon(S, q, k, v, dec, beta, out_v, dk);
}

void lamq_gdn_step_batch(const float* S_in, float* S_out,
                         const float* q, const float* k, const float* v,
                         const float* dec, const float* beta, float* out_v, int B, int dk) {
    gdn_head_step_batch_neon(S_in, S_out, q, dk, k, dk, v, dk, dec, beta, out_v, dk, B, dk);
}

void lamq_gdn_replay(float* S, const float* k, const float* v,
                     const float* dec, const float* beta, int n_keep, int dk) {
    gdn_head_replay_neon(S, k, v, dec, beta, n_keep, dk);
}

void lamq_gdn_conv_silu(float* cbuf, const float* cw, const float* x_new, float* y_out, int dim) {
    gdn_conv_silu_neon(cbuf, cw, x_new, y_out, dim);
}

void lamq_hc_silu_scale(float* x, int n, float scale) {
    hc_silu_scale_inplace_neon(x, n, scale);
}

void lamq_hc_gated_mix(const float* hnorm, const float* up, float* mixed_out, int C, int H) {
    hc_gated_mix_neon(hnorm, up, mixed_out, C, H);
}

void lamq_silu_mul(const float* gate, const float* up, float* out, int n) {
    silu_mul_f32_neon(gate, up, out, n);
}

void lamq_qsa_score_q8(const float* iq_f32, const float* k_cmp_f32,
                       float* out_scores, int n_groups, int idx_nh, int idx_d) {
    int nb = idx_d / 32;
    std::vector<int8_t> kq(static_cast<size_t>(n_groups) * idx_d);
    std::vector<uint16_t> ksc(static_cast<size_t>(n_groups) * nb);
    for (int g = 0; g < n_groups; ++g) {
        quantize_q8_blk32_f16(k_cmp_f32 + static_cast<size_t>(g) * idx_d,
                              kq.data() + static_cast<size_t>(g) * idx_d,
                              ksc.data() + static_cast<size_t>(g) * nb, idx_d);
    }
    qsa_score_q8_sdot_neon(iq_f32, kq.data(), ksc.data(), out_scores, 0, n_groups, idx_nh, idx_d);
}

}  // extern "C"
