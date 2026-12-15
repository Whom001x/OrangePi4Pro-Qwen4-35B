#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace lamq::tile {

// For each group of four tokens, interleave their int32-sized slices.
// A dot-product lane now holds a complete token, without horizontal sums.
inline void pack4(const int8_t* x, const float* xs, int8_t* dst, float* ds, int n) {
    for (int i = 0; i < n; i += 16) {
        int32x4x4_t z;
        for (int t = 0; t < 4; ++t) z.val[t] = vreinterpretq_s32_s8(vld1q_s8(x + t*n + i));
        int32_t tmp[16];
        vst4q_s32(tmp,z);
        std::memcpy(dst + 4*i, tmp, 64);
    }
    for (int i = 0; i < n/64; ++i)
        for (int t = 0; t < 4; ++t)
            ds[4*i+t] = xs[(n/64)*t+i];
}

inline int8x16x4_t load6(const uint8_t* p, const int8x16x4_t& lut) {
    const uint8x16x3_t in = vld3q_u8(p);
    const auto a = in.val[0], b = in.val[1], c = in.val[2];
    const auto mask = vdupq_n_u8(63);
    int8x16x4_t w;
    w.val[0] = vqtbl4q_s8(lut, vandq_u8(a, mask));
    w.val[1] = vqtbl4q_s8(lut, vandq_u8(vsliq_n_u8(vshrq_n_u8(a, 6), b, 2), mask));
    w.val[2] = vqtbl4q_s8(lut, vandq_u8(vsliq_n_u8(vshrq_n_u8(b, 4), c, 4), mask));
    w.val[3] = vqtbl4q_s8(lut, vshrq_n_u8(c, 2));
    return w;
}

inline int32x4_t dot4(const int8_t* x4, const int8x16x4_t& w) {
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
    #pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        auto a = vld1q_s8_x4(x4 + 64*i);
        s0 = vdotq_laneq_s32(s0, a.val[0], w.val[i], 0);
        s1 = vdotq_laneq_s32(s1, a.val[1], w.val[i], 1);
        s2 = vdotq_laneq_s32(s2, a.val[2], w.val[i], 2);
        s3 = vdotq_laneq_s32(s3, a.val[3], w.val[i], 3);
    }
    return vaddq_s32(vaddq_s32(s0,s1),vaddq_s32(s2,s3));
}
template<int B, bool Six>
inline void project(const uint8_t* __restrict codes, const uint16_t* scales, const uint8_t* lut6,
                    float lut_scale, const int8_t* __restrict x4, const float* __restrict xs4,
                    const int8_t* __restrict x, const float* __restrict xs,
                    float* __restrict y, int stride, const float* mul, int r0, int r1, int n, bool add) {
    const int nb = n / 64;
    constexpr int block = Six ? 48 : 64;
    int8x16x4_t lut{};
    if constexpr (Six) lut = vld1q_s8_x4(reinterpret_cast<const int8_t*>(lut6));
    float factor[B];
    for (int t = 0; t < B; ++t) factor[t] = lut_scale * (mul ? mul[t] : 1.0f);
    for (int r = r0; r < r1; ++r) {
        const auto* p = codes + static_cast<size_t>(r)*nb*block;
        float32x4_t sum = vdupq_n_f32(0.f);
        float last = 0.f;
        for (int b = 0; b < nb; ++b) {
            if (b+4 < nb) __builtin_prefetch(p+(b+4)*block,0,0);
            int8x16x4_t w;
            if constexpr (Six) w = load6(p+b*block,lut);
            else w = vld1q_s8_x4(reinterpret_cast<const int8_t*>(p+b*block));
            const auto dots = dot4(x4+b*256,w);
            sum = vfmaq_f32(sum, vcvtq_f32_s32(dots), vld1q_f32(xs4+4*b));
            if constexpr(B==5) {
                const auto a = vld1q_s8_x4(x+4*n+b*64);
                auto l = vdotq_s32(vdupq_n_s32(0),w.val[0],a.val[0]);
                auto h = vdotq_s32(vdupq_n_s32(0),w.val[1],a.val[1]);
                l = vdotq_s32(l,w.val[2],a.val[2]);
                h = vdotq_s32(h,w.val[3],a.val[3]);
                last += float(vaddvq_s32(vaddq_s32(l,h)))*xs[4*nb+b];
            }
        }
        __fp16 sc;
        std::memcpy(&sc,scales+r,sizeof(sc));
        float tmp[B];
        vst1q_f32(tmp,sum);
        if constexpr (B==5) tmp[4] = last;
        for (int t=0;t<B;++t) {
            float value = tmp[t]*float(sc)*factor[t];
            if (add) y[t*stride+r] += value;
            else y[t*stride+r] = value;
        }
    }
}
} // namespace lamq::tile
