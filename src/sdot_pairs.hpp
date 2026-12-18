#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <algorithm>
namespace lamq {
namespace pair_kernel {

// One 14/15-bit lookup provides two consecutive 12-bit trellis values.
// The final group has no following bits: fill them with zeros, never
// include bits from the next row (or read beyond the mapped file).
template<int K>
inline int8x16_t expand(uint64_t x, const uint16_t* lut) {
    constexpr uint64_t mask = (1ULL << (12+K))-1;
    auto four = [lut](uint64_t z) {
        const uint64_t v0 = lut[z & mask], v1 = lut[(z >> (2*K)) & mask];
        const uint64_t v2 = lut[(z >> (4*K)) & mask], v3 = lut[(z >> (6*K)) & mask];
        return (v0 | (v1<<16)) | ((v2 | (v3<<16))<<32);
    };
    return vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(four(x)),vcreate_u64(four(x >> (8*K)))));
}

template<int K,int BS>
void project(const uint32_t* __restrict codes, const uint16_t* scales, const uint16_t* __restrict lut,
             float lut_scale, const int8_t* const* x, const float* const* xs, float* const* y,
             const float* mul, int r0, int r1, int n, bool add) {
    const int blocks = n / 64;
    constexpr int group = K * 2;
    const int bytes = blocks * 4 * group;
    float factor[BS];
    for (int t=0; t<BS; ++t) factor[t] = (mul ? mul[t] : 1.f) * lut_scale;
    int r = r0;
    if constexpr (BS == 1) {
        const int8_t* xp0 = x[0];
        const float* xsp0 = xs[0];
        float* yp0 = y[0];
        const float f0 = factor[0];
        // 2-row dual-accumulator path: shares x loads and doubles SDOT ILP (+8.7%..11.9% on A733)
        for (; r + 1 < r1; r += 2) {
            auto p0 = reinterpret_cast<const uint8_t*>(codes) + static_cast<size_t>(r) * bytes;
            auto p1 = p0 + bytes;
            float s0 = 0.f, s1 = 0.f;
            for (int b = 0; b < blocks; ++b, p0 += 4 * group, p1 += 4 * group) {
                if (b + 4 < blocks) {
                    __builtin_prefetch(p0 + 16 * group, 0, 0);
                    __builtin_prefetch(p1 + 16 * group, 0, 0);
                }
                uint64_t a0, c0, d0, e0 = 0, a1, c1, d1, e1 = 0;
                std::memcpy(&a0, p0, 8); std::memcpy(&c0, p0 + group, 8); std::memcpy(&d0, p0 + 2 * group, 8);
                std::memcpy(&a1, p1, 8); std::memcpy(&c1, p1 + group, 8); std::memcpy(&d1, p1 + 2 * group, 8);
                if (b + 1 < blocks) {
                    std::memcpy(&e0, p0 + 3 * group, 8); std::memcpy(&e1, p1 + 3 * group, 8);
                } else {
                    std::memcpy(&e0, p0 + 3 * group, group); std::memcpy(&e1, p1 + 3 * group, group);
                }
                const auto* xb = xp0 + b * 64;
                const int8x16_t vx0 = vld1q_s8(xb), vx1 = vld1q_s8(xb + 16);
                const int8x16_t vx2 = vld1q_s8(xb + 32), vx3 = vld1q_s8(xb + 48);
                int32x4_t acc0a = vdotq_s32(vdupq_n_s32(0), expand<K>(a0, lut), vx0);
                int32x4_t acc0b = vdotq_s32(vdupq_n_s32(0), expand<K>(c0, lut), vx1);
                int32x4_t acc1a = vdotq_s32(vdupq_n_s32(0), expand<K>(a1, lut), vx0);
                int32x4_t acc1b = vdotq_s32(vdupq_n_s32(0), expand<K>(c1, lut), vx1);
                acc0a = vdotq_s32(acc0a, expand<K>(d0, lut), vx2);
                acc0b = vdotq_s32(acc0b, expand<K>(e0, lut), vx3);
                acc1a = vdotq_s32(acc1a, expand<K>(d1, lut), vx2);
                acc1b = vdotq_s32(acc1b, expand<K>(e1, lut), vx3);
                const float scx = xsp0[b];
                s0 += float(vaddvq_s32(vaddq_s32(acc0a, acc0b))) * scx;
                s1 += float(vaddvq_s32(vaddq_s32(acc1a, acc1b))) * scx;
            }
            __fp16 sc0, sc1;
            std::memcpy(&sc0, scales + r, 2); std::memcpy(&sc1, scales + r + 1, 2);
            float v0 = s0 * float(sc0) * f0, v1 = s1 * float(sc1) * f0;
            if (add) { yp0[r] += v0; yp0[r + 1] += v1; }
            else     { yp0[r]  = v0; yp0[r + 1]  = v1; }
        }
    }
    for (; r<r1; ++r) {
        auto p = reinterpret_cast<const uint8_t*>(codes) + static_cast<size_t>(r)*bytes;
        float sum[BS]{};
        for (int b=0; b<blocks; ++b, p+=4*group) {
            uint64_t a,c,d,e=0;
            std::memcpy(&a,p,8);
            std::memcpy(&c,p+group,8);
            std::memcpy(&d,p+2*group,8);
            if (b+1 < blocks) std::memcpy(&e,p+3*group,8);
            else              std::memcpy(&e,p+3*group,group);
            if (b+4 < blocks) __builtin_prefetch(p+16*group,0,0);
            const auto w0=expand<K>(a,lut), w1=expand<K>(c,lut), w2=expand<K>(d,lut), w3=expand<K>(e,lut);
            for(int t=0; t<BS; ++t) {
                const auto* xp = x[t] + b*64;
                int32x4_t acc0=vdotq_s32(vdupq_n_s32(0),w0,vld1q_s8(xp));
                int32x4_t acc1=vdotq_s32(vdupq_n_s32(0),w1,vld1q_s8(xp+16));
                acc0=vdotq_s32(acc0,w2,vld1q_s8(xp+32));
                acc1=vdotq_s32(acc1,w3,vld1q_s8(xp+48));
                sum[t] += float(vaddvq_s32(vaddq_s32(acc0,acc1)))*xs[t][b];
            }
        }
        __fp16 sc;
        std::memcpy(&sc,scales+r,2);
        for (int t=0; t<BS; ++t) {
            float v=sum[t]*float(sc)*factor[t];
            if (add) y[t][r] += v;
            else y[t][r] = v;
        }
    }
}
template<int K>
inline void dispatch(const uint32_t* codes,const uint16_t* scales,const uint16_t* pairs,float lut_scale,
                     const int8_t* const* x,const float* const* xs,float* const* y,const float* mul,
                     int B,int r0,int r1,int n,bool add) {
    auto run=[&]<int BS>(){project<K,BS>(codes,scales,pairs,lut_scale,x,xs,y,mul,r0,r1,n,add);};
    switch(B) {
        case 1:run.template operator()<1>();break;
        case 2:run.template operator()<2>();break;
        case 3:run.template operator()<3>();break;
        case 4:run.template operator()<4>();break;
        case 5:run.template operator()<5>();break;
    }
}
} // namespace pair_kernel
} // namespace lamq
