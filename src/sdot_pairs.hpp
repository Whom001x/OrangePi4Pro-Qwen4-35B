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
    for (int r=r0; r<r1; ++r) {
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
                int32x4_t acc=vdotq_s32(vdupq_n_s32(0),w0,vld1q_s8(xp));
                acc=vdotq_s32(acc,w1,vld1q_s8(xp+16));
                acc=vdotq_s32(acc,w2,vld1q_s8(xp+32));
                acc=vdotq_s32(acc,w3,vld1q_s8(xp+48));
                sum[t] += float(vaddvq_s32(acc))*xs[t][b];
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
