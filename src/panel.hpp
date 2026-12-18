#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstddef>
// Panel of 4 adjacent output rows. Each SDOT lane accumulates one row.
// A full K=64 block exact int dot is rounded only once, then scaled per token.
namespace lamq::panel {
template<int Bits>
inline void pack4(const uint8_t* src,uint8_t* tgt,int n) {
    constexpr int bytes=Bits*8;
    const int pitch=n*Bits/8;
    for(int b=0;b<n/64;++b) {
        uint8_t c[256];
        for(int r=0;r<4;++r){
            const uint8_t* p=src+r*pitch+bytes*b;
            for(int i=0;i<64;++i){
                int k=(i*Bits)>>3, off=(i*Bits)&7;
                unsigned u=p[k];
                if(off+Bits>8)u|=unsigned(p[k+1])<<8;
                c[i/4*16+r*4+(i&3)]=uint8_t((u>>off)&((1u<<Bits)-1));
            }
        }
        if constexpr(Bits==8) std::memcpy(tgt,c,sizeof(c));
        else {
            constexpr int count=Bits==6?4:8;
            for(int t=0;t<16;t+=count)for(int j=0;j<16;++j){
                uint64_t u=0;
                for(int i=0;i<count;++i) u |= uint64_t(c[(t+i)*16+j])<<(i*Bits);
                for(int k=0;k<count*Bits/8;++k)tgt[t*Bits*2+16*k+j]=uint8_t(u>>(8*k));
            }
        }
        tgt+=4*bytes;
    }
}

inline int8x16x4_t load6(const uint8_t* p,const int8x16x4_t& lut) {
    const auto a=vld1q_u8(p), b=vld1q_u8(p+16), c=vld1q_u8(p+32), m=vdupq_n_u8(63);
    int8x16x4_t w;
    w.val[0]=vqtbl4q_s8(lut,vandq_u8(a,m));
    w.val[1]=vqtbl4q_s8(lut,vandq_u8(vsliq_n_u8(vshrq_n_u8(a,6),b,2),m));
    w.val[2]=vqtbl4q_s8(lut,vandq_u8(vsliq_n_u8(vshrq_n_u8(b,4),c,4),m));
    w.val[3]=vqtbl4q_s8(lut,vshrq_n_u8(c,2));
    return w;
}
inline void load5(const uint8_t* p,const int8x16x2_t& lut,int8x16x4_t& l,int8x16x4_t& h) {
    const auto a=vld1q_u8(p), b=vld1q_u8(p+16),c=vld1q_u8(p+32),d=vld1q_u8(p+48),e=vld1q_u8(p+64),m=vdupq_n_u8(31);
    l.val[0]=vqtbl2q_s8(lut,vandq_u8(a,m));
    l.val[1]=vqtbl2q_s8(lut,vandq_u8(vsliq_n_u8(vshrq_n_u8(a,5),b,3),m));
    l.val[2]=vqtbl2q_s8(lut,vandq_u8(vshrq_n_u8(b,2),m));
    l.val[3]=vqtbl2q_s8(lut,vandq_u8(vsliq_n_u8(vshrq_n_u8(b,7),c,1),m));
    h.val[0]=vqtbl2q_s8(lut,vandq_u8(vsliq_n_u8(vshrq_n_u8(c,4),d,4),m));
    h.val[1]=vqtbl2q_s8(lut,vandq_u8(vshrq_n_u8(d,1),m));
    h.val[2]=vqtbl2q_s8(lut,vandq_u8(vsliq_n_u8(vshrq_n_u8(d,6),e,2),m));
    h.val[3]=vqtbl2q_s8(lut,vshrq_n_u8(e,3));
}
template<int Bits,int B>
inline void kernel(const uint8_t* __restrict codes,const uint16_t* sc,const uint8_t* lut,float ls,
                   const int8_t* __restrict x,const float* __restrict sx,float* __restrict y,int stride,
                   const float* wm,int r0,int r1,int n,bool add) {
    int8x16x4_t lut6{};
    int8x16x2_t lut5{};
    if constexpr(Bits==6)lut6=vld1q_s8_x4(reinterpret_cast<const int8_t*>(lut));
    if constexpr(Bits==5)lut5=vld1q_s8_x2(reinterpret_cast<const int8_t*>(lut));
    const int blocks=n/64;
    float factor[B];
    for(int t=0;t<B;++t)factor[t]=ls*(wm?wm[t]:1.f);
    for(int r=r0;r<r1;r+=4){
        const auto* p=codes+size_t(r)*blocks*(Bits*8);
        float32x4_t sums[B];
        for(int t=0;t<B;++t)sums[t]=vdupq_n_f32(0);
        for(int b=0;b<blocks;++b){
            if constexpr(Bits==5 && B!=2) {
                int32x4_t acc0[B], acc1[B];
                for(int t=0;t<B;++t){acc0[t]=vdupq_n_s32(0);acc1[t]=vdupq_n_s32(0);}
                if (b+4<blocks) __builtin_prefetch(p+4*Bits*32,0,0);
                auto reduce2=[&](const int8x16x4_t& w,int k){
                    #pragma GCC unroll 8
                    for(int t=0;t<B;++t){
                        const int8x16_t a=vld1q_s8(x+t*n+64*b+k);
                        acc0[t]=vdotq_laneq_s32(acc0[t],w.val[0],a,0);
                        acc1[t]=vdotq_laneq_s32(acc1[t],w.val[1],a,1);
                        acc0[t]=vdotq_laneq_s32(acc0[t],w.val[2],a,2);
                        acc1[t]=vdotq_laneq_s32(acc1[t],w.val[3],a,3);
                    }
                };
                #pragma GCC unroll 2
                for (int k=0;k<64;k+=32){
                    int8x16x4_t lo,hi;load5(p,lut5,lo,hi);
                    reduce2(lo,k);reduce2(hi,k+16);p+=80;
                }
                for(int t=0;t<B;++t)
                    sums[t]=vfmaq_n_f32(sums[t],vcvtq_f32_s32(vaddq_s32(acc0[t],acc1[t])),sx[t*blocks+b]);
            } else {
                int32x4_t acc[B];
                for(int t=0;t<B;++t)acc[t]=vdupq_n_s32(0);
                constexpr int pf = (Bits==8) ? 4 : 2;
                if (b+pf<blocks) __builtin_prefetch(p+pf*Bits*32,0,0);
                auto reduce=[&](int8x16x4_t w,int k){
                    #pragma GCC unroll 12
                    for(int t=0;t<B;++t){
                        const int8x16_t a=vld1q_s8(x+t*n+64*b+k);
                        acc[t]=vdotq_laneq_s32(acc[t],w.val[0],a,0);
                        acc[t]=vdotq_laneq_s32(acc[t],w.val[1],a,1);
                        acc[t]=vdotq_laneq_s32(acc[t],w.val[2],a,2);
                        acc[t]=vdotq_laneq_s32(acc[t],w.val[3],a,3);
                    }
                };
                if constexpr(Bits==5){
                    #pragma GCC unroll 2
                    for (int k=0;k<64;k+=32){
                        int8x16x4_t lo,hi;load5(p,lut5,lo,hi);
                        reduce(lo,k);reduce(hi,k+16);p+=80;
                    }
                } else {
                    #pragma GCC unroll 4
                    for(int k=0;k<64;k+=16){
                        int8x16x4_t w;
                        if constexpr(Bits==6)w=load6(p,lut6);
                        else w=vld1q_s8_x4(reinterpret_cast<const int8_t*>(p));
                        reduce(w,k);p+=8*Bits;
                    }
                }
                for(int t=0;t<B;++t)
                    sums[t]=vfmaq_n_f32(sums[t],vcvtq_f32_s32(acc[t]),sx[t*blocks+b]);
            }
        }
        auto scale=vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc+r)));
        for(int t=0;t<B;++t){
            auto* out=y+t*stride+r;
            float32x4_t l=vmulq_n_f32(scale,factor[t]);
            asm("" : "+w"(l));
            auto z=vmulq_f32(sums[t],l);
            if(add) z=vaddq_f32(vld1q_f32(out),z);
            vst1q_f32(out,z);
        }
    }
}
}  // namespace lamq::panel
