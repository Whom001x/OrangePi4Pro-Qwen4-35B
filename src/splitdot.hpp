#pragma once
#include "panel.hpp"
namespace lamq::splitdot {
// Two or four dependency chains cover the same 64-element integer block.
// Use exact s32 sums; keep the original FP32 block rounding points.
template<int Bits,int B,int streams>
__attribute__((noinline)) void kernel(const uint8_t* __restrict codes,const uint16_t* sc,const uint8_t* lut,float ls,
    const int8_t* __restrict x,const float* __restrict sx,float* __restrict y,int stride,const float* wm,
    int r0,int r1,int n,bool add) {
    const int nb=n/64;
    int8x16x4_t lut6{};
    if constexpr(Bits==6)lut6=vld1q_s8_x4((const int8_t*)lut);
    float factor[B];
    for(int t=0;t<B;t++)factor[t]=ls*(wm?wm[t]:1.f);
    for(int r=r0;r<r1;r+=4){
        const auto* p=codes+size_t(r)*nb*(Bits*8);
        float32x4_t sums[B];
        for(auto& f:sums)f=vdupq_n_f32(0);
        for(int b=0;b<nb;b++){
            int32x4_t acc[streams][B];
            for(auto& s:acc)for(auto& a:s)a=vdupq_n_s32(0);
            constexpr int pf = (Bits==8) ? 4 : 3;
            if (b+pf<nb)__builtin_prefetch(p+pf*Bits*32,0,0);
            #pragma GCC unroll 4
            for(int k=0;k<64;k+=16) {
                int8x16x4_t w;
                if constexpr(Bits==6)w=panel::load6(p,lut6);
                else w=vld1q_s8_x4((const int8_t*)p);
                p+=8*Bits;
                #pragma GCC unroll 8
                for(int t=0;t<B;t++) {
                    const int8x16_t a=vld1q_s8(x+t*n+64*b+k);
                    acc[0][t]=vdotq_laneq_s32(acc[0][t],w.val[0],a,0);
                    acc[1%streams][t]=vdotq_laneq_s32(acc[1%streams][t],w.val[1],a,1);
                    acc[2%streams][t]=vdotq_laneq_s32(acc[2%streams][t],w.val[2],a,2);
                    acc[3%streams][t]=vdotq_laneq_s32(acc[3%streams][t],w.val[3],a,3);
                }
            }
            for(int t=0;t<B;++t){
                if constexpr(streams==4){
                    acc[0][t]=vaddq_s32(acc[0][t],acc[2][t]);
                    acc[1][t]=vaddq_s32(acc[1][t],acc[3][t]);
                }
                if constexpr(streams>=2) acc[0][t]=vaddq_s32(acc[0][t],acc[1][t]);
                sums[t]=vfmaq_n_f32(sums[t],vcvtq_f32_s32(acc[0][t]),sx[t*nb+b]);
            }
        }
        auto scale=vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc+r)));
        for(int t=0;t<B;t++){
            auto* out=y+t*stride+r;
            float32x4_t l=vmulq_n_f32(scale,factor[t]);
            asm("" : "+w"(l));
            auto z=vmulq_f32(sums[t],l);
            if(add)z=vaddq_f32(vld1q_f32(out),z);
            vst1q_f32(out,z);
        }
    }
}
template<int S> inline void run(const uint8_t* codes,const uint16_t* sc,const uint8_t* lut,float ls,
                    const int8_t* x,const float* sx,float* y,int stride,const float* wm,
                    int batch,int r0,int r1,int n,int bits,bool add){
    auto call=[&]<int B>(){
        auto fn=bits==6?kernel<6,B,S>:kernel<8,B,S>;
        fn(codes,sc,lut,ls,x,sx,y,stride,wm,r0,r1,n,add);
    };
    switch(batch){
        case 1:call.template operator()<1>();return;
        case 2:call.template operator()<2>();return;
        case 3:call.template operator()<3>();return;
        case 4:call.template operator()<4>();return;
        case 5:call.template operator()<5>();return;
        case 6:call.template operator()<6>();return;
        case 7:call.template operator()<7>();return;
        case 8:call.template operator()<8>();return;
    }
}
}