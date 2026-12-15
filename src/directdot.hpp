#pragma once
#include "sdot_pairs.hpp"
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
namespace lamq::stream {
template<int K, int B>
__attribute__((noinline)) void dot(const uint32_t* __restrict ptr,const uint16_t* sc,const uint16_t* __restrict pairs,
 float scale,const int8_t* const* xx, const float* const* ss,float* const* yy,const float* mul,int lo,int hi,int n,bool add){
    constexpr int step=K*2, size=4*step;
    int nb=n/64;
    float gain[B];
    for(int t=0;t<B;t++)gain[t]=scale*(mul?mul[t]:1.f);
    for(int r=lo;r<hi;r++){
        auto* u=(const uint8_t*)ptr+size_t(r)*size*nb;
        float sum[B]={};
        for(int j=0;j<nb;j++,u+=size) {
            uint64_t v[4]={};
            memcpy(v,u,8);memcpy(v+1,u+step,8);memcpy(v+2,u+2*step,8);
            if(j+1<nb)memcpy(v+3,u+step*3,8);else memcpy(v+3,u+3*step,step);
            if(j+4<nb)__builtin_prefetch(u+4*size,0,0);
            int32x4_t l[B],h[B];
            #pragma GCC unroll 8
            for(int t=0;t<B;t++)l[t]=h[t]=vdupq_n_s32(0);
            #pragma GCC unroll 4
            for(int i=0;i<4;i++){
                int8x16_t w=pair_kernel::expand<K>(v[i],pairs);
                #pragma GCC unroll 8
                for(int t=0;t<B;t++){
                    auto& z=(i&1)?h[t]:l[t];
                    z=vdotq_s32(z,w,vld1q_s8(xx[t]+64*j+16*i));
                }
            }
            #pragma GCC unroll 8
            for(int t=0;t<B;t++)sum[t]+=float(vaddvq_s32(vaddq_s32(l[t],h[t])))*ss[t][j];
        }
        __fp16 s;memcpy(&s,sc+r,2);
        for(int t=0;t<B;t++){
            float z=sum[t]*float(s)*gain[t];
            if(add) yy[t][r]+=z;else yy[t][r]=z;
        }
    }
}
template<int K>
inline void run(const uint32_t* ptr,const uint16_t* sc,const uint16_t* pairs,
 float scale,const int8_t* const* xx,const float* const* ss,float* const* yy,const float* mul,int B,int lo,int hi,int n,bool add){
#define DO(Z) case Z: dot<K,Z>(ptr,sc,pairs,scale,xx,ss,yy,mul,lo,hi,n,add);return
    switch(B){DO(1);DO(2);DO(3);DO(4);DO(5);DO(6);DO(7);DO(8);}
#undef DO
}
}
