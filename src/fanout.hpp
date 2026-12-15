#pragma once
#include "lamq_kernels.hpp"
#include "sdot_pairs.hpp"
#include <arm_neon.h>
#include <cstring>
#include <algorithm>

// Decode each block of trellis weights once for all the positions that
// chose this expert. Four lanes in a floating-point accumulator represent
// four complete tokens, no partial results are stored between K blocks.
namespace lamq::fanout {
template<int K,int B>
void project(const uint32_t* codes,const uint16_t* sc,const uint16_t* pairs,float ls,
             const int8_t*const* x,const float*const* sx,float*const* y,const float* mul,
             int lo,int hi,int n,bool add){
    constexpr int step=2*K, bytes=8*K;
    constexpr int groups=(B+3)/4;
    const int blocks=n>>6;
    alignas(64) float packed[groups][32][4];
    float factor[B];
    for(int t=0;t<B;++t){
        factor[t]=ls*(mul?mul[t]:1.f);
        for(int j=0;j<blocks;++j)packed[t/4][j][t&3]=sx[t][j];
    }
    if constexpr(B%4)for(int j=0;j<blocks;++j)
        for(int t=B%4;t<4;++t)packed[groups-1][j][t]=0.f;
    for(int r=lo;r<hi;r++){
        const uint8_t* p=reinterpret_cast<const uint8_t*>(codes)+size_t(r)*blocks*bytes;
        float32x4_t sums[groups];
        for(int g=0;g<groups;++g)sums[g]=vdupq_n_f32(0);
        for(int j=0;j<blocks;++j,p+=bytes){
            uint64_t a,b,c,d=0;
            std::memcpy(&a,p,8);std::memcpy(&b,p+step,8);std::memcpy(&c,p+2*step,8);
            if(j+1<blocks)std::memcpy(&d,p+3*step,8);
            else std::memcpy(&d,p+3*step,step);
            if(j+4<blocks)__builtin_prefetch(p+bytes*4,0,0);
            auto w0=pair_kernel::expand<K>(a,pairs),w1=pair_kernel::expand<K>(b,pairs);
            auto w2=pair_kernel::expand<K>(c,pairs),w3=pair_kernel::expand<K>(d,pairs);
            #pragma GCC unroll 4
            for(int g=0;g<groups;g++){
                auto dot=[&](int t){
                    if(t>=B)return vdupq_n_s32(0);
                    const int8_t* v=x[t]+64*j;
                    auto acc=vdotq_s32(vdupq_n_s32(0),w0,vld1q_s8(v));
                    acc=vdotq_s32(acc,w1,vld1q_s8(v+16));
                    acc=vdotq_s32(acc,w2,vld1q_s8(v+32));
                    return vdotq_s32(acc,w3,vld1q_s8(v+48));
                };
                auto a0=dot(4*g),a1=dot(4*g+1),a2=dot(4*g+2),a3=dot(4*g+3);
                auto z=vpaddq_s32(vpaddq_s32(a0,a1),vpaddq_s32(a2,a3));
                sums[g]=vfmaq_f32(sums[g],vcvtq_f32_s32(z),vld1q_f32(packed[g][j]));
            }
        }
        __fp16 v;std::memcpy(&v,sc+r,2);
        float tmp[4*groups];
        for(int g=0;g<groups;++g)vst1q_f32(tmp+4*g,sums[g]);
        for(int t=0;t<B;++t){
            float val=tmp[t]*float(v)*factor[t];
            if(add)y[t][r]+=val;
            else y[t][r]=val;
        }
    }
}
template<int K>
bool dispatch(const uint32_t* codes,const uint16_t* sc,const uint16_t* pairs,float ls,
              const int8_t*const* x,const float*const* sx,float*const* y,const float* mul,
              int B,int lo,int hi,int n,bool add){
    if(!pairs || (n!=512 && n!=2048))return false;
    auto run=[&]<int b>() {project<K,b>(codes,sc,pairs,ls,x,sx,y,mul,lo,hi,n,add);};
    while(B>8){
        run.template operator()<8>();B-=8;x+=8;sx+=8;y+=8;if(mul)mul+=8;
    }
    switch(B){
        case 8:run.template operator()<8>();break;
        case 7:run.template operator()<7>();break;
        case 6:run.template operator()<6>();break;
        case 5:run.template operator()<5>();break;
        case 4:run.template operator()<4>();break;
        case 3:run.template operator()<3>();break;
        case 2:run.template operator()<2>();break;
        case 1:run.template operator()<1>();break;
        default:return false;
    }
    return true;
}
}
