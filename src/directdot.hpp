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
    int nb=n/64, rbytes=nb*size;
    float gain[B];
    for(int t=0;t<B;t++)gain[t]=scale*(mul?mul[t]:1.f);
    int r=lo;
    if constexpr (B <= 4) {
        for(; r+1<hi; r+=2){
            auto* u0=(const uint8_t*)ptr+size_t(r)*rbytes;
            auto* u1=u0+rbytes;
            float s0[B]={}, s1[B]={};
            for(int j=0;j<nb;j++,u0+=size,u1+=size){
                uint64_t v0[4]={}, v1[4]={};
                memcpy(v0,u0,8);memcpy(v0+1,u0+step,8);memcpy(v0+2,u0+2*step,8);
                memcpy(v1,u1,8);memcpy(v1+1,u1+step,8);memcpy(v1+2,u1+2*step,8);
                if(j+1<nb){memcpy(v0+3,u0+3*step,8);memcpy(v1+3,u1+3*step,8);}
                else      {memcpy(v0+3,u0+3*step,step);memcpy(v1+3,u1+3*step,step);}
                if(j+4<nb){__builtin_prefetch(u0+4*size,0,0);__builtin_prefetch(u1+4*size,0,0);}
                int32x4_t l0[B],h0[B],l1[B],h1[B];
                #pragma GCC unroll 4
                for(int t=0;t<B;t++)l0[t]=h0[t]=l1[t]=h1[t]=vdupq_n_s32(0);
                #pragma GCC unroll 4
                for(int i=0;i<4;i++){
                    int8x16_t w0=pair_kernel::expand<K>(v0[i],pairs);
                    int8x16_t w1=pair_kernel::expand<K>(v1[i],pairs);
                    #pragma GCC unroll 4
                    for(int t=0;t<B;t++){
                        int8x16_t xv=vld1q_s8(xx[t]+64*j+16*i);
                        if(i&1){h0[t]=vdotq_s32(h0[t],w0,xv);h1[t]=vdotq_s32(h1[t],w1,xv);}
                        else   {l0[t]=vdotq_s32(l0[t],w0,xv);l1[t]=vdotq_s32(l1[t],w1,xv);}
                    }
                }
                if constexpr (B >= 3) {
                    int32x4_t r0_0=vaddq_s32(l0[0],h0[0]), r0_1=vaddq_s32(l0[1],h0[1]), r0_2=vaddq_s32(l0[2],h0[2]);
                    int32x4_t r0_3=(B==4)?vaddq_s32(l0[3],h0[3]):vdupq_n_s32(0);
                    int32x4_t r1_0=vaddq_s32(l1[0],h1[0]), r1_1=vaddq_s32(l1[1],h1[1]), r1_2=vaddq_s32(l1[2],h1[2]);
                    int32x4_t r1_3=(B==4)?vaddq_s32(l1[3],h1[3]):vdupq_n_s32(0);
                    float t0[4], t1[4];
                    vst1q_f32(t0, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(r0_0,r0_1), vpaddq_s32(r0_2,r0_3))));
                    vst1q_f32(t1, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(r1_0,r1_1), vpaddq_s32(r1_2,r1_3))));
                    #pragma GCC unroll 4
                    for(int t=0;t<B;t++){float st=ss[t][j]; s0[t]+=t0[t]*st; s1[t]+=t1[t]*st;}
                } else {
                    #pragma GCC unroll 2
                    for(int t=0;t<B;t++){
                        float st=ss[t][j];
                        s0[t]+=float(vaddvq_s32(vaddq_s32(l0[t],h0[t])))*st;
                        s1[t]+=float(vaddvq_s32(vaddq_s32(l1[t],h1[t])))*st;
                    }
                }
            }
            __fp16 f0,f1;memcpy(&f0,sc+r,2);memcpy(&f1,sc+r+1,2);
            const float sf0=float(f0), sf1=float(f1);
            for(int t=0;t<B;t++){
                float z0=s0[t]*sf0*gain[t], z1=s1[t]*sf1*gain[t];
                if(add){yy[t][r]+=z0;yy[t][r+1]+=z1;}
                else   {yy[t][r] =z0;yy[t][r+1] =z1;}
            }
        }
    } else {
        // B=5..8: 2-row wide kernel (2*B accumulators = 10..16 NEON regs, zero spill, halves x loads!)
        for(; r+1<hi; r+=2){
            auto* u0=(const uint8_t*)ptr+size_t(r)*rbytes;
            auto* u1=u0+rbytes;
            float s0[B]={}, s1[B]={};
            for(int j=0;j<nb;j++,u0+=size,u1+=size){
                uint64_t v0[4]={}, v1[4]={};
                memcpy(v0,u0,8);memcpy(v0+1,u0+step,8);memcpy(v0+2,u0+2*step,8);
                memcpy(v1,u1,8);memcpy(v1+1,u1+step,8);memcpy(v1+2,u1+2*step,8);
                if(j+1<nb){memcpy(v0+3,u0+3*step,8);memcpy(v1+3,u1+3*step,8);}
                else      {memcpy(v0+3,u0+3*step,step);memcpy(v1+3,u1+3*step,step);}
                if(j+4<nb){__builtin_prefetch(u0+4*size,0,0);__builtin_prefetch(u1+4*size,0,0);}
                int32x4_t a0[B], a1[B];
                #pragma GCC unroll 8
                for(int t=0;t<B;t++) a0[t]=a1[t]=vdupq_n_s32(0);
                #pragma GCC unroll 4
                for(int i=0;i<4;i++){
                    int8x16_t w0=pair_kernel::expand<K>(v0[i],pairs);
                    int8x16_t w1=pair_kernel::expand<K>(v1[i],pairs);
                    #pragma GCC unroll 8
                    for(int t=0;t<B;t++){
                        int8x16_t xv=vld1q_s8(xx[t]+64*j+16*i);
                        a0[t]=vdotq_s32(a0[t],w0,xv);
                        a1[t]=vdotq_s32(a1[t],w1,xv);
                    }
                }
                #pragma GCC unroll 2
                for(int g=0;g<B;g+=4){
                    int32x4_t r0_0=a0[g], r0_1=(g+1<B)?a0[g+1]:vdupq_n_s32(0), r0_2=(g+2<B)?a0[g+2]:vdupq_n_s32(0), r0_3=(g+3<B)?a0[g+3]:vdupq_n_s32(0);
                    int32x4_t r1_0=a1[g], r1_1=(g+1<B)?a1[g+1]:vdupq_n_s32(0), r1_2=(g+2<B)?a1[g+2]:vdupq_n_s32(0), r1_3=(g+3<B)?a1[g+3]:vdupq_n_s32(0);
                    float t0[4], t1[4];
                    vst1q_f32(t0, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(r0_0,r0_1), vpaddq_s32(r0_2,r0_3))));
                    vst1q_f32(t1, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(r1_0,r1_1), vpaddq_s32(r1_2,r1_3))));
                    for(int k=0;k<4 && g+k<B;k++){
                        float st=ss[g+k][j];
                        s0[g+k]+=t0[k]*st;
                        s1[g+k]+=t1[k]*st;
                    }
                }
            }
            __fp16 f0,f1;memcpy(&f0,sc+r,2);memcpy(&f1,sc+r+1,2);
            const float sf0=float(f0), sf1=float(f1);
            for(int t=0;t<B;t++){
                float z0=s0[t]*sf0*gain[t], z1=s1[t]*sf1*gain[t];
                if(add){yy[t][r]+=z0;yy[t][r+1]+=z1;}
                else   {yy[t][r] =z0;yy[t][r+1] =z1;}
            }
        }
    }
    for(;r<hi;r++){
        auto* u=(const uint8_t*)ptr+size_t(r)*rbytes;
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
