#pragma once
#include <arm_neon.h>
#include <cstddef>
#include <cstring>

namespace lamq::commit {
struct Pending {
    const float* key=nullptr;
    const float* delta=nullptr;
    const float* decay=nullptr;
    int heads=0,keep=0;
};
// The first input in a speculative batch is the previous committed token.
// Save that exact state in place. Later speculative positions live in an
// L1 tile. A per-position rank-one update suffices to recover any prefix.
template<int L=4, int D=128>
inline void project(float* state,const float* q,int qs,const float* k,int ks,
                    const float* v,int vs,const float* dec,const float* beta,
                    float* out,int os,float* delta,int ds,int B,const Pending& prev={}){
    constexpr int tile=L*4;
    alignas(64) float tmp[D*tile];
    for (int j=0;j<D;j+=tile) {
        float32x4_t mem[L];
        for(int z=0;z<L;++z)mem[z]=vdupq_n_f32(0);
        for(int i=0;i<D;++i){
            const auto* s=state+i*D+j;
            auto* a=tmp+i*tile;
            auto key=vdupq_n_f32(k[i]);
            #pragma GCC unroll 8
            for(int z=0;z<L;++z){
                auto x=vld1q_f32(s+4*z);
                for(int t=1;t<prev.keep;++t) {
                    x=vfmaq_n_f32(vmulq_n_f32(x,prev.decay[t*prev.heads]),
                                  vld1q_f32(prev.delta+t*ds+j+4*z),prev.key[t*ks+i]);
                }
                x=vmulq_n_f32(x,dec[0]);
                vst1q_f32(a+4*z,x);
                mem[z]=vfmaq_f32(mem[z],x,key);
            }
        }
        for(int t=0;t<B;++t){
            float32x4_t d[L],sum[L];
            for(int z=0;z<L;++z){
                d[z]=vmulq_n_f32(vsubq_f32(vld1q_f32(v+t*vs+j+4*z),mem[z]),beta[t]);
                sum[z]=mem[z]=vdupq_n_f32(0);
                if(t>0)vst1q_f32(delta+t*ds+j+4*z,d[z]);
            }
            auto step=[&]<bool First,bool More>(){
                for(int i=0;i<D;++i) {
                    auto key=vdupq_n_f32(k[t*ks+i]);
                    auto query=vdupq_n_f32(q[t*qs+i]);
                    auto* p=tmp+i*tile;
                    #pragma GCC unroll 8
                    for(int z=0;z<L;++z) {
                        auto a=vfmaq_f32(vld1q_f32(p+z*4),key,d[z]);
                        if constexpr(First) vst1q_f32(state+i*D+j+z*4,a);
                        sum[z]=vfmaq_f32(sum[z],a,query);
                        if constexpr(More) {
                            auto x=vmulq_n_f32(a,dec[t+1]);
                            vst1q_f32(p+z*4,x);
                            mem[z]=vfmaq_n_f32(mem[z],x,k[(t+1)*ks+i]);
                        }
                    }
                }
            };
            if(t==0) {
                if(B>1)step.template operator()<true,true>();
                else step.template operator()<true,false>();
            } else if(t+1<B)step.template operator()<false,true>();
            else step.template operator()<false,false>();
            for(int z=0;z<L;++z)vst1q_f32(out+t*os+j+4*z,sum[z]);
        }
    }
}
template<int D=128>
inline void replay(float* state,const float* k,int ks,const float* dec,int ds,
                   const float* delta,int vs,int keep) {
    // Maintain the same FMUL then FMLA rounding boundaries as the forward pass.
    if(keep<=1)return;
    for(int i=0;i<D;++i){
        for(int j=0;j<D;j+=32){
            float32x4_t s[8];
            for(int z=0;z<8;z++)s[z]=vld1q_f32(state+i*D+j+z*4);
            for(int t=1;t<keep;++t){
                auto f=vdupq_n_f32(dec[t*ds]);
                auto a=vdupq_n_f32(k[t*ks+i]);
                #pragma GCC unroll 8
                for(int z=0;z<8;++z){
                    s[z]=vfmaq_f32(vmulq_f32(s[z],f),a,vld1q_f32(delta+t*vs+j+z*4));
                }
            }
            for(int z=0;z<8;++z)vst1q_f32(state+i*D+j+z*4,s[z]);
        }
    }
}
}
