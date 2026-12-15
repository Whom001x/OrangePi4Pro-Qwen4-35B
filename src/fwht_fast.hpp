#pragma once
#ifdef __aarch64__
#include <arm_neon.h>
#include <cmath>
// GCC otherwise reassociates independent butterflies with -ffast-math.
// Keep the original rounding boundaries even when stages are fused.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("no-associative-math","fp-contract=off")
#endif
namespace lamq::fwht {
using V = float32x4_t;
inline void butterfly(V& a,V& b) {
    const auto lo = vaddq_f32(a,b);
    b=vsubq_f32(a,b);
    a=lo;
}
inline void four(V& a,V& b,V& c,V& d) {
    butterfly(a,b); butterfly(c,d);
    butterfly(a,c); butterfly(b,d);
}
inline void block16(V& a,V& b,V& c,V& d) {
    four(a,b,c,d);
    V u=vtrn1q_f32(a,b), v=vtrn2q_f32(a,b);
    V w=vtrn1q_f32(c,d), z=vtrn2q_f32(c,d);
    a=vcombine_f32(vget_low_f32(u),vget_low_f32(w));
    b=vcombine_f32(vget_low_f32(v),vget_low_f32(z));
    c=vcombine_f32(vget_high_f32(u),vget_high_f32(w));
    d=vcombine_f32(vget_high_f32(v),vget_high_f32(z));
    four(a,b,c,d);
}
template<int N,bool Last>
inline void stage(float* data,int width,int n,float inv) {
    for (int at=0;at<n;at+=width*N) {
        for (int j=0;j<width;j+=4) {
            float* p=data+at+j;
            V v[N];
            #pragma GCC unroll 16
            for(int k=0;k<N;++k)v[k]=vld1q_f32(p+k*width);
            #pragma GCC unroll 4
            for(int s=1;s<N;s*=2) {
                #pragma GCC unroll 16
                for(int k=0;k<N;++k) if((k&s)==0)butterfly(v[k],v[k+s]);
            }
            #pragma GCC unroll 16
            for(int k=0;k<N;++k){
                V z=v[k];
                if constexpr(Last)z=vmulq_n_f32(z,inv);
                vst1q_f32(p+k*width,z);
            }
        }
    }
}
// The first four Sylvester stages stay in registers. Larger strides
// combine groups of vectors. Each sum and difference has the same
// operands and order as the original one-stage-at-a-time transform.
template<int R>
__attribute__((noinline)) inline void transform(float* data,int n) {
    for(int i=0;i<n;i+=16) {
        auto v=vld4q_f32(data+i);
        block16(v.val[0],v.val[1],v.val[2],v.val[3]);
        vst1q_f32_x4(data+i,v);
    }
    const float inv=1.f/std::sqrt(float(n));
    int width=16;
    for(;width*R<n;width*=R)stage<R,false>(data,width,n,inv);
    switch(n/width) {
        case 2:stage<2,true>(data,width,n,inv);break;
        case 4:stage<4,true>(data,width,n,inv);break;
        case 8:stage<8,true>(data,width,n,inv);break;
        case 16:stage<16,true>(data,width,n,inv);break;
    }
}
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif
