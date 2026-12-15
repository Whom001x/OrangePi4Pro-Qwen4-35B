#pragma once
#include "qwen4_engine.hpp"
#include "sdot_dense.hpp"
#include <cstring>
namespace lamq::flow {
// Two outputs read one transformed input. Do not reuse rotations on the
// basis of shape: packed tensors also have randomized input-side signs.
inline bool twin(HeteroThreadPool& pool, const PackedLinear& a, const PackedLinear& b,
                 const float* x, int B, float* y, float* z){
    if(a.n!=2048 || b.n!=2048 || !a.s_in || !b.s_in || B>16 ||
       std::memcmp(a.s_in,b.s_in,2048)!=0)return false;
    bool six=a.panel && b.panel && a.fmt==QuantFmt::LM6 && b.fmt==QuantFmt::LM6;
    if(!six && (!a.cached_lm8 || !b.cached_lm8))return false;
    if((a.m|b.m)&3)return false;
    alignas(64) int8_t q[16*2048];
    alignas(64) float sc[16*32], tmp[2048];
    for(int t=0;t<B;t++){
        rht_in_f32(x+2048*t,a.s_in,tmp,2048);
        quantize_x_q8_blk64(tmp,q+2048*t,sc+32*t,2048);
    }
    auto project=[&](const PackedLinear& p,float* out,int lo,int hi){
        if(lo>=hi)return;
        if(six)panel_sdot(p.panel,p.scales_f16,p.lut_u8,p.lut_i8_scale,q,sc,out,p.m,nullptr,
                          B,lo,hi,2048,6,false);
        else dense_sdot(p.cached_lm8,p.scales_f16,nullptr,p.lut_i8_scale,q,sc,out,p.m,nullptr,
                        B,lo,hi,2048,false);
    };
    pool.parallel_for((a.m+b.m)/4,six?14:8,[&](int lo,int hi){
        int l=lo*4,h=hi*4;
        if(l<a.m)project(a,y,l,std::min(a.m,h));
        if(h>a.m)project(b,z,std::max(0,l-a.m),h-a.m);
    });
    return true;
}
}
