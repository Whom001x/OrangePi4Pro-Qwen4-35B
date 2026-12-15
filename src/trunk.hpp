#pragma once
#include "lanes.hpp"
#include "sdot_dense.hpp"
#include <cstring>
namespace lamq::trunk {
// Run the first two million weights of Z concurrently with QKV and the
// other Z panels. Both CPU operations share one dispatch and one barrier.
inline bool project(HeteroThreadPool& pool,const LayerWeights& l,
                    const float* x,int B,float* qkv,float* z,bool defer=false){
    if(!lanes.trunk_active() || B<1 || B>8 || l.is_full_attn)return false;
    const auto &a=l.in_proj_qkv,&b=l.in_proj_z;
    if(a.n!=2048 || b.n!=2048 || a.m!=8192 || b.m!=4096 ||
       !a.s_in || !b.s_in || !b.panel || b.fmt!=QuantFmt::LM6 ||
       !a.panel || (a.fmt!=QuantFmt::LM6 && a.fmt!=QuantFmt::LM8))return false;
    alignas(64) int8_t q[2][8*2048];
    alignas(64) float s[2][8*32],tmp[2048];
    auto prepare=[&](const PackedLinear& p,int slot){
        for(int t=0;t<B;t++){
            rht_in_f32(x+2048*t,p.s_in,tmp,2048);
            quantize_x_q8_blk64(tmp,q[slot]+2048*t,s[slot]+32*t,2048);
        }
    };
    prepare(b,0);
    if(!lanes.start_slice(l.layer_idx,q[0],s[0],B))return false;
    const int k=std::memcmp(a.s_in,b.s_in,2048)!=0;
    if(k)prepare(a,k);
    auto run=[&](const PackedLinear& p,int slot,float* out,int lo,int hi){
        if(lo>=hi)return;
        panel_sdot(p.panel,p.scales_f16,p.lut_u8,p.lut_i8_scale,q[slot],s[slot],
                   out,p.m,nullptr,B,lo,hi,2048,p.fmt==QuantFmt::LM8?8:6,false);
    };
    constexpr int slice=1024;
    pool.parallel_for((a.m+b.m-slice)/4,14,[&](int low,int high){
        int lo=low*4,hi=high*4;
        if(lo<a.m)run(a,k,qkv,lo,std::min(hi,a.m));
        if(hi>a.m)run(b,0,z,slice+std::max(0,lo-a.m),slice+hi-a.m);
    });
    if(!defer && !lanes.finish_slice(l.layer_idx,b,z,B)){
        pool.parallel_for(slice/4,8,[&](int low,int high){run(b,0,z,low*4,high*4);});
    }
    return true;
}
}
