#pragma once
#include "qwen4_engine.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>
#include <string>
#include <array>
#include <cmath>
#include <chrono>
#include <algorithm>

namespace lamq {
struct LaneCounters {
    int router=0, gate=0, fallback=0, trunk=0;
    uint64_t predicted=0, useful=0;
    double wait_router=0,wait_gate=0,wait_trunk=0;
};

class LaneRuntime {
    using Open=void*(*)(const char*,const uint16_t*const*,const uint8_t*const*,const uint8_t*const*,int*);
    using Run=int(*)(void*,int,int,int,const void*,const float*,float*);
    using Destroy=void(*)(void*);
    void* lib=nullptr;
    void* context=nullptr;
    Run run{};
    Destroy destroy{};
    int status=0;
    bool audit=false;
    int audit_left=40;
    int forecast_layer=-1, forecast_count=0;
    int gate_layer=-1;
    bool use_trunk=false;
    int gate_width=6, native_width=6;
    alignas(64) float gate_raw[16*1024];
    alignas(64) int8_t activation[16*2048];
    alignas(64) float scales[16*32];
    using clk=std::chrono::steady_clock;
public:
    LaneCounters calls;
    using Map=float*(*)(void*,int);
    using Ready=int(*)(void*,int);
    Map mapped=nullptr;
    Ready ready_fn=nullptr;
    bool tri=false;
    int hot_ids[40]{};
    int mtp_runs=0,hot_runs=0,hot_back=0,mtp_back=0,full_rows=0,advances=0;
    template<class Layers> void bind_tri(const Layers& layers,const uint16_t* hidden,const uint16_t* embedding){
        if(!lib || !context || status!=3)return;
        using Bind=int(*)(void*,const uint16_t*,const uint16_t*,int*);
        auto bind=(Bind)dlsym(lib,"tri_bind");
        mapped=(Map)dlsym(lib,"tri_map");
        ready_fn=(Ready)dlsym(lib,"tri_ready");
        if(!bind || !mapped || bind(context,hidden,embedding,hot_ids))return;
        for(int i=0;i<40;++i){
            const auto& l=layers[i];int e=hot_ids[i];
            if(e<0||e>=256||l.gu_hot_slot[e]<0)return;
            int id=l.gu_fmt_ids[e];
            const auto& slab=l.gu_slabs.at(id);
            auto data=slab.codes+size_t(l.gu_hot_slot[e])*slab.codes_stride_u32;
            if(run(context,9,i,id+1,data,nullptr,nullptr))return;
        }
        tri=true;fprintf(stderr,"[tri] validated all hot layers and MTP BF16 source\n");
    }
    bool mtp_start(const float* h){return tri && status==3 && !run(context,10,0,4,h,nullptr,nullptr);}
    bool mtp_wait(float* dst){if(!run(context,11,0,4,nullptr,nullptr,dst)){++mtp_runs;return true;}++mtp_back;return false;}
    bool predict(const float* h,const float* e,float* dst){
        if(!tri||status!=3)return false;
        if(run(context,8,0,1,h,e,dst)){++mtp_back;return false;}
        ++mtp_runs;return true;
    }
    bool post_hot(int i,int B,const int8_t* x,const float* sc){
        return tri && status==3 && B>0 && B<=4 && !run(context,6,i,B,x,sc,nullptr);
    }
    bool hot_ready() const {return tri && ready_fn && ready_fn(context,1)!=0;}
    bool get_hot(int i,int B,float* y){
        if(run(context,7,i,B,nullptr,nullptr,y)){++hot_back;return false;}
        ++hot_runs;return true;
    }
    float* input_view(){return tri && (status&1)?mapped(context,0):nullptr;}
    float* output_view(int i){
        if(!tri || forecast_layer!=i)return nullptr;
        int n=forecast_count;
        forecast_layer=-1;
        const auto t=clk::now();float* v=mapped(context,n);
        calls.wait_router+=std::chrono::duration<double,std::milli>(clk::now()-t).count();
        if(!v){status&=~1;++calls.fallback;return nullptr;}
        full_rows+=n;++calls.router;return v;
    }
    bool trunk_active() const {return use_trunk && (status&2);}
    bool start_slice(int layer,const int8_t* q,const float* sc,int B) {
        if(!trunk_active() || gate_layer>=0 || B<1 || B>8)return false;
        if(run(context,4,layer,B,q,sc,nullptr)){
            use_trunk=false; ++calls.fallback;return false;
        }
        gate_layer=40+layer;
        return true;
    }
    bool finish_slice(int layer,const PackedLinear& z,float* out,int B){
        if(gate_layer!=40+layer)return false;
        gate_layer=-1;
        auto st=clk::now();
        int err=run(context,5,layer,B,nullptr,nullptr,gate_raw);
        calls.wait_trunk+=std::chrono::duration<double,std::milli>(clk::now()-st).count();
        if(err){if(err<0)use_trunk=false;++calls.fallback;return false;}
        for(int t=0;t<B;t++){
            const float* src=gate_raw+t*1024;
            float* dst=out+t*z.m;
            for(int j=0;j<1024;j++){
                __fp16 scale;std::memcpy(&scale,z.scales_f16+j,2);
                dst[j]=src[j]*float(scale)*z.lut_i8_scale;
            }
        }
        ++calls.trunk;return true;
    }
    // Bound speculative reads independently for each layer and routing mode.
    struct Window {
        int limit=0, used=0, sent=0;
        int budget(bool pruned,int batch) {
            if(!limit)limit=pruned?2:3;
            return std::min(limit,batch==1?2:batch==2?3:5);
        }
        void observe(int n,int hits,bool pruned) {
            sent+=n;used+=hits;
            if(sent<12)return;
            if(used*5>=sent*4)limit=std::min(pruned?4:5,limit+1);
            if(used*5<sent*3)limit=std::max(1,limit-1);
            sent=used=0;
        }
    } windows[2][40];
    int mask() const {return status;}
    // Release networks and the queue while the vendor runtime is alive.
    // Some OpenCL drivers install exit handlers on their first submission.
    void shutdown() noexcept {
        tri=false;mapped=nullptr;ready_fn=nullptr;
        if(context){destroy(context);context=nullptr;}
        if(lib){dlclose(lib);lib=nullptr;}
        run=nullptr; destroy=nullptr; status=0;use_trunk=false;
        forecast_layer=gate_layer=-1;forecast_count=0;
    }
    ~LaneRuntime(){shutdown();}
    template<class Layers> void init(const Layers& layers){
        const char* path=std::getenv("LAMQ_PLAN");
        if(!path || !*path || lib || layers.size()!=40)return;
        std::string loc(path);
        lib=dlopen((loc+"/lanes.so").c_str(),RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        if(!lib){fprintf(stderr,"[plan] %s\n",dlerror());return;}
        Open op=(Open)dlsym(lib,"plan_open");run=(Run)dlsym(lib,"plan_dispatch");destroy=(Destroy)dlsym(lib,"plan_close");
        if(!op||!run||!destroy)return;
        int flags=std::getenv("LAMQ_PLAN_MASK")?(std::atoi(std::getenv("LAMQ_PLAN_MASK"))&3):3;
        audit=std::getenv("LAMQ_PLAN_AUDIT")!=nullptr;
        const uint16_t* router[40];const uint8_t* g[40];const uint8_t* u[40];
        for(int i=0;i<40;i++) {
            const auto& l=layers[i];
            router[i]=l.router_bf16;g[i]=l.shared_gate.cached_lm8;u[i]=l.shared_up.cached_lm8;
            if(!router[i])flags&=~1;
            if(!g[i]||!u[i]||l.shared_gate.m!=512||l.shared_up.m!=512||
               l.shared_gate.n!=2048||l.shared_up.n!=2048||!l.shared_gate.s_in||!l.shared_up.s_in||
               std::memcmp(l.shared_gate.s_in,l.shared_up.s_in,2048))flags&=~2;
        }
        if(!flags)return;
        fflush(stdout);int saved=dup(STDOUT_FILENO);if(saved<0)return;
        if(dup2(STDERR_FILENO,STDOUT_FILENO)<0){::close(saved);return;}
        const char* w=std::getenv("LAMQ_WIDE");
        bool wide=w && std::atoi(w) && dlsym(lib,"plan_wide") && !access((loc+"/wide/manifest").c_str(),R_OK);
        gate_width=native_width=wide ? 8 : 6;
        bool compact=std::getenv("LAMQ_TRI") && dlsym(lib,"tri_bind");
        if(compact)gate_width=native_width=8;
        context=op((loc+(compact?"/i8":wide?"/wide":"/sharednets")).c_str(),router,g,u,&flags);
        if(context && (flags&2)){
            using Limit=int(*)(void*);
            auto limit=(Limit)dlsym(lib,"plan_gate_limit");
            if(limit)gate_width=std::min(16,limit(context));
        }
        if(context && (flags&2) && std::getenv("LAMQ_TRUNK") && std::atoi(std::getenv("LAMQ_TRUNK"))){
            using Trunk=int(*)(void*,const char*,const uint8_t*const*,const uint8_t*);
            auto load=(Trunk)dlsym(lib,"plan_trunk");
            const uint8_t* z[40]{};
            for(int i=0;i<40;++i){
                if(layers[i].is_full_attn)continue;
                const auto& p=layers[i].in_proj_z;
                if(p.n==2048 && p.m==4096 && p.fmt==QuantFmt::LM6 && p.panel)z[i]=p.codes;
            }
            if(load)use_trunk=load(context,loc.c_str(),z,layers[0].in_proj_z.lut_u8)>0;
        }
        fflush(stdout);if(dup2(saved,STDOUT_FILENO)<0)std::abort();::close(saved);
        status=context?flags:0;
        fprintf(stderr,"[plan] activated mask=%d\n",status);
    }
    bool start_router(int i,const float* in,int B){
        if(!(status&1)||i<2||i>=40||B<1||B>(tri?16:6)||forecast_layer>=0)return false;
        if(run(context,0,i,B,in,nullptr,nullptr)){status&=~1;++calls.fallback;return false;}
        forecast_layer=i;forecast_count=B;return true;
    }
    bool finish_router(int i,float* out){
        if(i!=forecast_layer || i<0)return false;
        auto t=clk::now();forecast_layer=-1;
        int err=run(context,1,i,forecast_count,nullptr,nullptr,out);
        calls.wait_router+=std::chrono::duration<double,std::milli>(clk::now()-t).count();
        if(err){status&=~1;++calls.fallback;return false;}
        ++calls.router;return true;
    }
    bool start_gate(const LayerWeights& l,const float* x,int B){
        if(!(status&2)||B<1||B>gate_width||gate_layer!=-1||l.layer_idx<0||l.layer_idx>=40)return false;
        alignas(64) float tmp[2048];
        for(int t=0;t<B;t++){
            rht_in_f32(x+t*2048,l.shared_gate.s_in,tmp,2048);
            quantize_x_q8_blk64(tmp,activation+2048*t,scales+t*32,2048);
        }
        if(run(context,2,l.layer_idx,B,activation,scales,nullptr)){status&=~2;++calls.fallback;return false;}
        gate_layer=l.layer_idx;return true;
    }
    bool finish_gate(const LayerWeights& l,float* g,float* u,int B){
        if(gate_layer<0||l.layer_idx!=gate_layer)return false;
        gate_layer=-1;auto t=clk::now();
        int err=run(context,3,l.layer_idx,B,nullptr,nullptr,gate_raw);
        calls.wait_gate+=std::chrono::duration<double,std::milli>(clk::now()-t).count();
        if(err){if(err<0)status&=~2;++calls.fallback;return false;}
        for(int tok=0;tok<B;tok++)for(int side=0;side<2;side++){
            auto& w=side?l.shared_up:l.shared_gate;
            float* to=(side?u:g)+tok*512;
            const float* from=gate_raw+tok*1024+side*512;
            for(int j=0;j<512;j++){
                __fp16 sc;memcpy(&sc,w.scales_f16+j,2);
                to[j]=from[j]*float(sc)*w.lut_i8_scale;
            }
        }
        calls.gate+=(B+native_width-1)/native_width;return true;
    }
    bool auditing() const {return audit && audit_left>0;}
    bool inspect(int i,const float* g,const float* u,const float* a,const float* b,int B){
        --audit_left; double err=0,mag=0;
        for(int j=0;j<512*B;++j) {
            double dx=g[j]-a[j],dy=u[j]-b[j];
            err+=dx*dx+dy*dy;mag+=double(a[j])*a[j]+double(b[j])*b[j];
        }
        double rel=std::sqrt(err/std::max(mag,1.e-30));
        fprintf(stderr,"[shared-audit] layer=%d B=%d relative=%.7f\n",i,B,rel);
        if(!(rel<0.002)){status&=~2;++calls.fallback;return false;}
        return true;
    }
};
inline LaneRuntime lanes;
}
