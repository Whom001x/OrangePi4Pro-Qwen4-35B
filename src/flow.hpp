#pragma once
#include "direct_io.hpp"
#include "rankpack.hpp"
#include "lanes.hpp"
#include <atomic>
#include <array>
#include <exception>
#include <algorithm>
#include <cstdint>
#include <utility>
#include <chrono>
#include <arm_neon.h>

namespace lamq::flow {
// One worker team for a whole MoE wave. A completed DMA is eligible for GU
// immediately. The last GU tile prepares the activation and releases DN.
// The NPU hot expert runs off-queue so no CPU core blocks waiting for NPU
// while any CPU GU or DN tile is available.
struct Work {
    ColdExpertView cv{};
    bool on_npu=false;
    rankpack::Ticket panel;
    const QuantLutI8* gu{};
    const QuantLutI8* dn{};
    int offset=0, count=0;
    alignas(64) std::atomic<int> gu_done{0};
};

struct alignas(64) Cursor {
    std::atomic<int> next{0};
    template<int rows> bool claim(int limit, int span, int& i,int& a,int& b) {
        int n=next.load(std::memory_order_relaxed);
        while(n<limit*rows) {
            i=n/rows; a=n%rows; b=std::min(rows,a+span);
            if(next.compare_exchange_weak(n,i*rows+b,std::memory_order_relaxed))return true;
        }
        return false;
    }
};

struct Scratch {
    static constexpr int capacity=256;
    alignas(64) float gu_buf[capacity*1024];
    alignas(64) int8_t dn_buf[capacity*512];
    alignas(64) float scales[capacity*8];
    alignas(64) int8_t x_pack[capacity*2048];
    alignas(64) float s_pack[capacity*32];
    const int8_t* gx[capacity];
    const float* gs[capacity];
    float* gy[capacity];
    const int8_t* dx[capacity];
    const float* ds[capacity];
    float* dy[capacity];
    float mult[capacity];
    Work work[capacity];
    Work npu_slot;
    std::atomic<Work*> down[capacity];
};

struct alignas(64) Stats {
    uint64_t waves=0, expert=0, pending=0, late=0;
    double time_ms=0, idle_ms=0;
};

template<class Routes, class Tables>
void execute(HeteroThreadPool& pool,DirectColdStore* store, int pending,
        const ColdExpertView* initial, int resident, const Routes& routes, const Tables& tables,
        const int8_t* x, const float* scale, float* weighted,int k,Stats* stats,int layer,int selected=-1) {
    using clock=std::chrono::steady_clock;
    int total=resident+pending;
    if(!total)return;
    if(total>Scratch::capacity)throw std::runtime_error("invalid expert wave");
    static thread_local std::unique_ptr<Scratch> local;
    if (!local) local.reset(new Scratch);
    Scratch* s=local.get();
    auto& memo=rankpack::memo;
    memo.begin(layer);
    Cursor gu,dn;
    alignas(64) std::atomic<int> published{0};
    alignas(64) std::atomic<int> dn_size{0};
    alignas(64) std::atomic<bool> abort{false};
    alignas(64) std::atomic<bool> npu_claimed{false};
    std::exception_ptr failure;
    int filled=0, next_slot=0;
    bool has_npu=false;
    for(int i=0;i<total;++i)s->down[i].store(nullptr,std::memory_order_relaxed);
    auto fill_work=[&](Work& w,const ColdExpertView& v,bool try_npu){
        const auto& r=routes[v.expert_id];
        if(r.count<=0 || next_slot+r.count>Scratch::capacity)throw std::runtime_error("invalid routing table");
        w.cv=v;w.gu=tables[int(v.gu_fmt)];w.dn=tables[int(v.dn_fmt)];
        if(!w.gu||!w.dn||!v.dn_sin_bits)throw std::runtime_error("invalid expert format");
        w.gu_done.store(0,std::memory_order_relaxed);
        w.offset=next_slot;w.count=r.count;
        w.on_npu=false;
        const bool ok=(v.gu_fmt==QuantFmt::RTR2 && w.gu->pair_rtr2.size()==16384)
                   || (v.gu_fmt==QuantFmt::RTR3 && w.gu->pair_rtr3.size()==32768);
        w.panel=(ok && !try_npu) ? memo.find(layer,v.expert_id) : rankpack::Ticket{};
        for(int j=0;j<r.count;++j) {
            int tok=r.toks[j], slot=next_slot++;
            s->gx[slot]=x+tok*2048; s->gs[slot]=scale+tok*32;
            s->gy[slot]=s->gu_buf+slot*1024;
            if(w.panel.data){
                std::memcpy(s->x_pack+slot*2048,s->gx[slot],2048);
                std::memcpy(s->s_pack+slot*32,s->gs[slot],32*sizeof(float));
            }
            s->dx[slot]=s->dn_buf+slot*512; s->ds[slot]=s->scales+slot*8;
            s->dy[slot]=weighted+(tok*k+r.ranks[j])*2048;
            s->mult[slot]=r.rws[j];
        }
        if(try_npu){
            alignas(64) int8_t nx[4*2048];alignas(64) float ns[4*32];
            for(int j=0;j<r.count;++j){
                std::memcpy(nx+2048*j,s->gx[w.offset+j],2048);
                std::memcpy(ns+32*j,s->gs[w.offset+j],32*sizeof(float));
            }
            w.on_npu=lanes.post_hot(layer,r.count,nx,ns);
        }
    };
    auto submit=[&](const ColdExpertView& v) {
        const auto& r=routes[v.expert_id];
        if(!has_npu && selected>=0 && v.expert_id==selected && r.count<=4){
            fill_work(s->npu_slot,v,true);
            if(s->npu_slot.on_npu){has_npu=true;return;}
            // NPU reject fallback: reuse the same prepared offsets in CPU queue.
            Work& dst=s->work[filled];
            dst.cv=s->npu_slot.cv;dst.on_npu=false;dst.panel=s->npu_slot.panel;dst.gu=s->npu_slot.gu;dst.dn=s->npu_slot.dn;dst.offset=s->npu_slot.offset;dst.count=s->npu_slot.count;
            dst.gu_done.store(0,std::memory_order_relaxed);
            published.store(++filled,std::memory_order_release);
            return;
        }
        fill_work(s->work[filled],v,false);
        published.store(++filled,std::memory_order_release);
    };
    for(int i=0;i<resident;++i)submit(initial[i]);
    const int total_cpu=total-int(has_npu);
    auto activate=[&](Work& w){
        alignas(64) int8_t signs[512];
        alignas(64) float mid[512], tmp[512];
        unpack_signs_bits(w.cv.dn_sin_bits,signs,512);
        for(int a=w.offset;a<w.offset+w.count;++a) {
            const float* z=s->gy[a];
            silu_mul_f32_neon(z,z+512,mid,512);
            rht_in_f32(mid,signs,tmp,512);
            prepare_x_rev_q8_blk64(tmp,s->dn_buf+a*512,s->scales+a*8,512);
        }
        int i=dn_size.fetch_add(1,std::memory_order_relaxed);
        s->down[i].store(&w,std::memory_order_release);
    };
    auto finish_npu=[&](){
        Work& w=s->npu_slot;
        const auto& v=w.cv; const auto* z=w.gu; int o=w.offset;
        float* y=s->gy[o];
        if(lanes.get_hot(layer,w.count,y)){
            const float zs=z->scale;
            for(int row=0;row<1024;row+=4){
                float32x4_t vs=vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v.gu_scales+row))),zs);
                for(int t=0;t<w.count;++t){
                    float* p=y+t*1024+row;
                    vst1q_f32(p,vmulq_f32(vld1q_f32(p),vs));
                }
            }
        }else{
            gemm_rtr_sdot_rows_batch(v.gu_codes,v.gu_scales,z->table.data(),z->pair_rtr2.data(),z->scale,
                s->gx+o,s->gs+o,s->gy+o,nullptr,w.count,0,1024,2048,v.gu_fmt,false,z->pair_rtr3.data());
        }
        activate(w);
    };
    auto t0=clock::now();
    double idle=0;
    int late=0;
    auto poll=[&](bool wait){
        try {
            ColdExpertView cv;
            if(wait) {
                auto t=clock::now();cv=store->wait_next();
                idle+=std::chrono::duration<double,std::milli>(clock::now()-t).count();
                ++late;submit(cv);
            }
            while(filled<total_cpu&&store->try_pop_next(cv))submit(cv);
        }catch(...){failure=std::current_exception();abort.store(true,std::memory_order_release);}
    };
    pool.parallel_team([&](int id, bool big){
        for(;;) {
            if(abort.load(std::memory_order_acquire))return;
            if(id==0 && filled<total_cpu) { poll(false); if (failure) return; }
            // Non-blocking harvest of completed NPU hot expert (zero CPU stall!)
            if(has_npu && !npu_claimed.load(std::memory_order_relaxed) && lanes.hot_ready()){
                if(!npu_claimed.exchange(true,std::memory_order_acq_rel)){
                    finish_npu();
                    continue;
                }
            }
            int i,a,b;
            int n=published.load(std::memory_order_acquire);
            int left=n*1024-gu.next.load(std::memory_order_relaxed);
            if (left>0 && gu.claim<1024>(n, left>720?(big?80:24):(big?24:8),i,a,b)){
                Work& w=s->work[i];
                const auto& v=w.cv; const auto* z=w.gu;int o=w.offset;
                if(w.panel.data){
                    if(w.panel.fresh){
                        if(v.gu_fmt==QuantFmt::RTR2)rankpack::materialize<2>(v.gu_codes,z->pair_rtr2.data(),w.panel.data,a,b);
                        else rankpack::materialize<3>(v.gu_codes,z->pair_rtr3.data(),w.panel.data,a,b);
                    }
                    panel_sdot(w.panel.data,v.gu_scales,nullptr,z->scale,s->x_pack+o*2048,s->s_pack+o*32,
                               s->gy[o],1024,nullptr,w.count,a,b,2048,8,false);
                } else gemm_rtr_sdot_rows_batch(v.gu_codes,v.gu_scales,z->table.data(),z->pair_rtr2.data(),z->scale,
                    s->gx+o,s->gs+o,s->gy+o,nullptr,w.count,a,b,2048,v.gu_fmt,false,z->pair_rtr3.data());
                if(w.gu_done.fetch_add(b-a,std::memory_order_acq_rel)+b-a==1024)activate(w);
                continue;
            }
            int j=dn.next.load(std::memory_order_relaxed)/2048;
            if(j>=total)return;
            auto* w=s->down[j].load(std::memory_order_acquire);
            if(w) {
                if(!dn.claim<2048>(j+1,(j+1<total || n<total_cpu)?(big?192:64):(big?64:16),i,a,b))continue;
                const auto& v=w->cv; const auto* z=w->dn;int o=w->offset;
                gemm_rtr_sdot_rows_batch(v.dn_codes,v.dn_scales,z->table.data(),z->pair_rtr2.data(),z->scale,
                    s->dx+o,s->ds+o,s->dy+o,s->mult+o,w->count,a,b,512,v.dn_fmt,false,z->pair_rtr3.data());
                continue;
            }
            if(has_npu && !npu_claimed.load(std::memory_order_relaxed)){
                if(!npu_claimed.exchange(true,std::memory_order_acq_rel)){
                    finish_npu();
                    continue;
                }
            }
            if (id==0 && filled<total_cpu)poll(true);
            else asm volatile("yield" ::: "memory");
        }
    });
    if(failure){memo=rankpack::Cache{};std::rethrow_exception(failure);}
    if(stats){
        ++stats->waves;stats->expert+=total;stats->pending+=pending;stats->late+=late;
        stats->time_ms+=std::chrono::duration<double,std::milli>(clock::now()-t0).count();
        stats->idle_ms+=idle;
    }
}
}
