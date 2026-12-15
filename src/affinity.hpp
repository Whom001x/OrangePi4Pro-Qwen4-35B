#pragma once
#include "flow.hpp"
#include "rankpack.hpp"
#include <atomic>
#include <array>
#include <exception>
#include <algorithm>
#include <cstdint>
#include <utility>
#include <chrono>

namespace lamq::affinity {
// One worker team for a whole MoE wave. A completed DMA is eligible for GU
// immediately. The last GU tile prepares the activation and releases DN.
// Only the master touches DirectColdStore or its LRU. Results remain indexed
// by token and router rank so additions are independent of completion order.
struct Work {
    ColdExpertView cv{};
    rankpack::Ticket panel;
    const QuantLutI8* gu{};
    const QuantLutI8* dn{};
    int offset=0, count=0;
    alignas(64) std::atomic<int> gu_done{0};
};

// Two queues per stage. Each published pointer is acquired separately. Jobs
// may finish in either order; activation starts after the last GU tile.
template<int Rows>
struct alignas(64) Queue {
    std::atomic<int> cursor{0};
    alignas(64) std::atomic<int> count{0};
    std::atomic<Work*> jobs[256];
    void reset(int total){
        cursor.store(0,std::memory_order_relaxed);
        count.store(0,std::memory_order_relaxed);
        for(int i=0;i<total;++i)jobs[i].store(nullptr,std::memory_order_relaxed);
    }
    void push(Work* w){
        const int pos=count.fetch_add(1,std::memory_order_relaxed);
        jobs[pos].store(w,std::memory_order_release);
    }
    Work* take(int wide,int narrow,int& a,int& b){
        int n=cursor.load(std::memory_order_relaxed);
        const int limit=count.load(std::memory_order_relaxed);
        while(n<limit*Rows) {
            int idx=n/Rows;
            Work* w=jobs[idx].load(std::memory_order_acquire);
            if(!w)return nullptr;
            a=n%Rows;
            b=std::min(Rows,a+(limit*Rows-n>Rows*3/4?wide:narrow));
            if(cursor.compare_exchange_weak(n,idx*Rows+b,std::memory_order_relaxed))return w;
        }
        return nullptr;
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
    Queue<1024> gu[2];
    Queue<2048> dn[2];
};

using Stats=flow::Stats;

template<class Routes, class Tables>
void execute(HeteroThreadPool& pool,DirectColdStore* store, int pending,
        const ColdExpertView* initial, int resident, const Routes& routes, const Tables& tables,
        const int8_t* x, const float* scale, float* weighted,int k,Stats* stats,int layer) {
    using clock=std::chrono::steady_clock;
    int total=resident+pending;
    if(!total)return;
    if(total>Scratch::capacity)throw std::runtime_error("invalid expert wave");
    // Owned by the dispatching thread. The worker closures capture this pointer,
    // never a reference to another worker's TLS.
    static thread_local std::unique_ptr<Scratch> local;
    if (!local) local.reset(new Scratch);
    Scratch* s=local.get();
    auto& memo=rankpack::memo;
    memo.begin(layer);
    for(int c=0;c<2;c++){s->gu[c].reset(total);s->dn[c].reset(total);}
    alignas(64) std::atomic<bool> abort{false};
    std::exception_ptr failure;
    int filled=0, next_slot=0;

    auto submit=[&](const ColdExpertView& v) {
        const auto& r=routes[v.expert_id];
        Work& w=s->work[filled];
        if(r.count<=0 || next_slot+r.count>Scratch::capacity)throw std::runtime_error("invalid routing table");
        w.cv=v;w.gu=tables[int(v.gu_fmt)];w.dn=tables[int(v.dn_fmt)];
        if(!w.gu||!w.dn||!v.dn_sin_bits)throw std::runtime_error("invalid expert format");
        w.gu_done.store(0,std::memory_order_relaxed);
        w.offset=next_slot;w.count=r.count;
        const bool ok=(v.gu_fmt==QuantFmt::RTR2 && w.gu->pair_rtr2.size()==16384)
                   || (v.gu_fmt==QuantFmt::RTR3 && w.gu->pair_rtr3.size()==32768);
        w.panel=ok ? memo.find(layer,v.expert_id) : rankpack::Ticket{};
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
        ++filled;
        s->gu[v.gu_fmt==QuantFmt::RTR3 && !w.panel.data].push(&w);
    };
    for(int i=0;i<resident;++i)submit(initial[i]);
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
        s->dn[w.cv.dn_fmt==QuantFmt::RTR3].push(&w);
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
            while(filled<total&&store->try_pop_next(cv))submit(cv);
        }catch(...){failure=std::current_exception();abort.store(true,std::memory_order_release);}
    };
    pool.parallel_team([&](int id, bool big){
        for(;;) {
            if(abort.load(std::memory_order_acquire))return;
            if(id==0 && filled<total) { poll(false); if (failure) return; }
            int a,b;
            auto take_gu=[&](int c){return s->gu[c].take(big?80:24,big?32:8,a,b);};
            auto take_dn=[&](int c){return s->dn[c].take(big?192:64,big?64:16,a,b);};
            // The 64 KiB three-bit pair table benefits the large cores.
            // Keep two-bit streams on A55 when possible, steal from the
            // other queue as soon as neither stage has compatible work.
            Work* input=take_gu(big);
            Work* output=nullptr;
            if(!input)output=take_dn(big);
            if(!input && !output)input=take_gu(!big);
            if(input){
                Work& w=*input;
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
            Work* w=output ? output : take_dn(!big);
            if(w) {
                const auto& v=w->cv; const auto* z=w->dn;int o=w->offset;
                gemm_rtr_sdot_rows_batch(v.dn_codes,v.dn_scales,z->table.data(),z->pair_rtr2.data(),z->scale,
                    s->dx+o,s->ds+o,s->dy+o,s->mult+o,w->count,a,b,512,v.dn_fmt,false,z->pair_rtr3.data());
                continue;
            }
            if (s->dn[0].cursor.load(std::memory_order_relaxed)
              + s->dn[1].cursor.load(std::memory_order_relaxed)>=total*2048)return;
            if (id==0 && filled<total)poll(true);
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
