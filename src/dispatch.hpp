#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <chrono>

namespace lamq::dispatch {
using Clock=std::chrono::steady_clock;
using Stamp=Clock::time_point;
inline float us(Stamp a,Stamp b){return std::chrono::duration<float,std::micro>(b-a).count();}
inline bool enabled(){
    static const bool on=[](){const char *s=std::getenv("LAMQ_UNIFIED");return s && std::atoi(s)>0;}();
    return on;
}
// Physical storage estimate: two matrices of 1024x2048 and 2048x512,
// plus a 16-bit scale per 64 weights. The sign table and DMA padding
// are intentionally excluded. Reuse counts one MAC per weight per row.
inline int64_t bytes(int g,int d){
    auto bits=[](int f){return f>=0 && f<=3 ? f+1:4;};
    return 262144LL*bits(g)+131072LL*bits(d)+98304LL;
}
inline float intensity(int g,int d,int rows){
    return (3145728.f*rows)/float(bytes(g,d));
}
struct Window {
    float slack=0, miss_wait=0, gate_cost=650, hit=.70f;
    int updates=0;
    static void learn(float& a,float v){a+=.20f*(v-a);}
    // Conservative cap while GPU predictions consume more of the
    // attention window than they save. Retain one probe for recovery.
    int cap(int current,int B) const {
        if(current<1 || updates<3)return current;
        if(slack>0 && miss_wait>slack*.35f && hit<.62f)return std::max(1,current-1);
        if(hit>.8f && miss_wait<slack*.04f && B>=4)return std::min(current+1,4);
        return current;
    }
    void observe(float lead,float delay,int offers,int hits){
        if(offers<=0)return;
        ++updates;
        learn(hit,float(hits)/offers);
        learn(slack,std::clamp(lead,0.f,30000.f));
        learn(miss_wait,std::clamp(delay,0.f,30000.f));
    }
};
struct Totals {
    unsigned long long batches=0, changed=0, issued=0, forecast_bytes=0;
    unsigned long long order=0, moved=0, early=0, late=0, shared_rows=0;
    double early_wait=0, late_wait=0, pre_wait=0;
    void trace(){
        if(std::getenv("LAMQ_MEASURE_ROUNDS"))std::fprintf(stderr,
          "SCHED layers=%llu cap_changes=%llu hinted=%llu estimated_bytes=%llu sorted=%llu moved=%llu early=%llu late=%llu multi=%llu early_us=%.0f late_us=%.0f pre_us=%.0f\n",
          batches,changed,issued,forecast_bytes,order,moved,early,late,shared_rows,early_wait,late_wait,pre_wait);
        *this=Totals{};
    }
};
struct Controller {
    Window data[40][3]{};
    Totals totals{};
    Stamp issue{};
    int step_offers=0;
    // A blocking collect burns wall time even when other layers look
    // independent. Back off across layers; re-probe after 128 actual
    // shared-gate dispatches, never in the same layer.
    int cooldown=0;
    const void* owner=nullptr;
    Window& window(int l,int B){return data[l][B<=2?0:B<=8?1:2];}
    void begin(const void* engine) {
        if(owner!=engine){*this=Controller{};owner=engine;}
        issue={};
    }
    // Rank hints only. The real expert router and every selected weight
    // are untouched. Limit changes to nearly tied GPU scores.
    float priority(float peak,int votes,int g,int d) const {
        return peak+.20f*float(std::min(votes-1,2))+.15f*(intensity(g,d,1)-3.f);
    }
    // Spend available CPU cycles on the shared down projection while the
    // actual misses are in flight. Never consume the NPU twice. Learn from
    // the measured completion delay instead of equating it to device time.
    bool early(Window& w,float age,int pending,int ready,float resident_mac_per_byte,int B) const {
        if(cooldown || !pending || B>8)return false;
        const float pressure=float(pending)/(pending+ready);
        const float cover=std::min(1.f,resident_mac_per_byte/8.f);
        float threshold=w.gate_cost*(1.f-.5f*pressure+.2f*cover);
        return pressure>=.24f && age>=threshold;
    }
    void consumed(Window& w,bool front,float age,float exposed) {
        if(cooldown>0)--cooldown;
        if(front){
            if(exposed>80.f)cooldown=128;
            ++totals.early; totals.early_wait+=exposed;
            if(exposed>80.f)Window::learn(w.gate_cost,std::clamp(age+exposed,350.f,2600.f));
            else Window::learn(w.gate_cost,std::clamp(age,350.f,w.gate_cost));
        }else{++totals.late;totals.late_wait+=exposed;}
    }
};
inline thread_local Controller controller;
} // namespace lamq::dispatch
