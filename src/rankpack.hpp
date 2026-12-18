#pragma once
#include "sdot_pairs.hpp"
#include "sdot_dense.hpp"
#include <algorithm>
#include <bit>
#include <memory>
#include <array>
#include <cstdlib>
#include <new>

namespace lamq::rankpack {
// Input projections, block-64 scales, and the original per-LUT multiplier.
// Each group is four channels x four adjacent q8 values for SDOT by lane.
// Nothing is requantized and no file in the model is modified.
template<int K>
inline void materialize(const uint32_t* codes,const uint16_t* pairs,uint8_t* dest,int a,int b) {
    constexpr int n=2048, pitch=n*K/8;
    for(int r=a;r<b;r+=4){
        const auto* p=reinterpret_cast<const uint8_t*>(codes)+size_t(r)*pitch;
        for(int k=0;k<n;k+=16){
            int32x4x4_t w;
            #pragma GCC unroll 4
            for(int j=0;j<4;++j){
                uint64_t v=0;
                auto* src=p+j*pitch+k*K/8;
                if(k+16==n)std::memcpy(&v,src,2*K);
                else std::memcpy(&v,src,8);
                w.val[j]=vreinterpretq_s32_s8(pair_kernel::expand<K>(v,pairs));
            }
            vst4q_s32(reinterpret_cast<int32_t*>(dest+size_t(r)*n+4*k),w);
        }
    }
}

struct Counter { unsigned long long hits=0,builds=0,rows=0; };
struct Ticket { uint8_t* data=nullptr; bool fresh=false; };
struct Cache {
    using U=unsigned;
    static constexpr int depth=41, max_slots=128;
    struct Key { U last=0; uint8_t mask=0, id=0; };
    struct Slot {
        std::unique_ptr<uint8_t[]> data;
        int key=-1;
        U round=0;
    };
    Key keys[depth*256]{};
    Slot slots[max_slots];
    U clock[depth]{};
    U round=0;
    int limit=0,filled=0;
    Counter count;
    Cache(){
        const char* m=std::getenv("LAMQ_PACK_MB");
        limit=m?std::clamp(std::atoi(m)/2,0,max_slots):0;
    }
    void begin(int layer){
        if(limit && layer>=0 && layer<depth){++clock[layer];++round;}
    }
    // Only the dispatch thread mutates the directory. Keep leases until the
    // entire team completes, including when another expert arrives via DMA.
    Ticket find(int layer,int id) {
        if(!limit || layer<0 || layer>=depth || unsigned(id)>=256)return {};
        int key=layer*256+id;
        Key& e=keys[key];
        U gap=clock[layer]-e.last;
        e.last=clock[layer];
        e.mask=uint8_t((unsigned(e.mask)<<std::min(gap,8u))|1u);
        ++count.rows;
        if(e.id){
            Slot& s=slots[e.id-1];
            s.round=round;++count.hits;
            return {s.data.get(),false};
        }
        // Avoid expanding one-off experts in the long tail. MTP runs more
        // frequently and benefits even with a less concentrated distribution.
        int merit=std::popcount(e.mask);
        if(merit<(layer==40?3:5))return {};
        int sel=filled;
        if(filled==limit){
            sel=-1;
            int best=merit+(layer==40);
            for(int i=0;i<filled;++i){
                auto& s=slots[i];
                if(round-s.round<8)continue;
                auto& prev=keys[s.key];
                U elapsed=clock[s.key/256]-prev.last;
                int score=std::popcount(uint8_t(unsigned(prev.mask)<<std::min(8u,elapsed)))+(s.key/256==40);
                if(score+1<best){best=score;sel=i;}
            }
            if(sel<0)return {};
            keys[slots[sel].key].id=0;
        }else{
            slots[sel].data.reset(new(std::nothrow) uint8_t[2048*1024]);
            if(!slots[sel].data)return {};
            ++filled;
        }
        auto& s=slots[sel];
        s.round=round;s.key=key;e.id=uint8_t(sel+1);++count.builds;
        return {s.data.get(),true};
    }
};
inline thread_local Cache memo;
}
