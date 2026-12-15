#pragma once
#include <algorithm>
#include <cmath>

// Choose a set of weights for the speculative suffix. Only the router's
// original experts may contribute. Never alter an anchor or mandatory rank.
// An expert fetched once can close deficits for several rows of the batch.
namespace lamq::coverage {
template<class Choices, class Resident>
inline void fill(const Choices& tc,int B,int K,bool* selected,Resident fast,float delta) {
    struct Candidate {
        int eid;
        float weight[16];
        float factor;
    };
    int index[256];
    std::fill_n(index,256,-1);
    Candidate queue[128]{};
    int count=0;
    float missing[16]{};
    for(int t=1;t<B;++t){
        const auto& row=tc[t];
        missing[t]=std::clamp((t==1?.61f:t==2?.52f:.47f)+delta,.40f,.85f);
        for(int k=0;k<K;k++){
            int e=row.eids[k];
            float p=row.probs[k];
            if(selected[e]){missing[t]-=p;continue;}
            int& i=index[e];
            if(i<0){
                i=count++;
                auto& q=queue[i];q.eid=e;
                q.factor=fast(e)?1.25f:1.f;
                std::fill_n(q.weight,B,0.f);
            }
            queue[i].weight[t]=p;
        }
    }
    while(count>0){
        float gain=0.f;
        int chosen=-1;
        for(int i=0;i<count;++i){
            const auto& q=queue[i];
            float value=0;
            for(int t=1;t<B;++t)if(missing[t]>0){
                // Prefer meeting several deficits at once. Within a tie keep
                // the higher probability and prioritize positions near the root.
                float p=q.weight[t];
                value+=(std::min(missing[t],p)+.28f*p)*(t==1?1.5f:t==2?1.2f:1.f);
            }
            value*=q.factor;
            if(value>gain){gain=value;chosen=i;}
        }
        if(chosen<0)break;
        selected[queue[chosen].eid]=true;
        for(int t=1;t<B;++t)missing[t]-=queue[chosen].weight[t];
        --count;
        if(chosen!=count)queue[chosen]=queue[count];
    }
}
}
