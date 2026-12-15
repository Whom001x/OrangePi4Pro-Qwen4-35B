#include "src/gdn_commit.hpp"
#include "src/lamq_kernels.hpp"
#include <vector>
#include <algorithm>
#include <random>
#include <cstdio>
#include <cstring>
#include <chrono>
using namespace lamq;
using namespace std;
using clk=chrono::steady_clock;
int main(){
 constexpr int D=128,R=D*D,H=32*30;
 mt19937 rng(5553);
 vector<float> src(H*R),dst(H*R),ref(H*R),inner(R),x(16*D),q(x),v(x),de(16),be(de),out(x),aux(x),o(x);
 for(auto* p:{&src,&q,&x,&v})for(float& f:*p)f=float(int(rng()%2001)-1000)*0.00011f;
 for(float& f:de)f=(rng()%120+830)*.001f;
 for(float& f:be)f=(rng()%1000)*.001f;
 for(int B:{2,3,4,5,8,16}) for(int K=1;K<=B;++K) {
    gdn_head_step_batch_neon(src.data(),ref.data(),q.data(),D,x.data(),D,v.data(),D,de.data(),be.data(),out.data(),D,B,D);
    if(K!=B) {
       copy_n(src.data(),R,ref.data());
       gdn_head_replay_neon(ref.data(),x.data(),v.data(),de.data(),be.data(),K,D);
    }
    for(int l:{4,8}){
       copy_n(src.data(),R,dst.data());
       auto fn=l==4?commit::project<4>:commit::project<8>;
       fn(dst.data(),q.data(),D,x.data(),D,v.data(),D,de.data(),be.data(),o.data(),D,aux.data(),D,B,{});
       auto prior=vector<float>(dst.begin(),dst.begin()+R);
       commit::replay(dst.data(),x.data(),D,de.data(),1,aux.data(),D,K);
       if(memcmp(dst.data(),ref.data(),R*4)||memcmp(o.data(),out.data(),B*D*4)){
          printf("mismatch B%d K%d L%d\n",B,K,l);return 1;
       }
       auto prev=commit::Pending{x.data(),aux.data(),de.data(),1,K};
       vector<float> extra(v),v2(v),tref(R);
       auto temp=vector<float>(ref.begin(),ref.begin()+R);
       gdn_head_step_batch_neon(temp.data(),tref.data(),q.data(),D,x.data(),D,v.data(),D,de.data(),be.data(),inner.data(),D,B,D);
       fn(prior.data(),q.data(),D,x.data(),D,v2.data(),D,de.data(),be.data(),extra.data(),D,v2.data(),D,B,prev);
       commit::replay(prior.data(),x.data(),D,de.data(),1,v2.data(),D,B);
       if(memcmp(prior.data(),tref.data(),R*4)||memcmp(extra.data(),inner.data(),B*D*4))return 2;
    }
 }
 puts("GDN all prefixes exact");
 HeteroThreadPool workers(7);
 vector<float>save(H*8*D),outputs(H*8*D);
 for(int B:{2,3,5}){
    for(int mode:{0,4,8}){
      vector<double> time[2];
      for(int run=0;run<5;++run){
        auto a=clk::now();
        workers.parallel_for(H,2,[&](int lo,int hi){
         for(int h=lo;h<hi;h++){
          auto* ss=src.data()+h*R;auto* oo=outputs.data()+h*8*D;
          if(!mode)gdn_head_step_batch_neon(ss,ref.data()+h*R,q.data(),D,x.data(),D,v.data(),D,de.data(),be.data(),oo,D,B,D);
          else {
           auto fn=mode==4?commit::project<4>:commit::project<8>;
           fn(ss,q.data(),D,x.data(),D,v.data(),D,de.data(),be.data(),oo,D,save.data()+h*8*D,D,B,{});
          }
         }
        });
        auto b=clk::now();
        workers.parallel_for(H,2,[&](int lo,int hi){
         for(int h=lo;h<hi;h++){
          auto* ss=src.data()+h*R;
          if(!mode)gdn_head_replay_neon(ss,x.data(),v.data(),de.data(),be.data(),1,D);
          else commit::replay(ss,x.data(),D,de.data(),1,save.data()+h*8*D,D,B);
         }
        });
        auto c=clk::now();
        time[0].push_back(chrono::duration<double,milli>(b-a).count());
        time[1].push_back(chrono::duration<double,milli>(c-b).count());
      }
      for(auto& t:time)sort(t.begin(),t.end());
      printf("B=%d mode=%d verify=%.2f partial %.2f\n",B,mode,time[0][2],time[1][2]);
    }
 }
}
