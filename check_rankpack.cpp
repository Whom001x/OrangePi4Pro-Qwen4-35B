#include "src/lamq_kernels.hpp"
#include "src/rankpack.hpp"
#include <random>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sched.h>
using namespace lamq;
using namespace std;
int main() {
    mt19937 gen(99442);
    HeteroThreadPool pool(7);
    size_t tested=0,changed=0,bad=0;
    double peak=0;
    vector<float> table(4096);
    for (auto& v:table) v=(int(gen()%1000)-500)*.001f;
    auto q=quantize_lut_i8(table.data(),4096);
    for(int K:{2,3}) for(int n:{2048}) {
        int rows=n==2048?1024:2048;
        vector<uint32_t> codes(rows*n*K/32);
        vector<uint16_t> scales(rows);
        for(auto& v:codes)v=gen();
        for(auto& v:scales)v=0x1c00+(gen()%2048);
        vector<uint8_t> panel(rows*n);
        auto build=[&](int a,int b){
            if(K==2)rankpack::materialize<2>(codes.data(),q.pair_rtr2.data(),panel.data(),a,b);
            else rankpack::materialize<3>(codes.data(),q.pair_rtr3.data(),panel.data(),a,b);
        };
        pool.parallel_for(rows/4,16,[&](int a,int b){build(4*a,4*b);});
        for(int B:{1,2,3,5,8,16}) {
            vector<int8_t> x(B*n);
            vector<float> xs(B*n/64), mul(B), out0(B*rows), out1(B*rows);
            for(auto& v:x)v=gen();
            for(auto& v:xs)v=(gen()%500+1)*1.e-5f;
            for(auto& v:mul)v=(gen()%500+1)*.001f;
            const int8_t* xp[16]; const float* sp[16];float* y0[16];float* y1[16];
            for(int t=0;t<B;++t) {xp[t]=x.data()+t*n;sp[t]=xs.data()+t*n/64;y0[t]=out0.data()+t*rows;y1[t]=out1.data()+t*rows;}
            auto run=[&](int mode,bool add,int a,int b) {
                auto* w=add?mul.data():nullptr;
                if (mode==0)
                    gemm_rtr_sdot_rows_batch(codes.data(),scales.data(),q.table.data(),q.pair_rtr2.data(),q.scale,
                                             xp,sp,mode==0?y0:y1,w,B,a,b,n,K==2?QuantFmt::RTR2:QuantFmt::RTR3,add,q.pair_rtr3.data());
                else panel_sdot(panel.data(),scales.data(),nullptr,q.scale,x.data(),xs.data(),out1.data(),rows,
                                w,B,a,b,n,8,add);
            };
            for(int add:{0}) {
                for(auto& v:out0)v=(gen()%400)*.001f;
                copy(out0.begin(),out0.end(),out1.begin());
                for(int mode:{0,2}){run(mode,add,0,8);run(mode,add,8,rows);}
                for(size_t j=0;j<out0.size();++j) {
                    double err=fabs(out0[j]-out1[j]);
                    peak=max(peak,err);
                    tested++; changed+=(out0[j]!=out1[j]);
                    if (!(err<=2.e-6*(1.+fabs(out0[j])))) bad++;
                }
            }
            vector<double> times[3];
            for(int rep=0;rep<5;rep++) for(int idx=0;idx<=1;++idx) {
                int mode=(rep+idx)%2;
                auto start=chrono::steady_clock::now();
                for(int i=0;i<2;++i)pool.parallel_for(rows/4,16,[&](int a,int b){run(mode,false,4*a,4*b);});
                times[mode].push_back(chrono::duration<double,milli>(chrono::steady_clock::now()-start).count()/2);
            }
            for(auto& t:times)sort(t.begin(),t.end());
            printf("rtr%d n=%d B=%d ms %.3f -> %.3f (%.3fx)\n",K,n,B,times[0][2],times[1][2],times[0][2]/times[1][2]);
        }
    }
    printf("checked=%zu diff=%zu failed=%zu max_abs=%g\n",tested,changed,bad,peak);
    return bad!=0;
}
