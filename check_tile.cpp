// Compare the board's optimized path directly with the existing SDOT kernel.
// Build with "make check-dense" from the application root.
#include "src/lamq_kernels.hpp"
#include "src/sdot_dense.hpp"
#include "src/sdot_tile.hpp"
#include <random>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>

int main() {
    using namespace lamq;
    using namespace std;
    mt19937 gen(62268);
    HeteroThreadPool pool(7);
    size_t tested=0, changed=0, bad=0;
    double peak=0, peak_rel=0;
    for (int bits : {6,8}) for (int n : {256,512,2048,4096,8192}) {
        const int rows = (1<<22)/n;
        const int stride = rows+5;
        const int nb = n/64;
        vector<uint8_t> codes(rows*nb*bits*8), pre(codes.size()), lut(1<<bits);
        vector<uint16_t> scales(rows);
        for(auto& v : codes) v=gen();
        for(auto& v : lut) v=gen();
        for(auto& v : scales) v=uint16_t(0x1c00+(gen()%2048));
        if (bits == 8)
            for(size_t i=0;i<pre.size();++i) pre[i]=lut[codes[i]];
        else pre=codes;
        for (int B : {4,5}) {
            vector<int8_t> x(B*n);
            vector<float> xs(B*nb), mul(B), out0(B*stride),out1(B*stride);
            for(auto& v : x) v=gen();
            for(auto& v : xs) v=(gen()%500+1)*1.e-5f;
            for(auto& v : mul) v=(gen()%500+1)*.001f;
            vector<int8_t> sx(x);
            if(bits==6) shuffle_lm6_x(sx.data(),sx.size());
            const float ls=.01371f;
            vector<int8_t> x4(4*n);
            vector<float> xs4(4*nb);
            tile::pack4(sx.data(),xs.data(),x4.data(),xs4.data(),n);
            auto run=[&](bool fast,bool add,int a,int b) {
                auto* w=add ? mul.data():nullptr;
                if(!fast) {
                    dense_sdot(pre.data(),scales.data(),bits==6 ? lut.data():nullptr,ls,sx.data(),xs.data(),
                               out0.data(),stride,w,B,a,b,n,add);
                    return;
                }
                auto fn = B==4 ? (bits==6? tile::project<4,true>:tile::project<4,false>)
                                : (bits==6? tile::project<5,true>:tile::project<5,false>);
                fn(pre.data(),scales.data(),bits==6?lut.data():nullptr,ls,x4.data(),xs4.data(),sx.data(),xs.data(),
                   out1.data(),stride,w,a,b,n,add);
            };
            auto bench=[&](bool fast,int iters){
                auto start=chrono::steady_clock::now();
                for (int i=0;i<iters;++i)
                    pool.parallel_for(rows,max(16,min(64,rows/24)),[&](int a,int b){run(fast,false,a,b);});
                return chrono::duration<double,milli>(chrono::steady_clock::now()-start).count()/iters;
            };
            for (int add=0;add<=1;++add) {
                for(auto& v:out0) v=(gen()%400)*.001f;
                out1=out0;
                for (int f=0;f<2;++f) {
                    run(f,add,1,4);
                    run(f,add,4,rows-1);
                }
                for(size_t j=0;j<out0.size();++j) {
                    double err=fabs(out0[j]-out1[j]);
                    double rel=err/(1.+fabs(out0[j]));
                    peak=max(peak,err);
                    peak_rel=max(peak_rel,rel);
                    tested++; changed+=(out0[j]!=out1[j]);
                    if (!(rel<=2.e-6)) bad++;
                }
            }
            if ((n==2048 || n==8192 || n==256) && B<=5) {
                vector<double> t0,t1;
                for (int r=0;r<5;++r) {
                    if (r&1) { t0.push_back(bench(false,4)); t1.push_back(bench(true,4)); }
                    else { t1.push_back(bench(true,4)); t0.push_back(bench(false,4)); }
                }
                sort(t0.begin(),t0.end());sort(t1.begin(),t1.end());
                printf("LM%d n=%d B=%d ms %.3f -> %.3f (%.3fx)\n",bits,n,B,t0[2],t1[2],t0[2]/t1[2]);
            }
        }
    }
    printf("checked=%zu diff=%zu failed=%zu max_abs=%g max_abs_over_1_plus_abs=%g\n",tested,changed,bad,peak,peak_rel);
    return bad!=0;
}
