#include "panel.hpp"
#include "splitdot.hpp"
#include "sdot_dense.hpp"
#include <cassert>
namespace lamq {
void panel_sdot(const uint8_t* codes,const uint16_t* sc,const uint8_t* lut,float ls,
                const int8_t* x,const float* sx,float* y,int stride,const float* wm,
                int batch,int r0,int r1,int n,int bits,bool add){
    assert((bits==5 || bits==6 || bits==8) && (r0%4==0 && r1%4==0 && n%64==0));
    auto run=[&]<int b>() {
        auto fn=bits==5 ? panel::kernel<5,b> : bits==6 ? panel::kernel<6,b> : panel::kernel<8,b>;
        fn(codes,sc,lut,ls,x,sx,y,stride,wm,r0,r1,n,add);
    };
    while(batch>0){
        const int b=std::min(8,batch);
        // Hardware-measured splitdot dispatch on A733:
        if(bits==6 && b==4)
            splitdot::run<4>(codes,sc,lut,ls,x,sx,y,stride,wm,b,r0,r1,n,bits,add);
        else if((bits==6 && (b==2 || b>=6)) ||
                (bits==8 && ((n>=8192 && (b==2 || b==3 || b==4 || b==5 || b==8)) ||
                             (n==2048 && (b==5 || b==6)))))
            splitdot::run<2>(codes,sc,lut,ls,x,sx,y,stride,wm,b,r0,r1,n,bits,add);
        else switch(b){
            case 1:run.template operator()<1>();break;
            case 2:run.template operator()<2>();break;
            case 3:run.template operator()<3>();break;
            case 4:run.template operator()<4>();break;
            case 5:run.template operator()<5>();break;
            case 6:run.template operator()<6>();break;
            case 7:run.template operator()<7>();break;
            case 8:run.template operator()<8>();break;
        }
        batch-=b;
        if(!batch)break;
        x+=n*b;sx+=(n/64)*b;y+=stride*b;if(wm)wm+=b;
    }
}
}
