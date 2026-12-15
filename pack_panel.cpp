#include "src/panel.hpp"
// Convert in groups of four rows, checking every source code after the transpose.
template<int bits> static int convert(const uint8_t* src, uint8_t* dst, int m, int n) {
    constexpr int count = bits==6 ? 4 : 8;
    constexpr unsigned mask=(1u<<bits)-1;
    int pitch=n*bits/8;
    for (int r=0;r<m;r+=4) {
        lamq::panel::pack4<bits>(src,dst,n);
        for(int j=0;j<4;++j) for(int b=0;b<n/64;++b){
            auto* p=src+pitch*j+8*bits*b;
            auto* q=dst+32*bits*b;
            for(int i=0;i<64;++i) {
                unsigned int idx=(i*bits)/8, shift=(i*bits)&7;
                unsigned v=p[idx];
                if(shift+bits>8)v|=unsigned(p[idx+1])<<8;
                const int lane=(i%4)+4*j, bank=(i/4)/count;
                const int offset=bits*((i/4)%count);
                const uint8_t* a=q+bank*(count*bits*2)+lane+16*(offset/8);
                unsigned back=*a;
                if((offset&7)+bits>8)back|=unsigned(a[16])<<8;
                if(((v>>shift)&mask)!=((back>>(offset&7))&mask))return 1;
            }
        }
        src+=4*pitch;dst+=4*pitch;
    }
    return 0;
}
extern "C" int pack_panel(int bits,const uint8_t* src,uint8_t* dst,int m,int n){
    if(!src || !dst || m<4 || n<64 || m%4 || n%64 || n>1048576) return -1;
    if(bits==6)return convert<6>(src,dst,m,n);
    if(bits==5)return convert<5>(src,dst,m,n);
    return -1;
}
