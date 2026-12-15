// A733 overlapped expert and GDN projection engine.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <vip_lite.h>
#include <arm_neon.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <string>
#include <chrono>
#include <stdexcept>
#include <cstdint>
#include <memory>
#include <openssl/sha.h>
#include <fstream>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <sched.h>
#include <sstream>
namespace {
constexpr int K=2048, C=6;
using Clock=std::chrono::steady_clock;
static double micros(Clock::time_point t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();}
static void check(int status, const char* op){
 if(status)throw std::runtime_error(std::string(op)+" "+std::to_string(status));
}
#define CK(x) check((x),#x)
static const char* code=R"CLC(
__kernel void project(__global const ushort4*restrict w,__global const float4*restrict x,__global float*restrict y){
 const int r=get_group_id(0), lane=get_local_id(0), t=get_group_id(1); x+=512*t; y+=256*t;
 float4 a=(float4)(0.f), b=(float4)(0.f);
 for(int j=lane;j<512;j+=64) {
   float4 w0=as_float4(convert_uint4(w[r*512+j])<<16);
   float4 w1=as_float4(convert_uint4(w[r*512+j+32])<<16);
   a=fma(x[j],w0,a); b=fma(x[j+32],w1,b);
 }
 a+=b;
 __local float buf[32];
 buf[lane]=(a.x+a.y)+(a.z+a.w);
 for(int delta=16;delta;delta>>=1){
   barrier(CLK_LOCAL_MEM_FENCE);
   if(lane<delta)buf[lane]+=buf[lane+delta];
 }
 if(!lane)y[r]=buf[0];
}
)CLC";
struct GPU {
 cl_context context{};cl_command_queue queue{};cl_program prg{};cl_kernel kernel{};
 cl_mem weight[40]{},x{},y{}; alignas(64) float host_in[K*C], host_out[256*C];cl_event done{};
 int n=0;
 void init(const uint16_t* const* w,int nr){
  n=nr;if(!n)return;
  cl_platform_id p{}; cl_device_id dev{}; int st{};char name[256]={};
  CK(clGetPlatformIDs(1,&p,nullptr));CK(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&dev,nullptr));
  CK(clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof(name),name,nullptr));
  if(!strstr(name,"BXM"))throw std::runtime_error("expected PowerVR BXM");
  context=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&st);CK(st);
  queue=clCreateCommandQueue(context,dev,0,&st);CK(st);
  prg=clCreateProgramWithSource(context,1,&code,nullptr,&st);CK(st);
  st=clBuildProgram(prg,1,&dev,"-cl-std=CL1.2",nullptr,nullptr);
  if(st){ char msg[2048]={};clGetProgramBuildInfo(prg,dev,CL_PROGRAM_BUILD_LOG,sizeof(msg)-1,msg,nullptr);fprintf(stderr,"CL: %s\n",msg);CK(st); }
  kernel=clCreateKernel(prg,"project",&st);CK(st);
  for(int i=2;i<40;++i){weight[i]=clCreateBuffer(context,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,n*K*2,(void*)w[i],&st);CK(st);}
  x=clCreateBuffer(context,CL_MEM_READ_ONLY,K*4*C,nullptr,&st);CK(st);
  y=clCreateBuffer(context,CL_MEM_WRITE_ONLY,n*4*C,nullptr,&st);CK(st);
  CK(clSetKernelArg(kernel,1,sizeof(x),&x));CK(clSetKernelArg(kernel,2,sizeof(y),&y));
  fprintf(stderr,"[fusion] GPU %s MoE router forecast %d rows\n",name,n);
 }
 void start(int layer,const float* en,int B){
  if(done)throw std::runtime_error("GPU queue already busy");
  CK(clSetKernelArg(kernel,0,sizeof(cl_mem),&weight[layer]));
  memcpy(host_in,en,B*K*4);
  if(!n)return;
  const size_t global[2]={size_t(n*32),size_t(B)}, local[2]={32,1};
  CK(clEnqueueWriteBuffer(queue,x,CL_FALSE,0,K*4*B,host_in,0,nullptr,nullptr));
  CK(clEnqueueNDRangeKernel(queue,kernel,2,nullptr,global,local,0,nullptr,nullptr));
  CK(clEnqueueReadBuffer(queue,y,CL_FALSE,0,n*4*B,host_out,0,nullptr,&done));CK(clFlush(queue));
 }
 void wait(){if(done){int st=clWaitForEvents(1,&done);clReleaseEvent(done);done=nullptr;CK(st);}}
 ~GPU(){if(queue)clFinish(queue);if(done)clReleaseEvent(done);for(auto b:weight)if(b)clReleaseMemObject(b);for(auto b:{x,y})if(b)clReleaseMemObject(b);
 if(kernel)clReleaseKernel(kernel);if(prg)clReleaseProgram(prg);if(queue)clReleaseCommandQueue(queue);if(context)clReleaseContext(context);}
};
struct NPU {
 vip_network net{};vip_buffer in{},out{};int16_t* src{},*dst{};
 bool init_ok=false,ready=false,running=false;
 int n=0;int width=C;float inv{};
 vip_buffer make(bool input,int channels){
  vip_buffer_create_params_t params{};
  auto query=input?vip_query_input:vip_query_output;
  CK(query(net,0,VIP_BUFFER_PROP_DATA_FORMAT,&params.data_format));
  CK(query(net,0,VIP_BUFFER_PROP_QUANT_FORMAT,&params.quant_format));
  CK(query(net,0,VIP_BUFFER_PROP_NUM_OF_DIMENSION,&params.num_of_dims));
  CK(query(net,0,VIP_BUFFER_PROP_SIZES_OF_DIMENSION,params.sizes));
  CK(query(net,0,VIP_BUFFER_PROP_FIXED_POINT_POS,&params.quant_data.dfp.fixed_point_pos));
  if(params.data_format!=VIP_BUFFER_FORMAT_INT16||params.quant_data.dfp.fixed_point_pos!=10||
     params.num_of_dims!=4||params.sizes[0]!=(unsigned)width||params.sizes[1]!=1||params.sizes[2]!=(unsigned)channels||params.sizes[3]!=1)
       throw std::runtime_error("NBG shape/type mismatch");
  vip_buffer b{};CK(vip_create_buffer(&params,sizeof(params),&b));return b;
 }
 void init(const char*path,int nr,int w=C){
  width=w;
  n=nr;if(!n)return;

  CK(vip_create_network(path,strlen(path)+1,VIP_CREATE_NETWORK_FROM_FILE,&net));
  uint32_t ms=1000; CK(vip_set_network(net,VIP_NETWORK_PROP_SET_TIME_OUT,&ms));
  CK(vip_prepare_network(net));ready=true;
  in=make(true,K);out=make(false,n);CK(vip_set_input(net,0,in));CK(vip_set_output(net,0,out));
  src=(int16_t*)vip_map_buffer(in);dst=(int16_t*)vip_map_buffer(out);
  if(!src||!dst)throw std::runtime_error("VIP map failed");

 }
 ~NPU(){if(running)vip_wait_network(net);if(src)vip_unmap_buffer(in);if(dst)vip_unmap_buffer(out);
 if(ready)vip_finish_network(net);if(net)vip_destroy_network(net);if(in)vip_destroy_buffer(in);if(out)vip_destroy_buffer(out);if(init_ok)vip_destroy();}
};
static std::string digest(const void* p,size_t n) {
    unsigned char h[32]; SHA256((const unsigned char*)p,n,h);
    char text[65];for(int i=0;i<32;++i)snprintf(text+2*i,3,"%02x",h[i]);return text;
}
struct Runtime {
    struct VIP {bool active=false; ~VIP(){if(active)vip_destroy();}} vip;
    GPU gpu; NPU shared[40], trunk[40];
    int z_count=0, z_sat=0;
    double z_wait=0;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    int pending=0, slot=-1, width=0;
    alignas(64) float staged[6*K];
    bool stopping=false;
    void serve(){
        cpu_set_t set; CPU_ZERO(&set);CPU_SET(0,&set);
        pthread_setaffinity_np(pthread_self(),sizeof(set),&set);
        std::unique_lock<std::mutex> guard(mu);
        while(true) {
            cv.wait(guard,[&]{return pending==1||stopping;});
            if(stopping)return;
            int i=slot,b=width;
            guard.unlock();
            int result=2;
            try{gpu.start(i,staged,b);gpu.wait();}
            catch(const std::exception&e){fprintf(stderr,"[plan] GPU lane failed %s\n",e.what());result=-1;}
            guard.lock();pending=result;cv.notify_one();
        }
    }
    void send(int layer,const float* input,int B){
        std::lock_guard<std::mutex> guard(mu);
        if(pending)throw std::runtime_error("outstanding forecast");
        memcpy(staged,input,K*B*4);
        slot=layer;width=B;pending=1;cv.notify_one();
    }
    void receive(float*dest,int B){
        std::unique_lock<std::mutex> guard(mu);
        cv.wait(guard,[&]{return pending!=1;});
        if(pending!=2 || width!=B)throw std::runtime_error("invalid forecast");
        memcpy(dest,gpu.host_out,256*B*4);
        pending=0;
    }
    // One outstanding shared branch. The producer never calls the driver on
    // this path. A private queue keeps the NPU transfers off both big cores.
    // The same owner drains two sub-batches when a common span exceeds 8.
    struct Branch {
        std::mutex mutex;
        std::condition_variable cv;
        std::thread thread;
        bool stop=false;
        int state=0,layer=-1,rows=0,result=-1;
        alignas(64) int8_t x[16*K];
        alignas(64) float sc[16*32],out[16*1024];
    } branch;
    void serve_gate(){
        cpu_set_t set;CPU_ZERO(&set);CPU_SET(0,&set);
        pthread_setaffinity_np(pthread_self(),sizeof(set),&set);
        auto& q=branch;
        std::unique_lock<std::mutex> guard(q.mutex);
        for(;;){
            q.cv.wait(guard,[&]{return q.state==1||q.stop;});
            if(q.stop)return;
            int i=q.layer,b=q.rows;
            guard.unlock();
            int rc=0;
            try{
                const int n=shared[i].width;
                for(int k=0;k<b;k+=n){
                    int take=std::min(n,b-k);
                    gate(i,q.x+k*K,q.sc+k*32,take);
                    if(!read(i,q.out+k*1024,take)){rc=1;break;}
                }
            }catch(const std::exception& e){
                fprintf(stderr,"[plan] NPU worker error %s\n",e.what());rc=-1;
            }
            guard.lock();q.result=rc;q.state=2;q.cv.notify_one();
        }
    }
    void send_gate(int i,const int8_t* x,const float* sc,int b){
        if(!branch.thread.joinable()){gate(i,x,sc,b);return;}
        if(b<1||b>16||i<0||i>=40)throw std::runtime_error("bad shared size");
        auto& q=branch;
        std::lock_guard<std::mutex> guard(q.mutex);
        if(q.state)throw std::runtime_error("shared branch busy");
        std::memcpy(q.x,x,b*K);std::memcpy(q.sc,sc,b*32*sizeof(float));
        q.layer=i;q.rows=b;q.state=1;q.cv.notify_one();
    }
    int recv_gate(int i,float* out,int b){
        if(!branch.thread.joinable())return read(i,out,b)?0:1;
        auto& q=branch;
        std::unique_lock<std::mutex> guard(q.mutex);
        if(!q.state || q.rows!=b || q.layer!=i)return -1;
        q.cv.wait(guard,[&]{return q.state==2;});
        if(!q.result)std::memcpy(out,q.out,b*1024*sizeof(float));
        q.state=0;
        return q.result;
    }
    int in_use=-1;
    float inv[8]{};
    bool failed=false;
    int mask=0;
    double gpu_wait=0, gpu_submit=0, npu_wait=0, npu_submit=0;
    int gpu_runs=0,npu_runs=0,sat=0;
    void open(const char* path,const uint16_t* const* rw,const uint8_t*const* gate,const uint8_t*const* up,int flags){
        if(flags&1){
            try{gpu.init(rw,256);worker=std::thread([this]{serve();});mask|=1;}catch(const std::exception& e){fprintf(stderr,"[plan] GPU unavailable %s\n",e.what());}
        }
        if(!(flags&2))return;
        try {
            std::string dir(path);
            int batch=dir.ends_with("/wide") ? 8 : 6;
            std::ifstream mf(dir+"/manifest");
            if(!mf)throw std::runtime_error("missing graph signatures");
            CK(vip_init());vip.active=true;
            for(int i=0;i<40;i++){
                int id=-1;std::string gh,uh,nh;
                mf>>id>>gh>>uh>>nh;
                if(i!=id||!gate[i]||!up[i]||digest(gate[i],1048576)!=gh||digest(up[i],1048576)!=uh)
                    throw std::runtime_error("source projection mismatch");
                char name[32];snprintf(name,sizeof(name),"/layer_%02d.nb",i);
                std::string net=dir+name;
                std::ifstream file(net,std::ios::binary|std::ios::ate);
                if(!file||file.tellg()<4096||file.tellg()>10000000)throw std::runtime_error("invalid graph size");
                std::vector<unsigned char> data(size_t(file.tellg()));
                file.seekg(0);file.read((char*)data.data(),data.size());
                if(!file || digest(data.data(),data.size())!=nh)throw std::runtime_error("NPU graph mismatch");
                shared[i].init(net.c_str(),1024,batch);
            }
            const char* aux=std::getenv("LAMQ_ASYNC_GATE");
            if(aux && std::atoi(aux)){
                branch.thread=std::thread([this]{serve_gate();});
                fprintf(stderr,"[plan] queued shared branch enabled\n");
            }
            mask|=2;fprintf(stderr,"[plan] 40 verified NPU gate/up projections, width %d\n",batch);
        }catch(const std::exception& e){fprintf(stderr,"[plan] NPU unavailable %s\n",e.what());}
    }
    int init_trunk(const char* root,const uint8_t*const* codes,const uint8_t* lut){
        if(!(mask&2) || !lut)return 0;
        std::string dir(root);
        std::ifstream mf(dir+"/manifest.z");
        if(!mf)return 0;
        const std::string lut_digest=digest(lut,64);
        for(int i=0;i<40;i++){
            if(i%4==3)continue;
            int id=-1;std::string h,l,n;
            mf>>id>>h>>l>>n;
            if(id!=i || !codes[i] || l!=lut_digest || digest(codes[i],1572864)!=h)
                throw std::runtime_error("Z source or LUT mismatch");
            char stem[32];snprintf(stem,sizeof(stem),"/trunk/z%02d.nb",i);
            auto file=dir+stem;
            std::ifstream in(file,std::ios::binary|std::ios::ate);
            if(!in||in.tellg()<4096||in.tellg()>8000000)throw std::runtime_error("invalid projection");
            std::vector<uint8_t> buf(size_t(in.tellg()));in.seekg(0);in.read((char*)buf.data(),buf.size());
            if(!in || digest(buf.data(),buf.size())!=n)throw std::runtime_error("Z graph mismatch");
            trunk[i].init(file.c_str(),1024,8);
        }
        fprintf(stderr,"[plan] 30 GDN slices verified and loaded\n");
        return 1;
    }
    void gate(int i,const int8_t*x,const float*sc,int B,bool z=false){
        if(in_use>=0 || failed || i<0 || i>=40 || B<1 || B>(z?8:shared[i].width))throw std::runtime_error("bad network dispatch");
        auto&n=z?trunk[i]:shared[i];
        if(!n.ready)throw std::runtime_error("inactive projection");
        // Preserve the target's exact 64-column input quantization. Convert
        // each channel to DFP16 using a separate gain for each batch lane.
        for(int t=0;t<B;++t){
            float peak=0;
            for(int b=0;b<32;b++)peak=std::max(peak,sc[t*32+b]);
            float scale=2400.f/(127.f*std::max(1e-12f,peak));inv[t]=1024.f/scale;
            for(int j=0;j<2048;j+=8){
                float m=scale*sc[t*32+(j>>6)];
                int16x8_t val=vmovl_s8(vld1_s8(x+t*K+j));
                auto calc=[&](int16x4_t a){
                    return vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(a)),m)));
                };
                int16_t tmp[8];vst1q_s16(tmp,vcombine_s16(calc(vget_low_s16(val)),calc(vget_high_s16(val))));
                for(int z=0;z<8;z++)n.src[(j+z)*n.width+t]=tmp[z];
            }
        }
        CK(vip_flush_buffer(n.in,VIP_BUFFER_OPER_TYPE_FLUSH));CK(vip_trigger_network(n.net));
        n.running=true;in_use=i+(z?40:0);
    }
    bool read(int i,float* gu,int B,bool z=false) {
        if(in_use!=i+(z?40:0)||i<0||i>=40)throw std::runtime_error("bad pending network");
        auto&n=z?trunk[i]:shared[i];int r=vip_wait_network(n.net);n.running=false;in_use=-1;
        CK(r);CK(vip_flush_buffer(n.out,VIP_BUFFER_OPER_TYPE_INVALIDATE));
        int mx=0;
        for(int j=0;j<1024;j++)for(int t=0;t<B;t++){
            int x=n.dst[j*n.width+t];mx=std::max(mx,std::abs(x));gu[t*1024+j]=x*inv[t];
        }
        if(mx>=32767){if(z)++z_sat;else ++sat;return false;}
        return true;
    }
    ~Runtime(){
        if(branch.thread.joinable()){
            {std::lock_guard<std::mutex> guard(branch.mutex);branch.stop=true;branch.cv.notify_one();}
            branch.thread.join();
        }
        if(z_count)fprintf(stderr,"[trunk] n=%d wait=%.2f us saturated=%d\n",z_count,z_wait/z_count,z_sat);
        if(worker.joinable()){
            {std::lock_guard<std::mutex> guard(mu);stopping=true;cv.notify_one();}
            worker.join();
        }
        fprintf(stderr,"[plan] GPU %d start %.1f wait %.1f us; NPU %d start %.1f wait %.1f us sat=%d\n",gpu_runs,gpu_submit/std::max(1,gpu_runs),gpu_wait/std::max(1,gpu_runs),npu_runs,npu_submit/std::max(1,npu_runs),npu_wait/std::max(1,npu_runs),sat);
    }
};
}
extern "C" void* plan_open(const char* dir,const uint16_t* const* r,const uint8_t*const* g,const uint8_t*const* u,int* flags) {
    try{auto p=std::make_unique<Runtime>();p->open(dir,r,g,u,*flags);*flags=p->mask;return p.release();}
    catch(...){*flags=0;return nullptr;}
}
extern "C" int plan_gate_limit(void* self){
    auto& a=*(Runtime*)self;
    return a.branch.thread.joinable()?16:a.shared[0].width;
}
extern "C" int plan_wide(){return 8;}
extern "C" int plan_trunk(void* self,const char* root,const uint8_t*const* codes,const uint8_t* lut) {
    try {return ((Runtime*)self)->init_trunk(root,codes,lut);}
    catch(const std::exception& e){fprintf(stderr,"[plan] GDN disabled %s\n",e.what());return 0;}
}
extern "C" int plan_dispatch(void* self,int op,int layer,int B,const void* input,const float* sc,float* output) {
    auto& a=*(Runtime*)self;
    try {
        auto t=Clock::now();
        switch(op){
            case 0:a.send(layer,(const float*)input,B);a.gpu_submit+=micros(t);return 0;
            case 1:a.receive(output,B);a.gpu_wait+=micros(t);a.gpu_runs++;return 0;
            case 2:a.send_gate(layer,(const int8_t*)input,sc,B);a.npu_submit+=micros(t);return 0;
            case 3:{int r=a.recv_gate(layer,output,B);a.npu_wait+=micros(t);a.npu_runs++;return r;}
            case 4:a.gate(layer,(const int8_t*)input,sc,B,true);return 0;
            case 5:{bool ok=a.read(layer,output,B,true);a.z_wait+=micros(t);a.z_count++;return ok?0:1;}
        }
    }catch(const std::exception& e){fprintf(stderr,"[plan] failed op=%d layer=%d %s\n",op,layer,e.what());}
    return -1;
}
extern "C" void plan_close(void* self){delete (Runtime*)self;}
