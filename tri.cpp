// A733 unified 3-chip runtime v3:
//   - GPU (async cpu0 worker thread, zero A76 blocking): MoE router forecast (project / router4)
//   - NPU (852MHz, async cpu0 worker thread): 40x INT8 shared_gate/up + 40x INT8 top-hot expert gu + exact DFP16 MTP fc_hidden
//   - CPU: overlapped fc_embedding (w/ 256-entry cache) + non-blocking RTR2/3 MoE + LM6/LM5 dense/head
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
constexpr int K=2048, C=16;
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
__kernel void router4(__global const ushort4*restrict w,__global const float4*restrict x,
                      __global float*restrict y,int count){
 const int r=get_group_id(0), lane=get_local_id(0), t=get_group_id(1)*4;
 const int rows=min(4,count-t);
 x+=512*t;
 __global const float4 *x1=x+(rows>=2?512:0), *x2=x+(rows>=3?1024:0), *x3=x+(rows>=4?1536:0);
 float4 sum=(float4)(0.f);
 for(int j=lane;j<512;j+=32){
    float4 a=as_float4(convert_uint4(w[r*512+j])<<16);
    sum+=(float4)(dot(a,x[j]),dot(a,x1[j]),dot(a,x2[j]),dot(a,x3[j]));
 }
 __local float4 tmp[32];
 tmp[lane]=sum;
 for(int step=16;step;step>>=1){
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane<step)tmp[lane]+=tmp[lane+step];
 }
 if(!lane){
    y+=r+t*256;float4 a=tmp[0];
    y[0]=a.x;if(rows>=2)y[256]=a.y;if(rows>=3)y[512]=a.z;if(rows>=4)y[768]=a.w;
 }
}
)CLC";
struct GPU {
 cl_context context{};cl_command_queue queue{};cl_program prg{};cl_kernel kernel{},router{};
 cl_mem weight[40]{},x{},y{}; alignas(64) float host_in[K*C], host_out[256*C];
 cl_event done{}; int n=0;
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
  router=clCreateKernel(prg,"router4",&st);CK(st);
  for(int i=2;i<40;++i){weight[i]=clCreateBuffer(context,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,n*K*2,(void*)w[i],&st);CK(st);}
  x=clCreateBuffer(context,CL_MEM_READ_ONLY,K*4*C,nullptr,&st);CK(st);
  y=clCreateBuffer(context,CL_MEM_WRITE_ONLY,n*4*C,nullptr,&st);CK(st);
  CK(clSetKernelArg(kernel,1,sizeof(x),&x));CK(clSetKernelArg(kernel,2,sizeof(y),&y));
  CK(clSetKernelArg(router,1,sizeof(x),&x));CK(clSetKernelArg(router,2,sizeof(y),&y));
  fprintf(stderr,"[fusion] GPU %s MoE router forecast %d rows (async cpu0)\n",name,n);
 }
 void run_sync(int layer,const float* en,int B){
  if(!n || B<1 || B>C || layer<2 || layer>=40 || !weight[layer])throw std::runtime_error("GPU dispatch");
  memcpy(host_in,en,B*K*4);
  const bool tiled=(B>=3);
  cl_kernel k=tiled?router:kernel;
  CK(clSetKernelArg(k,0,sizeof(cl_mem),&weight[layer]));
  if(tiled)CK(clSetKernelArg(k,3,sizeof(B),&B));
  const size_t global[2]={size_t(n*32),size_t(tiled?(B+3)/4:B)}, local[2]={32,1};
  CK(clEnqueueWriteBuffer(queue,x,CL_FALSE,0,K*4*B,host_in,0,nullptr,nullptr));
  CK(clEnqueueNDRangeKernel(queue,k,2,nullptr,global,local,0,nullptr,nullptr));
  CK(clEnqueueReadBuffer(queue,y,CL_FALSE,0,n*4*B,host_out,0,nullptr,&done));
  CK(clFlush(queue));
  int st=clWaitForEvents(1,&done);clReleaseEvent(done);done=nullptr;CK(st);
 }
 ~GPU(){
  if(queue)clFinish(queue);
  if(done)clReleaseEvent(done);
  for(auto b:weight)if(b)clReleaseMemObject(b);
  for(auto b:{x,y})if(b)clReleaseMemObject(b);
  if(router)clReleaseKernel(router);
  if(kernel)clReleaseKernel(kernel);
  if(prg)clReleaseProgram(prg);
  if(queue)clReleaseCommandQueue(queue);
  if(context)clReleaseContext(context);
 }
};
struct NPU {
 vip_network net{};vip_buffer in{},out{};int8_t* src{},*dst{}; int frac=1;
 bool ready=false,running=false;
 int n=0;int width=C;
 vip_buffer make(bool input,int channels){
  vip_buffer_create_params_t params{};
  auto query=input?vip_query_input:vip_query_output;
  CK(query(net,0,VIP_BUFFER_PROP_DATA_FORMAT,&params.data_format));
  CK(query(net,0,VIP_BUFFER_PROP_QUANT_FORMAT,&params.quant_format));
  CK(query(net,0,VIP_BUFFER_PROP_NUM_OF_DIMENSION,&params.num_of_dims));
  CK(query(net,0,VIP_BUFFER_PROP_SIZES_OF_DIMENSION,params.sizes));
  CK(query(net,0,VIP_BUFFER_PROP_FIXED_POINT_POS,&params.quant_data.dfp.fixed_point_pos));
  if(params.data_format!=VIP_BUFFER_FORMAT_INT8||params.quant_data.dfp.fixed_point_pos!=(input?6:frac)||
     params.num_of_dims!=4||params.sizes[0]!=(unsigned)width||params.sizes[1]!=1||params.sizes[2]!=(unsigned)channels||params.sizes[3]!=1)
       throw std::runtime_error("NBG shape/type mismatch");
  vip_buffer b{};CK(vip_create_buffer(&params,sizeof(params),&b));return b;
 }
 void init(const char*path,int nr,int w,int scale=1){
  frac=scale;width=w;n=nr;if(!n)return;
  CK(vip_create_network(path,strlen(path)+1,VIP_CREATE_NETWORK_FROM_FILE,&net));
  uint32_t ms=1000; CK(vip_set_network(net,VIP_NETWORK_PROP_SET_TIME_OUT,&ms));
  CK(vip_prepare_network(net));ready=true;
  in=make(true,K);out=make(false,n);CK(vip_set_input(net,0,in));CK(vip_set_output(net,0,out));
  src=(int8_t*)vip_map_buffer(in);dst=(int8_t*)vip_map_buffer(out);
  if(!src||!dst)throw std::runtime_error("VIP map failed");
 }
 ~NPU(){
  if(running)vip_wait_network(net);
  if(src)vip_unmap_buffer(in);
  if(dst)vip_unmap_buffer(out);
  if(ready)vip_finish_network(net);
  if(net)vip_destroy_network(net);
  if(in)vip_destroy_buffer(in);
  if(out)vip_destroy_buffer(out);
 }
};
// Exact DFP16 NPU network for MTP fc_hidden (2048x2048, B=4, 0.05% error)
struct MtpNpu16 {
 vip_network net{};vip_buffer in{},out{};int16_t* src{},*dst{};
 bool ready=false,running=false;
 float inv=0.f;
 vip_buffer make(bool input,int channels){
  vip_buffer_create_params_t params{};
  auto query=input?vip_query_input:vip_query_output;
  CK(query(net,0,VIP_BUFFER_PROP_DATA_FORMAT,&params.data_format));
  CK(query(net,0,VIP_BUFFER_PROP_QUANT_FORMAT,&params.quant_format));
  CK(query(net,0,VIP_BUFFER_PROP_NUM_OF_DIMENSION,&params.num_of_dims));
  CK(query(net,0,VIP_BUFFER_PROP_SIZES_OF_DIMENSION,params.sizes));
  CK(query(net,0,VIP_BUFFER_PROP_FIXED_POINT_POS,&params.quant_data.dfp.fixed_point_pos));
  if(params.data_format!=VIP_BUFFER_FORMAT_INT16||params.quant_data.dfp.fixed_point_pos!=10||
     params.num_of_dims!=4||params.sizes[0]!=4u||params.sizes[1]!=1u||params.sizes[2]!=(unsigned)channels||params.sizes[3]!=1u)
       throw std::runtime_error("MTP16 NBG mismatch");
  vip_buffer b{};CK(vip_create_buffer(&params,sizeof(params),&b));return b;
 }
 void init(const char* path){
  CK(vip_create_network(path,strlen(path)+1,VIP_CREATE_NETWORK_FROM_FILE,&net));
  uint32_t ms=1000;CK(vip_set_network(net,VIP_NETWORK_PROP_SET_TIME_OUT,&ms));
  CK(vip_prepare_network(net));ready=true;
  in=make(true,K);out=make(false,K);CK(vip_set_input(net,0,in));CK(vip_set_output(net,0,out));
  src=(int16_t*)vip_map_buffer(in);dst=(int16_t*)vip_map_buffer(out);
  if(!src||!dst)throw std::runtime_error("VIP map failed (mtp16)");
 }
 void start(const float* hn){
  float32x4_t peak=vdupq_n_f32(0.f);
  for(int j=0;j<K*4;j+=4)peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(hn+j)));
  const float scale=14000.f/std::max(1e-6f,vmaxvq_f32(peak));
  inv=1.f/scale;
  for(int j=0;j<K;j+=4){
   int16x4x4_t a;
   for(int t=0;t<4;t++)a.val[t]=vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(hn+t*K+j),scale)));
   vst4_s16(src+j*4,a);
  }
  CK(vip_flush_buffer(in,VIP_BUFFER_OPER_TYPE_FLUSH));
  CK(vip_trigger_network(net));running=true;
 }
 bool wait(float* wide){
  if(!running)return true;
  int r=vip_wait_network(net);running=false;CK(r);
  CK(vip_flush_buffer(out,VIP_BUFFER_OPER_TYPE_INVALIDATE));
  int16x4_t maxv=vdup_n_s16(0);
  for(int j=0;j<K;j+=4){
   int16x4x4_t a=vld4_s16(dst+j*4);
   for(int t=0;t<4;t++){
    maxv=vmax_s16(maxv,vqabs_s16(a.val[t]));
    vst1q_f32(wide+t*K+j,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(a.val[t])),inv));
   }
  }
  return vmaxv_s16(maxv)<32767;
 }
 ~MtpNpu16(){
  if(running)vip_wait_network(net);
  if(src)vip_unmap_buffer(in);
  if(dst)vip_unmap_buffer(out);
  if(ready)vip_finish_network(net);
  if(net)vip_destroy_network(net);
  if(in)vip_destroy_buffer(in);
  if(out)vip_destroy_buffer(out);
 }
};
// Exact DFP16 NPU network for 30 GDN in_proj_z slices (1024x2048, width=8)
struct TrunkNpu16 {
 vip_network net{};vip_buffer in{},out{};int16_t* src{},*dst{};
 bool ready=false,running=false;
 int width=8; float inv[8]{};
 vip_buffer make(bool input,int channels){
  vip_buffer_create_params_t params{};
  auto query=input?vip_query_input:vip_query_output;
  CK(query(net,0,VIP_BUFFER_PROP_DATA_FORMAT,&params.data_format));
  CK(query(net,0,VIP_BUFFER_PROP_QUANT_FORMAT,&params.quant_format));
  CK(query(net,0,VIP_BUFFER_PROP_NUM_OF_DIMENSION,&params.num_of_dims));
  CK(query(net,0,VIP_BUFFER_PROP_SIZES_OF_DIMENSION,params.sizes));
  CK(query(net,0,VIP_BUFFER_PROP_FIXED_POINT_POS,&params.quant_data.dfp.fixed_point_pos));
  if(params.data_format!=VIP_BUFFER_FORMAT_INT16||params.quant_data.dfp.fixed_point_pos!=10||
     params.num_of_dims!=4||params.sizes[0]!=8u||params.sizes[1]!=1u||params.sizes[2]!=(unsigned)channels||params.sizes[3]!=1u)
       throw std::runtime_error("Trunk16 NBG mismatch");
  vip_buffer b{};CK(vip_create_buffer(&params,sizeof(params),&b));return b;
 }
 void init(const char* path){
  CK(vip_create_network(path,strlen(path)+1,VIP_CREATE_NETWORK_FROM_FILE,&net));
  uint32_t ms=1000;CK(vip_set_network(net,VIP_NETWORK_PROP_SET_TIME_OUT,&ms));
  CK(vip_prepare_network(net));ready=true;
  in=make(true,K);out=make(false,1024);CK(vip_set_input(net,0,in));CK(vip_set_output(net,0,out));
  src=(int16_t*)vip_map_buffer(in);dst=(int16_t*)vip_map_buffer(out);
  if(!src||!dst)throw std::runtime_error("VIP map failed (trunk)");
 }
 int run_sync(int B,const int8_t* x,const float* sc,float* gu){
  for(int t=0;t<B;++t){
   float peak=0;
   for(int b=0;b<32;b++)peak=std::max(peak,sc[t*32+b]);
   float scale=2400.f/(127.f*std::max(1e-12f,peak));inv[t]=1024.f/scale;
   for(int j=0;j<K;j+=8){
    float m=scale*sc[t*32+(j>>6)];
    int16x8_t val=vmovl_s8(vld1_s8(x+t*K+j));
    auto calc=[&](int16x4_t a){return vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(a)),m)));};
    int16_t tmp[8];vst1q_s16(tmp,vcombine_s16(calc(vget_low_s16(val)),calc(vget_high_s16(val))));
    for(int z=0;z<8;z++)src[(j+z)*8+t]=tmp[z];
   }
  }
  CK(vip_flush_buffer(in,VIP_BUFFER_OPER_TYPE_FLUSH));
  CK(vip_trigger_network(net));running=true;int r=vip_wait_network(net);running=false;CK(r);
  CK(vip_flush_buffer(out,VIP_BUFFER_OPER_TYPE_INVALIDATE));
  int mx=0;
  for(int j=0;j<1024;j++)for(int t=0;t<B;t++){
   int v=dst[j*8+t];mx=std::max(mx,std::abs(v));gu[t*1024+j]=v*inv[t];
  }
  return mx>=32767 ? 1 : 0;
 }
 ~TrunkNpu16(){
  if(running)vip_wait_network(net);
  if(src)vip_unmap_buffer(in);
  if(dst)vip_unmap_buffer(out);
  if(ready)vip_finish_network(net);
  if(net)vip_destroy_network(net);
  if(in)vip_destroy_buffer(in);
  if(out)vip_destroy_buffer(out);
 }
};
static std::string digest(const void* p,size_t n) {
    unsigned char h[32]; SHA256((const unsigned char*)p,n,h);
    char text[65];for(int i=0;i<32;++i)snprintf(text+2*i,3,"%02x",h[i]);return text;
}
static void verify(const std::string& name,const std::string& h){
 std::ifstream file(name,std::ios::binary|std::ios::ate);
 if(!file || file.tellg()<=0 || file.tellg()>12000000)throw std::runtime_error("bad graph "+name);
 std::vector<unsigned char> bytes(size_t(file.tellg()));file.seekg(0);file.read((char*)bytes.data(),bytes.size());
 if(!file || digest(bytes.data(),bytes.size())!=h)throw std::runtime_error("signature "+name);
}
struct Runtime {
 struct VIP {bool active=false;~VIP(){if(active)vip_destroy();}} vip;
 GPU gpu;
 NPU shared[40],hot[40];
 MtpNpu16 mtp16;
 TrunkNpu16 trunk[40];
 int nTrunk=0, zSat=0;
 int mask=0;
 // Dedicated async GPU worker thread pinned to cpu0 (zero A76 OpenCL overhead)
 std::thread gpu_thread;
 std::mutex gmu; std::condition_variable gcv;
 int g_pending=0, g_slot=-1, g_width=0;
 bool g_stop=false;
 alignas(64) float g_staged[C*K];
 void gpu_serve(){
    cpu_set_t set;CPU_ZERO(&set);CPU_SET(0,&set);
    pthread_setaffinity_np(pthread_self(),sizeof(set),&set);
    std::unique_lock<std::mutex> guard(gmu);
    for(;;){
        gcv.wait(guard,[&]{return g_pending==1 || g_stop;});
        if(g_stop)return;
        int i=g_slot, b=g_width;
        guard.unlock();
        int res=2;
        try{gpu.run_sync(i,g_staged,b);}
        catch(const std::exception&e){fprintf(stderr,"[tri] GPU %s\n",e.what());res=-1;}
        guard.lock();g_pending=res;gcv.notify_one();
    }
 }
 float* gpu_input_ptr(){
    std::unique_lock<std::mutex> guard(gmu);
    gcv.wait(guard,[&]{return g_pending!=1;});
    return g_staged;
 }
 void gpu_send(int layer,const float* input,int B){
    std::lock_guard<std::mutex> guard(gmu);
    if(g_pending)throw std::runtime_error("outstanding forecast");
    if(input!=g_staged)memcpy(g_staged,input,size_t(K)*B*4);
    g_slot=layer;g_width=B;g_pending=1;gcv.notify_one();
    ++nRoute;
 }
 float* gpu_recv_ptr(int B){
    std::unique_lock<std::mutex> guard(gmu);
    gcv.wait(guard,[&]{return g_pending!=1;});
    if(g_pending!=2 || g_width!=B){g_pending=0;throw std::runtime_error("invalid forecast");}
    g_pending=0;
    return gpu.host_out;
 }
 void gpu_recv(float* dest,int B){
    float* p=gpu_recv_ptr(B);
    memcpy(dest,p,size_t(256)*B*4);
 }
 // Dedicated async NPU worker thread pinned to cpu0
 struct Task{
    int state=0,layer=0,batch=0,rc=0;
    alignas(64) int8_t x[16*K];float sc[16*32];float y[16*1024];
 };
 Task tasks[3];
 alignas(64) std::atomic<int> done_flag[3]{{0},{0},{0}};
 std::thread thread;
 std::mutex mutex; std::condition_variable cv;
 bool quit=false;
 int nRoute=0,nShared=0,nHot=0,nMtp=0,sat=0;
 const int8_t* residual[40][2]{};
 uint64_t exact_rows=0,total_rows=0;
 static float repair(const int8_t* w,const int8_t* x,const float* sc){
    float sum=0;
    for(int b=0;b<32;b++,w+=64,x+=64){
        int32x4_t z=vdupq_n_s32(0);
        z=vdotq_s32(z,vld1q_s8(w),vld1q_s8(x));
        z=vdotq_s32(z,vld1q_s8(w+16),vld1q_s8(x+16));
        z=vdotq_s32(z,vld1q_s8(w+32),vld1q_s8(x+32));
        z=vdotq_s32(z,vld1q_s8(w+48),vld1q_s8(x+48));
        sum+=vaddvq_s32(z)*sc[b];
    }
    return sum;
 }
 int eids[40]{},bits[40]{};std::string coldHash[40],hidHash,embHash;
 int run(NPU& n,int B,const int8_t* q,const float* sc,float* out){
    float inv[8];
    const int W=n.width;
    const int8x8_t vneg127=vdup_n_s8(-127);
    for(int t=0;t<B;++t){
        float mx=1.e-10f;
        for(int b=0;b<32;++b)mx=std::max(mx,sc[32*t+b]*127.f);
        const float mul=(W==8?126.f:80.f)/mx;
        inv[t]=float(1<<(12-n.frac))/mul;
        const int8_t* qp=q+t*K;
        for(int b=0;b<32;++b){
            const float bm=sc[t*32+b]*mul;
            const int base=b*64;
            for(int o=0;o<64;o+=8){
                int16x8_t v16=vmovl_s8(vld1_s8(qp+base+o));
                int32x4_t i0=vcvtnq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16))),bm));
                int32x4_t i1=vcvtnq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16))),bm));
                int8x8_t q8=vmax_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(i0),vqmovn_s32(i1))),vneg127);
                int8_t tmp[8];vst1_s8(tmp,q8);
                int8_t* dp=n.src+(base+o)*W+t;
                for(int k=0;k<8;++k)dp[k*W]=tmp[k];
            }
        }
    }
    CK(vip_flush_buffer(n.in,VIP_BUFFER_OPER_TYPE_FLUSH));
    CK(vip_trigger_network(n.net));n.running=true;int r=vip_wait_network(n.net);n.running=false;CK(r);
    CK(vip_flush_buffer(n.out,VIP_BUFFER_OPER_TYPE_INVALIDATE));
    int clipped=0;
    const int layer_idx=int(&n-shared);
    for(int j=0;j<n.n;++j){
        const int8_t* dr=n.dst+j*W;
        for(int t=0;t<B;++t){
            int v=dr[t];
            if(v>=127 || v<=-127){
                if(W!=8){++sat;return 1;}
                const int8_t* w=residual[layer_idx][j>>9]+K*(j&511);
                out[t*n.n+j]=repair(w,q+t*K,sc+t*32);
                ++clipped;
            }else out[t*n.n+j]=float(v)*inv[t];
        }
    }
    if(W==8){
        total_rows+=B*n.n;exact_rows+=clipped;
        if(layer_idx==39 && (total_rows%204800)==0)
            fprintf(stderr,"[tri] repaired=%llu total=%llu hot_back=%d\n",(unsigned long long)exact_rows,(unsigned long long)total_rows,sat);
    }
    return 0;
 }
 void loop(){
    cpu_set_t cpuset;CPU_ZERO(&cpuset);CPU_SET(0,&cpuset);pthread_setaffinity_np(pthread_self(),sizeof(cpuset),&cpuset);
    std::unique_lock<std::mutex> guard(mutex);
    for(;;){
        cv.wait(guard,[&]{return quit || tasks[0].state==1 || tasks[1].state==1 || tasks[2].state==1;});
        if(quit)return;
        int which=tasks[0].state==1?0:(tasks[2].state==1?2:1);
        Task& w=tasks[which];guard.unlock();
        int rc=0;
        try{
            if(which==2){
                rc=trunk[w.layer].run_sync(w.batch,w.x,w.sc,w.y);
                if(rc==1)++zSat;
            }else{
                auto& n=which?hot[w.layer]:shared[w.layer];
                for(int i=0;i<w.batch;i+=n.width){
                    rc=run(n,std::min(n.width,w.batch-i),w.x+i*K,w.sc+i*32,w.y+i*1024);
                    if(rc)break;
                }
            }
        }catch(const std::exception&e){fprintf(stderr,"[tri] NPU %s\n",e.what());rc=-1;}
        guard.lock();w.rc=rc;w.state=2;done_flag[which].store(1,std::memory_order_release);cv.notify_all();
    }
 }
 int start(int t,int layer,int B,const void*x,const float*s){
    if(B<1 || B>(t==1?4:(t==2?8:16)) || layer<0 || layer>=40)return -1;
    std::lock_guard<std::mutex> guard(mutex);
    auto& w=tasks[t];if(w.state)return -1;
    done_flag[t].store(0,std::memory_order_relaxed);
    memcpy(w.x,x,K*B);memcpy(w.sc,s,B*32*sizeof(float));
    w.layer=layer;w.batch=B;w.state=1;cv.notify_one();return 0;
 }
 int end(int t,int layer,int B,float*out){
    std::unique_lock<std::mutex> guard(mutex);
    auto& w=tasks[t];if(!w.state || w.layer!=layer || w.batch!=B)return -1;
    cv.wait(guard,[&]{return w.state==2;});
    if(!w.rc){memcpy(out,w.y,1024*B*sizeof(float));if(t==1)++nHot;else if(t==2)++nTrunk;else ++nShared;}
    done_flag[t].store(0,std::memory_order_relaxed);
    w.state=0;return w.rc;
 }
 void open(const std::string& dir,const uint16_t*const* r,const uint8_t*const*g,const uint8_t*const*u,int flags){
    if(flags&1){try{gpu.init(r,256);gpu_thread=std::thread([this]{gpu_serve();});mask|=1;}catch(const std::exception& e){fprintf(stderr,"[tri] GPU unavailable %s\n",e.what());}}
    if(!(flags&2))return;
    std::ifstream s(dir+"/manifest"),h(dir+"/aux");
    if(!s || !h)throw std::runtime_error("missing i8 manifest/aux in "+dir);
    CK(vip_init());vip.active=true;
    for(int i=0;i<40;++i){
        std::string gh,uh,sh,hh;
        int a=-1,b=-1;s>>a>>gh>>uh>>sh;h>>b>>eids[i]>>bits[i]>>coldHash[i]>>hh;
        if(i!=a||i!=b||!g[i]||!u[i]||digest(g[i],1048576)!=gh||digest(u[i],1048576)!=uh||
           eids[i]<0||eids[i]>=256||bits[i]<2||bits[i]>4)throw std::runtime_error("layer signature");
        residual[i][0]=(const int8_t*)g[i];residual[i][1]=(const int8_t*)u[i];
        char name[56];snprintf(name,sizeof(name),"/layer_%02d.nb",i);verify(dir+name,sh);shared[i].init((dir+name).c_str(),1024,8);
        snprintf(name,sizeof(name),"/hot%02d.nb",i);verify(dir+name,hh);hot[i].init((dir+name).c_str(),1024,4);
    }
    std::string mh,ph;h>>hidHash>>embHash>>mh>>ph;
    std::string mtp_path = dir + "/../../accel/hidden2048.nb";
    std::ifstream tf(mtp_path);
    if(tf.good()){
        tf.close();
        mtp16.init(mtp_path.c_str());
    }
    thread=std::thread([this]{loop();});
    mask|=2;
    fprintf(stderr,"[tri] v3 loaded 40+40 INT8 + DFP16 MTP(%d); async cpu0 GPU router\n",int(mtp16.ready));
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
        verify(file,n);
        trunk[i].init(file.c_str());
    }
    fprintf(stderr,"[tri] 30 GDN trunk slices verified and loaded (async cpu0)\n");
    return 1;
 }
 int bind(const uint16_t* hid,const uint16_t* emb,int* dst){
    if((mask&3)!=3 || !hid||!emb||digest(hid,8388608)!=hidHash||digest(emb,8388608)!=embHash)return -1;
    std::copy_n(eids,40,dst);return 0;
 }
 ~Runtime(){
    if(gpu_thread.joinable()){{std::lock_guard<std::mutex> l(gmu);g_stop=true;gcv.notify_all();}gpu_thread.join();}
    if(thread.joinable()){{std::lock_guard<std::mutex> l(mutex);quit=true;cv.notify_all();}thread.join();}
    fprintf(stderr,"[tri] GPU=%d shared=%d hot=%d trunk=%d(zSat=%d) mtp16=%d clipped=%d\n",nRoute,nShared,nHot,nTrunk,zSat,nMtp,sat);
 }
};
}
extern "C" void* plan_open(const char*dir,const uint16_t*const*r,const uint8_t*const*g,const uint8_t*const*u,int*flags){
 try{auto a=std::make_unique<Runtime>();a->open(dir,r,g,u,*flags);*flags=a->mask;return a->mask?a.release():nullptr;}
 catch(const std::exception& e){fprintf(stderr,"[tri] init failed %s\n",e.what());*flags=0;return nullptr;}
}
extern "C" void plan_close(void* p){delete (Runtime*)p;}
extern "C" int plan_wide(){return 8;}
extern "C" int plan_gate_limit(void*){return 16;}
extern "C" int tri_bind(void*p,const uint16_t*h,const uint16_t*e,int*ids){
 try{return ((Runtime*)p)->bind(h,e,ids);}catch(...){return -1;}
}
extern "C" float* tri_map(void* p,int n){
 try{auto& a=*(Runtime*)p; return n ? a.gpu_recv_ptr(n) : a.gpu_input_ptr();}
 catch(const std::exception& e){fprintf(stderr,"[tri] map(%d) %s\n",n,e.what()); return nullptr;}
}
extern "C" int tri_ready(void*p,int which){
 return (which==0||which==1)?((Runtime*)p)->done_flag[which].load(std::memory_order_acquire):0;
}
extern "C" int plan_trunk(void* p,const char* root,const uint8_t*const* codes,const uint8_t* lut){
 try{return ((Runtime*)p)->init_trunk(root,codes,lut);}
 catch(const std::exception& e){fprintf(stderr,"[tri] trunk disabled %s\n",e.what());return 0;}
}
extern "C" int plan_dispatch(void*p,int op,int i,int B,const void*x,const float*sc,float*y){
 auto& a=*(Runtime*)p;
 try{
  switch(op){
  case 0:a.gpu_send(i,(const float*)x,B);return 0;
  case 1:a.gpu_recv(y,B);return 0;
  case 2:case 6:return a.start(op==6,i,B,x,sc);
  case 3:case 7:return a.end(op==7,i,B,y);
  case 4:return a.start(2,i,B,x,sc);
  case 5:return a.end(2,i,B,y);
  case 9:return i>=0&&i<40&&B==a.bits[i]&&digest(x,262144*B)==a.coldHash[i]?0:1;
  case 10:if(!a.mtp16.ready)return -1;a.mtp16.start((const float*)x);return 0;
  case 11:{bool ok=a.mtp16.wait(y);if(ok)++a.nMtp;return ok?0:1;}
  }
 }catch(const std::exception&e){fprintf(stderr,"[tri] op=%d layer=%d %s\n",op,i,e.what());}
 return -1;
}
