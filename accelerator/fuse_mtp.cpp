// Optional Orange Pi A733 MTP front-end. Model weights stay on this device.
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
namespace {
constexpr int K=2048, C=4;
using Clock=std::chrono::steady_clock;
static double micros(Clock::time_point t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();}
static void check(int status, const char* op){
 if(status)throw std::runtime_error(std::string(op)+" "+std::to_string(status));
}
#define CK(x) check((x),#x)
static const char* code=R"CLC(
__kernel void project(__global const ushort4*restrict w,__global const float4*restrict x,__global float*restrict y){
 const int r=get_group_id(0), lane=get_local_id(0);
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
 cl_mem weight{},x{},y{};cl_event done{};
 int n=0;
 void init(const uint16_t* w,int nr){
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
  weight=clCreateBuffer(context,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,n*K*2,(void*)w,&st);CK(st);
  x=clCreateBuffer(context,CL_MEM_READ_ONLY,K*4,nullptr,&st);CK(st);
  y=clCreateBuffer(context,CL_MEM_WRITE_ONLY,n*4,nullptr,&st);CK(st);
  CK(clSetKernelArg(kernel,0,sizeof(weight),&weight));CK(clSetKernelArg(kernel,1,sizeof(x),&x));CK(clSetKernelArg(kernel,2,sizeof(y),&y));
  fprintf(stderr,"[fusion] GPU %s embedding %d rows\n",name,n);
 }
 void start(const float* en,float* out){
  if(!n)return;
  const size_t global=n*32, local=32;
  CK(clEnqueueWriteBuffer(queue,x,CL_FALSE,0,K*4,en,0,nullptr,nullptr));
  CK(clEnqueueNDRangeKernel(queue,kernel,1,nullptr,&global,&local,0,nullptr,nullptr));
  CK(clEnqueueReadBuffer(queue,y,CL_FALSE,0,n*4,out,0,nullptr,&done));CK(clFlush(queue));
 }
 void wait(){if(done){int st=clWaitForEvents(1,&done);clReleaseEvent(done);done=nullptr;CK(st);}}
 ~GPU(){if(queue)clFinish(queue);if(done)clReleaseEvent(done);for(auto b:{weight,x,y})if(b)clReleaseMemObject(b);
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
  if(w==C){CK(vip_init());init_ok=true;}
  CK(vip_create_network(path,strlen(path)+1,VIP_CREATE_NETWORK_FROM_FILE,&net));
  uint32_t ms=1000; CK(vip_set_network(net,VIP_NETWORK_PROP_SET_TIME_OUT,&ms));
  CK(vip_prepare_network(net));ready=true;
  in=make(true,K);out=make(false,n);CK(vip_set_input(net,0,in));CK(vip_set_output(net,0,out));
  src=(int16_t*)vip_map_buffer(in);dst=(int16_t*)vip_map_buffer(out);
  if(!src||!dst)throw std::runtime_error("VIP map failed");
  if(w==C)fprintf(stderr,"[fusion] VIPLite hidden %d rows x 4, DFP16\n",n);
 }
 void start(const float* hn){
  if(!n)return;
  float32x4_t peak=vdupq_n_f32(0.f);
  for(int j=0;j<K*C;j+=4)peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(hn+j)));
  const float scale=14000.f/std::max(1e-6f,vmaxvq_f32(peak));inv=1.f/scale;
  for(int j=0;j<K;j+=4){
   int16x4x4_t a;
   for(int t=0;t<C;t++)a.val[t]=vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(hn+t*K+j),scale)));
   vst4_s16(src+j*C,a);
  }
  CK(vip_flush_buffer(in,VIP_BUFFER_OPER_TYPE_FLUSH));CK(vip_trigger_network(net));running=true;
 }
 bool wait(float* wide){
  if(!running)return true;
  int r=vip_wait_network(net);running=false;CK(r);CK(vip_flush_buffer(out,VIP_BUFFER_OPER_TYPE_INVALIDATE));
  int16x4_t maxv=vdup_n_s16(0);
  for(int j=0;j<n;j+=4){
   int16x4x4_t a=vld4_s16(dst+j*C);
   for(int t=0;t<C;t++){
    maxv=vmax_s16(maxv,vqabs_s16(a.val[t]));
    vst1q_f32(wide+t*K+j,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(a.val[t])),inv));
   }
  }
  return vmaxv_s16(maxv)<32767;
 }
 ~NPU(){if(running)vip_wait_network(net);if(src)vip_unmap_buffer(in);if(dst)vip_unmap_buffer(out);
 if(ready)vip_finish_network(net);if(net)vip_destroy_network(net);if(in)vip_destroy_buffer(in);if(out)vip_destroy_buffer(out);if(init_ok)vip_destroy();}
};
// Gated DeltaNet z projection. Same LM6 lookup values as the CPU. Only the
// already-quantized activation and the accumulated result are rounded to DFP.
struct ZBank {
 NPU graphs[40]; int current=-1;double scale[6]{};
 unsigned long runs=0,retries=0;double submit=0,wait=0;bool bad=false;
 void load(const char*dir){
  if(!dir)return;
  int count=0;int limit=std::clamp(getenv("LAMQ_Z_COUNT")?atoi(getenv("LAMQ_Z_COUNT")):30,0,30);
  for(int i=0;i<40 && count<limit;i++){
   if(i%4==3)continue;
   char path[1024];snprintf(path,sizeof(path),"%s/z%02d.nb",dir,i);
   graphs[i].init(path,4096,6);++count;
  }
  fprintf(stderr,"[zproj] ready layers=%d\n",count);
 }
 int start(int i,const float*x,int B){
  if(i<0||i>=40||B<1||B>6||bad||!graphs[i].ready||current!=-1)return -1;
  NPU&g=graphs[i];auto t=Clock::now();
  const float mscale=9000.f;
  for(int t=0;t<B;t++){
   auto v=vdupq_n_f32(0);
   for(int j=0;j<K;j+=4)v=vmaxq_f32(v,vabsq_f32(vld1q_f32(x+t*K+j)));
   float mul=mscale/std::max(1e-10f,vmaxvq_f32(v));scale[t]=1024.f/mul;
   for(int j=0;j<K;j+=4){
    auto a=vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+t*K+j),mul)));
    g.src[6*j+t]=vget_lane_s16(a,0);g.src[6*j+6+t]=vget_lane_s16(a,1);
    g.src[6*j+12+t]=vget_lane_s16(a,2);g.src[6*j+18+t]=vget_lane_s16(a,3);
   }
  }
  CK(vip_flush_buffer(g.in,VIP_BUFFER_OPER_TYPE_FLUSH));CK(vip_trigger_network(g.net));g.running=true; current=i;
  submit+=micros(t);return 0;
 }
 int done(float*y,int B,const uint16_t*sc,float fac){
  if(current<0)return -1;
  auto t=Clock::now();auto&g=graphs[current];current=-1;
  int r=vip_wait_network(g.net);g.running=false;CK(r);CK(vip_flush_buffer(g.out,VIP_BUFFER_OPER_TYPE_INVALIDATE));
  int maxv=0;float s[6];for(int j=0;j<B;j++)s[j]=scale[j]*fac;
  for(int row=0;row<4096;row++){
   __fp16 mult;memcpy(&mult,sc+row,2);
   for(int j=0;j<B;j++){int v=g.dst[row*6+j];maxv=std::max(maxv,std::abs(v));y[j*4096+row]=float(v)*float(mult)*s[j];}
  }
  runs++;wait+=micros(t);bool retry=maxv>=32767;retries+=retry;
  if(runs==1||runs%600==0)fprintf(stderr,"[zproj] runs=%lu submit=%.2fus wait=%.2fus retry=%lu\n",runs,submit/runs,wait/runs,retries);
  return retry;
 }
 ~ZBank(){if(runs)fprintf(stderr,"[zproj] total=%lu retries=%lu submit=%.1f wait=%.1f us\n",runs,retries,submit/runs,wait/runs);}
};

struct Fusion {
 GPU g;NPU n;ZBank z;int calls=0;bool bad=false;long sat=0;double submit=0,stall=0,total=0;Clock::time_point t;
 ~Fusion(){if(calls)fprintf(stderr,"[fusion] calls=%d sat=%ld submit=%.1fus stall=%.1fus total=%.1fus\n",calls,sat,submit/calls,stall/calls,total/calls);}
};
}
extern "C" void* fusion_open(const uint16_t* emb,int gpu_rows,int npu_rows,const char* path){
 try{
  if(gpu_rows<0||gpu_rows>K||npu_rows<0||npu_rows>K||npu_rows%4)return nullptr;
  auto f=std::make_unique<Fusion>();f->g.init(emb,gpu_rows);f->n.init(path,npu_rows);if(npu_rows)f->z.load(std::getenv("LAMQ_Z_DIR"));return f.release();
 }catch(const std::exception&e){fprintf(stderr,"[fusion] disabled: %s\n",e.what());return nullptr;}
}
extern "C" int fusion_start(void* ptr,const float* en,const float* hn,float* fe){
 auto&f=*(Fusion*)ptr; if(f.bad)return -1;
 try {f.t=Clock::now();f.n.start(hn);if(en)f.g.start(en,fe);f.submit+=micros(f.t);return 0;}
 catch(const std::exception&e){fprintf(stderr,"[fusion] submit: %s\n",e.what());f.bad=true;if(f.g.queue)clFinish(f.g.queue);return -1;}
}
extern "C" int fusion_done(void* ptr,float* wide){
 auto&f=*(Fusion*)ptr;auto t=Clock::now();
 try {f.g.wait();bool good=f.n.wait(wide); f.calls++; f.stall+=micros(t);f.total+=micros(f.t);if(!good)++f.sat;return good?0:1;}
 catch(const std::exception&e){fprintf(stderr,"[fusion] wait: %s\n",e.what());f.bad=true;if(f.g.queue)clFinish(f.g.queue);return -1;}
}

extern "C" int fusion_z_start(void*ptr,int layer,const float*x,int B){
 auto& f=*(Fusion*)ptr;
 try{return f.z.start(layer,x,B);}catch(const std::exception&e){fprintf(stderr,"[zproj] cpu fallback: %s\n",e.what());f.z.bad=true;return -1;}
}
extern "C" int fusion_z_done(void*ptr,float*y,int B,const uint16_t*sc,float lut_scale){
 auto& f=*(Fusion*)ptr;
 try{return f.z.done(y,B,sc,lut_scale);}catch(const std::exception&e){fprintf(stderr,"[zproj] cpu fallback: %s\n",e.what());f.z.bad=true;return -1;}
}

extern "C" void fusion_close(void* ptr){delete (Fusion*)ptr;}
