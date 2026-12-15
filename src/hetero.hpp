#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
namespace lamq {
struct MtpFusion {
 using Open=void* (*)(const uint16_t*,int,int,const char*);
 using Start=int (*)(void*,const float*,const float*,float*);
 using Done=int (*)(void*,float*);
 using Close=void (*)(void*);
 using ZStart=int (*)(void*,int,const float*,int);
 using ZFinish=int (*)(void*,float*,int,const uint16_t*,float);
 void *lib=nullptr,*obj=nullptr;
 Start start{};Done done{};Close close{};ZStart zstart{};ZFinish zfinish{};
 int gpu=0,npu=0,ok=0,fallback=0;bool disabled=false;
 std::vector<float> ecache;
 std::vector<float> xcache;
 uint64_t hits=0,misses=0; int gpucalls=0,npucalls=0,zcalls=0;
 bool cache=false;
 bool allowed=false;
 bool z=false;
 MtpFusion(const uint16_t* weights){
  const char* path=std::getenv("LAMQ_MTP_PLUGIN");
  if(!path||!*path)return;
  const char* net=std::getenv("LAMQ_MTP_NET");
  if(!net)return;
  gpu=std::clamp(std::getenv("LAMQ_GR")?atoi(std::getenv("LAMQ_GR")):128,0,2048);
  npu=std::clamp(std::getenv("LAMQ_NR")?atoi(std::getenv("LAMQ_NR")):2048,0,2048);
  lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);
  if(!lib){fprintf(stderr,"[fusion] cpu fallback, dlopen: %s\n",dlerror());return;}
  auto open=(Open)dlsym(lib,"fusion_open");start=(Start)dlsym(lib,"fusion_start");done=(Done)dlsym(lib,"fusion_done");close=(Close)dlsym(lib,"fusion_close");
  zstart=(ZStart)dlsym(lib,"fusion_z_start");zfinish=(ZFinish)dlsym(lib,"fusion_z_done");
  if(!open||!start||!done||!close)return;
  // VIPLite prints its version to stdout. Keep the daemon line protocol clean.
  fflush(stdout);int save=dup(STDOUT_FILENO);if(save<0)return;
  if(dup2(STDERR_FILENO,STDOUT_FILENO)<0){::close(save);return;}
  obj=open(weights,gpu,npu,net);
  fflush(stdout);if(dup2(save,STDOUT_FILENO)<0)std::abort();::close(save);
  allowed=(obj!=nullptr);
  z=allowed&&zstart&&zfinish&&std::getenv("LAMQ_Z_DIR");
  cache=allowed&&!std::getenv("LAMQ_NO_FC_CACHE");
  if(cache){ecache.resize(256*2048);xcache.resize(256*2048);}
 }
 int index(const float*x){
  uint32_t a[4];memcpy(a,x,16);return (a[0]^(a[1]>>8)^(a[2]>>16)^a[3])&255;
 }
 template <typename CPU>
 void project(const float* en,const float* hn,float* e,float* h, CPU cpu){
  int pos=0;
  if(cache){
   pos=index(en)*2048;
   if(!memcmp(xcache.data()+pos,en,8192)){
    memcpy(e,ecache.data()+pos,8192);hits++;
    if(allowed&&!disabled&&npu>0){
     int result=-1;
     if(!start(obj,nullptr,hn,nullptr)){if(npu<2048)cpu(2048,npu);result=done(obj,h);if(result==0){ok++;npucalls++;return;}}
     if(result<0)disabled=true;
     fallback++;
    }
    cpu(2048,0);return;
   }
  }
  misses++;
  int status=-1;
  if(allowed&&!disabled&&!start(obj,en,hn,e)){
   if(std::min(gpu,npu)<2048)cpu(gpu,npu);
   status=done(obj,h);
  }
  if(status==0){ok++;gpucalls+=(gpu>0);npucalls+=(npu>0);if(ok==1 || ok%128==0)fprintf(stderr,"[fusion] completed=%d gpu_rows=%d npu_rows=%d cache_hits=%llu fallback=%d\n",ok,gpu,npu,(unsigned long long)hits,fallback);}
  else {if(status<0)disabled=true;fallback++;cpu(0,0);}
  if(cache){memcpy(xcache.data()+pos,en,8192);memcpy(ecache.data()+pos,e,8192);}
 }
 ~MtpFusion(){
  if(obj){fprintf(stderr,"[fusion] complete=%d hits=%llu misses=%llu fallback=%d\n",ok,(unsigned long long)hits,(unsigned long long)misses,fallback);close(obj);}
  if(lib)dlclose(lib);
 }
};
inline MtpFusion* fusion_instance=nullptr;
inline MtpFusion& active_fusion(const uint16_t* w){static MtpFusion f(w);fusion_instance=&f;return f;}
struct FusionStats {int gpu=0,npu=0,z=0,retry=0;};
inline FusionStats fusion_stats(){
 auto* f=fusion_instance; if(!f)return {};
 return {f->gpucalls,f->npucalls,f->zcalls,f->fallback};
}
inline int fusion_mode(){auto*f=fusion_instance;return f&&f->allowed&&!f->disabled?(f->gpu?3:2):0;}
}
