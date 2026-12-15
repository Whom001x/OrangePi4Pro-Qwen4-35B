// Offline OpenVX compiler. No model inference on the build host.
#include <VX/vx.h>
#include <VX/vx_khr_nn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define OK(x) do { vx_status st = (x); if (st != VX_SUCCESS) {fprintf(stderr,"failed %s: %d\n",#x,st);return 2;} } while(0)
static void VX_CALLBACK logcb(vx_context ctx, vx_reference r, vx_status st, const vx_char *msg){fprintf(stderr,"vx %d: %s\n",st,msg);}
int main(int argc,char**v){
 if(argc<7){fprintf(stderr,"Usage: mknbg width rows batch dtype(f16/i8/i16) out.nb static-weights-file|dynamic|test [shift]\n");return 1;}
 int K=atoi(v[1]),N=atoi(v[2]),B=atoi(v[3]);
 int fp=strcmp(v[4],"f16")==0, i8=strcmp(v[4],"i8")==0;
 int type=fp?VX_TYPE_FLOAT16:i8?VX_TYPE_INT8:VX_TYPE_INT16;
 int conv=getenv("USE_CONV")!=NULL;
 int dyn=!strcmp(v[6],"dynamic");
 int bytes=i8?1:2;
 int frac=fp?0:i8?6:10;
 int wfrac=fp?0:i8?6:getenv("ZPROJ")?10:14;
 int of=argc>7?atoi(v[7]):fp?0:i8?2:6;
 vx_context c=vxCreateContext();OK(vxGetStatus((vx_reference)c));vxRegisterLogCallback(c,logcb,vx_false_e);
 vx_graph g=vxCreateGraph(c);OK(vxGetStatus((vx_reference)g));
 vx_size id[2]={K,B},wd[2]={K,N},od[2]={N,B},zero[2]={0,0},ws[2]={bytes,bytes*K};
 vx_size ic[4]={B,1,K,1},wc[4]={1,1,K,N},oc[4]={B,1,N,1},zero4[4]={0},wsc[4]={bytes,bytes,bytes,bytes*K};
 vx_tensor x=vxCreateTensor(c,conv?4:2,conv?ic:id,type,frac),w=vxCreateTensor(c,conv?4:2,conv?wc:wd,type,wfrac),y=vxCreateTensor(c,conv?4:2,conv?oc:od,getenv("OUT16")?VX_TYPE_INT16:type,of);
 OK(vxGetStatus((vx_reference)x));OK(vxGetStatus((vx_reference)w));OK(vxGetStatus((vx_reference)y));
 vx_node n;
 if(dyn){
   vx_tensor_matrix_multiply_params_t p={vx_false_e,vx_true_e,vx_false_e};
   n=vxTensorMatrixMultiplyNode(g,x,w,NULL,&p,y);
 } else {
   size_t size=(size_t)K*N*bytes;void*data=malloc(size);
   if(!strcmp(v[6],"test")){for(int i=0;i<K*N;i++){if(fp)((uint16_t*)data)[i]=((i%5)?0x2c00:0xac00);else if(i8)((int8_t*)data)[i]=i%9-4;else ((int16_t*)data)[i]=i%97-48;}}
   else {FILE*in=fopen(v[6],"rb");if(!in||fread(data,1,size,in)!=size)return 3;fclose(in);}
   vx_enum life=VX_TENSOR_LIFE_TIME_STATIC;
   OK(vxSetTensorAttribute(w,VX_TENSOR_LIFETIME,&life,sizeof(life)));
   OK(vxCopyTensorPatch(w,conv?4:2,conv?zero4:zero,conv?wc:wd,conv?wsc:ws,data,VX_WRITE_ONLY,VX_MEMORY_TYPE_HOST));free(data);
   if(conv){
    vx_nn_convolution_params_t p={0,0,VX_CONVERT_POLICY_SATURATE,VX_ROUND_POLICY_TO_NEAREST_EVEN,VX_NN_DS_SIZE_ROUNDING_FLOOR,0,0};
    n=vxConvolutionLayer(g,x,w,NULL,&p,sizeof(p),y);
   }else n=vxFullyConnectedLayer(g,x,w,NULL,VX_CONVERT_POLICY_SATURATE,VX_ROUND_POLICY_TO_NEAREST_EVEN,y);
 }
 OK(vxGetStatus((vx_reference)n));vx_reference inputs[]={(vx_reference)x,(vx_reference)w},outputs[]={(vx_reference)y};
 OK(vxIdentifyGraphInputsAndOutputs(g,dyn?2:1,inputs,1,outputs));
 OK(vxVerifyGraph(g));vx_size size=0;
 OK(vxGenerateNBG(g,NULL,&size));if(size==0)return 6;void *buf=calloc(1,size);
 OK(vxGenerateNBG(g,buf,&size));FILE*o=fopen(v[5],"wb");if(!o||fwrite(buf,1,size,o)!=size)return 7;fclose(o);free(buf);
 printf("compiled %s %dx%d B%d %s bytes=%zu\n",v[5],K,N,B,v[4],(size_t)size);
 vxReleaseNode(&n);vxReleaseTensor(&x);vxReleaseTensor(&y);vxReleaseTensor(&w);vxReleaseGraph(&g);vxReleaseContext(&c);return 0;
}
