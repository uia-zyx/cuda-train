#include "lab.cuh"
__global__ void mul(const float*x,float*t,int n,float a){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)t[i]=a*x[i];}
__global__ void bias_relu(const float*t,float*y,int n,float b){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=fmaxf(t[i]+b,0.0f);}
__global__ void fused(const float*x,float*y,int n,float a,float b){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=fmaxf(a*x[i]+b,0.0f);}
int main(){int n=1000003;std::vector<float>x(n),ref(n);for(int i=0;i<n;++i){x[i]=float(i%23-11);ref[i]=std::max(2.0f*x[i]+1.0f,0.0f);}
 Device<float>a(n),t(n),y(n);a.from(x);
 auto base=[&]{mul<<<divup(n,256),256>>>(a.p,t.p,n,2.0f);bias_relu<<<divup(n,256),256>>>(t.p,y.p,n,1.0f);};
 auto opt=[&]{fused<<<divup(n,256),256>>>(a.p,y.p,n,2.0f,1.0f);};
 base();check_close(y.to(),ref);opt();check_close(y.to(),ref);
 printf("baseline %.5f ms, fused %.5f ms\n",time_ms(base),time_ms(opt));}
