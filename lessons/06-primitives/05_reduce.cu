#include "lab.cuh"
#include <numeric>
constexpr int B=256;
__global__ void reduce(const float*x,float*partials,int n){
 __shared__ float s[B];unsigned t=threadIdx.x;
 int i=blockIdx.x*blockDim.x+t;
 float v=0;for(;i<n;i+=gridDim.x*blockDim.x)v+=x[i];
 s[t]=v;__syncthreads();
 for(unsigned stride=B/2;stride;stride/=2){if(t<stride)s[t]+=s[t+stride];__syncthreads();}
 if(t==0)partials[blockIdx.x]=s[0];
}
int main(){for(int n:{1,31,256,257,200003}){
 std::vector<float>x(n);for(int i=0;i<n;++i)x[i]=float(i%13-6);
 int blocks=std::min(divup(n,B),128);Device<float>a(n),p(blocks),out(1);a.from(x);
 auto run=[&]{reduce<<<blocks,B>>>(a.p,p.p,n);reduce<<<1,B>>>(p.p,out.p,blocks);};
 run();auto s=out.to();require(s[0]==std::accumulate(x.begin(),x.end(),0.0f),"reduce");
 printf("n=%d sum=%g kernel-pair %.5f ms\n",n,s[0],time_ms(run));}}
