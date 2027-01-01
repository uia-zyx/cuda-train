#include "lab.cuh"
#include <cstdint>
__global__ void quant(const float*x,int8_t*q,float scale,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int v=__float2int_rn(x[i]/scale);q[i]=(int8_t)max(-127,min(127,v));}}
__global__ void dequant(const int8_t*q,float*y,float scale,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=float(q[i])*scale;}
int main(){int n=2033;std::vector<float>x(n);float mx=0;for(int i=0;i<n;++i){x[i]=float(i%193-96)/13;mx=std::max(mx,std::abs(x[i]));}float s=mx/127;
 Device<float>a(n),y(n);Device<int8_t>q(n);a.from(x);quant<<<divup(n,256),256>>>(a.p,q.p,s,n);dequant<<<divup(n,256),256>>>(q.p,y.p,s,n);
 CUDA(cudaGetLastError());auto h=y.to();require(h.size()==x.size(),"quant shape");float err=0;for(int i=0;i<n;++i){require(std::isfinite(h[i]),"finite");err=std::max(err,std::abs(h[i]-x[i]));}
 require(err<=s/2+1e-5,"quant error bound");printf("weight storage 4:1 (scale overhead excluded); max error %g, scale %g\n",err,s);}
