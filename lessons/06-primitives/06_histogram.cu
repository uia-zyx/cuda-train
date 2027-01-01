#include "lab.cuh"
constexpr int K=32;
__global__ void hist_global(const int*x,int*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)atomicAdd(y+x[i],1);}
__global__ void hist_local(const int*x,int*y,int n){
 __shared__ int s[K];int t=threadIdx.x;if(t<K)s[t]=0;__syncthreads();
 int i=blockIdx.x*blockDim.x+t;if(i<n)atomicAdd(s+x[i],1);__syncthreads();if(t<K)atomicAdd(y+t,s[t]);
}
int main(){for(bool skew:{false,true}){
 int n=100003;std::vector<int>x(n),ref(K);for(int i=0;i<n;++i){x[i]=skew?0:(i*17)%K;++ref[x[i]];}
 Device<int>a(n),b(K);a.from(x);
 auto f=[&]{CUDA(cudaMemsetAsync(b.p,0,K*sizeof(int)));hist_global<<<divup(n,256),256>>>(a.p,b.p,n);};
 auto g=[&]{CUDA(cudaMemsetAsync(b.p,0,K*sizeof(int)));hist_local<<<divup(n,256),256>>>(a.p,b.p,n);};
 f();require(b.to()==ref,"global hist");g();require(b.to()==ref,"local hist");
 printf("skew=%d global %.5f ms shared %.5f ms (incl reset)\n",skew,time_ms(f),time_ms(g));}}
