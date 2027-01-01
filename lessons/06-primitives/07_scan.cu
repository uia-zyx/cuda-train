#include "lab.cuh"
#include <numeric>
// Hillis-Steele inclusive scan одного блока. Учебная реализация O(B log B),
// для произвольных массивов нужны scan блоков + прибавление префиксов или CUB.
constexpr int B=256;
__global__ void block_scan(const int*x,int*y,int n){
 __shared__ int s[B];int t=threadIdx.x;s[t]=t<n?x[t]:0;__syncthreads();
 for(int d=1;d<B;d*=2){int v=t>=d?s[t-d]:0;__syncthreads();s[t]+=v;__syncthreads();}
 if(t<n)y[t]=s[t];
}
int main(){for(int n:{1,17,255,256}){std::vector<int>x(n),ref(n);for(int i=0;i<n;++i)x[i]=i%5;std::inclusive_scan(x.begin(),x.end(),ref.begin());
 Device<int>a(n),b(n);a.from(x);block_scan<<<1,B>>>(a.p,b.p,n);CUDA(cudaGetLastError());require(b.to()==ref,"scan");}
 puts("One-block scan PASS");}
