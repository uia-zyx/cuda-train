#include "lab.cuh"
__global__ void index_kernel(int* y,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)y[i]=i;
}
int main(){gpu_info();for(int n:{1,31,32,33,255,256,257,10003}){
 Device<int> y(n); index_kernel<<<divup(n,128),128>>>(y.p,n); CUDA(cudaGetLastError());
 auto h=y.to();for(int i=0;i<n;++i)require(h[i]==i,"index");}
 puts("Index tests PASS");}
