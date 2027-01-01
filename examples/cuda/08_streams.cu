#include "lab.cuh"
#include <chrono>
__global__ void twice(float*x,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[i]*=2;}
int main(){
 constexpr int N=100003, S=2;float* h[S];cudaStream_t streams[S];float*d[S];
 for(int s=0;s<S;++s){CUDA(cudaMallocHost(reinterpret_cast<void**>(&h[s]),N*sizeof(float)));CUDA(cudaMalloc(reinterpret_cast<void**>(&d[s]),N*sizeof(float)));
 CUDA(cudaStreamCreateWithFlags(&streams[s],cudaStreamNonBlocking));for(int i=0;i<N;++i)h[s][i]=float(i%13);}
 auto start=std::chrono::steady_clock::now();
 for(int s=0;s<S;++s){CUDA(cudaMemcpyAsync(d[s],h[s],N*sizeof(float),cudaMemcpyHostToDevice,streams[s]));
 twice<<<divup(N,256),256,0,streams[s]>>>(d[s],N);CUDA(cudaGetLastError());
 CUDA(cudaMemcpyAsync(h[s],d[s],N*sizeof(float),cudaMemcpyDeviceToHost,streams[s]));}
 for(int s=0;s<S;++s)CUDA(cudaStreamSynchronize(streams[s]));
 auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 for(int s=0;s<S;++s){for(int i=0;i<N;++i)require(h[s][i]==2.0f*(i%13),"stream");CUDA(cudaStreamDestroy(streams[s]));CUDA(cudaFree(d[s]));CUDA(cudaFreeHost(h[s]));}
 printf("Two streams end-to-end %.5f ms (no claim of overlap without trace)\n",elapsed);}
