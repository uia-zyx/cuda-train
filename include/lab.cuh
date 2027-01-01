#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <cstddef>
#include <utility>
#define CUDA(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  std::fprintf(stderr,"%s:%d: %s: %s\n",__FILE__,__LINE__,#call,cudaGetErrorString(e)); std::exit(1); } } while(0)
inline void require(bool condition,const char* msg) {
  if(!condition){std::fprintf(stderr,"FAIL: %s\n",msg);std::exit(2);}
}
inline int divup(int n,int d){return (n+d-1)/d;}
template<typename T> struct Device {
  T* p=nullptr; size_t n;
  explicit Device(size_t count):n(count){require(n>0,"empty allocation");CUDA(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
  ~Device(){ if(p) cudaFree(p); }
  Device(const Device&)=delete; Device& operator=(const Device&)=delete;
  void from(const std::vector<T>& x){require(x.size()==n,"wrong input size");CUDA(cudaMemcpy(p,x.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
  std::vector<T> to()const{std::vector<T> x(n);CUDA(cudaMemcpy(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return x;}
};
inline void check_close(const std::vector<float>& a,const std::vector<float>& b,float atol=1e-5f,float rtol=1e-5f){
 require(a.size()==b.size(),"shape mismatch");
 for(size_t i=0;i<a.size();++i) if(!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::abs(a[i]-b[i])>atol+rtol*std::abs(b[i])){
   std::fprintf(stderr,"mismatch at %zu: %.9g != %.9g\n",i,a[i],b[i]);std::exit(3);}
}
template<class F> float time_ms(F fn,int reps=30,cudaStream_t stream=0){
  require(reps>0,"reps");
  for(int i=0;i<5;++i) fn();
  CUDA(cudaGetLastError());CUDA(cudaStreamSynchronize(stream));
  cudaEvent_t a,b;CUDA(cudaEventCreate(&a));CUDA(cudaEventCreate(&b));
  CUDA(cudaEventRecord(a,stream));
  for(int i=0;i<reps;++i)fn();
  CUDA(cudaGetLastError());CUDA(cudaEventRecord(b,stream));CUDA(cudaEventSynchronize(b));
  float ms;CUDA(cudaEventElapsedTime(&ms,a,b));CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b));
  return ms/reps;
}
inline void gpu_info(){int dev;CUDA(cudaGetDevice(&dev));cudaDeviceProp p{};CUDA(cudaGetDeviceProperties(&p,dev));std::printf("GPU: %s, SM %d.%d, VRAM %.1f GiB\n",p.name,p.major,p.minor,double(p.totalGlobalMem)/(1ull<<30));}
