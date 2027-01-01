// Optional CUDA 12.8+, sm_86/sm_89; single GPU. No generated GPU measurements.
#include <cuda_runtime.h>
#include <cub/device/device_segmented_reduce.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(call) do { cudaError_t e=(call); if(e!=cudaSuccess) { \
 std::fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1); } } while(0)

template<class T> struct Buffer {
 T* p=nullptr;
 explicit Buffer(size_t n) { CUDA(cudaMalloc(&p, std::max<size_t>(1,n)*sizeof(T))); }
 ~Buffer() { if(p) cudaFree(p); }
 Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
 void upload(const std::vector<T>& a) { if(!a.empty()) CUDA(cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice)); }
 std::vector<T> download(size_t n) { std::vector<T> a(n); if(n) CUDA(cudaMemcpy(a.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return a; }
};

// Reference kernels: no performance claim. The first is intentionally serial per segment.
__global__ void segment_serial(const float* v,const int* offsets,float* out,int nr) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<nr) {
   float s=0; for(int j=offsets[i];j<offsets[i+1];++j) s+=v[j]; out[i]=s;
 }
}

// Global atomic histogram vs two-stage privatization: uniform/skewed inputs.
__global__ void hist_global(const int* keys,unsigned* out,int n) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n) atomicAdd(out+keys[i],1u);
}
__global__ void hist_private(const int* keys,unsigned* out,int n) {
 __shared__ unsigned counts[32];
 for(int b=threadIdx.x;b<32;b+=blockDim.x) counts[b]=0;
 __syncthreads();
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n) atomicAdd(counts+keys[i],1u);
 __syncthreads();
 for(int b=threadIdx.x;b<32;b+=blockDim.x)
   if(counts[b]) atomicAdd(out+b,counts[b]);
}

__global__ void add_stage(const float* x,const float* y,float* tmp,int n) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n) tmp[i]=x[i]+y[i];
}
__global__ void relu_stage(const float* tmp,const float* bias,float* out,int n) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n) out[i]=fmaxf(0.f,tmp[i]+bias[i]);
}
__global__ void fused_stage(const float* x,const float* y,const float* bias,float* out,int n) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i<n) out[i]=fmaxf(0.f,(x[i]+y[i])+bias[i]);
}

void check_segments() {
 std::vector<float> v(1003);
 for(size_t i=0;i<v.size();++i) v[i]=float(int(i%17)-8);
 std::vector<int> offsets={0,0,1,33,33,513,1003};
 int nr=int(offsets.size())-1; std::vector<float> ref(nr,0.f);
 for(int r=0;r<nr;++r) for(int j=offsets[r];j<offsets[r+1];++j) ref[r]+=v[j];
 Buffer<float> d_v(v.size()), d_out(nr); Buffer<int> d_off(offsets.size());
 d_v.upload(v); d_off.upload(offsets);
 segment_serial<<<1,32>>>(d_v.p,d_off.p,d_out.p,nr);
 CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
 if(d_out.download(nr)!=ref) throw std::runtime_error("serial segmented mismatch");
 size_t bytes=0;
 CUDA(cub::DeviceSegmentedReduce::Sum(nullptr,bytes,d_v.p,d_out.p,nr,d_off.p,d_off.p+1));
 Buffer<unsigned char> temp(bytes);
 CUDA(cub::DeviceSegmentedReduce::Sum(temp.p,bytes,d_v.p,d_out.p,nr,d_off.p,d_off.p+1));
 CUDA(cudaDeviceSynchronize());
 if(d_out.download(nr)!=ref) throw std::runtime_error("CUB segmented mismatch");
 std::puts("segmented: PASS (empty, tiny, long; exactly representable inputs)");
}
void check_hist(int n) {
 const int blocks=(n+255)/256;
 std::vector<int> keys(n); Buffer<int> d_keys(n); Buffer<unsigned> d_out(32);
 for(int mode=0;mode<2;++mode) {
   std::vector<unsigned> ref(32,0);
   for(int i=0;i<n;++i) { keys[i]=mode ? (i%10 ? 0 : i%32) : i%32; ++ref[keys[i]]; }
   d_keys.upload(keys);
   CUDA(cudaMemset(d_out.p,0,32*sizeof(unsigned)));
   hist_global<<<blocks,256>>>(d_keys.p,d_out.p,n);
   CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
   if(d_out.download(32)!=ref) throw std::runtime_error("global histogram mismatch");
   CUDA(cudaMemset(d_out.p,0,32*sizeof(unsigned)));
   hist_private<<<blocks,256>>>(d_keys.p,d_out.p,n);
   CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
   if(d_out.download(32)!=ref) throw std::runtime_error("private histogram mismatch");
 }
 std::puts("histogram: PASS (uniform and skewed)");
}
float median(std::vector<float> x) {
 std::sort(x.begin(),x.end()); return x[x.size()/2];
}
void fusion(int n,bool bench) {
 std::vector<float> x(n),y(n),bias(n),ref(n);
 for(int i=0;i<n;++i) {
   x[i]=float(i%37-18); y[i]=float(i%13-6); bias[i]=float(i%7-3);
   ref[i]=std::max(0.f,(x[i]+y[i])+bias[i]);
 }
 Buffer<float> dx(n),dy(n),db(n),tmp(n),out(n);
 dx.upload(x); dy.upload(y); db.upload(bias);
 int blocks=(n+255)/256;
 auto launch=[&](bool fused) {
   if(fused) fused_stage<<<blocks,256>>>(dx.p,dy.p,db.p,out.p,n);
   else {
     add_stage<<<blocks,256>>>(dx.p,dy.p,tmp.p,n);
     relu_stage<<<blocks,256>>>(tmp.p,db.p,out.p,n);
   }
   CUDA(cudaGetLastError());
 };
 for(bool fused:{false,true}) {
   launch(fused); CUDA(cudaDeviceSynchronize());
   if(out.download(n)!=ref) throw std::runtime_error("fused/unfused mismatch");
 }
 std::puts("fusion: PASS (exact integer-valued float inputs)");
 if(!bench) return;
 cudaEvent_t start,stop; CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
 for(int i=0;i<10;++i) { launch(false); launch(true); } CUDA(cudaDeviceSynchronize());
 std::vector<float> times[2];
 for(int i=0;i<31;++i) for(int j=0;j<2;++j) {
   int mode=(i+j)%2;
   CUDA(cudaEventRecord(start));
   for(int k=0;k<20;++k) launch(bool(mode));
   CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
   float ms=0; CUDA(cudaEventElapsedTime(&ms,start,stop)); times[mode].push_back(ms/20);
 }
 CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
 std::printf("device stream events, repeated warm input, n=%d, median over 31 groups of 20: split=%g ms fused=%g ms\n",n,median(times[0]),median(times[1]));
}
int main(int argc,char** argv) {
 try {
   // Optional positive N; bounded to keep allocations below ~25 MB by default/limit.
   int n=argc>1 ? std::stoi(argv[1]) : 262147;
   if(n<1 || n>1048576) throw std::runtime_error("N must be 1..1048576");
   int count=0; CUDA(cudaGetDeviceCount(&count));
   if(!count) throw std::runtime_error("no CUDA device");
   cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p,0));
   CUDA(cudaSetDevice(0));
   std::printf("device=%s sm_%d%d N=%d\n",p.name,p.major,p.minor,n);
   check_segments(); check_hist(n); fusion(n,false);
   if(argc>2 && std::string(argv[2])=="--bench") fusion(n,true);
   return 0;
 } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
