// Standalone CUDA 12.8 exercise. GPU execution required; no throughput claim.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CUDA(call) do { cudaError_t e=(call); if(e != cudaSuccess) { \
    std::cerr << __FILE__ << ':' << __LINE__ << " " << #call << ": " \
              << cudaGetErrorString(e) << '\n'; std::exit(1); } } while(0)

__global__ void copy_stride(const float* in, float* out, int n, int stride, int offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[offset + i * stride];
}

// All 32 lanes execute each collective; invalid elements contribute zero.
__global__ void warp_sum(const int* in, int* out, int n) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x, lane=threadIdx.x&31;
    int v=idx<n ? in[idx] : 0;
    for(int delta=16;delta>0;delta/=2) v += __shfl_down_sync(0xffffffffu,v,delta);
    if(lane==0) out[idx/32] = v;
}

// Unordered compaction. Capacity is n; consumers wait for kernel completion.
__global__ void compact(const int* in, int* out, int* count, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, lane=threadIdx.x&31;
    bool keep=i<n && in[i]%3==0;
    unsigned mask=__ballot_sync(0xffffffffu,keep);
    if (keep) {
        int leader=__ffs(mask)-1;
        int base=0;
        if(lane==leader) base=atomicAdd(count,__popc(mask));
        base=__shfl_sync(mask,base,leader);
        int rank=__popc(mask & ((1u<<lane)-1u));
        out[base+rank]=in[i];
    }
}

__host__ __device__ unsigned do_work(unsigned i) {
    unsigned v=i;
    for(unsigned k=0;k<1+(i%13)*7;k++) v=v*1664525u+1013904223u;
    return v; // unsigned arithmetic deliberately wraps in both implementations.
}

// Finite queue; no global barrier or spin, no indefinite producer/consumer.
__global__ void queue_work(unsigned* out, unsigned* next, unsigned n) {
    for(;;) {
        unsigned i=atomicAdd(next,1u);
        if(i>=n) break;
        out[i]=do_work(i);
    }
}

__global__ void static_work(unsigned* out, unsigned n) {
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)
        out[i]=do_work(i);
}

template<class T> T* device(size_t count) {
    T* p=nullptr;
    CUDA(cudaMalloc(reinterpret_cast<void**>(&p),count*sizeof(T)));
    return p;
}

static void finish() { CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize()); }
static void require(bool ok,const char* why) { if(!ok){std::cerr<<why<<'\n';std::exit(2);} }

int main() {
    int dev=0;
    CUDA(cudaGetDevice(&dev));
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p,dev));
    std::cout << "device=" << p.name << " sm=" << p.major << '.' << p.minor << '\n';
    cudaFuncAttributes attr{};
    CUDA(cudaFuncGetAttributes(&attr,copy_stride));
    int active=0;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,copy_stride,128,0));
    std::cout << "copy_stride regs=" << attr.numRegs << " local=" << attr.localSizeBytes
              << " active_blocks_128=" << active << '\n';
    const int n=1025;
    std::vector<float> f(n*8+1), copied(n);
    for(size_t i=0;i<f.size();i++) f[i]=static_cast<float>(i);
    auto d_f=device<float>(f.size()), d_c=device<float>(n);
    CUDA(cudaMemcpy(d_f,f.data(),f.size()*sizeof(float),cudaMemcpyHostToDevice));
    for(int stride : {1,2,8}) for(int offset : {0,1}) {
        copy_stride<<<(n+127)/128,128>>>(d_f,d_c,n,stride,offset);
        finish();
        CUDA(cudaMemcpy(copied.data(),d_c,n*sizeof(float),cudaMemcpyDeviceToHost));
        for(int i=0;i<n;i++) require(copied[i]==f[offset+i*stride],"stride mismatch");
    }
    CUDA(cudaFree(d_f));CUDA(cudaFree(d_c));
    for(int m : {1,31,32,33,65,1025}) {
        // Warp-aligned blocks; padded invalid elements never dereference input.
        int blocks=(m+127)/128, warps=blocks*4;
        std::vector<int> input(m), sums(warps), compacted(m), expected;
        for(int i=0;i<m;i++) {input[i]=i+1;if(input[i]%3==0) expected.push_back(input[i]);}
        auto d_in=device<int>(m),d_sum=device<int>(warps),d_out=device<int>(m),d_count=device<int>(1);
        CUDA(cudaMemcpy(d_in,input.data(),m*sizeof(int),cudaMemcpyHostToDevice));
        CUDA(cudaMemset(d_count,0,sizeof(int)));
        warp_sum<<<blocks,128>>>(d_in,d_sum,m); finish();
        CUDA(cudaMemcpy(sums.data(),d_sum,warps*sizeof(int),cudaMemcpyDeviceToHost));
        for(int w=0;w<warps;w++) {
            int reference=0; for(int i=w*32;i<std::min(m,(w+1)*32);i++) reference+=input[i];
            require(sums[w]==reference,"warp sum mismatch");
        }
        compact<<<blocks,128>>>(d_in,d_out,d_count,m);finish();
        int count=0;CUDA(cudaMemcpy(&count,d_count,sizeof(int),cudaMemcpyDeviceToHost));
        require(count==static_cast<int>(expected.size()),"compaction count mismatch");
        if(count) CUDA(cudaMemcpy(compacted.data(),d_out,count*sizeof(int),cudaMemcpyDeviceToHost));
        compacted.resize(count);std::sort(compacted.begin(),compacted.end());
        require(compacted==expected,"compaction content mismatch");
        CUDA(cudaFree(d_in));CUDA(cudaFree(d_sum));CUDA(cudaFree(d_out));CUDA(cudaFree(d_count));
    }
    std::vector<unsigned> q(n),s(n);auto d_q=device<unsigned>(n),d_s=device<unsigned>(n),d_next=device<unsigned>(1);
    CUDA(cudaMemset(d_next,0,sizeof(unsigned)));
    queue_work<<<2,128>>>(d_q,d_next,n);finish();static_work<<<2,128>>>(d_s,n);finish();
    CUDA(cudaMemcpy(q.data(),d_q,n*sizeof(unsigned),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(s.data(),d_s,n*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for(unsigned i=0;i<static_cast<unsigned>(n);i++) require(q[i]==s[i] && q[i]==do_work(i),"queue mismatch");
    CUDA(cudaFree(d_q));CUDA(cudaFree(d_s));CUDA(cudaFree(d_next));
    std::cout << "PASS: stride/warp-sum/compaction/finite-queue correctness on this device\n";
}
