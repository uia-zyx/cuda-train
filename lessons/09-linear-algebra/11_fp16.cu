#include "lab.cuh"
#include <cuda_fp16.h>
#include <cublas_v2.h>
int main(){
 const int m=128,k=128,n=128;
 std::vector<__half>a(m*k),b(k*n);std::vector<float>ref(m*n);
 for(size_t i=0;i<a.size();++i)a[i]=__float2half(float(int(i%15)-7)/16);
 for(size_t i=0;i<b.size();++i)b[i]=__float2half(float(int(i%13)-6)/16);
 for(int i=0;i<m;++i)for(int j=0;j<n;++j)for(int z=0;z<k;++z)ref[i*n+j]+=__half2float(a[i*k+z])*__half2float(b[z*n+j]);
 Device<__half>x(a.size()),y(b.size());Device<float>z(ref.size());x.from(a);y.from(b);
 cublasHandle_t h;require(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"cublas");
 float alpha=1,beta=0;
 auto fn=[&]{require(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,y.p,CUDA_R_16F,n,x.p,CUDA_R_16F,k,&beta,z.p,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS,"gemmEx");};
 fn();check_close(z.to(),ref,1e-4f,1e-4f);
 printf("FP16 input, FP32 accumulation: %.5f ms. Tensor Core path requires profiler evidence.\n",time_ms(fn));require(cublasDestroy(h)==CUBLAS_STATUS_SUCCESS,"destroy");}
