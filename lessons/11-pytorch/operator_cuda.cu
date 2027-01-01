#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <algorithm>
#include <cuda_runtime.h>

__global__ void scaled_relu_kernel(const float*x,float*y,int64_t n,float a,float b){
 for(int64_t i=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=static_cast<int64_t>(gridDim.x)*blockDim.x)y[i]=fmaxf(x[i]*a+b,0.0f);
}
at::Tensor scaled_relu_cuda(const at::Tensor& x,double a,double b){
 TORCH_CHECK(x.scalar_type()==at::kFloat && x.is_contiguous(),"contiguous FP32 required");
 const c10::cuda::CUDAGuard guard(x.device());
 auto y=at::empty_like(x); auto n=x.numel();
 if(n){int blocks=static_cast<int>(std::min<int64_t>((n+255)/256,4096));
 scaled_relu_kernel<<<blocks,256,0,at::cuda::getCurrentCUDAStream(x.get_device())>>>(x.const_data_ptr<float>(),y.mutable_data_ptr<float>(),n,static_cast<float>(a),static_cast<float>(b));
 C10_CUDA_KERNEL_LAUNCH_CHECK();}
 return y;
}
TORCH_LIBRARY_IMPL(cuda_train,CUDA,m){m.impl("scaled_relu",scaled_relu_cuda);}
