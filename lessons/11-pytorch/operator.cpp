#include <ATen/ATen.h>
#include <torch/library.h>

at::Tensor scaled_relu_cpu(const at::Tensor& x,double a,double b){
 TORCH_CHECK(x.scalar_type()==at::kFloat && x.is_contiguous(),"contiguous FP32 required");
 return at::relu(x*a+b);
}
TORCH_LIBRARY(cuda_train,m){
 m.def("scaled_relu(Tensor x, float a, float b) -> Tensor");
}
TORCH_LIBRARY_IMPL(cuda_train,CPU,m){m.impl("scaled_relu",scaled_relu_cpu);}
