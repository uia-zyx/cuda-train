#include "lab.cuh"
__global__ void add(const float*a,const float*b,float*c,int n){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)c[i]=a[i]+b[i];
}
int main(){gpu_info();for(int n:{1,33,257,1000003}){
 std::vector<float>a(n),b(n),ref(n);for(int i=0;i<n;++i){a[i]=float(i%19)-3;b[i]=float(i%7);ref[i]=a[i]+b[i];}
 Device<float>x(n),y(n),z(n);x.from(a);y.from(b);
 auto go=[&]{add<<<std::min(divup(n,256),1024),256>>>(x.p,y.p,z.p,n);};
 go();CUDA(cudaGetLastError());check_close(z.to(),ref);
 float ms=time_ms(go);printf("n=%d kernel %.5f ms; effective bandwidth %.3f GB/s\n",n,ms,12.0*n/(ms*1e6));
 }puts("Vector PASS");}
