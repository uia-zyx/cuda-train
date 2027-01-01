#include "lab.cuh"
#include <cublas_v2.h>
constexpr int T=16;
__global__ void gemm_naive(const float*a,const float*b,float*c,int m,int k,int n){
 int x=blockIdx.x*T+threadIdx.x,y=blockIdx.y*T+threadIdx.y;
 if(y<m&&x<n){float s=0;for(int z=0;z<k;++z)s+=a[y*k+z]*b[z*n+x];c[y*n+x]=s;}
}
__global__ void gemm_tile(const float*a,const float*b,float*c,int m,int k,int n){
 __shared__ float as[T][T],bs[T][T];int x=blockIdx.x*T+threadIdx.x,y=blockIdx.y*T+threadIdx.y;float s=0;
 for(int z=0;z<k;z+=T){int ac=z+threadIdx.x,br=z+threadIdx.y;
 as[threadIdx.y][threadIdx.x]=(y<m&&ac<k)?a[y*k+ac]:0;
 bs[threadIdx.y][threadIdx.x]=(br<k&&x<n)?b[br*n+x]:0;
 __syncthreads();for(int i=0;i<T;++i)s+=as[threadIdx.y][i]*bs[i][threadIdx.x];__syncthreads();}
 if(y<m&&x<n)c[y*n+x]=s;
}
int main(){const int m=123,k=67,n=131;
 std::vector<float>a(m*k),b(k*n),ref(m*n);for(size_t i=0;i<a.size();++i)a[i]=float(int(i%9)-4)/8;
 for(size_t i=0;i<b.size();++i)b[i]=float(int(i%11)-5)/8;
 for(int i=0;i<m;++i)for(int j=0;j<n;++j)for(int p=0;p<k;++p)ref[i*n+j]+=a[i*k+p]*b[p*n+j];
 Device<float>x(a.size()),y(b.size()),z(ref.size());x.from(a);y.from(b);dim3 blocks(divup(n,T),divup(m,T)),threads(T,T);
 auto f=[&]{gemm_naive<<<blocks,threads>>>(x.p,y.p,z.p,m,k,n);};
 auto g=[&]{gemm_tile<<<blocks,threads>>>(x.p,y.p,z.p,m,k,n);};
 f();check_close(z.to(),ref);g();check_close(z.to(),ref);
 cublasHandle_t h;require(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"cublas create");
 float alpha=1,beta=0;
 // Row-major C=A B. cuBLAS трактует память как column-major: C^T=B^T A^T.
 auto lib=[&]{require(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,y.p,n,x.p,k,&beta,z.p,n)==CUBLAS_STATUS_SUCCESS,"sgemm");};
 lib();check_close(z.to(),ref,1e-4f,1e-4f);
 printf("naive %.5f ms tiled %.5f ms cublas %.5f ms\n",time_ms(f),time_ms(g),time_ms(lib));
 require(cublasDestroy(h)==CUBLAS_STATUS_SUCCESS,"destroy");}
