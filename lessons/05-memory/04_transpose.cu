#include "lab.cuh"
constexpr int T=32;
__global__ void naive(const float*x,float*y,int rows,int cols){
 int c=blockIdx.x*T+threadIdx.x,r=blockIdx.y*T+threadIdx.y;
 if(r<rows&&c<cols)y[c*rows+r]=x[r*cols+c];
}
// Плюс один столбец устраняет конфликт банков при транспонированном чтении.
__global__ void tiled(const float*x,float*y,int rows,int cols){
 __shared__ float s[T][T+1];
 int c=blockIdx.x*T+threadIdx.x,r=blockIdx.y*T+threadIdx.y;
 if(r<rows&&c<cols)s[threadIdx.y][threadIdx.x]=x[r*cols+c];
 __syncthreads();
 int rc=blockIdx.x*T+threadIdx.y,rr=blockIdx.y*T+threadIdx.x;
 if(rc<cols&&rr<rows)y[rc*rows+rr]=s[threadIdx.x][threadIdx.y];
}
int main(){for(auto dims:{std::pair<int,int>{37,65},std::pair<int,int>{1021,513}}){
 int r=dims.first,c=dims.second,n=r*c;std::vector<float>x(n),ref(n);
 for(int i=0;i<r;++i)for(int j=0;j<c;++j){x[i*c+j]=float((i*c+j)%137);ref[j*r+i]=x[i*c+j];}
 Device<float>a(n),b(n);a.from(x);dim3 threads(T,T),blocks(divup(c,T),divup(r,T));
 auto f=[&]{naive<<<blocks,threads>>>(a.p,b.p,r,c);};auto g=[&]{tiled<<<blocks,threads>>>(a.p,b.p,r,c);};
 f();check_close(b.to(),ref);g();check_close(b.to(),ref);
 printf("%dx%d naive %.5f ms tiled %.5f ms\n",r,c,time_ms(f),time_ms(g));}}
