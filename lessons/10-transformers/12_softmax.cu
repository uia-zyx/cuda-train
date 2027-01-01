#include "lab.cuh"
#include <numeric>
constexpr int B=256;
__global__ void softmax(const float*x,float*y,int cols){
 __shared__ float s[B];int t=threadIdx.x,r=blockIdx.x;
 float vmax=-CUDART_INF_F;for(int j=t;j<cols;j+=B)vmax=fmaxf(vmax,x[r*cols+j]);s[t]=vmax;__syncthreads();
 for(int d=B/2;d;d/=2){if(t<d)s[t]=fmaxf(s[t],s[t+d]);__syncthreads();}
 float maxv=s[0],sum=0;__syncthreads(); // все прочитали max до повторного использования s
 for(int j=t;j<cols;j+=B)sum+=expf(x[r*cols+j]-maxv);s[t]=sum;__syncthreads();
 for(int d=B/2;d;d/=2){if(t<d)s[t]+=s[t+d];__syncthreads();}
 for(int j=t;j<cols;j+=B)y[r*cols+j]=expf(x[r*cols+j]-maxv)/s[0];
}
int main(){for(int c:{1,33,513,1027}){
 int r=7;std::vector<float>x(r*c),ref(r*c);for(int i=0;i<r*c;++i)x[i]=float(i%41-20)*5+1000;
 for(int i=0;i<r;++i){auto beg=x.begin()+i*c;float m=*std::max_element(beg,beg+c);double s=0;for(int j=0;j<c;++j)s+=std::exp(double(x[i*c+j]-m));for(int j=0;j<c;++j)ref[i*c+j]=float(std::exp(double(x[i*c+j]-m))/s);}
 Device<float>a(x.size()),b(x.size());a.from(x);auto f=[&]{softmax<<<r,B>>>(a.p,b.p,c);};f();auto y=b.to();check_close(y,ref,1e-6f,1e-5f);for(int i=0;i<r;++i)require(std::abs(std::accumulate(y.begin()+i*c,y.begin()+(i+1)*c,0.f)-1)<1e-5,"row sums");
 printf("softmax %dx%d %.5f ms\n",r,c,time_ms(f));}}
