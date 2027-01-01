#include "lab.cuh"
constexpr int B=256;
__global__ void rmsnorm(const float*x,const float*w,float*y,int n,float eps){
 __shared__ float s[B];int r=blockIdx.x,t=threadIdx.x;float v=0;
 for(int j=t;j<n;j+=B){float a=x[r*n+j];v+=a*a;}s[t]=v;__syncthreads();
 for(int d=B/2;d;d/=2){if(t<d)s[t]+=s[t+d];__syncthreads();}
 float inv=rsqrtf(s[0]/n+eps);for(int j=t;j<n;j+=B)y[r*n+j]=x[r*n+j]*inv*w[j];
}
int main(){const int r=9,n=769;std::vector<float>x(r*n),w(n),ref(r*n);for(int j=0;j<n;++j)w[j]=1.0f+float(j%7)/20;
 for(int i=0;i<r*n;++i)x[i]=float(i%19-9)/7;
 for(int i=0;i<r;++i){double s=0;for(int j=0;j<n;++j)s+=double(x[i*n+j])*x[i*n+j];for(int j=0;j<n;++j)ref[i*n+j]=float(x[i*n+j]/std::sqrt(s/n+1e-5)*w[j]);}
 Device<float>a(x.size()),b(n),c(x.size());a.from(x);b.from(w);auto f=[&]{rmsnorm<<<r,B>>>(a.p,b.p,c.p,n,1e-5f);};f();check_close(c.to(),ref,1e-5,1e-5);printf("RMSNorm %.5f ms\n",time_ms(f));}
