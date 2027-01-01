#include "lab.cuh"
// Учебный causal online-softmax; один thread на query, не FlashAttention.
// Массив acc[32] и serial dot — намеренный baseline. Не использовать как production kernel.
constexpr int D=16;
__global__ void online(const float*q,const float*k,const float*v,float*y,int n){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;float m=-CUDART_INF_F,l=0,acc[D]={};
 for(int j=0;j<=row;++j){float score=0;for(int d=0;d<D;++d)score+=q[row*D+d]*k[j*D+d];score*=0.25f;
   float nm=fmaxf(m,score),old=expf(m-nm),p=expf(score-nm);
   for(int d=0;d<D;++d)acc[d]=acc[d]*old+p*v[j*D+d];l=l*old+p;m=nm;}
 for(int d=0;d<D;++d)y[row*D+d]=acc[d]/l;
}
int main(){const int n=63;
 std::vector<float>q(n*D),k(n*D),v(n*D),ref(n*D);
 for(int i=0;i<n*D;++i){q[i]=float(i%17-8)/4;k[i]=float(i%13-6)/5;v[i]=float(i%23-11)/6;}
 for(int r=0;r<n;++r){std::vector<double>s(r+1);for(int j=0;j<=r;++j)for(int d=0;d<D;++d)s[j]+=double(q[r*D+d])*k[j*D+d]*0.25;
 double m=*std::max_element(s.begin(),s.end()),den=0;for(auto& x:s){x=std::exp(x-m);den+=x;}
 for(int d=0;d<D;++d){double out=0;for(int j=0;j<=r;++j)out+=s[j]*v[j*D+d];ref[r*D+d]=float(out/den);}}
 Device<float>a(q.size()),b(k.size()),c(v.size()),y(v.size());a.from(q);b.from(k);c.from(v);
 auto f=[&]{online<<<divup(n,128),128>>>(a.p,b.p,c.p,y.p,n);};f();check_close(y.to(),ref,1e-5,1e-5);printf("online-attention reference %.5f ms\n",time_ms(f));}
