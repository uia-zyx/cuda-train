#include "lab.cuh"
__global__ void scale(const float*x,float*y,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=2*x[i];}
int main(){int n=1027;std::vector<float>a(n,3),ref(n,6);Device<float>x(n),y(n);x.from(a);
 cudaStream_t s;CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));cudaGraph_t graph;cudaGraphExec_t exec;
 CUDA(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));scale<<<divup(n,256),256,0,s>>>(x.p,y.p,n);CUDA(cudaGetLastError());CUDA(cudaStreamEndCapture(s,&graph));
 CUDA(cudaGraphInstantiate(&exec,graph,0));auto plain=[&]{scale<<<divup(n,256),256,0,s>>>(x.p,y.p,n);};
 auto g=[&]{CUDA(cudaGraphLaunch(exec,s));};
 g();CUDA(cudaStreamSynchronize(s));check_close(y.to(),ref);printf("plain %.6f ms graph %.6f ms (capture excluded)\n",time_ms(plain,100,s),time_ms(g,100,s));
 CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));CUDA(cudaStreamDestroy(s));}
