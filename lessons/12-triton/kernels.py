"""Original introductory Triton implementations; requires CUDA torch + matching Triton."""
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(X,Y,Z,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i,i<N,other=0);y=tl.load(Y+i,i<N,other=0)
    tl.store(Z+i,x+y,i<N)

@triton.jit
def softmax_kernel(X,Y,C:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);i=tl.arange(0,B);mask=i<C
    x=tl.load(X+row*C+i,mask,other=-float("inf")).to(tl.float32)
    e=tl.exp(x-tl.max(x,0));p=e/tl.sum(e,0)
    tl.store(Y+row*C+i,p,mask)

@triton.jit
def rms_kernel(X,W,Y,C:tl.constexpr,B:tl.constexpr,EPS:tl.constexpr):
    r=tl.program_id(0);i=tl.arange(0,B);mask=i<C
    x=tl.load(X+r*C+i,mask,other=0).to(tl.float32)
    w=tl.load(W+i,mask,other=0).to(tl.float32)
    scale=tl.rsqrt(tl.sum(x*x,0)/C+EPS)
    tl.store(Y+r*C+i,x*scale*w,mask)

def check():
    if not torch.cuda.is_available():raise SystemExit("CUDA required")
    torch.manual_seed(17)
    for n in (1,33,100003):
        x=torch.randn(n,device="cuda");y=torch.randn_like(x);z=torch.empty_like(x)
        add_kernel[(triton.cdiv(n,256),)](x,y,z,n,256)
        torch.testing.assert_close(z,x+y)
    for c in (1,33,513,1027):
        x=torch.randn(7,c,device="cuda");w=torch.randn(c,device="cuda");y=torch.empty_like(x);b=triton.next_power_of_2(c)
        softmax_kernel[(7,)](x,y,c,b)
        torch.testing.assert_close(y,x.softmax(1),atol=1e-6,rtol=1e-5)
        rms_kernel[(7,)](x,w,y,c,b,1e-5)
        torch.testing.assert_close(y,x*torch.rsqrt(x.square().mean(1,keepdim=True)+1e-5)*w,atol=1e-5,rtol=1e-5)
    print("Triton tail/correctness PASS")
if __name__=="__main__":check()
