"""Introductory blocked FP16 GEMM, FP32 accumulator, arbitrary rectangular tails."""
import torch,triton
import triton.language as tl
@triton.jit
def kernel(A,B,C,M:tl.constexpr,K:tl.constexpr,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    r=tl.program_id(0)*BM+tl.arange(0,BM)
    c=tl.program_id(1)*BN+tl.arange(0,BN)
    z=tl.arange(0,BK)
    acc=tl.full((BM,BN),0,tl.float32)
    for block in range(tl.cdiv(K,BK)):
        k=block*BK+z
        a=tl.load(A+r[:,None]*K+k[None,:],(r[:,None]<M)&(k[None,:]<K),other=0)
        b=tl.load(B+k[:,None]*N+c[None,:],(k[:,None]<K)&(c[None,:]<N),other=0)
        acc=tl.dot(a,b,acc)
    tl.store(C+r[:,None]*N+c[None,:],acc,(r[:,None]<M)&(c[None,:]<N))
if __name__=="__main__":
    if not torch.cuda.is_available():raise SystemExit("CUDA required")
    torch.manual_seed(1)
    for m,k,n in [(17,33,49),(127,65,191),(256,256,256)]:
        a=torch.randn(m,k,device="cuda",dtype=torch.float16);b=torch.randn(k,n,device="cuda",dtype=torch.float16)
        c=torch.empty(m,n,device="cuda",dtype=torch.float32)
        kernel[(triton.cdiv(m,32),triton.cdiv(n,32))](a,b,c,m,k,n,32,32,32,num_warps=4)
        torch.testing.assert_close(c,a.float()@b.float(),atol=3e-3,rtol=2e-3)
    print("Triton GEMM PASS")
