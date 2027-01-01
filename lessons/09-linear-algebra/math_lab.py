"""CPU math practice; no external dependencies, no GPU performance claim."""
def flops(m,n,k):return 2*m*n*k
assert flops(37,23,19)==32338
bytes_=3*1024**2*4
assert abs(flops(1024,1024,1024)/bytes_-170.66666666666666)<1e-12
s=1/127
assert [round(x/s) for x in [-1,0,1]]==[-127,0,127]
print("GEMM FLOPs, traffic lower bound and symmetric quant: PASS")
