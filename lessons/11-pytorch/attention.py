"""Real PyTorch SDPA comparison, optional CUDA. Built-ins are baseline, not custom optimizations."""
import argparse,time,torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
p=argparse.ArgumentParser();p.add_argument("--device",default="cuda",choices=["cuda","cpu"]);p.add_argument("--tokens",type=int,default=128);a=p.parse_args()
if a.tokens<1 or a.tokens>2048:raise SystemExit("tokens: 1..2048")
if a.device=="cuda" and not torch.cuda.is_available():raise SystemExit("physical CUDA device required")
device=a.device;torch.manual_seed(7)
q,k,v=(torch.randn(1,4,a.tokens,32,device=device) for _ in range(3))
def naive():
    s=q@k.transpose(-1,-2)/(q.size(-1)**0.5)
    mask=torch.ones(a.tokens,a.tokens,device=device,dtype=torch.bool).tril()
    return s.masked_fill(~mask,float("-inf")).softmax(-1)@v
def fast():return sdpa(q,k,v,is_causal=True)
torch.testing.assert_close(naive(),fast(),atol=2e-5,rtol=2e-5)
def timed(f):
    for _ in range(3):f()
    if device=="cuda":torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(10):f()
    if device=="cuda":torch.cuda.synchronize()
    return (time.perf_counter()-start)*100
print({"device":device,"tokens":a.tokens,"naive_ms":timed(naive),"sdpa_ms":timed(fast)})
