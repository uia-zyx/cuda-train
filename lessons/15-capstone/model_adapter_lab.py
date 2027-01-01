"""Учебный math adapter GQA. Не готовая LLM и не эталон производительности."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Config:
    hq: int
    hkv: int
    dim: int
    def __post_init__(self):
        if min(self.hq,self.hkv,self.dim)<=0 or self.hq%self.hkv:
            raise ValueError("hq must be divisible by hkv")

def check_heads(cfg, q, k, v):
    for heads,n in ((q,cfg.hq),(k,cfg.hkv),(v,cfg.hkv)):
        if len(heads)!=n or any(len(h)!=cfg.dim or not all(math.isfinite(f) for f in h) for h in heads):
            raise ValueError("invalid tensor shape/value")

def compute(cfg,q,keys,values):
    output=[]
    for h in range(cfg.hq):
        kv=h//(cfg.hq//cfg.hkv)
        scores=[sum(a*b for a,b in zip(q[h],k[kv]))/math.sqrt(cfg.dim) for k in keys]
        m=max(scores); e=[math.exp(s-m) for s in scores]; z=sum(e)
        output.append([sum(w*v[kv][j] for w,v in zip(e,values))/z for j in range(cfg.dim)])
    return output

class Adapter:
    def __init__(self,cfg,max_tokens):
        if max_tokens<=0:raise ValueError("max_tokens")
        self.cfg=cfg; self.max_tokens=max_tokens; self.keys=[];self.values=[]
    def step(self,q,k,v):
        check_heads(self.cfg,q,k,v)
        if len(self.keys)>=self.max_tokens:
            raise MemoryError("cache capacity")
        kk=[tuple(h) for h in k];vv=[tuple(h) for h in v]
        result=compute(self.cfg,q,self.keys+[kk],self.values+[vv])
        self.keys.append(kk);self.values.append(vv)
        return result

def full_reference(cfg, queries, keys, values):
    """Отдельная реализация: materialized scores, явные repeated KV heads."""
    result=[]
    group=cfg.hq//cfg.hkv
    for t,q in enumerate(queries):
        row=[]
        for h,x in enumerate(q):
            expanded_keys=[head for head in range(cfg.hkv) for _ in range(group)]
            kh=expanded_keys[h]
            dots=[sum(x[d]*keys[j][kh][d] for d in range(cfg.dim))/math.sqrt(cfg.dim) for j in range(t+1)]
            maximum=max(dots); p=[math.exp(u-maximum) for u in dots]; total=sum(p)
            row.append([sum((p[j]/total)*values[j][kh][d] for j in range(t+1)) for d in range(cfg.dim)])
        result.append(row)
    return result

if __name__=="__main__":
    cfg=Config(4,2,2)
    q=[[[1+t, h/4] for h in range(4)] for t in range(3)]
    k=[[[1+t,h] for h in range(2)] for t in range(3)]
    v=[[[2*t+h,1+h] for h in range(2)] for t in range(3)]
    adapter=Adapter(cfg,3)
    actual=[adapter.step(a,b,c) for a,b,c in zip(q,k,v)]
    expected=full_reference(cfg,q,k,v)
    for a,b in zip(actual,expected):
        for x,y in zip(a,b):
            assert all(abs(i-j)<1e-12 for i,j in zip(x,y))
    try:adapter.step(q[0],k[0],v[0])
    except MemoryError:pass
    else:raise AssertionError("cache full")
    assert len(adapter.keys)==len(adapter.values)==3
    print("GQA group mapping, full causal / incremental parity, cache budget: PASS")
