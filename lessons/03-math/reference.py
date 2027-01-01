"""CPU oracle: no third-party dependencies. All vectors are plain Python lists."""
from math import exp, sqrt, cos, sin, isfinite

def softmax(xs):
    if not xs or not all(isfinite(x) for x in xs):
        raise ValueError("nonempty finite row required")
    peak=max(xs)
    v=[exp(x-peak) for x in xs]
    d=sum(v)
    return [x/d for x in v]

def rmsnorm(xs, w, eps=1e-5):
    if not xs or len(xs)!=len(w) or eps<=0:
        raise ValueError("invalid shape/eps")
    scale=1/sqrt(sum(x*x for x in xs)/len(xs)+eps)
    return [x*scale*a for x,a in zip(xs,w)]

def matmul(a,b):
    if not a or not b or not b[0] or any(len(row)!=len(b) for row in a) or any(len(row)!=len(b[0]) for row in b):
        raise ValueError("incompatible matrices")
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]

def rope(x,pos,base=10000.0):
    if not x or len(x)%2 or pos<0 or base<=0:
        raise ValueError("invalid RoPE inputs")
    out=[]
    for i in range(0,len(x),2):
        theta=pos/(base**(i/len(x)))
        a,b=x[i],x[i+1]
        out.extend([a*cos(theta)-b*sin(theta),a*sin(theta)+b*cos(theta)])
    return out

def _validate(q,k,v):
    if not q or not k or len(k)!=len(v) or len(q)!=len(k) or not v[0]:
        raise ValueError("expected self-attention Q/K/V with matching rows")
    if any(len(r)!=len(q[0]) for r in q+k) or not q[0] or any(len(r)!=len(v[0]) for r in v):
        raise ValueError("invalid dimensions")

def causal_attention(q,k,v):
    _validate(q,k,v)
    scale=1/sqrt(len(q[0]))
    result=[]
    for i,row in enumerate(q):
        p=softmax([sum(x*y for x,y in zip(row,key))*scale for key in k[:i+1]])
        result.append([sum(p[j]*v[j][d] for j in range(i+1)) for d in range(len(v[0]))])
    return result

def online_attention(q,k,v):
    _validate(q,k,v)
    scale=1/sqrt(len(q[0]))
    result=[]
    for i,row in enumerate(q):
        m=float("-inf"); l=0.0; acc=[0.0]*len(v[0])
        for key,value in zip(k[:i+1],v[:i+1]):
            s=sum(x*y for x,y in zip(row,key))*scale
            nm=max(m,s); a=exp(m-nm); p=exp(s-nm)
            acc=[old*a+p*new for old,new in zip(acc,value)]
            l=l*a+p; m=nm
        result.append([x/l for x in acc])
    return result

class KVCache:
    """Append-only CPU illustration of decode: not paged, not a model."""
    def __init__(self,max_tokens):
        if max_tokens<1: raise ValueError("capacity")
        self.max_tokens=max_tokens; self.k=[]; self.v=[]
    def append(self,key,value):
        if not key or not value or len(self.k)>=self.max_tokens:
            raise ValueError("capacity/shape")
        if self.k and (len(self.k[0])!=len(key) or len(self.v[0])!=len(value)):
            raise ValueError("shape")
        self.k.append(list(key)); self.v.append(list(value))
    def decode(self,q):
        if not self.k or len(q)!=len(self.k[0]): raise ValueError("empty/wrong query")
        p=softmax([sum(a*b for a,b in zip(q,key))/sqrt(len(q)) for key in self.k])
        return [sum(p[j]*self.v[j][d] for j in range(len(p))) for d in range(len(self.v[0]))]

def quant_int8(xs):
    if not xs or not all(isfinite(x) for x in xs): raise ValueError("finite input")
    scale=max(abs(x) for x in xs)/127 or 1.0
    return [max(-127,min(127,round(x/scale))) for x in xs],scale

def dequant_int8(q,scale):
    if scale<=0: raise ValueError("scale")
    return [x*scale for x in q]

def kv_bytes(layers,kv_heads,head_dim,tokens,batch,bytes_per_element):
    dims=(layers,kv_heads,head_dim,tokens,batch,bytes_per_element)
    if any(not isinstance(x,int) or x<=0 for x in dims):raise ValueError("positive integral dimensions")
    return 2*layers*kv_heads*head_dim*tokens*batch*bytes_per_element

def roofline(flops,bytes_moved,peak_flops_s,bandwidth_bytes_s):
    if min(flops,bytes_moved,peak_flops_s,bandwidth_bytes_s)<=0:raise ValueError("positive inputs required")
    intensity=flops/bytes_moved
    return intensity,min(peak_flops_s,intensity*bandwidth_bytes_s)

if __name__=="__main__":
    print("softmax([1000,1001,1002]) =",softmax([1000,1001,1002]))
    print("matmul =",matmul([[1,2],[3,4]],[[5,6],[7,8]]))
    print("RoPE =",rope([1,0,1,0],7))
    print("32 layers, 8 KV heads, 128 dim, 8192 tokens, FP16: %.2f GiB"%(kv_bytes(32,8,128,8192,1,2)/2**30))
    print("hypothetical roofline =",roofline(2*1024**3,3*1024**2*4,20e12,600e9))
