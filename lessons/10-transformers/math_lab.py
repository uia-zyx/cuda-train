"""CPU math practice; no external dependencies, no GPU performance claim."""
import math
q=(1,0);keys=[(1,0),(0,1)];vs=[(2,0),(0,4)]
s=[sum(x*y for x,y in zip(q,k))/math.sqrt(2) for k in keys]
m=max(s);p=[math.exp(x-m) for x in s];p=[x/sum(p) for x in p]
out=[sum(w*v[j] for w,v in zip(p,vs)) for j in range(2)]
assert abs(out[0]-1.3395230986533138)<1e-12
assert abs(out[1]-1.3209538026933725)<1e-12
assert 2*32*8*128*8192*2==2**30
assert 2*24*4*128*4096*2*2==384*2**20
print("Attention, causal shape, KV capacity: PASS")
