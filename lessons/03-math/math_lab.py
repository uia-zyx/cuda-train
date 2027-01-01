"""CPU math practice; no external dependencies, no GPU performance claim."""
import math
def softmax(x):
    m=max(x); e=[math.exp(v-m) for v in x]; s=sum(e)
    return [v/s for v in e]
p=softmax([1000,1001,1002])
assert abs(sum(p)-1)<1e-15 and abs(p[2]-.6652409557748218)<1e-12
def f(w):return (w*3-4)**2
h=1e-5
assert abs((f(2+h)-f(2-h))/(2*h)-12)<1e-8
assert sum(a*b for a,b in zip([1,2,3],[4,5,6]))==32
print("Softmax, derivative, dot product: PASS")
