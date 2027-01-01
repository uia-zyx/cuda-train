"""CPU math practice; no external dependencies, no GPU performance claim."""
def relu_backward(x,g,a,b):
    return [gi*a if a*xi+b>0 else 0 for xi,gi in zip(x,g)]
assert relu_backward([-1,1,3],[3,4,5],2,-1)==[0,8,10]
assert 2*3*4==24
import math
def norm(x):return [v/math.sqrt(sum(y*y for y in x)/len(x)+.01) for v in x]
x=[3.,4.]; g=[1.,2.];r=math.sqrt(sum(v*v for v in x)/2+.01)
dx=[g[j]/r-x[j]*sum(a*b for a,b in zip(g,x))/(2*r**3) for j in range(2)]
h=1e-5
for j in range(2):
    a=x.copy();b=x.copy();a[j]+=h;b[j]-=h
    fd=(sum(v*w for v,w in zip(norm(a),g))-sum(v*w for v,w in zip(norm(b),g)))/(2*h)
    assert abs(fd-dx[j])<1e-8
print("ReLU and RMSNorm derivative checks: PASS")
