"""CPU math practice; no external dependencies, no GPU performance claim."""
import math
assert abs(1/(.4+.6/4)-1.8181818181818181)<1e-12
assert abs(2*2048**3/.002/1e12-8.589934592)<1e-9
assert 2*32*8*128*4096*8*2==4*2**30
p=1/(1+math.exp(-1))
assert abs(p-.7310585786300049)<1e-12
print("Interview arithmetic: PASS")
