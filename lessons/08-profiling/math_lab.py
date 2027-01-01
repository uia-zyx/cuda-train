"""CPU math practice; no external dependencies, no GPU performance claim."""
import math
def percentile(a,q):return sorted(a)[max(0,math.ceil(q*len(a))-1)]
assert percentile([1,2,3,4,100],.95)==100
assert percentile([1,2,3,4,100],.5)==3
assert abs((10-6)/10-0.4)<1e-12
assert min(10e12,2*200e9)==400e9
print("Percentiles, speedup, roofline arithmetic: PASS")
