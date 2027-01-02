"""CPU arithmetic model: invented measurements and roofline, not a GPU benchmark."""
import math

def percentile(samples, q):
    if not samples or not 0 < q <= 1:
        raise ValueError('nonempty samples; quantile in (0, 1]')
    ordered = sorted(samples)
    rank = math.ceil(q * len(ordered))
    return ordered[rank-1]

assert percentile([50,1,4,3,2], .5) == 3
assert percentile([50,1,4,3,2], .95) == 50
assert math.isclose(10/6, 1.6666666666666667)
assert math.isclose((10-6)/10, .4)
assert min(20e12, 2*600e9) == 1.2e12
assert math.isclose(20e12/600e9, 33.333333333333336)
assert math.isclose(1/(.9+.1/2), 100/95)
print('Percentiles, speedup, roofline and Amdahl: PASS')
