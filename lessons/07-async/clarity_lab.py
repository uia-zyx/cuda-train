"""CPU arithmetic model: hypothetical pipeline; not CUDA execution."""
def ideal(stages, batches):
    if batches == 0:
        return 0
    return sum(stages) + (batches - 1) * max(stages)

assert ideal([2,5,2], 3) == 19
assert ideal([3,5,2], 4) == 25
assert ideal([3,5,2], 1) == 10
assert ideal([3,5,2], 0) == 0
# Construct a feasible schedule on three independent resources.
stages = [2,5,2]
ready = [0,0,0]
for batch in range(3):
    previous_end = 0
    for i, duration in enumerate(stages):
        start = max(previous_end, ready[i])
        previous_end = start + duration
        ready[i] = previous_end
assert previous_end == 19
# Hypothetical graph costs, milliseconds
assert abs(2 + 10 * 3.2 - 34) < 1e-9
print('Pipeline and graph arithmetic: PASS; no GPU measurement')
