"""CPU arithmetic model: stable compaction, not a GPU benchmark."""
def compact(values, mask):
    if len(values) != len(mask) or any(flag not in (0, 1) for flag in mask):
        raise ValueError('mask must match values and contain 0/1')
    prefix = []
    count = 0
    for flag in mask:
        prefix.append(count)
        count += flag
    output = [0] * count
    for i in range(len(values)):
        if mask[i] == 1:
            output[prefix[i]] = values[i]
    return prefix, output

assert compact([10,20,30,40],[1,0,1,1]) == ([0,1,1,2],[10,30,40])
assert compact([5,7,9,11],[0,1,0,1]) == ([0,0,1,1],[7,11])
assert compact([],[]) == ([],[])
assert compact([1,2],[0,0]) == ([0,0],[])
assert compact([1,2],[1,1]) == ([0,1],[1,2])
print('Stable compaction CPU model: PASS')
