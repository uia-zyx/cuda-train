"""CPU math practice; no external dependencies, no GPU performance claim."""
from math import ceil
assert ceil(513/256)==3
assert [i for i in range(512,768) if i<513]==[512]
assert ceil(37/16)*ceil(23/16)==6 and ceil(19/16)==2
assert max([-4,-2]+[-float("inf")])==-2
print("Triton masks, tile grid and K tails: PASS")
