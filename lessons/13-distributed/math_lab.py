"""CPU math practice; no external dependencies, no GPU performance claim."""
def ring_bytes(size,ranks):return 2*(ranks-1)*size/ranks
assert ring_bytes(256e6,4)==384e6
assert abs(ring_bytes(256e6,4)/25e9-.01536)<1e-12
assert 4*2*8==64
assert abs(3/(8+3)-.2727272727272727)<1e-12
print("Collective traffic, batch and pipeline arithmetic: PASS")
