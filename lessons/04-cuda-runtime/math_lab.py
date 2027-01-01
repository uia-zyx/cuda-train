"""CPU math practice; no external dependencies, no GPU performance claim."""
def indices(n,b,g):
    return [i for t in range(b*g) for i in range(t,n,b*g)]
for n in [0,1,31,32,33,1025,10003]:
    assert sorted(indices(n,128,3))==list(range(n))
assert (1000+255)//256==4
print("Grid-stride covers every element exactly once: PASS")
