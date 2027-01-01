"""CPU math practice; no external dependencies, no GPU performance claim."""
def transpose(a,r,c):
    assert len(a)==r*c
    out=[0]*(r*c)
    for i in range(r):
        for j in range(c): out[j*r+i]=a[i*c+j]
    return out
def ranges(n,p):return [(t*n//p,(t+1)*n//p) for t in range(p)]
assert transpose([1,2,3,4,5,6],2,3)==[1,4,2,5,3,6]
assert [i for a,b in ranges(17,4) for i in range(a,b)]==list(range(17))
assert abs(1/(.4+.6/8)-2.1052631578947367)<1e-12
print("Transpose, partitions, Amdahl: PASS")
