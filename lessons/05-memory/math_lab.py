"""CPU math practice; no external dependencies, no GPU performance claim."""
def sectors(stride,word=4,width=32):
    return len({i*stride*word//width for i in range(32)})
assert sectors(1)==4 and sectors(32)==32
assert len({(32*i)%32 for i in range(32)})==1
assert len({(33*i)%32 for i in range(32)})==32
assert abs(8*1024**2/.0002/1e9-41.94304)<1e-8
print("Illustrative sector and bank arithmetic: PASS")
