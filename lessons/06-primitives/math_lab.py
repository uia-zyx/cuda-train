"""CPU math practice; no external dependencies, no GPU performance claim."""
def exclusive(a):
    s=0; out=[]
    for v in a:out.append(s);s+=v
    return out
def compact(a,mask):
    p=exclusive(mask); y=[None]*sum(mask)
    for i,m in enumerate(mask):
        if m:y[p[i]]=a[i]
    return y
assert exclusive([2,3,1,4])==[0,2,5,6]
assert compact("abcd",[1,0,1,1])==["a","c","d"]
assert compact([],[])==[] and compact("abc",[0,0,0])==[]
print("Scan and compaction CPU model: PASS")
