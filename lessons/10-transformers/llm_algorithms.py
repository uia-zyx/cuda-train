"""Небольшие оригинальные математические примеры LLM. CPU, без весов."""
from collections import Counter
import math

def bpe_merge(sequence, pair):
    if len(pair) != 2:
        raise ValueError("pair")
    out=[]; i=0
    while i < len(sequence):
        if i+1 < len(sequence) and (sequence[i], sequence[i+1])==pair:
            out.append(sequence[i]+sequence[i+1]); i+=2
        else:
            out.append(sequence[i]); i+=1
    return out

def best_pair(sequence):
    if len(sequence)<2:return None
    counts=Counter(zip(sequence,sequence[1:]))
    return min(counts,key=lambda p:(-counts[p],p))

def softmax(logits,temperature=1.0):
    if not logits or temperature<=0 or not all(math.isfinite(x) for x in logits):
        raise ValueError("invalid input")
    m=max(logits)
    e=[math.exp((x-m)/temperature) for x in logits]
    total=sum(e)
    return [x/total for x in e]

def top_p(probabilities,threshold):
    if not 0<threshold<=1 or not probabilities or abs(sum(probabilities)-1)>1e-10 or any(p<0 for p in probabilities):
        raise ValueError("invalid distribution")
    chosen=[];total=0
    for i in sorted(range(len(probabilities)),key=lambda i:(-probabilities[i],i)):
        chosen.append(i);total+=probabilities[i]
        if total>=threshold:break
    return [v/total if i in chosen else 0 for i,v in enumerate(probabilities)]

def speculative_one_step(p,q):
    """Точное математическое распределение output для одного draft proposal."""
    if len(p)!=len(q) or not p or any(x<0 for x in p+q) or abs(sum(p)-1)>1e-12 or abs(sum(q)-1)>1e-12:
        raise ValueError("invalid distributions")
    accepted=[min(x,y) for x,y in zip(p,q)]
    rejection=1-sum(accepted)
    residual=[max(x-y,0) for x,y in zip(p,q)]
    if rejection<=1e-15:return accepted
    z=sum(residual)
    return [a+rejection*r/z for a,r in zip(accepted,residual)]

if __name__=="__main__":
    s=list("ababa"); pair=best_pair(s)
    merged=bpe_merge(s,pair)
    assert pair==("a","b") and merged==["ab","ab","a"]
    assert "".join(merged)=="ababa"
    assert softmax([1000,1000])==[.5,.5]
    assert top_p([.7,.2,.1],.6)==[1,0,0]
    for p,q in [([.2,.8],[.9,.1]),([.5,.5],[.5,.5]),([1.,0.],[0.,1.])]:
        v=speculative_one_step(p,q)
        assert all(abs(a-b)<1e-12 for a,b in zip(v,p)), (v,p)
    print("BPE, stable softmax, top-p, speculative acceptance: PASS")
