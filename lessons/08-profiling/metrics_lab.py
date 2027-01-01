"""Детерминированные расчёты метрик. Это арифметика, не GPU-бенчмарк."""
import math
def percentile(values, q):
    if not values or not 0 < q <= 1:
        raise ValueError("invalid percentile")
    return sorted(values)[math.ceil(len(values)*q)-1]

def f1(tp, fp, fn):
    d=2*tp+fp+fn
    return (2*tp/d) if d else None

def goodput(requests, seconds, ttft_max, tpot_max):
    if seconds <= 0:
        raise ValueError("seconds")
    return sum(bool(r["ok"]) and r["ttft"] is not None and r["tpot"] is not None
               and r["ttft"]<=ttft_max and r["tpot"]<=tpot_max for r in requests)/seconds

def pass_at_k(n,c,k):
    if not 0<=c<=n or not 1<=k<=n:
        raise ValueError("n,c,k")
    return 1-math.comb(n-c,k)/math.comb(n,k) if n-c>=k else 1.0

if __name__=="__main__":
    assert percentile([1,2,3,4,100],.95)==100
    assert abs(f1(8,2,4)-16/22)<1e-12
    assert f1(0,0,0) is None
    assert abs(pass_at_k(4,2,2)-5/6)<1e-12
    assert math.exp(math.log(2))==2
    requests=[dict(ok=True,ttft=200,tpot=30),dict(ok=True,ttft=800,tpot=30),dict(ok=False,ttft=None,tpot=None)]
    assert goodput(requests,2,400,40)==.5
    print("Учебные метрики: percentile, F1, pass@k, goodput — PASS")
