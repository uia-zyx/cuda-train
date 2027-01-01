"""Discrete-event token scheduler with bounded admission; not a latency benchmark."""
from collections import deque
from dataclasses import dataclass

@dataclass
class Request:
    id:str
    arrival:int
    tokens:int

def simulate(requests,capacity):
    if capacity<1 or any(r.tokens<1 or r.arrival<0 for r in requests):
        raise ValueError("invalid request")
    if len({r.id for r in requests})!=len(requests):raise ValueError("duplicate IDs")
    waiting=deque(sorted(requests,key=lambda r:r.arrival))
    active=[];ready=deque();results={};t=0
    while waiting or ready or active:
        if not ready and not active and waiting:t=max(t,waiting[0].arrival)
        while waiting and waiting[0].arrival<=t:ready.append(waiting.popleft())
        while ready and len(active)<capacity:
            r=ready.popleft();active.append([r,r.tokens]);results[r.id]={"ttft_ticks":t+1-r.arrival}
        t+=1; survivors=[]
        for r,left in active:
            if left==1:results[r.id]["completion_ticks"]=t-r.arrival
            else:survivors.append([r,left-1])
        active=survivors
    return results

if __name__=="__main__":
    print(simulate([Request("a",0,3),Request("b",1,2),Request("c",1,1)],2))
