"""CPU модель балансировки. Тики — условные шаги, не ms/GPU throughput."""
from dataclasses import dataclass,field
import math

@dataclass(frozen=True)
class Job:
    id:str
    arrival:int
    prompt:int
    output:int
    @property
    def reservation(self):return self.prompt+self.output
    @property
    def cost(self):return self.prompt+self.output

@dataclass
class Worker:
    id:str
    rate:int
    capacity:int
    healthy:bool=True
    reserved:int=0
    ready:int=0
    pending:list=field(default_factory=list)

class Cluster:
    def __init__(self,workers,policy="weighted"):
        if not workers or any(w.rate<=0 or w.capacity<=0 for w in workers):
            raise ValueError("invalid workers")
        if policy not in ("round_robin","weighted"):
            raise ValueError("policy")
        self.workers=workers; self.policy=policy; self.round=0; self.seen=set()
    def reap(self,now):
        for w in self.workers:
            done=[(j,finish) for j,finish in w.pending if finish<=now]
            for j,_ in done:w.reserved-=j.reservation
            w.pending=[(j,finish) for j,finish in w.pending if finish>now]
            assert 0<=w.reserved<=w.capacity
    def admit(self,job):
        if job.id in self.seen or job.arrival<0 or job.prompt<=0 or job.output<=0:
            raise ValueError("invalid request")
        self.reap(job.arrival)
        available=[w for w in self.workers if w.healthy and w.reserved+job.reservation<=w.capacity]
        if not available:return None
        if self.policy=="weighted":
            w=min(available,key=lambda w:(max(w.ready,job.arrival)+math.ceil(job.cost/w.rate),w.id))
        else:
            seq=self.workers[self.round:]+self.workers[:self.round]
            w=next(w for w in seq if w in available)
            self.round=(self.workers.index(w)+1)%len(self.workers)
        finish=max(w.ready,job.arrival)+math.ceil(job.cost/w.rate)
        self.seen.add(job.id);w.ready=finish;w.reserved+=job.reservation;w.pending.append((job,finish))
        return {"worker":w.id,"finish_tick":finish,"latency_ticks":finish-job.arrival}
    def cancel(self,ident,now):
        self.reap(now)
        for w in self.workers:
            for j,end in w.pending:
                if j.id==ident:
                    w.pending.remove((j,end));w.reserved-=j.reservation
                    # Keep conservative existing timing, no retroactive acceleration.
                    assert w.reserved>=0
                    return True
        return False

def run(policy):
    c=Cluster([Worker("A",2,32),Worker("B",8,32)],policy)
    jobs=[Job("a",0,10,6),Job("b",0,1,1),Job("c",1,5,3)]
    result=[c.admit(j) for j in jobs]
    assert all(r is not None for r in result)
    c.reap(100);assert all(w.reserved==0 for w in c.workers)
    return result

if __name__=="__main__":
    rr=run("round_robin"); weighted=run("weighted")
    assert rr[0]["worker"]=="A" and weighted[0]["worker"]=="B"
    c=Cluster([Worker("a",1,8),Worker("b",1,8,healthy=False)])
    assert c.admit(Job("big",0,8,1)) is None
    assert c.admit(Job("x",0,4,4)) is not None
    assert c.admit(Job("y",0,1,1)) is None
    assert c.cancel("x",0) and c.workers[0].reserved==0
    assert c.admit(Job("y",0,1,1)) is not None
    print("Учебные результаты (ticks, не время GPU):",rr,weighted)
    print("Capacity, unhealthy worker, cancellation, admission invariants: PASS")
