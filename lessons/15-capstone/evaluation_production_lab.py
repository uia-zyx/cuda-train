"""Synthetic, dependency-free evaluation and serving exercises; not a production server."""
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import exp, isclose, log, log2
from random import Random
from statistics import mean
import json
import unittest


def disjoint_splits(*groups):
    seen = set()
    for group in groups:
        group = set(group)
        if seen & group:
            return False
        seen |= group
    return True


def perplexity(batches):
    """Sum NLL and divide by target-token count, with padding excluded upstream."""
    probabilities = [p for batch in batches for p in batch]
    if not probabilities or any(not 0 < p <= 1 for p in probabilities):
        raise ValueError("need scored token probabilities in (0,1]")
    return exp(-mean(log(p) for p in probabilities))


def exact_and_f1(pred, target):
    """Toy whitespace-token scorer; intentionally preserves signs and punctuation."""
    a, b = pred.split(), target.split()
    overlap = sum((Counter(a) & Counter(b)).values())
    return float(a == b), 2 * overlap / (len(a) + len(b)) if a or b else 1.0


def ranking_metrics(ranking, grades, k):
    """Reject duplicate ranking ids. For zero relevant docs: metrics defined as 0."""
    if k <= 0 or len(set(ranking)) != len(ranking):
        raise ValueError("positive k and unique document IDs required")
    if any(v < 0 for v in grades.values()):
        raise ValueError("negative relevance")
    top = ranking[:k]
    relevant = {name for name, grade in grades.items() if grade > 0}
    recall = len(set(top) & relevant) / len(relevant) if relevant else 0
    reciprocal_rank = next((1/i for i, doc in enumerate(top, 1) if doc in relevant), 0)
    def dcg(values):
        return sum((2**v - 1) / log2(i+1) for i, v in enumerate(values, 1))
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return recall, reciprocal_rank, dcg([grades.get(d, 0) for d in top])/ideal if ideal else 0


def calibration(rows, threshold=.8):
    """Two teaching bins split at threshold; assumes labeled binary correctness."""
    if not rows or any(not 0 <= p <= 1 or y not in (0, 1) for p,y in rows):
        raise ValueError("invalid calibration data")
    selected = [r for r in rows if r[0] >= threshold]
    groups = [selected, [r for r in rows if r[0] < threshold]]
    ece = sum(len(g)/len(rows)*abs(mean(p for p,_ in g)-mean(y for _,y in g))
              for g in groups if g)
    return ece, len(selected)/len(rows), mean(y for _,y in selected) if selected else None


def paired_bootstrap(old, new, *, repeats=2000, seed=42):
    if len(old) != len(new) or not old or repeats < 40:
        raise ValueError("equal nonempty paired scores and repeats >= 40 required")
    differences = [b-a for a,b in zip(old,new)]
    rng = Random(seed)
    estimates = sorted(mean(rng.choice(differences) for _ in differences)
                       for _ in range(repeats))
    return mean(differences), estimates[int(.025*(repeats-1))], estimates[int(.975*(repeats-1))]


def error_budget(total, good, slo=Fraction(999,1000)):
    if total < 0 or not 0 <= good <= total or not 0 <= slo <= 1:
        raise ValueError("invalid counts/SLO")
    allowed_bad = int(total*(1-slo))
    return allowed_bad, allowed_bad-(total-good)


@dataclass(frozen=True)
class Job:
    id: str
    tenant: str
    deadline: int
    tokens: int


class FairQueue:
    """Single-threaded teaching scheduler; not a GPU/concurrent production queue."""
    def __init__(self, total=6, tenant_max=2, token_max=100):
        self.total, self.tenant_max, self.token_max = total,tenant_max,token_max
        self.queues = {}
        self.active = deque()
        self.ids = set()
        self.tokens = 0

    def put(self, job):
        queue = self.queues.get(job.tenant)
        if (job.id in self.ids or len(self.ids)>=self.total
            or (queue is not None and len(queue)>=self.tenant_max)
            or job.tokens<=0 or job.tokens+self.tokens>self.token_max):
            return False
        if queue is None:
            queue = self.queues[job.tenant] = deque()
            self.active.append(job.tenant)
        queue.append(job)
        self.tokens += job.tokens
        self.ids.add(job.id)
        return True

    def cancel(self, id):
        for tenant,q in list(self.queues.items()):
            for job in q:
                if job.id==id:
                    q.remove(job)
                    self.ids.remove(id)
                    self.tokens-=job.tokens
                    if not q:
                        self.active.remove(tenant)
                        del self.queues[tenant]
                    return True
        return False

    def pop(self, now):
        while self.active:
            tenant=self.active.popleft()
            queue=self.queues[tenant]
            job=queue.popleft()
            self.ids.remove(job.id)
            self.tokens-=job.tokens
            if queue:
                self.active.append(tenant)
            else:
                del self.queues[tenant]
            if job.deadline>now:
                return job
        return None


class IdempotencyDemo:
    """One process, synchronous, in-memory only. Real persistence is separate."""
    def __init__(self):
        self.completed={}
        self.operations=0

    def apply(self, tenant, key, fingerprint):
        identity=(tenant,key)
        if identity in self.completed:
            prior,result=self.completed[identity]
            if prior!=fingerprint:
                raise ValueError("idempotency key reused for different request")
            return result
        self.operations+=1
        result=f"result-{self.operations}"
        self.completed[identity]=fingerprint,result
        return result


def cache_key(tenant, acl_revision, model_revision, tokenizer_revision, parameters, query):
    """All identity inputs are assumed server-validated. Hash is not anonymization."""
    return manifest_hash({"tenant":tenant, "acl":acl_revision, "model":model_revision,
                          "tokenizer":tokenizer_revision, "parameters":parameters, "query":query})


def permitted_tool(principal, action, resource_owner):
    """A narrow demonstration of server-side authorization, no actual tool execution."""
    return principal==resource_owner and action=="read_own_grade"


def trace_event(trace_id, stage, duration_ms, tokens, status):
    if stage not in {"queue", "retrieval", "prefill", "decode"}:
        raise ValueError("unexpected span stage")
    if status not in {"ok","timeout","error"}:
        raise ValueError("unexpected status")
    if duration_ms<0 or tokens<0:
        raise ValueError("invalid measured value")
    return {"trace_id":trace_id, "stage":stage, "duration_ms":duration_ms,
            "input_tokens":tokens, "status":status}


def canary_decision(errors, total, min_requests=100, threshold=.01):
    """Simple educational gate, neither statistical significance nor complete SLO policy."""
    if total<0 or not 0<=errors<=total:
        raise ValueError("bad counters")
    if total<min_requests:
        return "wait"
    return "rollback" if errors/total>threshold else "continue-observing"


def manifest_hash(manifest):
    canonical=json.dumps(manifest,sort_keys=True,separators=(",",":"),allow_nan=False)
    return sha256(canonical.encode()).hexdigest()


class Tests(unittest.TestCase):
    def test_splits(self):
        self.assertTrue(disjoint_splits({"a"},{"b"},{"c"}))
        self.assertFalse(disjoint_splits({"a"},{"b","a"},{"c"}))

    def test_perplexity(self):
        self.assertAlmostEqual(perplexity([[.5],[.25,.5,.25]]), 2**1.5)
        with self.assertRaises(ValueError):
            perplexity([[0]])

    def test_exact_f1(self):
        self.assertEqual(exact_and_f1("быстрый поезд","красный быстрый поезд"),(0,.8))
        self.assertEqual(exact_and_f1("-3","3"),(0,0))
        self.assertEqual(exact_and_f1("",""),(1,1))
        self.assertAlmostEqual(exact_and_f1("a a a","a b")[1],.4)

    def test_retrieval(self):
        recall,rr,ndcg=ranking_metrics(["A","B","C","D"],{"B":2,"D":1},3)
        self.assertEqual((recall,rr),(.5,.5))
        self.assertAlmostEqual(ndcg, .52129602861432)
        self.assertEqual(ranking_metrics(["A"],{},3),(0,0,0))
        with self.assertRaises(ValueError):
            ranking_metrics(["A","A"],{"A":1},2)

    def test_calibration(self):
        rows=[(.9,y) for y in [1,1,1,0]]+[(.6,y) for y in [1,1,0,0]]
        ece,coverage,accuracy=calibration(rows)
        self.assertAlmostEqual(ece,.125)
        self.assertEqual((coverage,accuracy),(.5,.75))
        self.assertIsNone(calibration(rows,.99)[2])

    def test_paired(self):
        old,new=[1,0,1,0],[1,1,0,1]
        estimate,lo,hi=paired_bootstrap(old,new)
        self.assertEqual(estimate,.25)
        self.assertLessEqual(lo,0)
        self.assertGreaterEqual(hi,0)
        self.assertEqual(paired_bootstrap(old,new),(estimate,lo,hi))
        self.assertEqual(paired_bootstrap(old,old),(0,0,0))

    def test_slo(self):
        self.assertEqual(error_budget(100000,99935),(100,35))
        self.assertEqual(error_budget(100000,99899),(100,-1))

    def test_fairness_and_backpressure(self):
        q=FairQueue(total=4,tenant_max=2,token_max=40)
        self.assertTrue(q.put(Job("a1","A",10,8)))
        self.assertTrue(q.put(Job("a2","A",10,8)))
        self.assertFalse(q.put(Job("a3","A",10,8)))
        self.assertTrue(q.put(Job("b1","B",10,16)))
        self.assertFalse(q.put(Job("c1","C",10,9)))
        self.assertTrue(q.put(Job("b2","B",10,8)))
        self.assertFalse(q.put(Job("c1","C",10,1)))
        self.assertEqual([q.pop(0).id for _ in range(4)],["a1","b1","a2","b2"])
        self.assertEqual(q.tokens,0)

    def test_cancel_deadline(self):
        q=FairQueue()
        self.assertTrue(q.put(Job("old","A",1,5)))
        self.assertTrue(q.put(Job("cancel","A",9,5)))
        self.assertTrue(q.put(Job("live","B",10,10)))
        self.assertTrue(q.cancel("cancel"))
        self.assertFalse(q.cancel("cancel"))
        self.assertEqual(q.pop(2).id,"live")
        self.assertEqual(q.tokens,0)

    def test_idempotency(self):
        state=IdempotencyDemo()
        first=state.apply("A","k","fingerprint")
        self.assertEqual(state.apply("A","k","fingerprint"),first)
        with self.assertRaises(ValueError):
            state.apply("A","k","other")
        self.assertNotEqual(state.apply("B","k","fingerprint"),first)
        self.assertEqual(state.operations,2)

    def test_cache_isolation(self):
        base=cache_key("A","acl1","m1","t1",{"seed":42},"q")
        self.assertNotEqual(base,cache_key("B","acl1","m1","t1",{"seed":42},"q"))
        self.assertNotEqual(base,cache_key("A","acl2","m1","t1",{"seed":42},"q"))
        self.assertNotEqual(base,cache_key("A","acl1","m2","t1",{"seed":42},"q"))
        self.assertNotEqual(base,cache_key("A","acl1","m1","t2",{"seed":42},"q"))

    def test_authorization(self):
        self.assertTrue(permitted_tool("A","read_own_grade","A"))
        self.assertFalse(permitted_tool("A","write_grade","A"))
        self.assertFalse(permitted_tool("A","read_own_grade","B"))

    def test_telemetry(self):
        event=trace_event("opaque-42","prefill",37,512,"ok")
        self.assertEqual(set(event),{"trace_id","stage","duration_ms","input_tokens","status"})
        with self.assertRaises(ValueError):
            trace_event("opaque-42","arbitrary","x",0,"ok")

    def test_canary(self):
        self.assertEqual(canary_decision(100,500),"rollback")
        self.assertEqual(canary_decision(0,10),"wait")
        self.assertEqual(canary_decision(1,500),"continue-observing")

    def test_manifest(self):
        a={"seed":42,"dtype":"fp16"}
        self.assertEqual(manifest_hash(a),manifest_hash({"dtype":"fp16","seed":42}))
        self.assertNotEqual(manifest_hash(a),manifest_hash({"seed":43,"dtype":"fp16"}))
        self.assertEqual(len(manifest_hash(a)),64)


if __name__=="__main__":
    unittest.main(verbosity=2)
