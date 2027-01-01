"""14 CPU-only interview fixtures and a separate real CPU copy measurement.
No GPU is queried and no model is downloaded. All GPU/LLM values are synthetic.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from math import ceil, exp, fsum, isfinite
from statistics import median, mean
from time import perf_counter_ns
import json
import unittest


def transfer_fixture(cpu_ms, stage_ms, mib, h2d_ms):
    total=sum(stage_ms)
    if min(cpu_ms,total,mib,h2d_ms)<=0:
        raise ValueError("positive times and payload required")
    return total,cpu_ms/total,(mib/1024)/(h2d_ms/1000)


def warp_sectors(addresses,word_bytes=4,sector_bytes=32):
    if min(word_bytes,sector_bytes)<=0 or not addresses or min(addresses)<0:
        raise ValueError("invalid access geometry")
    sectors=set()
    useful_bytes=set()
    for address in addresses:
        # Count every sector touched, including unaligned accesses across a boundary.
        for byte in range(address,address+word_bytes):
            sectors.add(byte//sector_bytes)
            useful_bytes.add(byte)
    return len(sectors), len(useful_bytes), len(sectors)*sector_bytes


def stable_softmax(values):
    if not values or any(not isfinite(x) for x in values):
        raise ValueError("empty/all-masked or nonfinite input; handle separately")
    maximum=max(values)
    exps=[exp(x-maximum) for x in values]
    total=sum(exps)
    return [x/total for x in exps]


def invalid_launch_indices(n,block):
    if n<0 or block<=0:
        raise ValueError("invalid dimensions")
    launched=(n//block+int(n%block!=0))*block
    return list(range(n,launched))


def percentile_nearest_rank(values,p):
    if not values or not 0<p<=1:
        raise ValueError("invalid input")
    return sorted(values)[ceil(len(values)*p)-1]


def latency_summary(values):
    return {"mean":mean(values),"p50":percentile_nearest_rank(values,.5),
            "p95":percentile_nearest_rank(values,.95),"max":max(values)}


def concurrency_choice(rows,duration=10,ttft_slo=300):
    """rows (concurrency, completed, good, p95_ttft), synthetic counts."""
    if duration<=0 or any(not 0<=g<=c for _,c,g,_ in rows):
        raise ValueError("invalid counts")
    good=[(g/duration,c/duration,n) for n,c,g,lat in rows if lat<=ttft_slo]
    return max(good) if good else None


def route_cost(costs,workers,policy):
    if workers<1 or min(costs,default=0)<0:
        raise ValueError("invalid workload")
    loads=[0]*workers
    for i,cost in enumerate(costs):
        if policy=="round-robin":
            target=i%workers
        elif policy=="least-work":
            target=min(range(workers),key=lambda j:loads[j])
        else:
            raise ValueError("unknown policy")
        loads[target]+=cost
    return loads


def kv_bytes(layers,kv_heads,head_dim,dtype_bytes,positions,requests=1):
    if min(layers,kv_heads,head_dim,dtype_bytes,requests)<=0 or positions<0:
        raise ValueError("invalid layout")
    return 2*layers*kv_heads*head_dim*dtype_bytes*positions*requests


@dataclass(frozen=True)
class Candidate:
    name:str
    correct:int
    p95:float
    throughput:float
    peak_gib:float


def quant_choice(candidates,num_examples,baseline_correct,allowed_drop_pp=1,p95_limit=400,mem_limit=24):
    if num_examples<=0 or not 0<=baseline_correct<=num_examples:
        raise ValueError("invalid quality counts")
    minimum=baseline_correct-num_examples*allowed_drop_pp/100
    return [c.name for c in candidates if c.correct>=minimum and c.p95<=p95_limit
            and c.peak_gib<=mem_limit]


def regression_ratio(old,new):
    return median(new)/median(old)


def strongest_ablation(baseline,rows):
    return max(rows,key=lambda name:rows[name]-baseline)


def replicas_for(offered,slo_capacity,utilization,lost=1):
    if offered<0 or slo_capacity<=0 or not 0<utilization<=1 or lost<0:
        raise ValueError("invalid capacity")
    return ceil(offered/(slo_capacity*utilization))+lost


def worst_node_remaining(distribution):
    if not distribution or min(distribution)<0:
        raise ValueError("invalid node counts")
    return sum(distribution)-max(distribution)


def canary_decision(failed,total,min_requests=200,threshold=.01,critical=False):
    if total<0 or not 0<=failed<=total:
        raise ValueError("invalid counters")
    if critical:
        return "rollback"
    if total<min_requests:
        return "wait"
    return "rollback" if failed/total>threshold else "continue-observing"


def node_resilient_replicas(capacities,offered,safe_per_worker):
    """Brute force tiny fixture: assign Pod counts, survive loss of any one node."""
    from itertools import product
    if not capacities or min(capacities)<0 or offered<0 or safe_per_worker<=0:
        raise ValueError("invalid cluster")
    feasible=[d for d in product(*(range(c+1) for c in capacities))
              if (sum(d)-max(d))*safe_per_worker>=offered]
    return min(feasible,key=lambda d:(sum(d),max(d),d)) if feasible else None


class Tests(unittest.TestCase):
    def test_01_transfer(self):
        total,speedup,bandwidth=transfer_fixture(18,[8,2,8,1],64,8)
        self.assertEqual(total,19)
        self.assertAlmostEqual(speedup,18/19)
        self.assertEqual(bandwidth,7.8125)
        self.assertEqual(transfer_fixture(18,[8,1,8,1],64,8)[0],18)

    def test_02_coalescing(self):
        self.assertEqual(warp_sectors([4*i for i in range(32)]),(4,128,128))
        self.assertEqual(warp_sectors([32*i for i in range(32)]),(32,128,1024))
        self.assertEqual(warp_sectors([4*i+4 for i in range(32)]),(5,128,160))
        self.assertEqual(warp_sectors([31]),(2,4,64))
        self.assertEqual(warp_sectors([0]*32),(1,4,32))

    def test_03_stability(self):
        with self.assertRaises(OverflowError): exp(1000)
        probs=stable_softmax([1000,1001,1002])
        self.assertAlmostEqual(sum(probs),1)
        self.assertAlmostEqual(probs[-1],.6652409558)
        self.assertEqual((1e16+1)-1e16,0)
        self.assertEqual(fsum([1e16,1,-1e16]),1)
        with self.assertRaises(ValueError): stable_softmax([float("-inf")])

    def test_04_bounds(self):
        invalid=invalid_launch_indices(1000,256)
        self.assertEqual(len(invalid),24)
        self.assertEqual(divmod(invalid[0],256),(3,232))
        self.assertEqual(invalid[-1],1023)
        self.assertEqual(invalid_launch_indices(0,256),[])
        self.assertEqual(invalid_launch_indices(1024,256),[])

    def test_05_latency(self):
        self.assertEqual(latency_summary([100]*19+[900]),{"mean":140,"p50":100,"p95":100,"max":900})
        self.assertEqual(latency_summary([110]*18+[500]*2),{"mean":149,"p50":110,"p95":500,"max":500})

    def test_06_concurrency(self):
        rows=[(1,20,20,90),(4,65,64,140),(8,100,96,250),(16,110,60,600),(32,112,35,1700)]
        self.assertEqual(concurrency_choice(rows),(9.6,10,8))
        self.assertIsNone(concurrency_choice(rows,ttft_slo=50))

    def test_07_balancing(self):
        costs=[8,1,7,1,6,1]
        self.assertEqual(route_cost(costs,2,"round-robin"),[21,3])
        self.assertEqual(route_cost(costs,2,"least-work"),[10,14])
        self.assertEqual(sum(route_cost(costs,2,"least-work")),sum(costs))

    def test_08_oom_budget(self):
        self.assertEqual(kv_bytes(24,8,64,2,8192,8),3*1024**3)
        self.assertGreater(kv_bytes(24,8,64,2,8192,9),3*1024**3)
        self.assertEqual(kv_bytes(24,8,64,2,6144,8),int(2.25*1024**3))

    def test_09_quant(self):
        rows=[Candidate("BF16",920,430,84,28),Candidate("Q8",916,340,96,22),
              Candidate("Q4-A",900,250,142,17),Candidate("Q4-B",912,450,150,16)]
        self.assertEqual(quant_choice(rows,1000,920),["Q8"])
        self.assertEqual(quant_choice(rows,1000,920,mem_limit=20),[])

    def test_10_architecture(self):
        mha=kv_bytes(24,32,64,2,4096)
        gqa=kv_bytes(24,8,64,2,4096)
        self.assertEqual((mha,gqa),(768*1024**2,192*1024**2))
        self.assertEqual(mha/gqa,4)
        self.assertEqual(40_000_000_000*2,80_000_000_000)

    def test_11_regression(self):
        self.assertAlmostEqual(regression_ratio([99,100,101],[128,130,132]),1.3)
        self.assertEqual(strongest_ablation(100,{"tokenizer":100,"batching":125,"scheduler":101}),"batching")

    def test_12_capacity(self):
        self.assertEqual(replicas_for(18,5,.8),6)
        self.assertEqual(worst_node_remaining([3,3])*4,12)
        self.assertEqual((6-1)*4,20)

    def test_13_canary(self):
        self.assertAlmostEqual((19+100)/10000,.0119)
        self.assertEqual(canary_decision(100,500),"rollback")
        self.assertEqual(canary_decision(0,20),"wait")
        self.assertEqual(canary_decision(0,20,critical=True),"rollback")
        self.assertEqual(canary_decision(1,500),"continue-observing")

    def test_14_system_design(self):
        d=node_resilient_replicas([2,2,2],8,3)
        self.assertEqual(sum(d),5)
        self.assertEqual(sorted(d),[1,2,2])
        self.assertEqual(worst_node_remaining(d)*3,9)
        self.assertIsNone(node_resilient_replicas([2,2],8,3))


def cpu_copy(mib=32,repeats=9):
    """Real local CPU logical payload-copy rate, not memory-controller counters.
    Pre-allocated destination, three warmups; no GPU or PCIe calls.
    """
    if not 1<=mib<=128 or not 3<=repeats<=100:
        raise ValueError("bounded lab: 1..128 MiB and 3..100 repeats")
    source=bytearray([23])*(mib*1024**2)
    destination=bytearray(len(source))
    view=memoryview(destination)
    for _ in range(3): view[:]=source
    samples=[]
    for _ in range(repeats):
        start=perf_counter_ns()
        view[:]=source
        elapsed=perf_counter_ns()-start
        samples.append(elapsed/1e9)
    assert destination==source
    print(json.dumps({"measurement":"local CPU copy (logical payload bytes only)",
          "mib":mib,"repeats":repeats,"warmup":3,
          "median_ms":1000*median(samples),
          "median_gib_per_s":len(source)/1024**3/median(samples),
          "verified":True,"note":"not GPU transfer, not physical memory-bus bandwidth"},
          indent=2))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-copy",action="store_true")
    parser.add_argument("--mib",type=int,default=32)
    parser.add_argument("--repeats",type=int,default=9)
    args=parser.parse_args()
    if args.cpu_copy:
        cpu_copy(args.mib,args.repeats)
    else:
        unittest.main(argv=["performance_interview_labs.py"],verbosity=2)
