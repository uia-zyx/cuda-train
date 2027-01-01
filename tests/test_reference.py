import math, random, sys, unittest
from pathlib import Path

for lesson in ("03-math","10-transformers","14-serving"):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lessons"/lesson))
from reference import softmax, rmsnorm, matmul, rope, causal_attention, online_attention, KVCache, quant_int8, dequant_int8, kv_bytes, roofline
from paged_cache import BlockPool
from scheduler import Request,simulate

class ReferenceTests(unittest.TestCase):
    def test_softmax_shift_and_sum(self):
        for row in ([1],[1000,1001,1002],[-1000,-1001],list(range(33))):
            a=softmax(row);b=softmax([x+10000 for x in row]);self.assertAlmostEqual(sum(a),1)
            for x,y in zip(a,b):self.assertAlmostEqual(x,y)
    def test_softmax_invalid(self):
        for x in ([],[float("nan")]):
            with self.assertRaises(ValueError):softmax(x)
    def test_rmsnorm(self):
        self.assertEqual(rmsnorm([0,0],[1,1]),[0,0])
        r=rmsnorm([3,4],[1,1]);self.assertAlmostEqual(sum(x*x for x in r)/2,1,places=5)
    def test_matrix(self):
        self.assertEqual(matmul([[1,2],[3,4]],[[5,6,7],[8,9,10]]),[[21,24,27],[47,54,61]])
        with self.assertRaises(ValueError):matmul([[1,2]],[[1]])
    def test_rope(self):
        x=[1,2,3,4,5,6];self.assertEqual(rope(x,0),x)
        self.assertAlmostEqual(sum(t*t for t in x),sum(t*t for t in rope(x,12345)))
    def test_attention(self):
        rng=random.Random(12)
        for n in (1,3,17):
            q=[[rng.uniform(-20,20) for _ in range(7)] for _ in range(n)]
            k=[[rng.uniform(-20,20) for _ in range(7)] for _ in range(n)]
            v=[[rng.uniform(-5,5) for _ in range(3)] for _ in range(n)]
            a=causal_attention(q,k,v);b=online_attention(q,k,v)
            cache=KVCache(n)
            for i in range(n):
                cache.append(k[i],v[i]);c=cache.decode(q[i])
                for x,y,z in zip(a[i],b[i],c):
                    self.assertAlmostEqual(x,y,places=11);self.assertAlmostEqual(x,z,places=11)
    def test_cache_guards(self):
        c=KVCache(1);c.append([1],[2])
        with self.assertRaises(ValueError):c.append([1],[2])
    def test_quant(self):
        for values in ([0]*5,[0,1,-1,0.2,0.15],list(range(-10,30))):
            q,s=quant_int8(values);d=dequant_int8(q,s)
            self.assertTrue(all(-127<=x<=127 for x in q));self.assertLessEqual(max(abs(x-y) for x,y in zip(values,d)),s/2+1e-12)
    def test_kv_size(self):
        self.assertEqual(kv_bytes(32,8,128,8192,1,2),2**30)
        with self.assertRaises(ValueError):kv_bytes(1,1,1,0,1,2)
    def test_roofline(self):
        self.assertEqual(roofline(100,50,1000,100),(2,200))
        self.assertEqual(roofline(1000,1,50,10),(1000,50))
    def test_paged_pool(self):
        p=BlockPool(3,4);p.append("a",5);p.append("b",4)
        self.assertEqual(p.locate("a",4),(1,0));before=list(p.free)
        with self.assertRaises(MemoryError):p.append("b",1)
        self.assertEqual(p.free,before);p.release("a");p.append("b",1)
        self.assertEqual(p.locate("b",4),(0,0))
    def test_scheduler(self):
        r=simulate([Request("a",0,3),Request("b",1,2),Request("c",1,1)],2)
        self.assertEqual(r["a"],{"ttft_ticks":1,"completion_ticks":3})
        self.assertEqual(r["b"],{"ttft_ticks":1,"completion_ticks":2})
        self.assertEqual(r["c"],{"ttft_ticks":3,"completion_ticks":3})
        self.assertEqual(simulate([],1),{})

if __name__=="__main__":unittest.main()
