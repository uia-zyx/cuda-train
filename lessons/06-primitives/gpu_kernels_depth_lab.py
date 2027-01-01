"""Математические модели GPU-практикума. Python 3.10+, только CPU."""
import math
import random
import statistics
import struct
import unittest

def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]

def sum32(xs):
    s = 0.0
    for x in xs:
        s = f32(s + f32(x))
    return s

def fixed_tree(xs):
    a = [f32(x) for x in xs]
    while len(a) > 1:
        a = [f32(a[i] + a[i+1]) if i+1 < len(a) else a[i]
             for i in range(0, len(a), 2)]
    return a[0] if a else 0.0

def segmented_sum(values, offsets):
    if not offsets or offsets[0] != 0 or offsets[-1] != len(values) or any(
        b < a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("invalid offsets")
    return [math.fsum(values[a:b]) for a, b in zip(offsets, offsets[1:])]

def csr_mv(rowptr, cols, values, x):
    if len(cols) != len(values):
        raise ValueError("invalid nnz")
    if any(not 0 <= c < len(x) for c in cols):
        raise ValueError("column out of range")
    return segmented_sum([v*x[c] for v,c in zip(values,cols)], rowptr)

def prefix_compact(xs, predicate):
    flags = [int(predicate(x)) for x in xs]
    scan, n = [], 0
    for f in flags:
        scan.append(n); n += f
    out = [None] * n
    for x, f, i in zip(xs, flags, scan):
        if f: out[i] = x
    return scan, out

def histogram_partitions(xs, bins, width):
    if width <= 0 or bins <= 0 or any(not 0 <= x < bins for x in xs):
        raise ValueError("invalid input")
    parts=[]
    for i in range(0,len(xs),width):
        row=[0]*bins
        for x in xs[i:i+width]: row[x]+=1
        parts.append(row)
    result=[sum(row[b] for row in parts) for b in range(bins)]
    return result, sum(sum(c>0 for c in row) for row in parts)

def welford(xs):
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return n, mean, m2

def merge_stats(a,b):
    na,ma,sa=a; nb,mb,sb=b
    if not na: return b
    if not nb: return a
    d=mb-ma
    n=na+nb
    return n, ma+d*nb/n, sa+sb+d*d*na*nb/n

def fused_epilogue(a,b,bias):
    return [max(0.0, x+y+z) for x,y,z in zip(a,b,bias,strict=True)]

def matmul_splitk(a,b,kparts):
    m=len(a); k=len(a[0]); n=len(b[0])
    if len(b)!=k or kparts<1 or kparts>k:
        raise ValueError("invalid shape or split")
    bounds=[i*k//kparts for i in range(kparts+1)]
    parts=[[[math.fsum(a[i][p]*b[p][j] for p in range(s,t))
             for j in range(n)] for i in range(m)] for s,t in zip(bounds,bounds[1:])]
    return [[math.fsum(a[i][j] for a in parts) for j in range(n)] for i in range(m)]

def padded_work(lengths, multiple=1):
    if multiple<1 or any(n<0 for n in lengths):
        raise ValueError("invalid length")
    pad=lambda n: ((n+multiple-1)//multiple)*multiple
    return sum(lengths),len(lengths)*pad(max(lengths,default=0)),sum(pad(n) for n in lengths)

def tile_wave(tiles, slots):
    if tiles<0 or slots<1: raise ValueError("invalid launch")
    waves=(tiles+slots-1)//slots
    return waves, tiles/(waves*slots) if waves else 0.0

def gather_rows(data,row_stride,nrows,width):
    if row_stride<width or nrows<0 or width<0 or (nrows and (nrows-1)*row_stride+width>len(data)):
        raise ValueError("bad view")
    return [data[i*row_stride+j] for i in range(nrows) for j in range(width)]

def online_softmax_merge(a,b):
    ma,sa=a; mb,sb=b
    if sa==0: return b
    if sb==0: return a
    m=max(ma,mb)
    return m, sa*math.exp(ma-m)+sb*math.exp(mb-m)

def softmax_stats(xs):
    if not xs: return -math.inf,0.0
    m=max(xs)
    return m, math.fsum(math.exp(x-m) for x in xs)

def compare(reference, candidate, atol, rtol):
    if len(reference)!=len(candidate) or atol<0 or rtol<0:
        raise ValueError("bad contract")
    fail=[]
    for i,(r,c) in enumerate(zip(reference,candidate)):
        if not math.isfinite(r) or not math.isfinite(c) or abs(c-r)>atol+rtol*abs(r):
            fail.append(i)
    return fail

def acceptance(base_ms, candidate_ms, failures, max_regression=0.02):
    if (not base_ms or not candidate_ms or
        any(x<=0 or not math.isfinite(x) for x in list(base_ms)+list(candidate_ms))):
        raise ValueError("invalid timings")
    ratio=statistics.median(candidate_ms)/statistics.median(base_ms)
    return not failures and ratio<=1+max_regression, ratio

class TestKernelMath(unittest.TestCase):
    def test_rounding(self):
        self.assertEqual(sum32([2**24,1,-2**24]),0)
        self.assertEqual(sum32([2**24,-2**24,1]),1)
        self.assertEqual(math.fsum([2**24,1,-2**24]),1)
        self.assertEqual(fixed_tree([1,2,3,4,5]),15)

    def test_segment(self):
        self.assertEqual(segmented_sum([2,4,9],[0,2,2,3]),[6,0,9])
        for bad in ([1,3],[0,4],[0,3,2,3],[]):
            with self.assertRaises(ValueError): segmented_sum([2,4,9],bad)

    def test_csr(self):
        self.assertEqual(csr_mv([0,2,2,3],[0,2,1],[2,4,5],[3,7,10]),[46,0,35])
        with self.assertRaises(ValueError): csr_mv([0,1],[3],[1],[2])

    def test_compact(self):
        rng=random.Random(8)
        for n in [0,1,31,32,33,1025]:
            xs=[rng.randrange(100) for _ in range(n)]
            _,out=prefix_compact(xs,lambda x:x%3==0)
            self.assertEqual(out,[x for x in xs if x%3==0])

    def test_histogram(self):
        self.assertEqual(histogram_partitions([0]*32+[1]*32,4,32),([32,32,0,0],2))
        self.assertEqual(histogram_partitions(list(range(4))*8,4,32),([8]*4,4))

    def test_welford(self):
        x=[1e9+v for v in [1,2,3,4,5]]
        n,m,m2=merge_stats(welford(x[:2]),welford(x[2:]))
        self.assertEqual(n,5); self.assertAlmostEqual(m,1e9+3)
        self.assertAlmostEqual(m2/n,2)

    def test_fusion(self):
        self.assertEqual(fused_epilogue([2,-1],[3,-2],[1,1]),[6,0])
        with self.assertRaises(ValueError): fused_epilogue([1],[],[2])

    def test_splitk(self):
        a=[[1,2,3],[-1,0,4]]; b=[[1,2],[3,4],[5,6]]
        for k in [1,2,3]:
            self.assertEqual(matmul_splitk(a,b,k),[[22,28],[19,22]])

    def test_ragged(self):
        self.assertEqual(padded_work([1,3,100],16),(104,336,144))
        self.assertEqual(padded_work([],16),(0,0,0))

    def test_waves(self):
        self.assertEqual(tile_wave(129,128),(2,129/256))
        self.assertEqual(tile_wave(0,128),(0,0.0))

    def test_view(self):
        self.assertEqual(gather_rows([1,2,9,3,4,9],3,2,2),[1,2,3,4])
        with self.assertRaises(ValueError): gather_rows([1],3,2,2)

    def test_softmax(self):
        xs=[1000.,1001.,999.,1002.]
        a=online_softmax_merge(softmax_stats(xs[:2]),softmax_stats(xs[2:]))
        self.assertEqual(a[0],1002)
        self.assertAlmostEqual(a[1],softmax_stats(xs)[1])
        self.assertEqual(online_softmax_merge((-math.inf,0.0),a),a)

    def test_tolerance(self):
        self.assertEqual(compare([0,1000,1],[1e-7,1000.1,1.1],1e-6,1e-3),[2])
        self.assertEqual(compare([0],[math.nan],1,1),[0])
        self.assertEqual(compare([math.inf],[math.inf],1,1),[0])

    def test_acceptance(self):
        self.assertEqual(acceptance([10,11,12],[8,9,10],[]),(True,9/11))
        self.assertFalse(acceptance([10],[1],[0])[0])
        self.assertFalse(acceptance([10],[11],[])[0])
        with self.assertRaises(ValueError): acceptance([0],[1],[])

if __name__=="__main__":
    unittest.main(verbosity=2)
