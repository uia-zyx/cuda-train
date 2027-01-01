#!/usr/bin/env python3
"""CPU references for the vLLM source-study lessons, NOT an engine implementation."""
from collections import Counter
from math import ceil, exp, isclose
from bisect import bisect_left
from itertools import accumulate
import unittest


class ToyBlockPool:
    """Fixed blocks with atomic-in-the-model allocation and shared immutable refs.

    This is single-threaded; no GPU event/lifetime, prefix hashing, eviction or
    DCP implementation. Only teaches the capacity/reference-count contract.
    Reuse after actual GPU jobs would require synchronized lifetime ordering.
    """
    def __init__(self, blocks):
        if blocks < 1:
            raise ValueError('blocks')
        self.capacity = blocks
        self.free = set(range(blocks))
        self.refs = Counter()
        self.requests = {}

    def allocate(self, req, count, share=()):
        if req in self.requests or count < 0:
            raise ValueError('invalid request')
        share = tuple(share)
        if len(set(share)) != len(share) or any(self.refs[b] < 1 for b in share):
            raise ValueError('invalid shared block')
        if count > len(self.free):
            return None  # state unchanged even when share references supplied
        new = tuple(sorted(self.free)[:count])
        self.free.difference_update(new)
        owned = share + new
        self.requests[req] = owned
        self.refs.update(owned)
        self.check()
        return owned

    def cancel(self, req):
        # Idempotent cancellation for unique request lifecycle IDs only.
        for b in self.requests.pop(req, ()):
            self.refs[b] -= 1
            if self.refs[b] == 0:
                del self.refs[b]
                self.free.add(b)
        self.check()

    def check(self):
        assert self.refs == Counter(b for owned in self.requests.values() for b in owned)
        assert not self.free.intersection(self.refs)
        assert self.free.union(self.refs) == set(range(self.capacity))


def allocate_budget(wants, budget):
    if budget < 0 or any(w < 0 for w in wants):
        raise ValueError('negative budget/wants')
    assigned=[]
    for w in wants:
        n=min(w,budget)
        assigned.append(n)
        budget-=n
    return assigned


def blocks_needed(computed,new,lookahead,existing,page,max_len):
    if min(computed,new,lookahead,existing,max_len) < 0 or page <= 0:
        raise ValueError('invalid counts')
    return max(0,ceil(min(computed+new+lookahead,max_len)/page)-existing)


def reference_slots(table, page, positions):
    """One group, no DCP, no sentinel padding. Reject invalid positions."""
    if page<=0 or any(p<0 or p//page>=len(table) for p in positions):
        raise ValueError('position not mapped')
    return [table[p//page]*page+p%page for p in positions]


def graph_bucket(sizes,n):
    if n<1:
        raise ValueError('empty graph input')
    i=bisect_left(sizes,n)
    return sizes[i] if i<len(sizes) else None


def select_backend(candidates,force=None):
    """Teaching model: candidate map is ordered, value None means valid."""
    if force is not None:
        if force not in candidates or candidates[force] is not None:
            raise ValueError(f'forced backend invalid: {candidates.get(force,"missing")}')
        return force
    for name,error in candidates.items():
        if error is None:
            return name
    raise ValueError('no valid backend')


def softmax(values):
    m=max(values)
    e=[exp(x-m) for x in values]
    return [v/sum(e) for v in e]


def latency_metrics(times, output_tokens):
    """All timestamps local and monotonically ordered; event ITL is just proxy."""
    if len(times)<2 or output_tokens<1 or list(times)!=sorted(times):
        raise ValueError('invalid event stream')
    start,*chunks=times
    ttft=chunks[0]-start
    latency=chunks[-1]-start
    return ttft,[b-a for a,b in zip(chunks,chunks[1:])], ((latency-ttft)/(output_tokens-1) if output_tokens>1 else None)


def perplexity(logprobs):
    if not logprobs or any(v is None or v>0 for v in logprobs):
        raise ValueError('expected complete valid reference logprobs')
    return exp(-sum(logprobs)/len(logprobs))


class Tests(unittest.TestCase):
    def test_pool_shared_cancel(self):
        p=ToyBlockPool(5)
        a=p.allocate('A',3)
        b=p.allocate('B',1,share=a[:2])
        self.assertEqual(p.refs[a[0]],2)
        p.cancel('A');p.cancel('A')
        self.assertEqual(p.refs[a[0]],1)
        self.assertIn(a[2],p.free)
        self.assertEqual(p.requests['B'],b)
        p.cancel('B')
        self.assertEqual(len(p.free),5)

    def test_pool_fail_atomicity(self):
        p=ToyBlockPool(3); a=p.allocate('a',2)
        before=(p.free.copy(),p.refs.copy(),p.requests.copy())
        self.assertIsNone(p.allocate('b',2,share=a[:1]))
        self.assertEqual(before,(p.free,p.refs,p.requests))

    def test_block_need_lookahead(self):
        self.assertEqual(blocks_needed(48,5,4,3,16,4096),1)
        self.assertEqual(blocks_needed(48,1,16,3,16,64),1)

    def test_budget(self):
        self.assertEqual(allocate_budget([1,20,200],12),[1,11,0])

    def test_slot_offsets(self):
        self.assertEqual(reference_slots([9,2],4,[3,4,5]),[39,8,9])
        self.assertEqual(list(accumulate([0,3,1])),[0,3,4])
        with self.assertRaises(ValueError): reference_slots([9,2],4,[8])

    def test_softmax(self):
        self.assertTrue(isclose(softmax([2,1,0])[0],0.6652409558,abs_tol=1e-8))
        self.assertGreater(softmax([4,2,0])[0],softmax([2,1,0])[0])

    def test_graph_dispatch(self):
        self.assertEqual(graph_bucket([8,16,32,64],17),32)
        self.assertIsNone(graph_bucket([8,16,32,64],200))

    def test_backend(self):
        candidates={'A':'head_dim','B':'ImportError','C':None}
        self.assertEqual(select_backend(candidates),'C')
        with self.assertRaises(ValueError): select_backend(candidates,'A')

    def test_trace_timing(self):
        self.assertEqual(sum([4,8,22,2,4]),40)
        self.assertEqual(latency_metrics([0,50,90,150],5),(50,[40,60],25))
        self.assertEqual(latency_metrics([0,50],1),(50,[],None))

    def test_goodput(self):
        self.assertLess(85/100,96/100)
        self.assertTrue(isclose(2/12,0.1666666667,abs_tol=1e-8))

    def test_memory_budget(self):
        self.assertTrue(isclose(48*.8-22-4,12.4))
        self.assertTrue(isclose(48*.8-22-8,8.4))

    def test_ppl(self):
        self.assertTrue(isclose(perplexity([-.3,-.7,-1.,-.4])/perplexity([-.2,-.5,-1.,-.3]),exp(.1)))
        with self.assertRaises(ValueError): perplexity([-.3,None,-.7])


if __name__=='__main__': unittest.main(verbosity=2)
