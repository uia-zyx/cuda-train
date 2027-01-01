#!/usr/bin/env python3
"""Deterministic CPU arithmetic for CUDA kernel engineering; no GPU claims."""
from collections import Counter
from math import ceil
from heapq import heappush, heappop


def sectors(stride, offset=0, size=4, lanes=32):
    return len({a//32 for i in range(lanes) for a in range(offset+i*stride, offset+i*stride+size)})


def shared_conflict(stride):
    return max(Counter(w%32 for w in set(i*stride for i in range(32))).values())


def occupancy_upper_bound(threads, regs, shared_kib):
    # Educational A40/SM86 bound, ignores allocation granularity/carveout.
    return min(65536//(threads*regs),48//ceil(threads/32),100//shared_kib,16)


def ranks(lanes, base):
    mask=sum(1<<i for i in lanes)
    return [base+(mask&((1<<i)-1)).bit_count() for i in lanes]


def dynamic_queue(costs, workers):
    free=[0]*workers
    for cost in costs: heappush(free,heappop(free)+cost)
    return max(free)


def pipeline_ideal(n, copy, compute):
    return 0 if n==0 else copy+(n-1)*max(copy,compute)+compute


def test():
    assert [sectors(4),sectors(4,4),sectors(8),sectors(32)] == [4,5,8,32]
    assert [shared_conflict(s) for s in (0,1,2,16,32,33)] == [1,1,2,16,32,1]
    assert all(len({c ^ r for c in range(32)})==32 for r in range(32))
    assert occupancy_upper_bound(256,64,32)==3
    assert occupancy_upper_bound(256,32,32)==3
    assert ranks([1,4,5,31],100)==[100,101,102,103]
    assert dynamic_queue([9,1,1,1,1,1],2)==9
    assert pipeline_ideal(10,4,6)==64
    assert 2*64*64*2==16384 # two TMA FP16 tiles
    assert 2*(64*32+32*64)==8192 # shared stage
    assert 2*(4-1)/4*256==384 # ring all-reduce MiB per rank
    assert (22/20-1)>.05 # regression gate rejects this device
    print('PASS: 12 CPU arithmetic checks; this does not prove CUDA performance or correctness.')


if __name__=='__main__': test()
