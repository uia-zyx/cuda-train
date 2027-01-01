"""Оригинальные примеры информатики; запускаются без CUDA и зависимостей."""
from collections import deque
from dataclasses import dataclass

def signed8(bits: int) -> int:
    if not 0 <= bits <= 255:
        raise ValueError("один байт")
    return bits - 256 if bits & 128 else bits

def first_index(a: list[int], target: int) -> int:
    """Первый равный индекс в отсортированном массиве."""
    lo, hi = 0, len(a)
    while lo < hi:
        mid = lo + (hi-lo)//2
        if a[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(a) and a[lo] == target else -1

def shortest_path(graph: dict, start: str, goal: str):
    q = deque([start])
    parent = {start: None}
    while q:
        u = q.popleft()
        if u == goal:
            path = []
            while u is not None:
                path.append(u)
                u = parent[u]
            return path[::-1]
        for v in graph.get(u, []):
            if v not in parent:
                parent[v] = u
                q.append(v)
    return None

@dataclass(frozen=True)
class Request:
    id: str
    tokens: int

class BoundedQueue:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity")
        self.capacity = capacity
        self.q = deque()
    def admit(self, request: Request):
        if request.tokens <= 0 or any(r.id == request.id for r in self.q):
            raise ValueError("invalid or duplicate")
        if len(self.q) >= self.capacity:
            return False
        self.q.append(request)
        return True
    def cancel(self, ident):
        for r in self.q:
            if r.id == ident:
                self.q.remove(r)
                return True
        return False

if __name__ == "__main__":
    # Numeric walkthroughs used in CS_FOUNDATIONS.md.
    assert [(flags & 4) != 0 for flags in (0,4,7,8,12)] == [False,True,True,False,True]
    seq=list(range(2,33,2))
    assert first_index(seq,30)==14 and first_index(seq,2)==0 and first_index(seq,33)==-1
    lo,hi=0,len(seq)
    trace=[]
    while lo<hi:
        mid=lo+(hi-lo)//2
        trace.append((lo,hi,mid,seq[mid]))
        if seq[mid]<30:lo=mid+1
        else:hi=mid
    assert trace==[(0,16,8,18),(9,16,12,26),(13,16,14,30),(13,14,13,28)]
    assert lo==hi==14
    assert [1,4,16,16*4,16**2]==[1,4,16,64,256]
    # Toy string hash collisions: exact equality, not merely the bucket.
    def toy_hash(text):
        return sum(ord(ch) for ch in text)
    buckets=[[],[],[],[]]
    for key,value in [("ab",10),("ba",20)]:
        buckets[toy_hash(key)%len(buckets)].append((key,value))
    assert toy_hash("ab")==toy_hash("ba")==195
    assert [v for k,v in buckets[3] if k=="ba"]==[20]
    assert [i*8 for i in range(4)]==[0,8,16,24]
    assert [i*4 for i in range(4)]==[0,4,8,12]
    assert divmod(70,32)==(2,6)
    assert (8*2+2*20)/10==5.6
    print("Учебные примеры: маска, 16 ячеек, хеш-коллизия, AoS/SoA, lane, cache PASS")
    assert signed8(253) == -3 and signed8(127) == 127
    assert signed8(128) == -128 and signed8(0) == 0
    assert 13 & 6 == 4 and 13 | 6 == 15
    assert first_index([], 5) == -1
    assert first_index([1,2,2,2,7], 2) == 1
    assert first_index([1,2,7], 3) == -1
    g = {"a":["b","c"], "b":["d"], "c":["d"], "d":[]}
    assert shortest_path(g,"a","d") == ["a","b","d"]
    assert shortest_path(g,"d","a") is None
    q=BoundedQueue(2)
    assert q.admit(Request("a",10)) and q.admit(Request("b",20))
    assert not q.admit(Request("c",1))
    assert q.cancel("a") and q.admit(Request("c",1))
    assert [r.id for r in q.q] == ["b","c"]
    print("Биты, бинарный поиск, граф BFS и ограниченная очередь: PASS")
