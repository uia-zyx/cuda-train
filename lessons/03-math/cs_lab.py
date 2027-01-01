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
