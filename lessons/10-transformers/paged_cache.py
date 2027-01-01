"""Small deterministic block allocator, an illustration of PagedAttention, not a GPU server."""
class BlockPool:
    def __init__(self, blocks, block_size):
        if min(blocks,block_size)<1:raise ValueError("positive capacity")
        self.block_size=block_size;self.free=list(range(blocks));self.requests={}
    def append(self,request,n=1):
        if not isinstance(n,int) or n<=0:raise ValueError("positive tokens")
        used,tables=self.requests.get(request,(0,[]))
        needed=(used+n+self.block_size-1)//self.block_size-len(tables)
        if needed>len(self.free):raise MemoryError("cache full") # no partial mutation
        new=tables+self.free[:needed];del self.free[:needed]
        self.requests[request]=(used+n,new)
        return new[-1],(used+n-1)%self.block_size
    def locate(self,request,pos):
        used,table=self.requests[request]
        if pos<0 or pos>=used:raise IndexError(pos)
        return table[pos//self.block_size],pos%self.block_size
    def release(self,request):
        _,blocks=self.requests.pop(request);self.free.extend(blocks);self.free.sort()

if __name__=="__main__":
    p=BlockPool(4,4);p.append("a",5);p.append("b",3);print(p.requests,p.locate("a",4));p.release("a");print(p.free)
