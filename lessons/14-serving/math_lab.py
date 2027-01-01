"""CPU math practice; no external dependencies, no GPU performance claim."""
def kv_per_token(l,h,d,b):return 2*l*h*d*b
assert kv_per_token(32,8,128,2)==128*1024
assert kv_per_token(32,8,128,2)*4096*3==1536*2**20
assert 4*50/2==100 and 20*.5==10
assert (10-8)*60==120
print("Serving capacity arithmetic (not real load test): PASS")
