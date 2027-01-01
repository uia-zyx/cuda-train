"""Оригинальные CPU вычисления по форматам. НЕ аппаратный NVFP4/MXFP4 storage."""
import math
E2M1=(0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0)
def finite(values):
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("finite, nonempty block")
def encode_e2m1(x):
    if not math.isfinite(x):raise ValueError("finite only")
    # Nearest-even by low three code bits at ties, saturate to max.
    magnitude=min(abs(x),6.0)
    code=min(range(8),key=lambda i:(abs(E2M1[i]-magnitude),i%2,i))
    return code | (8 if math.copysign(1,x)<0 else 0)
def decode_e2m1(code):
    if not 0<=code<16:raise ValueError("nibble")
    return E2M1[code&7]*(-1 if code&8 else 1)
def pack_fp4(codes):
    if any(not isinstance(c,int) or not 0<=c<16 for c in codes):raise ValueError("nibble")
    return bytes(codes[i] | ((codes[i+1] if i+1<len(codes) else 0)<<4) for i in range(0,len(codes),2))
def unpack_fp4(data,n):
    if n<0 or (n+1)//2!=len(data):raise ValueError("packed length")
    return [((data[i//2]>>(4*(i%2)))&15) for i in range(n)]
def symmetric(values,bits):
    finite(values)
    if bits not in (4,8):raise ValueError("bits")
    qmax=2**(bits-1)-1
    s=max(map(abs,values))/qmax or 1.0
    q=[max(-qmax,min(qmax,round(x/s))) for x in values]
    return s,q,[v*s for v in q]
def mx_reference(values):
    """Illustrative one-block 32-element E8M0 power-of-two ceiling recipe."""
    finite(values)
    if len(values)>32:raise ValueError("max 32 elements")
    amax=max(map(abs,values))
    exp=math.ceil(math.log2(amax/6)) if amax else 0
    if not -127<=exp<=127:raise ValueError("E8M0 scale range")
    s=2.0**exp
    codes=[encode_e2m1(x/s) for x in values]
    return s,codes,[s*decode_e2m1(c) for c in codes]
def e4m3fn_scales():
    # Positive finite representable E4M3FN scale values (no negative or NaN).
    return sorted({m*2**-9 if e==0 else (1+m/8)*2**(e-7)
                   for e in range(16) for m in range(8) if not(e==15 and m==7)})
SCALES=e4m3fn_scales()
def nv_reference(values,block=16):
    """Educational dual scaling with upward E4M3FN scale choice.
    Logical codes/scales only; not NVIDIA hardware recipe/packing/switching.
    """
    finite(values)
    if block!=16:raise ValueError("reference block size 16")
    g=max(map(abs,values))/(6*448) or 1.0
    scales=[];codes=[];decoded=[]
    for i in range(0,len(values),block):
        part=values[i:i+block]; raw=max(map(abs,part))/(6*g)
        scale=next((v for v in SCALES if v>=raw and v>0),448.0)
        q=[encode_e2m1(x/(g*scale)) for x in part]
        scales.append(scale);codes.extend(q);decoded.extend([g*scale*decode_e2m1(c) for c in q])
    return g,scales,codes,decoded
def error(a,b):
    if len(a)!=len(b) or not a:raise ValueError("length")
    return max(abs(x-y) for x,y in zip(a,b)),math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/len(a))
if __name__=="__main__":
    assert [decode_e2m1(i) for i in range(8)]==list(E2M1)
    assert decode_e2m1(encode_e2m1(-3.0))==-3.0
    assert decode_e2m1(encode_e2m1(99))==6.0
    assert pack_fp4([3,6])==bytes([0x63])
    assert unpack_fp4(pack_fp4([3,6,9]),3)==[3,6,9]
    s,q,dec=symmetric([-1,.3,1],4)
    assert q==[-7,2,7] and error([-1,.3,1],dec)[0]<=s/2
    scale,codes,dec=mx_reference([10,1,0])
    assert scale==2 and all(abs(x)<=6*scale for x in dec)
    g,scales,codes,dec=nv_reference([0.0]*16+[10.0,3.0,1.0])
    assert len(scales)==2 and len(codes)==19 and all(math.isfinite(x) for x in dec)
    print("Учебный MX scale:",scale,"NV global/block scales:",g,scales)
    print("CPU reference FP4/INT4: PASS; GPU speed not measured")
