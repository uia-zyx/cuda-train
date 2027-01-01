"""Original CPU exercises. Pure Python always; optional NumPy/PyTorch CPU tests.
Run: python3 python_torch_depth_lab.py
Use --require-torch or --require-numpy to fail rather than skip if missing.
CUDA checks are deliberately separate, not implied by the CPU result.
"""
import argparse
import copy
import math
import struct
from array import array
from itertools import product


def close(a,b,tol=1e-8):
    assert math.isfinite(a) and abs(a-b)<=tol,(a,b)


def offset(index,shape,strides,base=0):
    """strides/base measured in elements, not bytes; positive dimensions here."""
    if len(index)!=len(shape) or len(shape)!=len(strides) or any(
        not 0<=i<n for i,n in zip(index,shape)
    ):
        raise IndexError(index)
    return base+sum(i*s for i,s in zip(index,strides))


def materialize(storage,shape,strides,base=0):
    return [storage[offset(index,shape,strides,base)]
            for index in product(*(range(n) for n in shape))]


def central_diff(f,x,h=1e-5):
    return (f(x+h)-f(x-h))/(2*h)


def vjp_toy(x,upstream):
    """f(x)=(x*x,3*x); derivative of weighted sum."""
    return upstream[0]*2*x+upstream[1]*3


def pure_python_checks():
    a=[[1,2],[3,4]]
    alias=a; shallow=a.copy(); deep=copy.deepcopy(a)
    a[0][0]=9
    assert alias[0][0]==shallow[0][0]==9 and deep[0][0]==1
    assert alias is a and shallow is not a and shallow[0] is a[0]
    print("Python alias, shallow/deep copy PASS")

    raw=bytearray([10,20,30,40])
    v=memoryview(raw)[1:3]
    v[0]=99
    assert raw==bytearray([10,99,30,40])
    copied=bytes(v);v[0]=77
    assert copied==bytes([99,30])
    v.release()
    packed=array("f",[1.,2.,3.,4.])
    print("buffer view/copy PASS; array('f') itemsize:",packed.itemsize)

    f32=struct.pack("<f",1.)
    assert f32==b"\x00\x00\x80\x3f"
    assert struct.unpack("<I",f32)[0]==0x3f800000
    print("float32 encoding and bit reinterpretation PASS")

    storage=list(range(6))
    assert materialize(storage,(2,3),(3,1))==[0,1,2,3,4,5]
    assert materialize(storage,(3,2),(1,3))==[0,3,1,4,2,5]
    assert materialize(storage,(2,2),(3,2))==[0,2,3,5]
    assert materialize(storage,(2,3),(-3,-1),5)==[5,4,3,2,1,0]
    assert materialize([7,8,9],(2,3),(0,1))==[7,8,9,7,8,9]
    print("stride/offset/transposed/negative/zero stride mathematical model PASS")

    # y = x*x+2*x; derivative 2*x+2. Two uses of x contribute.
    x=3.
    close(central_diff(lambda t:t*t+2*t,x),8.)
    close(vjp_toy(3.,[2.,4.]),24.)
    close(central_diff(lambda t:2*t*t+4*3*t,3.),24.)
    # Backprop through a broadcast bias: sum upstream gradients for repeated rows.
    upstream=[[1,2,3],[4,5,6]]
    db=[sum(row[j] for row in upstream) for j in range(3)]
    assert db==[5,7,9]
    print("gradient/VJP/broadcast reduction CPU math PASS")

    half_min=2**-24
    value=2**-26
    rounded=lambda t:struct.unpack("<e",struct.pack("<e",t))[0]
    assert rounded(value)==0.
    close(rounded(value*8)/8,value,1e-15)
    assert rounded(half_min)==half_min
    print("FP16 scale toy: unscaled",rounded(value),"scaled then unscaled",rounded(value*8)/8)


def numpy_checks(required):
    try:
        import numpy as np
    except ImportError:
        if required:raise
        print("NumPy not installed: real NumPy checks SKIPPED")
        return False

    x=np.arange(6,dtype=np.int32).reshape(2,3)
    t=x.T
    assert x.itemsize==4 and x.nbytes==24
    assert x.strides==(12,4)
    assert t.strides==(4,12)
    assert x.flags.c_contiguous and t.flags.f_contiguous
    assert not t.flags.c_contiguous and np.shares_memory(x,t)
    assert np.shares_memory(x,x[:,::2])
    s=x[:,::2]; s[1,1]=99
    assert x[1,2]==99
    chosen=x[[0,1],[1,2]]
    assert not np.shares_memory(chosen,x)
    chosen[0]=111
    assert x[0,1]!=111
    c=np.ascontiguousarray(t)
    assert c.flags.c_contiguous and not np.shares_memory(c,x)
    assert np.array_equal(c,t)
    assert t.reshape(-1).tolist()==t.flatten().tolist()
    assert not np.shares_memory(t.flatten(),x)
    reverse=x[:,::-1]
    assert reverse.strides[1]<0 and np.shares_memory(reverse,x)
    b=np.broadcast_to(np.array([1,2,3]),(2,3))
    assert b.strides[0]==0 and not b.flags.writeable

    floats=np.array([1.5,2.],dtype="<f4")
    bits=floats.view("<u4")
    ints=floats.astype(np.int32)
    assert bits[0]==0x3fc00000 and ints.tolist()==[1,2]
    assert np.shares_memory(bits,floats) and not np.shares_memory(ints,floats)
    raw=bytearray(4)
    frombuf=np.frombuffer(raw,dtype="<u4")
    frombuf[0]=0x01020304
    assert raw==bytearray([4,3,2,1])
    print("NumPy",np.__version__,"actual CPU checks PASS; strides bytes:",x.strides,t.strides,
          "payload bytes:",x.nbytes)
    return True


def torch_checks(required):
    try:
        import torch
    except ImportError:
        if required:raise
        print("PyTorch not installed: actual PyTorch CPU/CUDA checks SKIPPED")
        return False

    t=torch.arange(6,dtype=torch.float64).reshape(2,3)
    tr=t.t()
    assert t.stride()==(3,1) and tr.stride()==(1,3)
    assert t.is_contiguous() and not tr.is_contiguous()
    assert tr.untyped_storage().data_ptr()==t.untyped_storage().data_ptr()
    assert tr.contiguous().is_contiguous()
    assert tr.contiguous().untyped_storage().data_ptr()!=t.untyped_storage().data_ptr()
    try:tr.view(-1)
    except RuntimeError:pass
    else:raise AssertionError("incompatible view accepted")
    flat=tr.reshape(-1)
    assert flat.tolist()==[0.,3.,1.,4.,2.,5.]
    assert flat.untyped_storage().data_ptr()!=t.untyped_storage().data_ptr()
    s=t[1:]
    assert s.storage_offset()==3
    expand=torch.tensor([1.,2.,3.]).expand(2,3)
    assert expand.stride()==(0,1)

    try:import numpy as np
    except ImportError:print("PyTorch–NumPy bridge check SKIPPED (NumPy missing)")
    else:
        a=np.array([1.,2.],dtype=np.float32)
        h=torch.from_numpy(a)
        h[0]=7
        assert a[0]==7.
        j=torch.tensor(a);j[0]=12
        assert a[0]==7.
        assert torch.from_numpy(a).numpy().ctypes.data==a.ctypes.data

    x=torch.tensor(3.,dtype=torch.float64,requires_grad=True)
    mid=x*x
    assert x.is_leaf and not mid.is_leaf and mid.grad_fn is not None
    mid.retain_grad()
    y=mid+2*x
    y.backward()
    assert x.grad.item()==8 and mid.grad.item()==1
    (x*x).backward()
    assert x.grad.item()==14 # accumulation of a second forward
    x.grad=None
    (x*x).backward()
    assert x.grad.item()==6

    d=x.detach(); assert not d.requires_grad and d.data_ptr()==x.data_ptr()
    frozen=x.detach().clone(); assert frozen.data_ptr()!=x.data_ptr()
    with torch.no_grad():z=x*x
    assert not z.requires_grad
    with torch.inference_mode():z=x*x
    assert not z.requires_grad and z.is_inference()
    dropout=torch.nn.Dropout(p=0.5);dropout.eval()
    tmp=torch.ones(3,requires_grad=True)
    assert dropout(tmp).requires_grad

    # Mutation invalidates values saved for backward.
    u=torch.tensor([2.,3.],requires_grad=True)
    y=(u*u).sum()
    with torch.no_grad():u.add_(1)
    try:y.backward()
    except RuntimeError:pass
    else:raise AssertionError("saved tensor mutation not detected")

    p=torch.tensor([.4,-.7],dtype=torch.double,requires_grad=True)
    assert torch.autograd.gradcheck(lambda z:z.sin()+z*z,(p,))
    # Out-of-place custom op, NumPy not required: demonstration of API schema/fake/autograd.
    if hasattr(torch.library,"custom_op") and hasattr(torch.library,"opcheck"):
        @torch.library.custom_op("depth_lab::squared",mutates_args=())
        def squared(z:torch.Tensor)->torch.Tensor:
            return z*z
        @squared.register_fake
        def fake(z):
            return torch.empty_like(z)
        def setup_context(ctx,inputs,output):
            ctx.save_for_backward(inputs[0])
        def backward(ctx,grad_output):
            (z,)=ctx.saved_tensors
            return grad_output*2*z
        squared.register_autograd(backward,setup_context=setup_context)
        torch.library.opcheck(squared,(p,))
        assert torch.autograd.gradcheck(squared,(p,))
        torch.testing.assert_close(squared(p),p*p)
        print("Custom CPU op schema/fake/opcheck/gradcheck PASS")
    else:
        print("Custom op API check SKIPPED (older PyTorch)")

    # Actual CPU profiler: only check operator presence, not a latency claim.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True,profile_memory=True) as prof:
        s=torch.ones((3,4))
        s=s.t().contiguous()
    assert any(event.key=="aten::contiguous" for event in prof.key_averages())
    print("PyTorch",torch.__version__,"actual CPU checks PASS; CUDA available:",
          torch.cuda.is_available(),"(no GPU checks performed)")
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--require-numpy",action="store_true")
    parser.add_argument("--require-torch",action="store_true")
    args=parser.parse_args()
    pure_python_checks()
    np_ok=numpy_checks(args.require_numpy)
    torch_ok=torch_checks(args.require_torch)
    print("CPU summary: Python PASS; NumPy", "PASS" if np_ok else "SKIP",
          "; PyTorch", "PASS" if torch_ok else "SKIP", "; GPU not tested")


if __name__=="__main__":
    main()
