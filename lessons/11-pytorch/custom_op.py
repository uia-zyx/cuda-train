"""Build and validate dispatcher registration, fake kernel, gradient and non-default stream."""
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

root=Path(__file__).resolve().parent
load(name="cuda_train_ops",sources=[str(root/"operator.cpp"),str(root/"operator_cuda.cu")],
     is_python_module=False,verbose=True,extra_cuda_cflags=["-O3"])

@torch.library.register_fake("cuda_train::scaled_relu")
def fake(x,a,b):
    if x.dtype!=torch.float32 or not x.is_contiguous():
        raise ValueError("contiguous FP32 required")
    return torch.empty_like(x)

def setup_context(ctx,inputs,output):
    x,a,b=inputs;ctx.save_for_backward(x);ctx.a=a;ctx.b=b
def backward(ctx,grad_output):
    x,=ctx.saved_tensors
    return grad_output*(x*ctx.a+ctx.b>0)*ctx.a,None,None
torch.library.register_autograd("cuda_train::scaled_relu",backward,setup_context=setup_context)

op=torch.ops.cuda_train.scaled_relu.default
for device in ("cpu","cuda"):
    for n in (0,1,33,1027):
        x=torch.randn(n,device=device,requires_grad=True)
        a,b=1.5,-0.75
        torch.testing.assert_close(op(x,a,b),torch.relu(x*a+b))
        g=torch.randn_like(x); grad=torch.autograd.grad(op(x,a,b),x,g)[0]
        ref=torch.autograd.grad(torch.relu(x*a+b),x,g)[0]
        torch.testing.assert_close(grad,ref)
        torch.library.opcheck(op,(x,a,b))
if torch.cuda.is_available():
    s=torch.cuda.Stream()
    with torch.cuda.stream(s):
        x=torch.randn(100003,device="cuda")
        y=op(x,1.5,-0.75);ref=torch.relu(x*1.5-0.75)
    s.synchronize();torch.testing.assert_close(y,ref)
print("custom op: forward/backward/opcheck/stream PASS")
