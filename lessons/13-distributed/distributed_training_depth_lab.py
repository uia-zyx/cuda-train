#!/usr/bin/env python3
"""CPU arithmetic and optional real, small PyTorch DDP test. No GPU benchmarks."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from itertools import product


def rank_coordinate(rank, dimensions):
    coords=list(product(*(range(n) for n in dimensions)))
    return coords[rank]


def weighted_gradient(sums, counts):
    if len(sums)!=len(counts) or not counts or any(n<0 for n in counts) or sum(counts)==0:
        raise ValueError('invalid global token count')
    return sum(sums)/sum(counts)


def adamw_step(w,g,lr=.1,wd=.01,b1=.9,b2=.999,t=1,m=0.,v=0.,eps=1e-8):
    m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g
    return w*(1-lr*wd)-lr*(m/(1-b1**t))/(math.sqrt(v/(1-b2**t))+eps),m,v


def zero_bytes(p,d,w=2,g=2,o=12):
    if min(p,d)<=0: raise ValueError('positive p,d')
    return [p*(w+g+o),p*(w+g+o/d),p*(w+(g+o)/d),p*(w+g+o)/d]


def linear_and_grad(x,w,dy):
    n=len(x); m=len(dy)
    y=[sum(x[i]*w[i][j] for i in range(n)) for j in range(m)]
    dx=[sum(w[i][j]*dy[j] for j in range(m)) for i in range(n)]
    dw=[[x[i]*dy[j] for j in range(m)] for i in range(n)]
    return y,dx,dw


def context_merge(chunks):
    """Reference merge of scalar scores/values for one query; masks excluded."""
    valid=[(s,v) for ch in chunks for s,v in ch if s != -math.inf]
    if not valid: raise ValueError('all masked')
    states=[]
    for ch in chunks:
        ch=[(s,v) for s,v in ch if s != -math.inf]
        if not ch: continue
        m=max(s for s,_ in ch); z=sum(math.exp(s-m) for s,_ in ch)
        n=sum(math.exp(s-m)*v for s,v in ch); states.append((m,z,n))
    M=max(m for m,_,_ in states)
    return sum(n*math.exp(m-M) for m,z,n in states)/sum(z*math.exp(m-M) for m,z,n in states)


def global_clip(shards, threshold):
    norm=math.sqrt(sum(g*g for shard in shards for g in shard))
    scale=min(1.,threshold/norm) if norm else 1.
    return norm, [[g*scale for g in shard] for shard in shards]


def save_snapshot(path, state):
    """Toy single-host atomic replace; NOT a distributed commit protocol."""
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(state,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


class Tests(unittest.TestCase):
    def test_mesh(self): self.assertEqual(rank_coordinate(13,[2,2,2,2]),(1,1,0,1))
    def test_gradient(self):
        self.assertEqual(weighted_gradient([6,6],[2,6]),1.5)
        with self.assertRaises(ValueError): weighted_gradient([0,0],[0,0])
    def test_accumulation(self):
        grad_micro=[[3,3],[1,1,1,1,1,1]]
        self.assertEqual(sum(sum(row) for row in grad_micro)/8,1.5)
    def test_adamw(self): self.assertAlmostEqual(adamw_step(1.,2.)[0],.899)
    def test_zero(self): self.assertEqual([x/1e9 for x in zero_bytes(7_000_000_000,4)],[112,49,38.5,28])
    def test_fsdp_group_peak(self): self.assertEqual((8/4+8,8/4+1,8/4+2),(10,3,4))
    def test_tp_forward_backward(self):
        y,dx,dw=linear_and_grad([1,2],[[3,4],[5,6]],[1,2])
        self.assertEqual((y,dx,dw),([13,16],[11,17],[[1,2],[2,4]]))
        self.assertEqual([3+10,4+12],y);self.assertEqual([3+8,5+12],dx)
    def test_pipeline_bubble(self): self.assertAlmostEqual((4-1)/(8+4-1),3/11)
    def test_context_merge(self):
        chunks=[[(1000.,1.),(1001.,2.)],[(1002.,4.),(-math.inf,100.)],[]]
        all_values=[(s,v) for c in chunks for s,v in c if s!=-math.inf]
        m=max(s for s,v in all_values)
        expected=sum(math.exp(s-m)*v for s,v in all_values)/sum(math.exp(s-m) for s,v in all_values)
        self.assertAlmostEqual(context_merge(chunks),expected)
        with self.assertRaises(ValueError):context_merge([[(-math.inf,0.)]])
    def test_nccl_ring(self): self.assertEqual(2*(4-1)/4*256,384)
    def test_activation_checkpoint(self):self.assertEqual((12*2,(12//3+3)*2),(24,14))
    def test_global_clip(self):
        norm,out=global_clip([[3],[4]],1.)
        self.assertEqual(norm,5.);self.assertAlmostEqual(out[0][0],.6);self.assertAlmostEqual(out[1][0],.8)
    def test_oom_accounting(self): self.assertEqual(48-30-10-3-2,3)
    def test_recovery(self):
        def step(state,g):
            w,m,v=adamw_step(state['w'],g,t=state['step']+1,m=state['m'],v=state['v'])
            return dict(w=w,m=m,v=v,step=state['step']+1)
        initial=dict(w=1.,m=0.,v=0.,step=0)
        at1=step(initial,2.); reference=step(at1,-1.)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'snapshot.json'; save_snapshot(path,at1)
            restored=json.loads(path.read_text());self.assertEqual(step(restored,-1.),reference)
            weights_only=step(dict(w=restored['w'],m=0.,v=0.,step=0),-1.)
            self.assertNotEqual(weights_only['w'],reference['w'])


def torch_local_smoke():
    """Real CPU PyTorch autograd and checkpoint proof without process groups."""
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    torch.set_num_threads(1)
    def gradient(ys, normalizer):
        model=nn.Linear(1,1,bias=False,dtype=torch.float64)
        with torch.no_grad(): model.weight.zero_()
        y=torch.tensor(ys,dtype=torch.float64).reshape(-1,1)
        (0.5*(model(torch.ones_like(y))-y).square().sum()/normalizer).backward()
        return model.weight.grad.detach().clone()
    targets=[[-3.,-3.],[-1.]*6]
    local=[gradient(ys,4.) for ys in targets] # DDP would average these
    reference=gradient(targets[0]+targets[1],8.)
    torch.testing.assert_close((local[0]+local[1])/2,reference)
    torch.testing.assert_close(reference,torch.tensor([[1.5]],dtype=torch.float64))
    # Checkpoint recomputation with dropout and explicit CPU seed.
    layer=nn.Sequential(nn.Linear(4,4,dtype=torch.float64),nn.Dropout(0.25),nn.ReLU())
    src=torch.arange(16,dtype=torch.float64).reshape(4,4)/10
    results=[]
    for enabled in (False,True):
        layer.zero_grad(set_to_none=True); torch.manual_seed(42)
        x=src.clone().requires_grad_(True)
        out=checkpoint(layer,x,use_reentrant=False) if enabled else layer(x)
        out.square().sum().backward()
        results.append((out.detach().clone(),x.grad.detach().clone(),[p.grad.detach().clone() for p in layer.parameters()]))
    for a,b in zip(results[0][:2],results[1][:2]): torch.testing.assert_close(a,b)
    for a,b in zip(results[0][2],results[1][2]): torch.testing.assert_close(a,b)
    print(f'PASS local PyTorch {torch.__version__}: weighted gradient reference and dropout activation checkpoint output/input-grad/parameter-grad match; no collective or GPU tested')


def torch_ddp_smoke(backend):
    """Actual two-rank PyTorch DDP gradient/optimizer correctness smoke."""
    import datetime
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel
    if int(os.environ.get('WORLD_SIZE','0'))!=2:
        raise SystemExit('Launch with torchrun --standalone --nproc-per-node=2')
    local_rank=int(os.environ['LOCAL_RANK'])
    if backend=='nccl':
        if not torch.cuda.is_available() or torch.cuda.device_count()<=local_rank or not dist.is_nccl_available():
            raise SystemExit('NCCL/GPU not available; no GPU result')
        torch.cuda.set_device(local_rank); dev=torch.device('cuda',local_rank)
    else:
        if not dist.is_gloo_available():raise SystemExit('Gloo unavailable')
        dev=torch.device('cpu')
    torch.set_num_threads(1)
    dist.init_process_group(backend, timeout=datetime.timedelta(seconds=45))
    try:
        r=dist.get_rank()
        model=nn.Linear(1,1,bias=False,device=dev,dtype=torch.float64)
        with torch.no_grad(): model.weight.zero_()
        ddp=DistributedDataParallel(model,device_ids=[local_rank] if backend=='nccl' else None)
        opt=torch.optim.SGD(ddp.parameters(),lr=.1)
        target=[-3.]*2 if r==0 else [-1.]*6
        n=torch.tensor(len(target),dtype=torch.float64,device=dev)
        dist.all_reduce(n,op=dist.ReduceOp.SUM)
        assert n.item()==8
        opt.zero_grad(set_to_none=True)
        # Two microbatches on every rank; unequal token/sample counts on ranks.
        for k, ys in enumerate((target[:len(target)//2],target[len(target)//2:])):
            with ddp.no_sync() if k==0 else contextlib.nullcontext():
                y=torch.tensor(ys,dtype=torch.float64,device=dev).reshape(-1,1)
                x=torch.ones_like(y)
                # DDP averages across ranks; compensate for global count.
                loss=0.5*(ddp(x)-y).square().sum()*dist.get_world_size()/n
                loss.backward()
        torch.testing.assert_close(model.weight.grad,torch.tensor([[1.5]],dtype=torch.float64,device=dev))
        opt.step()
        torch.testing.assert_close(model.weight,torch.tensor([[-.15]],dtype=torch.float64,device=dev))
        gathered=[torch.empty_like(model.weight) for _ in range(2)]
        dist.all_gather(gathered,model.weight.detach())
        assert all(torch.equal(x,gathered[0]) for x in gathered)
        if r==0:print(f'PASS actual torch {torch.__version__}, backend={backend}, world=2, grad=1.5, w=-0.15; correctness only, no throughput')
    finally:dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--torch-ddp',action='store_true')
    p.add_argument('--torch-local',action='store_true')
    p.add_argument('--backend',choices=['gloo','nccl'],default='gloo')
    a=p.parse_args()
    if a.torch_ddp: torch_ddp_smoke(a.backend)
    elif a.torch_local: torch_local_smoke()
    else: unittest.main(argv=[__file__],verbosity=2)
