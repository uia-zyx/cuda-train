"""torchrun --standalone --nproc-per-node=2 lessons/13-distributed/collectives.py --backend nccl
CPU alternative: --backend gloo (not proof of NCCL or GPU speed)."""
import argparse,os,torch
import torch.distributed as dist
p=argparse.ArgumentParser();p.add_argument("--backend",default="nccl",choices=["nccl","gloo"]);a=p.parse_args()
rank=int(os.environ["RANK"]);local=int(os.environ["LOCAL_RANK"]);world=int(os.environ["WORLD_SIZE"])
if a.backend=="nccl":
    if torch.cuda.device_count()<=local:raise SystemExit("one physical GPU per local rank required")
    torch.cuda.set_device(local);device=torch.device("cuda",local)
else:device=torch.device("cpu")
dist.init_process_group(a.backend)
try:
    x=torch.tensor([rank+1.],device=device);dist.all_reduce(x)
    torch.testing.assert_close(x,torch.tensor([world*(world+1)/2.],device=device))
    gathered=[torch.empty_like(x) for _ in range(world)]
    dist.all_gather(gathered,torch.tensor([float(rank)],device=device))
    torch.testing.assert_close(torch.cat(gathered),torch.arange(world,device=device,dtype=torch.float32))
    # Row-wise split linear transformation: sum of partial outputs = whole matmul.
    torch.manual_seed(12)
    full_x=torch.randn(3,world*4,device=device);full_w=torch.randn(world*4,5,device=device)
    y=full_x[:,rank*4:(rank+1)*4]@full_w[rank*4:(rank+1)*4,:]
    dist.all_reduce(y)
    torch.testing.assert_close(y,full_x@full_w,atol=1e-5,rtol=1e-5)
    if rank==0:print(f"{a.backend} all_reduce/all_gather/tensor-parallel reference PASS")
finally:dist.destroy_process_group()
