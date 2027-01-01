"""Configurable tiny causal Transformer on separate synthetic train/val batches."""
import argparse
import math
import time

def main():
    import torch
    from torch import nn
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--precision",choices=("fp32","fp16","bf16"),default="fp32")
    p.add_argument("--optimizer",choices=("adamw","sgd"),default="adamw")
    p.add_argument("--steps",type=int,default=30)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--accum",type=int,default=1)
    p.add_argument("--lr",type=float,default=.003)
    a=p.parse_args()
    if not (1<=a.steps<=2000 and 1<=a.batch<=64 and 1<=a.accum<=32 and 0<a.lr<=1):
        p.error("invalid training configuration")
    if a.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if a.device=="cpu" and a.precision!="fp32":
        p.error("CPU reference uses FP32")
    if a.precision=="bf16" and not torch.cuda.is_bf16_supported():
        p.error("BF16 unavailable")
    torch.manual_seed(42)
    if a.device=="cpu":
        torch.set_num_threads(2)
    device=torch.device(a.device)
    V,T,D=32,16,32
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.token=nn.Embedding(V,D)
            self.pos=nn.Embedding(T,D)
            self.block=nn.TransformerEncoderLayer(D,4,64,dropout=0,batch_first=True)
            self.out=nn.Linear(D,V)
        def forward(self,x):
            length=x.size(1)
            mask=torch.ones(length,length,dtype=torch.bool,device=x.device).triu(1)
            return self.out(self.block(self.token(x)+self.pos(torch.arange(length,device=x.device)),src_mask=mask))
    m=Tiny().to(device)
    if a.optimizer=="adamw":
        opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=.01)
    else:
        opt=torch.optim.SGD(m.parameters(),lr=a.lr,momentum=.9)
    train_rng=torch.Generator(device=device).manual_seed(123)
    val_rng=torch.Generator(device=device).manual_seed(456)
    def batch(rng,n,validation=False):
        # Distinct start tokens; shared next-token rule, not a useful LM.
        start=torch.randint(24,32,(n,1),device=device,generator=rng) if validation else torch.randint(0,24,(n,1),device=device,generator=rng)
        seq=(start+torch.arange(T+1,device=device))%V
        return seq[:,:-1],seq[:,1:]
    dtype=torch.float16 if a.precision=="fp16" else torch.bfloat16
    scaler=torch.amp.GradScaler("cuda",enabled=a.precision=="fp16")
    def evaluate():
        m.eval()
        with torch.no_grad():
            x,y=batch(val_rng,32,True)
            loss=nn.functional.cross_entropy(m(x).reshape(-1,V),y.reshape(-1))
        m.train()
        return loss.item()
    before=evaluate()
    started=time.perf_counter()
    warmup=max(1,a.steps//10)
    for step in range(a.steps):
        ratio=(step+1)/warmup if step<warmup else .1+.9*(1+math.cos(math.pi*(step-warmup)/max(1,a.steps-1-warmup)))/2
        for group in opt.param_groups:
            group["lr"]=a.lr*ratio
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            x,y=batch(train_rng,a.batch)
            with torch.autocast(device_type=a.device,dtype=dtype,enabled=a.precision!="fp32"):
                loss=nn.functional.cross_entropy(m(x).reshape(-1,V),y.reshape(-1))/a.accum
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        if step==0 or (step+1)%10==0 or step+1==a.steps:
            print(f"step={step+1} microbatch_loss={loss.item()*a.accum:.4f} grad_norm={norm.item():.4f} lr={a.lr*ratio:.6f}")
    if a.device=="cuda":
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    val_rng.manual_seed(456)
    after=evaluate()
    print(f"val_loss_before={before:.4f} after={after:.4f} perplexity={math.exp(after):.3f} train_tokens_per_s={a.steps*a.batch*a.accum*T/elapsed:.1f}")
    if a.device=="cuda":
        print(f"peak_allocated_bytes={torch.cuda.max_memory_allocated()}")
    assert math.isfinite(after)

if __name__=="__main__":
    main()
