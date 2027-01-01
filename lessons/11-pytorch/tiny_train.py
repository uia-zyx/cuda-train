"""Train a small next-token Transformer on deterministic synthetic sequences.
This is a real training loop, not a useful language model; data deliberately simple."""
import argparse,torch
from torch import nn
p=argparse.ArgumentParser()
p.add_argument("--device",default="cpu",choices=["cpu","cuda"]);p.add_argument("--steps",type=int,default=100)
a=p.parse_args()
if a.steps<1 or a.steps>2000:raise SystemExit("steps must be 1..2000")
if a.device=="cuda" and not torch.cuda.is_available():raise SystemExit("CUDA device unavailable")
torch.manual_seed(42);device=a.device;V=16;T=16
class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(V,32);self.pos=nn.Embedding(T,32)
        layer=nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,1);self.out=nn.Linear(32,V)
    def forward(self,x):
        t=x.size(1);mask=torch.ones((t,t),device=x.device,dtype=torch.bool).triu(1)
        return self.out(self.encoder(self.token(x)+self.pos(torch.arange(t,device=x.device)),mask=mask))
def batch(n):
    start=torch.randint(V,(n,1),device=device)
    seq=(start+torch.arange(T+1,device=device))%V
    return seq[:,:-1],seq[:,1:]
m=Tiny().to(device);opt=torch.optim.AdamW(m.parameters(),lr=0.003)
for step in range(a.steps):
    x,y=batch(16);loss=nn.functional.cross_entropy(m(x).reshape(-1,V),y.reshape(-1))
    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
    if step==0 or (step+1)%20==0 or step+1==a.steps: print(step+1, float(loss.detach()))
m.eval()
with torch.no_grad():
    x,y=batch(32);pred=m(x).argmax(-1);print("synthetic validation accuracy:",float((pred==y).float().mean()))
