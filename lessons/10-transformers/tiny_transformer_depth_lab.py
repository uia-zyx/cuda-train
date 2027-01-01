"""Small original decoder-only Transformer trained on synthetic text, CPU only.

Requires PyTorch. No pretrained model, downloads, external corpus, or GPU.
Run: python3 tiny_transformer_depth_lab.py
"""
import argparse
import math
import random
import sys

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    if __name__ != "__main__":
        raise
    print("PyTorch unavailable; decoder training and all torch tests SKIPPED.")
    raise SystemExit(1 if "--require-torch" in sys.argv else 0)


COLORS=("red","blue","green","gold","white","black")
SHAPES=("circle","square","star","triangle")
SPECIAL=("<bos>","<eos>","->")
WORDS=SPECIAL+COLORS+SHAPES
TO_ID={word:i for i,word in enumerate(WORDS)}
BOS=TO_ID["<bos>"]
EOS=TO_ID["<eos>"]
VOCAB=len(WORDS)
CONTEXT=8


def encode(text):
    """Fixed whitespace toy vocabulary. Reject unknown words, no implicit BOS/EOS."""
    tokens=text.split()
    if any(token not in TO_ID for token in tokens):
        raise ValueError("unknown token")
    return [TO_ID[token] for token in tokens]


def decode(ids):
    if any(type(i) is not int or not 0<=i<VOCAB for i in ids):
        raise ValueError("invalid token id")
    return " ".join(WORDS[i] for i in ids)


def corpus():
    """Each full string occurs in exactly one split; held-out color/shape combinations."""
    train,test=[],[]
    for i,color in enumerate(COLORS):
        for j,shape in enumerate(SHAPES):
            text=f"<bos> {color} {shape} -> {shape} {color} <eos>"
            (test if j==i%len(SHAPES) else train).append(text)
    assert len(train)==18 and len(test)==6 and not (set(train)&set(test))
    return train,test


def make_xy(records):
    """Rows are full, same-length records; targets are shifted exactly once."""
    if not records:
        raise ValueError("empty records")
    full=torch.tensor([encode(text) for text in records],dtype=torch.long)
    if full.ndim!=2 or full.shape[1]<2:
        raise ValueError("rows")
    assert (full[:,0]==BOS).all() and (full[:,-1]==EOS).all()
    return full[:,:-1],full[:,1:]


class RMSNorm(nn.Module):
    """Normalize last dimension, learned scale, no additive bias."""
    def __init__(self,width,eps=1e-5):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(width))
        self.eps=eps

    def forward(self,x):
        return x*torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+self.eps)*self.weight


class CausalAttention(nn.Module):
    def __init__(self,width,heads,context):
        super().__init__()
        if width%heads:
            raise ValueError("width must be divisible by heads")
        self.heads=heads
        self.head_dim=width//heads
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.out=nn.Linear(width,width,bias=False)
        # True = forbidden for this torch.masked_fill convention.
        self.register_buffer("future",torch.ones(context,context,dtype=torch.bool).triu(diagonal=1),
                             persistent=False)

    def forward(self,x,return_weights=False):
        b,t,d=x.shape
        # Q, K, V packed in the last axis; split into 3 equal D-sized tensors.
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        def heads(z):
            return z.reshape(b,t,self.heads,self.head_dim).transpose(1,2)
        q,k,v=heads(q),heads(k),heads(v)
        scores=(q@k.transpose(-1,-2)) / math.sqrt(self.head_dim)
        scores=scores.masked_fill(self.future[:t,:t],-torch.inf)
        p=scores.softmax(dim=-1)
        values=(p@v).transpose(1,2).contiguous().view(b,t,d)
        result=self.out(values)
        return (result,p) if return_weights else result


class MLP(nn.Module):
    def __init__(self,width,hidden):
        super().__init__()
        self.up=nn.Linear(width,hidden)
        self.down=nn.Linear(hidden,width)

    def forward(self,x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self,width,heads,context,hidden):
        super().__init__()
        self.norm1=RMSNorm(width)
        self.attn=CausalAttention(width,heads,context)
        self.norm2=RMSNorm(width)
        self.mlp=MLP(width,hidden)

    def forward(self,x):
        x=x+self.attn(self.norm1(x))
        x=x+self.mlp(self.norm2(x))
        return x


class TinyDecoder(nn.Module):
    """Pre-RMSNorm, learned absolute positions, GELU MLP, MHA, untied LM head."""
    def __init__(self,width=32,heads=4,layers=2,context=CONTEXT,hidden=64):
        super().__init__()
        self.context=context
        self.token=nn.Embedding(VOCAB,width)
        self.pos=nn.Embedding(context,width)
        self.blocks=nn.ModuleList([Block(width,heads,context,hidden) for _ in range(layers)])
        self.norm=RMSNorm(width)
        self.head=nn.Linear(width,VOCAB,bias=False)

    def forward(self,ids):
        if ids.ndim!=2 or ids.dtype!=torch.long:
            raise ValueError("ids need [batch,time] torch.long")
        b,t=ids.shape
        if b<1 or not 1<=t<=self.context:
            raise ValueError("batch/context")
        positions=torch.arange(t,device=ids.device)
        x=self.token(ids)+self.pos(positions)[None,:,:]
        for block in self.blocks:
            x=block(x)
        return self.head(self.norm(x))


def lm_loss(logits,targets):
    """CE over B*T targets. The caller already shifted the target rows."""
    if logits.ndim!=3 or logits.shape[:2]!=targets.shape:
        raise ValueError("logit/target shapes")
    return F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1))


@torch.no_grad()
def metrics(model,x,y):
    model.eval()
    logits=model(x)
    loss=lm_loss(logits,y).item()
    pred=logits.argmax(dim=-1)
    accuracy=(pred==y).float().mean().item()
    # Full sequences are length 7; last 3 targets are shape, color, EOS.
    completion_acc=(pred[:,-3:]==y[:,-3:]).float().mean().item()
    return loss,accuracy,completion_acc


@torch.no_grad()
def generate(model,prompt_ids,max_new_tokens=3):
    """Greedy, local CPU. Stops at EOS or explicit token budget. No KV cache."""
    model.eval()
    if not prompt_ids or max_new_tokens<0:
        raise ValueError("empty prompt or invalid budget")
    if len(prompt_ids)>model.context:
        raise ValueError("prompt exceeds context")
    ids=list(prompt_ids)
    for _ in range(max_new_tokens):
        if len(ids)>=model.context or ids[-1]==EOS:
            break
        logits=model(torch.tensor([ids],dtype=torch.long))
        token=int(logits[0,-1].argmax().item())
        ids.append(token)
        if token==EOS:
            break
    return ids


def test_causality(model):
    """Same prefix, different future yields same logits for the prefix."""
    model.eval()
    a=torch.tensor([encode("<bos> red circle -> circle red")])
    b=torch.tensor([encode("<bos> red circle -> square blue")])
    with torch.no_grad():
        ya,yb=model(a),model(b)
        torch.testing.assert_close(ya[:,:4],yb[:,:4],atol=1e-6,rtol=0.)
        x=model.token(a)+model.pos(torch.arange(a.shape[1]))[None,:,:]
        _,weights=model.blocks[0].attn(model.blocks[0].norm1(x),return_weights=True)
        assert torch.count_nonzero(weights.triu(diagonal=1)).item()==0
        torch.testing.assert_close(weights.sum(-1),torch.ones_like(weights.sum(-1)))
        assert torch.isfinite(ya).all()
    return weights.shape


def run(seed,steps=250):
    torch.manual_seed(seed)
    random.seed(seed)
    train,test=corpus()
    x,y=make_xy(train)
    xv,yv=make_xy(test)
    model=TinyDecoder()
    opt=torch.optim.AdamW(model.parameters(),lr=0.005,weight_decay=.01)
    # Independent generator means sampling order does not depend on model internals' RNG use.
    rng=torch.Generator().manual_seed(seed+1)
    before=metrics(model,x,y)
    initial_test=metrics(model,xv,yv)
    model.train()
    for _ in range(steps):
        idx=torch.randint(0,len(x),(8,),generator=rng)
        opt.zero_grad(set_to_none=True)
        loss=lm_loss(model(x[idx]),y[idx])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        clipped=nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert torch.isfinite(clipped)
        opt.step()
    after=metrics(model,x,y)
    final_test=metrics(model,xv,yv)
    assert after[0]<before[0]*.5,(before,after)
    assert math.isfinite(final_test[0])
    attention_shape=test_causality(model)
    prompt=encode("<bos> red circle ->")
    prediction=generate(model,prompt)
    assert prediction[:len(prompt)]==prompt
    assert len(prediction)<=len(prompt)+3
    assert generate(model,prompt)==prediction
    assert generate(model,[EOS],3)==[EOS]
    assert generate(model,prompt,0)==prompt
    # Greedy completion exact match: free-run, not teacher forcing.
    def exact(records):
        return sum(generate(model,encode(" ".join(record.split()[:4])))==encode(record)
                   for record in records)
    return {
        "seed":seed,"params":sum(p.numel() for p in model.parameters()),
        "train_before":before,"train_after":after,
        "test_before":initial_test,"test_after":final_test,
        "attention_shape":list(attention_shape),
        "prompt_output":decode(prediction),
        "train_exact":(exact(train),len(train)),"test_exact":(exact(test),len(test)),
        "state":{k:v.detach().clone() for k,v in model.state_dict().items()}
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=250)
    parser.add_argument("--require-torch",action="store_true",help="fail instead of skip when PyTorch is unavailable")
    args=parser.parse_args()
    if args.steps<150 or args.steps>2000:
        parser.error("this training verification uses 150..2000 steps")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train,test=corpus()
    x,y=make_xy(train)
    assert x.shape==y.shape==(18,6)
    assert x[0,1:].tolist()==y[0,:-1].tolist()
    assert decode(encode(train[0]))==train[0]
    try:encode("missing")
    except ValueError:pass
    else:raise AssertionError("unknown token accepted")
    rms=RMSNorm(2)
    sample=rms(torch.tensor([3.,4.]))
    torch.testing.assert_close(sample,torch.tensor([3.,4.])/math.sqrt(12.5+1e-5))
    result=run(7,args.steps)
    repeat=run(7,args.steps)
    assert all(torch.equal(value,repeat["state"][name]) for name,value in result["state"].items())
    assert result["prompt_output"]==repeat["prompt_output"]
    for k,v in result.items():
        if k!="state":print(k,":",v)
    print("Fixed-seed state equality, causal prefix/mask, shifted targets, finite training, generation stop PASS.")
    print("CPU PyTorch",torch.__version__,"; synthetic grammar; no GPU or real LLM quality/speed claims.")


if __name__=="__main__":
    main()
