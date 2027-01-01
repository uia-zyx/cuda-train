"""14 short CPU alignment experiments. No model downloads, GPU, external services.
Run python finetuning_alignment_depth_lab.py [--require-torch].
"""
import argparse
import copy
import hashlib
import io
import json
import math
import random
import statistics
import unittest

IGNORE = -100

def group_key(s):
    return " ".join(s.casefold().split())

def audit(rows):
    seen = {}; sources = {}
    for r in rows:
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in ("id","prompt","answer","source","split")):
            raise ValueError("missing field")
        if r["split"] not in {"train","valid","test"}: raise ValueError("bad split")
        if r["id"] in seen: raise ValueError("duplicate id")
        seen[r["id"]] = r["split"]
        k=group_key(r["prompt"])
        sk=(r["source"],)
        for key in [(k,), ("source",)+sk]:
            if key in sources and sources[key] != r["split"]: raise ValueError("split overlap")
            sources[key]=r["split"]
    return hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def labels_for_roles(ids,roles):
    if len(ids)!=len(roles) or any(r not in {"user","system","assistant","pad"} for r in roles):
        raise ValueError("mismatch")
    return [t if r=="assistant" else IGNORE for t,r in zip(ids,roles)]

def logsumexp(x):
    m=max(x); return m+math.log(math.fsum(math.exp(v-m) for v in x))

def logprob(logits,token):
    return logits[token]-logsumexp(logits)

def completion_logp(logits,labels):
    if len(logits)!=len(labels): raise ValueError("shape mismatch")
    terms=[logprob(z,t) for z,t in zip(logits[:-1],labels[1:]) if t!=IGNORE]
    if not terms: raise ValueError("no response target")
    return math.fsum(terms),len(terms)

def token_weighted_loss(parts):
    n=sum(n for _,n in parts)
    if n<=0: raise ValueError("empty")
    return math.fsum(s for s,_ in parts)/n

def lora_count(d_in,d_out,r):
    if not 0<r<=min(d_in,d_out): raise ValueError("invalid rank")
    return r*(d_in+d_out)

def softplus(x):
    return max(0,x)+math.log1p(math.exp(-abs(x)))

def reward_pair_loss(chosen,rejected):
    return softplus(rejected-chosen)

def dpo_loss(pc,pr,rc,rr,beta):
    if beta<=0: raise ValueError("beta must be positive")
    return softplus(-beta*((pc-pr)-(rc-rr)))

def clipped_ppo_objective(ratio,advantage,eps=.2):
    if ratio<0 or not 0<=eps<1: raise ValueError("bad ratio/clip")
    clipped=min(max(ratio,1-eps),1+eps)
    return min(ratio*advantage,clipped*advantage)

def group_advantage(rewards,eps=1e-8):
    if not rewards or eps<=0: raise ValueError("invalid group")
    m=statistics.mean(rewards)
    std=statistics.pstdev(rewards)
    return [(v-m)/(std+eps) for v in rewards]

def kl(policy,reference):
    if len(policy)!=len(reference) or any(p<=0 for p in list(policy)+list(reference)):
        raise ValueError("positive probabilities required")
    if not (math.isclose(sum(policy),1) and math.isclose(sum(reference),1)):
        raise ValueError("not normalized")
    return math.fsum(p*math.log(p/q) for p,q in zip(policy,reference))

def length_reward(answer):
    return len(answer.split())

def exact_reward(answer):
    return float(answer.strip()=="4")

def best_epoch(train,valid):
    if not train or len(train)!=len(valid): raise ValueError("shape mismatch")
    return min(range(len(valid)),key=lambda i: valid[i])+1

class MathTests(unittest.TestCase):
    def test_audit(self):
        a={"id":"1","prompt":"2+2","answer":"4","source":"setA","split":"train"}
        b={"id":"2","prompt":"3+3","answer":"6","source":"setB","split":"valid"}
        self.assertEqual(len(audit([a,b])),64)
        with self.assertRaises(ValueError): audit([a,{**b,"prompt":"2+2"}])
        with self.assertRaises(ValueError): audit([a,{**b,"source":"setA"}])

    def test_mask(self):
        ids=[0,1,2,3,4]; roles=["system","user","assistant","assistant","pad"]
        labels=labels_for_roles(ids,roles)
        self.assertEqual(labels,[-100,-100,2,3,-100])
        lp,n=completion_logp([[0]*5]*5,labels)
        self.assertEqual(n,2); self.assertAlmostEqual(lp,-2*math.log(5))

    def test_tokens(self):
        self.assertAlmostEqual(token_weighted_loss([(2,1),(3,3)]),1.25)
        with self.assertRaises(ValueError): token_weighted_loss([])

    def test_rank(self):
        self.assertEqual(lora_count(4096,4096,8),65536)
        with self.assertRaises(ValueError): lora_count(4,4,5)

    def test_reward(self):
        self.assertAlmostEqual(reward_pair_loss(2,1),.3132616875)
        self.assertLess(reward_pair_loss(2,1),reward_pair_loss(1,2))

    def test_dpo(self):
        self.assertAlmostEqual(dpo_loss(-2,-3,-2.5,-3,.5),.5759394199)
        self.assertAlmostEqual(dpo_loss(-2,-3,-2,-3,.5),math.log(2))

    def test_ppo(self):
        self.assertAlmostEqual(clipped_ppo_objective(1.5,2),2.4)
        self.assertAlmostEqual(clipped_ppo_objective(.6,-2),-1.6)
        self.assertAlmostEqual(clipped_ppo_objective(1.5,-2),-3)

    def test_grpo(self):
        a=group_advantage([1,0,1,0])
        self.assertAlmostEqual(sum(a),0)
        self.assertAlmostEqual(a[0],1,places=6)
        self.assertEqual(group_advantage([1,1]),[0.,0.])

    def test_kl(self):
        self.assertAlmostEqual(kl([.5,.5],[.5,.5]),0)
        self.assertGreater(kl([.9,.1],[.5,.5]),0)

    def test_hacking(self):
        a="4"; b="Ответ зависит от многих разных вещей и факторов"
        self.assertGreater(length_reward(b),length_reward(a))
        self.assertGreater(exact_reward(a),exact_reward(b))

    def test_curve(self):
        self.assertEqual(best_epoch([2,1,.5,.1],[2,1.2,1.4,1.7]),2)

def run_torch_tests(torch):
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.manual_seed(123)
    # 1. SFT: explicit one-token shift, padded target exclusion.
    ids=torch.tensor([[0,1,2,3,4],[0,2,3,4,4]])
    mask=torch.tensor([[False,False,True,True,False],[False,False,True,False,False]])
    labels=ids.masked_fill(~mask,IGNORE)
    model=nn.Sequential(nn.Embedding(5,12),nn.Linear(12,5))
    optimizer=torch.optim.SGD(model.parameters(),lr=.25)
    def loss():
        logits=model(ids)
        return F.cross_entropy(logits[:,:-1].reshape(-1,5),labels[:,1:].reshape(-1),ignore_index=IGNORE)
    initial=loss().item()
    for _ in range(60):
        optimizer.zero_grad(); v=loss(); v.backward(); optimizer.step()
    final=loss().item()
    assert final < initial*.1, (initial,final)
    print(f"CPU toy SFT PASS initial_loss={initial:.6f} final_loss={final:.6f}; context is just one-token embedding")

    # 2. Accumulation: weighted token parts must match whole-batch NLL gradient.
    z=torch.tensor([[.2,.3],[.4,.8],[.9,.1]],requires_grad=True)
    y=torch.tensor([0,1,0])
    whole=F.cross_entropy(z,y); g1=torch.autograd.grad(whole,z,retain_graph=True)[0]
    split=(F.cross_entropy(z[:1],y[:1],reduction="sum")+F.cross_entropy(z[1:],y[1:],reduction="sum"))/3
    g2=torch.autograd.grad(split,z)[0]
    assert torch.allclose(g1,g2,atol=1e-7,rtol=0)
    print("SFT weighted token gradient PASS")

    # 3. LoRA: frozen baseline, B=0 initialization and rank-two adapter training.
    base=nn.Linear(4,3,bias=False); base.requires_grad_(False)
    initial_w=base.weight.detach().clone()
    A=nn.Parameter(torch.randn(2,4)*.1); B=nn.Parameter(torch.zeros(3,2)); scale=2.
    x=torch.randn(32,4); target=F.linear(x,initial_w + torch.tensor([[.2,.0,.0,.0],[.0,.3,.0,.0],[.0,.0,.0,.0]]))
    opt=torch.optim.Adam([A,B],lr=.04)
    def forward(): return base(x)+scale*F.linear(F.linear(x,A),B)
    assert torch.equal(forward(),base(x))
    first=F.mse_loss(forward(),target); first.backward()
    assert base.weight.grad is None and torch.count_nonzero(A.grad)==0
    assert torch.count_nonzero(B.grad)>0
    for _ in range(200):
        opt.zero_grad(); v=F.mse_loss(forward(),target); v.backward(); opt.step()
    after=F.mse_loss(forward(),target).item()
    assert after<first.item()*.02
    assert torch.equal(base.weight,initial_w)
    with torch.no_grad():
        merged=F.linear(x,base.weight+scale*(B@A))
        assert torch.allclose(merged,forward(),atol=1e-6,rtol=1e-5)
    print(f"CPU LoRA freeze + nonzero adapter learning + merge parity PASS mse={after:.8f}")

    # 4. Frozen simulated uniformly-quantized base; not bitsandbytes, NF4 or production QLoRA.
    w=torch.tensor([[-.9,.4],[.2,.8]])
    step=w.abs().max()/7
    packed_codes=torch.round(w/step).clamp(-7,7).to(torch.int8)
    dequant=(packed_codes.float()*step).detach()
    a=nn.Parameter(torch.ones(1,2)); b=nn.Parameter(torch.zeros(2,1))
    u=torch.tensor([[1.,2.]])
    out=F.linear(u,dequant)+F.linear(F.linear(u,a),b)
    out.sum().backward()
    assert packed_codes.dtype==torch.int8 and dequant.grad is None
    assert b.grad.abs().sum()>0 and a.grad.abs().sum()==0
    assert (dequant-w).abs().max()<=step/2+1e-6
    print("CPU toy quantized frozen base and adapter gradient PASS; codes int8, no NF4/4-bit packing")

    # 5. DPO: 2-action policy logits, train actual loss with frozen reference.
    p=nn.Parameter(torch.zeros(2)); ref=torch.log_softmax(torch.zeros(2),dim=0)
    opt=torch.optim.SGD([p],lr=.2)
    for _ in range(50):
        opt.zero_grad(); lp=F.log_softmax(p,dim=0)
        l=-F.logsigmoid(.5*((lp[0]-lp[1])-(ref[0]-ref[1]))); l.backward(); opt.step()
    assert float(p.softmax(0)[0].detach())>.9 and torch.equal(ref,torch.log_softmax(torch.zeros(2),0))
    print("CPU two-action DPO PASS")

    # 6. PPO: fixed old policy, actions with fixed rewards/advantages; one-step bandit, no LLM.
    logits=nn.Parameter(torch.zeros(2)); old=F.log_softmax(logits.detach().clone(),0)
    actions=torch.tensor([0,1]*16); advantages=torch.tensor([1.,-1.]*16)
    opt=torch.optim.SGD([logits],lr=.1)
    for _ in range(20):
        opt.zero_grad()
        new=F.log_softmax(logits,0)[actions]
        ratio=(new-old[actions]).exp()
        obj=torch.minimum(ratio*advantages, ratio.clamp(.8,1.2)*advantages).mean()
        (-obj).backward(); opt.step()
    assert float(logits.softmax(0)[0].detach())>.6
    print("CPU clipped PPO toy bandit PASS; fixed old policy, supplied advantages")

    # 7. GRPO: group reward normalization and gradient of sampled action policy.
    policy=nn.Parameter(torch.zeros(2)); old=policy.detach().log_softmax(0).clone()
    actions=torch.tensor([0,1,0,1])
    adv=torch.tensor(group_advantage([1.,0.,1.,0.]))
    opt=torch.optim.SGD([policy],lr=.1)
    for _ in range(15):
        opt.zero_grad(); logp=policy.log_softmax(0)
        ratio=(logp[actions]-old[actions]).exp()
        # Exact two-action KL, pedagogical simplification of actual sampled KL estimator.
        kl_exact=(logp.exp()*(logp-old)).sum()
        obj=torch.minimum(ratio*adv, ratio.clamp(.8,1.2)*adv).mean()-.01*kl_exact
        (-obj).backward(); opt.step()
    assert float(policy.softmax(0)[0].detach())>.6
    print("CPU group-relative clipped bandit PASS; exact tiny-policy KL, not full GRPO trainer")

    # 8. Local trusted-object checkpoint: optimizer + torch RNG continuity.
    torch.manual_seed(77)
    net=nn.Sequential(nn.Linear(2,4),nn.Dropout(.25),nn.Linear(4,1))
    opt=torch.optim.Adam(net.parameters(),lr=.01)
    data=torch.tensor([[1.,2.],[3.,4.]])
    def step(net,opt):
        opt.zero_grad(); l=net(data).square().mean(); l.backward(); opt.step()
        return l.detach().clone()
    step(net,opt)
    buf=io.BytesIO()
    torch.save({"model":net.state_dict(),"opt":opt.state_dict(),"rng":torch.get_rng_state()},buf)
    expected=step(net,opt); expected_params=copy.deepcopy(net.state_dict())
    reload=nn.Sequential(nn.Linear(2,4),nn.Dropout(.25),nn.Linear(4,1))
    reload_opt=torch.optim.Adam(reload.parameters(),lr=.01)
    buf.seek(0); ckpt=torch.load(buf,weights_only=True)
    reload.load_state_dict(ckpt["model"]); reload_opt.load_state_dict(ckpt["opt"]); torch.set_rng_state(ckpt["rng"])
    got=step(reload,reload_opt)
    assert torch.equal(got,expected) and all(torch.equal(v,expected_params[k]) for k,v in reload.state_dict().items())
    print("CPU trusted checkpoint exact next-step recovery PASS")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--require-torch",action="store_true")
    args=parser.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(MathTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful(): raise SystemExit(1)
    try: import torch
    except ImportError:
        if args.require_torch: raise
        print("PyTorch unavailable; mathematical tests passed; CPU training skipped")
    else:
        print("PyTorch",torch.__version__,"device=cpu")
        run_torch_tests(torch)
