"""Original mathematical CPU examples for non-LLM neural networks.
Standard-library tests always run. Optional PyTorch CPU comparison, no external data
or learned image generator. No GPU measurements.
"""
import argparse
import math
import random


def close(a,b,tol=1e-8):
    assert math.isfinite(a) and abs(a-b)<=tol,(a,b)


def shape2(x):
    if not x or not x[0] or any(len(row)!=len(x[0]) for row in x):
        raise ValueError("nonempty rectangle")
    return len(x),len(x[0])


def output_size(n,k,p=0,s=1,d=1):
    if min(n,k,s,d)<=0 or p<0:
        raise ValueError("dimensions")
    o=(n+2*p-d*(k-1)-1)//s+1
    if o<=0:
        raise ValueError("kernel too large")
    return o


def corr2d(x,kernel,pad=0,stride=1,dilation=1):
    """Single-channel cross-correlation with zero padding, no bias."""
    h,w=shape2(x)
    kh,kw=shape2(kernel)
    oh=output_size(h,kh,pad,stride,dilation)
    ow=output_size(w,kw,pad,stride,dilation)
    out=[]
    for i in range(oh):
        row=[]
        for j in range(ow):
            total=0.
            for u in range(kh):
                for v in range(kw):
                    r=i*stride-pad+u*dilation
                    c=j*stride-pad+v*dilation
                    if 0<=r<h and 0<=c<w:
                        total+=x[r][c]*kernel[u][v]
            row.append(total)
        out.append(row)
    return out


def conv2d_channels(x,weights,bias,pad=0,stride=1):
    """CHW input, weights [Cout,Cin,Kh,Kw], no batch/groups in this exercise."""
    if not x or not weights or len(weights)!=len(bias):
        raise ValueError("channels")
    result=[]
    for filters,b in zip(weights,bias):
        if len(filters)!=len(x):
            raise ValueError("input channels")
        maps=[corr2d(channel,k,pad,stride) for channel,k in zip(x,filters)]
        h,w=shape2(maps[0])
        if any(shape2(m)!=(h,w) for m in maps):
            raise ValueError("maps disagree")
        result.append([[b+sum(m[i][j] for m in maps) for j in range(w)] for i in range(h)])
    return result


def conv_train():
    # Learn a 2-tap cross-correlation [1,-1] from one short synthetic row.
    x=[1.,2.,4.,8.,5.]
    target=[x[i]-x[i+1] for i in range(len(x)-1)]
    weights=[0.,0.]
    lr=.015
    def loss(w):
        return sum((w[0]*x[i]+w[1]*x[i+1]-y)**2
                   for i,y in enumerate(target))/len(target)
    initial=loss(weights)
    for _ in range(1000):
        grad=[0.,0.]
        for i,y in enumerate(target):
            e=weights[0]*x[i]+weights[1]*x[i+1]-y
            for j in range(2):
                grad[j]+=2*e*x[i+j]/len(target)
        weights=[w-lr*g for w,g in zip(weights,grad)]
    final=loss(weights)
    assert final<1e-10
    close(weights[0],1.,1e-5);close(weights[1],-1.,1e-5)
    return initial,final,weights


def pool2d(x,k=2,stride=2,mode="max"):
    h,w=shape2(x)
    oh,ow=output_size(h,k,s=stride),output_size(w,k,s=stride)
    if mode not in ("max","mean"):
        raise ValueError("pool mode")
    result=[]
    for i in range(oh):
        row=[]
        for j in range(ow):
            values=[x[i*stride+u][j*stride+v] for u in range(k) for v in range(k)]
            row.append(max(values) if mode=="max" else sum(values)/len(values))
        result.append(row)
    return result


def receptive_field(layers):
    """(kernel,stride,dilation) along one spatial axis, ignoring border truncation."""
    r,j=1,1
    for k,s,d in layers:
        if min(k,s,d)<=0:
            raise ValueError("layers")
        r+=(k-1)*d*j
        j*=s
    return r,j


def residual(x,branch):
    if len(x)!=len(branch):
        raise ValueError("shape")
    return [a+b for a,b in zip(x,branch)]


def normalize(values,eps=1e-5):
    mean=sum(values)/len(values)
    variance=sum((v-mean)**2 for v in values)/len(values)
    return [(v-mean)/math.sqrt(variance+eps) for v in values]


def nearest_up(x,factor):
    if factor<1:
        raise ValueError("factor")
    shape2(x)
    return [[v for v in row for _ in range(factor)] for row in x for _ in range(factor)]


def dice_iou(pred,target):
    if len(pred)!=len(target) or not pred or any(v not in (0,1) for v in pred+target):
        raise ValueError("binary masks")
    tp=sum(a==b==1 for a,b in zip(pred,target))
    union=sum(a or b for a,b in zip(pred,target))
    count=sum(pred)+sum(target)
    return ((2*tp/count) if count else None,
            (tp/union) if union else None)


def patchify(x,p):
    h,w=shape2(x)
    if p<=0 or h%p or w%p:
        raise ValueError("divisible dimensions")
    return [[x[i+r][j+c] for r in range(p) for c in range(p)]
            for i in range(0,h,p) for j in range(0,w,p)]


def unpatchify(patches,h,w,p):
    if p<=0 or h%p or w%p or len(patches)!=(h//p)*(w//p):
        raise ValueError("shape")
    result=[[0]*w for _ in range(h)]
    n=0
    for i in range(0,h,p):
        for j in range(0,w,p):
            patch=patches[n]
            if len(patch)!=p*p:
                raise ValueError("patch length")
            for r in range(p):
                for c in range(p):
                    result[i+r][j+c]=patch[r*p+c]
            n+=1
    return result


def ae_demo(x):
    """Fixed linear encoder and decoder; not a trained AE."""
    if len(x)!=2:
        raise ValueError("2 coordinates")
    z=(x[0]+x[1])/2
    reconstruction=[z,z]
    error=sum((a-b)**2 for a,b in zip(x,reconstruction))/len(x)
    return z,reconstruction,error


def vae_kl(mu,logvar):
    if len(mu)!=len(logvar):
        raise ValueError("shape")
    return .5*sum(m*m+math.exp(v)-1-v for m,v in zip(mu,logvar))


def vae_reparameterize(mu,logvar,eps):
    if not len(mu)==len(logvar)==len(eps):
        raise ValueError("shape")
    return [m+math.exp(.5*v)*e for m,v,e in zip(mu,logvar,eps)]


def diffuse(x0,eps,alpha_bar):
    if len(x0)!=len(eps) or not 0<alpha_bar<=1:
        raise ValueError("shape/schedule")
    return [math.sqrt(alpha_bar)*x+math.sqrt(1-alpha_bar)*e for x,e in zip(x0,eps)]


def recover_x0(xt,pred_eps,alpha_bar):
    if len(xt)!=len(pred_eps) or not 0<alpha_bar<=1:
        raise ValueError("shape/schedule")
    return [(x-math.sqrt(1-alpha_bar)*e)/math.sqrt(alpha_bar)
            for x,e in zip(xt,pred_eps)]


def sigmoid(z):
    if z>=0:return 1/(1+math.exp(-z))
    e=math.exp(z)
    return e/(1+e)


def bce_logit(z,y):
    if y not in (0,1):raise ValueError("label")
    return max(z,0)-z*y+math.log1p(math.exp(-abs(z)))


def tiny_gan_step(g,d,b,z,real,lr):
    """Single scalar G(z)=g*z, D(x)=sigmoid(d*x+b), one alternating step."""
    fake=g*z
    err_real=sigmoid(d*real+b)-1
    err_fake=sigmoid(d*fake+b)
    dd=err_real*real+err_fake*fake
    db=err_real+err_fake
    d_new,b_new=d-lr*dd,b-lr*db
    # non-saturating G loss BCE(D(G(z)),1), D weights frozen for this derivative.
    gg=(sigmoid(d_new*fake+b_new)-1)*d_new*z
    return g-lr*gg,d_new,b_new


def aggregate_messages(nodes,edges):
    """Undirected graph, mean of neighbors plus self; one synchronous update."""
    neighbors=[set([i]) for i in range(len(nodes))]
    for a,b in edges:
        if not 0<=a<len(nodes) or not 0<=b<len(nodes):
            raise ValueError("edge")
        neighbors[a].add(b);neighbors[b].add(a)
    return [sum(nodes[j] for j in nbr)/len(nbr) for nbr in neighbors]


def pure_checks():
    image=[[1,2,3],[4,5,6],[7,8,9]]
    edge=[[1,0],[0,-1]]
    got=corr2d(image,edge)
    assert got==[[-4.,-4.],[-4.,-4.]]
    assert output_size(7,3,1,2)==4
    assert output_size(7,3,0,1,2)==3
    assert corr2d([[1,2],[3,4]],[[1]],pad=1)==[[0.,0.,0.,0.],[0.,1.,2.,0.],[0.,3.,4.,0.],[0.,0.,0.,0.]]
    channels=conv2d_channels([[[1,2]],[[3,4]]],[[[[2]],[[1]]]], [1])
    assert channels==[[[6.,9.]]]
    print("Cross-correlation, output shapes, padding, channels PASS",got)

    initial,final,w=conv_train()
    print("Two-tap filter training MSE:",initial,"->",final,"weights",w)

    x=[[1,2,5,6],[3,4,7,8],[9,10,13,14],[11,12,15,16]]
    assert pool2d(x)==[[4,8],[12,16]]
    assert pool2d(x,mode="mean")==[[2.5,6.5],[10.5,14.5]]
    assert receptive_field([(3,1,1),(2,2,1),(3,1,1)])==(8,2)
    print("Pooling and receptive field PASS")

    assert residual([1,2],[.5,-1])==[1.5,1]
    q=normalize([1.,3.])
    close(sum(q)/2,0.)
    close(q[1],1/math.sqrt(1+1e-5))
    print("Residual and normalization PASS:",q)

    coarse=[[1,2],[3,4]]
    assert nearest_up(coarse,2)==[[1,1,2,2],[1,1,2,2],[3,3,4,4],[3,3,4,4]]
    d,i=dice_iou([1,1,0,0],[1,0,1,0])
    close(d,.5);close(i,1/3)
    print("Upsample and Dice/IoU PASS:",d,i)

    patches=patchify(x,2)
    assert patches[0]==[1,2,3,4] and len(patches)==4 and unpatchify(patches,4,4,2)==x
    print("ViT patch roundtrip PASS:",patches)

    z,recon,mse=ae_demo([2.,4.])
    assert z==3 and recon==[3.,3.] and mse==1
    close(vae_kl([0.],[0.]),0.)
    close(vae_kl([1.],[0.]),.5)
    assert vae_reparameterize([2.],[math.log(4)],[.5])==[3.]
    print("AE bottleneck and VAE KL/reparameterization PASS")

    xt=diffuse([2.,-1.],[.5,-.5],.64)
    recovered=recover_x0(xt,[.5,-.5],.64)
    for a,b in zip(recovered,[2.,-1.]):close(a,b)
    close(xt[0],1.9);close(xt[1],-1.1)
    print("Diffusion forward and oracle x0 recovery PASS:",xt,recovered)

    close(bce_logit(0.,1),math.log(2))
    g,d,b=tiny_gan_step(0.,1.,0.,1.,2.,.1)
    assert g>0 and d>1 and b<0
    print("GAN one alternating toy update PASS:",round(g,6),round(d,6),round(b,6))

    after=aggregate_messages([1.,3.,5.],[(0,1),(1,2)])
    assert after==[2.,3.,4.]
    assert after==aggregate_messages([1.,3.,5.],[(1,2),(0,1)])
    print("GNN synchronous, edge-order-independent aggregation PASS:",after)
    print("All pure Python CPU mathematical checks PASS.")


def torch_check(required):
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        if required:raise
        print("PyTorch unavailable; actual torch CPU checks SKIPPED")
        return
    x=torch.tensor([[[[1.,2.,3.],[4.,5.,6.],[7.,8.,9.]]]],dtype=torch.double,requires_grad=True)
    k=torch.tensor([[[[1.,0.],[0.,-1.]]]],dtype=torch.double,requires_grad=True)
    y=F.conv2d(x,k)
    reference=corr2d(x.detach()[0,0].tolist(),k.detach()[0,0].tolist())
    torch.testing.assert_close(y[0,0],torch.tensor(reference,dtype=torch.double))
    assert torch.autograd.gradcheck(F.conv2d,(x,k))
    src=torch.arange(16.,dtype=torch.double).reshape(1,1,4,4)
    torch.testing.assert_close(F.max_pool2d(src,2),torch.tensor(pool2d(src[0,0].tolist()),dtype=torch.double)[None,None])
    torch.testing.assert_close(F.interpolate(src,scale_factor=2,mode="nearest"),
                               torch.tensor(nearest_up(src[0,0].tolist(),2),dtype=torch.double)[None,None])
    # PyTorch unfold output [N, C*P*P, patches], transpose aligns patch vectors.
    p=F.unfold(src,kernel_size=2,stride=2).transpose(1,2)
    torch.testing.assert_close(p[0],torch.tensor(patchify(src[0,0].tolist(),2),dtype=torch.double))
    print("Actual PyTorch CPU Conv2d/gradcheck/pool/upsample/patch comparisons PASS")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--require-torch",action="store_true")
    args=parser.parse_args()
    pure_checks()
    torch_check(args.require_torch)
    print("No GPU performance or image-model training claims.")


if __name__=="__main__":
    main()
