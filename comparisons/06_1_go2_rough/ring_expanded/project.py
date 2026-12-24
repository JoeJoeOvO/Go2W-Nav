"""Out-of-sample conditional t-SNE with the 18,000 original points fixed."""
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
import torch
import math

OLD = Path('../cmd_grid')
REF = 18000


def conditionals(sq, perplexity=50):
    delta = sq - sq[:, :1]
    lo, hi = torch.zeros_like(delta[:, :1]), torch.ones_like(delta[:, :1])*1e5
    for _ in range(44):
        beta = (lo+hi)/2
        w = torch.exp(-beta*delta)
        z = w.sum(dim=1,keepdim=True)
        p = w/z
        diffuse = torch.log(z) + beta*(p*delta).sum(dim=1,keepdim=True)>math.log(perplexity)
        lo = torch.where(diffuse,beta,lo)
        hi = torch.where(diffuse,hi,beta)
    assert torch.max(torch.abs(torch.sum(torch.special.entr(p),dim=1)-math.log(perplexity))).item()<1e-4
    return p


def gradient(y,ref,near,p):
    # Exact derivative of conditional KL(P_i || Q_i), with Q normalized over old points.
    delta = y[:,None,:]-near
    attr = ((p/(1+delta.square().sum(2)))[:,:,None]*delta).sum(1)
    dx = y[:,0,None]-ref[:,0]
    dy = y[:,1,None]-ref[:,1]
    q = torch.addcmul(torch.addcmul(torch.ones_like(dx),dx,dx),dy,dy).reciprocal_()
    z = q.sum(1,keepdim=True)
    q.square_()
    rep = torch.stack([(q*dx).sum(1),(q*dy).sum(1)],1)/z
    return 2*(attr-rep)


def check_gradient():
    gen = torch.Generator().manual_seed(77)
    ref = torch.randn(30,2,dtype=torch.double,generator=gen)
    y = torch.randn(8,2,dtype=torch.double,requires_grad=True,generator=gen)
    p = torch.softmax(torch.randn(8,12,dtype=torch.double,generator=gen),1)
    q = 1/(1+(y[:,None,:]-ref).square().sum(2))
    obj = (p*(torch.log(p)-torch.log((q/q.sum(1,keepdim=True))[:,:12]))).sum()
    expected = torch.autograd.grad(obj,y)[0]
    actual = gradient(y,ref,ref[:12].expand(8,-1,-1),p)
    assert torch.allclose(actual,expected,rtol=1e-10,atol=1e-10)


@torch.no_grad()
def optimize(ref,idx,dist,steps=120):
    near = ref[idx]
    y = near[:,0,:].clone()
    p = conditionals(dist.double().square()).float()
    m,v = torch.zeros_like(y),torch.zeros_like(y)
    for i in range(1,steps+1):
        g = gradient(y,ref,near,p)
        m.lerp_(g,0.1)
        v.lerp_(g.square(),0.01)
        lr = .5*(1+math.cos(math.pi*(i-1)/steps))
        y.addcdiv_(m, v.sqrt().add_(1e-8),value=-lr*math.sqrt(1-.99**i)/(1-.9**i))
    return y.cpu().numpy(), g.norm(dim=1).cpu().numpy()


def main():
    check_gradient()
    sample=np.load('expanded.npz')
    x=sample['action']
    base=np.load(OLD/'ring_tsne.npz')
    assert np.array_equal(x[:REF],np.load(OLD/'ring_samples.npz')['action'])
    z=(x-base['mean'])/base['sd'].clip(1e-3)
    xy=base['xy']
    tree=cKDTree(z[:REF])
    ref=torch.tensor(xy,device='cuda').contiguous()
    pts,errors,ids,distances=[xy],[],[],[]
    for i in range(REF,len(x),2048):
        d,ix=tree.query(z[i:i+2048],k=151,workers=6)
        pts1,err=optimize(ref,torch.as_tensor(ix,device='cuda'),torch.as_tensor(d,device='cuda'))
        pts.append(pts1)
        errors.append(err)
        ids.append(ix[:,:10])
        distances.append(d[:,:10])
        print('projected',i+len(d),'/',len(x),flush=True)
    xy2=np.vstack(pts)
    assert np.isfinite(xy2).all() and np.array_equal(xy2[:REF],xy)
    print('final gradient',np.percentile(np.concatenate(errors),[50,95,99,100]))
    np.savez_compressed('fixed_tsne.npz',xy=xy2,nearest=np.vstack(ids),dist=np.vstack(distances),
                        gradient=np.concatenate(errors),mean=base['mean'],sd=base['sd'])


if __name__=='__main__':
    main()
