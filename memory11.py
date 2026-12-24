"""Only per-session core state is a fixed dict of dense numeric tensors."""
import torch as t
from functools import lru_cache
SLOTS=('name','drink','color','plan','rule','like','task','other')
N,L,D=8,24,128
ALPH='\x00'+''.join(chr(i) for i in range(32,127))+''.join(chr(i) for i in range(0xac00,0xd7a4))+'·…♡★♥'
@lru_cache(1)
def codes():
    g=t.Generator().manual_seed(2611)
    # Static alphabet, independent of the user and session.
    v=t.randn(len(ALPH),D,generator=g)
    return t.linalg.qr(t.randn(N,N,generator=g)).Q.contiguous(),t.nn.functional.normalize(v,dim=1)
def init():
    return dict(S=t.zeros(N,L*D),E=t.zeros(2,N,L*D),z=t.tensor([1.,-1.]),last=t.zeros(N),fb=t.tensor([1.10,.90]),mode=t.zeros(2))
def vector(value):
    _,V=codes()
    if len(value)>L or any(c not in ALPH for c in value):return None
    return V[[ALPH.index(c) for c in value.ljust(L,'\x00')]].reshape(-1)
def delta(M,E,k,v,z,i):
    beta=z.sigmoid()[i]
    e=v-k@M
    write=k[:,None]*e
    E.sub_(beta*k[None,:,None]*(k@E)[:,None,:])
    E[i].add_(write*(beta*(1-beta)))
    M.add_(beta*write)
def reset(s):
    # No text buffer, token cache or episode history to clear in this component.
    assert all(type(x)==t.Tensor and x.grad is None and not x.requires_grad for x in s.values())
def resolve(s,slot):
    if slot=='last' and s['last'].sum()>0:return SLOTS[int(s['last'].argmax())]
    return slot if slot in SLOTS else 'other'
def step(s,action,enabled=True):
    assert not t.is_grad_enabled()
    op,slot,value=action
    if op=='ASK':return 'ask'
    i=int(op not in ('SET','DELETE'))
    slot=resolve(s,slot);j=SLOTS.index(slot)
    if not i:s['last'].zero_()[j]=1
    k=codes()[0][j]
    v=vector(value)
    if v is None:
        if not i:return 'capacity'
        v=vector('')
    M,E,z=s['S'],s['E'],s['z']
    if op=='DELETE':v=t.zeros_like(v)
    before=k@M
    if enabled:
        delta(M,E,k,v,z,i)
        # Local supervision only from the current parse. Differentiate a fixed local target.
        err=k@M-(before if i else v)
        g=((k@E)*err).sum(1)/L
        z.sub_(1.5*g*s['fb']).clamp_(-7,7)
        s['mode'].zero_()[i]=1
    else:M.add_(k[:,None]*v)
    for x in (M,E):
        x.mul_(.9999).add_(.00002)
        x.add_(.02*t.randn_like(x)*x.square().mean().sqrt())
    return 'ignored' if i else 'written'
def feedback(s,hit):
    s['z'].add_((float(hit)-.5)*.08*s['mode']*t.tensor([1.,-1.])).clamp_(-7,7)
def read(s,slot):
    k,V=codes()
    r=(k[SLOTS.index(resolve(s,slot))]@s['S']).view(L,D)
    if r.norm(dim=1).mean()<.20:return ''
    score,index=(t.nn.functional.normalize(r,dim=1)@V.T).max(1)
    out=''
    for c,j in zip(score.tolist(),index.tolist()):
        if c<.53:return ''
        if j==0:break
        out+=ALPH[j]
    return out

