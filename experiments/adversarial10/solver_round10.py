import torch as t

def init_stream_state(batch_size,d,noise):
    if d==0:
        return dict(table=t.zeros(7424,256,device='cuda'),
                    hist=t.zeros(4,dtype=t.long,device='cuda'),
                    fb=1.+.1*noise*t.randn(256,device='cuda'))
    K=t.linalg.qr(t.randn(64,d,device='cuda')).Q
    V=t.linalg.qr(t.randn(16,16,device='cuda')).Q
    return dict(K=t.nn.functional.normalize(K,dim=1).contiguous(),V=V.contiguous(),
                z=t.zeros(2,device='cuda'),W=t.zeros(16,16,device='cuda'),
                fb=1.+.1*noise*t.randn(16,16,device='cuda'),
                M=t.zeros(batch_size,16,d,device='cuda'),
                E=t.zeros(batch_size,2,16,d,device='cuda'))

def delta(m,E,k,v,i,z,trace):
    b=z.sigmoid()[i]
    residual=v-t.bmm(m,k.unsqueeze(-1)).squeeze(-1)
    write=residual.unsqueeze(-1)*k[:,None,:]
    if trace:
        # forward sensitivity of both erase and write
        erased=(E*k[:,None,None,:]).sum(-1)
        E.sub_((b[:,None,None]*erased).unsqueeze(-1)*k[:,None,None,:])
        slope=(i[:,None]==t.arange(2,device=i.device))*(b*(1-b))[:,None]
        E.add_(slope[:,:,None,None]*write[:,None])
    m.add_(b[:,None,None]*write)

def read(m,E,q):
    return (m*q[:,None,:]).sum(-1),(E*q[:,None,None,:]).sum(-1)

def residual(logits,y):
    return logits.softmax(-1)-(y[:,None]==t.arange(logits.size(1),device=y.device)).to(logits.dtype)

def credit(r,G,W,y,fb):
    error=residual(r@W,y)/len(y)
    # Project eligibility into logit coordinates BEFORE contracting the observed error.
    return ((G@(W*fb))*error[:,None,:]).sum((0,2)),r.T@error

def context(hist,x):
    b,l=x.shape
    if l==1:
        seq=t.cat((hist.view(1,4),x),1)
        hist.copy_(seq[0,1:].clone())
    else:
        seq=t.nn.functional.pad(x,(4,0))
    h=x
    idx=[x]
    for j in range(1,5):
        h=(257*h+seq[:,4-j:4-j+l])%2147483647
        idx=idx+[256+(j-1)*1792+((h*2654435761%2147483647)%1792)]
    return t.stack(idx,-1).reshape(-1,5)

def local(a,y,fb,reg):
    return (residual(a.sum(1),y)*fb)[:,None,:]+reg*a

def update(table,ix,g):
    ids=ix.flatten()
    n=t.zeros(table.size(0),device=table.device)
    n.scatter_add_(0,ids,t.ones_like(ids,dtype=table.dtype))
    table.index_add_(0,ids,g.flatten(0,1)*n[ids,None].rsqrt(),alpha=-.45)
