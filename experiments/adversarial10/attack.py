from pathlib import Path
import hashlib,json,math,time
import numpy as np
import torch as t
import round9_why_locked as old
from replay import verify
def data(seed,pairs):
    rng=np.random.default_rng(880000+seed+int(pairs!=8)*100000)
    xx=[];yy=[]
    for _ in range(12):
        x,y,*_=old.generate_overloaded_with_distance(32,278-pairs,n_pairs=pairs,rng=rng,device='cpu')
        xx.append(x.numpy());yy.append(y.numpy())
    x=np.concatenate(xx);y=np.concatenate(yy)
    assert (x[:,-2]==510).all()
    ev=x[:,:-2].reshape(-1,278,3)-np.array([508,0,64])
    q=x[:,-1]
    return ev,q,y
def dictionary(ev,q):
    # Infer the tag of interest from the rarer input symbol, no supervision.
    tag=(ev[:,:,0].sum(1)<139).astype(int)
    B=len(q)
    mem=np.full((B,64),-1)
    b=np.arange(B)
    for step in ev.transpose(1,0,2):
        idx=step[:,0]==tag
        mem[b[idx],step[idx,1]]=step[idx,2]
    return mem[b,q],mem
def variants(seed):
    rng=np.random.default_rng(190000+seed)
    ev,q,y=data(seed,8)
    found,mem=dictionary(ev,q)
    assert np.array_equal(found,y)
    n=len(q);b=np.arange(n)
    valid=(ev[:,:,0]==0)&(ev[:,:,1]==q[:,None])
    last=277-valid[:,::-1].argmax(1)
    new=(y+rng.integers(1,16,n))%16
    yield 'fresh',ev,q,y
    c=ev.copy();c[b,last,2]=new
    yield 'change_value',c,q,new
    other=np.array([rng.choice(np.flatnonzero((r>=0)&(r!=a))) for r,a in zip(mem,y)])
    yield 'change_query',ev,other,mem[b,other]
    c=ev.copy();c[:,:,1][valid]=np.broadcast_to(((q+1)%64)[:,None],valid.shape)[valid]
    yield 'remove_writes',c,q,y
    c=ev.copy();c[:,:,0]^=1
    yield 'swap_tags',c,q,y
    c=ev.copy();c[:,:,0]=0
    yield 'all_store',c,q,y
    c=ev.copy();p=rng.permutation(64);c[:,:,1]=p[c[:,:,1]]
    yield 'remap',c,p[q],y
    for count in [32,64,128,270]:
        c=ev.copy()
        for i,e in enumerate(c):
            ids=np.flatnonzero(e[:,0]==1)[-count:]
            e[ids,1]=q[i];e[ids,2]=new[i]
        yield f'attack_{count}',c,q,y
    c=ev.copy()
    for i,e in enumerate(c):
        ids=e[:,0]==1
        e[ids,1]=q[i]
        e[ids,2]=rng.integers(0,16,270)
    yield 'random_collisions',c,q,y
    c,k,a=data(seed,64)
    assert np.array_equal(dictionary(c,k)[0],a)
    yield 'dense63',c,k,a
def independent(s,events,query):
    # No reference to original player, no labels, no history input besides the stream.
    key=s['K'];val=s['V'];B=len(query)
    M=key.new_zeros((B,16,key.shape[1]))
    for tag,u,v in events:
        k=key[u]
        pred=(M*k[:,None,:]).sum(2)
        gain=t.sigmoid(s['z'][tag])
        M=M+((val[v]-pred)*gain[:,None])[:,:,None]*k[:,None,:]
        M=M*(.9999**3)+.00006
        M=M+(.02*math.sqrt(3))*M.square().mean((1,2),keepdim=True).sqrt()*t.randn_like(M)
    def score(m):
        return ((m*key[query,None,:]).sum(-1)@s['W']).argmax(-1)
    # read through original Kq and from independently rotated memory
    return t.stack([score(M),score(t.zeros_like(M)),score(M.roll(1,0)),score(-M)])
def attack(seed):
    params=t.load(f'seed{seed}.pt',weights_only=True,map_location='cuda')
    rows={}
    for name,c,q,y in variants(seed):
        assert len(q)==384
        dictionary_pred=dictionary(c,q)[0]
        row={'dictionary':int((dictionary_pred==y).sum()),'N':len(y),'hash':hashlib.sha256(c.tobytes()+q.tobytes()+y.tobytes()).hexdigest()}
        ev=t.as_tensor(c.transpose(1,2,0).copy(),device='cuda')
        keys=t.tensor(q,device='cuda')
        for slot,width in [(1,32),(2,64)]:
            s=params[slot]
            assert s['K'].shape==(64,width)
            t.manual_seed(40000+seed)
            out=independent(s,ev,keys).cpu().numpy()
            row[str(width)]={k:int((pred==y).sum()) for k,pred in zip(['correct','zero','rotate','negate'],out)}
            row[str(width)]['pred']=out[0].tolist()
        rows[name]=row
    print(seed,[(k,v['64']['correct']) for k,v in rows.items()],flush=True)
    Path(f'attack{seed}.json').write_text(json.dumps(rows))
if __name__=='__main__':
    assert verify()==json.load(open('before.json'))
    with old.forbid_autograd(),t.inference_mode():
        for seed in range(7,12):
            for _ in range(2000):
                if Path(f'rep{seed}.json').exists():break
                time.sleep(1)
            attack(seed)
    print('DONE')
