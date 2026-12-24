"""Post-hoc constructive baselines. Fixed rule uses known format and output coding."""
from attack import independent, data
from pathlib import Path
from replay import verify
import numpy as np, torch as t, json, time
import round9_why_locked as old
def stream(raw):
    # two constant-sized tables, one per tag. One token read at a time.
    tables=np.full((2,64),-1,np.int8)
    counts=[0,0]
    it=iter(raw)
    for tag in it:
        if tag==510:return int(tables[int(counts[1]<counts[0]),next(it)])
        k=next(it);v=next(it)
        tables[tag-508,k]=v-64
        counts[tag-508]+=1
def original(seed):
    r=np.random.default_rng(7270+131*seed)
    batch=[old.generate_overloaded_with_distance(32,270,rng=r,device='cpu')[:2] for _ in range(12)]
    x,y=[np.concatenate(z) for z in zip(*batch)]
    correct=sum(int(stream(row)==a) for row,a in zip(x,y))
    return x[:,:-2].reshape(-1,278,3)-np.array([508,0,64]),x[:,-1],y,correct
def run(seed):
    a,q,y,count=original(seed)
    # Unlabelled training calibration, using first tag frequency only
    rng=np.random.default_rng(seed)
    tags=old.generate_overloaded_with_distance(32,int(rng.choice((6,22,70))),rng=rng,device='cpu')[0][:,:-2:3]
    # Select tag with exactly eight occurrences across each example. Explicit task prior.
    valid=int(((tags==509).sum(1)==8).all())
    assert ((tags==508+valid).sum(1)==8).all()
    out={'seed':seed,'raw_rule':count,'calibration_tag':508+valid}
    for name,(ev,k,answers) in [('original',(a,q,y)),('new',data(seed,8))]:
        e=t.tensor(ev.transpose(1,2,0).copy(),device='cuda')
        key=t.tensor(k,device='cuda')
        # initialize only the fixed codebooks, no saved post-training weights
        t.manual_seed(seed)
        K=t.linalg.qr(t.randn(64,64,device='cuda')).Q
        K=t.nn.functional.normalize(K,dim=1).contiguous()
        V=t.linalg.qr(t.randn(16,16,device='cuda')).Q.contiguous()
        s=dict(K=K,V=V,W=V.T,z=t.tensor([80.,-80.],device='cuda')*(1-2*valid))
        t.manual_seed(seed+40000)
        p=independent(s,e,key)[0].cpu().numpy()
        out[name]=int((p==answers).sum())
    return out
if __name__=='__main__':
    verify()
    with old.forbid_autograd(),t.inference_mode():
        rows=[run(seed) for seed in range(7,12)]
    print(rows)
    Path('baseline.json').write_text(json.dumps(rows,indent=2))
