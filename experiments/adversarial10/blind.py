"""Post-hoc mechanistic test. No label in constructing decoys or predicting."""
from attack import data, independent
from replay import verify
import torch as t,numpy as np,time,json
from pathlib import Path
import round9_why_locked as old
def run(seed):
    ev,q,truth=data(seed,8)
    saved=t.load(f'seed{seed}.pt',weights_only=True,map_location='cuda')
    original=saved[2]
    blocked=dict(original,z=original['z'].clone())
    blocked['z'][1]=-100.
    scores={}
    for k in [64,80,88,96,104,112,128]:
        a=ev.copy()
        assert (a[:,-k:,0]==1).all()
        a[:,-k:,1]=q[:,None]
        a[:,-k:,2]=0
        e=t.tensor(a.transpose(1,2,0).copy(),device='cuda')
        query=t.tensor(q,device='cuda')
        scores[k]={}
        for name,s in [('learned',original),('block',blocked)]:
            t.manual_seed(seed+40000)
            out=independent(s,e,query)[0].cpu().numpy()
            mask=truth!=0
            scores[k][name]=dict(n=len(q),correct=int((out==truth).sum()),nonzero=int(mask.sum()),
                    correct_nonzero=int((out[mask]==truth[mask]).sum()),to_zero=int((out[mask]==0).sum()))
    Path(f'blind{seed}.json').write_text(json.dumps(scores,indent=2))
    print(seed,[x['learned']['correct'] for x in scores.values()],scores[128]['block']['correct'],flush=True)
if __name__=='__main__':
    verify()
    with t.inference_mode(),old.forbid_autograd():
        for seed in range(7,12):
            for _ in range(1200):
                if Path(f'rep{seed}.json').exists():break
                time.sleep(1)
            run(seed)
    print('DONE')
