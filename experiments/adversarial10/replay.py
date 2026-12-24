from pathlib import Path
import json,time,hashlib
import torch as t
import round10_three_walls_locked as j
import solver_round10 as P
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def verify():
    m={}
    for name in ['original_r10.sha256','files_r10.sha256']:
        for line in Path(name).read_text().splitlines():
            h,f=line.split()
            assert sha('../../'+f)==h.lower(),f
            m[f]=h.lower()
    for f in ['round9_why_locked.py','round10_three_walls_locked.py','solver_round10.py']:assert sha(f)==m[f]
    assert t.cuda.device_count()==1 and '5080' in t.cuda.get_device_name()
    return m
if __name__=='__main__':
    Path('before.json').write_text(json.dumps(verify()))
    prior=json.load(open('../../results/results_round10_three_walls.json'))
    j.guard()
    j.P=P
    orig=j.query
    def watch(s,key,y,train,trace):
        if train:return orig(s,key,y,train,trace)
        slot=id(s)
        if slot not in states:states[slot]={k:x.clone() for k,x in s.items() if k not in ('M','E')}
        pred=orig(s,key,None,False,trace)
        checks.append(t.all(pred==orig(s,key,y,False,trace)))
        for k,x in states[slot].items():checks.append(t.all(s[k]==x))
        return pred
    j.query=watch
    start=time.time()
    with j.forbid_autograd(),t.inference_mode():
        j.gate0()
        for i,seed in enumerate(j.seeds):
            states={};checks=[]
            out=j.recall(seed)
            assert len(states)==5
            t.save([{k:v.cpu() for k,v in s.items()} for s in states.values()],f'seed{seed}.pt')
            ref=prior['recall'][i]
            same=[x[k]['bits']==y[k]['bits'] for x,y in zip(out['results'],ref['results']) for k in ['original','strict']]
            data=dict(seed=seed,match=same,exact_json=out==ref,unchanged_and_label_free=t.stack(checks).all().item(),checks=len(checks),replay=out)
            Path(f'rep{seed}.json').write_text(json.dumps(data,indent=2))
            print(seed,same,out==ref,data['unchanged_and_label_free'],time.time()-start,flush=True)
    assert verify()==json.load(open('before.json'))
    print('DONE')
