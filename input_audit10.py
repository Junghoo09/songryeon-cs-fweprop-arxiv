"""Post-lock input audit only. No candidate calls or training."""
import numpy as np, json, hashlib
from pathlib import Path
from round9_why_locked import generate_overloaded_with_distance as generate
rows=[]
for seed in range(7,12):
    rng=np.random.default_rng(7270+131*seed)
    alt=np.random.default_rng(seed+3300)
    counts={k:0 for k in ('n','query_echo','noise_key','noise_key_after','noise_answer_after','ow','raw_last_match','strict_last_match','raw_last_store','strict_last_store','raw_first_store','last_value','no_valid_store')}
    hashes=[hashlib.sha256(),hashlib.sha256()]
    for _ in range(12):
        X,Y,ow,dist,*_=generate(32,270,rng=rng,device='cpu')
        a=X[:,:-2].reshape(32,278,3).numpy().copy()
        keys=X[:,-1].numpy()
        mask=(a[:,:,0]==509)&(a[:,:,1]==keys[:,None])
        b,j=np.where(mask)
        c=a.copy()
        c[b,j,1]=(keys[b]+alt.integers(1,64,len(b)))%64
        assert np.array_equal(c[:,:,2],a[:,:,2])
        for row,strict,q,y,o in zip(a,c,keys,Y.numpy(),ow):
            counts['n']+=1
            counts['ow']+=int(o)
            counts['query_echo']+=int((row[:,0]==510).any())
            match=(row[:,1]==q)
            noise=(row[:,0]==509)&match
            loc=np.where((row[:,0]==508)&match)[0]
            if not len(loc):
                counts['no_valid_store']+=1
                continue
            tail=slice(loc[-1]+1,None)
            counts['noise_key']+=int(noise.any())
            counts['noise_key_after']+=int(noise[tail].any())
            counts['noise_answer_after']+=int((noise[tail]&(row[tail,2]==64+y)).any())
            counts['raw_first_store']+=int(row[loc[0],2]==64+y)
            counts['last_value']+=int(row[-1,2]==64+y)
            for i,(key,ev) in enumerate([('raw',row),('strict',strict)]):
                hashes[i].update(ev.astype('<i8').tobytes()+np.array([q,y],'<i8').tobytes())
                counts[key+'_last_match']+=int(ev[ev[:,1]==q][-1,2]==64+y)
                counts[key+'_last_store']+=int(ev[(ev[:,0]==508)&(ev[:,1]==q)][-1,2]==64+y)
    assert counts['raw_last_store']==counts['strict_last_store']==counts['strict_last_match']==384
    rows.append(dict(seed=seed,counts=counts,digests=[x.hexdigest() for x in hashes]))
totals={k:sum(x['counts'][k] for x in rows) for k in counts}
assert totals['query_echo']==0 and totals['n']==1920
print(totals)
Path('input_audit10.json').write_text(json.dumps(dict(rows=rows,totals=totals),indent=2))
