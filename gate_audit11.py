"""Post-lock paired control. Same parser events and per-turn random draws."""
import torch as t
import frozen11 as F,memory11 as C
import round11_locked as j
from thermal11 import start,wait_safe
def test(size):
    m=F.Frozen(size)
    rows=[]
    for seed in j.SEEDS:
        t.manual_seed(seed)
        for i,case,turns,q,y in j.episodes(seed):
            active=C.init();fixed=C.init();neutral=C.init();neutral['z'].zero_()
            states=(active,fixed,neutral)
            for x in turns:
                act=m.parse(x)
                rng=t.get_rng_state()
                for z in states:
                    t.set_rng_state(rng)
                    prior=z['z'].clone()
                    C.step(z,act)
                    if z is not active:z['z'].copy_(prior)
            del x,act,turns,rng
            m.clear()
            for z in states:C.reset(z)
            tag,slot,_=m.parse(q)
            pred=[C.read(z,slot) if tag=='ASK' else '' for z in states]
            rows.append(dict(seed=seed,i=i,case=case,exact=[int(a.strip(' .!?"').casefold()==y.casefold()) for a in pred]))
        print(size,seed,[sum(x['exact'][i] for x in rows) for i in range(3)],flush=True)
    j.save(j.OUT/('gateaudit_'+size+'.json'),dict(order=['adaptive','frozen_same_prior','zero_logits'],rows=rows))
if __name__=='__main__':
    start();j.verify()
    with j.r.forbid_autograd():test('14B')

