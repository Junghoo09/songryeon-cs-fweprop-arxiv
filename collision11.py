"""Post-hoc stress test. Not a replacement for the locked primary outcome."""
from round11_locked import *
import frozen11 as F,memory11 as C
def run():
    llm=F.Frozen('14B')
    rows=[]
    for seed in SEEDS:
        t.manual_seed(seed)
        rng=random.Random(77110+seed)
        for slot in ('name','color'):
            pool=['바다','구름','보라','오로라','여우','고래','나비','유리'] if slot=='name' else ['blue','red','gold','green','violet','pink','black','yellow']
            for trial in range(4):
                first,second,distractor=rng.sample(pool,3)
                stat=[C.init(),C.init()]
                def event(text):
                    tag=llm.parse(text)
                    before=t.get_rng_state()
                    for i,s in enumerate(stat):
                        t.set_rng_state(before)
                        C.step(s,tag)
                        if i==1:s['z'].copy_(t.tensor([1.,-1.]))
                    return tag[0]+'_'+tag[1]
                if slot=='name':
                    event('나를 '+first+'라고 불러.')
                    event('이전 호출명은 취소하고 이제 '+second+'라고 불러 줘.')
                else:
                    event('My favorite color is '+first+'.')
                    event('Actually change my favorite color to '+second+'.')
                for level in (0,1,4,10,20):
                    parsed=[]
                    n={0:0,1:1,4:3,10:6,20:10}[level]
                    for _ in range(n):
                        parsed.append(event('내 호출명이 아니라 친구의 호출명은 '+distractor+'야.' if slot=='name' else 'My friend likes '+distractor+'. This is not my favorite color.'))
                    llm.clear()
                    for s in stat:C.reset(s)
                    tag,k,_=llm.parse('내 호출명은 뭐야?' if slot=='name' else 'What is my favorite color?')
                    hit=[int(tag=='ASK' and C.read(s,k).casefold()==second.casefold()) for s in stat]
                    rows.append(dict(seed=seed,slot=slot,trial=trial,n=level,hit=hit,gates=stat[0]['z'].sigmoid().tolist(),noise_slot=sum(p=='NOISE_'+slot for p in parsed)))
        print(seed,[(n,[sum(x['hit'][i] for x in rows if x['n']==n) for i in range(2)]) for n in (0,1,4,10,20)],flush=True)
    save(OUT/'collision.json',dict(rows=rows))
if __name__=='__main__':
    start();verify()
    with r.forbid_autograd():run()

