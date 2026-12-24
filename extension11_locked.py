import math,time,os,json,subprocess,random,threading,statistics,gc
import torch as t,numpy as np
from round11_locked import verify,sha,wait_safe,start,OUT,save,SEEDS,r,b,Path
def life(seq):
    for j in range(2,len(seq)):
        if min(seq[j-2:j+1])>=8:return (j+1)*640
    return None
def marathon(seed,bits,sleep,p):
    import endurance11 as E
    assert sha('.git/alice')=='01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e'
    corp=[np.load('data_arxiv/'+f+'.npy',mmap_mode='r') for f in ['lm_train','ptb_train']]+[np.memmap('.git/alice',dtype=np.uint8,mode='r')]
    m=b.model(seed,True)
    st=E.Run(m,bits,seed)
    assert st.inj.asym_sigma==.1 and st.inj.state_noise_sigma==.02
    rows=[];counter=0;tid=time.monotonic();fail=None;secs=0
    for phase in range(30):
        offset=(phase//3)*10241
        raw=corp[phase%3][offset:offset+10241]
        losses=[]
        for i in range(160):
            wait_safe()
            x,y=r.get_lm_batch(raw,np.array([i]),64,'cuda')
            try:val=st.update(x,y,phase*160+i)
            except RuntimeError as ex:
                if 'Nonfinite local gradient' not in str(ex):raise
                val=math.nan
            counter+=64
            b.guard(m)
            if not math.isfinite(val):
                fail=counter;break
            losses.append(val/math.log(2))
            if sleep and i%10==9:
                t.cuda.synchronize();a=time.monotonic()
                st.sleep()
                t.cuda.synchronize();secs+=time.monotonic()-a
        windows=[statistics.mean(losses[k:k+10]) for k in range(0,len(losses)-9,10)]
        rows.append(dict(phase=phase,domain='ABC'[phase%3],windows=windows))
        if phase%5==4:print(p,phase,counter,round(time.monotonic()-tid,1),flush=True)
        if fail:break
    seq=[v for row in rows for v in row['windows']]
    assert counter==307200 or fail
    save(p,dict(seed=seed,bits=bits,sleep=sleep,rows=rows,tokens=counter,first_failure=life(seq) or fail,
          nonfinite=fail,mean=statistics.mean(seq) if seq else None,sleep_seconds=secs,seconds=time.monotonic()-tid,
          info=st.info,code=sha('endurance11.py')))
class Meter:
    def __init__(self):
        self.samples=[]
        self.proc=subprocess.Popen(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=power.draw','--format=csv,noheader,nounits','-lms','100'],stdout=subprocess.PIPE,text=True)
        def collect():
            for line in self.proc.stdout:
                self.samples.append((time.monotonic(),float(line.strip())))
        self.thread=threading.Thread(target=collect,daemon=True);self.thread.start()
        time.sleep(.6)
    def stop(self):
        time.sleep(.3);self.proc.terminate();self.thread.join(timeout=3)
def questions(seed):
    R=random.Random(seed+523)
    for i in range(300):
        j=i%4
        if j==0:
            x,y=R.randint(11111,99999),R.randint(111,999)
            yield 'calc',f'{x} * {y}',str(x*y)
        elif j==1:
            x=R.randint(200,999)
            yield 'copy',f'다음 숫자만 그대로 답해 줘. {x}',str(x)
        elif j==2:
            x,y,z=R.randint(20,99),R.randint(2,9),R.randint(2,19)
            yield 'reason',f'상자 {y}개에 각각 {x}개의 구슬이 있다. 그중 총 {z}개를 빼면 몇 개 남아? 숫자만 답해.',str(x*y-z)
        else:
            x=R.choice(['토리','단비','별빛','보름','푸름','마루','나비','초롱','고래','호수'])
            yield 'memory','내 호출명이 뭐야?',x
def route_jobs(todo):
    import router11 as R
    import frozen11 as F
    import memory11 as C
    strong=F.Frozen('32B-AWQ')
    small=F.Frozen('0.6B')
    assert all(not v.requires_grad for x in (strong,small) for v in x.model.parameters())
    for seed in todo:
        report={}
        for adaptive in [False,True]:
            policy=R.init()
            memory=C.init()
            rows=[];t.manual_seed(seed)
            meter=Meter()
            try:
                t.cuda.synchronize();a=time.monotonic()
                for i,(kind,q,y) in enumerate(questions(seed)):
                    wait_safe()
                    stamp=time.monotonic()
                    if kind=='memory':
                        parsed=strong.parse('앞으로 내 호출명은 '+y+'라고 기억해 줘.')
                        if adaptive:C.step(memory,parsed,True)
                        del parsed
                        strong.clear();C.reset(memory)
                    k=R.choose(policy,q,i) if adaptive else 1
                    assert k in [0,1,2]
                    reply=R.perform(k,q,strong,small,memory if adaptive else None)
                    hit=int(reply.strip(' .!?\n').casefold()==y.casefold())
                    if adaptive:
                        R.feedback(policy,hit)
                        if kind=='memory':C.feedback(memory,hit)
                    t.cuda.synchronize()
                    rows.append([kind,k,hit,stamp-a,time.monotonic()-a])
                stop=time.monotonic()
            finally:meter.stop()
            samples=[[u-a,w] for u,w in meter.samples]
            assert len(samples)>5 and samples[0][0]<=0 and samples[-1][0]>=stop-a
            xx,yy=np.array(samples).T
            ts=np.array([0]+[v[4] for v in rows])
            energy=[]
            for l,h in zip(ts,ts[1:]):
                k=np.r_[l,xx[(xx>l)&(xx<h)],h]
                energy.append(float(np.sum(np.diff(k)*(np.interp(k[:-1],xx,yy)+np.interp(k[1:],xx,yy))*.5)))
            report[str(int(adaptive))]=dict(rows=rows,samples=samples,joules=energy,elapsed=stop-a)
            print('ROUTE',seed,adaptive,sum(x[2] for x in rows),sum(energy),flush=True)
        save(OUT/f'route_{seed}.json',report)
def run():
    import fcntl
    start();verify()
    for line in Path('extension11.sha256').read_text().splitlines():
        h,f=line.split();assert sha(f)==h
    with r.forbid_autograd(),t.cuda.stream(t.cuda.Stream()):
        for bits in [8,12,16]:
            for seed in SEEDS:
                for sleep in [0,1]:
                    name=f'life_{bits}_{seed}_{sleep}';p=OUT/(name+'.json')
                    with open('.git/'+name+'.lock','w') as f:
                        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                        if p.exists():continue
                        marathon(seed,bits,sleep,p);gc.collect();t.cuda.empty_cache()
        with open('.git/routes.lock','w') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return
            todo=[s for s in SEEDS if not (OUT/f'route_{s}.json').exists()]
            if todo:route_jobs(todo)
if __name__=='__main__':run();print('EXT_DONE',flush=True)

