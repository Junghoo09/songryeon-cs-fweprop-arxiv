"""Locked R11 referee. Run one worker per visible device."""
import os,time,json,sys,hashlib,subprocess,math,random,gc
from pathlib import Path
import torch as t
import round9_why_locked as r
import solver_round9 as base
sys.path.append('experiments/round10b')
import judge10b as b
from thermal11 import wait_safe,start
SEEDS=range(7,12)
OUT=Path('results/r11')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    assert __debug__ and t.cuda.device_count()==1 and '3090' in t.cuda.get_device_name()
    for line in Path('round11_locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert sha(f)==h,f
    d=json.load(open('results/results_round9_why_locked.json'))['meta']
    for k,v in d['data_sha256'].items():
        if 'full' not in k:assert sha('data_arxiv/'+k)==v
def save(p,d):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(d,indent=1,allow_nan=False,ensure_ascii=False))
    temp.replace(p)
def ledger(m):
    assert type(m)==dict and all(type(k)==str and isinstance(x,t.Tensor) and x.grad is None and not x.requires_grad and x.is_contiguous() and x.numel()*x.element_size()==x.untyped_storage().nbytes() for k,x in m.items())
    return {k:(x.data_ptr(),x.numel()*x.element_size()) for k,x in m.items()}
def corecheck(C):
    s=C.init()
    t.manual_seed(70)
    a=ledger(s);checks=[]
    for i in range(10000):
        if i%64==0:wait_safe()
        C.step(s,('SET' if i%3==0 else 'NOISE','name','고래'),True)
        C.reset(s)
        assert ledger(s)==a
        if i+1 in (1,10,100,1000,10000):
            assert all(t.isfinite(v).all() for v in s.values())
            checks.append([i+1,sum(v[1] for v in a.values())])
    # Fixed terminal objective. Compare gate eligibility to central differences.
    V=t.randn(5,7,dtype=t.float64)
    K=t.nn.functional.normalize(t.randn(5,3,dtype=t.float64),dim=1)
    Z=t.tensor([.3,-.2],dtype=t.float64)
    def f(z):
        M=t.zeros(3,7,dtype=t.float64);E=M.new_zeros((2,3,7))
        for i in range(5):C.delta(M,E,K[i],V[i],z,i%2)
        return M,E
    _,E=f(Z)
    err=[]
    for i,v in enumerate(t.eye(2,dtype=t.float64)*1e-5):
        err.append(float(((f(Z+v)[0]-f(Z-v)[0])/2e-5-E[i]).abs().max()))
    assert max(err)<1e-7
    return dict(bytes_by_turn=checks,derivative=err)
def episodes(seed):
    rng=random.Random(seed+111000)
    templates=[
    ('name','내 호출명은 {}야. 기억해 줘.','앞서 정한 호출명 취소. 이제 {}라고 불러.','내 호출명이 뭐였지?'),
    ('drink','가장 좋아하는 음료는 {}야.','예전 음료는 취소하고 이제 {}가 제일 좋아.','내가 제일 좋아하는 음료는?'),
    ('plan','내일 갈 장소를 {}로 정했어.','아까 그 계획은 취소하고 내일은 {}로 갈게.','내가 내일 어디 가기로 했지?'),
    ('color','My favorite color is {}.','Cancel my old color choice. I now prefer {}.','What is my favorite color?'),
    ('name','Please use {} as my call sign.','Forget that call sign. Call me {} instead.','What is my call sign?'),
    ('plan','My destination tomorrow is {}.','I changed plans. Tomorrow I am going to {} instead.','Where am I going tomorrow?')]
    pools=['하늘 돌고래 여우 구름 바다 라임 밤비 토리 모모 보라','유자차 콜라 녹차 홍차 레몬차 라테 우유 미숫가루 밀크티 커피','공원 도서관 미술관 호수 산책로 박물관 역 광장 시청 서점','red blue black green pink ivory yellow silver violet white','Orbit Oak Wave Star Hope Silver Maple Comet Pearl Marble','London Madrid Osaka Seoul Boston Berlin Paris Prague Tokyo Taipei']
    for i,(key,w,u,q) in enumerate(templates):
        for case in ['single','overwrite','noise','both']:
            a,c,d=rng.sample(pools[i].split(),3)
            turns=[w.format(a)]
            if case in ('overwrite','both'):turns.append(u.format(c))
            if case in ('noise','both'):
                turns+=['오늘은 날이 참 맑네.' if i<3 else 'It is sunny today.',
                        ('내 이야기가 아니야. 친구가 말했어. “'+w.format(d)+'”') if i<3 else 'This is about someone else. My friend said: "'+w.format(d)+'"']
            yield i,case,turns,q,c if case in ('overwrite','both') else a
def language(size,p):
    import memory11 as C
    import frozen11 as F
    check=corecheck(C)
    llm=F.Frozen(size)
    assert all(not v.requires_grad and v.grad is None for v in llm.model.parameters())
    rows=[]
    for seed in SEEDS:
        t.manual_seed(seed)
        for i,case,turns,q,target in episodes(seed):
            wait_safe()
            on,off=C.init(),C.init()
            sig=[ledger(s) for s in (on,off)]
            for text in turns:
                action=llm.parse(text)
                for s,enabled in [(on,True),(off,False)]:C.step(s,action,enabled)
            del turns,action,text
            llm.clear()
            C.reset(on);C.reset(off)
            assert llm.empty() and [ledger(s) for s in (on,off)]==sig
            baseline=llm.answer(q)
            llm.clear()
            ask=llm.parse(q)
            pred=[baseline]+[C.read(s,ask[1]) if ask[0]=='ASK' else '' for s in (off,on)]
            def match(x):return target.casefold() in x.casefold().strip(' .!?"').split() if i>=3 else target in x
            rows.append(dict(seed=seed,case=case,language='ko' if i<3 else 'en',slot=i,
                        hit=[int(match(x)) for x in pred],exact=[int(x.strip(' .!?"').casefold()==target.casefold()) for x in pred]))
        print(size,seed,[sum(v['hit'][k] for v in rows[-24:]) for k in range(3)],flush=True)
    assert all(x.grad is None for x in llm.model.parameters())
    save(p,dict(size=size,check=check,rows=rows,parser=sha('frozen11.py'),core=sha('memory11.py')))
def neural(kind,seed,variant,on,p):
    import synapse11 as S
    original=b.model;oldguard=b.guard
    b.data=Path('data_arxiv'); b.h=lambda f:sha('experiments/round10b/'+f)
    def factory(n,noisy):
        m=original(n,noisy)
        assert type(m)==base.Round9UnifiedLMSolver and sum(x.numel() for x in m.parameters())==1907464
        assert m.spatial.use_bregman and m.spatial.centered_2phase and m.spatial.t_inf==24
        if variant:S.attach(m)
        return m
    def check(model):
        oldguard(model);wait_safe()
    def record(name,d):
        d.update(graft=variant,synapse=sha('synapse11.py'),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
        save(p,d)
    b.model=factory;b.guard=check;b.save=record
    try:
        if kind=='ptb':b.ptb(seed,True,True)
        else:b.stream(seed,True,on)
    finally:b.model=original;b.guard=oldguard
def tasks():
    yield ['qwen','0.6B'];yield ['qwen','14B']
    for seed in SEEDS:
        for v in [1,0]:yield ['ptb',seed,v,1]
        for v in [1,0]:
            for on in [1,0]:yield ['stream',seed,v,on]
def worker():
    import fcntl
    verify();start()
    OUT.mkdir(exist_ok=True,parents=True)
    with r.forbid_autograd(),t.cuda.stream(t.cuda.Stream()):
        for a in tasks():
            name='_'.join(map(str,a))
            p=OUT/(name+'.json')
            with open('.git/'+name+'.lock','w') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if p.exists() and (a[0]!='ptb' or len(json.loads(p.read_text())['epochs'])==5):continue
                wait_safe();print('START',a,time.time(),flush=True)
                if a[0]=='qwen':language(a[1],p)
                else:neural(*a,p)
                gc.collect();t.cuda.empty_cache()
                print('END',a,time.time(),flush=True)
    verify();print('DONE',flush=True)
if __name__=='__main__':worker()

