"""Supplementary matched-tools control. Use the same prompts and meter as extension11_locked."""
import extension11_locked as E
from round11_locked import *
import router11 as R
def choose(state,q,i):
    j=R.context(q)
    k=2 if j==0 else 1
    state['last'].zero_()[j,k]=1
    return k
def fixed(seed):
    # The only changes to the locked procedure are arm selection, selector,
    # distinct output path, and forbidding router reward adaptation.
    import inspect
    body=inspect.getsource(E.route_jobs)
    for a,b in [('in [False,True]','in [True]'),('R.choose(policy,q,i)','choose(policy,q,i)'),
                ('R.feedback(policy,hit)',"policy['last'].zero_()"),('route_{seed}', 'static_{seed}'),('reply=R.perform(k,q,strong,small,memory if adaptive else None)', 'reply=traced(k,q,strong,small,memory)')]:
        assert body.count(a)==1
        body=body.replace(a,b)
    def traced(k,q,strong,small,memory):
        counter=[0]
        orig=strong.answer
        def trace(*a,**kw):
            counter[0]+=1
            return orig(*a,**kw)
        strong.answer=trace
        try:return R.perform(k,q,strong,small,memory)
        finally:
            del strong.answer
            with open(OUT/f'static_calls_{seed[0]}.tsv','a') as f:
                print(k,int(R.context(q)==3),counter[0],file=f)
    ns=dict(vars(E),choose=choose,traced=traced)
    exec(body,ns)
    ns['route_jobs'](seed)
if __name__=='__main__':
    import fcntl
    start();verify()
    with r.forbid_autograd(),t.cuda.stream(t.cuda.Stream()):
        jobs=[];handles=[]
        for n in SEEDS:
            h=open('.git/static'+str(n)+'.lock','w')
            try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            handles.append(h)
            if not (OUT/f'static_{n}.json').exists():jobs.append(n)
            if len(jobs)==3:break
        if jobs:fixed(jobs)

