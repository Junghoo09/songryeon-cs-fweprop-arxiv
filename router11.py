"""Three actions. Store only the sufficient statistics and the most recent action."""
import re,math,operator
import torch as t
import memory11 as C
OP={'+':operator.add,'-':operator.sub,'*':operator.mul}
def init():
    return dict(n=t.zeros(4,3),reward=t.zeros(4,3),last=t.zeros(4,3))
def arithmetic(q):
    m=re.fullmatch(r'\s*(-?\d{1,10})\s*([+*\-])\s*(-?\d{1,10})\s*[=?]?\s*',q.replace('×','*'))
    if m:return str(OP[m[2]](int(m[1]),int(m[3])))
def context(q):
    if arithmetic(q) is not None:return 0
    if any(w in q for w in ('호출명','기억','별명','내 ','내가','my ','내일','아까','나를','다음부터','계획','규칙','좋아','선호')):return 3
    return 2 if len(q)>32 or any(w in q for w in ('이유','분석','추론','증명','검증','왜')) else 1
def choose(s,q,i):
    assert not t.is_grad_enabled()
    j=context(q)
    n=s['n'][j]
    score=s['reward'][j]/n.clamp_min(1)+.48*((1+n.sum()).log()/(n+1)).sqrt()
    score[n==0]=10
    k=int(score.argmax())
    s['last'].zero_()[j,k]=1
    return k
def feedback(s,hit):
    assert not t.is_grad_enabled()
    a=s['last']
    s['n'].add_(a)
    s['reward'].add_(a*(float(hit)-t.tensor([.05,.30,.01])))
    a.zero_()
def perform(k,q,strong,small,memory=None):
    # Numeric metering of actual generations inside perform. No prompt, answer or key logging.
    import sys,os
    parser=big=fast=tool=0
    try:
        if k==2:
            tool=1
            return arithmetic(q) or '계산할 수 없음'
        if memory is not None and context(q)==3:
            parser=1
            ask=strong.parse(q)
            if ask[0]=='ASK':
                value=C.read(memory,ask[1])
                if value:return value
        fast=int(k==0);big=int(k==1)
        return (small if k==0 else strong).answer(q)
    finally:
        if sys.argv[0].endswith('extension11_locked.py'):
            with open(f'.git/meter-{os.getpid()}.tsv','a') as f:
                print(int(memory is not None),k,parser,big,fast,tool,file=f)
