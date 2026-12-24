"""Rebuild the tables from trial files without rerunning the GPU jobs."""
import json, hashlib, statistics as st
from pathlib import Path
from collections import Counter
P=Path('results/r11')
S=range(7,12)
def get(name):return json.loads((P/(name+'.json')).read_text())
def avg(rows,fields):return {k:st.mean(r[k] for r in rows) for k in fields.split()}
def neural(v):
    rows=[]
    for s in S:
        e=get(f'ptb_{s}_{v}_1')['epochs']
        y=[a['noisy_test'] for a in e]
        assert len(e)==5
        off,on=[get(f'stream_{s}_{v}_{i}')['phases'] for i in [0,1]]
        assert all(len(a['pre'])==160 for a in off+on)
        gain=lambda i:st.mean(off[i]['pre'])-st.mean(on[i]['pre'])
        rows.append(dict(seed=s,noisy=y,final=y[-1],clean=e[-1]['test'],spikes=sum(b-a>.25 for a,b in zip(y,y[1:])),
            forgetA=on[1]['A']-on[0]['A'],forgetB=on[2]['B']-on[1]['B'],gainB=gain(1),gainA2=gain(2)))
    return dict(rows=rows,mean=avg(rows,'final clean forgetA forgetB gainB gainA2'),spikes=sum(a['spikes'] for a in rows))
def count(r,col='exact'):
    return [sum(v) for v in zip(*(x[col] for x in r))]
def language(name):
    d=get(name);r=d['rows'];assert len(r)==120
    return dict(n=len(r),exact=count(r),hit=count(r,'hit') if 'hit' in r[0] else None,
        by_case={k:count([x for x in r if x['case']==k]) for k in ['single','overwrite','noise','both']},
        by_seed=[count([x for x in r if x['seed']==s]) for s in S],checks=d.get('check'))
def life(bits,sleep):
    rows=[]
    for seed in S:
        d=get(f'life_{bits}_{seed}_{sleep}')
        w=[x for a in d['rows'] for x in a['windows']]
        spans=[i for i in range(2,len(w)) if min(w[i-2:i+1])>=8]
        fail=(spans[0]+1)*640 if spans else d['nonfinite']
        assert fail==d['first_failure'] and (d['tokens']==307200 or d['nonfinite'])
        by={}
        for k in 'ABC':
            seq=[a['windows'] for a in d['rows'] if a['domain']==k and len(a['windows'])==16]
            if seq:by[k]=[st.mean(y[0]-y[-1] for y in seq),st.mean(seq[0]),st.mean(seq[-1])]
        rows.append(dict(seed=seed,first=fail,recovered=bool(spans and min(w[spans[0]+1:],default=8)<8),
            nonfinite=d['nonfinite'],exposure=fail or d['tokens'],bpc=d['mean'],bad=sum(x>=8 for x in w),domains=by,
            seconds=d['seconds'],sleep_s=d['sleep_seconds'],tokens=d['tokens']))
    return dict(rows=rows,events=sum(x['first'] is not None for x in rows),mean=avg(rows,'exposure bpc bad seconds sleep_s'),
        adaptation={k:st.mean(x['domains'][k][0] for x in rows if k in x['domains']) for k in 'ABC' if any(k in x['domains'] for x in rows)})
def static():
    seeds=[];data=[];calls=Counter()
    meters={}
    for f in P.glob('static_calls_*.tsv'):
        first=int(f.stem.split('_')[-1])
        aux=[list(map(int,x.split())) for x in f.read_text().splitlines()]
        assert len(aux)%300==0
        for i in range(0,len(aux),300):meters[first+i//300]=aux[i:i+300]
    for seed in S:
        d=get(f'static_{seed}')['1']
        assert len(d['rows'])==len(d['joules'])==300
        for (kind,k,hit,*_), (act,parse,big) in zip(d['rows'],meters[seed]):
            assert k==act and parse==int(kind=='memory')
            calls.update(dict(write=parse,parser=parse,answer=big,fast=0,tool=int(k==2)))
            data.append((kind,hit))
        seeds.append(dict(seed=seed,hits=sum(x[2] for x in d['rows']),joules=st.mean(d['joules']),elapsed=d['elapsed'],samples=len(d['samples'])))
    return dict(n=len(data),hits=sum(x[1] for x in data),joules=st.mean(x['joules'] for x in seeds),calls=calls,
        large=calls['write']+calls['parser']+calls['answer'],seeds=seeds,
        category={k:sum(x[1] for x in data if x[0]==k) for k in ['calc','copy','reason','memory']})
def receipt(arm):
    measurements=[list(map(int,x.split())) for x in (P/'calls.tsv').read_text().splitlines()]
    assert len(measurements)==3000
    data=[];c=Counter();seeds=[]
    for s in S:
        r=get(f'route_{s}')[str(arm)]
        samples=r['samples'];assert samples[0][0]<=0 and samples[-1][0]>=r['elapsed']
        assert len(r['rows'])==len(r['joules'])==300
        start=((s-7)*2+arm)*300
        part=measurements[start:start+300]
        for (kind,k,hit,_,end),(a,action,parse,big,fast,tool),j in zip(r['rows'],part,r['joules']):
            assert a==arm and action==k and j>=0
            c.update(dict(write=int(kind=='memory'),parser=parse,answer=big,fast=fast,tool=tool))
            data.append((kind,hit,j))
        seeds.append(dict(seed=s,hits=sum(x[2] for x in r['rows']),joules=st.mean(r['joules']),
            samples=len(samples),elapsed=r['elapsed'],max_gap=max(b[0]-a[0] for a,b in zip(samples,samples[1:])),
            first60=sum(x[2] for x in r['rows'][:60]),last60=sum(x[2] for x in r['rows'][-60:])))
    return dict(n=len(data),hits=sum(x[1] for x in data),joules=st.mean(x[2] for x in data),calls=c,
        large=c['write']+c['parser']+c['answer'],seeds=seeds,
        category={k:sum(x[1] for x in data if x[0]==k) for k in ['calc','copy','reason','memory']})
if __name__=='__main__':
    from arena_server import chip
    collisions=get('collision')['rows']
    d=dict(seeds=list(S),neural=[neural(i) for i in [0,1]],
        memory={k:language(k) for k in ['qwen_0.6B','qwen_14B','gateaudit_14B']},
        collision={n:count([x for x in collisions if x['n']==n],'hit') for n in [0,1,4,10,20]},
        marathon={b:[life(b,i) for i in [0,1]] for b in [8,12,16]},
        receipt=dict(strong=receipt(0),adaptive=receipt(1),fixed=static()),chip_nJ=chip(),
        raw_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(P.iterdir()) if p.is_file()})
    Path('results/results_round11.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')

