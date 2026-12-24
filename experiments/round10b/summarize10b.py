"""Post-run aggregation. Execute inside experiments/round10b."""
from pathlib import Path
import json, hashlib, statistics as st, itertools, math
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def stats(a):
    assert len(a)==5 and all(map(math.isfinite,a))
    return dict(values=a,mean=st.mean(a),sd=st.stdev(a),median=st.median(a))
def paired(a,b):
    v=[x-y for x,y in zip(a,b)]
    return dict(stats(v),two_sided_signflip=sum(abs(sum(s*y for s,y in zip(sign,v)))+1e-11>=abs(sum(v)) for sign in itertools.product([-1,1],repeat=5))/32)
seeds=list(range(7,12))
root=Path('../..')
for n in ['ptb','recall','stream']:assert Path(n+'.log').read_text().strip().endswith('DONE')
for name in ('locked.sha256','original_r10.sha256'):
    for line in Path(name).read_text().splitlines():
        digest,f=line.split()
        assert sha(f if name=='locked.sha256' else root/f)==digest.lower()
for f in ('solver_round9.py','round9_why_locked.py'):assert sha(f)==sha(root/f)
prior=read(root/'results/results_round9_why_locked.json')
r9=prior['R9_01_unhinted_long_recall_and_key_gradients']['R9_01C_overloaded_shared64_long_horizon_5seed']
p9=prior['R9_04_heldout_test_and_mechanistic_probes']['R9_04A_equal_val_tuned_heldout_ptb_test_5seed']
arms=['mk','graft','clean0','clean1','front0','front1','stream00','stream01','stream10','stream11']
def file(a,s):return a+('' if a in ['graft','mk'] else '_')+str(s)+'.json'
raw={a:[read(file(a,s)) for s in seeds] for a in arms}
for a,v in raw.items():assert [x['seed'] for x in v]==seeds
d=dict(seeds=seeds,gate0=read('gate0.json'),arm_files={file(a,s):sha(file(a,s)) for a in arms for s in seeds},
       hashes={f:sha(f) for f in ('judge10b.py','PLAN.md','graft10b.py','engine10b.py','solver_round9.py','round9_why_locked.py','summarize10b.py')},raw=raw)
assert max(d['gate0']['errors'])<1e-7
d['historical']={k:stats([x['curve']['L836']['acc'] for x in r9[k]['per_seed']]) for k in ('SongRyeon_Mk','Full_BPTT_Oracle')}
for k in ('ptb_3ep__local','ptb_3ep__bptt_matched_clip'):d['historical'][k]=stats([x['epoch_history'][2]['test_bpc'] for x in p9[k]['per_seed']])
for a in arms[:2]:
    v=raw[a]
    for x in v:
        assert x['n']==384 and len(x['hits'])==384 and sum(x['hits'])==x['correct']
        assert len(x['loss'])==900 and x['ledger']['total_state_scalars_per_sample']==39386 and x['code']==sha('graft10b.py')
    d[a]=dict(acc=stats([x['correct']/384 for x in v]),hits=sum(x['correct'] for x in v),overwrite=[sum(x['overwrite'][i] for x in v) for i in range(2)])
d['recall_delta']=paired(d['graft']['acc']['values'],d['mk']['acc']['values'])
for a in arms[2:6]:
    v=raw[a]
    assert all(x['params']==1907464 and x['code']==sha('engine10b.py') and max(x['engine'].values())<1e-6 for x in v)
    assert all(len(x['epochs'])==5 and all(len(y['train'])==545 for y in x['epochs']) for x in v)
    z={}
    for key in ['val','test']+(['noisy_test'] if a.startswith('front') else []):
        ep=[stats([x['epochs'][i][key] for x in v]) for i in range(5)]
        spikes=[[x['seed'],i+1] for x in v for i in range(1,5) if x['epochs'][i][key]-x['epochs'][i-1][key]>.25]
        z[key]=dict(epochs=ep,spikes=spikes)
    d[a]=z
for a in ['clean','front']:
    d[a+'_delta']={k:paired(d[a+'1'][k]['epochs'][-1]['values'],d[a+'0'][k]['epochs'][-1]['values']) for k in d[a+'0']}
for a in arms[6:]:
    v=raw[a]
    assert all(len(x['phases'])==3 and all(len(y['pre'])==160 for y in x['phases']) for x in v)
    z={}
    for i in range(3):
        z['pre'+str(i)]=stats([st.mean(x['phases'][i]['pre']) for x in v])
        for k in ['A','B']:z[k+str(i)]=stats([x['phases'][i][k] for x in v])
    for k,i in [('A',1),('B',2)]:z['forget'+k]=paired(z[k+str(i)]['values'],z[k+str(i-1)]['values'])
    if a[-1]=='1':
        for i in range(3):
            key='pre'+str(i)
            z['gain'+str(i)]=paired(d[a[:-1]+'0'][key]['values'],z[key]['values'])
        assert max(map(abs,z['gain0']['values']))<1e-5
    d[a]=z
d['method']='R9 raw solver. No event parser or hash LM. Test scores in BPC. Statistics paired by seed. Streams use 64-token update chunks.'
(root/'results/results_round10b_graft.json').write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
print(d['recall_delta'])
for a in arms[2:6]:print(a,d[a]['test']['epochs'][-1],d[a]['test']['spikes'])
for a in arms[6:]:print(a,[round(x['mean'],4) for k,x in d[a].items() if k.startswith(('pre','forget','gain'))])
