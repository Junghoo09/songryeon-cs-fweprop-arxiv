import json, hashlib, math, statistics as st, itertools
from pathlib import Path
from power10 import run
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=read('results/results_round9_why_locked.json')
r=list(old['R9_01_unhinted_long_recall_and_key_gradients'].values())[2]
lm=list(old['R9_04_heldout_test_and_mechanistic_probes'].values())[0]
d=read('progress10.json')
assert d['seconds']>0
assert d['referee']==h('round10_three_walls_locked.py')==Path('round10_three_walls_locked.sha256').read_text().split()[0].lower()
assert d['player']==h('solver_round10.py')
for line in Path('original_r10.sha256').read_text().splitlines():
    hh,p=line.split()
    assert hh.lower()==h(p)
S=d['seeds']
assert S==[7,8,9,10,11]
assert [a['seed'] for a in d['recall']]==S
def summary(vals):
    assert len(vals)==5 and all(map(math.isfinite,vals))
    return dict(values=vals,mean=st.mean(vals),sd=st.stdev(vals))
def paired(a,b):
    diff=[x-y for x,y in zip(a,b)]
    n=sum(abs(sum(x*y for x,y in zip(diff,sign)))>=abs(sum(diff))-1e-10 for sign in itertools.product([-1,1],repeat=5))
    return dict(summary(diff),two_sided_signflip=n/32)
def recall(key,i):
    raw=[x['results'][i][key] for x in d['recall']]
    for x in raw:assert int(x['bits'],16).bit_count()==x['correct'] and x['n']==384
    s=summary([x['correct']/384 for x in raw])
    for field in ['overwrite','far']:
        s[field]=list(map(sum,zip(*(x[field] for x in raw))))
    s.update(correct=sum(x['correct'] for x in raw),n=1920)
    return s
baselines={k:summary([x['curve']['L836']['acc'] for x in sorted(v['per_seed'],key=lambda b:b['seed'])]) for k,v in r.items()}
d['r9_recall']=baselines
arms=[]
for i in range(5):
    z=dict(arm=d['recall'][0]['results'][i]['arm'],original=recall('original',i),strict=recall('strict',i))
    z['vs_r9']=paired(z['original']['values'],baselines['SongRyeon_Mk']['values'])
    z['vs_fixed']=paired(z['original']['values'],recall('original',3)['values'])
    arms.append(z)
d['r10_recall']=arms
d['r9_ptb']={k:[summary([x['epoch_history'][e]['test_bpc'] for x in lm[k]['per_seed']]) for e in range(3)] for k in ['ptb_3ep__local','ptb_3ep__bptt_matched_clip']}
for reg in (0,.004):
    pp=[x for x in d['ptb'] if x['reg']==reg]
    assert [x['seed'] for x in pp]==S
    ep=[summary([x['epochs'][e]['test'] for x in pp]) for e in range(5)]
    d[f'ptb_{reg}']=dict(epochs=ep,late_spikes=sum(e['late_spikes'] for x in pp for e in x['epochs']),n_late=sum(e['batches']-272 for x in pp for e in x['epochs']),worse_by_gt_0_25=[sum(v-u>.25 for u,v in zip(ep[e-1]['values'],ep[e]['values'])) for e in range(1,5)],vs_r9_at3=paired(ep[2]['values'],d['r9_ptb']['ptb_3ep__local'][2]['values']))
    for on in (False,True):
        ss=[x for x in d['stream'] if x['reg']==reg and x['on']==on]
        assert [x['seed'] for x in ss]==S
        agg={k:summary([x[k] for x in ss]) for k in ['forget_A','forget_B']}
        for i in range(3):
            p=[x['phases'][i] for x in ss]
            agg['pre'+str(i)]=summary([st.mean(x['prequential']) for x in p])
            agg['A'+str(i)]=summary([x['A'] for x in p])
            agg['B'+str(i)]=summary([x['B'] for x in p])
            if on:
                f=d[f'stream_{reg}_False']['pre'+str(i)]
                agg['gain'+str(i)]=paired(f['values'],agg['pre'+str(i)]['values'])
        d[f'stream_{reg}_{on}']=agg
d['input_audit']=read('input_audit10.json')
assert d['input_audit']['totals']['noise_key']==sum(x['noise_key_repeat'] for x in d['recall'])
d['spice']=read('spice10.json')
d['system']=run()
d['inputs']={str(p):h(p) for p in ['LITERATURE_SCOUT_R10.md','power10.py','ENERGY_R10.md','run_spice10.py','paper/spice/hybrid_trace_cds_r10.cir','aggregate10.py','original_r10.sha256','scout_api.jsonl','metadata2.json','adc.xlsx','progress10.json']}
d['scope']='GPU experiments under locked referee. Aggregate, sign-flip statistics and circuit sweeps separate.'
Path('results/results_round10_three_walls.json').write_text(json.dumps(d,indent=1,allow_nan=False))
