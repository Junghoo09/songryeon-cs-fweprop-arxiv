import json,hashlib,math
from pathlib import Path
def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
report=Path('ROUND10_REPORT_KO.md').read_text(encoding='utf8')
p='results/results_round10_three_walls.json'
d=json.loads(Path(p).read_text())
for f,expected in d['inputs'].items():assert h(f)==expected
for line in Path('original_r10.sha256').read_text().splitlines():
    x,f=line.split()
    assert h(f)==x.lower()
assert d['player']==h('solver_round10.py') and d['referee']==h('round10_three_walls_locked.py')
assert d['player'] in report and d['referee'] in report
assert len(d['system'])==360 and len(d['spice'])==8 and len(d['stream'])==20
for x in d['stream']:
    assert len(x['phases'])==3 and all(len(o['prequential'])==10 for o in x['phases'])
assert len(d['ptb'])==10 and all(len(x['epochs'])==5 for x in d['ptb'])
assert len(d['audit'])==6 and all([v[0] for v in x['rows']]==[64,256,836,2048] and len(set(tuple(v[1:]) for v in x['rows']))==1 for x in d['audit'].values())
assert max(d['gate0'].values())<2e-8
assert all(x['strict_repeat']==x['intermediate_queries']==0 for x in d['recall'])
assert sum(x['n'] for x in d['recall'])==1920
assert all(x['original']['correct']==sum(y['results'][i]['original']['correct'] for y in d['recall']) for i,x in enumerate(d['r10_recall']))
files=[p,'ROUND10_REPORT_KO.md','round10_three_walls_locked.py','round10_three_walls_locked.sha256','solver_round10.py','input_audit10.py','input_audit10.json','verify10.py','report10.py','spice10.json','train10.log',*d['inputs']]
Path('files_r10.sha256').write_text(''.join(h(f)+'  '+f+'\n' for f in files))
print('OK',len(files),h(p))
