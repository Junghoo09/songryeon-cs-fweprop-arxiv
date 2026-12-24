"""Run ngspice 38 from clone root. No changes to reference deck."""
import subprocess, re, json, math, hashlib
from pathlib import Path
deck=Path('paper/spice/hybrid_trace_cds_r10.cir').read_text()
exe=Path('.spice/Library/bin/ngspice_con.exe')
result=[]
out=Path('spice10')
out.mkdir(exist_ok=True)
for a in [.995,.9951,.999,.9999]:
    r=15e-9/(-math.log(a)*1e-13)-100
    for pedestal in [100,500]:
        name=out/f'{a}_{pedestal}.cir'
        name.write_text(deck.replace('29.925Meg',f'{r:.10g}').replace('ped=100u',f'ped={pedestal}u'))
        p=subprocess.run([str(exe),'-b',str(name)],capture_output=True,check=True)
        name.with_suffix('.log').write_bytes(p.stdout+p.stderr)
        d={k:float(re.search(r'^'+k+r'\s+=\s+(\S+)',p.stdout.decode(errors='replace'),re.M)[1]) for k in ['plain','corrected','inavg','ixavg']}
        d.update(a=a,pedestal_uV=pedestal,n=5000,suppression=d['plain']/d['corrected'],
                 clock_W=-1.2*d['inavg'],extra_clock_W=-1.2*d['ixavg'])
        for k,gain in [('plain',1),('corrected',.02)]:
            d[k+'_model_V']=(gain*pedestal+.5)*1e-6*(1-a**5000)/(1-a)
            d[k+'_overrail']=abs(d[k])>.5
            assert abs(d[k]/d[k+'_model_V']-1)<.025
        result.append(d)
        print(a,pedestal,d['plain'],d['corrected'],flush=True)
Path('spice10.json').write_text(json.dumps(result,indent=2))
