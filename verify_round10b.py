"""Verify the published manifest or create an isolated, fresh public replay directory.
No network work unless --data is passed. Does not modify locked experiment sources.
"""
from pathlib import Path
import sys, shutil, hashlib, json
root=Path(__file__).resolve().parent
def check(manifest):
    for line in manifest.read_text(encoding='utf8').splitlines():
        expected,name=line.split(maxsplit=1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected.lower(),name
if __name__=='__main__':
    assert __debug__
    check(root/'original_r10.sha256')
    check(root/'round10b_release.sha256')
    print('Published files and R9 source match.')
    if '--data' in sys.argv:
        import urllib.request,numpy as np
        prior=json.loads((root/'results/results_round9_why_locked.json').read_text())['meta']['data_sha256']
        ptb=json.loads((root/'data_arxiv/ptb_manifest.json').read_text())
        def fetch(url):
            with urllib.request.urlopen(url,timeout=60) as f:return f.read()
        def stage(k,b):
            import io
            buf=io.BytesIO()
            np.save(buf,np.frombuffer(b,dtype=np.uint8))
            p=root/'data_arxiv'/k
            assert hashlib.sha256(buf.getvalue()).hexdigest()==prior[k],k
            if p.exists():assert p.read_bytes()==buf.getvalue(),k
            else:p.write_bytes(buf.getvalue())
        for k in ['ptb_train.npy','ptb_val.npy','ptb_test.npy']:
            cfg=ptb[k]
            stage(k,fetch(cfg['source_url']).replace(b'\\r\\n',b'\\n')[:cfg['staged_bytes']])
        ts=fetch('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt')
        split=int(len(ts)*.9)
        stage('lm_train.npy',ts[:split])
        stage('lm_val.npy',ts[split:])
    if '--prepare' in sys.argv:
        src=root/'experiments/round10b'
        dst=root/'experiments/replay10b'
        dst.mkdir(exist_ok=False)
        for f in ['judge10b.py','locked.sha256','PLAN.md','engine10b.py','graft10b.py','original_r10.sha256','solver_round9.py','round9_why_locked.py']:
            shutil.copyfile(src/f,dst/f)
        # Only local ADC spreadsheet and arXiv abstract cache are absent in public distribution.
        lines=(src/'files_r10.sha256').read_text().splitlines()
        excluded={'adc.xlsx','metadata2.json'}
        selected=[line for line in lines if line.split()[1] not in excluded]
        assert len(lines)-len(selected)==2
        (dst/'files_r10.sha256').write_text('\n'.join(selected)+'\n')
        print('Fresh replay in experiments/replay10b. Two non-runtime external sources excluded from replay checks.')
