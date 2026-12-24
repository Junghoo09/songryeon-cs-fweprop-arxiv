"""Loopback-only, one anonymous arena. No chat logging, no disk sessions."""
import os,json,threading,time,subprocess,math,sys
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse
import torch as t
import frozen11 as F,memory11 as C,router11 as R
from round9_why_locked import forbid_autograd
from thermal11 import start,wait_safe

from contextlib import contextmanager
from unittest.mock import patch
attempts=0
@contextmanager
def measured_guard():
    def reject(*args,**kwargs):
        global attempts
        attempts+=1
        raise RuntimeError('blocked backward call')
    with forbid_autograd(),patch.object(t.Tensor,'backward',reject),patch.object(t.autograd,'backward',reject),patch.object(t.autograd,'grad',reject):
        yield
def protected_size(s):
    # Application state only. Check fields, not static names or model vocabulary.
    assert set(vars(s))=={'big','fast','core','policy','total','turns','resets','receipt'}
    assert all(type(x)==int for x in (s.turns,s.resets,s.total))
    for model in (s.big,s.fast):
        assert set(vars(model))=={'size','kv','tok','model','end'}
    raw=sum(len(v) for group in (s.core,s.policy) for v in group.values() if isinstance(v,(str,bytes)))
    assert raw==0
    return raw
def chip():
    costs=json.loads(Path('results/results_round10_three_walls.json').read_text())['system']
    # R10 base at a=.9999, 100 uV pedestal. Keep common overhead, scale cell costs.
    return {str(x['sharing']):round((x['common_pJ']+(x['mixed_pJ']-x['common_pJ'])*C.N*C.L*C.D*3/3072)/1000,2)
        for x in costs if x['a']==.9999 and x['ped_uV']==100 and x['sharing'] in (16,64) and x['sram']==x['adc_dac']=='base'}
def size(state):return sum(x.untyped_storage().nbytes() for x in state.values())
def watts():
    return float(subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=power.draw','--format=csv,noheader,nounits'],timeout=4))
class Duel:
    def __init__(self):
        self.big=F.Frozen('32B-AWQ')
        self.fast=F.Frozen('0.6B')
        C.codes()
        self.full()
        self.receipt=json.load(open('results/results_round11.json'))['receipt'] if Path('results/results_round11.json').exists() else {}
    def full(self):
        self.core=C.init();self.policy=R.init();self.policy['pending']=t.zeros(2)
        self.total=size(self.core)+size(self.policy)
        self.turns=0;self.resets=0;self.big.clear();self.fast.clear()
    def status(self):
        C.reset(self.core);C.reset(self.policy)
        total=size(self.core)+size(self.policy)
        assert total==self.total and not t.is_grad_enabled()
        assert all(v.grad is None and not v.requires_grad for m in (self.big,self.fast) for v in m.model.parameters())
        S=self.core['S'].view(C.N,C.L,C.D)
        return dict(bytes=total,text=protected_size(self),grad=attempts,heat=S.square().mean(-1).sqrt().tolist(),
             gate=self.core['z'].sigmoid().tolist(),leftKV=0 if self.big.empty() else self.big.kv.get_seq_length(),
             turns=self.turns,resets=self.resets,chip=chip(),receipt=self.receipt,
             counts=self.policy['n'].sum(0).int().tolist(),power=watts())
    def request(self,obj):
        op=obj.get('op')
        if op=='full':self.full()
        if op=='reset':
            self.big.clear();self.fast.clear();C.reset(self.core);self.resets+=1
            assert self.big.empty() and self.fast.empty()
        if op=='vote':
            hit=int(obj.get('hit')==1)
            if self.policy['pending'][0]:R.feedback(self.policy,hit)
            if self.policy['pending'][1]:C.feedback(self.core,hit)
            self.policy['pending'].zero_()
        if op!='ask':return self.status()
        text=obj.get('q','').strip()
        if not text or len(text)>320 or '<|' in text:raise ValueError('input')
        wait_safe()
        route=R.choose(self.policy,text,self.turns)
        left=self.big.answer(text,keep=True,limit=42)
        action=self.big.parse(text)
        kind,slot,v=action
        note=C.step(self.core,action,True)
        value=C.read(self.core,slot) if kind=='ASK' else ''
        used='기억 판독'
        if note=='capacity':right='이 값은 보관 범위를 넘어. 한글·영문·숫자 24자 이내로 줄여 줘.'
        elif note=='written':
            right='해당 기억을 지웠어.' if kind=='DELETE' else '기억에 반영했어. '+(C.read(self.core,slot) or '판독 불가')
            used='기억 갱신'
        elif value:right=value
        else:
            if route==2 and R.arithmetic(text) is None:route=1
            self.policy['last'].zero_()[R.context(text),route]=1
            used=['빠른 응답','정밀 추론','계산 검증'][route]
            right=R.perform(route,text,self.big,self.fast,None)
        if used in ['기억 판독','기억 갱신']:self.policy['last'].zero_()
        self.policy['pending'][0]=self.policy['last'].sum()
        self.policy['pending'][1]=float(note!='capacity')
        suffix=C.read(self.core,'rule')
        if suffix and slot!='rule' and suffix not in right and len(suffix)<=12:right+=' '+suffix
        self.turns+=1
        return dict(self.status(),left=left,right=right,action=note,used=used)
lock=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def ok(self):
        host=self.headers.get('Host','')
        return host in ['127.0.0.1:7865','localhost:7865'] and self.headers.get('Origin','http://'+host)=='http://'+host
    def send(self,body,typ='application/json',status=200):
        self.send_response(status)
        self.send_header('Content-Type',typ+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers();self.wfile.write(body)
    def do_GET(self):
        if not self.ok() or self.path!='/':return self.send(b'{}',status=404)
        self.send(Path('arena.html').read_bytes(),'text/html')
    def do_POST(self):
        if not self.ok() or self.path!='/api' or self.headers.get_content_type()!='application/json':return self.send(b'{}',status=403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<4096:raise ValueError('length')
            obj=json.loads(self.rfile.read(n))
            with lock,measured_guard():out=arena.request(obj)
            self.send(json.dumps(out,ensure_ascii=False,allow_nan=False).encode())
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as e:
            print('request error',type(e).__name__,flush=True)
            self.send(b'{}',status=400)
if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='2' and t.cuda.device_count()==1
    t.set_num_threads(2);start()
    with measured_guard():arena=Duel()
    http=ThreadingHTTPServer(('127.0.0.1',7865),Handler)
    print('ARENA_READY',t.cuda.get_device_properties(0).uuid,flush=True)
    http.serve_forever()

