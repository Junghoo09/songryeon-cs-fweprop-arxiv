"""R10 referee. Run from clone root, python -B -u round10_three_walls_locked.py."""
import ast, hashlib, json, time, sys, math, os
from pathlib import Path
import torch as t
import numpy as np
import round9_why_locked as old
from round9_why_locked import forbid_autograd
seeds=[7,8,9,10,11]
arms=[(16,True,True),(32,True,True),(64,True,True),(64,False,True),(64,True,False)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def integrity():
    assert __debug__ and sha(__file__)==Path('round10_three_walls_locked.sha256').read_text().split()[0].lower()
    for line in Path('original_r10.sha256').read_text(encoding='utf-8-sig').splitlines():
        h,p=line.split()
        assert sha(p)==h.lower(),p
    assert sha('LITERATURE_SCOUT_R10.md')=='14ee8de4d94bea94b5d71e0f64bdf1db03fa6e8fd85085a4c780711c01b62f99'
    assert t.cuda.device_count()==1 and '5080' in t.cuda.get_device_name()
    for p,h in prior['meta']['data_sha256'].items():
        if 'full' not in p:assert sha('data_arxiv/'+p)==h
def guard():
    tree=ast.parse(Path('solver_round10.py').read_text(encoding='utf8'))
    for n in tree.body:
        assert isinstance(n,ast.FunctionDef) or (isinstance(n,ast.Import) and all(x.name=='torch' for x in n.names))
        if isinstance(n,ast.FunctionDef):
            assert not n.decorator_list and not n.args.defaults and not any(n.args.kw_defaults)
    for n in ast.walk(tree):
        assert not isinstance(n,(ast.Global,ast.Nonlocal,ast.ClassDef,ast.ImportFrom,ast.Lambda,ast.Yield))
        if isinstance(n,ast.Attribute):
            assert not n.attr.startswith('_') and n.attr not in 'autograd backward grad cuda save load append extend enable_grad requires_grad_ register_hook'.split()
            if isinstance(n.ctx,ast.Store):raise AssertionError('attribute mutation')
        if isinstance(n,ast.Name):assert n.id not in 'exec eval globals locals setattr getattr open vars compile __import__'.split()
    assert sum(isinstance(x,ast.Import) for x in ast.walk(tree))==1
def stamp(s):
    assert type(s)==dict and s and not t.is_grad_enabled()
    for x in s.values():
        assert type(x)==t.Tensor and x.is_cuda and x.grad is None and not x.requires_grad and x.is_contiguous()
        assert x.untyped_storage().nbytes()==x.numel()*x.element_size()
    assert len(set(x.data_ptr() for x in s.values()))==len(s)
    return {k:(v.data_ptr(),tuple(v.shape),str(v.dtype)) for k,v in s.items()}
def init(b,d,noise):
    s=P.init_stream_state(b,d,noise)
    return s,stamp(s)
def check(s,sig):
    assert stamp(s)==sig
    assert all(t.isfinite(v).all().item() for v in s.values())
    for k,v in vars(P).items():
        if not k.startswith('_'):assert v is t or (callable(v) and not vars(v))
def gate0():
    t.manual_seed(19)
    rand=lambda *shape:t.randn(*shape,device='cuda',dtype=t.float64)
    K=t.nn.functional.normalize(rand(7,2,4),dim=-1)
    V=rand(7,2,3)
    I=t.tensor([[0,1],[0,1],[1,1],[1,0],[1,0],[0,0],[0,1]],device='cuda')
    q=K[1]
    y=t.tensor([2,1],device='cuda')
    z=rand(2);W=rand(3,3)
    def reference():
        m=rand0.clone()
        for k,v,i in zip(K,V,I):
            err=v-(m@k.unsqueeze(-1)).squeeze(-1)
            m+=z[i].sigmoid()[:,None,None]*err[:,:,None]*k[:,None,:]
        return t.nn.functional.cross_entropy((m@q.unsqueeze(-1)).squeeze(-1)@W,y)
    rand0=t.zeros(2,3,4,dtype=t.float64,device='cuda')
    def fd(x,f,g):
        out=t.empty_like(x)
        for j in range(x.numel()):
            r=x.view(-1);a=r[j].clone()
            r[j]=a+1.e-5;hi=f()
            r[j]=a-1.e-5;lo=f()
            r[j]=a;out.view(-1)[j]=(hi-lo)/2.e-5
        e=(out-g).abs().max().item()
        assert e<2.e-8 and out.norm()>1.e-7,(e,out,g)
        return e
    m=rand0.clone();E=rand0[:,None].repeat(1,2,1,1)
    for k,v,i in zip(K,V,I):P.delta(m,E,k,v,i,z,True)
    r,G=P.read(m,E,q)
    dz,dw=P.credit(r,G,W,y,t.ones_like(W))
    a=rand(2,3,3)
    res=dict(encoder=fd(z,reference,dz),readout=fd(W,reference,dw))
    for reg in [0.,.004]:
        def objective():return t.nn.functional.cross_entropy(a.sum(1),y,reduction='sum')+.5*reg*a.square().sum()
        res[str(reg)]=fd(a,objective,P.local(a,y,t.ones(3,device='cuda',dtype=a.dtype),reg))
    return res
def event(s,cols,trace,noise):
    tag,key,val=cols
    P.delta(s['M'],s['E'],s['K'][key],s['V'][val],tag,s['z'],trace)
    if noise:
        for x in (s['M'],s['E']):
            # 3 token clocks per event, residual pedestal after 98% cancellation
            x.mul_(.9999**3).add_(.00002*3)
            x.add_(t.randn_like(x)*(.02*math.sqrt(3))*x.square().mean((-2,-1),keepdim=True).sqrt())
def query(s,key,y,train,trace):
    r,G=P.read(s['M'],s['E'],s['K'][key])
    logits=r@s['W']
    if train:
        dz,dw=P.credit(r,G,s['W'],y,s['fb'])
        s['W'].add_(dw,alpha=-1.)
        if trace:s['z'].add_(dz,alpha=-1.)
    return logits
def lm(s,x,y,reg,train,noise):
    ix=P.context(s['hist'],x)
    a=s['table'][ix]
    if noise:a=a+.02*t.randn_like(a)*a.square().mean(-1,keepdim=True).sqrt()+.00002
    logits=a.sum(1)
    loss=t.nn.functional.cross_entropy(logits,y,reduction='none')/math.log(2)
    if train:
        g=P.local(a,y,s['fb'],reg)
        P.update(s['table'],ix,g)
    return loss
def audit(d,trace,noise):
    rows=[]
    for L in [64,256,836,2048]:
        s,sig=init(1,d,noise)
        x=t.zeros(1,dtype=t.long,device='cuda')
        def one():
            if d:
                event(s,(x,x,x),trace,noise)
                query(s,x,x,True,trace)
            else:lm(s,x[:,None],x,.004,True,noise)
        for _ in range(12):one()
        t.cuda.synchronize()
        base=t.cuda.memory_allocated()
        t.cuda.reset_peak_memory_stats()
        for j in range(L):
            one()
            assert stamp(s)==sig
        t.cuda.synchronize()
        peak=t.cuda.max_memory_allocated()-base
        assert t.cuda.memory_allocated()==base
        check(s,sig)
        rows.append([L,sum(x.numel() for x in s.values()),sum(x.numel()*x.element_size() for x in s.values()),peak])
        details={k:v.numel() for k,v in s.items()}
        del s
    assert len(set(tuple(x[1:]) for x in rows))==1,rows
    return dict(rows=rows,ledger=details)

def batches(seed,train):
    rng=np.random.default_rng(seed if train else 7000+270+seed*131)
    for i in range(900 if train else 12):
        level=int(rng.choice((6,22,70))) if train else 270
        x,y,ow,dist,*_=old.generate_overloaded_with_distance(32,level,rng=rng,device='cpu')
        assert (x[:,-2]==510).all() and not (x[:,:-2]==510).any()
        a=x[:,:-2].reshape(32,-1,3).numpy().copy()
        a-=np.array([508,0,64])
        assert np.isin(a[:,:,0],[0,1]).all()
        yield a,x[:,-1].numpy(),y.cuda(),ow,dist
def recall(seed):
    states=[]
    for d,tr,n in arms:
        t.manual_seed(seed)
        s,sig=init(32,d,n)
        assert s['M'].numel()==32*d*16 and s['z'][0]==s['z'][1]
        states.append((s,sig,tr,n))
    def run(a,q,y,training):
        ev=t.tensor(a.transpose(1,2,0).copy(),device='cuda')
        q=t.tensor(q,device='cuda')
        out=[]
        for s,sig,tr,n in states:
            s['M'].zero_();s['E'].zero_()
            for step in ev.unbind():event(s,step.unbind(),tr,n)
            out.append(query(s,q,y,training,tr).argmax(1))
            assert stamp(s)==sig
        return t.stack(out)
    for a,q,y,_,_ in batches(seed,True):run(a,q,y,True)
    for s,sig,*_ in states:check(s,sig)
    hits=[[],[]];raw=0;strict=0;ows=[];ds=[]
    rng=np.random.default_rng(seed+3300)
    for a,q,y,ow,dist in batches(seed,False):
        assert a.shape==(32,278,3)
        ows.extend(ow);ds.extend(dist)
        mask=(a[:,:,0]==1)&(a[:,:,1]==q[:,None])
        raw+=int(mask.any(1).sum())
        for mode in [0,1]:
            if mode:
                b,i=np.where(mask)
                a[b,i,1]=(q[b]+rng.integers(1,64,len(b)))%64
                for row,k,target in zip(a,q,y.tolist()):
                    loc=np.where((row[:,0]==0)&(row[:,1]==k))[0][-1]
                    assert row[loc,2]==target
                    strict+=int((row[loc+1:,1]==k).any())
            hits[mode].append((run(a,q,y,False)==y).cpu().numpy())
    assert strict==0 and len(ds)==384
    result=[]
    for i,(s,_,tr,n) in enumerate(states):
        r=dict(arm=arms[i],gate=s['z'].sigmoid().tolist())
        for key,arr in zip(('original','strict'),hits):
            h=np.concatenate(arr,1)[i]
            r[key]=dict(correct=int(h.sum()),n=len(h),overwrite=[int(h[ows].sum()),sum(map(int,ows))],
                         far=[int(h[np.array(ds)>640].sum()),int((np.array(ds)>640).sum())],bits=np.packbits(h).tobytes().hex())
        result.append(r)
    return dict(seed=seed,noise_key_repeat=raw,intermediate_queries=0,strict_repeat=strict,n=len(ds),results=result)
def corpus(key):
    return np.load('data_arxiv/'+key+'.npy',mmap_mode='r')
def chunks(key,order=None):
    a=corpus(key)
    n=(len(a)-1)//64
    if order is None:order=np.arange(n)
    for start in range(0,n,32):
        x,y=old.get_lm_batch(a,order[start:start+32],64,'cuda')
        yield x,y.flatten()
def evaluate(s,key):
    # independent evaluation history, restored on return
    hist=s['hist'].clone()
    total=t.zeros((),device='cuda',dtype=t.float64);cnt=0
    for x,y in chunks(key):
        s['hist'].zero_()
        total+=lm(s,x,y,0.,False,True).double().sum()
        cnt+=y.numel()
    s['hist'].copy_(hist)
    return float(total/cnt)
def ptb(seed,reg):
    t.manual_seed(seed)
    s,sig=init(32,0,True)
    n=(len(corpus('ptb_train'))-1)//64
    ep=[]
    for e in range(1,6):
        order=np.random.default_rng(seed*100+e).permutation(n)
        losses=[]
        for x,y in chunks('ptb_train',order):
            s['hist'].zero_()
            losses.append(lm(s,x,y,reg,True,True).mean())
            assert stamp(s)==sig
        check(s,sig)
        a=t.stack(losses).cpu().numpy()
        assert np.isfinite(a).all()
        ep.append(dict(test=evaluate(s,'ptb_test'),val=evaluate(s,'ptb_val'),train_mean=float(a.mean()),max_batch=float(a.max()),late_spikes=int((a[272:]>np.median(a[:272])+.5).sum()),batches=len(a)))
    return dict(seed=seed,reg=reg,epochs=ep)
def stream(seed,reg,on):
    t.manual_seed(seed)
    s,sig=init(1,0,True)
    result=[]
    for stage,key in enumerate(['lm_train','ptb_train','lm_train']):
        start=10001 if stage==2 else 0
        data=corpus(key)[start:start+10001]
        loss=t.zeros((),device='cuda',dtype=t.float64)
        windows=[]
        for j in range(10000):
            x=t.full((1,1),int(data[j]),device='cuda',dtype=t.long)
            y=t.full((1,),int(data[j+1]),device='cuda',dtype=t.long)
            loss+=lm(s,x,y,reg,on or stage==0,True).sum()
            assert stamp(s)==sig
            if j%1000==999:
                windows.append(float(loss/1000))
                loss.zero_()
        check(s,sig)
        result.append(dict(A=evaluate(s,'lm_val'),B=evaluate(s,'ptb_val'),prequential=windows))
    return dict(seed=seed,reg=reg,on=on,phases=result,forget_A=result[1]['A']-result[0]['A'],forget_B=result[2]['B']-result[1]['B'])
def save():
    integrity()
    assert sha('solver_round10.py')==out['player']
    temp=Path('progress10.tmp')
    temp.write_text(json.dumps(out,indent=1,allow_nan=False))
    temp.replace('progress10.json')
    print(round(time.time()-start,2),{k:len(out[k]) for k in ['recall','ptb','stream']},flush=True)
if __name__=='__main__':
    start=time.time()
    prior=json.loads(Path('results/results_round9_why_locked.json').read_text(encoding='utf8'))
    integrity();guard()
    with forbid_autograd(),t.inference_mode():
        import solver_round10 as P
        out=dict(player=sha('solver_round10.py'),referee=sha(__file__),seeds=seeds,gpu=t.cuda.get_device_name(),torch=t.__version__,gate0=gate0(),audit={},recall=[],ptb=[],stream=[])
        print(out['gate0'],flush=True)
        for a in arms+[(0,True,True)]:
            out['audit'][str(a)]=audit(*a)
        save()
        for seed in seeds:
            t.manual_seed(seed)
            out['recall'].append(recall(seed));save()
            for reg in [0.,.004]:
                out['ptb'].append(ptb(seed,reg));save()
            for reg,on in [(0.,False),(0.,True),(.004,False),(.004,True)]:
                out['stream'].append(stream(seed,reg,on));save()
        assert sum(r['n'] for r in out['recall'])==1920 and not any(r['strict_repeat'] for r in out['recall'])
        out['seconds']=time.time()-start
        save()
        print('GPU_DONE')
