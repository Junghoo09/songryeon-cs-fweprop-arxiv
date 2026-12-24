import hashlib, json, math, sys, time, inspect, textwrap, types, gc
from pathlib import Path
import torch as t, numpy as np
import solver_round9 as base
import round9_why_locked as j
root=Path('../..')
data=root/'data_arxiv'
seeds=[7,8,9,10,11]
def h(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def verify():
    assert __debug__ and t.cuda.device_count()==1 and '5080' in t.cuda.get_device_name()
    for name in ['files_r10.sha256','original_r10.sha256','locked.sha256']:
        for line in Path(name).read_text().splitlines():
            sha,f=line.split()
            assert h((Path('.') if name=='locked.sha256' else root)/f)==sha.lower(),f
    for f in ['solver_round9.py','round9_why_locked.py']:assert h(f)==h(root/f)
    meta=json.loads((root/'results/results_round9_why_locked.json').read_text())['meta']
    for k,v in meta['data_sha256'].items():
        if 'full' not in k:assert h(data/k)==v
def save(name,d):
    p=Path(name+'.tmp')
    p.write_text(json.dumps(d,allow_nan=False,indent=1))
    p.replace(name+'.json')
def guard(m):
    assert not t.is_grad_enabled() and all(x.grad is None for x in m.parameters())
def clean(m):
    guard(m)
    assert all(t.isfinite(x).all() for x in m.state_dict().values())
def recall(seed,graft):
    import graft10b as G
    name=('graft' if graft else 'mk')+str(seed)
    start=time.time()
    m=base.build_recall_solver(seed=seed,key_mode='key_trace',device='cuda')
    ref={k:v.clone() for k,v in m.state_dict().items()}
    if graft:G.install(m)
    assert type(m)==base.Round9RecallSolver and m.forward_bptt.__func__ is base.Round9RecallSolver.forward_bptt
    assert m.fw_Wk.requires_grad and m.spatial.depth==2
    assert all(t.equal(x,m.state_dict()[k]) for k,x in ref.items())
    ledger=j.inspect_state_ledger(m)
    assert ledger['total_state_scalars_per_sample']==39386
    rng=np.random.default_rng(seed)
    losses=[]
    for it in range(900):
        lv=int(rng.choice((6,22,70)))
        x,y,*_=j.generate_overloaded_with_distance(32,lv,rng=rng,device='cuda')
        assert x.shape==(32,3*(lv+8)+2)
        loss=m.local_train_step(x,y)
        guard(m)
        assert math.isfinite(loss)
        losses.append(loss)
        if it%150==149:print(name,it+1,round(np.mean(losses[-150:]),4),round(time.time()-start,1),flush=True)
    clean(m)
    rng=np.random.default_rng(7270+seed*131)
    hits=[];ow=[];ds=[]
    for _ in range(12):
        x,y,o,dist,*_=j.generate_overloaded_with_distance(32,270,rng=rng,device='cuda')
        assert x.shape==(32,836) and not (x[:,:-2]==510).any()
        pred=m.forward_bptt(x,mask_last_only=True)
        assert t.isfinite(pred).all()
        hits.extend((pred.argmax(1)==y).tolist());ow.extend(o);ds.extend(dist)
    diffs={k:float((m.state_dict()[k]-ref[k]).norm()) for k in ('fw_Wk','fw_Wv','t1_Wu','t1_ba','t2_Wu','spatial.W.0')}
    assert min(diffs.values())>0
    d=dict(seed=seed,graft=graft,correct=sum(hits),n=len(hits),overwrite=[int(np.sum(np.array(hits)[ow])),int(sum(ow))],hits=hits,ledger=ledger,deltas=diffs,loss=losses,time=time.time()-start,code=h('graft10b.py'))
    save(name,d)
    print(name,d['correct'],d['time'],flush=True)
def noise(seed,offset=0):
    return j.AnalogNoiseInjector(.02,.1,device_seed=1000+seed,noise_seed=9000+seed+offset)
def model(seed,noisy):
    cfg={'analog_mode':'frontier'} if noisy else {'lr':.0015}
    m=base.build_unified_lm_solver(seed=seed,device='cuda',analog_cfg=cfg)
    sp=m.spatial
    assert type(m)==base.Round9UnifiedLMSolver and sp.depth==3 and sp.d_h==552 and sp.use_lateral_online
    assert sp.centered_2phase==sp.use_bregman==noisy
    return m
def test(m,seed,noisy,corpus='ptb',split='test'):
    inj=noise(seed,100000) if noisy else None
    return j.eval_lm_with_char_histogram(m,data,corpus,split,t.device('cuda'),noise_injector=inj,smoke=False)['bpc']
def adjust(opt,init,i,total,control):
    f=1. if not control else .6+.4*math.cos(math.pi*i/(total-1))
    opt.lr=init[0]*f
    opt.lr_map={k:v*f for k,v in init[1].items()}
    if control:opt.wd=.01
def ptb(seed,noisy,control):
    import engine10b as e
    start=time.time()
    name=('front' if noisy else 'clean')+str(int(control))+'_'+str(seed)
    m=model(seed,noisy)
    inj=noise(seed) if noisy else None
    a,n=j.load_corpus_split(data,'ptb','train',64)
    opt=m._get_opt_lm()
    init=opt.lr,opt.lr_map.copy()
    epochs=[]
    assert n==17428
    engine=e.Engine(m,inj)
    for ep in range(1,6):
        order=np.random.default_rng(100*seed+ep).permutation(n)
        losses=[]
        for i in range(545):
            x,y=j.get_lm_batch(a,order[i*32:(i+1)*32],64,'cuda')
            if inj:inj.begin_step()
            adjust(opt,init,(ep-1)*545+i,2725,control)
            loss,g=engine.step(x,y)
            opt.step(m,g)
            guard(m)
            assert math.isfinite(float(loss))
            losses.append(float(loss)/math.log(2))
        clean(m)
        if inj:assert inj.max_phases_observed==2 and inj.feedback_calls>0 and inj.temporal_calls>0
        metrics=dict(epoch=ep,train=losses,lr=opt.lr,wd=opt.wd,val=test(m,seed,False,split='val'),test=test(m,seed,False),noisy_test=test(m,seed,True) if noisy else None)
        epochs.append(metrics)
        print(name,ep,metrics['test'],metrics['noisy_test'],round(time.time()-start,1),flush=True)
        save(name,dict(seed=seed,noise=noisy,control=control,epochs=epochs,params=sum(p.numel() for p in m.parameters()),time=time.time()-start,engine=engine.diagnostics,code=h('engine10b.py')))
def stream(seed,control,on):
    start=time.time()
    m=model(seed,True)
    inj=noise(seed,200000)
    opt=m._get_opt_lm()
    init=opt.lr,opt.lr_map.copy()
    name='stream'+str(int(control))+str(int(on))+'_'+str(seed)
    state=m.init_stream_state(1)
    shape={k:list(v.shape) for k,v in state.items()}
    phases=[]
    for stage,corpus in enumerate(['tinyshakespeare','ptb','tinyshakespeare']):
        a,_=j.load_corpus_split(data,corpus,'train',64)
        offset=10241 if stage==2 else 0
        losses=[]
        active=stage==0 or on
        frozen={k:v.clone() for k,v in m.state_dict().items()} if not active else {}
        for i in range(160):
            x,y=j.get_lm_batch(a[offset:],np.array([i]),64,'cuda')
            inj.begin_step()
            loss,g,state=m._unified_local_chunk(x,y,state,noise_injector=inj)
            assert math.isfinite(loss) and inj.phases_this_step==2
            if active:
                adjust(opt,init,stage*160+i,480,control)
                opt.step(m,g)
            else:
                for k,v in m.named_buffers():v.copy_(frozen[k])
            guard(m)
            assert {k:list(v.shape) for k,v in state.items()}==shape
            losses.append(loss/math.log(2))
        assert all(t.equal(v,m.state_dict()[k]) for k,v in frozen.items())
        clean(m)
        phases.append(dict(stage=stage,pre=losses,A=test(m,seed,True,'tinyshakespeare','val'),B=test(m,seed,True,'ptb','val')))
        print(name,stage,np.mean(losses),time.time()-start,flush=True)
    save(name,dict(seed=seed,control=control,on=on,phases=phases,state=shape,time=time.time()-start))
if __name__=='__main__':
    verify()
    mode=sys.argv[1]
    with j.forbid_autograd(),t.cuda.stream(t.cuda.Stream()):
        if mode=='recall':
            import graft10b as G
            save('gate0',G.verify())
            for seed in seeds:
                for g in (True,False):
                    if not Path(('graft' if g else 'mk')+str(seed)+'.json').exists():recall(seed,g)
        elif mode=='ptb':
            for seed in seeds:
                for n in (True,False):
                    for c in (False,True):
                        f=Path(('front' if n else 'clean')+str(int(c))+'_'+str(seed)+'.json')
                        if f.exists() and len(json.loads(f.read_text())['epochs'])==5:continue
                        ptb(seed,n,c)
                        gc.collect();t.cuda.empty_cache()
        elif mode=='stream':
            for seed in seeds:
                for c in (False,True):
                    for on in (True,False):
                        if not Path('stream'+str(int(c))+str(int(on))+'_'+str(seed)+'.json').exists():stream(seed,c,on)
        else:raise ValueError(mode)
    verify()
    print('DONE')
