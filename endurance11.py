"""Mixed-signal stress emulation. Digital optimizer and scale references in FP32."""
import torch as t,inspect,textwrap,types,math
import solver_round9 as base,round9_why_locked as j
import synapse11
class Mixed(j.AnalogNoiseInjector):
    def __init__(self,bits,seed):
        super().__init__(.02,.1,1000+seed,209000+seed)
        self.level=(1<<(bits-1))-1
    def q(self,x):
        step=x.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-6)/self.level
        return t.round(x/step).clamp(-self.level,self.level)*step
    def corrupt_temporal_state(self,x):
        return self.q(super().corrupt_temporal_state(x)+.00002)
    def corrupt_spatial_tick_state(self,x):
        return self.q(super().corrupt_spatial_tick_state(x)+.00002)
class Run:
    def __init__(self,m,bits,seed):
        self.inj=Mixed(bits,seed)
        self.m=m
        synapse11.attach(m)
        self.opt=m._get_opt_lm()
        self.rates=self.opt.lr,self.opt.lr_map.copy()
        self.st=m.init_stream_state(1)
        self.x=t.zeros(1,64,dtype=t.long,device='cuda')
        self.y=self.x.clone()
        self.info=dict(state_bytes=sum(v.numel()*v.element_size() for v in self.st.values()),range='rowwise symmetric peak',tidy=0)
        self.graph=None
    def block(self):
        loss,g,st=self.m._unified_local_chunk(self.x,self.y,self.st,noise_injector=self.inj)
        for k,v in st.items():
            if k not in ['h1','h2','S']:v=self.inj.q(v+.00002)
            self.st[k].copy_(v)
        return loss,g
    def capture(self):
        gen=self.inj._get_gen(self.x.device)
        rng=gen.get_state()
        fixed=[(v,v.clone()) for v in [*self.m.buffers(),*self.st.values()]]
        def restore():
            gen.set_state(rng)
            for v,obj in fixed:v.copy_(obj)
            self.inj.begin_step()
        for i in range(3):
            restore();val,g=self.block()
        after=[v.clone() for v,_ in fixed]
        restore()
        src=textwrap.dedent(inspect.getsource(base.OnlineAnalogSpatialPC.pc_local_grads))
        s='float(F.cross_entropy(logits0, targets, reduction="mean"))'
        env=dict(vars(base))
        assert src.count(s)==1
        exec(src.replace(s,s[6:-1]),env)
        self.m.spatial.pc_local_grads=types.MethodType(env['pc_local_grads'],self.m.spatial)
        t.cuda.synchronize()
        self.graph=t.cuda.CUDAGraph()
        self.graph.register_generator_state(gen)
        with t.cuda.graph(self.graph,stream=t.cuda.current_stream()):
            self.result=self.block()
        del self.m.spatial.pc_local_grads
        self.graph.replay()
        a,b=self.result
        err=max([abs(val-float(a))]+[float((g[k]-v).abs().max()) for k,v in b.items()]+[float((v-z).abs().max()) for (v,_),z in zip(fixed,after)])
        assert err<1e-6 and self.inj.phases_this_step==2 and not t.equal(rng,gen.get_state()),err
        self.info['capture_error']=err
    def update(self,x,y,i):
        self.x.copy_(x);self.y.copy_(y)
        if self.graph is None:self.capture()
        else:self.graph.replay()
        loss,g=self.result
        factor=.6+.4*math.cos(math.pi*i/4799)
        self.opt.lr=self.rates[0]*factor
        self.opt.lr_map={k:v*factor for k,v in self.rates[1].items()}
        self.opt.step(self.m,g)
        for w in self.m.parameters():
            if w.requires_grad:w.copy_(self.inj.q(w))
        return float(loss)
    def sleep(self):
        # No examples, no hidden reset. Relax fast deviations toward each slow synapse.
        for _ in range(8):
            for n,w in self.m.named_parameters():
                if n not in self.opt.slow:continue
                slow=self.opt.slow[n]
                delta=w-slow
                slow.add_(delta,alpha=.01)
                w.add_(delta,alpha=-.10)
                if w.ndim==2:
                    limit=self.opt.row_cap[n]/1.5
                    w.mul_((limit/w.norm(dim=1,keepdim=True).clamp_min(1.e-10)).clamp_max(1.))
                self.opt.m[n].mul_(.85)
                w.copy_(self.inj.q(w))
        self.info['tidy']+=1

