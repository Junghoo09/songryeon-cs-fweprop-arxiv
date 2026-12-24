"""Fixed-shape GPU replay of the R9 gradient function. Optimizer remains eager."""
import torch as t,inspect,types,textwrap
import solver_round9 as base
class Engine:
    def __init__(self,m,inj):
        self.m,self.inj=m,inj
        self.graph=None
        self.diagnostics={}
    def call(self,x,y):
        loss,g,_=self.m._unified_local_chunk(x,y,self.m.init_stream_state(len(x)),noise_injector=self.inj)
        return loss,g
    def step(self,x,y):
        if len(x)!=32:return self.call(x,y)
        if self.graph is not None:
            self.x.copy_(x);self.y.copy_(y)
            self.graph.replay()
            return self.ret
        self.x=x.clone();self.y=y.clone()
        buffers=[(b,b.clone()) for b in self.m.buffers()]
        gen=self.inj._get_gen(x.device) if self.inj else None
        rng=gen.get_state() if gen else None
        for i in range(3):
            for b,v in buffers:b.copy_(v)
            if gen:gen.set_state(rng)
            if self.inj:self.inj.begin_step()
            expected,grad=self.call(x,y)
        lat=[b.clone() for b,v in buffers]
        for b,v in buffers:b.copy_(v)
        if gen:gen.set_state(rng)
        # Only defer synchronization of the scalar metric.
        pc=base.OnlineAnalogSpatialPC.pc_local_grads
        src=textwrap.dedent(inspect.getsource(pc))
        s='float(F.cross_entropy(logits0, targets, reduction="mean"))'
        assert src.count(s)==1
        env=dict(vars(base))
        exec(src.replace(s,s[6:-1]),env)
        self.m.spatial.pc_local_grads=types.MethodType(env['pc_local_grads'],self.m.spatial)
        t.cuda.synchronize()
        self.graph=t.cuda.CUDAGraph()
        if gen:self.graph.register_generator_state(gen)
        if self.inj:self.inj.begin_step()
        with t.cuda.graph(self.graph,stream=t.cuda.current_stream()):
            self.ret=self.call(self.x,self.y)
        del self.m.spatial.pc_local_grads
        self.graph.replay()
        loss,g=self.ret
        dif=max(float((v-grad[k]).abs().max()) for k,v in g.items())
        latdif=max([float((b-z).abs().max()) for (b,_),z in zip(buffers,lat)]+[0])
        self.diagnostics=dict(loss_error=abs(float(loss)-expected),gradient_error=dif,lateral_error=latdif)
        print(self.diagnostics,flush=True)
        assert max(self.diagnostics.values())<1e-6
        if gen:assert not t.equal(rng,gen.get_state())
        return self.ret
