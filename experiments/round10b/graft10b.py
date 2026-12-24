"""Only R9 recall eligibility changes. Preserve original initialization, inference and optimizer."""
import torch as t, types,inspect,textwrap
import solver_round9 as base

def dirs(w):
    eye=t.eye(64,device=w.device,dtype=w.dtype).view(4,16,64)
    return t.stack([eye,eye.roll(1,1)],1)/4.

def gram(w):
    u=w/2.2
    return .001*((u@u.T-t.eye(64,device=w.device,dtype=w.dtype))@u)/2.2

def advance(E,S,k,tk,h,err,eta,gam,ea,eu,we,wg):
    # Wk tangent injection, local d(tanh) and both terms of d[(v-Sk)k^T]
    hp=h.view(-1,4,16)
    dk=t.stack([hp,hp.roll(1,-1)],2)*(1-tk.square())[:,:,None,:]/16.
    ec=t.stack((ea,eu),1)[:,None,:,None]
    de=ec*(eta*(1-eta)*we[None,:,None])[:,:,None,:]
    dg=ec*(gam*(1-gam)*wg[None,:,None])[:,:,None,:]
    # E is B x head x direction x value x key
    erase=(E*k[:,:,None,None,:]).sum(-1)
    E.mul_(gam[:,:,:,None,None]).sub_((eta[:,:,None,:]*erase)[:,:,:,:,None]*k[:,:,None,None,:])
    E[:,:,:2].add_(eta[:,:,:,None,None]*(err[:,:,None,:,None]*dk[:,:,:,None,:]-
                                      (dk@S.transpose(-1,-2))[:,:,:,:,None]*k[:,:,None,None,:]))
    E[:,:,2:].add_(de.unsqueeze(-1)*(err[:,:,:,None]*k[:,:,None,:])[:,:,None]+dg.unsqueeze(-1)*S[:,:,None])

def correct(E,q,dr,grads,w):
    exact=t.einsum('bhrij,bhj,bhi->hr',E,q,dr)
    D=dirs(w)
    approx=grads['fw_Wk'].view(4,16,64)
    projected=(approx[:,None]*D).sum((-2,-1))
    approx.add_(((exact[:,:2]-projected)[:,:,None,None]*D).sum(1))
    grads['fw_Wk'].add_(gram(w))
    grads['t1_ba'][64]+=exact[:,2].sum()
    grads['t1_bu'][64]+=exact[:,3].sum()

def init_state(self,batch_size):
    s=base.Round9RecallSolver.init_stream_state(self,batch_size)
    s['D']=s.pop('M_k').view(batch_size,4,4,16,16)
    return s

def install(m):
    assert m.d_fast==64 and m.d_ctx==14 and m.use_key_trace and m.ring_k==0
    src=textwrap.dedent(inspect.getsource(base.Round9RecallSolver._compute_local_grads))
    def replace(key,new):
        nonlocal src
        assert src.count(key)==1,key
        src=src.replace(key,new)
    replace('M_k = st.get("M_k")','M_k = None; E = st["D"]')
    # Remove ONLY the old one-write context gradient on the two corrected biases.
    replace('grads["t1_ba"] += (e1ba_p2 * d1_p2).sum(dim=0)','d1_p2[:,64] = 0.; grads["t1_ba"] += (e1ba_p2 * d1_p2).sum(dim=0)')
    replace('err_w = v - old_v','err_w = v - old_v; (t < L-1) and advance(E,S,k,tk,h1_fp,err_w,eta,gam,prev_e1[2][:,64],prev_e1[3][:,64],self.fw_Weta[:,0],self.fw_Wgam[:,0])')
    replace('return total_loss, grads','correct(E,q,d_r,grads,self.fw_Wk); return total_loss, grads')

    env=dict(vars(base),advance=advance,correct=correct)
    exec(src,env)
    m.init_stream_state=types.MethodType(init_state,m)
    m._compute_local_grads=types.MethodType(env['_compute_local_grads'],m)

def verify():
    t.manual_seed(502)
    rand=lambda *shape:t.randn(*shape,dtype=t.float64)
    w=rand(64,64)*.2
    D=dirs(w)
    q=rand(2,4,16);dr=rand(2,4,16)
    H=rand(11,2,64);V=rand(11,2,4,16)
    we=rand(4);wg=rand(4);a=rand(11,2);u=rand(11,2)
    def obj(W,ba,bu,tr=False):
        S=t.zeros(2,4,16,16,dtype=w.dtype)
        E=t.zeros(2,4,4,16,16,dtype=w.dtype)
        ctx=ea=eu=t.zeros(2,dtype=w.dtype)
        for i,h in enumerate(H):
            tk=(h@W.T).view(2,4,16).tanh()
            k=tk/4
            eta=(ctx[:,None]*we).sigmoid().unsqueeze(-1)
            gam=(ctx[:,None]*wg+2).sigmoid().unsqueeze(-1)
            err=V[i]-(S*k[:,:,None,:]).sum(-1)
            if tr:advance(E,S,k,tk,h,err,eta,gam,ea,eu,we,wg)
            S=gam[:,:,:,None]*S+eta[:,:,:,None]*err[:,:,:,None]*k[:,:,None,:]
            f=(a[i]+ba).sigmoid();z=(u[i]+bu).tanh()
            ea=f*ea+f*(1-f)*(ctx-z)
            eu=f*eu+(1-f)*(1-z*z)
            ctx=f*ctx+(1-f)*z
        if tr:return t.einsum('bhrij,bhj,bhi->hr',E,q,dr)
        return ((S*q[:,:,None,:]).sum(-1)*dr).sum()
    g=obj(w,0,0,True)
    eps=1.e-5
    errors=[]
    for i in range(4):
        for r in range(2):
            v=t.zeros_like(w)
            v.view(4,16,64)[i]=D[i,r]
            num=(obj(w+eps*v,0,0)-obj(w-eps*v,0,0))/(2*eps)
            errors.append(abs(float(num-g[i,r])))
    for i in range(2):
        v=[eps*i,eps*(1-i)]
        num=(obj(w,*v)-obj(w,-v[0],-v[1]))/(2*eps)
        errors.append(abs(float(num-g[:,3-i].sum())))
    def reg(W):return .00025*((W@W.T/2.2**2-t.eye(64))**2).sum()
    v=rand(64,64)
    errors.append(abs(float((reg(w+eps*v)-reg(w-eps*v))/(2*eps)-(gram(w)*v).sum())))
    assert max(errors)<1e-7,errors
    return dict(errors=errors)
