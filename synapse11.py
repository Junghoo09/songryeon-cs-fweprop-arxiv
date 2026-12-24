import torch
def attach(model):
    opt=model._get_opt_lm()
    original=opt.step
    slow={n:w.detach().clone() for n,w in model.named_parameters() if w.requires_grad}
    cap={n:v.norm(dim=1,keepdim=True)*1.5 for n,v in slow.items() if v.ndim==2}
    def step(m,g):
        assert not torch.is_grad_enabled()
        opt.wd=0.
        original(m,g)
        for n,w in m.named_parameters():
            if n not in slow:continue
            d=w-slow[n]
            slow[n].add_(d,alpha=.002)
            w.add_(d,alpha=-.02)
            if n in cap:
                w.mul_((cap[n]/w.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp_max(1.))
    opt.step=step
    opt.slow=slow
    opt.row_cap=cap
