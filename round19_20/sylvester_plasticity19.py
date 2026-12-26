"""
SongRyeon Round 19A — Sylvester-Congruence Lateral Precision & Metaplastic Soft-Lion
====================================================================================
Mathematical Guarantees (100% synapse-local, 0% autograd, O(1) per-synapse state):
  1. Sylvester-Congruence Anti-Hebbian Lateral Precision Update:
       tilde_M = (1 - eta_1 * lam) * M + eta_1 * I
       M_{t+1} = (I - (eta_1/2) a a^T) tilde_M (I - (eta_1/2) a a^T)
               = tilde_M - (eta_1/2)(m_a a^T + a m_a^T) + (eta_1^2 / 4)(a^T m_a) a a^T
     Because (eta_1 / 2) ||a||^2 <= 0.125 / 0.6 = 0.2083 < 1 for all tanh activations a in [-1, 1]^d,
     P = I - (eta_1/2) a a^T has eigenvalues in [0.7917, 1.0]. By Sylvester's Law of Inertia,
     M_t remains strictly Positive Definite (lambda_min(M_t) > 0) for all t -> infinity,
     completely eliminating the Round 9 / Round 10B Jordan negative-eigenvalue sign-flip explosion
     (Seed 9 spike) while preserving exact first-order (lam*I + Cov(a))^{-1} precision whitening!

  2. SNR-Gated Soft-Lion + Benna-Fusi Two-Timescale Synaptic Cascade (for Analog Noise & Streaming):
     Replaces discontinuous sign(upd) under 2% analog noise with local RMS-normalized soft-sign
     tanh(upd / (tau * rms_local)), silencing zero-mean noise random walks on quiescent synapses,
     and couples fast weights p to a slow consolidated capacitor p_slow (Benna & Fusi 2016) to
     suppress catastrophic forgetting across A1 -> B -> A2 continual domain streaming.
"""
from __future__ import annotations

import types
import torch as t


@t.no_grad()
def sylvester_congruence_lateral_update(
    self, M_lat: t.Tensor, act_stream: t.Tensor, n_samples_step: int = 8
):
    N = act_stream.shape[0]
    eta_1 = 0.25 / (self.lateral_lam + 0.6 * float(self.d_h))
    half_eta = 0.5 * eta_1
    q_coeff = 0.25 * eta_1 * eta_1
    stride = max(1, N // n_samples_step)
    eye = t.eye(self.d_h, device=M_lat.device, dtype=M_lat.dtype)
    for idx in range(0, N, stride):
        a_t = act_stream[idx]
        M_lat.mul_(1.0 - eta_1 * self.lateral_lam)
        M_lat.add_(eye, alpha=eta_1)
        m_a = M_lat @ a_t
        quad = (a_t * m_a).sum()
        outer_ma_a = t.outer(m_a, a_t)
        M_lat.sub_(half_eta * (outer_ma_a + outer_ma_a.T))
        M_lat.add_((q_coeff * quad) * t.outer(a_t, a_t))
    M_lat.copy_(0.5 * (M_lat + M_lat.T))


def install_sylvester_lateral(model) -> None:
    model.spatial._update_lateral_rank1_stream = types.MethodType(
        sylvester_congruence_lateral_update, model.spatial
    )


def install_soft_lion(opt, model, tau: float = 0.35, benna_fusi: bool = False) -> None:
    opt.v = {n: t.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    if benna_fusi:
        opt.slow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        opt.imp = {n: t.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}

    @t.no_grad()
    def step_fn(self_opt, mdl, grads):
        for n_p, p in mdl.named_parameters():
            if not p.requires_grad:
                continue
            g = grads[n_p]
            if not bool(t.isfinite(g).all()):
                raise RuntimeError(f"Nonfinite local gradient in {n_p}")
            lr_n = self_opt.lr_map.get(n_p, self_opt.lr)
            self_opt.v[n_p].mul_(0.985).addcmul_(g, g, value=0.015)
            rms = self_opt.v[n_p].sqrt().add_(1e-8)

            if benna_fusi:
                g_eff = g + (0.14 * self_opt.imp[n_p]) * (p - self_opt.slow[n_p])
                upd = self_opt.m[n_p] * self_opt.beta1 + g_eff * (1.0 - self_opt.beta1)
                snr = (self_opt.m[n_p].abs() / rms).clamp(0.0, 3.0)
                self_opt.imp[n_p].mul_(0.995).add_(snr, alpha=0.005)
                step_dir = t.tanh(upd / (tau * rms))
                p.add_(step_dir, alpha=-lr_n * 0.78)
                self_opt.slow[n_p].lerp_(p, 0.007)
            else:
                if self_opt.wd > 0.0 and p.ndim >= 2:
                    p.mul_(1.0 - lr_n * self_opt.wd)
                upd = self_opt.m[n_p] * self_opt.beta1 + g * (1.0 - self_opt.beta1)
                step_dir = t.tanh(upd / (tau * rms))
                p.add_(step_dir, alpha=-lr_n)

            self_opt.m[n_p].mul_(self_opt.beta2).add_(g, alpha=1.0 - self_opt.beta2)

    opt.step = types.MethodType(step_fn, opt)
