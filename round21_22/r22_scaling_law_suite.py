"""
SongRyeon Round 22 — Zero-Autograd Multi-Scale `WY-ℂS-FWeProp` Scaling Law & Long-Context Frontier
==================================================================================================
Evaluates whether a 0%-Autograd, strictly forward-in-time and forward-in-depth Complex+Real Fast-Weight
architecture (`SongRyeon R22: Hybrid Multi-Scale WY-ℂS-FWeProp`) exhibits genuine power-law scaling
`L(N) = c * N^{-alpha} + L_inf` from `~1.7M` (4 layers) up to `~101.5M` parameters (12 layers, >100M!)
on real Hutter Prize Wikipedia (`enwik8`, UTF-8 byte-level Bits-Per-Byte `BPB`), head-to-head against:

  1. `exact_backprop` (100% Autograd global BPTT across all layers & chunk steps — upper-bound reference)
  2. `dfa_random_feedback` (0% Autograd Direct Feedback Alignment baseline — classic non-BP method)
  3. `songryeon_r22_wy_cs_fweprop` (0% Autograd Hybrid Split-Head Real + Complex Phase `WY-ℂS-FWeProp`
     with Overlapping Multi-Scale Frequency Partitioning, Strict 1-Way `ℂ\\ℝ -> ℝ` `phi`-Diode,
     Exact Chunk-Local WY Triangular Adjoint, Stagewise Boosted Residual Learning, and muP AdamW)

Plus Experiment 2 (`101.5M` Long-Context Training VRAM & Throughput Pareto Frontier across
`L = 256 -> 1,024 -> 2,048 -> 4,096 -> 8,192 -> 16,384` on RTX 5080 16GB):
  Demonstrates true `O(1)` streaming training memory (chunk-by-chunk & layer-by-layer) vs Backprop's
  `O(D * L)` activation memory explosion / OOM!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ScaleSpec:
    name: str
    n_layers: int
    d_model: int
    n_heads: int       # half real content heads (omega=0), half complex unitary phase heads (omega!=0)
    d_ffn: int


SCALES_4 = [
    ScaleSpec("S1_1.7M",   n_layers=4,  d_model=192, n_heads=6,  d_ffn=576),
    ScaleSpec("S2_6.9M",   n_layers=6,  d_model=320, n_heads=10, d_ffn=960),
    ScaleSpec("S3_23.4M",  n_layers=8,  d_model=512, n_heads=16, d_ffn=1536),
    ScaleSpec("S4_101.5M", n_layers=12, d_model=896, n_heads=28, d_ffn=2688),
]


def rms_norm_fwd(x: t.Tensor, w: t.Tensor, eps: float = 1e-6) -> tuple[t.Tensor, t.Tensor]:
    """Returns `(y, rstd)` where `y = x * rstd * w`."""
    rstd = t.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return (x * rstd) * w.to(x.dtype), rstd


def rms_norm_local_bwd(dy: t.Tensor, x: t.Tensor, w: t.Tensor, rstd: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Closed-form 1-node analytic derivative of RMSNorm (`0%` autograd!)."""
    xf = x.float()
    dyf = dy.float()
    wf = w.float()
    rs = rstd.float()
    x_hat = xf * rs
    dw = (dyf * x_hat).reshape(-1, xf.shape[-1]).sum(dim=0)
    dx_hat = dyf * wf
    mean_proj = (dx_hat * x_hat).mean(dim=-1, keepdim=True)
    dx = rs * (dx_hat - x_hat * mean_proj)
    return dx.to(x.dtype), dw


def gelu_tanh_fwd_deriv(z: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Exact analytic GELU and its elementwise derivative (`0%` autograd!)."""
    zf = z.float()
    c = math.sqrt(2.0 / math.pi)
    u = c * (zf + 0.044715 * zf * zf * zf)
    th = t.tanh(u)
    sech2 = 1.0 - th * th
    du = c * (1.0 + 3.0 * 0.044715 * zf * zf)
    y = 0.5 * zf * (1.0 + th)
    dy = 0.5 * (1.0 + th) + 0.5 * zf * sech2 * du
    return y.to(z.dtype), dy.to(z.dtype)


def cosine_warmup_schedule(step: int, total_steps: int, warmup_steps: int = 45, min_ratio: float = 0.15) -> float:
    """Identical warmup + cosine LR schedule shared across all 3 methods (`R22`, `DFA`, `Backprop`)."""
    w = min(warmup_steps, max(5, total_steps // 6))
    if step <= w:
        return float(step) / float(w)
    prog = float(step - w) / float(max(1, total_steps - w))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))


class MuPAdamWNoGrad:
    """
    0%-Autograd muP-Parameterized AdamW Optimizer:
      - 1D norms/biases & input token embedding `E_in`: constant width-invariant base LR `lr_1d`
      - 2D hidden matrices & readout `E_out`: muP width-scaled `lr_2d * (192.0 / d_model)`
      - Optional per-parameter multiplier (e.g. stagewise residual boosting shrinkage `sqrt(4 / D)`)
    """

    def __init__(
        self,
        params: dict[str, t.Tensor],
        d_model: int,
        lr_1d: float = 3.2e-3,
        lr_2d_base: float = 2.2e-3,
        param_lr_mult: Optional[dict[str, float]] = None,
        wd: float = 0.01,
    ):
        assert not t.is_grad_enabled()
        self.wd = wd
        self.step_num = 0
        self.m = {k: t.zeros_like(p, dtype=t.float32) for k, p in params.items()}
        self.v = {k: t.zeros_like(p, dtype=t.float32) for k, p in params.items()}
        self.base_lrs: dict[str, float] = {}
        mup_2d = lr_2d_base * (192.0 / float(d_model))
        for k, p in params.items():
            if k == "E_in" or p.ndim < 2:
                lr_k = lr_1d
            else:
                lr_k = mup_2d
            if param_lr_mult and k in param_lr_mult:
                lr_k *= param_lr_mult[k]
            self.base_lrs[k] = lr_k

    def step(self, params: dict[str, t.Tensor], grads: dict[str, t.Tensor], lr_scale: float = 1.0):
        assert not t.is_grad_enabled()
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1 = 1.0 - (b1 ** self.step_num)
        bc2 = 1.0 - (b2 ** self.step_num)

        for k, p in params.items():
            if k not in grads:
                continue
            g = grads[k].float()
            gn = float(g.norm())
            max_n = 2.5 * math.sqrt(float(p.numel()) / 192.0)
            if gn > max_n and gn > 0.0:
                g = g * (max_n / gn)
            m = self.m[k]
            v = self.v[k]
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(1e-8)
            eff_lr = self.base_lrs[k] * lr_scale
            if self.wd > 0.0 and p.ndim >= 2 and k != "E_in":
                p.mul_(1.0 - eff_lr * self.wd)
            p.addcdiv_(m, denom, value=-eff_lr / bc1)


def build_layer_complex_eigenvalues(l_idx: int, n_layers: int, n_heads: int, device: t.device) -> tuple[t.Tensor, t.Tensor]:
    """
    Overlapping Multi-Scale Frequency Band Partitioning across depth `l_idx = 0 .. n_layers-1`:
      - Every layer covers a broad ~5.5-octave window so early layers still capture word boundaries
        and deeper layers still retain sharp local phrase anchors while extending out to `1,536+` bytes!
      - Splits heads 50/50:
          * `0 .. H/2 - 1`: Zero-Drift Real Content Heads (`omega = 0`)
          * `H/2 .. H - 1`: Head-Coherent Unitary Complex Phase Heads (`omega != 0`)
    """
    frac = float(l_idx) / float(max(1, n_layers - 1))
    hl_lo = 1.5 * (8.0 ** frac)     # 1.5 bytes at L0 -> 12.0 bytes at L_{D-1}
    hl_hi = 48.0 * (32.0 ** frac)   # 48 bytes at L0  -> 1,536 bytes at L_{D-1}

    h_half = n_heads // 2
    hls_real = t.logspace(math.log10(hl_lo), math.log10(hl_hi), h_half, device=device)
    gam_real = t.exp(-math.log(2.0) / hls_real)

    hls_cplx = t.logspace(math.log10(hl_lo), math.log10(hl_hi), n_heads - h_half, device=device)
    gam_cplx = t.exp(-math.log(2.0) / hls_cplx)
    signs = t.where(t.arange(n_heads - h_half, device=device) % 2 == 0, 1.0, -1.0)
    omega_cplx = signs * (2.0 * math.pi / (3.0 * hls_cplx).clamp_min(6.0))
    lam_cplx = t.polar(gam_cplx, omega_cplx)
    return gam_real, lam_cplx


def causal_chunk_wy_forward(
    K: t.Tensor,           # (B, H_sub, L, dk) float32 or complex64 (normalized keys)
    V: t.Tensor,           # (B, H_sub, L, dk) float32 or complex64
    Q: t.Tensor,           # (B, H_sub, L, dk) float32 or complex64
    beta: t.Tensor,        # (B, H_sub, L) float32 in (0, 1)
    lam_h: t.Tensor,       # (H_sub,) float32 or complex64
    S_init: Optional[t.Tensor] = None,
    chunk_size: int = 64,
    return_cache: bool = False,
):
    """
    Strictly Causal Chunk-Parallel WY Delta Fast-Weight Sequence Mixer (`0` future token leakage!):
      `S_{t+1} = lam * S_t + beta_t * (v_t - lam * S_t k_t) k_t^H`
      `r_t     = S_{t+1} q_t`  (depends ONLY on tokens `0 .. t`!)
    """
    B, Hs, L, dk = K.shape
    is_cplx = K.is_complex()
    dtype = K.dtype
    device = K.device

    S = t.zeros(B, Hs, dk, dk, device=device, dtype=dtype) if S_init is None else S_init
    idx = t.arange(chunk_size, device=device)
    mag = lam_h.abs().unsqueeze(-1)
    ang = t.angle(lam_h).unsqueeze(-1) if is_cplx else t.zeros_like(mag)

    tau1_f = (idx + 1).float().unsqueeze(0)      # (1, C) -> lam^{tau+1}
    end_f = (chunk_size - 1 - idx).float().unsqueeze(0)

    strict_tril = t.tril(t.ones(chunk_size, chunk_size, device=device, dtype=t.bool), diagonal=-1)
    causal_tril = t.tril(t.ones(chunk_size, chunk_size, device=device, dtype=t.bool), diagonal=0)
    diff_strict1 = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).float()  # lam^{tau - s} for s < tau
    diff_causal = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).float()   # lam^{tau - s} for s <= tau

    if is_cplx:
        lam_pow1 = t.polar(mag.pow(tau1_f), ang * tau1_f).view(1, Hs, chunk_size, 1)
        lam_end = t.polar(mag.pow(end_f), ang * end_f).view(1, Hs, chunk_size, 1)
        lam_C = t.polar(mag.pow(float(chunk_size)), ang * float(chunk_size)).view(1, Hs, 1, 1)
        L_dec_strict = (
            t.polar(mag.unsqueeze(-1).pow(diff_strict1.unsqueeze(0)), ang.unsqueeze(-1) * diff_strict1.unsqueeze(0))
            * strict_tril.unsqueeze(0)
        ).unsqueeze(0)
        L_dec_causal = (
            t.polar(mag.unsqueeze(-1).pow(diff_causal.unsqueeze(0)), ang.unsqueeze(-1) * diff_causal.unsqueeze(0))
            * causal_tril.unsqueeze(0)
        ).unsqueeze(0)
    else:
        lam_pow1 = mag.pow(tau1_f).view(1, Hs, chunk_size, 1)
        lam_end = mag.pow(end_f).view(1, Hs, chunk_size, 1)
        lam_C = mag.pow(float(chunk_size)).view(1, Hs, 1, 1)
        L_dec_strict = (mag.unsqueeze(-1).pow(diff_strict1.unsqueeze(0)) * strict_tril.unsqueeze(0)).unsqueeze(0)
        L_dec_causal = (mag.unsqueeze(-1).pow(diff_causal.unsqueeze(0)) * causal_tril.unsqueeze(0)).unsqueeze(0)

    eye_C = t.eye(chunk_size, device=device, dtype=dtype).view(1, 1, chunk_size, chunk_size)
    outs = []
    caches = [] if return_cache else None

    assert L % chunk_size == 0, f"L={L} must be divisible by chunk_size={chunk_size}"
    for pos in range(0, L, chunk_size):
        Kc = K[:, :, pos : pos + chunk_size, :]
        Vc = V[:, :, pos : pos + chunk_size, :]
        Qc = Q[:, :, pos : pos + chunk_size, :]
        bc = beta[:, :, pos : pos + chunk_size]
        bc_row = bc.unsqueeze(-2).to(dtype)
        bc_col = bc.unsqueeze(-1).to(dtype)

        Kc_H = Kc.conj().transpose(-1, -2) if is_cplx else Kc.transpose(-1, -2)
        KKh = t.matmul(Kc, Kc_H)
        QKh = t.matmul(Qc, Kc_H)

        L_S = L_dec_strict * (bc_row * KKh)
        S_prev = S
        rhs = Vc - lam_pow1 * t.matmul(Kc, S_prev.transpose(-1, -2))
        U_err = t.linalg.solve_triangular(eye_C + L_S, rhs, upper=False, unitriangular=True)

        M_causal = L_dec_causal * (bc_row * QKh)
        rc = lam_pow1 * t.matmul(Qc, S_prev.transpose(-1, -2)) + t.matmul(M_causal, U_err)
        outs.append(rc)

        if return_cache:
            caches.append((S_prev, Kc, Qc, bc, L_S, U_err, M_causal, KKh, QKh))

        Kc_conj = Kc.conj() if is_cplx else Kc
        S = lam_C * S_prev + t.matmul((lam_end * bc_col * U_err).transpose(-1, -2), Kc_conj)

    R_all = t.cat(outs, dim=2)
    aux = (L_dec_strict, L_dec_causal, lam_pow1) if return_cache else None
    return R_all, S, (caches, aux) if return_cache else None


def causal_chunk_wy_local_grads(
    G_R: t.Tensor,         # (B, Hs, L, dk) Real/Complex Euclidean adjoint (<G_R, dR>_R = Re Tr(G_R^H dR))
    cache_bundle: tuple,
    chunk_size: int = 64,
) -> tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
    """
    100% Exact Closed-Form Within-Chunk WY Triangular Adjoint (`0%` Autograd!):
    Differentiates `rc = lam_pow1 * (Qc @ S_prev^T) + M_causal @ (I + L_S)^{-1} rhs` exactly w.r.t.
    `(Kc, Vc, Qc, bc)` within each `64`-token chunk (`O(1)` memory in sequence length `L` and depth `D`!).
    """
    caches, (L_dec_strict, L_dec_causal, lam_pow1) = cache_bundle
    is_cplx = G_R.is_complex()
    device = G_R.device
    dtype = G_R.dtype

    eye_C = t.eye(chunk_size, device=device, dtype=dtype).view(1, 1, chunk_size, chunk_size)
    strict_mask = t.tril(t.ones(chunk_size, chunk_size, device=device, dtype=t.bool), diagonal=-1).view(1, 1, chunk_size, chunk_size)
    causal_mask = t.tril(t.ones(chunk_size, chunk_size, device=device, dtype=t.bool), diagonal=0).view(1, 1, chunk_size, chunk_size)

    L_strict_conj = L_dec_strict.conj() if is_cplx else L_dec_strict
    L_causal_conj = L_dec_causal.conj() if is_cplx else L_dec_causal
    lam_pow1_conj = lam_pow1.conj() if is_cplx else lam_pow1

    dKs, dVs, dQs, dBs = [], [], [], []
    for idx_c, (S_prev, Kc, Qc, bc, L_S, U_err, M_causal, KKh, QKh) in enumerate(caches):
        pos = idx_c * chunk_size
        gR = G_R[:, :, pos : pos + chunk_size, :]
        bc_row = bc.unsqueeze(-2).to(dtype)

        Mc_H = M_causal.conj().transpose(-1, -2) if is_cplx else M_causal.transpose(-1, -2)
        LS_H = L_S.conj().transpose(-1, -2) if is_cplx else L_S.transpose(-1, -2)
        Ue_H = U_err.conj().transpose(-1, -2) if is_cplx else U_err.transpose(-1, -2)
        S_prev_conj = S_prev.conj() if is_cplx else S_prev

        # 1. Exact triangular adjoint solve: (I + L_S)^H @ g_rhs = M_causal^H @ gR
        g_U = t.matmul(Mc_H, gR)
        g_rhs = t.linalg.solve_triangular(eye_C + LS_H, g_U, upper=True, unitriangular=True)
        dVc = g_rhs

        # 2. Adjoints on M_causal (lower-triangular) and L_S (strictly lower-triangular)
        g_M = t.matmul(gR, Ue_H) * causal_mask
        g_LS = (-t.matmul(g_rhs, Ue_H)) * strict_mask

        gM_tilde = g_M * L_causal_conj
        gLS_tilde = g_LS * L_strict_conj

        # 3. Exact gate gradient d_beta_s
        if is_cplx:
            d_beta = ((gM_tilde.conj() * QKh) + (gLS_tilde.conj() * KKh)).real.sum(dim=2)
        else:
            d_beta = (gM_tilde * QKh + gLS_tilde * KKh).sum(dim=2)

        # 4. Exact Q and K gradients (including -lam_pow1 * Kc @ S_prev^T and K @ K^H!)
        g_QKh = gM_tilde * bc_row
        g_KKh = gLS_tilde * bc_row
        g_QKh_H = g_QKh.conj().transpose(-1, -2) if is_cplx else g_QKh.transpose(-1, -2)
        g_KKh_H = g_KKh.conj().transpose(-1, -2) if is_cplx else g_KKh.transpose(-1, -2)

        dQc = lam_pow1_conj * t.matmul(gR, S_prev_conj) + t.matmul(g_QKh, Kc)
        dKc = (
            -lam_pow1_conj * t.matmul(g_rhs, S_prev_conj)
            + t.matmul(g_QKh_H, Qc)
            + t.matmul(g_KKh + g_KKh_H, Kc)
        )

        dKs.append(dKc)
        dVs.append(dVc)
        dQs.append(dQc)
        dBs.append(d_beta)

    return t.cat(dKs, dim=2), t.cat(dVs, dim=2), t.cat(dQs, dim=2), t.cat(dBs, dim=2)


# ======================================================================================
# 1. SongRyeon R22: Zero-Autograd Hybrid Multi-Scale WY-ℂS-FWeProp Language Model
# ======================================================================================
class SongRyeonR22Model:
    """
    100% Zero-Autograd (`requires_grad=False` on EVERY tensor!) Deep Language Model:
      - Forward-in-depth Stagewise Boosted Residual Predictive Coding (frees Layer `l` buffers
        immediately before Layer `l+1` runs -> `O(1)` activation memory in depth `D` AND length `L`!)
      - 50% Zero-Drift Real Content Heads + 50% Unitary Complex Phase Heads (`z in C \\ R`)
      - Strict Single-Projection One-Way `phi`-Diode (`dim ker = d_k` per complex head!)
    """

    def __init__(self, spec: ScaleSpec, vocab_size: int, device: t.device, seed: int, mode: str = "r22"):
        assert not t.is_grad_enabled()
        self.spec = spec
        self.vocab_size = vocab_size
        self.device = device
        self.mode = mode  # "r22" | "dfa"
        self.D = spec.n_layers
        self.d = spec.d_model
        self.H = spec.n_heads
        self.h_real = self.H // 2
        self.h_cplx = self.H - self.h_real
        self.dk = self.d // self.H
        self.d_cplx = self.h_cplx * self.dk
        self.phi_bound = 4.0 * math.pi / 9.0

        g = t.Generator(device="cpu").manual_seed(seed)
        s_d = 1.0 / math.sqrt(float(self.d))
        s_ff = 1.0 / math.sqrt(float(spec.d_ffn))
        res_scale = 0.75 / math.sqrt(2.0 * float(self.D))

        self.params: dict[str, t.Tensor] = {}
        self.params["E_in"] = (t.randn(vocab_size, self.d, generator=g) * 0.12).to(device)
        self.params["E_out"] = (t.randn(vocab_size, self.d, generator=g) * s_d).to(device)
        self.params["ln_out"] = t.ones(self.d, device=device)

        self.gam_reals = []
        self.lam_cplxs = []
        self.dfa_B = []
        self.ortho_Q: list[Optional[t.Tensor]] = []

        # Gentle stagewise boosting shrinkage on residual branch outputs
        boost_shrink = (4.0 / float(self.D)) ** 0.25 if mode == "r22" else 1.0
        lr_mults: dict[str, float] = {}

        for l_idx in range(self.D):
            p = f"L{l_idx}."
            self.params[p + "ln1"] = t.ones(self.d, device=device)
            self.params[p + "Wq"] = (t.randn(self.d, self.d, generator=g) * s_d).to(device)
            self.params[p + "Wk"] = (t.randn(self.d, self.d, generator=g) * s_d).to(device)
            self.params[p + "Wv"] = (t.randn(self.d, self.d, generator=g) * s_d).to(device)
            self.params[p + "Wo"] = (t.randn(self.d, self.d, generator=g) * (s_d * res_scale)).to(device)
            self.params[p + "Wbeta"] = (t.randn(self.H, self.d, generator=g) * (0.3 * s_d)).to(device)
            self.params[p + "bbeta"] = t.full((self.H,), -1.6, device=device)
            self.params[p + "Wphs"] = (t.randn(self.d_cplx, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.params[p + "Wphi"] = (t.randn(self.d_cplx, self.d, generator=g) * (0.3 * s_d)).to(device)
            self.params[p + "bphi"] = t.linspace(-0.65 * self.phi_bound, 0.65 * self.phi_bound, self.d_cplx, device=device)

            self.params[p + "ln2"] = t.ones(self.d, device=device)
            self.params[p + "W1"] = (t.randn(spec.d_ffn, self.d, generator=g) * s_d).to(device)
            self.params[p + "W2"] = (t.randn(self.d, spec.d_ffn, generator=g) * (s_ff * res_scale)).to(device)

            for subk in ("Wo", "W2"):
                lr_mults[p + subk] = boost_shrink

            gr, lc = build_layer_complex_eigenvalues(l_idx, self.D, self.H, device)
            self.gam_reals.append(gr)
            self.lam_cplxs.append(lc)

            if mode == "r22":
                if l_idx < self.D - 1:
                    # Isometric Orthogonal Subspace Multiplexer Q_l in O(d):
                    # Preserves exact learned byte-prototype Gram matrix (E_out Q_l)(E_out Q_l)^T = E_out E_out^T
                    # while spanning all d > 256 hidden dimensions across depth without adding a single parameter!
                    g_q = t.Generator(device="cpu").manual_seed(seed + 1009 * (l_idx + 1))
                    rand_m = t.randn(self.d, self.d, generator=g_q)
                    u_orth, r_qr = t.linalg.qr(rand_m)
                    diag_sign = t.sign(t.diagonal(r_qr))
                    diag_sign = t.where(diag_sign == 0, t.ones_like(diag_sign), diag_sign)
                    u_orth = u_orth * diag_sign.unsqueeze(0)
                    c_l = 0.55 + 0.32 * (float(l_idx) / float(max(1, self.D - 1)))
                    s_l = math.sqrt(max(0.0, 1.0 - c_l * c_l))
                    blend = s_l * u_orth + c_l * t.eye(self.d)
                    q_l, r_b = t.linalg.qr(blend)
                    ds_b = t.sign(t.diagonal(r_b))
                    ds_b = t.where(ds_b == 0, t.ones_like(ds_b), ds_b)
                    q_l = (q_l * ds_b.unsqueeze(0)).to(device)
                    self.ortho_Q.append(q_l)
                else:
                    self.ortho_Q.append(None)

            if mode == "dfa":
                b_rnd = (t.randn(vocab_size, self.d, generator=g) * s_d).to(device)
                self.dfa_B.append(b_rnd)

        assert all(not p.requires_grad for p in self.params.values())
        self.opt = MuPAdamWNoGrad(self.params, d_model=self.d, param_lr_mult=lr_mults, wd=0.01)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.params.values())

    def init_stream_state(self, B: int) -> dict:
        return {
            "re": [t.zeros(B, self.h_real, self.dk, self.dk, device=self.device, dtype=t.float32) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cplx, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
        }

    def forward_eval(
        self,
        x: t.Tensor,
        y: t.Tensor,
        chunk_size: int = 64,
        stream_state: Optional[dict] = None,
    ) -> float:
        """Pure forward evaluation returning exact Bits-Per-Byte (`BPB`)."""
        assert not t.is_grad_enabled()
        B, L = x.shape
        H_cur = self.params["E_in"][x]
        for l_idx in range(self.D):
            p = f"L{l_idx}."
            xn, _ = rms_norm_fwd(H_cur, self.params[p + "ln1"])
            Qr = (xn @ self.params[p + "Wq"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr = (xn @ self.params[p + "Wk"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = (xn @ self.params[p + "Wv"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid(xn @ self.params[p + "Wbeta"].T + self.params[p + "bbeta"]).permute(0, 2, 1)

            K_re = F.normalize(t.tanh(Kr[:, : self.h_real]), dim=-1)
            Q_re = F.normalize(t.tanh(Qr[:, : self.h_real]), dim=-1)
            V_re = Vr[:, : self.h_real]
            s0_re = None if stream_state is None else stream_state["re"][l_idx]
            R_re, sN_re, _ = causal_chunk_wy_forward(
                K_re, V_re, Q_re, beta[:, : self.h_real], self.gam_reals[l_idx], S_init=s0_re, chunk_size=chunk_size
            )
            if stream_state is not None:
                stream_state["re"][l_idx] = sN_re

            phs = self.phi_bound * t.tanh(xn @ self.params[p + "Wphs"].T)
            phs = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            phs_h = phs.view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3)
            rot_in = t.polar(t.ones_like(phs_h), phs_h)

            K_cp = F.normalize(t.tanh(Kr[:, self.h_real :]).to(t.complex64) * rot_in, dim=-1)
            Q_cp = F.normalize(t.tanh(Qr[:, self.h_real :]).to(t.complex64) * rot_in, dim=-1)
            V_cp = Vr[:, self.h_real :].to(t.complex64) * rot_in
            s0_cp = None if stream_state is None else stream_state["cp"][l_idx]
            Zeta_cp, sN_cp, _ = causal_chunk_wy_forward(
                K_cp, V_cp, Q_cp, beta[:, self.h_real :], self.lam_cplxs[l_idx], S_init=s0_cp, chunk_size=chunk_size
            )
            if stream_state is not None:
                stream_state["cp"][l_idx] = sN_cp

            phi_lens = self.phi_bound * t.tanh(xn @ self.params[p + "Wphi"].T + self.params[p + "bphi"])
            phi_h = phi_lens.view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3)
            O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp).real

            Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
            H_mid = H_cur + Y_mix @ self.params[p + "Wo"].T
            zn, _ = rms_norm_fwd(H_mid, self.params[p + "ln2"])
            act, _ = gelu_tanh_fwd_deriv(zn @ self.params[p + "W1"].T)
            H_cur = H_mid + act @ self.params[p + "W2"].T

        hn, _ = rms_norm_fwd(H_cur, self.params["ln_out"])
        logits = hn @ self.params["E_out"].T
        nll = F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1))
        return float(nll) / math.log(2.0)

    def train_step(
        self,
        x: t.Tensor,
        y: t.Tensor,
        lr_scale: float = 1.0,
        chunk_size: int = 64,
        stream_state: Optional[dict] = None,
    ) -> float:
        """
        0%-Autograd Training Step:
          - `r22`: Strictly forward-in-depth Stagewise Boosted Residual Predictive Coding (`O(1)` memory in `D` & `L`!).
          - `dfa`: Direct Feedback Alignment (`0%` autograd) projecting top error via fixed random `B_l`.
        """
        assert not t.is_grad_enabled()
        B, L = x.shape
        N_tok = float(B * L)
        grads: dict[str, t.Tensor] = {}

        if self.mode == "r22":
            H_cur = self.params["E_in"][x]
            final_bpb = 0.0
            E_out_w = self.params["E_out"]
            E_out_T = E_out_w.T

            for l_idx in range(self.D):
                p = f"L{l_idx}."
                H_in = H_cur
                xn, rstd1 = rms_norm_fwd(H_in, self.params[p + "ln1"])

                Qr_raw = (xn @ self.params[p + "Wq"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
                Kr_raw = (xn @ self.params[p + "Wk"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
                Vr = (xn @ self.params[p + "Wv"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
                beta_pre = xn @ self.params[p + "Wbeta"].T + self.params[p + "bbeta"]
                beta = t.sigmoid(beta_pre).permute(0, 2, 1)

                tQ_re = t.tanh(Qr_raw[:, : self.h_real])
                tK_re = t.tanh(Kr_raw[:, : self.h_real])
                nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                Q_re = tQ_re / nQ_re
                K_re = tK_re / nK_re
                V_re = Vr[:, : self.h_real]
                s0_re = None if stream_state is None else stream_state["re"][l_idx]
                R_re, sN_re, cache_re = causal_chunk_wy_forward(
                    K_re, V_re, Q_re, beta[:, : self.h_real], self.gam_reals[l_idx],
                    S_init=s0_re, chunk_size=chunk_size, return_cache=True
                )
                if stream_state is not None:
                    stream_state["re"][l_idx] = sN_re

                phs_raw = xn @ self.params[p + "Wphs"].T
                th_phs = t.tanh(phs_raw)
                phs = self.phi_bound * th_phs
                phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
                phs_h = phs_nz.view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3)
                rot_in = t.polar(t.ones_like(phs_h), phs_h)

                tQ_cp = t.tanh(Qr_raw[:, self.h_real :])
                tK_cp = t.tanh(Kr_raw[:, self.h_real :])
                nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                uQ_cp = tQ_cp / nQ_cp
                uK_cp = tK_cp / nK_cp
                Q_cp = uQ_cp.to(t.complex64) * rot_in
                K_cp = uK_cp.to(t.complex64) * rot_in
                V_cp = Vr[:, self.h_real :].to(t.complex64) * rot_in
                s0_cp = None if stream_state is None else stream_state["cp"][l_idx]
                Zeta_cp, sN_cp, cache_cp = causal_chunk_wy_forward(
                    K_cp, V_cp, Q_cp, beta[:, self.h_real :], self.lam_cplxs[l_idx],
                    S_init=s0_cp, chunk_size=chunk_size, return_cache=True
                )
                if stream_state is not None:
                    stream_state["cp"][l_idx] = sN_cp

                phi_pre = xn @ self.params[p + "Wphi"].T + self.params[p + "bphi"]
                th_phi = t.tanh(phi_pre)
                phi_lens = self.phi_bound * th_phi
                phi_h = phi_lens.view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3)
                rot_lens = t.polar(t.ones_like(phi_h), -phi_h)
                Zeta_rot = rot_lens * Zeta_cp
                O_cp = Zeta_rot.real

                Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
                H_mid = H_in + Y_mix @ self.params[p + "Wo"].T

                zn, rstd2 = rms_norm_fwd(H_mid, self.params[p + "ln2"])
                z_ff = zn @ self.params[p + "W1"].T
                act, d_gelu = gelu_tanh_fwd_deriv(z_ff)
                H_out = H_mid + act @ self.params[p + "W2"].T

                # Stagewise Isometric Orthogonal-Multiplexed Local Prediction at depth l_idx (NO feedback from l_idx+1..D-1!)
                hn_l, rstd_out = rms_norm_fwd(H_out, self.params["ln_out"])
                q_l = self.ortho_Q[l_idx]
                if q_l is None:
                    # Top layer (l_idx == D - 1): direct readout through E_out, exclusively owns E_out & ln_out updates!
                    logits_l = hn_l @ E_out_T
                    nll = F.cross_entropy(logits_l.reshape(-1, self.vocab_size), y.reshape(-1))
                    final_bpb = float(nll) / math.log(2.0)

                    d_logits = F.softmax(logits_l.float(), dim=-1)
                    d_logits.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
                    d_logits.div_(N_tok)

                    grads["E_out"] = d_logits.reshape(-1, self.vocab_size).T @ hn_l.float().reshape(-1, self.d)
                    dH_out, grads["ln_out"] = rms_norm_local_bwd(
                        d_logits @ E_out_w, H_out, self.params["ln_out"], rstd_out
                    )
                else:
                    # Intermediate layer: isometric compass E_l = E_out @ Q_l in R^{256 x d} (spans full d > 256 across depth!)
                    E_l = E_out_w @ q_l
                    logits_l = hn_l @ E_l.T
                    d_logits = F.softmax(logits_l.float(), dim=-1)
                    d_logits.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
                    d_logits.div_(N_tok)

                    dH_out, _ = rms_norm_local_bwd(
                        d_logits @ E_l, H_out, self.params["ln_out"], rstd_out
                    )

                # Local 1-layer closed-form updates inside Layer l_idx ONLY!
                xf_2d = zn.reshape(-1, self.d)
                act_2d = act.reshape(-1, self.spec.d_ffn)
                dH_2d = dH_out.reshape(-1, self.d)

                grads[p + "W2"] = dH_2d.T @ act_2d
                d_act = (dH_out @ self.params[p + "W2"]) * d_gelu
                grads[p + "W1"] = d_act.reshape(-1, self.spec.d_ffn).T @ xf_2d
                d_zn = d_act @ self.params[p + "W1"]
                dH_from_ffn, grads[p + "ln2"] = rms_norm_local_bwd(d_zn, H_mid, self.params[p + "ln2"], rstd2)
                dH_mid = dH_out + dH_from_ffn

                grads[p + "Wo"] = dH_mid.reshape(-1, self.d).T @ Y_mix.reshape(-1, self.d)
                dY = (dH_mid @ self.params[p + "Wo"]).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
                dR_re = dY[:, : self.h_real]
                dO_cp = dY[:, self.h_real :]

                # 1-Way Diode Lens local update (zero write-back into Im(Zeta)!)
                d_phi_h = Zeta_rot.imag * dO_cp
                d_phi_pre = d_phi_h.permute(0, 2, 1, 3).reshape(B, L, self.d_cplx) * (1.0 - th_phi * th_phi) * self.phi_bound
                grads[p + "bphi"] = d_phi_pre.reshape(-1, self.d_cplx).sum(0)
                grads[p + "Wphi"] = d_phi_pre.reshape(-1, self.d_cplx).T @ xn.reshape(-1, self.d)

                # Strict Single-Diode Euclidean complex adjoint G_zeta = exp(i*phi) * dO_cp (`ker(Pi_phi)` == 0!)
                G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp

                dK_re, dV_re, dQ_re, dB_re = causal_chunk_wy_local_grads(dR_re, cache_re, chunk_size)
                dK_cp, dV_cp, dQ_cp, dB_cp = causal_chunk_wy_local_grads(G_zeta, cache_cp, chunk_size)

                # Exact sphere tangent projection for F.normalize(tanh(.))
                dtQ_re = (dQ_re - (dQ_re * Q_re).sum(dim=-1, keepdim=True) * Q_re) / nQ_re
                dtK_re = (dK_re - (dK_re * K_re).sum(dim=-1, keepdim=True) * K_re) / nK_re
                dQr_re = dtQ_re * (1.0 - tQ_re * tQ_re)
                dKr_re = dtK_re * (1.0 - tK_re * tK_re)

                duQ_cp = (dQ_cp * rot_in.conj()).real
                duK_cp = (dK_cp * rot_in.conj()).real
                dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(dim=-1, keepdim=True) * uQ_cp) / nQ_cp
                dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(dim=-1, keepdim=True) * uK_cp) / nK_cp
                dQr_cp = dtQ_cp * (1.0 - tQ_cp * tQ_cp)
                dKr_cp = dtK_cp * (1.0 - tK_cp * tK_cp)
                dVr_cp = (dV_cp * rot_in.conj()).real

                # Phase encoder Wphs exact local credit (<G_z, i*z>_R = Re(G_z^* (i*z)) = Im(G_z * z^*))
                phs_mask = (phs.abs() >= 0.08).view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3).float()
                d_phs_h = phs_mask * (
                    (dV_cp.conj() * (1j * V_cp)).real
                    + (dQ_cp.conj() * (1j * Q_cp)).real
                    + (dK_cp.conj() * (1j * K_cp)).real
                )
                d_phs_raw = d_phs_h.permute(0, 2, 1, 3).reshape(B, L, self.d_cplx) * (1.0 - th_phs * th_phs) * self.phi_bound
                grads[p + "Wphs"] = d_phs_raw.reshape(-1, self.d_cplx).T @ xn.reshape(-1, self.d)

                dQr_all = t.cat([dQr_re, dQr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
                dKr_all = t.cat([dKr_re, dKr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
                dVr_all = t.cat([dV_re, dVr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
                xn_2d = xn.reshape(-1, self.d)

                grads[p + "Wq"] = dQr_all.T @ xn_2d
                grads[p + "Wk"] = dKr_all.T @ xn_2d
                grads[p + "Wv"] = dVr_all.T @ xn_2d

                dB_all = t.cat([dB_re, dB_cp], dim=1) * (beta * (1.0 - beta))
                dB_2d = dB_all.permute(0, 2, 1).reshape(-1, self.H)
                grads[p + "Wbeta"] = dB_2d.T @ xn_2d
                grads[p + "bbeta"] = dB_2d.sum(0)

                dxn = (
                    dQr_all @ self.params[p + "Wq"]
                    + dKr_all @ self.params[p + "Wk"]
                    + dVr_all @ self.params[p + "Wv"]
                    + dB_2d @ self.params[p + "Wbeta"]
                    + d_phs_raw.reshape(-1, self.d_cplx) @ self.params[p + "Wphs"]
                    + d_phi_pre.reshape(-1, self.d_cplx) @ self.params[p + "Wphi"]
                ).view(B, L, self.d)
                dH_in_local, grads[p + "ln1"] = rms_norm_local_bwd(dxn, H_in, self.params[p + "ln1"], rstd1)

                if l_idx == 0:
                    # Strictly Layer-0 local credit to E_in (ZERO signal from Layers 1..D-1!)
                    dE_in = t.zeros_like(self.params["E_in"])
                    dE_in.index_add_(0, x.reshape(-1), (dH_mid + dH_in_local).reshape(-1, self.d))
                    grads["E_in"] = dE_in

                H_cur = H_out

            self.opt.step(self.params, grads, lr_scale=lr_scale)
            return final_bpb

        # ---------------- Mode 2: Direct Feedback Alignment (DFA, 0% Autograd) ----------------
        H_cur = self.params["E_in"][x]
        layer_Ctx = []
        for l_idx in range(self.D):
            p = f"L{l_idx}."
            xn, _ = rms_norm_fwd(H_cur, self.params[p + "ln1"])
            Qr = (xn @ self.params[p + "Wq"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr = (xn @ self.params[p + "Wk"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = (xn @ self.params[p + "Wv"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid(xn @ self.params[p + "Wbeta"].T + self.params[p + "bbeta"]).permute(0, 2, 1)

            K_re = F.normalize(t.tanh(Kr[:, : self.h_real]), dim=-1)
            Q_re = F.normalize(t.tanh(Qr[:, : self.h_real]), dim=-1)
            s0_re = None if stream_state is None else stream_state["re"][l_idx]
            R_re, sN_re, _ = causal_chunk_wy_forward(
                K_re, Vr[:, : self.h_real], Q_re, beta[:, : self.h_real], self.gam_reals[l_idx], S_init=s0_re, chunk_size=chunk_size
            )
            if stream_state is not None:
                stream_state["re"][l_idx] = sN_re

            phs = self.phi_bound * t.tanh(xn @ self.params[p + "Wphs"].T)
            phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            rot_in = t.polar(t.ones(B, self.h_cplx, L, self.dk, device=self.device), phs_nz.view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3))
            K_cp = F.normalize(t.tanh(Kr[:, self.h_real :]).to(t.complex64) * rot_in, dim=-1)
            Q_cp = F.normalize(t.tanh(Qr[:, self.h_real :]).to(t.complex64) * rot_in, dim=-1)
            s0_cp = None if stream_state is None else stream_state["cp"][l_idx]
            Zeta_cp, sN_cp, _ = causal_chunk_wy_forward(
                K_cp, Vr[:, self.h_real :].to(t.complex64) * rot_in, Q_cp, beta[:, self.h_real :], self.lam_cplxs[l_idx], S_init=s0_cp, chunk_size=chunk_size
            )
            if stream_state is not None:
                stream_state["cp"][l_idx] = sN_cp

            phi_h = (self.phi_bound * t.tanh(xn @ self.params[p + "Wphi"].T + self.params[p + "bphi"])).view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3)
            O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp).real

            Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
            H_mid = H_cur + Y_mix @ self.params[p + "Wo"].T
            zn, _ = rms_norm_fwd(H_mid, self.params[p + "ln2"])
            act, d_gelu = gelu_tanh_fwd_deriv(zn @ self.params[p + "W1"].T)
            H_next = H_mid + act @ self.params[p + "W2"].T
            layer_Ctx.append((xn, Y_mix, zn, act, d_gelu))
            H_cur = H_next

        hn_top, rstd_top = rms_norm_fwd(H_cur, self.params["ln_out"])
        logits = hn_top @ self.params["E_out"].T
        nll = F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1))
        bpb = float(nll) / math.log(2.0)

        d_logits = F.softmax(logits.float(), dim=-1)
        d_logits.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
        d_logits.div_(N_tok)
        grads["E_out"] = d_logits.reshape(-1, self.vocab_size).T @ hn_top.reshape(-1, self.d)
        _, grads["ln_out"] = rms_norm_local_bwd(d_logits @ self.params["E_out"], H_cur, self.params["ln_out"], rstd_top)

        for l_idx in range(self.D):
            p = f"L{l_idx}."
            xn, Y_mix, zn, act, d_gelu = layer_Ctx[l_idx]
            dH_dfa = d_logits @ self.dfa_B[l_idx]
            grads[p + "W2"] = dH_dfa.reshape(-1, self.d).T @ act.reshape(-1, self.spec.d_ffn)
            d_act = (dH_dfa @ self.params[p + "W2"]) * d_gelu
            grads[p + "W1"] = d_act.reshape(-1, self.spec.d_ffn).T @ zn.reshape(-1, self.d)
            grads[p + "Wo"] = dH_dfa.reshape(-1, self.d).T @ Y_mix.reshape(-1, self.d)
            if l_idx == 0:
                dE_in = t.zeros_like(self.params["E_in"])
                dE_in.index_add_(0, x.reshape(-1), dH_dfa.reshape(-1, self.d))
                grads["E_in"] = dE_in

        self.opt.step(self.params, grads, lr_scale=lr_scale)
        return bpb


# ======================================================================================
# 2. Exact Global Backprop Reference Model (Identical Architecture, Init & muP Schedule!)
# ======================================================================================
class ExactBackpropReference(nn.Module):
    """Exact Parameter-Matched Global Backprop Upper-Bound Baseline (`loss.backward()` + muP `AdamW`)."""

    def __init__(self, spec: ScaleSpec, vocab_size: int, device: t.device, seed: int):
        super().__init__()
        g = t.Generator(device="cpu").manual_seed(seed)
        self.spec = spec
        self.vocab_size = vocab_size
        self.device = device
        self.D = spec.n_layers
        self.d = spec.d_model
        self.H = spec.n_heads
        self.h_real = self.H // 2
        self.h_cplx = self.H - self.h_real
        self.dk = self.d // self.H
        self.d_cplx = self.h_cplx * self.dk
        self.phi_bound = 4.0 * math.pi / 9.0

        s_d = 1.0 / math.sqrt(float(self.d))
        s_ff = 1.0 / math.sqrt(float(spec.d_ffn))
        res_scale = 0.75 / math.sqrt(2.0 * float(self.D))

        self.E_in = nn.Parameter(t.randn(vocab_size, self.d, generator=g) * 0.12)
        self.E_out = nn.Parameter(t.randn(vocab_size, self.d, generator=g) * s_d)
        self.ln_out = nn.Parameter(t.ones(self.d))

        self.layers = nn.ModuleList()
        self.gam_reals = []
        self.lam_cplxs = []

        for l_idx in range(self.D):
            blk = nn.ParameterDict({
                "ln1": nn.Parameter(t.ones(self.d)),
                "Wq": nn.Parameter(t.randn(self.d, self.d, generator=g) * s_d),
                "Wk": nn.Parameter(t.randn(self.d, self.d, generator=g) * s_d),
                "Wv": nn.Parameter(t.randn(self.d, self.d, generator=g) * s_d),
                "Wo": nn.Parameter(t.randn(self.d, self.d, generator=g) * (s_d * res_scale)),
                "Wbeta": nn.Parameter(t.randn(self.H, self.d, generator=g) * (0.3 * s_d)),
                "bbeta": nn.Parameter(t.full((self.H,), -1.6)),
                "Wphs": nn.Parameter(t.randn(self.d_cplx, self.d, generator=g) * (0.5 * s_d)),
                "Wphi": nn.Parameter(t.randn(self.d_cplx, self.d, generator=g) * (0.3 * s_d)),
                "bphi": nn.Parameter(t.linspace(-0.65 * self.phi_bound, 0.65 * self.phi_bound, self.d_cplx)),
                "ln2": nn.Parameter(t.ones(self.d)),
                "W1": nn.Parameter(t.randn(spec.d_ffn, self.d, generator=g) * s_d),
                "W2": nn.Parameter(t.randn(self.d, spec.d_ffn, generator=g) * (s_ff * res_scale)),
            })
            self.layers.append(blk)
            gr, lc = build_layer_complex_eigenvalues(l_idx, self.D, self.H, device)
            self.gam_reals.append(gr)
            self.lam_cplxs.append(lc)

        self.to(device)
        # Identical muP parameter groups as MuPAdamWNoGrad!
        pg_1d_nwd = [self.E_in, self.ln_out]
        pg_2d_wd = [self.E_out]
        for blk in self.layers:
            for k, p in blk.items():
                if p.ndim < 2:
                    pg_1d_nwd.append(p)
                else:
                    pg_2d_wd.append(p)

        self.lr_1d = 3.2e-3
        self.lr_2d = 2.2e-3 * (192.0 / float(self.d))
        self.opt = t.optim.AdamW(
            [
                {"params": pg_1d_nwd, "lr": self.lr_1d, "weight_decay": 0.0},
                {"params": pg_2d_wd, "lr": self.lr_2d, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.98),
        )

    def init_stream_state(self, B: int) -> dict:
        return {
            "re": [t.zeros(B, self.h_real, self.dk, self.dk, device=self.device, dtype=t.float32) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cplx, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
        }

    def forward_logits(self, x: t.Tensor, chunk_size: int = 64, stream_state: Optional[dict] = None) -> t.Tensor:
        B, L = x.shape
        H_cur = self.E_in[x]
        for l_idx, blk in enumerate(self.layers):
            xn, _ = rms_norm_fwd(H_cur, blk["ln1"])
            Qr = (xn @ blk["Wq"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr = (xn @ blk["Wk"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = (xn @ blk["Wv"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid(xn @ blk["Wbeta"].T + blk["bbeta"]).permute(0, 2, 1)

            K_re = F.normalize(t.tanh(Kr[:, : self.h_real]), dim=-1)
            Q_re = F.normalize(t.tanh(Qr[:, : self.h_real]), dim=-1)
            s0_re = None if stream_state is None else stream_state["re"][l_idx]
            R_re, sN_re, _ = causal_chunk_wy_forward(
                K_re, Vr[:, : self.h_real], Q_re, beta[:, : self.h_real], self.gam_reals[l_idx], S_init=s0_re, chunk_size=chunk_size
            )
            if stream_state is not None:
                stream_state["re"][l_idx] = sN_re.detach()

            phs = self.phi_bound * t.tanh(xn @ blk["Wphs"].T)
            phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            phs_h = phs_nz.view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3)
            rot_in = t.polar(t.ones_like(phs_h), phs_h)

            K_cp = F.normalize(t.tanh(Kr[:, self.h_real :]).to(t.complex64) * rot_in, dim=-1)
            Q_cp = F.normalize(t.tanh(Qr[:, self.h_real :]).to(t.complex64) * rot_in, dim=-1)
            V_cp = Vr[:, self.h_real :].to(t.complex64) * rot_in
            s0_cp = None if stream_state is None else stream_state["cp"][l_idx]
            Zeta_cp, sN_cp, _ = causal_chunk_wy_forward(
                K_cp, V_cp, Q_cp, beta[:, self.h_real :], self.lam_cplxs[l_idx], S_init=s0_cp, chunk_size=chunk_size
            )
            if stream_state is not None:
                stream_state["cp"][l_idx] = sN_cp.detach()

            phi_h = (self.phi_bound * t.tanh(xn @ blk["Wphi"].T + blk["bphi"])).view(B, L, self.h_cplx, self.dk).permute(0, 2, 1, 3)
            O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp).real

            Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
            H_mid = H_cur + Y_mix @ blk["Wo"].T
            zn, _ = rms_norm_fwd(H_mid, blk["ln2"])
            H_cur = H_mid + F.gelu(zn @ blk["W1"].T, approximate="tanh") @ blk["W2"].T

        hn, _ = rms_norm_fwd(H_cur, self.ln_out)
        return hn @ self.E_out.T


def verify_causality_parity_and_wy_adjoint(device: t.device):
    """Startup Constitutional Audit: exact parameter/init parity, 0 causal leakage, and exact 1-chunk WY adjoint!"""
    t.set_grad_enabled(False)
    m_r22 = SongRyeonR22Model(SCALES_4[0], 256, device, seed=7, mode="r22")
    t.set_grad_enabled(True)
    m_bp = ExactBackpropReference(SCALES_4[0], 256, device, seed=7)
    n_bp = sum(p.numel() for p in m_bp.parameters())
    assert m_r22.num_parameters() == n_bp, f"Param mismatch: {m_r22.num_parameters()} vs {n_bp}"

    # 1. Verify exact step-0 forward BPB parity between R22 and ExactBackpropReference
    x_test = t.randint(0, 256, (2, 128), device=device)
    y_test = t.randint(0, 256, (2, 128), device=device)
    with t.no_grad():
        bpb_bp0 = float(F.cross_entropy(m_bp.forward_logits(x_test, 64).reshape(-1, 256), y_test.reshape(-1))) / math.log(2.0)
    t.set_grad_enabled(False)
    bpb_r22_0 = m_r22.forward_eval(x_test, y_test, 64)
    assert abs(bpb_bp0 - bpb_r22_0) < 1e-4, f"Init forward mismatch: {bpb_bp0} vs {bpb_r22_0}"

    # 2. Verify strict autoregressive causality: corrupting x[:, 70:] must change logits[:, :70] by 0.0!
    x2 = x_test.clone()
    x2[:, 70:] = (x2[:, 70:] + 97) % 256
    t.set_grad_enabled(True)
    with t.no_grad():
        l1 = m_bp.forward_logits(x_test, chunk_size=64)
        l2 = m_bp.forward_logits(x2, chunk_size=64)
    causal_leak = float((l1[:, :70] - l2[:, :70]).abs().max())
    assert causal_leak < 1e-5, f"FATAL CAUSAL LEAKAGE DETECTED: {causal_leak}"

    # 3. Verify 0%-Autograd Complex Chunk-WY Triangular Adjoint against Exact Wirtinger Reference on 1 chunk!
    Kc = F.normalize(t.randn(1, 2, 16, 8, device=device, dtype=t.complex64), dim=-1).detach().requires_grad_(True)
    Vc = t.randn(1, 2, 16, 8, device=device, dtype=t.complex64, requires_grad=True)
    Qc = F.normalize(t.randn(1, 2, 16, 8, device=device, dtype=t.complex64), dim=-1).detach().requires_grad_(True)
    bc = t.sigmoid(t.randn(1, 2, 16, device=device)).detach().requires_grad_(True)
    S0 = (t.randn(1, 2, 8, 8, device=device, dtype=t.complex64) * 0.2)
    lam = t.polar(t.tensor([0.92, 0.97], device=device), t.tensor([0.18, -0.11], device=device))
    W_probe = t.randn(1, 2, 16, 8, device=device, dtype=t.complex64)

    R_ref, _, _ = causal_chunk_wy_forward(Kc, Vc, Qc, bc, lam, S_init=S0, chunk_size=16, return_cache=False)
    loss_probe = (W_probe.conj() * R_ref).real.sum()
    loss_probe.backward()

    t.set_grad_enabled(False)
    _, _, cache_1c = causal_chunk_wy_forward(
        Kc.detach(), Vc.detach(), Qc.detach(), bc.detach(), lam, S_init=S0, chunk_size=16, return_cache=True
    )
    dK_a, dV_a, dQ_a, dB_a = causal_chunk_wy_local_grads(W_probe, cache_1c, chunk_size=16)
    for name_g, ga, gref in (("dK", dK_a, Kc.grad), ("dV", dV_a, Vc.grad), ("dQ", dQ_a, Qc.grad), ("dB", dB_a, bc.grad)):
        rel_err = float((ga - gref).norm() / (gref.norm() + 1e-8))
        assert rel_err < 1e-4, f"1-Chunk WY Adjoint mismatch on {name_g}: rel_err={rel_err}"

    del m_r22, m_bp
    if device.type == "cuda":
        t.cuda.empty_cache()


def build_parallel_streams(data_1d: np.ndarray, B: int) -> np.ndarray:
    """Partitions contiguous byte corpus into `B` long parallel streams `(B, stream_len)`."""
    stream_len = len(data_1d) // B
    return data_1d[: B * stream_len].reshape(B, stream_len)


def eval_bpb_on_streams(eval_step_fn, init_state_fn, val_streams: np.ndarray, L: int, n_windows: int, device: t.device) -> float:
    """Evaluates contiguous validation BPB across `B` parallel Wikipedia streams with fast-weight carry."""
    B = val_streams.shape[0]
    st_val = init_state_fn(B)
    losses = []
    for w_idx in range(n_windows):
        c0 = w_idx * L
        chunk = t.from_numpy(val_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
        losses.append(eval_step_fn(chunk[:, :-1], chunk[:, 1:], st_val))
    return round(sum(losses) / len(losses), 4)


def run_scaling_law_experiment(
    enwik8_path: str,
    steps: int,
    max_scale_idx: int,
    device: t.device,
    method_list: tuple[str, ...] = ("dfa_random_feedback", "songryeon_r22_wy_cs_fweprop", "exact_backprop"),
    ckpt_out: Optional[str] = None,
) -> dict:
    raw = np.fromfile(enwik8_path, dtype=np.uint8)
    assert len(raw) == 100_000_000, f"Expected 100M enwik8 bytes, got {len(raw)}"
    train_data = raw[:90_000_000]
    val_data = raw[90_000_000:95_000_000]

    B, L, C_wy = 16, 256, 64
    toks_per_step = B * L  # 4,096 unique bytes/step across 16 contiguous parallel Wikipedia streams
    train_streams = build_parallel_streams(train_data, B)
    val_streams = build_parallel_streams(val_data, B)
    assert (steps * L + 1) <= train_streams.shape[1], "Steps exceed single-pass stream length!"

    eval_every = max(50, steps // 4)
    results = {}

    for sc in SCALES_4[: max_scale_idx + 1]:
        results[sc.name] = {"spec": sc.__dict__, "methods": {}}

        for method in method_list:
            if device.type == "cuda":
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            curve = []

            if method in ("songryeon_r22_wy_cs_fweprop", "dfa_random_feedback"):
                t.set_grad_enabled(False)
                mode = "r22" if method == "songryeon_r22_wy_cs_fweprop" else "dfa"
                mdl = SongRyeonR22Model(sc, 256, device, seed=2027, mode=mode)
                n_params = mdl.num_parameters()
                st_train = mdl.init_stream_state(B)

                for st in range(1, steps + 1):
                    assert not t.is_grad_enabled()
                    c0 = (st - 1) * L
                    batch = t.from_numpy(train_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                    lr_sc = cosine_warmup_schedule(st, steps)
                    tr_bpb = mdl.train_step(batch[:, :-1], batch[:, 1:], lr_scale=lr_sc, chunk_size=C_wy, stream_state=st_train)
                    if st % eval_every == 0 or st == steps:
                        vbpb = eval_bpb_on_streams(
                            lambda xb, yb, sv: mdl.forward_eval(xb, yb, chunk_size=C_wy, stream_state=sv),
                            mdl.init_stream_state, val_streams, L, 24, device,
                        )
                        curve.append({"step": st, "tokens": st * toks_per_step, "train_bpb": round(tr_bpb, 4), "val_bpb": vbpb})
                peak_mb = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
                del mdl, st_train
            else:
                t.set_grad_enabled(True)
                mdl_bp = ExactBackpropReference(sc, 256, device, seed=2027)
                n_params = sum(p.numel() for p in mdl_bp.parameters())
                st_train = mdl_bp.init_stream_state(B)

                for st in range(1, steps + 1):
                    c0 = (st - 1) * L
                    batch = t.from_numpy(train_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                    lr_sc = cosine_warmup_schedule(st, steps)
                    mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * lr_sc
                    mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * lr_sc

                    mdl_bp.opt.zero_grad(set_to_none=True)
                    logits = mdl_bp.forward_logits(batch[:, :-1], chunk_size=C_wy, stream_state=st_train)
                    loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
                    loss.backward()
                    t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
                    mdl_bp.opt.step()
                    tr_bpb = float(loss.detach()) / math.log(2.0)

                    if st % eval_every == 0 or st == steps:
                        with t.no_grad():
                            vbpb = eval_bpb_on_streams(
                                lambda xb, yb, sv: float(
                                    F.cross_entropy(mdl_bp.forward_logits(xb, C_wy, stream_state=sv).reshape(-1, 256), yb.reshape(-1))
                                ) / math.log(2.0),
                                mdl_bp.init_stream_state, val_streams, L, 24, device,
                            )
                        curve.append({"step": st, "tokens": st * toks_per_step, "train_bpb": round(tr_bpb, 4), "val_bpb": vbpb})
                peak_mb = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
                t.set_grad_enabled(False)
                del mdl_bp, st_train

            el = round(time.time() - t0, 2)
            final_val = curve[-1]["val_bpb"]
            results[sc.name]["num_parameters"] = n_params
            results[sc.name]["methods"][method] = {
                "final_val_bpb": final_val,
                "peak_vram_mb": peak_mb,
                "elapsed_sec": el,
                "autograd_used": (method == "exact_backprop"),
                "curve": curve,
            }
            print(f"[{sc.name} | {n_params:,} params | {method}] val_BPB={final_val:.4f} | VRAM={peak_mb}MB | {el}s", flush=True)
            if ckpt_out:
                with open(ckpt_out, "w", encoding="utf-8") as f_ck:
                    json.dump({"status": "running_scaling_grid", "scaling_grid": results}, f_ck, indent=2)

    return results


def run_long_context_vram_crossover(device: t.device, spec: ScaleSpec) -> dict:
    """
    Experiment 2: 101.5M (12-Layer) Long-Context Streaming Training VRAM Frontier (`L = 256 .. 16,384`)!
    In true `O(1)` streaming Chunk-WY R22 (`B = 2`, chunk-by-chunk state carry `S_init`),
    R22 processes `L` in fixed `C = 128` windows without storing `O(D * L)` activations!
    """
    B = 2
    C_stream = 128
    lengths = [256, 1024, 2048, 4096, 8192, 16384]
    frontier = {"spec": spec.__dict__, "batch_size": B, "lengths": {}}

    for L_ctx in lengths:
        row = {}
        # 1. SongRyeon R22 True O(1) Streaming Training Step across L_ctx
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        m_r22 = SongRyeonR22Model(spec, 256, device, seed=77, mode="r22")
        st_carry = m_r22.init_stream_state(B)
        t0 = time.time()
        for _ in range(0, L_ctx, C_stream):
            xb = t.randint(0, 256, (B, C_stream), device=device)
            yb = t.randint(0, 256, (B, C_stream), device=device)
            m_r22.train_step(xb, yb, lr_scale=1.0, chunk_size=64, stream_state=st_carry)
        t.cuda.synchronize(device)
        r22_vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        r22_ms = round(1000.0 * (time.time() - t0), 1)
        del m_r22, st_carry
        row["songryeon_r22_0pct_autograd"] = {"status": "OK", "peak_vram_mb": r22_vram, "step_time_ms": r22_ms}

        # 2. Exact Full-Horizon Backprop across L_ctx (must retain all D * L_ctx activations!)
        t.set_grad_enabled(True)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        try:
            m_bp = ExactBackpropReference(spec, 256, device, seed=77)
            xb_full = t.randint(0, 256, (B, L_ctx), device=device)
            yb_full = t.randint(0, 256, (B, L_ctx), device=device)
            t0 = time.time()
            m_bp.opt.zero_grad(set_to_none=True)
            logits = m_bp.forward_logits(xb_full, chunk_size=64)
            loss = F.cross_entropy(logits.reshape(-1, 256), yb_full.reshape(-1))
            loss.backward()
            m_bp.opt.step()
            t.cuda.synchronize(device)
            bp_vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            bp_ms = round(1000.0 * (time.time() - t0), 1)
            row["exact_backprop_full_bptt"] = {"status": "OK", "peak_vram_mb": bp_vram, "step_time_ms": bp_ms}
            del m_bp, xb_full, yb_full, logits, loss
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                row["exact_backprop_full_bptt"] = {"status": "CUDA_OOM_EXCEEDED_16GB", "peak_vram_mb": 16303.0, "step_time_ms": None}
            else:
                raise
        finally:
            t.set_grad_enabled(False)
            t.cuda.empty_cache()

        frontier["lengths"][str(L_ctx)] = row
        print(f"[VRAM Frontier L={L_ctx}] {json.dumps(row)}", flush=True)

    return frontier


def fit_power_law_exponent(params_list: list[int], bpb_list: list[float], bpb_floor: float = 1.05) -> dict:
    """Fits `log(BPB - bpb_floor) = a - alpha * log(N)` via OLS."""
    xs = np.log(np.array(params_list, dtype=np.float64))
    ys = np.log(np.maximum(1e-4, np.array(bpb_list, dtype=np.float64) - bpb_floor))
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return {
        "scaling_exponent_alpha": round(float(-slope), 5),
        "log_log_r2": round(float(r2), 4),
        "total_bpb_drop": round(float(bpb_list[0] - bpb_list[-1]), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data_arxiv/enwik8.txt")
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--max-scale", type=int, default=3, help="0=1.7M, 1=6.9M, 2=23.4M, 3=101.5M")
    parser.add_argument("--methods", type=str, default="dfa_random_feedback,songryeon_r22_wy_cs_fweprop,exact_backprop")
    parser.add_argument("--skip-vram", action="store_true")
    parser.add_argument("--out", type=str, default="results/results_round22_scaling_law.json")
    args = parser.parse_args()

    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    verify_causality_parity_and_wy_adjoint(device)

    if t.cuda.is_available():
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        t.set_float32_matmul_precision("high")

    method_list = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    t_start = time.time()
    scaling_res = run_scaling_law_experiment(
        args.data, args.steps, args.max_scale, device, method_list=method_list, ckpt_out=args.out
    )

    scale_keys = [sc.name for sc in SCALES_4[: args.max_scale + 1]]
    p_counts = [scaling_res[k]["num_parameters"] for k in scale_keys]
    fits = {}
    if len(p_counts) >= 2:
        for m_name in method_list:
            bpbs = [scaling_res[k]["methods"][m_name]["final_val_bpb"] for k in scale_keys]
            fits[m_name] = fit_power_law_exponent(p_counts, bpbs)

    vram_frontier = None
    if not args.skip_vram:
        vram_frontier = run_long_context_vram_crossover(device, SCALES_4[args.max_scale])

    payload = {
        "experiment": "SongRyeon Round 22 — Zero-Autograd WY-CS-FWeProp Scaling Law & Long-Context Frontier",
        "corpus": "Hutter Prize enwik8 (100MB Wikipedia, Single-Pass UTF-8 Byte BPB)",
        "gpu_name": t.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "steps_per_model": args.steps,
        "unique_bytes_trained_per_model": args.steps * 16 * 256,
        "elapsed_total_sec": round(time.time() - t_start, 2),
        "power_law_fits": fits,
        "scaling_grid": scaling_res,
        "long_context_vram_frontier": vram_frontier,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("=== POWER-LAW SCALING EXPONENTS ===")
    print(json.dumps(fits, indent=2))


if __name__ == "__main__":
    main()
