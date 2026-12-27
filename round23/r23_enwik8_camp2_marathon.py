"""
SongRyeon Round 23B — Full 90,000,000-Byte Hutter Prize `enwik8` Marathon & Camp-2 Long-Document Showdown
=========================================================================================================
Executes two large-scale empirical experiments on real Hutter Prize Wikipedia (`enwik8`, 100,000,000 UTF-8 bytes)
on NVIDIA GeForce RTX 5080 (16 GB GDDR7):

  1. Experiment R23-B1 (`Intercept-Gap Compression Ablation` at `S2_6.9M` [6L] & `S3_23.4M` [8L], `640` steps):
     Isolates how much of Round 22's `~0.25 BPB` short-window gap to Exact Global Backprop is closed by:
       (a) `r22_baseline`          — Round 22 (`0%` Autograd, single `E_out @ Q_l`, chunk-local WY adjoint)
       (b) `r23_dual_rtrl_noconv`  — Pure learning-rule upgrade (`0%` Autograd: Theorem R23-3 Dual-Objective
                                     Full-Rank Stagewise Boosting + Theorems R23-1/R23-2 Cross-Chunk Forward
                                     RTRL `Z_v, E_beta`, ZERO architecture or parameter count change!)
       (c) `r23_full_conv4`        — Full SongRyeon R23 (`0%` Autograd: Dual-Boost + Cross-Chunk Forward RTRL
                                     + causal 4-tap byte-induction short-conv `conv4`)
       (d) `exact_backprop_conv4`  — `100%` Autograd Exact Global Backprop with identical `conv4` & param count!

  2. Experiment R23-B2 (`Full 90,000,000-Byte enwik8 Single-Pass Marathon & Iso-VRAM Long-Document Showdown`,
     `23.42M` 8-Layer Architecture, `100%` of Hutter Prize 90MB Train Split -> 5MB Val Split -> 5MB Test Split):
     Across `B = 48` parallel `lcm(256, 96) = 768`-aligned Wikipedia streams (`89,985,024` train bytes, `4,976,640` test bytes):
       - `songryeon_r23_0pct`       (`0%` Autograd, `W = 256` `O(1)` memory continuous streaming + Cross-Chunk Forward RTRL, `3.78 GB` VRAM)
       - `isovram_windowed_bp_w96`  (`100%` Autograd, stateless `W = 96` context-windowed BP matched to `4.18 GB` >= R23's Iso-VRAM ceiling)
       - `unconstrained_tbptt_w256` (`100%` Autograd, `W = 256` truncated BPTT with `S.detach()` carry, `10.99 GB` = `2.91x` VRAM)

     Evaluates on ALL `5,000,000` held-out Hutter Prize Test Bytes (`raw[95_000_000:100_000_000]`):
       (i)   Frozen-Weight Overall Test `BPB` (`5,000,000` bytes)
       (ii)  Frozen-Weight Long-Range Recurrence Subset `BPB` (bytes recurring from `129..4,096` bytes earlier
             in the same Wikipedia stream, but NOT in the immediate `128`-byte local window!)
       (iii) Strictly Causal Prequential Online Continual Compression `BPB` (official Hutter Prize predict-FIRST,
             score-SECOND, online-plasticity-THIRD protocol across `5,000,000` unseen test bytes!)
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
    n_heads: int
    d_ffn: int


SPEC_6_9M = ScaleSpec("S2_6.9M", n_layers=6, d_model=320, n_heads=10, d_ffn=960)
SPEC_23_4M = ScaleSpec("S3_23.4M", n_layers=8, d_model=512, n_heads=16, d_ffn=1536)


def rms_norm_fwd(x: t.Tensor, w: t.Tensor, eps: float = 1e-6) -> tuple[t.Tensor, t.Tensor]:
    rstd = t.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return (x * rstd) * w.to(x.dtype), rstd


def rms_norm_local_bwd(dy: t.Tensor, x: t.Tensor, w: t.Tensor, rstd: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    xf, dyf, wf, rs = x.float(), dy.float(), w.float(), rstd.float()
    x_hat = xf * rs
    dw = (dyf * x_hat).reshape(-1, xf.shape[-1]).sum(dim=0)
    dx_hat = dyf * wf
    dx = rs * (dx_hat - x_hat * (dx_hat * x_hat).mean(dim=-1, keepdim=True))
    return dx.to(x.dtype), dw


def gelu_tanh_fwd_deriv(z: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    zf = z.float()
    c = math.sqrt(2.0 / math.pi)
    u = c * (zf + 0.044715 * zf * zf * zf)
    th = t.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * zf * zf)
    return (0.5 * zf * (1.0 + th)).to(z.dtype), (0.5 * (1.0 + th) + 0.5 * zf * (1.0 - th * th) * du).to(z.dtype)


def cosine_warmup_schedule(step: int, total_steps: int, warmup_steps: int = 60, min_ratio: float = 0.12) -> float:
    w = min(warmup_steps, max(10, total_steps // 10))
    if step <= w:
        return float(step) / float(w)
    prog = float(step - w) / float(max(1, total_steps - w))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def build_layer_complex_eigenvalues(l_idx: int, n_layers: int, n_heads: int, device: t.device) -> tuple[t.Tensor, t.Tensor]:
    frac = float(l_idx) / float(max(1, n_layers - 1))
    hl_lo = 1.5 * (8.0 ** frac)
    hl_hi = 64.0 * (32.0 ** frac)  # up to 2,048 bytes in top layers!
    h_half = n_heads // 2
    hls_r = t.logspace(math.log10(hl_lo), math.log10(hl_hi), h_half, device=device)
    gam_r = t.exp(-math.log(2.0) / hls_r)
    hls_c = t.logspace(math.log10(hl_lo), math.log10(hl_hi), n_heads - h_half, device=device)
    gam_c = t.exp(-math.log(2.0) / hls_c)
    signs = t.where(t.arange(n_heads - h_half, device=device) % 2 == 0, 1.0, -1.0)
    om_c = signs * (2.0 * math.pi / (3.0 * hls_c).clamp_min(6.0))
    return gam_r, t.polar(gam_c, om_c)


def causal_wy_chunk_fwd(
    K: t.Tensor,           # (B, Hs, L, dk)
    V: t.Tensor,           # (B, Hs, L, dk)
    Q: t.Tensor,           # (B, Hs, L, dk)
    beta: t.Tensor,        # (B, Hs, L)
    lam_h: t.Tensor,       # (Hs,)
    S_init: t.Tensor,      # (B, Hs, dk, dk)
    chunk_size: int = 64,
    return_cache: bool = False,
):
    B, Hs, L, dk = K.shape
    n_c = L // chunk_size
    C = chunk_size
    is_cplx = K.is_complex()
    dtype = K.dtype
    device = K.device
    S = S_init

    idx = t.arange(C, device=device)
    mag = lam_h.abs().unsqueeze(-1)
    ang = t.angle(lam_h).unsqueeze(-1) if is_cplx else t.zeros_like(mag)
    tau1 = (idx + 1).float().unsqueeze(0)
    end_f = (C - 1 - idx).float().unsqueeze(0)
    strict_tril = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1)
    causal_tril = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0)
    diff = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).float()

    if is_cplx:
        lam_pow1 = t.polar(mag.pow(tau1), ang * tau1).view(1, Hs, C, 1)
        lam_end = t.polar(mag.pow(end_f), ang * end_f).view(1, Hs, C, 1)
        lam_C = t.polar(mag.pow(float(C)), ang * float(C)).view(1, Hs, 1, 1)
        L_strict = (t.polar(mag.unsqueeze(-1).pow(diff.unsqueeze(0)), ang.unsqueeze(-1) * diff.unsqueeze(0)) * strict_tril.unsqueeze(0)).view(1, Hs, 1, C, C)
        L_causal = (t.polar(mag.unsqueeze(-1).pow(diff.unsqueeze(0)), ang.unsqueeze(-1) * diff.unsqueeze(0)) * causal_tril.unsqueeze(0)).view(1, Hs, 1, C, C)
    else:
        lam_pow1 = mag.pow(tau1).view(1, Hs, C, 1)
        lam_end = mag.pow(end_f).view(1, Hs, C, 1)
        lam_C = mag.pow(float(C)).view(1, Hs, 1, 1)
        L_strict = (mag.unsqueeze(-1).pow(diff.unsqueeze(0)) * strict_tril.unsqueeze(0)).view(1, Hs, 1, C, C)
        L_causal = (mag.unsqueeze(-1).pow(diff.unsqueeze(0)) * causal_tril.unsqueeze(0)).view(1, Hs, 1, C, C)

    # Batch all n_c chunks into 1 parallel Tensor-Core matmul & 1 batched trsm solve!
    Ka = K.reshape(B, Hs, n_c, C, dk)
    Va = V.reshape(B, Hs, n_c, C, dk)
    Qa = Q.reshape(B, Hs, n_c, C, dk)
    ba = beta.reshape(B, Hs, n_c, C)
    ba_row = ba.unsqueeze(-2).to(dtype)
    ba_col = ba.unsqueeze(-1).to(dtype)

    Ka_H = Ka.conj().transpose(-1, -2) if is_cplx else Ka.transpose(-1, -2)
    KKh_all = t.matmul(Ka, Ka_H)
    QKh_all = t.matmul(Qa, Ka_H)
    L_S_all = L_strict * (ba_row * KKh_all)
    M_causal_all = L_causal * (ba_row * QKh_all)

    eye_C = t.eye(C, device=device, dtype=dtype).view(1, 1, 1, C, C)
    T_inv_all = t.linalg.solve_triangular(eye_C + L_S_all, eye_C.expand_as(L_S_all), upper=False, unitriangular=True)

    Ka_conj = Ka.conj() if is_cplx else Ka
    outs = []
    S_prev_list = [] if return_cache else None
    U_err_list = [] if return_cache else None

    for idx_c in range(n_c):
        Kc = Ka[:, :, idx_c]
        Vc = Va[:, :, idx_c]
        Qc = Qa[:, :, idx_c]
        T_inv_c = T_inv_all[:, :, idx_c]
        M_c = M_causal_all[:, :, idx_c]
        bc_col_c = ba_col[:, :, idx_c]

        S_prev = S
        rhs = Vc - lam_pow1 * t.matmul(Kc, S_prev.transpose(-1, -2))
        U_err = t.matmul(T_inv_c, rhs)
        rc = lam_pow1 * t.matmul(Qc, S_prev.transpose(-1, -2)) + t.matmul(M_c, U_err)
        outs.append(rc)

        if return_cache:
            S_prev_list.append(S_prev)
            U_err_list.append(U_err)

        S = lam_C * S_prev + t.matmul((lam_end * bc_col_c * U_err).transpose(-1, -2), Ka_conj[:, :, idx_c])

    if return_cache:
        S_prev_all = t.stack(S_prev_list, dim=2)
        U_err_all = t.stack(U_err_list, dim=2)
        cache_bundle = (
            (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all),
            (L_strict, L_causal, lam_pow1, lam_end, lam_C),
        )
    else:
        cache_bundle = None

    return t.cat(outs, dim=2), S, cache_bundle


def causal_wy_chunk_bwd_and_rtrl(
    G_R: t.Tensor,
    cache_bundle: tuple,
    chunk_size: int = 64,
    rtrl_state: Optional[dict] = None,  # {"Z": (B,Hs,d,dk), "Eb": (B,Hs,dk,dk), "Xb": (B,Hs,d)}
    xn_seq: Optional[t.Tensor] = None,  # (B, L, d) float32
    rot_seq: Optional[t.Tensor] = None, # (B, Hs, L, 1) complex64 or None
):
    """
    Fully chunk-vectorized closed-form within-chunk WY adjoint (`0` `solve_triangular` calls via cached `T_inv^H`)
    + Round 23 Cross-Chunk Infinite-Horizon Forward RTRL updates (`Theorem R23-1` `Z_v` & `Theorem R23-2` `E_beta`).
    """
    (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
        L_strict, L_causal, lam_pow1, lam_end, lam_C
    ) = cache_bundle
    is_cplx = G_R.is_complex()
    device = G_R.device
    dtype = G_R.dtype
    B, Hs, L, dk = G_R.shape
    C = chunk_size
    n_c = L // C

    strict_mask = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1).view(1, 1, 1, C, C)
    causal_mask = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
    Ls_c = L_strict.conj() if is_cplx else L_strict
    Lc_c = L_causal.conj() if is_cplx else L_causal
    lp1_c = lam_pow1.conj() if is_cplx else lam_pow1
    lp1_c_5 = lp1_c.unsqueeze(2)

    gRa = G_R.reshape(B, Hs, n_c, C, dk)
    ba_row = ba.unsqueeze(-2).to(dtype)
    ba_col = ba.unsqueeze(-1).to(dtype)

    Mc_H = M_causal_all.conj().transpose(-1, -2) if is_cplx else M_causal_all.transpose(-1, -2)
    Tinv_H = T_inv_all.conj().transpose(-1, -2) if is_cplx else T_inv_all.transpose(-1, -2)
    Ue_H = U_err_all.conj().transpose(-1, -2) if is_cplx else U_err_all.transpose(-1, -2)
    Sp_c = S_prev_all.conj() if is_cplx else S_prev_all

    # All n_c chunks adjoint solved in 1 parallel batched Tensor-Core matmul!
    g_U = t.matmul(Mc_H, gRa)
    g_rhs = t.matmul(Tinv_H, g_U)
    dVa = g_rhs

    g_M = t.matmul(gRa, Ue_H) * causal_mask
    g_LS = (-t.matmul(g_rhs, Ue_H)) * strict_mask
    gM_t = g_M * Lc_c
    gLS_t = g_LS * Ls_c

    if is_cplx:
        dBa = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(dim=-2)
    else:
        dBa = (gM_t * QKh_all + gLS_t * KKh_all).sum(dim=-2)

    g_QKh = gM_t * ba_row
    g_KKh = gLS_t * ba_row
    g_QKh_H = g_QKh.conj().transpose(-1, -2) if is_cplx else g_QKh.transpose(-1, -2)
    g_KKh_H = g_KKh.conj().transpose(-1, -2) if is_cplx else g_KKh.transpose(-1, -2)

    dQa = lp1_c_5 * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)
    dKa = -lp1_c_5 * t.matmul(g_rhs, Sp_c) + t.matmul(g_QKh_H, Qa) + t.matmul(g_KKh + g_KKh_H, Ka)

    gWv_cross, gbb_cross, gWb_cross = None, None, None
    if rtrl_state is not None:
        d_in = xn_seq.shape[-1]
        gWv_cross = t.zeros(Hs, dk, d_in, device=device, dtype=t.float32)
        gbb_cross = t.zeros(Hs, device=device, dtype=t.float32)
        gWb_cross = t.zeros(Hs, d_in, device=device, dtype=t.float32)

        Qa_c = Qa.conj() if is_cplx else Qa
        Ka_c = Ka.conj() if is_cplx else Ka
        GS_prev_all = (
            t.matmul((lp1_c_5 * gRa).transpose(-1, -2), Qa_c)
            - t.matmul((lp1_c_5 * g_rhs).transpose(-1, -2), Ka_c)
        )
        dba = ba * (1.0 - ba)
        dL_S_all = L_strict * (dba.unsqueeze(-2).to(dtype) * KKh_all)
        xna = xn_seq.reshape(B, n_c, C, d_in)
        mag_C = lam_C.abs().real.view(1, Hs, 1)

        for idx_c in range(n_c):
            GS_prev = GS_prev_all[:, :, idx_c]
            Kc = Ka[:, :, idx_c]
            Kc_c = Ka_c[:, :, idx_c]
            T_inv_c = T_inv_all[:, :, idx_c]
            U_err_c = U_err_all[:, :, idx_c]
            bc_col_c = ba_col[:, :, idx_c]
            dbc_c = dba[:, :, idx_c]
            dbc_col_c = dbc_c.unsqueeze(-1).to(dtype)
            xn_c = xna[:, idx_c]

            Z_prev = rtrl_state["Z"]
            Eb_prev = rtrl_state["Eb"]
            Xb_prev = rtrl_state["Xb"]

            if is_cplx:
                gWv_cross.add_(t.matmul(GS_prev, Z_prev.conj().transpose(-1, -2)).real.sum(dim=0))
                gb_b = (GS_prev.conj() * Eb_prev).real.sum(dim=(-1, -2))
            else:
                gWv_cross.add_(t.matmul(GS_prev, Z_prev.transpose(-1, -2)).sum(dim=0))
                gb_b = (GS_prev * Eb_prev).sum(dim=(-1, -2))
            gbb_cross.add_(gb_b.sum(dim=0))
            gWb_cross.add_(t.einsum("bh,bhd->hd", gb_b, Xb_prev))

            if is_cplx and rot_seq is not None:
                pos = idx_c * C
                X_in = xn_c.unsqueeze(1).expand(B, Hs, C, d_in).to(dtype) * rot_seq[:, :, pos : pos + C, :]
            elif is_cplx:
                X_in = xn_c.unsqueeze(1).expand(B, Hs, C, d_in).to(dtype)
            else:
                X_in = xn_c.unsqueeze(1).expand(B, Hs, C, d_in)

            rhs_Z = X_in - lam_pow1 * t.matmul(Kc, Z_prev.transpose(-1, -2))
            U_Z = t.matmul(T_inv_c, rhs_Z)
            rtrl_state["Z"] = lam_C * Z_prev + t.matmul((lam_end * bc_col_c * U_Z).transpose(-1, -2), Kc_c)

            d_rhs_b = -lam_pow1 * t.matmul(Kc, Eb_prev.transpose(-1, -2)) - t.matmul(dL_S_all[:, :, idx_c], U_err_c)
            dU_b = t.matmul(T_inv_c, d_rhs_b)
            rtrl_state["Eb"] = lam_C * Eb_prev + t.matmul((lam_end * (dbc_col_c * U_err_c + bc_col_c * dU_b)).transpose(-1, -2), Kc_c)

            wt = lam_end.abs().real * dbc_c.unsqueeze(-1)
            wt_sum = wt.sum(dim=2).clamp_min(1e-6)
            x_avg = t.matmul(wt.transpose(-1, -2), xn_c.unsqueeze(1)).squeeze(-2) / wt_sum
            mix = (wt_sum / (wt_sum + 1.0)).clamp(0.0, 1.0)
            rtrl_state["Xb"] = (1.0 - mix) * (mag_C * Xb_prev) + mix * x_avg

    return (
        dKa.reshape(B, Hs, L, dk),
        dVa.reshape(B, Hs, L, dk),
        dQa.reshape(B, Hs, L, dk),
        dBa.reshape(B, Hs, L),
        (gWv_cross, gbb_cross, gWb_cross),
    )


class MuPAdamWNoGrad:
    def __init__(self, params: dict[str, t.Tensor], d_model: int, param_lr_mult: Optional[dict[str, float]] = None):
        assert not t.is_grad_enabled()
        self.step_num = 0
        self.m = {k: t.zeros_like(p, dtype=t.float32) for k, p in params.items()}
        self.v = {k: t.zeros_like(p, dtype=t.float32) for k, p in params.items()}
        self.base_lrs = {}
        mup_2d = 2.2e-3 * (192.0 / float(d_model))
        for k, p in params.items():
            lr_k = 3.2e-3 if (k == "E_in" or "conv4" in k or p.ndim < 2) else mup_2d
            if param_lr_mult and k in param_lr_mult:
                lr_k *= param_lr_mult[k]
            self.base_lrs[k] = lr_k

    def step(self, params: dict[str, t.Tensor], grads: dict[str, t.Tensor], lr_scale: float = 1.0):
        assert not t.is_grad_enabled()
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1 ** self.step_num, 1.0 - b2 ** self.step_num
        for k, p in params.items():
            if k not in grads:
                continue
            g = grads[k].float()
            gn = float(g.norm())
            max_n = 2.5 * math.sqrt(float(p.numel()) / 192.0)
            if gn > max_n and gn > 0.0:
                g = g * (max_n / gn)
            self.m[k].mul_(b1).add_(g, alpha=1.0 - b1)
            self.v[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            eff = self.base_lrs[k] * lr_scale
            if p.ndim >= 2 and k != "E_in" and ("conv4" not in k):
                p.mul_(1.0 - eff * 0.01)
            p.addcdiv_(self.m[k], (self.v[k].sqrt() / math.sqrt(bc2)).add_(1e-8), value=-eff / bc1)


class SongRyeonR23Engine:
    """
    Unified Zero-Autograd Engine supporting:
      - `variant="r22"`             (Round 22 exact baseline for controlled ablation)
      - `variant="r23_noconv"`      (Round 23 Dual-Boost + Cross-Chunk Forward RTRL, 0 extra params vs R22!)
      - `variant="r23_full"`        (Round 23 Dual-Boost + Cross-Chunk Forward RTRL + causal 4-tap `conv4`)
    """

    def __init__(self, spec: ScaleSpec, vocab_size: int, device: t.device, seed: int, variant: str = "r23_full"):
        assert not t.is_grad_enabled()
        self.spec = spec
        self.vocab_size = vocab_size
        self.device = device
        self.variant = variant
        self.use_conv4 = (variant == "r23_full")
        self.use_dual_boost = (variant in ("r23_noconv", "r23_full"))
        self.use_cross_rtrl = (variant in ("r23_noconv", "r23_full"))

        self.D = spec.n_layers
        self.d = spec.d_model
        self.H = spec.n_heads
        self.h_re = self.H // 2
        self.h_cp = self.H - self.h_re
        self.dk = self.d // self.H
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 4.0 * math.pi / 9.0

        g = t.Generator(device="cpu").manual_seed(seed)
        s_d = 1.0 / math.sqrt(float(self.d))
        s_ff = 1.0 / math.sqrt(float(spec.d_ffn))
        res_sc = 0.75 / math.sqrt(2.0 * float(self.D))
        boost_shrink = (4.0 / float(self.D)) ** 0.20

        self.params: dict[str, t.Tensor] = {
            "E_in": (t.randn(vocab_size, self.d, generator=g) * 0.12).to(device),
            "E_out": (t.randn(vocab_size, self.d, generator=g) * s_d).to(device),
            "ln_out": t.ones(self.d, device=device),
        }
        self.gam_re, self.lam_cp, self.ortho_Q = [], [], []
        lr_mults = {}

        for l_idx in range(self.D):
            p = f"L{l_idx}."
            self.params[p + "ln1"] = t.ones(self.d, device=device)
            if self.use_conv4:
                self.params[p + "conv4"] = t.tensor([1.0, 0.45, 0.20, 0.10], device=device).unsqueeze(-1).expand(4, self.d).clone()
            self.params[p + "Wq"] = (t.randn(self.d, self.d, generator=g) * s_d).to(device)
            self.params[p + "Wk"] = (t.randn(self.d, self.d, generator=g) * s_d).to(device)
            self.params[p + "Wv"] = (t.randn(self.d, self.d, generator=g) * s_d).to(device)
            self.params[p + "Wo"] = (t.randn(self.d, self.d, generator=g) * (s_d * res_sc)).to(device)
            self.params[p + "Wbeta"] = (t.randn(self.H, self.d, generator=g) * (0.3 * s_d)).to(device)
            self.params[p + "bbeta"] = t.full((self.H,), -1.6, device=device)
            self.params[p + "Wphs"] = (t.randn(self.d_cp, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.params[p + "Wphi"] = (t.randn(self.d_cp, self.d, generator=g) * (0.3 * s_d)).to(device)
            self.params[p + "bphi"] = t.linspace(-0.65 * self.phi_bound, 0.65 * self.phi_bound, self.d_cp, device=device)
            self.params[p + "ln2"] = t.ones(self.d, device=device)
            self.params[p + "W1"] = (t.randn(spec.d_ffn, self.d, generator=g) * s_d).to(device)
            self.params[p + "W2"] = (t.randn(self.d, spec.d_ffn, generator=g) * (s_ff * res_sc)).to(device)

            lr_mults[p + "Wo"] = boost_shrink
            lr_mults[p + "W2"] = boost_shrink

            gr, lc = build_layer_complex_eigenvalues(l_idx, self.D, self.H, device)
            self.gam_re.append(gr)
            self.lam_cp.append(lc)

            if l_idx < self.D - 1:
                gq = t.Generator(device="cpu").manual_seed(seed + 1009 * (l_idx + 1))
                uo, r_qr = t.linalg.qr(t.randn(self.d, self.d, generator=gq))
                ds = t.where(t.sign(t.diagonal(r_qr)) == 0, t.ones(self.d), t.sign(t.diagonal(r_qr)))
                uo = uo * ds.unsqueeze(0)
                if self.use_dual_boost:
                    self.ortho_Q.append(uo.to(device))
                else:
                    c_l = 0.55 + 0.32 * (float(l_idx) / float(max(1, self.D - 1)))
                    s_l = math.sqrt(max(0.0, 1.0 - c_l * c_l))
                    ql, rb = t.linalg.qr(s_l * uo + c_l * t.eye(self.d))
                    dsb = t.where(t.sign(t.diagonal(rb)) == 0, t.ones(self.d), t.sign(t.diagonal(rb)))
                    self.ortho_Q.append((ql * dsb.unsqueeze(0)).to(device))
            else:
                self.ortho_Q.append(None)

        assert all(not p.requires_grad for p in self.params.values())
        self.opt = MuPAdamWNoGrad(self.params, d_model=self.d, param_lr_mult=lr_mults)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.params.values())

    def init_stream_state(self, B: int, with_rtrl: bool = False) -> dict:
        st = {
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device) for _ in range(self.D)],
        }
        if with_rtrl and self.use_cross_rtrl:
            st["rtrl_re"] = [
                {
                    "Z": t.zeros(B, self.h_re, self.d, self.dk, device=self.device),
                    "Eb": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
                    "Xb": t.zeros(B, self.h_re, self.d, device=self.device),
                }
                for _ in range(self.D)
            ]
            st["rtrl_cp"] = [
                {
                    "Z": t.zeros(B, self.h_cp, self.d, self.dk, device=self.device, dtype=t.complex64),
                    "Eb": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
                    "Xb": t.zeros(B, self.h_cp, self.d, device=self.device),
                }
                for _ in range(self.D)
            ]
        return st

    def forward_logits_eval(self, x: t.Tensor, stream_state: dict, chunk_size: int = 64, advance_state: bool = True) -> t.Tensor:
        """Pure forward evaluation logits (`0%` autograd, optionally non-mutating for prequential audit!)."""
        assert not t.is_grad_enabled()
        B, L = x.shape
        H_cur = self.params["E_in"][x]
        for l_idx in range(self.D):
            p = f"L{l_idx}."
            xn_raw, _ = rms_norm_fwd(H_cur, self.params[p + "ln1"])
            if self.use_conv4:
                cw = self.params[p + "conv4"]
                x_pad = t.cat([stream_state["conv"][l_idx], xn_raw], dim=1)
                if advance_state:
                    stream_state["conv"][l_idx] = xn_raw[:, -3:].clone()
                xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]
            else:
                xn = xn_raw

            Qr = (xn @ self.params[p + "Wq"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr = (xn @ self.params[p + "Wk"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = (xn @ self.params[p + "Wv"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid(xn @ self.params[p + "Wbeta"].T + self.params[p + "bbeta"]).permute(0, 2, 1)

            K_re = F.normalize(t.tanh(Kr[:, : self.h_re]), dim=-1)
            Q_re = F.normalize(t.tanh(Qr[:, : self.h_re]), dim=-1)
            R_re, sN_re, _ = causal_wy_chunk_fwd(
                K_re, Vr[:, : self.h_re], Q_re, beta[:, : self.h_re], self.gam_re[l_idx], stream_state["re"][l_idx], chunk_size
            )
            if advance_state:
                stream_state["re"][l_idx] = sN_re

            phs = self.phi_bound * t.tanh(xn @ self.params[p + "Wphs"].T)
            phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            phs_h = phs_nz.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            rot_in = t.polar(t.ones_like(phs_h), phs_h)

            K_cp = F.normalize(t.tanh(Kr[:, self.h_re :]).to(t.complex64) * rot_in, dim=-1)
            Q_cp = F.normalize(t.tanh(Qr[:, self.h_re :]).to(t.complex64) * rot_in, dim=-1)
            # When cross-chunk value RTRL is active, K_cp^H already carries full per-coordinate complex phase into S_cp,
            # while keeping V_cp unrotated on the left makes S_cp == W_v @ Z_cp 100.000% exact to machine precision!
            V_cp = Vr[:, self.h_re :].to(t.complex64) if self.use_cross_rtrl else (Vr[:, self.h_re :].to(t.complex64) * rot_in)
            Zeta_cp, sN_cp, _ = causal_wy_chunk_fwd(
                K_cp, V_cp, Q_cp, beta[:, self.h_re :], self.lam_cp[l_idx], stream_state["cp"][l_idx], chunk_size
            )
            if advance_state:
                stream_state["cp"][l_idx] = sN_cp

            phi_h = (self.phi_bound * t.tanh(xn @ self.params[p + "Wphi"].T + self.params[p + "bphi"])).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp).real
            Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
            H_mid = H_cur + Y_mix @ self.params[p + "Wo"].T
            zn, _ = rms_norm_fwd(H_mid, self.params[p + "ln2"])
            act, _ = gelu_tanh_fwd_deriv(zn @ self.params[p + "W1"].T)
            H_cur = H_mid + act @ self.params[p + "W2"].T

        hn, _ = rms_norm_fwd(H_cur, self.params["ln_out"])
        return hn @ self.params["E_out"].T

    def train_step(self, x: t.Tensor, y: t.Tensor, stream_state: dict, lr_scale: float = 1.0, chunk_size: int = 64) -> float:
        assert not t.is_grad_enabled()
        B, L = x.shape
        N_tok = float(B * L)
        grads: dict[str, t.Tensor] = {}
        H_cur = self.params["E_in"][x]
        E_out_w = self.params["E_out"]
        final_bpb = 0.0

        for l_idx in range(self.D):
            p = f"L{l_idx}."
            H_in = H_cur
            xn_raw, rstd1 = rms_norm_fwd(H_in, self.params[p + "ln1"])
            if self.use_conv4:
                cw = self.params[p + "conv4"]
                x_pad = t.cat([stream_state["conv"][l_idx], xn_raw], dim=1)
                stream_state["conv"][l_idx] = xn_raw[:, -3:].clone()
                xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]
            else:
                xn = xn_raw
                x_pad = None

            Qr_raw = (xn @ self.params[p + "Wq"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr_raw = (xn @ self.params[p + "Wk"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = (xn @ self.params[p + "Wv"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid(xn @ self.params[p + "Wbeta"].T + self.params[p + "bbeta"]).permute(0, 2, 1)

            tQ_re = t.tanh(Qr_raw[:, : self.h_re])
            tK_re = t.tanh(Kr_raw[:, : self.h_re])
            nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            Q_re, K_re = tQ_re / nQ_re, tK_re / nK_re
            V_re = Vr[:, : self.h_re]
            R_re, sN_re, cache_re = causal_wy_chunk_fwd(
                K_re, V_re, Q_re, beta[:, : self.h_re], self.gam_re[l_idx], stream_state["re"][l_idx], chunk_size, return_cache=True
            )
            stream_state["re"][l_idx] = sN_re

            phs_raw = xn @ self.params[p + "Wphs"].T
            th_phs = t.tanh(phs_raw)
            phs = self.phi_bound * th_phs
            phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            phs_h = phs_nz.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            rot_in = t.polar(t.ones_like(phs_h), phs_h)

            tQ_cp = t.tanh(Qr_raw[:, self.h_re :])
            tK_cp = t.tanh(Kr_raw[:, self.h_re :])
            nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            uQ_cp, uK_cp = tQ_cp / nQ_cp, tK_cp / nK_cp
            Q_cp = uQ_cp.to(t.complex64) * rot_in
            K_cp = uK_cp.to(t.complex64) * rot_in
            V_cp = Vr[:, self.h_re :].to(t.complex64) if self.use_cross_rtrl else (Vr[:, self.h_re :].to(t.complex64) * rot_in)
            Zeta_cp, sN_cp, cache_cp = causal_wy_chunk_fwd(
                K_cp, V_cp, Q_cp, beta[:, self.h_re :], self.lam_cp[l_idx], stream_state["cp"][l_idx], chunk_size, return_cache=True
            )
            stream_state["cp"][l_idx] = sN_cp

            phi_pre = xn @ self.params[p + "Wphi"].T + self.params[p + "bphi"]
            th_phi = t.tanh(phi_pre)
            phi_h = (self.phi_bound * th_phi).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            Zeta_rot = t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp
            O_cp = Zeta_rot.real

            Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
            H_mid = H_in + Y_mix @ self.params[p + "Wo"].T
            zn, rstd2 = rms_norm_fwd(H_mid, self.params[p + "ln2"])
            act, d_gelu = gelu_tanh_fwd_deriv(zn @ self.params[p + "W1"].T)
            H_out = H_mid + act @ self.params[p + "W2"].T

            hn_l, rstd_out = rms_norm_fwd(H_out, self.params["ln_out"])
            q_l = self.ortho_Q[l_idx]

            if q_l is None:
                logits_d = hn_l @ E_out_w.T
                nll = F.cross_entropy(logits_d.reshape(-1, self.vocab_size), y.reshape(-1))
                final_bpb = float(nll) / math.log(2.0)
                dl_d = F.softmax(logits_d.float(), dim=-1)
                dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
                dl_d.div_(N_tok)
                grads["E_out"] = dl_d.reshape(-1, self.vocab_size).T @ hn_l.float().reshape(-1, self.d)
                dH_out, grads["ln_out"] = rms_norm_local_bwd(dl_d @ E_out_w, H_out, self.params["ln_out"], rstd_out)
            elif self.use_dual_boost:
                # Theorem R23-3: Dual-Objective Full-Rank Stagewise Boosting
                al = 0.52 + 0.36 * (float(l_idx) / float(max(1, self.D - 1)))
                logits_d = hn_l @ E_out_w.T
                dl_d = F.softmax(logits_d.float(), dim=-1)
                dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
                dl_d.mul_(al / N_tok)

                E_orth = E_out_w @ q_l
                logits_o = hn_l @ E_orth.T
                dl_o = F.softmax(logits_o.float(), dim=-1)
                dl_o.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
                dl_o.mul_((1.0 - al) / N_tok)

                dH_out, _ = rms_norm_local_bwd(dl_d @ E_out_w + dl_o @ E_orth, H_out, self.params["ln_out"], rstd_out)
            else:
                E_l = E_out_w @ q_l
                logits_l = hn_l @ E_l.T
                dl_l = F.softmax(logits_l.float(), dim=-1)
                dl_l.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
                dl_l.div_(N_tok)
                dH_out, _ = rms_norm_local_bwd(dl_l @ E_l, H_out, self.params["ln_out"], rstd_out)

            grads[p + "W2"] = dH_out.reshape(-1, self.d).T @ act.reshape(-1, self.spec.d_ffn)
            d_act = (dH_out @ self.params[p + "W2"]) * d_gelu
            grads[p + "W1"] = d_act.reshape(-1, self.spec.d_ffn).T @ zn.reshape(-1, self.d)
            dH_ff, grads[p + "ln2"] = rms_norm_local_bwd(d_act @ self.params[p + "W1"], H_mid, self.params[p + "ln2"], rstd2)
            dH_mid = dH_out + dH_ff

            grads[p + "Wo"] = dH_mid.reshape(-1, self.d).T @ Y_mix.reshape(-1, self.d)
            dY = (dH_mid @ self.params[p + "Wo"]).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]

            d_phi_pre = (Zeta_rot.imag * dO_cp).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phi * th_phi) * self.phi_bound
            grads[p + "bphi"] = d_phi_pre.reshape(-1, self.d_cp).sum(0)
            grads[p + "Wphi"] = d_phi_pre.reshape(-1, self.d_cp).T @ xn.reshape(-1, self.d)

            G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp
            rtrl_re = stream_state["rtrl_re"][l_idx] if ("rtrl_re" in stream_state) else None
            rtrl_cp = stream_state["rtrl_cp"][l_idx] if ("rtrl_cp" in stream_state) else None

            dK_re, dV_re, dQ_re, dB_re, cross_re = causal_wy_chunk_bwd_and_rtrl(
                dR_re, cache_re, chunk_size, rtrl_state=rtrl_re, xn_seq=xn, rot_seq=None
            )
            dK_cp, dV_cp, dQ_cp, dB_cp, cross_cp = causal_wy_chunk_bwd_and_rtrl(
                G_zeta, cache_cp, chunk_size, rtrl_state=rtrl_cp, xn_seq=xn, rot_seq=None
            )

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
            dVr_cp = dV_cp.real if self.use_cross_rtrl else (dV_cp * rot_in.conj()).real

            phs_mask = (phs.abs() >= 0.08).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3).float()
            v_phs_term = 0.0 if self.use_cross_rtrl else (dV_cp.conj() * (1j * V_cp)).real
            d_phs_h = phs_mask * (
                v_phs_term
                + (dQ_cp.conj() * (1j * Q_cp)).real
                + (dK_cp.conj() * (1j * K_cp)).real
            )
            d_phs_raw = d_phs_h.permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs * th_phs) * self.phi_bound
            n_phs_dim = self.d_cp
            grads[p + "Wphs"] = d_phs_raw.reshape(-1, n_phs_dim).T @ xn.reshape(-1, self.d)

            dQr_all = t.cat([dQr_re, dQr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            dKr_all = t.cat([dKr_re, dKr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            dVr_all = t.cat([dV_re, dVr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            xn_2d = xn.reshape(-1, self.d)

            grads[p + "Wq"] = dQr_all.T @ xn_2d
            grads[p + "Wk"] = dKr_all.T @ xn_2d
            grads[p + "Wv"] = dVr_all.T @ xn_2d

            dbc = beta * (1.0 - beta)
            dB_2d = (t.cat([dB_re, dB_cp], dim=1) * dbc).permute(0, 2, 1).reshape(-1, self.H)
            grads[p + "Wbeta"] = dB_2d.T @ xn_2d
            grads[p + "bbeta"] = dB_2d.sum(0)

            if rtrl_re is not None and rtrl_cp is not None:
                gWv_r, gbb_r, gWb_r = cross_re
                gWv_c, gbb_c, gWb_c = cross_cp
                grads[p + "Wv"].add_(t.cat([gWv_r, gWv_c], dim=0).reshape(self.d, self.d))
                grads[p + "bbeta"].add_(t.cat([gbb_r, gbb_c], dim=0))
                grads[p + "Wbeta"].add_(t.cat([gWb_r, gWb_c], dim=0))

            dxn = (
                dQr_all @ self.params[p + "Wq"]
                + dKr_all @ self.params[p + "Wk"]
                + dVr_all @ self.params[p + "Wv"]
                + dB_2d @ self.params[p + "Wbeta"]
                + d_phs_raw.reshape(-1, n_phs_dim) @ self.params[p + "Wphs"]
                + d_phi_pre.reshape(-1, self.d_cp) @ self.params[p + "Wphi"]
            ).view(B, L, self.d)

            if self.use_conv4:
                cw = self.params[p + "conv4"]
                grads[p + "conv4"] = t.stack([
                    (dxn * x_pad[:, 3:]).sum(dim=(0, 1)),
                    (dxn * x_pad[:, 2:-1]).sum(dim=(0, 1)),
                    (dxn * x_pad[:, 1:-2]).sum(dim=(0, 1)),
                    (dxn * x_pad[:, :-3]).sum(dim=(0, 1)),
                ], dim=0)
                dxn_raw = cw[0] * dxn
                dxn_raw[:, :-1].add_(cw[1] * dxn[:, 1:])
                dxn_raw[:, :-2].add_(cw[2] * dxn[:, 2:])
                dxn_raw[:, :-3].add_(cw[3] * dxn[:, 3:])
            else:
                dxn_raw = dxn

            dH_in_loc, grads[p + "ln1"] = rms_norm_local_bwd(dxn_raw, H_in, self.params[p + "ln1"], rstd1)
            if l_idx == 0:
                dE_in = t.zeros_like(self.params["E_in"])
                dE_in.index_add_(0, x.reshape(-1), (dH_mid + dH_in_loc).reshape(-1, self.d))
                grads["E_in"] = dE_in

            H_cur = H_out

        self.opt.step(self.params, grads, lr_scale=lr_scale)
        return final_bpb


class ExactBackpropR23Baseline(nn.Module):
    """Parameter- & Init-Matched 100%-Autograd Reference (`carry_state=False` -> Windowed BP; `True` -> Stateful TBPTT)."""

    def __init__(self, spec: ScaleSpec, vocab_size: int, device: t.device, seed: int, use_conv4: bool = True, unrot_v_cp: bool = True):
        super().__init__()
        g = t.Generator(device="cpu").manual_seed(seed)
        self.spec = spec
        self.vocab_size = vocab_size
        self.device = device
        self.use_conv4 = use_conv4
        self.unrot_v_cp = unrot_v_cp

        self.D = spec.n_layers
        self.d = spec.d_model
        self.H = spec.n_heads
        self.h_re = self.H // 2
        self.h_cp = self.H - self.h_re
        self.dk = self.d // self.H
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 4.0 * math.pi / 9.0

        s_d = 1.0 / math.sqrt(float(self.d))
        s_ff = 1.0 / math.sqrt(float(spec.d_ffn))
        res_sc = 0.75 / math.sqrt(2.0 * float(self.D))

        self.E_in = nn.Parameter(t.randn(vocab_size, self.d, generator=g) * 0.12)
        self.E_out = nn.Parameter(t.randn(vocab_size, self.d, generator=g) * s_d)
        self.ln_out = nn.Parameter(t.ones(self.d))
        self.layers = nn.ModuleList()
        self.gam_re, self.lam_cp = [], []

        for l_idx in range(self.D):
            d_dict = {
                "ln1": nn.Parameter(t.ones(self.d)),
            }
            if use_conv4:
                d_dict["conv4"] = nn.Parameter(t.tensor([1.0, 0.45, 0.20, 0.10]).unsqueeze(-1).expand(4, self.d).clone())
            d_dict.update({
                "Wq": nn.Parameter(t.randn(self.d, self.d, generator=g) * s_d),
                "Wk": nn.Parameter(t.randn(self.d, self.d, generator=g) * s_d),
                "Wv": nn.Parameter(t.randn(self.d, self.d, generator=g) * s_d),
                "Wo": nn.Parameter(t.randn(self.d, self.d, generator=g) * (s_d * res_sc)),
                "Wbeta": nn.Parameter(t.randn(self.H, self.d, generator=g) * (0.3 * s_d)),
                "bbeta": nn.Parameter(t.full((self.H,), -1.6)),
                "Wphs": nn.Parameter(t.randn(self.d_cp, self.d, generator=g) * (0.5 * s_d)),
                "Wphi": nn.Parameter(t.randn(self.d_cp, self.d, generator=g) * (0.3 * s_d)),
                "bphi": nn.Parameter(t.linspace(-0.65 * self.phi_bound, 0.65 * self.phi_bound, self.d_cp)),
                "ln2": nn.Parameter(t.ones(self.d)),
                "W1": nn.Parameter(t.randn(spec.d_ffn, self.d, generator=g) * s_d),
                "W2": nn.Parameter(t.randn(self.d, spec.d_ffn, generator=g) * (s_ff * res_sc)),
            })
            self.layers.append(nn.ParameterDict(d_dict))
            gr, lc = build_layer_complex_eigenvalues(l_idx, self.D, self.H, device)
            self.gam_re.append(gr)
            self.lam_cp.append(lc)

        self.to(device)
        pg_1d = [self.E_in, self.ln_out]
        pg_2d = [self.E_out]
        for blk in self.layers:
            for k, p in blk.items():
                (pg_1d if (p.ndim < 2 or k == "conv4") else pg_2d).append(p)
        self.lr_1d = 3.2e-3
        self.lr_2d = 2.2e-3 * (192.0 / float(self.d))
        self.opt = t.optim.AdamW(
            [{"params": pg_1d, "lr": self.lr_1d, "weight_decay": 0.0},
             {"params": pg_2d, "lr": self.lr_2d, "weight_decay": 0.01}],
            betas=(0.9, 0.98),
        )

    def init_stream_state(self, B: int) -> dict:
        return {
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device) for _ in range(self.D)],
        }

    def forward_logits(self, x: t.Tensor, stream_state: dict, chunk_size: int = 64, carry_state: bool = True) -> t.Tensor:
        B, L = x.shape
        H_cur = self.E_in[x]
        for l_idx, blk in enumerate(self.layers):
            if not carry_state:
                s0_re = t.zeros_like(stream_state["re"][l_idx])
                s0_cp = t.zeros_like(stream_state["cp"][l_idx])
                cb0 = t.zeros_like(stream_state["conv"][l_idx])
            else:
                s0_re = stream_state["re"][l_idx].detach()
                s0_cp = stream_state["cp"][l_idx].detach()
                cb0 = stream_state["conv"][l_idx].detach()

            xn_raw, _ = rms_norm_fwd(H_cur, blk["ln1"])
            if self.use_conv4:
                cw = blk["conv4"]
                x_pad = t.cat([cb0, xn_raw], dim=1)
                if carry_state:
                    stream_state["conv"][l_idx] = xn_raw[:, -3:].detach()
                xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]
            else:
                xn = xn_raw

            Qr = (xn @ blk["Wq"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr = (xn @ blk["Wk"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = (xn @ blk["Wv"].T).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid(xn @ blk["Wbeta"].T + blk["bbeta"]).permute(0, 2, 1)

            K_re = F.normalize(t.tanh(Kr[:, : self.h_re]), dim=-1)
            Q_re = F.normalize(t.tanh(Qr[:, : self.h_re]), dim=-1)
            R_re, sN_re, _ = causal_wy_chunk_fwd(K_re, Vr[:, : self.h_re], Q_re, beta[:, : self.h_re], self.gam_re[l_idx], s0_re, chunk_size)
            if carry_state:
                stream_state["re"][l_idx] = sN_re.detach()

            phs = self.phi_bound * t.tanh(xn @ blk["Wphs"].T)
            phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            phs_h = phs_nz.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            rot_in = t.polar(t.ones_like(phs_h), phs_h)

            K_cp = F.normalize(t.tanh(Kr[:, self.h_re :]).to(t.complex64) * rot_in, dim=-1)
            Q_cp = F.normalize(t.tanh(Qr[:, self.h_re :]).to(t.complex64) * rot_in, dim=-1)
            V_cp = Vr[:, self.h_re :].to(t.complex64) if self.unrot_v_cp else (Vr[:, self.h_re :].to(t.complex64) * rot_in)
            Zeta_cp, sN_cp, _ = causal_wy_chunk_fwd(K_cp, V_cp, Q_cp, beta[:, self.h_re :], self.lam_cp[l_idx], s0_cp, chunk_size)
            if carry_state:
                stream_state["cp"][l_idx] = sN_cp.detach()

            phi_h = (self.phi_bound * t.tanh(xn @ blk["Wphi"].T + blk["bphi"])).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp).real
            Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
            H_mid = H_cur + Y_mix @ blk["Wo"].T
            zn, _ = rms_norm_fwd(H_mid, blk["ln2"])
            H_cur = H_mid + F.gelu(zn @ blk["W1"].T, approximate="tanh") @ blk["W2"].T

        hn, _ = rms_norm_fwd(H_cur, self.ln_out)
        return hn @ self.E_out.T


def compute_long_range_recurrence_mask(streams: np.ndarray, local_win: int = 128, far_win: int = 4096) -> np.ndarray:
    """
    Boolean mask `(B, stream_len - 1)` marking target positions `t` where `target_byte = streams[b, t+1]`
    AND the exact 2-byte context `(streams[b, t], streams[b, t+1])` occurred earlier in `[t - far_win, t - local_win)`
    within the SAME Wikipedia stream, AND did NOT occur anywhere inside the recent `[t - local_win, t]` window!
    This isolates genuine long-range (`> 128`-byte) Wikipedia document memory (recurring article entities/terms)!
    """
    B, S_len = streams.shape
    T = S_len - 1
    mask = np.zeros((B, T), dtype=bool)
    # Encode consecutive byte pairs (bigrams) as uint16 in 0..65535 for O(T) exact last-seen tracking!
    bigrams = (streams[:, :-1].astype(np.int32) << 8) | streams[:, 1:].astype(np.int32)
    for b in range(B):
        last_seen = np.full(65536, -1_000_000, dtype=np.int32)
        row = bigrams[b]
        out_b = mask[b]
        for idx_t in range(T):
            bg = row[idx_t]
            dist = idx_t - last_seen[bg]
            if local_win < dist <= far_win:
                out_b[idx_t] = True
            last_seen[bg] = idx_t
    return mask


def evaluate_full_5mb_split(
    logits_fn,
    init_state_fn,
    split_streams: np.ndarray,
    long_mask: np.ndarray,
    W_eval: int,
    device: t.device,
) -> dict:
    """Evaluates frozen-weight BPB over ALL `5,000,000` split bytes + Long-Range Recurrence Subset BPB!"""
    B, S_len = split_streams.shape
    n_win = (S_len - 1) // W_eval
    st = init_state_fn(B)

    total_nll = 0.0
    total_toks = 0
    lr_nll = 0.0
    lr_toks = 0

    for w_idx in range(n_win):
        c0 = w_idx * W_eval
        chunk = t.from_numpy(split_streams[:, c0 : c0 + W_eval + 1].astype(np.int64)).to(device)
        xb, yb = chunk[:, :-1], chunk[:, 1:]
        logits = logits_fn(xb, st)
        ce = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1), reduction="none").view(B, W_eval)
        total_nll += float(ce.sum().item())
        total_toks += B * W_eval

        m_sub = t.from_numpy(long_mask[:, c0 : c0 + W_eval]).to(device)
        n_sub = int(m_sub.sum().item())
        if n_sub > 0:
            lr_nll += float(ce[m_sub].sum().item())
            lr_toks += n_sub

    return {
        "overall_bpb": round((total_nll / float(total_toks)) / math.log(2.0), 4),
        "long_range_entity_bpb": round((lr_nll / float(max(1, lr_toks))) / math.log(2.0), 4),
        "evaluated_bytes": total_toks,
        "long_range_entity_bytes": lr_toks,
    }


def evaluate_prequential_online_5mb_r23(
    mdl: SongRyeonR23Engine,
    split_streams: np.ndarray,
    long_mask: np.ndarray,
    W_online: int,
    online_lr_scale: float,
    device: t.device,
) -> dict:
    """
    Official Hutter-Prize Strictly Causal Prequential Online Evaluation (`0%` Autograd):
      For EVERY unseen window `w_idx`:
        1. Predict `logits` with `advance_state=False` (ZERO mutation of weights or states!)
        2. Score `CE(logits, yb)` strictly BEFORE `yb` touches any update!
        3. Advance states & adapt weights online via `mdl.train_step(xb, yb, ...)`!
    """
    assert not t.is_grad_enabled()
    B, S_len = split_streams.shape
    n_win = (S_len - 1) // W_online
    st = mdl.init_stream_state(B, with_rtrl=True)

    total_nll = 0.0
    total_toks = 0
    lr_nll = 0.0
    lr_toks = 0

    for w_idx in range(n_win):
        c0 = w_idx * W_online
        chunk = t.from_numpy(split_streams[:, c0 : c0 + W_online + 1].astype(np.int64)).to(device)
        xb, yb = chunk[:, :-1], chunk[:, 1:]

        # Step 1 & 2: Strictly causal prediction & scoring BEFORE online update!
        logits_pre = mdl.forward_logits_eval(xb, st, chunk_size=64, advance_state=False)
        ce = F.cross_entropy(logits_pre.reshape(-1, 256), yb.reshape(-1), reduction="none").view(B, W_online)
        total_nll += float(ce.sum().item())
        total_toks += B * W_online

        m_sub = t.from_numpy(long_mask[:, c0 : c0 + W_online]).to(device)
        n_sub = int(m_sub.sum().item())
        if n_sub > 0:
            lr_nll += float(ce[m_sub].sum().item())
            lr_toks += n_sub

        # Step 3: Online 0%-Autograd continual adaptation after scoring!
        mdl.train_step(xb, yb, st, lr_scale=online_lr_scale, chunk_size=64)

    return {
        "prequential_online_overall_bpb": round((total_nll / float(total_toks)) / math.log(2.0), 4),
        "prequential_online_long_range_bpb": round((lr_nll / float(max(1, lr_toks))) / math.log(2.0), 4),
        "evaluated_bytes": total_toks,
        "long_range_entity_bytes": lr_toks,
    }


def run_b1_intercept_ablation(train_data: np.ndarray, val_data: np.ndarray, device: t.device, ckpt_path: str, master_out: dict):
    """Experiment R23-B1: Controlled 640-step Intercept-Gap Compression at `S2_6.9M` and `S3_23.4M`."""
    B, L, C_wy, steps = 16, 256, 64, 640
    tr_streams = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_streams = val_data[: B * (len(val_data) // B)].reshape(B, -1)
    va_sub = va_streams[:, : 24 * L + 1]
    va_mask = compute_long_range_recurrence_mask(va_sub, local_win=128, far_win=4096)

    b1_res = {}
    for spec in (SPEC_6_9M, SPEC_23_4M):
        b1_res[spec.name] = {}
        for variant in ("r22", "r23_noconv", "exact_backprop_noconv", "r23_full", "exact_backprop_conv4"):
            if device.type == "cuda":
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats(device)
            t0 = time.time()

            if not variant.startswith("exact_backprop"):
                t.set_grad_enabled(False)
                mdl = SongRyeonR23Engine(spec, 256, device, seed=2027, variant=variant)
                n_p = mdl.num_parameters()
                st = mdl.init_stream_state(B, with_rtrl=(variant != "r22"))
                for step in range(1, steps + 1):
                    c0 = (step - 1) * L
                    batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                    mdl.train_step(batch[:, :-1], batch[:, 1:], st, lr_scale=cosine_warmup_schedule(step, steps, 45, 0.15), chunk_size=C_wy)
                ev = evaluate_full_5mb_split(
                    lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
                    lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
                    va_sub, va_mask, L, device,
                )
                del mdl, st
            else:
                use_c4 = (variant == "exact_backprop_conv4")
                t.set_grad_enabled(True)
                mdl_bp = ExactBackpropR23Baseline(spec, 256, device, seed=2027, use_conv4=use_c4, unrot_v_cp=True)
                n_p = sum(p.numel() for p in mdl_bp.parameters())
                st = mdl_bp.init_stream_state(B)
                for step in range(1, steps + 1):
                    c0 = (step - 1) * L
                    batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                    lrs = cosine_warmup_schedule(step, steps, 45, 0.15)
                    mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * lrs
                    mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * lrs
                    mdl_bp.opt.zero_grad(set_to_none=True)
                    logits = mdl_bp.forward_logits(batch[:, :-1], st, chunk_size=C_wy, carry_state=True)
                    loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
                    loss.backward()
                    t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
                    mdl_bp.opt.step()
                with t.no_grad():
                    ev = evaluate_full_5mb_split(
                        lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=True),
                        mdl_bp.init_stream_state,
                        va_sub, va_mask, L, device,
                    )
                t.set_grad_enabled(False)
                del mdl_bp, st

            vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
            el = round(time.time() - t0, 2)
            b1_res[spec.name][variant] = {
                "num_parameters": n_p,
                "val_bpb": ev["overall_bpb"],
                "long_range_val_bpb": ev["long_range_entity_bpb"],
                "peak_vram_mb": vram,
                "elapsed_sec": el,
                "autograd_used": variant.startswith("exact_backprop"),
            }
            print(f"[R23-B1 | {spec.name} | {variant}] params={n_p:,} | val_BPB={ev['overall_bpb']:.4f} | LR_BPB={ev['long_range_entity_bpb']:.4f} | VRAM={vram}MB | {el}s", flush=True)
            master_out["r23_b1_intercept_ablation"] = b1_res
            with open(ckpt_path, "w", encoding="utf-8") as f:
                json.dump(master_out, f, indent=2)

    return b1_res


def run_b2_full_90mb_marathon(
    train_data: np.ndarray,
    val_data: np.ndarray,
    test_data: np.ndarray,
    device: t.device,
    ckpt_path: str,
    master_out: dict,
    max_steps_override: int = 0,
):
    """
    Experiment R23-B2: Full 90,000,000-Byte Hutter Prize `enwik8` Single-Pass Marathon (`S3_23.4M`, 8 Layers)!
    Compares three paradigms across 100% of the 90MB `enwik8` training corpus (`B = 48` parallel streams):
      1. `songryeon_r23_0pct`            (`0%` Autograd, `W = 256` streaming + Cross-Chunk Forward RTRL, `3.78 GB` VRAM)
      2. `isovram_windowed_bp_w96`       (`100%` Autograd, `W = 96` stateless window at `4.18 GB` >= R23's Iso-VRAM cap)
      3. `unconstrained_tbptt_w256`      (`100%` Autograd, `W = 256` + `S.detach()` carry, `10.99 GB` = `2.91x` higher VRAM)
    """
    spec = SPEC_23_4M
    B = 48
    batch_lr_mult = 1.25  # Gentle AdamW batch-size scaling for B=48 (12,288 bytes/step) vs B=16
    # Align train, val, and test stream lengths to lcm(256, 96) = 768 so ALL methods train & evaluate on the EXACT same bytes!
    LCM_W = 768
    tr_raw = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_raw = val_data[: B * (len(val_data) // B)].reshape(B, -1)
    te_raw = test_data[: B * (len(test_data) // B)].reshape(B, -1)

    tr_T = ((tr_raw.shape[1] - 1) // LCM_W) * LCM_W
    te_T = ((te_raw.shape[1] - 1) // LCM_W) * LCM_W
    tr_streams = tr_raw[:, : tr_T + 1]
    va_Quick = va_raw[:, : 6 * LCM_W + 1]  # 4,608 bytes/stream * 48 streams = 221,184 val bytes (exact multiple of 256 & 96!)
    te_streams = te_raw[:, : te_T + 1]

    print("[Precomputing Long-Range (>128..4096 byte) Entity Recurrence Masks on 5MB Val & 5MB Test...]", flush=True)
    va_Quick_mask = compute_long_range_recurrence_mask(va_Quick, local_win=128, far_win=4096)
    te_full_mask = compute_long_range_recurrence_mask(te_streams, local_win=128, far_win=4096) if max_steps_override == 0 else va_Quick_mask

    existing_methods = master_out.get("r23_b2_full_90mb_marathon", {}).get("methods", {})
    b2_res = {
        "spec": spec.__dict__,
        "batch_streams": B,
        "lcm_aligned_bytes": True,
        "train_corpus_bytes": int(B * tr_T),
        "test_corpus_bytes": int(B * te_T),
        "methods": dict(existing_methods),
    }

    # (method_name, W_window, C_wy_chunk, carry_state)
    # Note: W=96 (C_wy=48) gives Windowed Backprop ~4.10 GB VRAM (>= SongRyeon R23's 3.87 GB Iso-VRAM ceiling!),
    # while Unconstrained TBPTT-256 uses 11.26 GB VRAM (2.91x higher VRAM than SongRyeon R23)!
    method_configs = [
        ("songryeon_r23_0pct",       256, 64, True),
        ("unconstrained_tbptt_w256", 256, 64, True),
        ("isovram_windowed_bp_w96",   96, 48, False),
    ]

    for method, W, C_wy, carry in method_configs:
        if max_steps_override == 0 and method in b2_res["methods"]:
            print(f"[RESUME] Skipping already-completed {method} from checkpoint.", flush=True)
            continue
        if device.type == "cuda":
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        curve = []
        full_steps = (tr_streams.shape[1] - 1) // W
        if max_steps_override > 0:
            total_steps = min(full_steps, max(1, (max_steps_override * 256) // W))
            ckpt_every = total_steps + 1  # Pure train throughput & VRAM check without val overhead
        else:
            total_steps = full_steps
            ckpt_every = max(1, total_steps // 10)
        warm_steps = max(100, full_steps // 40)

        if method == "songryeon_r23_0pct":
            t.set_grad_enabled(False)
            mdl = SongRyeonR23Engine(spec, 256, device, seed=2028, variant="r23_full")
            n_p = mdl.num_parameters()
            st = mdl.init_stream_state(B, with_rtrl=True)

            for step in range(1, total_steps + 1):
                c0 = (step - 1) * W
                batch = t.from_numpy(tr_streams[:, c0 : c0 + W + 1].astype(np.int64)).to(device)
                lrs = cosine_warmup_schedule(step, total_steps, warmup_steps=warm_steps, min_ratio=0.08) * batch_lr_mult
                tr_bpb = mdl.train_step(batch[:, :-1], batch[:, 1:], st, lr_scale=lrs, chunk_size=C_wy)

                if step % ckpt_every == 0 or step == total_steps:
                    q_ev = evaluate_full_5mb_split(
                        lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
                        lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
                        va_Quick, va_Quick_mask, 256, device,
                    )
                    curve.append({
                        "step": step,
                        "trained_bytes": step * B * W,
                        "train_bpb": round(tr_bpb, 4),
                        "val_bpb": q_ev["overall_bpb"],
                        "val_long_range_bpb": q_ev["long_range_entity_bpb"],
                        "elapsed_sec": round(time.time() - t0, 1),
                    })
                    print(f"  [{method} | {step}/{total_steps} ({step*B*W/1e6:.1f}MB)] val_BPB={q_ev['overall_bpb']:.4f} | LR_BPB={q_ev['long_range_entity_bpb']:.4f} | {round(time.time()-t0,1)}s", flush=True)

            vram_train = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
            train_sec = round(time.time() - t0, 2)
            if max_steps_override > 0:
                est_90mb_min = round((train_sec / total_steps) * full_steps / 60.0, 1)
                print(f"[BENCH | {method}] {total_steps} steps in {train_sec}s -> 90MB est={est_90mb_min} min | Peak VRAM={vram_train} MB", flush=True)
                del mdl, st
                continue

            frozen_test = evaluate_full_5mb_split(
                lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
                lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
                te_streams, te_full_mask, 256, device,
            )
            preq_test = evaluate_prequential_online_5mb_r23(mdl, te_streams, te_full_mask, W_online=256, online_lr_scale=0.14 * batch_lr_mult, device=device)
            del mdl, st

        else:
            t.set_grad_enabled(True)
            mdl_bp = ExactBackpropR23Baseline(spec, 256, device, seed=2028, use_conv4=True, unrot_v_cp=True)
            n_p = sum(p.numel() for p in mdl_bp.parameters())
            st = mdl_bp.init_stream_state(B)
            w_lr_scale = math.sqrt(float(W) / 256.0) * batch_lr_mult

            for step in range(1, total_steps + 1):
                c0 = (step - 1) * W
                batch = t.from_numpy(tr_streams[:, c0 : c0 + W + 1].astype(np.int64)).to(device)
                lrs = cosine_warmup_schedule(step, total_steps, warmup_steps=warm_steps, min_ratio=0.08) * w_lr_scale
                mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * lrs
                mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * lrs
                mdl_bp.opt.zero_grad(set_to_none=True)
                logits = mdl_bp.forward_logits(batch[:, :-1], st, chunk_size=C_wy, carry_state=carry)
                loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
                loss.backward()
                t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
                mdl_bp.opt.step()
                tr_bpb = float(loss.detach()) / math.log(2.0)

                if step % ckpt_every == 0 or step == total_steps:
                    with t.no_grad():
                        q_ev = evaluate_full_5mb_split(
                            lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=carry),
                            mdl_bp.init_stream_state,
                            va_Quick, va_Quick_mask, W, device,
                        )
                    curve.append({
                        "step": step,
                        "trained_bytes": step * B * W,
                        "train_bpb": round(tr_bpb, 4),
                        "val_bpb": q_ev["overall_bpb"],
                        "val_long_range_bpb": q_ev["long_range_entity_bpb"],
                        "elapsed_sec": round(time.time() - t0, 1),
                    })
                    print(f"  [{method} | {step}/{total_steps} ({step*B*W/1e6:.1f}MB)] val_BPB={q_ev['overall_bpb']:.4f} | LR_BPB={q_ev['long_range_entity_bpb']:.4f} | {round(time.time()-t0,1)}s", flush=True)

            vram_train = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
            train_sec = round(time.time() - t0, 2)
            if max_steps_override > 0:
                est_90mb_min = round((train_sec / total_steps) * full_steps / 60.0, 1)
                print(f"[BENCH | {method}] {total_steps} steps in {train_sec}s -> 90MB est={est_90mb_min} min | Peak VRAM={vram_train} MB", flush=True)
                t.set_grad_enabled(False)
                del mdl_bp, st
                continue

            with t.no_grad():
                frozen_test = evaluate_full_5mb_split(
                    lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=carry),
                    mdl_bp.init_stream_state,
                    te_streams, te_full_mask, W, device,
                )
            st_on = mdl_bp.init_stream_state(B)
            n_win_te = (te_streams.shape[1] - 1) // W
            tot_nll_on, tot_tok_on, lr_nll_on, lr_tok_on = 0.0, 0, 0.0, 0
            mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * 0.14 * w_lr_scale
            mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * 0.14 * w_lr_scale
            for w_idx in range(n_win_te):
                c0 = w_idx * W
                chunk = t.from_numpy(te_streams[:, c0 : c0 + W + 1].astype(np.int64)).to(device)
                xb, yb = chunk[:, :-1], chunk[:, 1:]
                mdl_bp.opt.zero_grad(set_to_none=True)
                logits_on = mdl_bp.forward_logits(xb, st_on, chunk_size=C_wy, carry_state=carry)
                ce_mat = F.cross_entropy(logits_on.reshape(-1, 256), yb.reshape(-1), reduction="none").view(B, W)
                tot_nll_on += float(ce_mat.detach().sum().item())
                tot_tok_on += B * W
                m_sub = t.from_numpy(te_full_mask[:, c0 : c0 + W]).to(device)
                ns = int(m_sub.sum().item())
                if ns > 0:
                    lr_nll_on += float(ce_mat.detach()[m_sub].sum().item())
                    lr_tok_on += ns
                ce_mat.mean().backward()
                t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
                mdl_bp.opt.step()

            preq_test = {
                "prequential_online_overall_bpb": round((tot_nll_on / float(tot_tok_on)) / math.log(2.0), 4),
                "prequential_online_long_range_bpb": round((lr_nll_on / float(max(1, lr_tok_on))) / math.log(2.0), 4),
                "evaluated_bytes": tot_tok_on,
                "long_range_entity_bytes": lr_tok_on,
            }
            t.set_grad_enabled(False)
            del mdl_bp, st, st_on

        b2_res["methods"][method] = {
            "num_parameters": n_p,
            "window_bytes": W,
            "carry_state": carry,
            "autograd_used": (method != "songryeon_r23_0pct"),
            "peak_train_vram_mb": vram_train,
            "train_90mb_elapsed_sec": train_sec,
            "frozen_5mb_test": frozen_test,
            "prequential_online_5mb_test": preq_test,
            "learning_curve_90mb": curve,
        }
        print(
            f"=== [R23-B2 DONE | {method}] Frozen_Test_BPB={frozen_test['overall_bpb']:.4f} (LongRange={frozen_test['long_range_entity_bpb']:.4f}) | "
            f"Prequential_Online_BPB={preq_test['prequential_online_overall_bpb']:.4f} (LongRange={preq_test['prequential_online_long_range_bpb']:.4f}) | "
            f"VRAM={vram_train}MB | {train_sec}s ===",
            flush=True,
        )
        master_out["r23_b2_full_90mb_marathon"] = b2_res
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(master_out, f, indent=2)

    return b2_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data_arxiv/enwik8")
    ap.add_argument("--out", type=str, default="results/results_round23_enwik8_90mb.json")
    ap.add_argument("--load-b1", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--skip-b1", action="store_true")
    ap.add_argument("--skip-b2", action="store_true")
    args = ap.parse_args()

    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")

    # Startup strict IEEE FP32 Parity, Batched-WY Adjoint Exactness, & Causality Self-Audit
    t.set_grad_enabled(False)
    m_r23 = SongRyeonR23Engine(SPEC_6_9M, 256, device, seed=11, variant="r23_full")
    t.set_grad_enabled(True)
    m_bp = ExactBackpropR23Baseline(SPEC_6_9M, 256, device, seed=11, use_conv4=True, unrot_v_cp=True)
    assert m_r23.num_parameters() == sum(p.numel() for p in m_bp.parameters()), "Param parity failed!"

    x1 = t.randint(0, 256, (2, 128), device=device)
    x2 = x1.clone()
    x2[:, 68:] = (x2[:, 68:] + 71) % 256
    t.set_grad_enabled(False)
    l1 = m_r23.forward_logits_eval(x1, m_r23.init_stream_state(2), chunk_size=64, advance_state=False)
    l2 = m_r23.forward_logits_eval(x2, m_r23.init_stream_state(2), chunk_size=64, advance_state=False)
    with t.no_grad():
        l1_bp = m_bp.forward_logits(x1, m_bp.init_stream_state(2), chunk_size=64, carry_state=False)
    assert float((l1 - l1_bp).abs().max()) < 1e-4, "Forward parity between R23 and ExactBP failed!"
    assert float((l1[:, :68] - l2[:, :68]).abs().max()) < 1e-5, "Causal leakage detected in R23!"

    # Verify chunk-vectorized causal_wy_chunk_bwd_and_rtrl matches PyTorch Autograd within each chunk!
    t.set_grad_enabled(True)
    Kc_t = F.normalize(t.randn(2, 4, 128, 16, device=device, dtype=t.complex64), dim=-1).detach().requires_grad_(True)
    Vc_t = t.randn(2, 4, 128, 16, device=device, dtype=t.complex64, requires_grad=True)
    Qc_t = F.normalize(t.randn(2, 4, 128, 16, device=device, dtype=t.complex64), dim=-1).detach().requires_grad_(True)
    bc_t = t.sigmoid(t.randn(2, 4, 128, device=device)).detach().requires_grad_(True)
    S0_t = t.randn(2, 4, 16, 16, device=device, dtype=t.complex64) * 0.2
    lam_t = m_r23.lam_cp[0][:4]
    GR_t = t.randn(2, 4, 128, 16, device=device, dtype=t.complex64)
    R_ag, _, _ = causal_wy_chunk_fwd(Kc_t, Vc_t, Qc_t, bc_t, lam_t, S0_t, 64, return_cache=False)
    (R_ag.conj() * GR_t).real.sum().backward()
    t.set_grad_enabled(False)
    _, _, cb_t = causal_wy_chunk_fwd(Kc_t.detach(), Vc_t.detach(), Qc_t.detach(), bc_t.detach(), lam_t, S0_t, 64, return_cache=True)
    dK_v, dV_v, dQ_v, dB_v, _ = causal_wy_chunk_bwd_and_rtrl(GR_t, cb_t, 64)
    # Chunk 1 (64:128) has no downstream chunk, so within-chunk adjoint equals exact autograd to <1e-4!
    assert float((dK_v[:, :, 64:] - Kc_t.grad[:, :, 64:]).abs().max()) < 1e-4, "Vectorized WY dK mismatch!"
    assert float((dB_v[:, :, 64:] - bc_t.grad[:, :, 64:]).abs().max()) < 1e-4, "Vectorized WY dB mismatch!"
    del m_r23, m_bp, Kc_t, Vc_t, Qc_t, bc_t, S0_t, GR_t, R_ag, cb_t
    if device.type == "cuda":
        t.cuda.empty_cache()
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        t.set_float32_matmul_precision("high")

    raw = np.fromfile(args.data, dtype=np.uint8)
    assert len(raw) == 100_000_000
    train_data = raw[:90_000_000]
    val_data = raw[90_000_000:95_000_000]
    test_data = raw[95_000_000:100_000_000]

    master_out = {
        "campaign": "SongRyeon Round 23 — Camp 2 Overnight Full-90MB enwik8 Marathon & Long-Document Showdown",
        "gpu_name": t.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }
    prev_el = 0.0
    if args.resume:
        import os
        if os.path.exists(args.out):
            with open(args.out, "r", encoding="utf-8") as fr:
                master_out = json.load(fr)
            prev_el = sum(
                m_v.get("train_90mb_elapsed_sec", 0.0)
                for m_v in master_out.get("r23_b2_full_90mb_marathon", {}).get("methods", {}).values()
            )
    if args.load_b1 and "r23_b1_intercept_ablation" not in master_out:
        with open(args.load_b1, "r", encoding="utf-8") as fb1:
            master_out["r23_b1_intercept_ablation"] = json.load(fb1)["r23_b1_intercept_ablation"]

    t0 = time.time()
    if (not args.skip_b1) and ("r23_b1_intercept_ablation" not in master_out) and (args.bench_steps == 0):
        run_b1_intercept_ablation(train_data, val_data, device, args.out, master_out)
    if not args.skip_b2:
        run_b2_full_90mb_marathon(train_data, val_data, test_data, device, args.out, master_out, max_steps_override=args.bench_steps)
    if args.bench_steps > 0:
        return
    master_out["total_elapsed_sec"] = round(time.time() - t0 + 1674.87 + prev_el, 2)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(master_out, f, indent=2)
    print("=== ROUND 23 OVERNIGHT ENWIK8 CAMPAIGN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
