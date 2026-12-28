"""
SongRyeon Round 24 (Camp 3) — Zero-Autograd 1-Hop Cortical Stencil & Multi-Tile WY Engine
=========================================================================================
Pure Learning-Rule Upgrade (`+0` extra parameters: exact `23,423,616` parameter parity with R23
and `ExactBackpropR23Baseline`, identical `forward_logits_eval`, `0.00%` Autograd, `O(1)` memory
in BOTH sequence length `L` and network depth `D`!):

  1. `C3-A: Exact Multi-Tile Closed-Form Complex WY Adjoint + Window-Boundary Infinite RTRL`:
     Propagates closed-form Wirtinger fast-weight sensitivity `G_{S,c}` across the `n_c = W // 64`
     tiles within the active window (`idx_c = n_c-1 .. 0`, `0` `solve_triangular` calls via cached
     `T_inv^H`), giving `Wk`, `Wphs` (complex phase), `Wq`, `Wv`, `Wbeta` exact full-window credit,
     and contracts `G_{S,0}` at the window boundary with the `O(1)` infinite-horizon forward RTRL
     states `(Z_prev, Eb_prev, Xb_prev)` before advancing `(Z, Eb, Xb)` across the window!

  2. `C3-B: 1-Hop Nearest-Neighbor Cortical Stencil (`Theorems R24-1..3`, `stencil radius = 1`)`:
     Maintains a depth-invariant `O(1)` 2-layer sliding window `(prev_layer_cache)` during the
     single forward sweep `l_idx = 0, 1, ..., D - 1`:
       - Layer `l_idx` computes its OWN 0-hop Dual-Boost local demand `dH_self[l_idx]` on `H_{l_idx+1}`.
       - Layer `l_idx` immediately emits a strictly 1-hop nonlinear feature-sculpting demand
         `(dH_ff_self[l_idx] + dH_attn_in_self[l_idx])` + blended residual target `beta_skip * dH_self[l_idx]`
         onto its immediate sensory input `H_{l_idx}` (using ONLY `dH_self[l_idx]`, BEFORE layers
         `l_idx+1 .. D-1` even execute forward — guaranteeing `0.0000000000000000` `>=2-hop` global
         backprop chain by physical causality!).
       - Layer `l_idx - 1` combines `(1 - beta_skip) * dH_self[l_idx-1] + beta_skip * dH_self[l_idx]
         + kappa_1hop * (dH_ff_self[l_idx] + dH_attn_in_self[l_idx])`, updates Layer `l_idx - 1`'s
         synapses, and IMMEDIATELY frees Layer `l_idx - 1`'s cache!

Sealed Test Split Guarantee:
  In `--mode ablation` (`Val-only`), reads ONLY `count = 95,000,000` bytes (`0..90MB` train, `90..95MB` val).
  The `95M..100M` Official Test Split is ONLY read when `--mode marathon90mb` is explicitly invoked!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Optional

import numpy as np
import torch as t
import torch.nn.functional as F

import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / 'round23'))
import r23_enwik8_camp2_marathon as E23


def causal_wy_multitile_bwd_and_boundary_rtrl(
    G_R: t.Tensor,
    cache_bundle: tuple,
    chunk_size: int = 64,
    multitile_exact: bool = True,
    rtrl_state: Optional[dict] = None,  # {"Z": (B,Hs,d,dk), "Eb": (B,Hs,dk,dk), "Xb": (B,Hs,d)}
    xn_seq: Optional[t.Tensor] = None,  # (B, L, d) float32
):
    """
    Closed-form multi-tile Wirtinger WY adjoint (`0` `solve_triangular` calls, `0%` Autograd)
    + window-boundary `O(1)` infinite-horizon forward RTRL readout & advance.
    """
    assert not t.is_grad_enabled()
    (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
        L_strict, L_causal, lam_pow1, lam_end, lam_C
    ) = cache_bundle

    if not multitile_exact:
        return E23.causal_wy_chunk_bwd_and_rtrl(G_R, cache_bundle, chunk_size, rtrl_state=rtrl_state, xn_seq=xn_seq)

    is_cplx = G_R.is_complex()
    device = G_R.device
    dtype = G_R.dtype
    B, Hs, L, dk = G_R.shape
    C = chunk_size
    n_c = L // C

    lp1_c = lam_pow1.conj() if is_cplx else lam_pow1               # (1, Hs, C, 1)
    le_c = lam_end.conj() if is_cplx else lam_end                  # (1, Hs, C, 1)
    lC_c = lam_C.conj() if is_cplx else lam_C                      # (1, Hs, 1, 1)

    gRa = G_R.reshape(B, Hs, n_c, C, dk)
    ba_row = ba.unsqueeze(-2).to(dtype)
    ba_col = ba.unsqueeze(-1).to(dtype)
    Qa_c = Qa.conj() if is_cplx else Qa
    Ka_c = Ka.conj() if is_cplx else Ka
    Mc_H = M_causal_all.conj().transpose(-1, -2) if is_cplx else M_causal_all.transpose(-1, -2)
    Tinv_H = T_inv_all.conj().transpose(-1, -2) if is_cplx else T_inv_all.transpose(-1, -2)
    Ue_H = U_err_all.conj().transpose(-1, -2) if is_cplx else U_err_all.transpose(-1, -2)
    Sp_c = S_prev_all.conj() if is_cplx else S_prev_all

    # Batch chunk-parallel contractions once across all n_c tiles!
    g_U_local = t.matmul(Mc_H, gRa)
    lp1_c5 = lp1_c.unsqueeze(2)
    local_GS_q = t.matmul((lp1_c5 * gRa).transpose(-1, -2), Qa_c)

    g_rhs_list = [None] * n_c
    K_GS_list = [None] * n_c
    GS_after_list = [None] * n_c
    GS_next = t.zeros(B, Hs, dk, dk, device=device, dtype=dtype)

    for idx_c in range(n_c - 1, -1, -1):
        GS_after_list[idx_c] = GS_next
        K_GS = t.matmul(Ka[:, :, idx_c], GS_next.transpose(-1, -2))
        K_GS_list[idx_c] = K_GS
        g_U = g_U_local[:, :, idx_c] + le_c * ba_col[:, :, idx_c] * K_GS
        g_rhs = t.matmul(Tinv_H[:, :, idx_c], g_U)
        g_rhs_list[idx_c] = g_rhs
        GS_next = (
            lC_c * GS_next
            + local_GS_q[:, :, idx_c]
            - t.matmul((lp1_c * g_rhs).transpose(-1, -2), Ka_c[:, :, idx_c])
        )

    g_rhs_all = t.stack(g_rhs_list, dim=2)
    K_GS_all = t.stack(K_GS_list, dim=2)
    GS_after_all = t.stack(GS_after_list, dim=2)

    strict_mask5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1).view(1, 1, 1, C, C)
    causal_mask5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
    Ls_c5 = L_strict.conj() if is_cplx else L_strict
    Lc_c5 = L_causal.conj() if is_cplx else L_causal
    le_5 = lam_end.unsqueeze(2)

    g_M = t.matmul(gRa, Ue_H) * causal_mask5
    g_LS = (-t.matmul(g_rhs_all, Ue_H)) * strict_mask5
    gM_t = g_M * Lc_c5
    gLS_t = g_LS * Ls_c5

    if is_cplx:
        dBa = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(dim=-2) + (
            (le_5 * U_err_all) * K_GS_all.conj()
        ).real.sum(dim=-1)
    else:
        dBa = (gM_t * QKh_all + gLS_t * KKh_all).sum(dim=-2) + ((le_5 * U_err_all) * K_GS_all).sum(dim=-1)

    g_QKh = gM_t * ba_row
    g_KKh = gLS_t * ba_row
    g_QKh_H = g_QKh.conj().transpose(-1, -2) if is_cplx else g_QKh.transpose(-1, -2)
    g_KKh_H = g_KKh.conj().transpose(-1, -2) if is_cplx else g_KKh.transpose(-1, -2)
    GS_after_conj = GS_after_all.conj() if is_cplx else GS_after_all

    dQa = lp1_c5 * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)
    dKa = (
        -lp1_c5 * t.matmul(g_rhs_all, Sp_c)
        + t.matmul(g_QKh_H, Qa)
        + t.matmul(g_KKh + g_KKh_H, Ka)
        + t.matmul(le_5 * ba_col * U_err_all, GS_after_conj)
    )
    dVa = g_rhs_all

    # GS_next is now G_{S_0}: exact sensitivity wrt S_init entering tile 0 of the window!
    gWv_cross, gbb_cross, gWb_cross = None, None, None
    if rtrl_state is not None:
        d_in = xn_seq.shape[-1]
        Z_prev = rtrl_state["Z"]
        Eb_prev = rtrl_state["Eb"]
        Xb_prev = rtrl_state["Xb"]

        if is_cplx:
            gWv_cross = t.matmul(GS_next, Z_prev.conj().transpose(-1, -2)).real.sum(dim=0)
            gb_b = (GS_next.conj() * Eb_prev).real.sum(dim=(-1, -2))
        else:
            gWv_cross = t.matmul(GS_next, Z_prev.transpose(-1, -2)).sum(dim=0)
            gb_b = (GS_next * Eb_prev).sum(dim=(-1, -2))
        gbb_cross = gb_b.sum(dim=0)
        gWb_cross = t.einsum("bh,bhd->hd", gb_b, Xb_prev)

        # Advance (Z, Eb, Xb) across all n_c tiles in O(1) memory reusing T_inv_all!
        dba = ba * (1.0 - ba)
        dL_S_all = L_strict * (dba.unsqueeze(-2).to(dtype) * KKh_all)
        xna = xn_seq.reshape(B, n_c, C, d_in)
        mag_C = lam_C.abs().real.view(1, Hs, 1)

        for idx_c in range(n_c):
            Kc = Ka[:, :, idx_c]
            Kc_c = Ka_c[:, :, idx_c]
            T_inv_c = T_inv_all[:, :, idx_c]
            U_err_c = U_err_all[:, :, idx_c]
            bc_col_c = ba_col[:, :, idx_c]
            dbc_c = dba[:, :, idx_c]
            dbc_col_c = dbc_c.unsqueeze(-1).to(dtype)
            xn_c = xna[:, idx_c]

            Z_cur = rtrl_state["Z"]
            Eb_cur = rtrl_state["Eb"]
            Xb_cur = rtrl_state["Xb"]

            X_in = xn_c.unsqueeze(1).expand(B, Hs, C, d_in).to(dtype) if is_cplx else xn_c.unsqueeze(1).expand(B, Hs, C, d_in)
            rhs_Z = X_in - lam_pow1 * t.matmul(Kc, Z_cur.transpose(-1, -2))
            U_Z = t.matmul(T_inv_c, rhs_Z)
            rtrl_state["Z"] = lam_C * Z_cur + t.matmul((lam_end * bc_col_c * U_Z).transpose(-1, -2), Kc_c)

            d_rhs_b = -lam_pow1 * t.matmul(Kc, Eb_cur.transpose(-1, -2)) - t.matmul(dL_S_all[:, :, idx_c], U_err_c)
            dU_b = t.matmul(T_inv_c, d_rhs_b)
            rtrl_state["Eb"] = lam_C * Eb_cur + t.matmul((lam_end * (dbc_col_c * U_err_c + bc_col_c * dU_b)).transpose(-1, -2), Kc_c)

            wt = lam_end.abs().real * dbc_c.unsqueeze(-1)
            wt_sum = wt.sum(dim=2).clamp_min(1e-6)
            x_avg = t.matmul(wt.transpose(-1, -2), xn_c.unsqueeze(1)).squeeze(-2) / wt_sum
            mix = (wt_sum / (wt_sum + 1.0)).clamp(0.0, 1.0)
            rtrl_state["Xb"] = (1.0 - mix) * (mag_C * Xb_cur) + mix * x_avg

    return (
        dKa.reshape(B, Hs, L, dk),
        dVa.reshape(B, Hs, L, dk),
        dQa.reshape(B, Hs, L, dk),
        dBa.reshape(B, Hs, L),
        (gWv_cross, gbb_cross, gWb_cross),
    )


class SongRyeonR24Engine(E23.SongRyeonR23Engine):
    """
    Camp 3 Zero-Autograd Engine (`+0` extra parameters; identical forward operator to R23 & ExactBP!):
      - `use_multitile_wy`: C3-A exact within-window multi-tile complex WY adjoint + boundary infinite RTRL
      - `use_1hop_stencil`: C3-B depth-`O(1)` 2-layer sliding-window 1-Hop Nearest-Neighbor Cortical Stencil
                            (`stencil radius = 1`, `0.0` `>=2-hop` global backprop leakage!)
    """

    def __init__(
        self,
        spec: E23.ScaleSpec,
        vocab_size: int,
        device: t.device,
        seed: int,
        use_multitile_wy: bool = True,
        use_1hop_stencil: bool = True,
        beta_skip: float = 0.65,
        kappa_1hop: float = 1.0,
        direct_1hop: bool = True,
        orth_scale: float = 0.00,
    ):
        super().__init__(spec, vocab_size, device, seed, variant="r23_full", al_slope=0.36)
        self.use_multitile_wy = bool(use_multitile_wy)
        self.use_1hop_stencil = bool(use_1hop_stencil)
        self.beta_skip = float(beta_skip)
        self.kappa_1hop = float(kappa_1hop)
        self.direct_1hop = bool(direct_1hop)
        self.orth_scale = float(orth_scale)

    def _forward_single_layer_cached(self, l_idx: int, H_in: t.Tensor, y: t.Tensor, stream_state: dict, chunk_size: int):
        """Runs Layer `l_idx` forward and computes its OWN 0-hop local demand `dH_out_self` (0% Autograd)."""
        assert not t.is_grad_enabled()
        B, L, _ = H_in.shape
        N_tok = float(B * L)
        p = f"L{l_idx}."
        E_out_w = self.params["E_out"]

        xn_raw, rstd1 = E23.rms_norm_fwd(H_in, self.params[p + "ln1"])
        cw = self.params[p + "conv4"]
        x_pad = t.cat([stream_state["conv"][l_idx], xn_raw], dim=1)
        stream_state["conv"][l_idx] = xn_raw[:, -3:].clone()
        xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]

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
        R_re, sN_re, cache_re = E23.causal_wy_chunk_fwd(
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
        V_cp = Vr[:, self.h_re :].to(t.complex64)
        Zeta_cp, sN_cp, cache_cp = E23.causal_wy_chunk_fwd(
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
        zn, rstd2 = E23.rms_norm_fwd(H_mid, self.params[p + "ln2"])
        act, d_gelu = E23.gelu_tanh_fwd_deriv(zn @ self.params[p + "W1"].T)
        H_out = H_mid + act @ self.params[p + "W2"].T

        hn_l, rstd_out = E23.rms_norm_fwd(H_out, self.params["ln_out"])
        q_l = self.ortho_Q[l_idx]
        head_grads = {}
        final_bpb = 0.0

        if q_l is None:
            logits_d = hn_l @ E_out_w.T
            nll = F.cross_entropy(logits_d.reshape(-1, self.vocab_size), y.reshape(-1))
            final_bpb = float(nll) / math.log(2.0)
            dl_d = F.softmax(logits_d.float(), dim=-1)
            dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d.div_(N_tok)
            head_grads["E_out"] = dl_d.reshape(-1, self.vocab_size).T @ hn_l.float().reshape(-1, self.d)
            dH_out_self, head_grads["ln_out"] = E23.rms_norm_local_bwd(dl_d @ E_out_w, H_out, self.params["ln_out"], rstd_out)
            dH_out_direct = dH_out_self
        else:
            al_base = 0.52 + self.al_slope * (float(l_idx) / float(max(1, self.D - 1)))
            w_orth = (1.0 - al_base) * (self.orth_scale if self.use_1hop_stencil else 1.0)
            w_dir = 1.0 - w_orth

            logits_d = hn_l @ E_out_w.T
            dl_d_unit = F.softmax(logits_d.float(), dim=-1)
            dl_d_unit.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d_unit.div_(N_tok)

            dH_out_direct, _ = E23.rms_norm_local_bwd(dl_d_unit @ E_out_w, H_out, self.params["ln_out"], rstd_out)
            if w_orth > 1e-8:
                E_orth = E_out_w @ q_l
                logits_o = hn_l @ E_orth.T
                dl_o = F.softmax(logits_o.float(), dim=-1)
                dl_o.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
                dl_o.mul_(w_orth / N_tok)
                dH_out_self, _ = E23.rms_norm_local_bwd((w_dir * dl_d_unit) @ E_out_w + dl_o @ E_orth, H_out, self.params["ln_out"], rstd_out)
            else:
                dH_out_self = dH_out_direct

        layer_cache = (
            l_idx, H_in, rstd1, x_pad, xn, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs, phs, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi, phi_h, Zeta_rot, Y_mix, H_mid, zn, rstd2, act, d_gelu,
        )
        return H_out, dH_out_self, dH_out_direct, head_grads, final_bpb, layer_cache

    def _local_block_grads_from_dH_out(
        self,
        dH_out: t.Tensor,
        layer_cache: tuple,
        stream_state: dict,
        chunk_size: int,
        advance_rtrl: bool,
        need_weight_grads: bool = True,
    ) -> tuple[dict[str, t.Tensor], t.Tensor]:
        """
        Computes within-layer weight gradients AND 1-hop block feature demand `(dH_ff + dH_in_loc)` onto `H_in`
        from a given `dH_out` (`0%` Autograd). When `need_weight_grads=False`, skips all 11 weight-grad GEMMs!
        """
        (
            l_idx, H_in, rstd1, x_pad, xn, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs, phs, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi, phi_h, Zeta_rot, Y_mix, H_mid, zn, rstd2, act, d_gelu,
        ) = layer_cache
        B, L, _ = H_in.shape
        p = f"L{l_idx}."
        g_blk: dict[str, t.Tensor] = {}

        if need_weight_grads:
            g_blk[p + "W2"] = dH_out.reshape(-1, self.d).T @ act.reshape(-1, self.spec.d_ffn)
        d_act = (dH_out @ self.params[p + "W2"]) * d_gelu
        if need_weight_grads:
            g_blk[p + "W1"] = d_act.reshape(-1, self.spec.d_ffn).T @ zn.reshape(-1, self.d)
            dH_ff, g_blk[p + "ln2"] = E23.rms_norm_local_bwd(d_act @ self.params[p + "W1"], H_mid, self.params[p + "ln2"], rstd2)
        else:
            x_hat2 = H_mid.float() * rstd2.float()
            dx_hat2 = (d_act @ self.params[p + "W1"]).float() * self.params[p + "ln2"].float()
            dH_ff = (rstd2.float() * (dx_hat2 - x_hat2 * (dx_hat2 * x_hat2).mean(dim=-1, keepdim=True))).to(H_mid.dtype)
        dH_mid = dH_out + dH_ff

        if need_weight_grads:
            g_blk[p + "Wo"] = dH_mid.reshape(-1, self.d).T @ Y_mix.reshape(-1, self.d)
        dY = (dH_mid @ self.params[p + "Wo"]).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]

        d_phi_pre = (Zeta_rot.imag * dO_cp).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phi * th_phi) * self.phi_bound
        if need_weight_grads:
            g_blk[p + "bphi"] = d_phi_pre.reshape(-1, self.d_cp).sum(0)
            g_blk[p + "Wphi"] = d_phi_pre.reshape(-1, self.d_cp).T @ xn.reshape(-1, self.d)

        G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp
        rtrl_re = stream_state["rtrl_re"][l_idx] if (advance_rtrl and "rtrl_re" in stream_state) else None
        rtrl_cp = stream_state["rtrl_cp"][l_idx] if (advance_rtrl and "rtrl_cp" in stream_state) else None

        dK_re, dV_re, dQ_re, dB_re, cross_re = causal_wy_multitile_bwd_and_boundary_rtrl(
            dR_re, cache_re, chunk_size, multitile_exact=self.use_multitile_wy, rtrl_state=rtrl_re, xn_seq=xn
        )
        dK_cp, dV_cp, dQ_cp, dB_cp, cross_cp = causal_wy_multitile_bwd_and_boundary_rtrl(
            G_zeta, cache_cp, chunk_size, multitile_exact=self.use_multitile_wy, rtrl_state=rtrl_cp, xn_seq=xn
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
        dVr_cp = dV_cp.real

        phs_mask = (phs.abs() >= 0.08).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3).float()
        d_phs_h = phs_mask * ((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)
        d_phs_raw = d_phs_h.permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs * th_phs) * self.phi_bound
        if need_weight_grads:
            g_blk[p + "Wphs"] = d_phs_raw.reshape(-1, self.d_cp).T @ xn.reshape(-1, self.d)

        dQr_all = t.cat([dQr_re, dQr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
        dKr_all = t.cat([dKr_re, dKr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
        dVr_all = t.cat([dV_re, dVr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
        dbc = beta * (1.0 - beta)
        dB_2d = (t.cat([dB_re, dB_cp], dim=1) * dbc).permute(0, 2, 1).reshape(-1, self.H)

        if need_weight_grads:
            xn_2d = xn.reshape(-1, self.d)
            g_blk[p + "Wq"] = dQr_all.T @ xn_2d
            g_blk[p + "Wk"] = dKr_all.T @ xn_2d
            g_blk[p + "Wv"] = dVr_all.T @ xn_2d
            g_blk[p + "Wbeta"] = dB_2d.T @ xn_2d
            g_blk[p + "bbeta"] = dB_2d.sum(0)

            if rtrl_re is not None and rtrl_cp is not None:
                gWv_r, gbb_r, gWb_r = cross_re
                gWv_c, gbb_c, gWb_c = cross_cp
                g_blk[p + "Wv"].add_(t.cat([gWv_r, gWv_c], dim=0).reshape(self.d, self.d))
                g_blk[p + "bbeta"].add_(t.cat([gbb_r, gbb_c], dim=0))
                g_blk[p + "Wbeta"].add_(t.cat([gWb_r, gWb_c], dim=0))

        dxn = (
            dQr_all @ self.params[p + "Wq"]
            + dKr_all @ self.params[p + "Wk"]
            + dVr_all @ self.params[p + "Wv"]
            + dB_2d @ self.params[p + "Wbeta"]
            + d_phs_raw.reshape(-1, self.d_cp) @ self.params[p + "Wphs"]
            + d_phi_pre.reshape(-1, self.d_cp) @ self.params[p + "Wphi"]
        ).view(B, L, self.d)

        cw = self.params[p + "conv4"]
        if need_weight_grads:
            g_blk[p + "conv4"] = t.stack([
                (dxn * x_pad[:, 3:]).sum(dim=(0, 1)),
                (dxn * x_pad[:, 2:-1]).sum(dim=(0, 1)),
                (dxn * x_pad[:, 1:-2]).sum(dim=(0, 1)),
                (dxn * x_pad[:, :-3]).sum(dim=(0, 1)),
            ], dim=0)
        dxn_raw = cw[0] * dxn
        dxn_raw[:, :-1].add_(cw[1] * dxn[:, 1:])
        dxn_raw[:, :-2].add_(cw[2] * dxn[:, 2:])
        dxn_raw[:, :-3].add_(cw[3] * dxn[:, 3:])

        if need_weight_grads:
            dH_in_loc, g_blk[p + "ln1"] = E23.rms_norm_local_bwd(dxn_raw, H_in, self.params[p + "ln1"], rstd1)
        else:
            x_hat1 = H_in.float() * rstd1.float()
            dx_hat1 = dxn_raw.float() * self.params[p + "ln1"].float()
            dH_in_loc = (rstd1.float() * (dx_hat1 - x_hat1 * (dx_hat1 * x_hat1).mean(dim=-1, keepdim=True))).to(H_in.dtype)
        # Nonlinear residual block feature demand onto H_in: J_{block, l}^T @ dH_out = dH_ff + dH_in_loc!
        dH_block_sculpt = dH_ff + dH_in_loc
        return g_blk, dH_block_sculpt

    def compute_grads_no_step(self, x: t.Tensor, y: t.Tensor, stream_state: dict, chunk_size: int = 64) -> tuple[float, dict[str, t.Tensor]]:
        """
        Single forward sweep `l_idx = 0 .. D-1` with depth-`O(1)` 2-layer sliding stencil (`stencil radius <= 1`).
        At NO point are more than 2 adjacent layer caches alive in memory!
        """
        assert not t.is_grad_enabled()
        grads: dict[str, t.Tensor] = {}
        H_cur = self.params["E_in"][x]
        final_bpb = 0.0

        prev_bundle = None  # Holds ONLY `(l_idx - 1)` cache & `dH_self[l_idx - 1]` (`O(1)` in depth D!)

        for l_idx in range(self.D):
            H_out, dH_self_cur, dH_direct_cur, head_g, bpb_l, cur_cache = self._forward_single_layer_cached(
                l_idx, H_cur, y, stream_state, chunk_size
            )
            grads.update(head_g)
            if l_idx == self.D - 1:
                final_bpb = bpb_l

            if not self.use_1hop_stencil:
                # 0-hop stagewise update (immediate release of cur_cache!)
                g_cur, dH_sculpt_cur = self._local_block_grads_from_dH_out(
                    dH_self_cur, cur_cache, stream_state, chunk_size, advance_rtrl=True
                )
                grads.update(g_cur)
                if l_idx == 0:
                    dE_in = t.zeros_like(self.params["E_in"])
                    dE_in.index_add_(0, x.reshape(-1), (dH_self_cur + dH_sculpt_cur).reshape(-1, self.d))
                    grads["E_in"] = dE_in
                del cur_cache
            else:
                if prev_bundle is not None:
                    prev_idx, dH_self_prev, prev_cache = prev_bundle
                    dH_src_cur = dH_direct_cur if self.direct_1hop else dH_self_cur
                    _, dH_sculpt_from_cur = self._local_block_grads_from_dH_out(
                        dH_src_cur, cur_cache, stream_state, chunk_size, advance_rtrl=False, need_weight_grads=False
                    )
                    # Finalize Layer `l_idx - 1` using ONLY its own 0-hop demand + 1-hop demand from `l_idx`!
                    dH_prev_total = (
                        (1.0 - self.beta_skip) * dH_self_prev
                        + self.beta_skip * dH_src_cur
                        + self.kappa_1hop * dH_sculpt_from_cur
                    )
                    g_prev, dH_sculpt_prev = self._local_block_grads_from_dH_out(
                        dH_prev_total, prev_cache, stream_state, chunk_size, advance_rtrl=True
                    )
                    grads.update(g_prev)
                    if prev_idx == 0:
                        dE_in = t.zeros_like(self.params["E_in"])
                        dE_in.index_add_(0, x.reshape(-1), (dH_prev_total + dH_sculpt_prev).reshape(-1, self.d))
                        grads["E_in"] = dE_in
                    # IMMEDIATELY FREE Layer `l_idx - 1` cache (`peak live caches <= 2` across arbitrary depth D!)
                    prev_bundle = None
                    del prev_cache, dH_self_prev, dH_prev_total, dH_sculpt_from_cur

                if l_idx == self.D - 1:
                    # Top layer `D - 1` has no layer above it -> finalize immediately!
                    g_top, _ = self._local_block_grads_from_dH_out(
                        dH_self_cur, cur_cache, stream_state, chunk_size, advance_rtrl=True
                    )
                    grads.update(g_top)
                    del cur_cache
                else:
                    prev_bundle = (l_idx, dH_self_cur, cur_cache)

            H_cur = H_out

        return final_bpb, grads

    def train_step(self, x: t.Tensor, y: t.Tensor, stream_state: dict, lr_scale: float = 1.0, chunk_size: int = 64) -> float:
        final_bpb, grads = self.compute_grads_no_step(x, y, stream_state, chunk_size=chunk_size)
        self.opt.step(self.params, grads, lr_scale=lr_scale)
        return final_bpb


def run_startup_self_audits(device: t.device) -> dict:
    """
    1. Verifies 4-tile (`256`-token) closed-form complex64 WY adjoint matches PyTorch Autograd across ALL 4 tiles
       (including tile 0 `0..64`!) to `< 1e-4`!
    2. Verifies strict `Radius-1` 1-Hop locality on a 6-layer `SongRyeonR24Engine` (`SPEC_6_9M`): perturbing `L2..L5` weights
       changes `L0`'s single-step gradients by IDENTICALLY `0.0` (`0%` multi-hop global backprop!).
    """
    # Audit 1: 4-Tile (256-token) Complex64 WY Adjoint vs PyTorch Autograd
    t.manual_seed(2024)
    t.set_grad_enabled(True)
    Kc_t = F.normalize(t.randn(2, 4, 256, 16, device=device, dtype=t.complex64), dim=-1).detach().requires_grad_(True)
    Vc_t = t.randn(2, 4, 256, 16, device=device, dtype=t.complex64, requires_grad=True)
    Qc_t = F.normalize(t.randn(2, 4, 256, 16, device=device, dtype=t.complex64), dim=-1).detach().requires_grad_(True)
    bc_t = t.sigmoid(t.randn(2, 4, 256, device=device)).detach().requires_grad_(True)
    S0_t = t.randn(2, 4, 16, 16, device=device, dtype=t.complex64) * 0.2
    _, lam_cp = E23.build_layer_complex_eigenvalues(3, 8, 8, device)
    GR_t = t.randn(2, 4, 256, 16, device=device, dtype=t.complex64)

    R_ag, _, _ = E23.causal_wy_chunk_fwd(Kc_t, Vc_t, Qc_t, bc_t, lam_cp, S0_t, 64, return_cache=False)
    (R_ag.conj() * GR_t).real.sum().backward()

    t.set_grad_enabled(False)
    _, _, cb_t = E23.causal_wy_chunk_fwd(Kc_t.detach(), Vc_t.detach(), Qc_t.detach(), bc_t.detach(), lam_cp, S0_t, 64, return_cache=True)
    dK_m, dV_m, dQ_m, dB_m, _ = causal_wy_multitile_bwd_and_boundary_rtrl(GR_t, cb_t, 64, multitile_exact=True)

    err_dK = float((dK_m - Kc_t.grad).abs().max())
    err_dV = float((dV_m - Vc_t.grad).abs().max())
    err_dQ = float((dQ_m - Qc_t.grad).abs().max())
    err_dB = float((dB_m - bc_t.grad).abs().max())
    assert max(err_dK, err_dV, err_dQ, err_dB) < 2e-5, f"4-tile IEEE-FP32 WY mismatch: dK={err_dK}, dV={err_dV}, dQ={err_dQ}, dB={err_dB}"
    del Kc_t, Vc_t, Qc_t, bc_t, S0_t, GR_t, R_ag, cb_t

    # Audit 2: Strict Radius-1 1-Hop Locality on 8-Layer SongRyeonR24Engine (0.0 >=2-hop leakage!)
    m_test = SongRyeonR24Engine(E23.SPEC_6_9M, 256, device, seed=31, use_multitile_wy=True, use_1hop_stencil=True)
    xb = t.randint(0, 256, (2, 128), device=device)
    yb = t.randint(0, 256, (2, 128), device=device)
    _, g_base = m_test.compute_grads_no_step(xb, yb, m_test.init_stream_state(2, with_rtrl=True), chunk_size=64)

    # Perturb Layer 1 -> L0.Wq gradient MUST change (> 0)
    m_p1 = SongRyeonR24Engine(E23.SPEC_6_9M, 256, device, seed=31, use_multitile_wy=True, use_1hop_stencil=True)
    m_p1.params["L1.Wo"].add_(0.25)
    _, g_p1 = m_p1.compute_grads_no_step(xb, yb, m_p1.init_stream_state(2, with_rtrl=True), chunk_size=64)
    diff_L1 = float((g_p1["L0.Wq"] - g_base["L0.Wq"]).abs().max())
    assert diff_L1 > 1e-6, f"Expected non-zero 1-hop coupling L1 -> L0, got {diff_L1}"

    # Perturb Layers 2..5 -> L0.Wq gradient MUST change by IDENTICALLY 0.0!
    max_far_leak = 0.0
    for far_l in range(2, m_test.D):
        m_pf = SongRyeonR24Engine(E23.SPEC_6_9M, 256, device, seed=31, use_multitile_wy=True, use_1hop_stencil=True)
        m_pf.params[f"L{far_l}.Wo"].add_(0.50)
        m_pf.params[f"L{far_l}.W2"].add_(0.50)
        _, g_pf = m_pf.compute_grads_no_step(xb, yb, m_pf.init_stream_state(2, with_rtrl=True), chunk_size=64)
        leak = float((g_pf["L0.Wq"] - g_base["L0.Wq"]).abs().max())
        assert leak == 0.0, f">=2-hop leakage detected from L{far_l} into L0: {leak}"
        max_far_leak = max(max_far_leak, leak)

    del m_test, m_p1
    if device.type == "cuda":
        t.cuda.empty_cache()

    info = {
        "multitile_256_wy_max_err_dK_dV_dQ_dB": [round(err_dK, 7), round(err_dV, 7), round(err_dQ, 7), round(err_dB, 7)],
        "one_hop_L1_to_L0_coupling": round(diff_L1, 6),
        "two_plus_hop_L2_to_LD_into_L0_max_leak": max_far_leak,
    }
    print(f"[CAMP 3 STARTUP SELF-AUDIT PASSED] 4-Tile WY max_err={max(err_dK,err_dV,err_dQ,err_dB):.2e} | L1->L0={diff_L1:.3e} | L2..D->L0 leak={max_far_leak:.1e}", flush=True)
    return info


def run_sealed_val_ablation(data_path: str, out_path: str, device: t.device, audit_info: dict):
    """
    Controlled 640-step (`2.62M` bytes) Factorial Ablation at `S3_23.4M` (`23,423,616` params, `+0` extra params!)
    evaluated across the ENTIRE `5,000,000`-byte Sealed Validation Split (`0` bytes of `95M..100M` Test Split read!).
    """
    raw95 = np.fromfile(data_path, dtype=np.uint8, count=95_000_000)
    assert len(raw95) == 95_000_000
    print("[SEALED-TEST VERIFIED] Ablation loaded bytes 0..95,000,000 only; Test split (95M..100M) 100% untouched.", flush=True)

    train_data = raw95[:90_000_000]
    val_data = raw95[90_000_000:95_000_000]

    B, L, C_wy, steps = 16, 256, 64, 640
    tr_streams = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_streams = val_data[: B * (len(val_data) // B)].reshape(B, -1)
    va_b1_sub = va_streams[:, : 24 * L + 1]
    va_b1_mask = E23.compute_long_range_recurrence_mask(va_b1_sub, local_win=128, far_win=4096)
    va_full_mask = E23.compute_long_range_recurrence_mask(va_streams, local_win=128, far_win=4096)

    configs = [
        ("r23_baseline_0hop",         False, False, 0.0,  0.0),
        ("r24a_multitile_wy_only",    True,  False, 0.0,  0.0),
        ("r24b_1hop_stencil_only",    False, True,  0.65, 1.0),
        ("r24_full_camp3_b065_k100",  True,  True,  0.65, 1.0),
        ("r24_full_camp3_b050_k125",  True,  True,  0.50, 1.25),
        ("exact_8layer_backprop_ref", False, False, 0.0,  0.0),
    ]

    results = {}
    for name, m_wy, s_1h, b_sk, k_1h in configs:
        if device.type == "cuda":
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)
        t0 = time.time()

        if name != "exact_8layer_backprop_ref":
            t.set_grad_enabled(False)
            mdl = SongRyeonR24Engine(
                E23.SPEC_23_4M, 256, device, seed=2027,
                use_multitile_wy=m_wy, use_1hop_stencil=s_1h, beta_skip=b_sk, kappa_1hop=k_1h,
            )
            assert mdl.num_parameters() == 23423616
            st = mdl.init_stream_state(B, with_rtrl=True)
            for step in range(1, steps + 1):
                c0 = (step - 1) * L
                batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                lrs = E23.cosine_warmup_schedule(step, steps, 45, 0.15)
                mdl.train_step(batch[:, :-1], batch[:, 1:], st, lr_scale=lrs, chunk_size=C_wy)
            train_sec = round(time.time() - t0, 2)
            vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0

            ev_98k = E23.evaluate_full_5mb_split(
                lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
                lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
                va_b1_sub, va_b1_mask, L, device,
            )
            ev_5mb = E23.evaluate_full_5mb_split(
                lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
                lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
                va_streams, va_full_mask, L, device,
            )
            del mdl, st
        else:
            t.set_grad_enabled(True)
            mdl_bp = E23.ExactBackpropR23Baseline(E23.SPEC_23_4M, 256, device, seed=2027, use_conv4=True, unrot_v_cp=True)
            assert sum(p.numel() for p in mdl_bp.parameters()) == 23423616
            st = mdl_bp.init_stream_state(B)
            for step in range(1, steps + 1):
                c0 = (step - 1) * L
                batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                lrs = E23.cosine_warmup_schedule(step, steps, 45, 0.15)
                mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * lrs
                mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * lrs
                mdl_bp.opt.zero_grad(set_to_none=True)
                logits = mdl_bp.forward_logits(batch[:, :-1], st, chunk_size=C_wy, carry_state=True)
                F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1)).backward()
                t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
                mdl_bp.opt.step()
            train_sec = round(time.time() - t0, 2)
            vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0

            with t.no_grad():
                ev_98k = E23.evaluate_full_5mb_split(
                    lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=True),
                    mdl_bp.init_stream_state,
                    va_b1_sub, va_b1_mask, L, device,
                )
                ev_5mb = E23.evaluate_full_5mb_split(
                    lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=True),
                    mdl_bp.init_stream_state,
                    va_streams, va_full_mask, L, device,
                )
            t.set_grad_enabled(False)
            del mdl_bp, st

        results[name] = {
            "num_parameters": 23423616,
            "autograd_used": (name == "exact_8layer_backprop_ref"),
            "multitile_wy": m_wy,
            "one_hop_stencil": s_1h,
            "peak_vram_mb": vram,
            "train_elapsed_sec": train_sec,
            "val_98kb_bpb": ev_98k["overall_bpb"],
            "val_98kb_lr_bpb": ev_98k["long_range_entity_bpb"],
            "val_full_5mb_bpb": ev_5mb["overall_bpb"],
            "val_full_5mb_lr_bpb": ev_5mb["long_range_entity_bpb"],
        }
        print(
            f"[R24-ABLATION | {name}] params=23,423,616 | Val_5MB={ev_5mb['overall_bpb']:.4f} (LR={ev_5mb['long_range_entity_bpb']:.4f}) | "
            f"Val_98KB={ev_98k['overall_bpb']:.4f} | VRAM={vram}MB | {train_sec}s",
            flush=True,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"audit": audit_info, "test_split_sealed": True, "ablation_23_4m_640steps": results}, f, indent=2)


def run_camp3_90mb_marathon(data_path: str, out_path: str, device: t.device, audit_info: dict, beta_skip: float = 0.65, kappa_1hop: float = 1.0):
    """
    Full 90,000,000-Byte Hutter Prize `enwik8` Single-Pass Marathon for `SongRyeon R24` (`0%` Autograd,
    `23,423,616` parameters, `B = 48`, `LCM_W = 768` identical byte alignment to `Round 23`!)
    -> Unseals the `4,976,640`-byte Official Test Split ONCE at the end for exact apples-to-apples comparison
       against `SongRyeon R23 (0% Autograd)`, `Iso-VRAM Windowed BP (W=96)`, and `Unconstrained TBPTT (W=256)`!
    """
    t.set_grad_enabled(False)
    raw = np.fromfile(data_path, dtype=np.uint8)
    assert len(raw) == 100_000_000
    train_data = raw[:90_000_000]
    val_data = raw[90_000_000:95_000_000]
    test_data = raw[95_000_000:100_000_000]

    B, W, C_wy, LCM_W = 48, 256, 64, 768
    batch_lr_mult = 1.25
    tr_raw = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_raw = val_data[: B * (len(val_data) // B)].reshape(B, -1)
    te_raw = test_data[: B * (len(test_data) // B)].reshape(B, -1)

    tr_T = ((tr_raw.shape[1] - 1) // LCM_W) * LCM_W
    te_T = ((te_raw.shape[1] - 1) // LCM_W) * LCM_W
    tr_streams = tr_raw[:, : tr_T + 1]
    va_Quick = va_raw[:, : 6 * LCM_W + 1]
    te_streams = te_raw[:, : te_T + 1]

    va_Quick_mask = E23.compute_long_range_recurrence_mask(va_Quick, local_win=128, far_win=4096)
    te_full_mask = E23.compute_long_range_recurrence_mask(te_streams, local_win=128, far_win=4096)

    if device.type == "cuda":
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    mdl = SongRyeonR24Engine(
        E23.SPEC_23_4M, 256, device, seed=2028,
        use_multitile_wy=True, use_1hop_stencil=True, beta_skip=beta_skip, kappa_1hop=kappa_1hop,
        direct_1hop=True, orth_scale=0.00,
    )
    assert mdl.num_parameters() == 23423616
    st = mdl.init_stream_state(B, with_rtrl=True)

    total_steps = (tr_streams.shape[1] - 1) // W
    ckpt_every = max(1, total_steps // 10)
    warm_steps = max(100, total_steps // 40)
    curve = []

    for step in range(1, total_steps + 1):
        c0 = (step - 1) * W
        batch = t.from_numpy(tr_streams[:, c0 : c0 + W + 1].astype(np.int64)).to(device)
        lrs = E23.cosine_warmup_schedule(step, total_steps, warmup_steps=warm_steps, min_ratio=0.08) * batch_lr_mult
        tr_bpb = mdl.train_step(batch[:, :-1], batch[:, 1:], st, lr_scale=lrs, chunk_size=C_wy)

        if step % ckpt_every == 0 or step == total_steps:
            q_ev = E23.evaluate_full_5mb_split(
                lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
                lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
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
            print(f"  [songryeon_r24_camp3_0pct | {step}/{total_steps} ({step*B*W/1e6:.1f}MB)] val_BPB={q_ev['overall_bpb']:.4f} | LR_BPB={q_ev['long_range_entity_bpb']:.4f} | {round(time.time()-t0,1)}s", flush=True)

    vram_train = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    train_sec = round(time.time() - t0, 2)

    frozen_test = E23.evaluate_full_5mb_split(
        lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
        lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
        te_streams, te_full_mask, W, device,
    )
    preq_test = E23.evaluate_prequential_online_5mb_r23(
        mdl, te_streams, te_full_mask, W_online=W, online_lr_scale=0.14 * batch_lr_mult, device=device
    )

    payload = {
        "campaign": "SongRyeon Round 24 (Camp 3) — 90MB enwik8 Marathon (1-Hop Cortical Stencil + Exact Multi-Tile WY, +0 Extra Params)",
        "audit": audit_info,
        "num_parameters": 23423616,
        "autograd_used": False,
        "stencil_radius_in_depth": 1,
        "beta_skip": beta_skip,
        "kappa_1hop": kappa_1hop,
        "orth_scale": 0.0,
        "direct_1hop": True,
        "train_corpus_bytes": int(B * tr_T),
        "test_corpus_bytes": int(B * te_T),
        "peak_train_vram_mb": vram_train,
        "train_90mb_elapsed_sec": train_sec,
        "frozen_5mb_test": frozen_test,
        "prequential_online_5mb_test": preq_test,
        "learning_curve_90mb": curve,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"=== [R24 CAMP 3 DONE | songryeon_r24_camp3_0pct] Frozen_Test_BPB={frozen_test['overall_bpb']:.4f} (LongRange={frozen_test['long_range_entity_bpb']:.4f}) | "
        f"Prequential_Online_BPB={preq_test['prequential_online_overall_bpb']:.4f} (LongRange={preq_test['prequential_online_long_range_bpb']:.4f}) | "
        f"VRAM={vram_train}MB | {train_sec}s ===",
        flush=True,
    )


def run_fast_6m_probe(data_path: str, device: t.device):
    """
    Fast ~2.5-minute 6-layer (`S2_6.9M`, `6,920,000` params) Sealed-Validation probe (`count = 95,000,000`,
    `0` Test bytes read!) comparing 1-hop cortical stencil source (`direct_1hop` vs `self_1hop`) and `orth_scale`.
    """
    raw95 = np.fromfile(data_path, dtype=np.uint8, count=95_000_000)
    assert len(raw95) == 95_000_000
    train_data = raw95[:90_000_000]
    val_data = raw95[90_000_000:95_000_000]
    B, L, C_wy, steps = 16, 256, 64, 640
    tr_streams = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_streams = val_data[: B * (len(val_data) // B)].reshape(B, -1)[:, : 120 * L + 1]  # ~491 KB sealed val slice for 35s fast probe
    va_mask = E23.compute_long_range_recurrence_mask(va_streams, local_win=128, far_win=4096)

    probe_cfgs = [
        ("r23_0hop",                  False, False, 0.0,  0.0, False, 1.0),
        ("r24_1hop_self_orth100",     True,  True,  0.55, 1.0, False, 1.0),
        ("r24_1hop_direct_orth020",   True,  True,  0.65, 1.0, True,  0.20),
        ("r24_1hop_direct_orth000",   True,  True,  0.65, 1.0, True,  0.00),
        ("r24_1hop_direct_b080_o000", True,  True,  0.80, 1.0, True,  0.00),
        ("exact_6l_bp",               False, False, 0.0,  0.0, False, 0.0),
    ]
    for name, m_wy, s_1h, b_sk, k_1h, d_1h, o_sc in probe_cfgs:
        t0 = time.time()
        if name != "exact_6l_bp":
            t.set_grad_enabled(False)
            mdl = SongRyeonR24Engine(
                E23.SPEC_6_9M, 256, device, seed=2027,
                use_multitile_wy=m_wy, use_1hop_stencil=s_1h,
                beta_skip=b_sk, kappa_1hop=k_1h, direct_1hop=d_1h, orth_scale=o_sc,
            )
            st = mdl.init_stream_state(B, with_rtrl=True)
            for step in range(1, steps + 1):
                c0 = (step - 1) * L
                batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                lrs = E23.cosine_warmup_schedule(step, steps, 45, 0.15)
                mdl.train_step(batch[:, :-1], batch[:, 1:], st, lr_scale=lrs, chunk_size=C_wy)
            ev = E23.evaluate_full_5mb_split(
                lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
                lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
                va_streams, va_mask, L, device,
            )
            del mdl, st
        else:
            t.set_grad_enabled(True)
            mdl_bp = E23.ExactBackpropR23Baseline(E23.SPEC_6_9M, 256, device, seed=2027, use_conv4=True, unrot_v_cp=True)
            st = mdl_bp.init_stream_state(B)
            for step in range(1, steps + 1):
                c0 = (step - 1) * L
                batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
                lrs = E23.cosine_warmup_schedule(step, steps, 45, 0.15)
                mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * lrs
                mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * lrs
                mdl_bp.opt.zero_grad(set_to_none=True)
                logits = mdl_bp.forward_logits(batch[:, :-1], st, chunk_size=C_wy, carry_state=True)
                F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1)).backward()
                t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
                mdl_bp.opt.step()
            with t.no_grad():
                ev = E23.evaluate_full_5mb_split(
                    lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=True),
                    mdl_bp.init_stream_state,
                    va_streams, va_mask, L, device,
                )
            t.set_grad_enabled(False)
            del mdl_bp, st
        print(f"[PROBE-6.9M | {name:26s}] SealedVal_491KB={ev['overall_bpb']:.4f} (LR={ev['long_range_entity_bpb']:.4f}) | {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "probe6m", "ablation", "marathon90mb"], default="smoke")
    ap.add_argument("--data", type=str, default="data_arxiv/enwik8.txt")
    ap.add_argument("--out", type=str, default="results/results_round24_camp3_ablation.json")
    ap.add_argument("--beta-skip", type=float, default=0.50)
    ap.add_argument("--kappa-1hop", type=float, default=1.25)
    args = ap.parse_args()

    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    if device.type == "cuda":
        _ = t.zeros(1, device=device)
        t.backends.cuda.matmul.allow_tf32 = False
        t.backends.cudnn.allow_tf32 = False

    # Run mathematical startup audits in strict IEEE FP32 BEFORE enabling TF32 Tensor Cores!
    audit_info = run_startup_self_audits(device)

    if device.type == "cuda":
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        t.set_float32_matmul_precision("high")

    if args.mode == "smoke":
        return
    if args.mode == "probe6m":
        run_fast_6m_probe(args.data, device)
    elif args.mode == "ablation":
        run_sealed_val_ablation(args.data, args.out, device, audit_info)
    elif args.mode == "marathon90mb":
        run_camp3_90mb_marathon(args.data, args.out, device, audit_info, beta_skip=args.beta_skip, kappa_1hop=args.kappa_1hop)


if __name__ == "__main__":
    main()
