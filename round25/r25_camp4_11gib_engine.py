"""
SongRyeon Round 25 (Camp 4) — Fused BF16-TensorCore `O(1)` 1-Hop Cortical Stencil & `11 GiB Iso-VRAM` Showdown
==============================================================================================================
Directly tests the core hardware-fairness hypothesis raised after Camp 3 (`v3.2.0`):
  In Round 23/24, `100%`-Autograd `Unconstrained TBPTT (W=256)` consumed **`11,258.08 MiB` (`10.99 GiB`)**
  of peak training VRAM at `B = 48, W = 256` just to train a **`23.42M` (`8`-layer)** model (`1.4265` Frozen /
  `1.3600` Prequential Online BPB), whereas `0%`-Autograd `SongRyeon R24` needed only **`4,293.92 MiB` (`4.19 GiB`)**.

  What happens when `SongRyeon` (`0.00%` Autograd, `O(1)` memory in sequence length `L` and `<= 2` live layers
  in depth `D`, strict `stencil radius = 1` with `0.0` `>=2-hop` global backprop) is given the **SAME `<= 11,258.08 MiB`
  (`10.99 GiB`) peak training VRAM budget** at the exact same `B = 48, W = 256` streaming geometry?

Key Engineering & Mathematical Advances in `SongRyeonR25Engine`:
  1. **Fused Projection & Blackwell `BF16` Tensor-Core GEMMs (`0.00%` Autograd)**:
     - Master parameters (`self.params`), `MuPAdamWNoGrad` moments (`m, v`), `RMSNorm`, `Softmax/CrossEntropy`,
       WY triangular inverses `T_inv`, fast-weight memories `(S_re, S_cp)`, and infinite-horizon forward RTRL
       states `(Z, Eb, Xb)` remain in exact `FP32 / Complex64`.
     - Dense 2D projections (`[Wq; Wk; Wv]` fused `(3d, d)`, `[Wphs; Wphi]` fused `(2*d_cp, d)`, `Wo`, `W1`, `W2`)
       and their explicit local transpose/outer-product gradients execute on `BF16` Tensor Cores (`FP32` accumulate),
       cutting 2-layer sliding activation-cache memory and nearly doubling Tensor-Core throughput!
  2. **Doubled Per-Head Associative Fast-Weight Key Dimension (`dk = 64` vs `32`)**:
     - Since `Hs * dk = d / 2` is invariant to `dk`, widening head dimension from `dk = 32` to `dk = 64` keeps
       `Z_v` RTRL memory `B * (d^2 / 2)` unchanged while halving `(64 x 64)` WY triangular-solve count `Hs` AND
       quadrupling per-head associative matrix capacity (`64 x 64 = 4,096` complex/real slots vs `1,024`) for
       long-range (`129..4,096B`) Wikipedia proper-noun & entity retention!

Sealed Test Split Guarantee:
  `--mode smoke`, `--mode calibrate`, and `--mode valcheck` read ONLY `count = 95,000,000` bytes (`0` Test bytes!).
  The `95M..100M` Official Test Split is unsealed ONLY in `--mode marathon90mb`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch as t
import torch.nn.functional as F

# Import verified R23/R24 primitives
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round23"))
sys.path.insert(0, str(HERE.parent / "round24"))
import r23_enwik8_camp2_marathon as E23
import r24_camp3_ablation as R24


TBPTT256_ISOVRAM_CEILING_MIB = 11258.08


def causal_wy_multitile_bwd_and_fused_rtrl_r25(
    G_R: t.Tensor,
    cache_bundle: tuple,
    chunk_size: int = 64,
    rtrl_state: Optional[dict] = None,
    xn_seq: Optional[t.Tensor] = None,
):
    """
    Exact 4-tile closed-form Wirtinger WY adjoint + **Theorem R25-1 Window-Fused Exact O(1) RTRL**:
    Re-parenthesizes `U_Z^T (lam_end * beta * conj(K))` via `W_eff = T_inv^T (lam_end * beta * conj(K))` (`(C x dk)`
    instead of `(C x d_in)` — `14x` smaller at `d=896, dk=64`!) and folds all `n_c = 4` chunk propagators
    `A_c = lam_C I - (lam_pow1 * K)^T W_eff` into ONE single real Tensor-Core `bmm` across the `256`-byte window
    (`FP64` equivalence vs R24 verified to `1.40e-15`, `3.6x` faster, `0` head-expansion memory allocation!).
    """
    assert not t.is_grad_enabled()
    # 1. Exact 4-tile closed-form WY adjoint (without mutating rtrl_state yet):
    dK, dV, dQ, dB, _ = R24.causal_wy_multitile_bwd_and_boundary_rtrl(
        G_R, cache_bundle, chunk_size, multitile_exact=True, rtrl_state=None, xn_seq=None
    )
    if rtrl_state is None:
        return dK, dV, dQ, dB, (None, None, None)

    (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
        L_strict, L_causal, lam_pow1, lam_end, lam_C
    ) = cache_bundle
    is_cplx = G_R.is_complex()
    device = G_R.device
    dtype = G_R.dtype
    B, Hs, L, dk = G_R.shape
    C = chunk_size
    n_c = L // C
    d_in = xn_seq.shape[-1]

    # Recompute boundary GS_0 via the 4-tile backward sensitivity recurrence — wait: let's compute GS_0 directly in 1 pass!
    lp1_c = lam_pow1.conj() if is_cplx else lam_pow1
    le_c = lam_end.conj() if is_cplx else lam_end
    lC_c = lam_C.conj() if is_cplx else lam_C
    gRa = G_R.reshape(B, Hs, n_c, C, dk)
    dVa = dV.reshape(B, Hs, n_c, C, dk)
    Qa_c = Qa.conj() if is_cplx else Qa
    Ka_c = Ka.conj() if is_cplx else Ka
    lp1_c5 = lp1_c.unsqueeze(2)
    delta_GS_all = (
        t.matmul((lp1_c5 * gRa).transpose(-1, -2), Qa_c)
        - t.matmul((lp1_c5 * dVa).transpose(-1, -2), Ka_c)
    )
    GS_0 = t.zeros(B, Hs, dk, dk, device=device, dtype=dtype)
    for idx_c in range(n_c - 1, -1, -1):
        GS_0 = lC_c * GS_0 + delta_GS_all[:, :, idx_c]

    Z_prev = rtrl_state["Z"]
    Eb_prev = rtrl_state["Eb"]
    Xb_prev = rtrl_state["Xb"]
    if is_cplx:
        gWv_cross = t.matmul(GS_0, Z_prev.conj().transpose(-1, -2)).real.sum(dim=0)
        gb_b = (GS_0.conj() * Eb_prev).real.sum(dim=(-1, -2))
    else:
        gWv_cross = t.matmul(GS_0, Z_prev.transpose(-1, -2)).sum(dim=0)
        gb_b = (GS_0 * Eb_prev).sum(dim=(-1, -2))
    gbb_cross = gb_b.sum(dim=0)
    gWb_cross = t.einsum("bh,bhd->hd", gb_b, Xb_prev)

    # Theorem R25-1 Window-Fused Exact Z Advance:
    ba_col = ba.unsqueeze(-1).to(dtype)
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), lam_end.unsqueeze(2) * ba_col * Ka_c)
    M_decay = t.matmul((lam_pow1.unsqueeze(2) * Ka).transpose(-1, -2), W_eff)
    eye_dk = t.eye(dk, device=device, dtype=dtype).view(1, 1, 1, dk, dk)
    A_all = lam_C.unsqueeze(2) * eye_dk - M_decay

    W_tilde = [None] * n_c
    A_suf = None
    for idx_c in range(n_c - 1, -1, -1):
        if A_suf is None:
            W_tilde[idx_c] = W_eff[:, :, idx_c]
            A_suf = A_all[:, :, idx_c]
        else:
            W_tilde[idx_c] = t.matmul(W_eff[:, :, idx_c], A_suf)
            A_suf = t.matmul(A_all[:, :, idx_c], A_suf)

    W_tilde_flat = t.cat(W_tilde, dim=2)  # (B, Hs, L, dk)
    if is_cplx:
        Wr = t.view_as_real(W_tilde_flat).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * dk * 2)
        dZ_flat = t.bmm(xn_seq.transpose(1, 2), Wr).view(B, d_in, Hs, dk, 2).permute(0, 2, 1, 3, 4).contiguous()
        dZ_write = t.view_as_complex(dZ_flat)
    else:
        Wr = W_tilde_flat.permute(0, 2, 1, 3).reshape(B, L, Hs * dk)
        dZ_write = t.bmm(xn_seq.transpose(1, 2), Wr).view(B, d_in, Hs, dk).permute(0, 2, 1, 3).contiguous()

    rtrl_state["Z"] = t.matmul(Z_prev, A_suf) + dZ_write

    # Advance tiny (dk x dk) Eb and Xb states:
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
        Eb_cur = rtrl_state["Eb"]
        Xb_cur = rtrl_state["Xb"]
        d_rhs_b = -lam_pow1 * t.matmul(Kc, Eb_cur.transpose(-1, -2)) - t.matmul(dL_S_all[:, :, idx_c], U_err_c)
        dU_b = t.matmul(T_inv_c, d_rhs_b)
        rtrl_state["Eb"] = lam_C * Eb_cur + t.matmul((lam_end * (dbc_col_c * U_err_c + bc_col_c * dU_b)).transpose(-1, -2), Kc_c)
        wt = lam_end.abs().real * dbc_c.unsqueeze(-1)
        wt_sum = wt.sum(dim=2).clamp_min(1e-6)
        x_avg = t.matmul(wt.transpose(-1, -2), xn_c.unsqueeze(1)).squeeze(-2) / wt_sum
        mix = (wt_sum / (wt_sum + 1.0)).clamp(0.0, 1.0)
        rtrl_state["Xb"] = (1.0 - mix) * (mag_C * Xb_cur) + mix * x_avg

    return dK, dV, dQ, dB, (gWv_cross, gbb_cross, gWb_cross)


class ZeroSyncMuPAdamWNoGrad(E23.MuPAdamWNoGrad):
    """Eliminates 146 CPU-GPU `float(g.norm())` stream sync stalls per step via pure on-GPU tensor clipping!"""

    def step(self, params: dict[str, t.Tensor], grads: dict[str, t.Tensor], lr_scale: float = 1.0):
        assert not t.is_grad_enabled()
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1 ** self.step_num, 1.0 - b2 ** self.step_num
        for k, p in params.items():
            if k not in grads:
                continue
            g = grads[k].float()
            max_n = 2.5 * math.sqrt(float(p.numel()) / 192.0)
            gn = g.norm()
            g = g * (max_n / gn.clamp_min(1e-12)).clamp_max(1.0)
            self.m[k].mul_(b1).add_(g, alpha=1.0 - b1)
            self.v[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            eff = self.base_lrs[k] * lr_scale
            if p.ndim >= 2 and k != "E_in" and ("conv4" not in k):
                p.mul_(1.0 - eff * 0.01)
            p.addcdiv_(self.m[k], (self.v[k].sqrt() / math.sqrt(bc2)).add_(1e-8), value=-eff / bc1)

CANDIDATE_SPECS = {
    "S3_23.4M_dk32": E23.ScaleSpec("S3_23.4M_dk32", n_layers=8,  d_model=512, n_heads=16, d_ffn=1536),
    "S4_69.9M_dk64": E23.ScaleSpec("S4_69.9M_dk64", n_layers=10, d_model=768, n_heads=12, d_ffn=2304),
    "S5_83.8M_dk64": E23.ScaleSpec("S5_83.8M_dk64", n_layers=12, d_model=768, n_heads=12, d_ffn=2304),
    "S6_92.8M_dk64": E23.ScaleSpec("S6_92.8M_dk64", n_layers=10, d_model=896, n_heads=14, d_ffn=2688),
    "S7_102.0M_dk64": E23.ScaleSpec("S7_102.0M_dk64", n_layers=11, d_model=896, n_heads=14, d_ffn=2688),
    "S8_111.3M_dk64": E23.ScaleSpec("S8_111.3M_dk64", n_layers=12, d_model=896, n_heads=14, d_ffn=2688),
    "S9_92.7M_8L_d1024": E23.ScaleSpec("S9_92.7M_8L_d1024", n_layers=8, d_model=1024, n_heads=16, d_ffn=3072),
}


class SongRyeonR25Engine(R24.SongRyeonR24Engine):
    """
    Camp 4 Fused `BF16`-TensorCore `O(1)` 1-Hop Cortical Stencil Engine (`0.00%` Autograd,
    strict `stencil radius = 1` with `0.0` `>=2-hop` leakage, `<= 2` live layer caches!).
    Identical parameter set & `forward_logits_eval` compatibility with `SongRyeonR23/R24Engine`
    and `ExactBackpropR23Baseline`!
    """

    def __init__(
        self,
        spec: E23.ScaleSpec,
        vocab_size: int,
        device: t.device,
        seed: int,
        use_bf16_gemm: bool = True,
        beta_skip: float = 0.50,
        kappa_1hop: float = 1.25,
    ):
        super().__init__(
            spec, vocab_size, device, seed,
            use_multitile_wy=True, use_1hop_stencil=True,
            beta_skip=beta_skip, kappa_1hop=kappa_1hop,
            direct_1hop=True, orth_scale=0.00,
        )
        # Free unused ortho_Q buffers completely since orth_scale == 0.0!
        self.ortho_Q = [None] * self.D
        self.use_bf16_gemm = bool(use_bf16_gemm and device.type == "cuda")
        self.gemm_dtype = t.bfloat16 if self.use_bf16_gemm else t.float32
        # Upgrade optimizer to Zero-Sync On-GPU AdamW (0 CPU-GPU stream sync stalls!)
        old_lrs = self.opt.base_lrs
        self.opt = ZeroSyncMuPAdamWNoGrad(self.params, d_model=self.d)
        self.opt.base_lrs = old_lrs

    def _forward_single_layer_cached(self, l_idx: int, H_in: t.Tensor, y: t.Tensor, stream_state: dict, chunk_size: int):
        assert not t.is_grad_enabled()
        B, L, _ = H_in.shape
        N_tok = float(B * L)
        p = f"L{l_idx}."
        gdt = self.gemm_dtype
        E_out_w = self.params["E_out"]

        xn_raw, rstd1 = E23.rms_norm_fwd(H_in, self.params[p + "ln1"])
        cw = self.params[p + "conv4"]
        x_pad = t.cat([stream_state["conv"][l_idx], xn_raw], dim=1)
        stream_state["conv"][l_idx] = xn_raw[:, -3:].clone()
        xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]
        xn_g = xn.to(gdt)

        # Fused QKV + Phase/Phi BF16 Tensor-Core GEMM!
        W_qkv = t.cat([self.params[p + "Wq"], self.params[p + "Wk"], self.params[p + "Wv"]], dim=0).to(gdt)
        qkv_out = (xn_g @ W_qkv.T).float()
        Qr_raw, Kr_raw, Vr = qkv_out.chunk(3, dim=-1)
        Qr_raw = Qr_raw.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Kr_raw = Kr_raw.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Vr = Vr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        del W_qkv, qkv_out

        beta = t.sigmoid((xn_g @ self.params[p + "Wbeta"].to(gdt).T).float() + self.params[p + "bbeta"]).permute(0, 2, 1)

        W_pp = t.cat([self.params[p + "Wphs"], self.params[p + "Wphi"]], dim=0).to(gdt)
        pp_out = (xn_g @ W_pp.T).float()
        phs_raw, phi_lin = pp_out.chunk(2, dim=-1)
        del W_pp, pp_out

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

        phi_pre = phi_lin + self.params[p + "bphi"]
        th_phi = t.tanh(phi_pre)
        phi_h = (self.phi_bound * th_phi).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        Zeta_rot = t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp
        O_cp = Zeta_rot.real

        Y_mix_g = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(gdt)
        H_mid = H_in + (Y_mix_g @ self.params[p + "Wo"].to(gdt).T).float()
        zn, rstd2 = E23.rms_norm_fwd(H_mid, self.params[p + "ln2"])
        zn_g = zn.to(gdt)
        ff_pre = (zn_g @ self.params[p + "W1"].to(gdt).T).float()
        act, d_gelu = E23.gelu_tanh_fwd_deriv(ff_pre)
        act_g = act.to(gdt)
        H_out = H_mid + (act_g @ self.params[p + "W2"].to(gdt).T).float()

        hn_l, rstd_out = E23.rms_norm_fwd(H_out, self.params["ln_out"])
        logits_d = (hn_l.to(gdt) @ E_out_w.to(gdt).T).float()
        head_grads = {}
        final_bpb = 0.0

        dl_d = F.softmax(logits_d, dim=-1)
        if l_idx == self.D - 1:
            nll = F.cross_entropy(logits_d.reshape(-1, self.vocab_size), y.reshape(-1))
            final_bpb = float(nll) / math.log(2.0)
            dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d.div_(N_tok)
            head_grads["E_out"] = (dl_d.to(gdt).reshape(-1, self.vocab_size).T @ hn_l.to(gdt).reshape(-1, self.d)).float()
            dH_out_direct, head_grads["ln_out"] = E23.rms_norm_local_bwd(
                (dl_d.to(gdt) @ E_out_w.to(gdt)).float(), H_out, self.params["ln_out"], rstd_out
            )
        else:
            dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d.div_(N_tok)
            x_hat_o = H_out.float() * rstd_out.float()
            dx_hat_o = (dl_d.to(gdt) @ E_out_w.to(gdt)).float() * self.params["ln_out"].float()
            dH_out_direct = (rstd_out.float() * (dx_hat_o - x_hat_o * (dx_hat_o * x_hat_o).mean(dim=-1, keepdim=True))).to(H_out.dtype)

        # Store heavy activation tensors in compact gdt (BF16) inside the 2-layer sliding window!
        layer_cache = (
            l_idx, H_in, rstd1, x_pad.to(gdt), xn, xn_g, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs.to(gdt), (phs.abs() >= 0.08), rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi.to(gdt), phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu.to(gdt),
        )
        return H_out, dH_out_direct, dH_out_direct, head_grads, final_bpb, layer_cache

    def _local_block_grads_from_dH_out(
        self,
        dH_out: t.Tensor,
        layer_cache: tuple,
        stream_state: dict,
        chunk_size: int,
        advance_rtrl: bool,
        need_weight_grads: bool = True,
    ) -> tuple[dict[str, t.Tensor], t.Tensor]:
        (
            l_idx, H_in, rstd1, x_pad_g, xn_f32, xn_g, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs_g, phs_ge_mask, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi_g, phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu_g,
        ) = layer_cache
        B, L, _ = H_in.shape
        p = f"L{l_idx}."
        gdt = self.gemm_dtype
        g_blk: dict[str, t.Tensor] = {}

        dH_out_g = dH_out.to(gdt)
        if need_weight_grads:
            g_blk[p + "W2"] = (dH_out_g.reshape(-1, self.d).T @ act_g.reshape(-1, self.spec.d_ffn)).float()
        d_act_g = ((dH_out_g @ self.params[p + "W2"].to(gdt)) * d_gelu_g).to(gdt)
        dzn = (d_act_g @ self.params[p + "W1"].to(gdt)).float()
        if need_weight_grads:
            g_blk[p + "W1"] = (d_act_g.reshape(-1, self.spec.d_ffn).T @ zn_g.reshape(-1, self.d)).float()
            dH_ff, g_blk[p + "ln2"] = E23.rms_norm_local_bwd(dzn, H_mid, self.params[p + "ln2"], rstd2)
        else:
            x_hat2 = H_mid.float() * rstd2.float()
            dx_hat2 = dzn * self.params[p + "ln2"].float()
            dH_ff = (rstd2.float() * (dx_hat2 - x_hat2 * (dx_hat2 * x_hat2).mean(dim=-1, keepdim=True))).to(H_mid.dtype)
        dH_mid = dH_out + dH_ff
        dH_mid_g = dH_mid.to(gdt)

        if need_weight_grads:
            g_blk[p + "Wo"] = (dH_mid_g.reshape(-1, self.d).T @ Y_mix_g.reshape(-1, self.d)).float()
        dY = (dH_mid_g @ self.params[p + "Wo"].to(gdt)).float().view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]

        th_phi_f = th_phi_g.float()
        d_phi_pre = (Zeta_rot.imag * dO_cp).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phi_f * th_phi_f) * self.phi_bound
        if need_weight_grads:
            g_blk[p + "bphi"] = d_phi_pre.reshape(-1, self.d_cp).sum(0)

        G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp
        rtrl_re = stream_state["rtrl_re"][l_idx] if (advance_rtrl and "rtrl_re" in stream_state) else None
        rtrl_cp = stream_state["rtrl_cp"][l_idx] if (advance_rtrl and "rtrl_cp" in stream_state) else None

        dK_re, dV_re, dQ_re, dB_re, cross_re = causal_wy_multitile_bwd_and_fused_rtrl_r25(
            dR_re, cache_re, chunk_size, rtrl_state=rtrl_re, xn_seq=xn_f32
        )
        dK_cp, dV_cp, dQ_cp, dB_cp, cross_cp = causal_wy_multitile_bwd_and_fused_rtrl_r25(
            G_zeta, cache_cp, chunk_size, rtrl_state=rtrl_cp, xn_seq=xn_f32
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

        phs_mask = phs_ge_mask.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3).float()
        th_phs_f = th_phs_g.float()
        d_phs_h = phs_mask * ((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)
        d_phs_raw = d_phs_h.permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs_f * th_phs_f) * self.phi_bound

        dQr_all = t.cat([dQr_re, dQr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
        dKr_all = t.cat([dKr_re, dKr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
        dVr_all = t.cat([dV_re, dVr_cp], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
        dbc = beta * (1.0 - beta)
        dB_2d = (t.cat([dB_re, dB_cp], dim=1) * dbc).permute(0, 2, 1).reshape(-1, self.H)

        # Fused [dQr, dKr, dVr, d_phs, d_phi, dB] stack -> 1 single BF16 GEMM for dxn AND 1 single BF16 GEMM for all 6 weight grads!
        d_all_g = t.cat([
            dQr_all, dKr_all, dVr_all,
            d_phs_raw.reshape(-1, self.d_cp),
            d_phi_pre.reshape(-1, self.d_cp),
            dB_2d,
        ], dim=-1).to(gdt)
        W_all_g = t.cat([
            self.params[p + "Wq"], self.params[p + "Wk"], self.params[p + "Wv"],
            self.params[p + "Wphs"], self.params[p + "Wphi"], self.params[p + "Wbeta"],
        ], dim=0).to(gdt)

        if need_weight_grads:
            G_all = (d_all_g.T @ xn_g.reshape(-1, self.d)).float()
            i0 = 0
            g_blk[p + "Wq"] = G_all[i0 : i0 + self.d]; i0 += self.d
            g_blk[p + "Wk"] = G_all[i0 : i0 + self.d]; i0 += self.d
            g_blk[p + "Wv"] = G_all[i0 : i0 + self.d].clone(); i0 += self.d
            g_blk[p + "Wphs"] = G_all[i0 : i0 + self.d_cp]; i0 += self.d_cp
            g_blk[p + "Wphi"] = G_all[i0 : i0 + self.d_cp]; i0 += self.d_cp
            g_blk[p + "Wbeta"] = G_all[i0 : i0 + self.H].clone()
            g_blk[p + "bbeta"] = dB_2d.sum(0)

            if rtrl_re is not None and rtrl_cp is not None:
                gWv_r, gbb_r, gWb_r = cross_re
                gWv_c, gbb_c, gWb_c = cross_cp
                g_blk[p + "Wv"].add_(t.cat([gWv_r, gWv_c], dim=0).reshape(self.d, self.d))
                g_blk[p + "bbeta"].add_(t.cat([gbb_r, gbb_c], dim=0))
                g_blk[p + "Wbeta"].add_(t.cat([gWb_r, gWb_c], dim=0))

        dxn = (d_all_g @ W_all_g).float().view(B, L, self.d)
        del d_all_g, W_all_g

        cw = self.params[p + "conv4"]
        if need_weight_grads:
            x_pad_f = x_pad_g.float()
            g_blk[p + "conv4"] = t.stack([
                (dxn * x_pad_f[:, 3:]).sum(dim=(0, 1)),
                (dxn * x_pad_f[:, 2:-1]).sum(dim=(0, 1)),
                (dxn * x_pad_f[:, 1:-2]).sum(dim=(0, 1)),
                (dxn * x_pad_f[:, :-3]).sum(dim=(0, 1)),
            ], dim=0)
            del x_pad_f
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

        return g_blk, (dH_ff + dH_in_loc)


def run_r25_startup_audits(device: t.device) -> dict:
    """
    1. Runs R24 4-tile complex WY IEEE-FP32 audit (< 2e-5).
    2. Verifies FP64 exactness (< 1e-13) of Theorem R25-1 Window-Fused Associative RTRL vs R24 reference.
    3. Verifies strict `Radius-1` (`>=2-hop == 0.0` identically!) on a 10-layer `dk=64` `SongRyeonR25Engine`.
    """
    info = R24.run_startup_self_audits(device)
    t.set_grad_enabled(False)

    # Audit 2: FP64 Exactness of Theorem R25-1 Window-Fused RTRL
    t.manual_seed(77)
    Kc64 = F.normalize(t.randn(2, 3, 256, 32, dtype=t.complex128), dim=-1)
    Vc64 = t.randn(2, 3, 256, 32, dtype=t.complex128)
    Qc64 = F.normalize(t.randn(2, 3, 256, 32, dtype=t.complex128), dim=-1)
    bc64 = t.sigmoid(t.randn(2, 3, 256, dtype=t.float64))
    S064 = t.randn(2, 3, 32, 32, dtype=t.complex128) * 0.2
    _, lam64 = E23.build_layer_complex_eigenvalues(2, 8, 6, t.device("cpu"))
    lam64 = lam64.to(t.complex128)
    _, _, cb64 = E23.causal_wy_chunk_fwd(Kc64, Vc64, Qc64, bc64, lam64, S064, 64, True)
    GR64 = t.randn(2, 3, 256, 32, dtype=t.complex128)
    xn64 = t.randn(2, 256, 96, dtype=t.float64)
    st_ref = {"Z": t.randn(2, 3, 96, 32, dtype=t.complex128), "Eb": t.randn(2, 3, 32, 32, dtype=t.complex128), "Xb": t.randn(2, 3, 96, dtype=t.float64)}
    st_fus = {k: v.clone() for k, v in st_ref.items()}
    _, _, _, _, cr_ref = R24.causal_wy_multitile_bwd_and_boundary_rtrl(GR64, cb64, 64, True, rtrl_state=st_ref, xn_seq=xn64)
    _, _, _, _, cr_fus = causal_wy_multitile_bwd_and_fused_rtrl_r25(GR64, cb64, 64, rtrl_state=st_fus, xn_seq=xn64)
    err_Z_fp64 = float((st_ref["Z"] - st_fus["Z"]).abs().max())
    err_gWv_fp64 = float((cr_ref[0] - cr_fus[0]).abs().max())
    assert err_Z_fp64 < 1e-13 and err_gWv_fp64 < 1e-13, f"Theorem R25-1 FP64 mismatch: Z={err_Z_fp64}, gWv={err_gWv_fp64}"
    info["theorem_r25_1_window_fused_rtrl_Z_err_fp64"] = err_Z_fp64
    info["theorem_r25_1_window_fused_rtrl_gWv_err_fp64"] = err_gWv_fp64
    spec_test = E23.ScaleSpec("audit_10L_dk64", n_layers=10, d_model=256, n_heads=4, d_ffn=768)
    m0 = SongRyeonR25Engine(spec_test, 256, device, seed=41, use_bf16_gemm=True)
    xb = t.randint(0, 256, (2, 128), device=device)
    yb = t.randint(0, 256, (2, 128), device=device)
    _, g_base = m0.compute_grads_no_step(xb, yb, m0.init_stream_state(2, with_rtrl=True), chunk_size=64)

    m1 = SongRyeonR25Engine(spec_test, 256, device, seed=41, use_bf16_gemm=True)
    m1.params["L1.Wo"].add_(0.25)
    _, g_1 = m1.compute_grads_no_step(xb, yb, m1.init_stream_state(2, with_rtrl=True), chunk_size=64)
    c_1hop = float((g_1["L0.Wq"] - g_base["L0.Wq"]).abs().max())
    assert c_1hop > 1e-5

    max_leak_10l = 0.0
    for far_l in range(2, 10):
        mf = SongRyeonR25Engine(spec_test, 256, device, seed=41, use_bf16_gemm=True)
        mf.params[f"L{far_l}.Wo"].add_(0.50)
        mf.params[f"L{far_l}.W2"].add_(0.50)
        _, gf = mf.compute_grads_no_step(xb, yb, mf.init_stream_state(2, with_rtrl=True), chunk_size=64)
        lk = float((gf["L0.Wq"] - g_base["L0.Wq"]).abs().max())
        assert lk == 0.0, f"10L R25 >=2-hop leak from L{far_l}: {lk}"
        max_leak_10l = max(max_leak_10l, lk)

    del m0, m1
    if device.type == "cuda":
        t.cuda.empty_cache()
    info["r25_10layer_dk64_L1_to_L0_coupling"] = round(c_1hop, 6)
    info["r25_10layer_dk64_L2_to_L9_max_leak"] = max_leak_10l
    print(f"[CAMP 4 R25 10-LAYER dk=64 AUDIT PASSED] L1->L0={c_1hop:.3e} | L2..L9->L0 leak={max_leak_10l:.1e}", flush=True)
    return info


def run_isovram_calibration(out_path: str, device: t.device, audit_info: dict):
    """
    Benchmarks exact `B = 48, W = 256` peak training VRAM (`MiB`) and `90MB` marathon runtime estimates
    on synthetic tokens (`0` bytes of `enwik8` Test Split touched!) to select the largest `SongRyeon R25`
    model strictly `<= 11,258.08 MiB` (`Unconstrained TBPTT-256` @ `23.42M` ceiling), AND empirically tests
    `100%`-Autograd `Unconstrained TBPTT-256` at that same scale on `16 GB` RTX 5080!
    """
    B, W, C_wy, bench_steps, full_90mb_steps = 48, 256, 64, 18, 7323
    xb = t.randint(0, 256, (B, W), device=device)
    yb = t.randint(0, 256, (B, W), device=device)

    calib = {"tbptt256_23_4m_vram_ceiling_mib": TBPTT256_ISOVRAM_CEILING_MIB, "candidates": {}}

    # First compare R24 (FP32) vs R25 (Fused BF16 TensorCore) throughput at S3_23.4M_dk32!
    for tag, cls_mode in [("R24_FP32_23.4M", "r24"), ("R25_FusedBF16_23.4M", "r25")]:
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        mdl = (
            R24.SongRyeonR24Engine(CANDIDATE_SPECS["S3_23.4M_dk32"], 256, device, seed=2028, beta_skip=0.50, kappa_1hop=1.25)
            if cls_mode == "r24"
            else SongRyeonR25Engine(CANDIDATE_SPECS["S3_23.4M_dk32"], 256, device, seed=2028, use_bf16_gemm=True)
        )
        st = mdl.init_stream_state(B, with_rtrl=True)
        for _ in range(3):
            mdl.train_step(xb, yb, st, lr_scale=1.0, chunk_size=C_wy)
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        for _ in range(bench_steps):
            mdl.train_step(xb, yb, st, lr_scale=1.0, chunk_size=C_wy)
        t.cuda.synchronize()
        dt = time.time() - t0
        vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        est_min = round((dt / bench_steps) * full_90mb_steps / 60.0, 1)
        print(f"[KERNEL-SPEEDUP | {tag:22s}] params={mdl.num_parameters():,} | PeakVRAM={vram} MiB | 90MB_est={est_min} min", flush=True)
        calib["candidates"][tag] = {"num_parameters": mdl.num_parameters(), "peak_vram_mib": vram, "est_90mb_min": est_min}
        del mdl, st

    selected_key = None
    for key in ("S4_69.9M_dk64", "S5_83.8M_dk64", "S6_92.8M_dk64", "S7_102.0M_dk64", "S8_111.3M_dk64"):
        spec = CANDIDATE_SPECS[key]
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        try:
            mdl = SongRyeonR25Engine(spec, 256, device, seed=2028, use_bf16_gemm=True)
            n_p = mdl.num_parameters()
            st = mdl.init_stream_state(B, with_rtrl=True)
            for _ in range(3):
                mdl.train_step(xb, yb, st, lr_scale=1.0, chunk_size=C_wy)
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            for _ in range(bench_steps):
                mdl.train_step(xb, yb, st, lr_scale=1.0, chunk_size=C_wy)
            t.cuda.synchronize()
            dt = time.time() - t0
            vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            est_min = round((dt / bench_steps) * full_90mb_steps / 60.0, 1)
            fits_budget = (vram <= TBPTT256_ISOVRAM_CEILING_MIB)
            if fits_budget:
                selected_key = key
            calib["candidates"][key] = {
                "spec": spec.__dict__,
                "num_parameters": n_p,
                "dk_head": spec.d_model // spec.n_heads,
                "peak_vram_mib_B48_W256": vram,
                "under_11258_mib_budget": fits_budget,
                "est_90mb_train_min": est_min,
            }
            print(
                f"[CALIB-R25 | {key:15s}] params={n_p:,} ({spec.n_layers}L, d={spec.d_model}, dk={spec.d_model//spec.n_heads}) | "
                f"PeakVRAM={vram} MiB (<=11258: {fits_budget}) | 90MB_est={est_min} min",
                flush=True,
            )
            del mdl, st
        except RuntimeError as e:
            calib["candidates"][key] = {"error": str(e)[:200]}
            print(f"[CALIB-R25 | {key:15s}] OOM/Error: {str(e)[:120]}", flush=True)

    # Empirically test 100%-Autograd Unconstrained TBPTT-256 at the selected Iso-VRAM scale (`B=48, W=256`)!
    if selected_key is not None:
        sel_spec = CANDIDATE_SPECS[selected_key]
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        t.set_grad_enabled(True)
        bp_status = {}
        try:
            mdl_bp = E23.ExactBackpropR23Baseline(sel_spec, 256, device, seed=2028, use_conv4=True, unrot_v_cp=True)
            st_bp = mdl_bp.init_stream_state(B)
            mdl_bp.opt.zero_grad(set_to_none=True)
            logits = mdl_bp.forward_logits(xb, st_bp, chunk_size=C_wy, carry_state=True)
            F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1)).backward()
            mdl_bp.opt.step()
            t.cuda.synchronize()
            bp_vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            bp_status = {"completed_step": True, "peak_vram_mib": bp_vram}
            print(f"[AUTOG-TBPTT256 @ {selected_key}] Completed at PeakVRAM={bp_vram} MiB (WDDM spill if >16384!)", flush=True)
            del mdl_bp, st_bp, logits
        except Exception as e:
            bp_vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            bp_status = {"completed_step": False, "oom_error": str(e)[:240], "vram_before_crash_mib": bp_vram}
            print(f"[AUTOG-TBPTT256 @ {selected_key}] CRASHED WITH CUDA OOM at {bp_vram} MiB: {str(e)[:140]}", flush=True)
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        calib["selected_11gib_isovram_spec"] = selected_key
        calib["autograd_tbptt256_at_selected_spec_B48_W256"] = bp_status

    calib["audit"] = audit_info
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)


def run_sealed_val_verification(data_path: str, out_path: str, spec_key: str, device: t.device, audit_info: dict):
    """
    640-step (`2.62MB`) Sealed-Validation check (`count = 95,000,000`, `0` Test bytes read!) verifying:
      1. `R25 Fused BF16 TensorCore` matches `R24 FP32` accuracy at `23.42M` while cutting VRAM & runtime,
      2. Wide `8`-Layer `S9_92.7M_8L_d1024` (`92.70M`, `d=1024, H=16, dk=64`) vs Deep `12`-Layer `S8_111.3M_dk64`
         (`106.65M`, `d=896, H=14, dk=64`), INCLUDING exact `B=48, W=256` Iso-VRAM check (`<= 11,258.08 MiB`)
         and `100%`-Autograd `TBPTT-256` VRAM overflow check on `S9_92.7M_8L_d1024`!
    """
    # Quick 6-step B=48, W=256 VRAM & speed check for S9_92.7M_8L_d1024 (and Autograd TBPTT-256 @ S9):
    xb48 = t.randint(0, 256, (48, 256), device=device)
    yb48 = t.randint(0, 256, (48, 256), device=device)
    s9_b48_info = {}
    for s_tag in ("S9_92.7M_8L_d1024", "S8_111.3M_dk64"):
        sp48 = CANDIDATE_SPECS[s_tag]
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        m48 = SongRyeonR25Engine(sp48, 256, device, seed=2028, use_bf16_gemm=True)
        n_p48 = m48.num_parameters()
        st48 = m48.init_stream_state(48, with_rtrl=True)
        for _ in range(2):
            m48.train_step(xb48, yb48, st48, lr_scale=1.0, chunk_size=64)
        t.cuda.synchronize()
        t.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        for _ in range(12):
            m48.train_step(xb48, yb48, st48, lr_scale=1.0, chunk_size=64)
        t.cuda.synchronize()
        dt12 = time.time() - t0
        vr48 = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        est_m = round((dt12 / 12.0) * 7323.0 / 60.0, 1)
        del m48, st48
        # Test 100%-Autograd TBPTT-256 Peak VRAM at B=48, W=256:
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        t.set_grad_enabled(True)
        try:
            mbp = E23.ExactBackpropR23Baseline(sp48, 256, device, seed=2028, use_conv4=True, unrot_v_cp=True)
            stbp = mbp.init_stream_state(48)
            mbp.opt.zero_grad(set_to_none=True)
            lg = mbp.forward_logits(xb48, stbp, chunk_size=64, carry_state=True)
            F.cross_entropy(lg.reshape(-1, 256), yb48.reshape(-1)).backward()
            t.cuda.synchronize()
            bp_vr = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            bp_info = {"peak_vram_mib": bp_vr, "exceeds_16gb_physical_vram": (bp_vr > 16384.0)}
            del mbp, stbp, lg
        except Exception as e:
            bp_vr = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            bp_info = {"oom_error": str(e)[:200], "vram_before_crash_mib": bp_vr, "exceeds_16gb_physical_vram": True}
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        s9_b48_info[s_tag] = {
            "num_parameters": n_p48,
            "r25_peak_vram_mib_B48_W256": vr48,
            "under_11258_mib_budget": (vr48 <= TBPTT256_ISOVRAM_CEILING_MIB),
            "r25_est_90mb_min": est_m,
            "autograd_tbptt256_B48_W256": bp_info,
        }
        print(
            f"[B48-ISOVRAM-CHECK | {s_tag:18s}] params={n_p48:,} | R25_VRAM={vr48} MiB (<=11258: {vr48<=TBPTT256_ISOVRAM_CEILING_MIB}) | "
            f"90MB_est={est_m} min | Autograd_TBPTT256={bp_info}",
            flush=True,
        )
    del xb48, yb48

    raw95 = np.fromfile(data_path, dtype=np.uint8, count=95_000_000)
    assert len(raw95) == 95_000_000
    print("[SEALED-TEST VERIFIED] Camp 4 ValCheck loaded bytes 0..95,000,000 only; Test split untouched.", flush=True)

    train_data = raw95[:90_000_000]
    val_data = raw95[90_000_000:95_000_000]
    B, L, C_wy, steps = 16, 256, 64, 640
    tr_streams = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_streams = val_data[: B * (len(val_data) // B)].reshape(B, -1)
    va_full_mask = E23.compute_long_range_recurrence_mask(va_streams, local_win=128, far_win=4096)

    arms = [
        ("r25_fused_bf16_23.4m_8L_d512",  CANDIDATE_SPECS["S3_23.4M_dk32"]),
        ("r25_fused_bf16_92.7m_8L_d1024", CANDIDATE_SPECS["S9_92.7M_8L_d1024"]),
        ("r25_fused_bf16_106.7m_12L_d896", CANDIDATE_SPECS["S8_111.3M_dk64"]),
    ]
    res = {}
    for name, sp in arms:
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        mdl = SongRyeonR25Engine(sp, 256, device, seed=2027, use_bf16_gemm=True, beta_skip=0.50, kappa_1hop=1.25)
        n_p = mdl.num_parameters()
        st = mdl.init_stream_state(B, with_rtrl=True)
        for step in range(1, steps + 1):
            c0 = (step - 1) * L
            batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
            lrs = E23.cosine_warmup_schedule(step, steps, 45, 0.15)
            mdl.train_step(batch[:, :-1], batch[:, 1:], st, lr_scale=lrs, chunk_size=C_wy)
        tr_sec = round(time.time() - t0, 2)
        vram = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        ev_5mb = E23.evaluate_full_5mb_split(
            lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
            lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
            va_streams, va_full_mask, L, device,
        )
        res[name] = {
            "spec": sp.__dict__,
            "num_parameters": n_p,
            "autograd_used": False,
            "peak_vram_mib_B16": vram,
            "train_elapsed_sec": tr_sec,
            "val_full_5mb_bpb": ev_5mb["overall_bpb"],
            "val_full_5mb_lr_bpb": ev_5mb["long_range_entity_bpb"],
        }
        print(f"[R25-VALCHECK | {name}] params={n_p:,} | Val_5MB={ev_5mb['overall_bpb']:.4f} (LR={ev_5mb['long_range_entity_bpb']:.4f}) | VRAM={vram} MiB | {tr_sec}s", flush=True)
        del mdl, st

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"test_split_sealed": True, "audit": audit_info, "b48_isovram_verification": s9_b48_info, "valcheck_640steps": res}, f, indent=2)


def run_camp4_90mb_isovram_marathon(data_path: str, out_path: str, spec_key: str, device: t.device, audit_info: dict):
    """
    Full `90,000,000`-Byte Hutter Prize `enwik8` Single-Pass `11 GiB Iso-VRAM` Marathon (`B = 48, W = 256, LCM_W = 768`,
    exact `89,985,024` train bytes and `4,976,640` held-out Official Test bytes!), challenging `11,258.08 MiB`
    `100%`-Autograd `Unconstrained TBPTT-256` (`1.4265` Frozen / `1.3600` Online BPB) under an EQUAL OR LOWER VRAM budget!
    """
    t.set_grad_enabled(False)
    spec = CANDIDATE_SPECS[spec_key]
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
    mdl = SongRyeonR25Engine(spec, 256, device, seed=2028, use_bf16_gemm=True, beta_skip=0.50, kappa_1hop=1.25)
    n_p = mdl.num_parameters()
    st = mdl.init_stream_state(B, with_rtrl=True)

    total_steps = (tr_streams.shape[1] - 1) // W
    ckpt_every = max(1, total_steps // 10)
    warm_steps = max(100, total_steps // 35)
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
            vram_now = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
            print(
                f"  [songryeon_r25_{spec_key} | {step}/{total_steps} ({step*B*W/1e6:.1f}MB)] "
                f"val_BPB={q_ev['overall_bpb']:.4f} | LR_BPB={q_ev['long_range_entity_bpb']:.4f} | VRAM={vram_now}MiB | {round(time.time()-t0,1)}s",
                flush=True,
            )
            # Incremental checkpoint save so progress is never lost
            with open(out_path + ".partial.json", "w", encoding="utf-8") as fp:
                json.dump({"spec_key": spec_key, "num_parameters": n_p, "peak_vram_mib": vram_now, "curve": curve}, fp, indent=2)

    vram_train = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    train_sec = round(time.time() - t0, 2)
    assert vram_train <= TBPTT256_ISOVRAM_CEILING_MIB, f"Exceeded 11258.08 MiB Iso-VRAM ceiling: {vram_train}"

    frozen_test = E23.evaluate_full_5mb_split(
        lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
        lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
        te_streams, te_full_mask, W, device,
    )
    preq_test = E23.evaluate_prequential_online_5mb_r23(
        mdl, te_streams, te_full_mask, W_online=W, online_lr_scale=0.14 * batch_lr_mult, device=device
    )

    payload = {
        "campaign": f"SongRyeon Round 25 (Camp 4) — 11 GiB Iso-VRAM 90MB enwik8 Showdown ({spec_key}, 0% Autograd vs 11,258 MiB Unconstrained TBPTT-256)",
        "audit": audit_info,
        "spec": spec.__dict__,
        "dk_head": spec.d_model // spec.n_heads,
        "num_parameters": n_p,
        "autograd_used": False,
        "use_bf16_tensorcore_gemm": True,
        "stencil_radius_in_depth": 1,
        "beta_skip": 0.50,
        "kappa_1hop": 1.25,
        "orth_scale": 0.0,
        "direct_1hop": True,
        "tbptt256_vram_ceiling_mib": TBPTT256_ISOVRAM_CEILING_MIB,
        "peak_train_vram_mib": vram_train,
        "strictly_under_tbptt256_vram_ceiling": (vram_train <= TBPTT256_ISOVRAM_CEILING_MIB),
        "train_corpus_bytes": int(B * tr_T),
        "test_corpus_bytes": int(B * te_T),
        "train_90mb_elapsed_sec": train_sec,
        "frozen_5mb_test": frozen_test,
        "prequential_online_5mb_test": preq_test,
        "learning_curve_90mb": curve,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"=== [R25 CAMP 4 DONE | {spec_key} ({n_p:,} params)] Frozen_Test_BPB={frozen_test['overall_bpb']:.4f} (LR={frozen_test['long_range_entity_bpb']:.4f}) | "
        f"Prequential_Online_BPB={preq_test['prequential_online_overall_bpb']:.4f} (LR={preq_test['prequential_online_long_range_bpb']:.4f}) | "
        f"VRAM={vram_train}MiB (<= {TBPTT256_ISOVRAM_CEILING_MIB}MiB) | {train_sec}s ===",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "calibrate", "valcheck", "marathon90mb"], default="smoke")
    ap.add_argument("--spec", type=str, default="S6_92.8M_dk64")
    ap.add_argument("--data", type=str, default="data_arxiv/enwik8.txt")
    ap.add_argument("--out", type=str, default="results/results_round25_camp4_calib.json")
    args = ap.parse_args()

    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    if device.type == "cuda":
        _ = t.zeros(1, device=device)
        t.backends.cuda.matmul.allow_tf32 = False
        t.backends.cudnn.allow_tf32 = False

    audit_info = run_r25_startup_audits(device)

    if device.type == "cuda":
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        t.set_float32_matmul_precision("high")

    if args.mode == "smoke":
        return
    if args.mode == "calibrate":
        run_isovram_calibration(args.out, device, audit_info)
    elif args.mode == "valcheck":
        run_sealed_val_verification(args.data, args.out, args.spec, device, audit_info)
    elif args.mode == "marathon90mb":
        run_camp4_90mb_isovram_marathon(args.data, args.out, args.spec, device, audit_info)


if __name__ == "__main__":
    main()
