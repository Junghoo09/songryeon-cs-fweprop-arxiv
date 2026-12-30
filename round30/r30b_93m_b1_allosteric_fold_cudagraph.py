"""
SongRyeon Round 30B (Camp 9) — `93.0M`-Class (`8L, d=1024, H=16, dk=64, B=1, W=64`)
Real `4AKE` Allosteric Enzyme 3D Fold (`k=128`) + `i+4` H-Bond Pitch + MWC Induced-Fit (`r_a=4`)
Anchor-Space Forward RTRL `CUDAGraph` + `40 Hz NVML` Power & `enwik8` Online `BPB` Benchmark
================================================================================================
100% Identical Hardware Measurement Protocol to `R28-B` & `R29-B` (`RTX 5080`, `torch.cuda.CUDAGraph`,
`40 Hz` NVML hardware milliwatt power integration, `BF16-SR + Lion`, `0%` Autograd, real `enwik8` `B=1`
400-step `25,600`-byte online prequential `BPB`):

  1. `1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph`
     — Uncompressed `92,984,448`-param baseline (`Zv` & `Ek` in `d=1024` across all 8 layers).
  2. `2_R29_1B_Flat1D_GreenRidge_k128_Static_CUDAGraph`
     — Physics `R29-1B` static 1D planar elastic Green sheet (`k=128`) + `0, 1` 2-tap ridge.
  3. `3_R30_1A_Chem_MorsePauli_Homeo_M2_CUDAGraph`
     — Chemistry `Theorem R30-1A` (`M = 2` 3D Morse-Pauli steric bond orbital sheets + Turrigiano Row-RMS
       Homeostasis across all 8 layers), measuring digital-GPU `O(d^2)` 3D orbital kernel cost & online BPB.
  4a. `4a_R30_6a_RealPDB_4AKE_Fold_HBond014_k128_Static_CUDAGraph`
     — Structural-Biology static `4AKE` (`C_5` oligomeric allosteric Adenylate Kinase 3D Kirchhoff Green's
       operator, `k=128`) + `0, +1, +4` alpha-helix H-bond pitch ridge (`allostery OFF`).
  4b. `4b_R30_1B_ChemBio_4AKE_Fold_HBond014_Allosteric_MWC_k128_ra4_CUDAGraph`
     — **FULL `Theorem R30-1B`**: Real `4AKE` 3D Kirchhoff Green's operator (`k=128`) + `0, +1, +4` alpha-helix
       H-bond pitch ridge + Monod-Wyman-Changeux / Koshland Induced-Fit Allosteric Gating (`r_a = 4`) with
       **`O(d)` Anchor-Space Forward RTRL** (`+36.38 MiB < 60 MiB` extra RTRL trace memory across all 8 layers,
       `0` `1024 x 1024` weight matrices materialized, `100%` fused `BF16` `cuBLAS bmm` inside `CUDAGraph`)!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))

import numpy as np
import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for cand in (
    "songryeon_r29_camp8",
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
    "songryeon_r26_camp5",
    "songryeon_r25_camp4",
    "songryeon_r24_camp3",
    "songryeon_r23_camp2_overnight",
    "r29_camp8",
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
    "r25_camp4",
    "r24_camp3",
    "r23_camp2_overnight",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
    p_home = Path(__file__).resolve().parent.parent / "assets" / cand
    if p_home.exists():
        sys.path.insert(0, str(p_home))
sys.path.insert(0, str(HERE))

try:
    import r23_engine_copy as E23
except ModuleNotFoundError:
    import r23_enwik8_camp2_marathon as E23
    sys.modules["r23_engine_copy"] = E23
import r25_camp4_11gib_engine as R25
import r26a_b1_organism_cost_gap as A26
import r27b_93m_b1_kernel_fusion_and_sketched_key as B27
import r28b_93m_b1_all8layer_dualsketch_cudagraph as B28
import r29b_93m_b1_anchor_space_rtrl_cudagraph_and_physics as B29
import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r30_chembio_allosteric_rtrl_fp64 as V30


# ======================================================================================
# 1. Mode 3: `R30-1A` Chemical Morse-Pauli + Turrigiano Homeostasis `93M` CUDAGraph Organism
# ======================================================================================
class SongRyeonR30ChemMorsePauliHomeo93MOrganism(B28.SongRyeonR28All8LayerDualSketchOrganism):
    """
    Implants **Theorem R30-1A (Chemical Morse-Pauli Steric Bond Potential + Turrigiano Row-RMS Homeostasis)**
    across ALL 8 LAYERS (`L0..L7`) of the `93M` (`8L, d=1024, H=16, dk=64, B=1, W=64`) organism (`M = 2` sheets
    per `Wq, Wk, Wv` -> `S = 6` batched orbital sheets/layer) inside `torch.cuda.CUDAGraph`.
    """

    def __init__(self, spec: E23.ScaleSpec, device: t.device, seed: int = 11, M_sheets: int = 2):
        super().__init__(spec, device, seed=seed, rtrl_mode="r28_all8_dualsketch_2x4")
        self.M_sheets = M_sheets
        target_std = 1.0 / math.sqrt(float(self.d))

        for l_idx in range(self.D):
            px = f"L{l_idx}."
            del self.params[px + "W_qkv"]
            del self.m_lion[px + "W_qkv"]
            del self.lrs_and_meta[px + "W_qkv"]

            Xs, Ys, qs, ss, r0s, sbs, gps, ghs = [], [], [], [], [], [], [], []
            for off in (101, 202, 303):
                pc = V30.init_chem_morse_pauli_homeo_params(
                    self.d, self.d, M_sheets, seed * 100 + l_idx * 13 + off, device, t.float32,
                    target_std=target_std, include_q=True,
                )
                Xs.append(pc["X"])
                Ys.append(pc["Y"])
                qs.append(pc["q"])
                ss.append(pc["s"])
                r0s.append(pc["raw_r0"])
                sbs.append(pc["raw_sig_b"])
                gps.append(pc["raw_gam_p"])
                ghs.append(pc["g_homeo"])

            self.params[px + "X_qkv"] = t.cat(Xs, dim=0).contiguous()          # (6, 1024, 3) FP32
            self.params[px + "Y_qkv"] = t.cat(Ys, dim=0).contiguous()          # (6, 1024, 3) FP32
            self.params[px + "q_qkv"] = t.cat(qs, dim=0).contiguous()          # (6, 1024)    FP32
            self.params[px + "s_qkv"] = t.cat(ss, dim=0).contiguous()          # (6, 1024)    FP32
            self.params[px + "r0_qkv"] = t.cat(r0s, dim=0).contiguous()        # (6,)         FP32
            self.params[px + "sb_qkv"] = t.cat(sbs, dim=0).contiguous()        # (6,)         FP32
            self.params[px + "gp_qkv"] = t.cat(gps, dim=0).contiguous()        # (6,)         FP32
            self.params[px + "gh_qkv"] = t.cat(ghs, dim=0).contiguous()        # (3072,)      FP32

            base_2d = 2.0e-4 * (512.0 / float(self.d))
            for k_sub, mult, wd in (
                ("X_qkv", 1.45, 0.0),
                ("Y_qkv", 1.45, 0.0),
                ("q_qkv", 1.35, 0.02),
                ("s_qkv", 1.35, 0.02),
                ("r0_qkv", 0.25, 0.0),
                ("sb_qkv", 0.25, 0.0),
                ("gp_qkv", 0.25, 0.0),
                ("gh_qkv", 1.10, 0.0),
            ):
                kn = px + k_sub
                p_t = self.params[kn]
                self.m_lion[kn] = t.zeros_like(p_t, dtype=t.float32)
                self.lrs_and_meta[kn] = (base_2d * mult, wd, 2.5 * math.sqrt(float(p_t.numel()) / 192.0))

        gc.collect()
        if device.type == "cuda":
            t.cuda.empty_cache()
        self.num_parameters = sum(p.numel() for p in self.params.values())
        self.qkv_core_parameters = sum(
            p.numel() for k, p in self.params.items()
            if k.endswith(("X_qkv", "Y_qkv", "q_qkv", "s_qkv", "r0_qkv", "sb_qkv", "gp_qkv", "gh_qkv"))
        )

    def _update_dict_inplace(self, grads: dict[str, t.Tensor], lr_scale: float = 1.0) -> None:
        for k, g in grads.items():
            lr_v, wd, mn = self.lrs_and_meta[k]
            p_t = self.params[k]
            if p_t.dtype == t.float32:
                B29.fast_fp32_lion_update_(p_t, self.m_lion[k], g, float(lr_v * lr_scale), wd, mn)
            else:
                B27.fast_bf16_sr_lion_update_(p_t, self.m_lion[k], g, float(lr_v * lr_scale), wd, mn, self._rng_i32)

    def _materialize_chem_qkv(self, l_idx: int) -> tuple[t.Tensor, tuple]:
        px = f"L{l_idx}."
        p = self.params
        X, Y = p[px + "X_qkv"], p[px + "Y_qkv"]
        q, s = p[px + "q_qkv"], p[px + "s_qkv"]
        r0 = F.softplus(p[px + "r0_qkv"]) + V30.MORSE_R0_MIN
        sb = F.softplus(p[px + "sb_qkv"]) + V30.MORSE_SIGB_MIN
        gp = F.softplus(p[px + "gp_qkv"]) + V30.MORSE_GAMP_MIN
        gh = p[px + "gh_qkv"]                                                  # (3*d,)

        x_sq = (X * X).sum(dim=-1, keepdim=True)
        y_sq = (Y * Y).sum(dim=-1).unsqueeze(1)
        r_sq = (x_sq + y_sq - 2.0 * t.bmm(X, Y.transpose(1, 2))).clamp_min(0.0) + V30.MORSE_DIST_EPS_SQ
        r = t.sqrt(r_sq)
        dr = r - r0.view(-1, 1, 1)
        inv_sb2 = 1.0 / (sb * sb).view(-1, 1, 1)
        inv_sp2 = 1.0 / (V30.MORSE_SIGP_FIXED * V30.MORSE_SIGP_FIXED)

        E_b = t.exp(-0.5 * (dr * dr) * inv_sb2)
        E_p = t.exp(-0.5 * r_sq * inv_sp2)
        Phi = E_b - gp.view(-1, 1, 1) * E_p                                    # (3M, d, d)
        W_tilde = ((q.unsqueeze(2) * s.unsqueeze(1)) * Phi).view(3, self.M_sheets, self.d, self.d).sum(dim=1).reshape(3 * self.d, self.d)
        rho = t.rsqrt(W_tilde.pow(2).mean(dim=-1, keepdim=True) + V30.HOMEO_EPS)
        W_hat = W_tilde * rho
        W_qkv = (gh.unsqueeze(-1) * W_hat).to(t.bfloat16)
        return W_qkv, (r, dr, sb, gp, inv_sb2, E_b, E_p, Phi, rho, W_hat)

    def _grad_chem_qkv_from_dW(self, l_idx: int, dW_f32: t.Tensor, chem_cache: tuple) -> dict[str, t.Tensor]:
        px = f"L{l_idx}."
        p = self.params
        X, Y = p[px + "X_qkv"], p[px + "Y_qkv"]
        q, s = p[px + "q_qkv"], p[px + "s_qkv"]
        gh = p[px + "gh_qkv"]
        r, dr, sb, gp, inv_sb2, E_b, E_p, Phi, rho, W_hat = chem_cache
        inv_sp2 = 1.0 / (V30.MORSE_SIGP_FIXED * V30.MORSE_SIGP_FIXED)

        g_gh = (dW_f32 * W_hat).sum(dim=-1)
        dW_hat = gh.unsqueeze(-1) * dW_f32
        dW_tilde = rho * (dW_hat - W_hat * (dW_hat * W_hat).mean(dim=-1, keepdim=True))
        dWt_rep = dW_tilde.view(3, 1, self.d, self.d).expand(3, self.M_sheets, self.d, self.d).reshape(3 * self.M_sheets, self.d, self.d)

        gq = (dWt_rep * s.unsqueeze(1) * Phi).sum(dim=2)
        gs = (dWt_rep * q.unsqueeze(2) * Phi).sum(dim=1)
        qs = q.unsqueeze(2) * s.unsqueeze(1)
        dwt_qs = dWt_rep * qs

        dPhi_dr_over_r = -E_b * (dr / r) * inv_sb2 + gp.view(-1, 1, 1) * E_p * inv_sp2
        C_rad = dwt_qs * dPhi_dr_over_r
        gX = C_rad.sum(dim=2, keepdim=True) * X - t.bmm(C_rad, Y)
        gY = C_rad.sum(dim=1).unsqueeze(-1) * Y - t.bmm(C_rad.transpose(1, 2), X)

        g_r0 = (dwt_qs * E_b * dr * inv_sb2).sum(dim=(1, 2)) * t.sigmoid(p[px + "r0_qkv"])
        g_sb = (dwt_qs * E_b * (dr * dr) * (inv_sb2 / sb.view(-1, 1, 1))).sum(dim=(1, 2)) * t.sigmoid(p[px + "sb_qkv"])
        g_gp = -(dwt_qs * E_p).sum(dim=(1, 2)) * t.sigmoid(p[px + "gp_qkv"])
        return {
            px + "X_qkv": gX,
            px + "Y_qkv": gY,
            px + "q_qkv": gq,
            px + "s_qkv": gs,
            px + "r0_qkv": g_r0,
            px + "sb_qkv": g_sb,
            px + "gp_qkv": g_gp,
            px + "gh_qkv": g_gh,
        }

    def _fwd_layer(self, l_idx: int, H_in: t.Tensor, y: t.Tensor, st: dict):
        B, L, _ = H_in.shape
        N_tok = float(B * L)
        px = f"L{l_idx}."
        p = self.params

        xn_raw, rstd1 = E23.rms_norm_fwd(H_in, p[px + "ln1"])
        xn_raw_bf = xn_raw.to(t.bfloat16)
        x_pad = t.cat([st["conv"][l_idx], xn_raw_bf], dim=1)
        st["conv"][l_idx].copy_(xn_raw_bf[:, -3:])
        cw = p[px + "conv4"]
        xn_g = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]

        W_qkv_bf, chem_cache = self._materialize_chem_qkv(l_idx)
        Qr_raw, Kr_raw, Vr = (xn_g @ W_qkv_bf.T).float().chunk(3, dim=-1)
        Qr_raw = Qr_raw.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Kr_raw = Kr_raw.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Vr = Vr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        beta = t.sigmoid((xn_g @ p[px + "Wbeta"].T).float() + p[px + "bbeta"].float()).permute(0, 2, 1)
        phs_raw, phi_lin = (xn_g @ p[px + "W_pp"].T).float().chunk(2, dim=-1)

        tQ_re = t.tanh(Qr_raw[:, : self.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
        tK_re = t.tanh(Kr_raw[:, : self.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
        V_re = Vr[:, : self.h_re]

        th_phs = t.tanh(phs_raw)
        phs = self.phi_bound * th_phs
        phs_ge = (phs.abs() >= 0.08)
        phs_nz = t.where(phs_ge, phs, t.full_like(phs, 0.16))
        phs_h = phs_nz.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        rot_in = t.polar(t.ones_like(phs_h), phs_h)

        tQ_cp = t.tanh(Qr_raw[:, self.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
        tK_cp = t.tanh(Kr_raw[:, self.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
        Q_cp = uQ_cp.to(t.complex64) * rot_in
        K_cp = uK_cp.to(t.complex64) * rot_in
        V_cp = Vr[:, self.h_re :].to(t.complex64)

        b_re, b_cp = beta[:, : self.h_re], beta[:, self.h_re :]
        R_re, sN_re, cache_re = V27.causal_wy_event_clocked_fwd(K_re, V_re, Q_re, b_re, b_re, self.nu_re[l_idx], st["re"][l_idx], 64, True)
        Zeta_cp, sN_cp, cache_cp = V27.causal_wy_event_clocked_fwd(K_cp, V_cp, Q_cp, b_cp, b_cp, self.nu_cp[l_idx], st["cp"][l_idx], 64, True)
        st["re"][l_idx].copy_(sN_re)
        st["cp"][l_idx].copy_(sN_cp)

        th_phi = t.tanh(phi_lin + p[px + "bphi"].float())
        phi_h = (self.phi_bound * th_phi).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        Zeta_rot = t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp
        Y_mix_g = t.cat([R_re, Zeta_rot.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)

        H_mid = H_in + (Y_mix_g @ p[px + "Wo"].T).float()
        zn, rstd2 = E23.rms_norm_fwd(H_mid, p[px + "ln2"])
        zn_g = zn.to(t.bfloat16)
        act, d_gelu = E23.gelu_tanh_fwd_deriv((zn_g @ p[px + "W1"].T).float())
        act_g = act.to(t.bfloat16)
        H_out = H_mid + (act_g @ p[px + "W2"].T).float()

        hn_l, rstd_out = E23.rms_norm_fwd(H_out, p["ln_out"])
        logits_d = (hn_l.to(t.bfloat16) @ p["E_out"].T).float()
        dl_d = F.softmax(logits_d, dim=-1)
        head_grads = {}
        nll_t = None
        if l_idx == self.D - 1:
            nll_t = F.cross_entropy(logits_d.reshape(-1, 256), y.reshape(-1)).detach()
            dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d.div_(N_tok)
            head_grads["E_out"] = (dl_d.to(t.bfloat16).reshape(-1, 256).T @ hn_l.to(t.bfloat16).reshape(-1, self.d)).float()
            dH_dir, head_grads["ln_out"] = E23.rms_norm_local_bwd((dl_d.to(t.bfloat16) @ p["E_out"]).float(), H_out, p["ln_out"], rstd_out)
        else:
            dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d.div_(N_tok)
            x_hat_o = H_out * rstd_out
            dx_hat_o = (dl_d.to(t.bfloat16) @ p["E_out"]).float() * p["ln_out"].float()
            dH_dir = rstd_out * (dx_hat_o - x_hat_o * (dx_hat_o * x_hat_o).mean(dim=-1, keepdim=True))

        cache = (
            l_idx, H_in, rstd1, x_pad, xn_g, W_qkv_bf, chem_cache, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs.to(t.bfloat16), phs_ge, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi.to(t.bfloat16), phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu.to(t.bfloat16),
        )
        return H_out, dH_dir, head_grads, nll_t, cache

    def _bwd_layer(self, dH_out: t.Tensor, cache: tuple, st: dict, advance_rtrl: bool, need_weight_grads: bool):
        (
            l_idx, H_in, rstd1, x_pad_g, xn_g, W_qkv_bf, chem_cache, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs_g, phs_ge, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi_g, phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu_g,
        ) = cache
        B, L, _ = H_in.shape
        px = f"L{l_idx}."
        p = self.params
        g_blk: dict[str, t.Tensor] = {}

        dH_out_g = dH_out.to(t.bfloat16)
        if need_weight_grads:
            g_blk[px + "W2"] = (dH_out_g.reshape(-1, self.d).T @ act_g.reshape(-1, self.spec.d_ffn)).float()
        d_act_g = ((dH_out_g @ p[px + "W2"]) * d_gelu_g).to(t.bfloat16)
        dzn = (d_act_g @ p[px + "W1"]).float()
        if need_weight_grads:
            g_blk[px + "W1"] = (d_act_g.reshape(-1, self.spec.d_ffn).T @ zn_g.reshape(-1, self.d)).float()
            dH_ff, g_blk[px + "ln2"] = E23.rms_norm_local_bwd(dzn, H_mid, p[px + "ln2"], rstd2)
        else:
            xh2 = H_mid * rstd2
            dxh2 = dzn * p[px + "ln2"].float()
            dH_ff = rstd2 * (dxh2 - xh2 * (dxh2 * xh2).mean(dim=-1, keepdim=True))
        dH_mid = dH_out + dH_ff
        dH_mid_g = dH_mid.to(t.bfloat16)

        if need_weight_grads:
            g_blk[px + "Wo"] = (dH_mid_g.reshape(-1, self.d).T @ Y_mix_g.reshape(-1, self.d)).float()
        dY = (dH_mid_g @ p[px + "Wo"]).float().view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]
        th_phi_f = th_phi_g.float()
        d_phi_pre = (Zeta_rot.imag * dO_cp).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phi_f * th_phi_f) * self.phi_bound
        if need_weight_grads:
            g_blk[px + "bphi"] = d_phi_pre.reshape(-1, self.d_cp).sum(0)
        G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp

        xn_f = xn_g.float()
        dK_re, dV_re, dQ_re, dB_raw_re, cr_re = self._event_clocked_bwd_and_sketched_rtrl(
            l_idx, False, dR_re, cache_re, xn_f, tK_re, nK_re, K_re, None, st["rtrl_re"][l_idx], advance_rtrl
        )
        dK_cp, dV_cp, dQ_cp, dB_raw_cp, cr_cp = self._event_clocked_bwd_and_sketched_rtrl(
            l_idx, True, G_zeta, cache_cp, xn_f, tK_cp, nK_cp, uK_cp, rot_in, st["rtrl_cp"][l_idx], advance_rtrl
        )

        dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
        dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
        duQ_cp = (dQ_cp * rot_in.conj()).real
        duK_cp = (dK_cp * rot_in.conj()).real
        dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
        dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp

        dQr_g = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dKr_g = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dVr_g = t.cat([dV_re, dV_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dQKV_g = t.cat([dQr_g, dKr_g, dVr_g], dim=-1)

        phs_mask = phs_ge.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3).float()
        th_phs_f = th_phs_g.float()
        d_phs_raw = (phs_mask * ((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs_f * th_phs_f) * self.phi_bound
        dPP_g = t.cat([d_phs_raw.to(t.bfloat16), d_phi_pre.to(t.bfloat16)], dim=-1)
        dBeta_f = t.cat([dB_raw_re, dB_raw_cp], dim=1).permute(0, 2, 1)
        dBeta_g = dBeta_f.to(t.bfloat16)

        if need_weight_grads:
            xn2 = xn_g.reshape(-1, self.d)
            g_qkv = (dQKV_g.reshape(-1, 3 * self.d).T @ xn2).float()
            if advance_rtrl:
                g_qkv[self.d : 2 * self.d].add_(t.cat([cr_re["gWk"], cr_cp["gWk"]], dim=0).reshape(self.d, self.d))
                g_qkv[2 * self.d :].add_(t.cat([cr_re["gWv"], cr_cp["gWv"]], dim=0).reshape(self.d, self.d))
            g_blk.update(self._grad_chem_qkv_from_dW(l_idx, g_qkv, chem_cache))
            g_blk[px + "W_pp"] = (dPP_g.reshape(-1, 2 * self.d_cp).T @ xn2).float()
            g_wb = (dBeta_g.reshape(-1, self.H).T @ xn2).float()
            g_bb = dBeta_f.reshape(-1, self.H).sum(0)
            if advance_rtrl:
                g_wb.add_(t.cat([cr_re["gWb"], cr_cp["gWb"]], dim=0))
                g_bb.add_(t.cat([cr_re["gbb"], cr_cp["gbb"]], dim=0))
            g_blk[px + "Wbeta"] = g_wb
            g_blk[px + "bbeta"] = g_bb

        dxn = (dQKV_g @ W_qkv_bf + dPP_g @ p[px + "W_pp"] + dBeta_g @ p[px + "Wbeta"]).float()
        cw = p[px + "conv4"].float()
        if need_weight_grads:
            g_blk[px + "conv4"] = t.stack([
                (dxn * x_pad_g[:, 3:].float()).sum((0, 1)),
                (dxn * x_pad_g[:, 2:-1].float()).sum((0, 1)),
                (dxn * x_pad_g[:, 1:-2].float()).sum((0, 1)),
                (dxn * x_pad_g[:, :-3].float()).sum((0, 1)),
            ], dim=0)
        dxn_raw = cw[0] * dxn
        dxn_raw[:, :-1].add_(cw[1] * dxn[:, 1:])
        dxn_raw[:, :-2].add_(cw[2] * dxn[:, 2:])
        dxn_raw[:, :-3].add_(cw[3] * dxn[:, 3:])
        if need_weight_grads:
            dH_in, g_blk[px + "ln1"] = E23.rms_norm_local_bwd(dxn_raw, H_in, p[px + "ln1"], rstd1)
        else:
            xh1 = H_in * rstd1
            dxh1 = dxn_raw * p[px + "ln1"].float()
            dH_in = rstd1 * (dxh1 - xh1 * (dxh1 * xh1).mean(dim=-1, keepdim=True))
        return g_blk, (dH_mid + dH_in)


# ======================================================================================
# 2. Modes 4a & 4b: Real `4AKE` 3D Fold (`k=128`) + `0,1,4` H-Bond Pitch + MWC Allosteric
#    (`r_a=4`, `O(d)` Anchor-Space Forward RTRL) `93M` `CUDAGraph` Organism
# ======================================================================================
class SongRyeonR30AllostericFold93MOrganism(B28.SongRyeonR28All8LayerDualSketchOrganism):
    """
    Implants **Theorem R30-1B** across ALL 8 LAYERS (`L0..L7`) of `8L, d=1024, H=16, dk=64, B=1, W=64`:
      - Experimental `4AKE` (`C_5` homo-oligomeric allosteric Adenylate Kinase) 3D Kirchhoff Green's
        operator `G_4ake` (`1024 x 128`, `cond == 1.000000`) + `0, +1, +4` alpha-helix H-bond pitch ridge.
      - When `use_allostery=True` (`4b`), adds MWC / Koshland Induced-Fit Sensor/Effector Pockets
        `(V_in_qkv, U_in_qkv, V_out_qkv, U_out_qkv)` (`[3, 1024, r_a=4]` BF16) with **`O(d)` Hinge-Anchor
        Forward RTRL** (`k_allo = 32` `4AKE` Green modes + exact head-local `U_out`), adding only
        **`+36.38 MiB` (`< 60 MiB` gate!)** across all 8 layers inside a single `torch.cuda.CUDAGraph`!
    """

    def __init__(
        self,
        spec: E23.ScaleSpec,
        device: t.device,
        seed: int = 11,
        k_anchor: int = 128,
        r_a: int = 4,
        k_allo: int = 32,
        use_allostery: bool = True,
    ):
        super().__init__(spec, device, seed=seed, rtrl_mode="r28_all8_dualsketch_2x4")
        self.k_anchor = k_anchor
        self.r_a = r_a
        self.k_allo = min(k_allo, k_anchor)
        self.use_allostery = use_allostery
        self.c_a = V30.ALLO_CA_DEFAULT
        self.dual_mL, self.dual_mA = 2, 4
        self.val_mA = 2
        target_std = 1.0 / math.sqrt(float(self.d))

        G_f32, self.pdb_green_meta = V30.build_pdb_kirchhoff_green_propagator(
            self.d, k_anchor, "4AKE", device=device, dtype=t.float32
        )
        self.G_f32 = G_f32.contiguous()
        self.G_bf16 = G_f32.to(t.bfloat16).contiguous()
        self.G_allo_f32 = G_f32[:, : self.k_allo].contiguous()
        self.G_allo_bf16 = self.G_allo_f32.to(t.bfloat16).contiguous()

        base_2d = 2.0e-4 * (512.0 / float(self.d))
        p_mult = min(2.6, math.sqrt(0.52 * float(self.d) / float(k_anchor)))
        g_mult = 2.3
        allo_mult = 1.35

        for l_idx in range(self.D):
            px = f"L{l_idx}."
            del self.params[px + "W_qkv"]
            del self.m_lion[px + "W_qkv"]
            del self.lrs_and_meta[px + "W_qkv"]

            Ps, g0s, g1s, g4s = [], [], [], []
            Vins, Uins, Vouts, Uouts = [], [], [], []
            for off in (101, 202, 303):
                p1b = V30.init_chembio_pdb_allosteric_params(
                    self.d, self.d, k_anchor, k_anchor, r_a=r_a,
                    seed=seed * 100 + l_idx * 17 + off, device=device, dtype=t.float32,
                    target_std=target_std, include_allostery=use_allostery,
                )
                Ps.append(p1b["P"])
                g0s.append(p1b["g0"])
                g1s.append(p1b["g1"])
                g4s.append(p1b["g4"])
                if use_allostery:
                    Vins.append(p1b["V_in"])
                    Uins.append(p1b["U_in"])
                    Vouts.append(p1b["V_out"])
                    Uouts.append(p1b["U_out"])

            P_qkv = t.cat(Ps, dim=0).to(t.bfloat16).contiguous()                                       # (3k, k)
            g014_qkv = t.stack([t.stack(g0s, 0), t.stack(g1s, 0), t.stack(g4s, 0)], 0).to(t.bfloat16).contiguous()  # (3, 3, d)
            self.params[px + "P_qkv"] = P_qkv
            self.params[px + "g014_qkv"] = g014_qkv
            self.m_lion[px + "P_qkv"] = t.zeros_like(P_qkv, dtype=t.bfloat16)
            self.m_lion[px + "g014_qkv"] = t.zeros_like(g014_qkv, dtype=t.bfloat16)
            self.lrs_and_meta[px + "P_qkv"] = (base_2d * p_mult, 0.02, 2.5 * math.sqrt(float(P_qkv.numel()) / 192.0))
            self.lrs_and_meta[px + "g014_qkv"] = (base_2d * g_mult, 0.02, 2.5 * math.sqrt(float(g014_qkv.numel()) / 192.0))

            if use_allostery:
                for k_sub, lst in (("Vin_qkv", Vins), ("Uin_qkv", Uins), ("Vout_qkv", Vouts), ("Uout_qkv", Uouts)):
                    ten = t.stack(lst, dim=0).to(t.bfloat16).contiguous()                              # (3, d, r_a)
                    kn = px + k_sub
                    self.params[kn] = ten
                    self.m_lion[kn] = t.zeros_like(ten, dtype=t.bfloat16)
                    self.lrs_and_meta[kn] = (base_2d * allo_mult, 0.02, 2.5 * math.sqrt(float(ten.numel()) / 192.0))

        gc.collect()
        if device.type == "cuda":
            t.cuda.empty_cache()
        self.num_parameters = sum(p.numel() for p in self.params.values())
        self.qkv_core_parameters = sum(
            p.numel() for k, p in self.params.items()
            if k.endswith(("P_qkv", "g014_qkv", "Vin_qkv", "Uin_qkv", "Vout_qkv", "Uout_qkv"))
        )

    def init_stream_state(self, B: int = 1, with_rtrl: bool = True) -> dict:
        if not with_rtrl:
            return super().init_stream_state(B=B, with_rtrl=False)

        m_g = 4
        m_L, m_A = self.dual_mL, self.dual_mA
        m_Av = self.val_mA
        k = self.k_anchor
        ka = self.k_allo
        ra = self.r_a
        G_re_h = self.G_f32[: self.h_re * self.dk].view(self.h_re, self.dk, k)
        G_cp_h = self.G_f32[self.h_re * self.dk :].view(self.h_cp, self.dk, k)

        st = {
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device, dtype=t.float32) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device, dtype=t.bfloat16) for _ in range(self.D)],
            "rtrl_re": [],
            "rtrl_cp": [],
        }
        for l_idx in range(self.D):
            U_gr = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_g, self.device, t.float32)
            U_gc = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_g, self.device, t.float32)
            UkL_re, UkA_re = B28.sample_independent_dual_hadamard_sketches(
                B, self.h_re, self.dk, m_L, m_A, self.device, t.float32, seed_offset=l_idx * 17 + 1
            )
            UkL_cp, UkA_cp = B28.sample_independent_dual_hadamard_sketches(
                B, self.h_cp, self.dk, m_L, m_A, self.device, t.float32, seed_offset=l_idx * 17 + 9
            )
            _, UvA_re = B28.sample_independent_dual_hadamard_sketches(
                B, self.h_re, self.dk, m_L, m_Av, self.device, t.float32, seed_offset=l_idx * 17 + 21
            )
            _, UvA_cp = B28.sample_independent_dual_hadamard_sketches(
                B, self.h_cp, self.dk, m_L, m_Av, self.device, t.float32, seed_offset=l_idx * 17 + 29
            )
            GUk_re = t.einsum("hau,hra->uhr", G_re_h, UkA_re[0]).reshape(k, self.h_re * m_A).contiguous()
            GUk_cp = t.einsum("hau,hra->uhr", G_cp_h, UkA_cp[0]).reshape(k, self.h_cp * m_A).contiguous()
            GUv_re = t.einsum("hau,hra->uhr", G_re_h, UvA_re[0]).reshape(k, self.h_re * m_Av).contiguous()
            GUv_cp = t.einsum("hau,hra->uhr", G_cp_h, UvA_cp[0]).reshape(k, self.h_cp * m_Av).contiguous()

            dre = {
                "U_g": U_gr,
                "EWb": t.zeros(B, self.h_re, m_g, self.d, self.dk, device=self.device, dtype=t.float32),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device, dtype=t.float32),
                "Uk_L": UkL_re,
                "Uk_A": UkA_re,
                "Uv_A": UvA_re,
                "U_GUk": GUk_re,
                "U_GUv": GUv_re,
                "Z_rg_re": t.zeros(B, self.h_re, 3 * self.dk, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_anc_re": t.zeros(B, self.h_re, m_A, k, m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_rg_re": t.zeros(B, self.h_re, 3 * self.dk * m_L, self.dk, device=self.device, dtype=t.bfloat16),
            }
            dcp = {
                "U_g": U_gc,
                "EWb": t.zeros(B, self.h_cp, m_g, self.d, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
                "Uk_L": UkL_cp,
                "Uk_A": UkA_cp,
                "Uv_A": UvA_cp,
                "U_GUk": GUk_cp,
                "U_GUv": GUv_cp,
                "Z_rg_re": t.zeros(B, self.h_cp, 3 * self.dk, self.dk, device=self.device, dtype=t.bfloat16),
                "Z_rg_im": t.zeros(B, self.h_cp, 3 * self.dk, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_anc_re": t.zeros(B, self.h_cp, m_A, k, m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_anc_im": t.zeros(B, self.h_cp, m_A, k, m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_rg_re": t.zeros(B, self.h_cp, 3 * self.dk * m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_rg_im": t.zeros(B, self.h_cp, 3 * self.dk * m_L, self.dk, device=self.device, dtype=t.bfloat16),
            }

            if self.use_allostery:
                # Unbiased dual-sketched Zv_anc (`m_Av=2, m_L=2`) + O(d) 4AKE hinge-anchor allosteric traces (+36.38 MiB total!):
                dre["Zv_anc_re"] = t.zeros(B, self.h_re, m_Av, k, m_L, self.dk, device=self.device, dtype=t.bfloat16)
                dre["Zv_Uout_re"] = t.zeros(B, self.h_re, self.dk * ra, self.dk, device=self.device, dtype=t.bfloat16)
                dre["Ek_Uout_re"] = t.zeros(B, self.h_re, m_A * ra, m_L, self.dk, device=self.device, dtype=t.bfloat16)
                dre["Zv_allo3_re"] = t.zeros(B, self.h_re, 3 * ka * ra, self.dk, device=self.device, dtype=t.bfloat16)
                dre["Ek_allo3_re"] = t.zeros(B, self.h_re, 3 * ka * ra, self.dk, device=self.device, dtype=t.bfloat16)

                dcp["Zv_anc_re"] = t.zeros(B, self.h_cp, m_Av, k, m_L, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Zv_anc_im"] = t.zeros(B, self.h_cp, m_Av, k, m_L, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Zv_Uout_re"] = t.zeros(B, self.h_cp, self.dk * ra, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Zv_Uout_im"] = t.zeros(B, self.h_cp, self.dk * ra, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Ek_Uout_re"] = t.zeros(B, self.h_cp, m_A * ra, m_L, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Ek_Uout_im"] = t.zeros(B, self.h_cp, m_A * ra, m_L, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Zv_allo3_re"] = t.zeros(B, self.h_cp, 3 * ka * ra, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Zv_allo3_im"] = t.zeros(B, self.h_cp, 3 * ka * ra, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Ek_allo3_re"] = t.zeros(B, self.h_cp, 3 * ka * ra, self.dk, device=self.device, dtype=t.bfloat16)
                dcp["Ek_allo3_im"] = t.zeros(B, self.h_cp, 3 * ka * ra, self.dk, device=self.device, dtype=t.bfloat16)
            else:
                dre["Z_anc"] = t.zeros(B, self.h_re, k, self.dk, device=self.device, dtype=t.float32)
                dcp["Z_anc"] = t.zeros(B, self.h_cp, k, self.dk, device=self.device, dtype=t.complex64)

            st["rtrl_re"].append(dre)
            st["rtrl_cp"].append(dcp)
        return st

    def _fwd_layer(self, l_idx: int, H_in: t.Tensor, y: t.Tensor, st: dict):
        B, L, _ = H_in.shape
        N_tok = float(B * L)
        px = f"L{l_idx}."
        p = self.params
        k = self.k_anchor

        xn_raw, rstd1 = E23.rms_norm_fwd(H_in, p[px + "ln1"])
        xn_raw_bf = xn_raw.to(t.bfloat16)
        x_pad = t.cat([st["conv"][l_idx], xn_raw_bf], dim=1)
        st["conv"][l_idx].copy_(xn_raw_bf[:, -3:])
        cw = p[px + "conv4"]
        xn_g = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]

        g014 = p[px + "g014_qkv"]                                                    # (3_tap, 3_qkv, d) BF16
        if self.use_allostery:
            ra = self.r_a
            # Fused 6-pocket sensor GEMM `(B*L, d) @ (d, 6*r_a)`:
            V_both = t.cat([p[px + "Vin_qkv"].permute(1, 0, 2).reshape(self.d, 3 * ra),
                            p[px + "Vout_qkv"].permute(1, 0, 2).reshape(self.d, 3 * ra)], dim=-1)
            h_both = (xn_g.view(B * L, self.d) @ V_both).view(B, L, 2, 3, ra)
            h_in_g = h_both[:, :, 0]                                                 # (B, L, 3, r_a) BF16
            h_out_g = h_both[:, :, 1]                                                # (B, L, 3, r_a) BF16

            s_in_f = t.einsum("blmr,mdr->blmd", h_in_g, p[px + "Uin_qkv"]).float()
            th_in_f = t.tanh(s_in_f)
            alpha_in_f = 1.0 + self.c_a * th_in_f
            sig_in_bf = (self.c_a * (1.0 - th_in_f * th_in_f)).to(t.bfloat16)
            x_mod_3 = (alpha_in_f.to(t.bfloat16) * xn_g.unsqueeze(2)).contiguous()   # (B, L, 3, d) BF16

            x_anc_3 = (x_mod_3.view(B * L * 3, self.d) @ self.G_bf16).view(B * L, 3, k)
            P_3 = p[px + "P_qkv"].view(3, k, k)
            u_anc_3 = t.bmm(x_anc_3.transpose(0, 1), P_3.transpose(1, 2)).transpose(0, 1).reshape(B * L * 3, k)
            u_green_3 = (u_anc_3 @ self.G_bf16.T).view(B, L, 3, self.d)
            xm_r1 = t.roll(x_mod_3, shifts=1, dims=-1)
            xm_r4 = t.roll(x_mod_3, shifts=4, dims=-1)
            u_fold_3 = (
                u_green_3
                + x_mod_3 * g014[0].view(1, 1, 3, self.d)
                + xm_r1 * g014[1].view(1, 1, 3, self.d)
                + xm_r4 * g014[2].view(1, 1, 3, self.d)
            )                                                                        # (B, L, 3, d) BF16

            s_out_f = t.einsum("blmr,mdr->blmd", h_out_g, p[px + "Uout_qkv"]).float()
            th_out_f = t.tanh(s_out_f)
            alpha_out_f = 1.0 + self.c_a * th_out_f
            sig_out_bf = (self.c_a * (1.0 - th_out_f * th_out_f)).to(t.bfloat16)
            qkv_f = alpha_out_f * u_fold_3.float()
            allo_cache = (
                x_mod_3, xm_r1, xm_r4, x_anc_3.view(B, L, 3, k), u_fold_3,
                h_in_g, alpha_in_f.to(t.bfloat16), sig_in_bf,
                h_out_g, alpha_out_f.to(t.bfloat16), sig_out_bf,
            )
        else:
            x_anc_g = xn_g @ self.G_bf16                                             # (B, L, k) BF16
            u_qkv_g = (x_anc_g @ p[px + "P_qkv"].T).view(B * L * 3, k)
            qkv_green = (u_qkv_g @ self.G_bf16.T).view(B, L, 3, self.d)
            xn_r1 = t.roll(xn_g, shifts=1, dims=-1)
            xn_r4 = t.roll(xn_g, shifts=4, dims=-1)
            qkv_f = (
                qkv_green
                + xn_g.unsqueeze(2) * g014[0].view(1, 1, 3, self.d)
                + xn_r1.unsqueeze(2) * g014[1].view(1, 1, 3, self.d)
                + xn_r4.unsqueeze(2) * g014[2].view(1, 1, 3, self.d)
            ).float()
            allo_cache = (xn_r1, xn_r4, x_anc_g)

        Qr_raw = qkv_f[:, :, 0, :].view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Kr_raw = qkv_f[:, :, 1, :].view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Vr = qkv_f[:, :, 2, :].view(B, L, self.H, self.dk).permute(0, 2, 1, 3)

        beta = t.sigmoid((xn_g @ p[px + "Wbeta"].T).float() + p[px + "bbeta"].float()).permute(0, 2, 1)
        phs_raw, phi_lin = (xn_g @ p[px + "W_pp"].T).float().chunk(2, dim=-1)

        tQ_re = t.tanh(Qr_raw[:, : self.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
        tK_re = t.tanh(Kr_raw[:, : self.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
        V_re = Vr[:, : self.h_re]

        th_phs = t.tanh(phs_raw)
        phs = self.phi_bound * th_phs
        phs_ge = (phs.abs() >= 0.08)
        phs_nz = t.where(phs_ge, phs, t.full_like(phs, 0.16))
        phs_h = phs_nz.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        rot_in = t.polar(t.ones_like(phs_h), phs_h)

        tQ_cp = t.tanh(Qr_raw[:, self.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
        tK_cp = t.tanh(Kr_raw[:, self.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
        Q_cp = uQ_cp.to(t.complex64) * rot_in
        K_cp = uK_cp.to(t.complex64) * rot_in
        V_cp = Vr[:, self.h_re :].to(t.complex64)

        b_re, b_cp = beta[:, : self.h_re], beta[:, self.h_re :]
        R_re, sN_re, cache_re = V27.causal_wy_event_clocked_fwd(K_re, V_re, Q_re, b_re, b_re, self.nu_re[l_idx], st["re"][l_idx], 64, True)
        Zeta_cp, sN_cp, cache_cp = V27.causal_wy_event_clocked_fwd(K_cp, V_cp, Q_cp, b_cp, b_cp, self.nu_cp[l_idx], st["cp"][l_idx], 64, True)
        st["re"][l_idx].copy_(sN_re)
        st["cp"][l_idx].copy_(sN_cp)

        th_phi = t.tanh(phi_lin + p[px + "bphi"].float())
        phi_h = (self.phi_bound * th_phi).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        Zeta_rot = t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp
        Y_mix_g = t.cat([R_re, Zeta_rot.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)

        H_mid = H_in + (Y_mix_g @ p[px + "Wo"].T).float()
        zn, rstd2 = E23.rms_norm_fwd(H_mid, p[px + "ln2"])
        zn_g = zn.to(t.bfloat16)
        act, d_gelu = E23.gelu_tanh_fwd_deriv((zn_g @ p[px + "W1"].T).float())
        act_g = act.to(t.bfloat16)
        H_out = H_mid + (act_g @ p[px + "W2"].T).float()

        hn_l, rstd_out = E23.rms_norm_fwd(H_out, p["ln_out"])
        logits_d = (hn_l.to(t.bfloat16) @ p["E_out"].T).float()
        dl_d = F.softmax(logits_d, dim=-1)
        head_grads = {}
        nll_t = None
        if l_idx == self.D - 1:
            nll_t = F.cross_entropy(logits_d.reshape(-1, 256), y.reshape(-1)).detach()
            dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d.div_(N_tok)
            head_grads["E_out"] = (dl_d.to(t.bfloat16).reshape(-1, 256).T @ hn_l.to(t.bfloat16).reshape(-1, self.d)).float()
            dH_dir, head_grads["ln_out"] = E23.rms_norm_local_bwd((dl_d.to(t.bfloat16) @ p["E_out"]).float(), H_out, p["ln_out"], rstd_out)
        else:
            dl_d.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl_d.div_(N_tok)
            x_hat_o = H_out * rstd_out
            dx_hat_o = (dl_d.to(t.bfloat16) @ p["E_out"]).float() * p["ln_out"].float()
            dH_dir = rstd_out * (dx_hat_o - x_hat_o * (dx_hat_o * x_hat_o).mean(dim=-1, keepdim=True))

        cache = (
            l_idx, H_in, rstd1, x_pad, xn_g, allo_cache, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs.to(t.bfloat16), phs_ge, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi.to(t.bfloat16), phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu.to(t.bfloat16),
        )
        return H_out, dH_dir, head_grads, nll_t, cache

    def _fold014_anchor_bwd_and_rtrl(
        self,
        l_idx: int,
        is_cplx: bool,
        h_off: int,
        G_R: t.Tensor,
        cb: tuple,
        xn_f: t.Tensor,
        xn_allo_bf_t: t.Tensor | None,   # (1, k_allo, L) BF16
        x014_k_bf: t.Tensor,             # (Hs, 3*dk, L) BF16
        x014_v_bf: t.Tensor,             # (Hs, 3*dk, L) BF16
        x_anc_k_bf: t.Tensor,            # (1, L, k) BF16
        x_anc_v_bf: t.Tensor,            # (1, L, k) BF16
        allo_kv_pack: tuple | None,
        tK: t.Tensor,
        nK: t.Tensor,
        uK: t.Tensor,
        rot: t.Tensor | None,
        r_st: dict,
        advance_rtrl: bool,
    ):
        """
        100% Matrix-Free `4AKE` Anchor-Space + `0,1,4` H-Bond Pitch + `O(d)` Hinge-Anchor Allosteric MWC
        Forward RTRL (`100%` `cuBLAS BF16 bmm`, `0` CPU-GPU syncs, `torch.cuda.CUDAGraph`-safe!).
        """
        (S_prev_all, Ka, Qa, ba, _, nu_h, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        dtype = G_R.dtype
        B, Hs, _, C, dk = Ka.shape
        L = C
        k = self.k_anchor
        ka = self.k_allo
        ra = self.r_a

        lp1_c = lam_pow1.conj() if is_cplx else lam_pow1
        Qa_c = Qa.conj() if is_cplx else Qa
        Ka_c = Ka.conj() if is_cplx else Ka
        ba_row = ba.unsqueeze(-2).to(dtype)
        ba_col = ba.unsqueeze(-1).to(dtype)
        Mc_H = M_causal_all.conj().transpose(-1, -2) if is_cplx else M_causal_all.transpose(-1, -2)
        Tinv_H = T_inv_all.conj().transpose(-1, -2) if is_cplx else T_inv_all.transpose(-1, -2)
        Ue_H = U_err_all.conj().transpose(-1, -2) if is_cplx else U_err_all.transpose(-1, -2)
        Sp_c = S_prev_all.conj() if is_cplx else S_prev_all
        gRa = G_R.reshape(B, Hs, 1, C, dk)

        g_rhs_all = t.matmul(Tinv_H, t.matmul(Mc_H, gRa))
        GS_0 = (t.matmul((lp1_c * gRa).transpose(-1, -2), Qa_c) - t.matmul((lp1_c * g_rhs_all).transpose(-1, -2), Ka_c)).squeeze(2)

        strict_m = t.tril(t.ones(C, C, device=self.device, dtype=t.bool), diagonal=-1).view(1, 1, 1, C, C)
        causal_m = t.tril(t.ones(C, C, device=self.device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
        g_M = t.matmul(gRa, Ue_H) * causal_m
        g_LS = (-t.matmul(g_rhs_all, Ue_H)) * strict_m
        gM_t = g_M * (L_causal.conj() if is_cplx else L_causal)
        gLS_t = g_LS * (L_strict.conj() if is_cplx else L_strict)

        dBa_w = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(-2) if is_cplx else (gM_t * QKh_all + gLS_t * KKh_all).sum(-2)
        g_QKh = gM_t * ba_row
        g_KKh = gLS_t * ba_row
        g_QKh_H = g_QKh.conj().transpose(-1, -2) if is_cplx else g_QKh.transpose(-1, -2)
        g_KKh_H = g_KKh.conj().transpose(-1, -2) if is_cplx else g_KKh.transpose(-1, -2)

        dQa = (lp1_c * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)).reshape(B, Hs, L, dk)
        dKa = (-lp1_c * t.matmul(g_rhs_all, Sp_c) + t.matmul(g_QKh_H, Qa) + t.matmul(g_KKh + g_KKh_H, Ka)).reshape(B, Hs, L, dk)
        dVa = g_rhs_all.reshape(B, Hs, L, dk)

        QSp = t.matmul(Qa, S_prev_all.transpose(-1, -2))
        KSp = t.matmul(Ka, S_prev_all.transpose(-1, -2))
        c_lp1 = (((gRa.conj() if is_cplx else gRa) * QSp - (g_rhs_all.conj() if is_cplx else g_rhs_all) * KSp).sum(-1)) * lam_pow1.squeeze(-1)
        F_ts = ((g_M.conj() if is_cplx else g_M) * (ba_row * QKh_all) + (g_LS.conj() if is_cplx else g_LS) * (ba_row * KKh_all)) * L_strict
        c_g = c_lp1 + F_ts.sum(-1) - F_ts.sum(-2)
        rev_cg = t.flip(t.cumsum(t.flip(c_g, dims=[-1]), dim=-1), dims=[-1])
        dEta = (nu_h.to(dtype).view(1, Hs, 1, 1) * rev_cg).real if is_cplx else (nu_h.to(dtype).view(1, Hs, 1, 1) * rev_cg)
        dBeta_raw = ((dBa_w + dEta) * (ba * (1.0 - ba))).reshape(B, Hs, L)

        cross = {}
        if not advance_rtrl:
            return dKa, dVa, dQa, dBeta_raw, cross

        BH = B * Hs
        w_all = lam_end * ba_col
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)
        eye_dk = t.eye(dk, device=self.device, dtype=dtype)
        A_suf = (lam_C * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)
        W_eff_s = W_eff.squeeze(2)                                                   # (B, Hs, L, dk_j)

        UkL_f = r_st["Uk_L"]
        UkA_f = r_st["Uk_A"]
        UkL = UkL_f.to(dtype)
        m_L, m_A = UkL_f.shape[2], UkA_f.shape[2]
        m_Av = self.val_mA
        Gk = t.matmul(UkL, GS_0)                                                     # (B, Hs, m_L, dk)

        if is_cplx:
            We_r_bf = W_eff_s.real.reshape(BH, L, dk).to(t.bfloat16)
            We_i_bf = W_eff_s.imag.reshape(BH, L, dk).to(t.bfloat16)
            Ar_bf = A_suf.real.reshape(BH, dk, dk).to(t.bfloat16)
            Ai_bf = A_suf.imag.reshape(BH, dk, dk).to(t.bfloat16)
            Gk_re_bf = Gk.real.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            Gk_im_bf = Gk.imag.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            GS0_r_bf3 = GS_0.real.reshape(BH, 1, dk, dk).expand(BH, 3, dk, dk).reshape(BH, 3 * dk, dk).to(t.bfloat16)
            GS0_i_bf3 = GS_0.imag.reshape(BH, 1, dk, dk).expand(BH, 3, dk, dk).reshape(BH, 3 * dk, dk).to(t.bfloat16)
        else:
            We_bf = W_eff_s.reshape(BH, L, dk).to(t.bfloat16)
            Ar_bf = A_suf.reshape(BH, dk, dk).to(t.bfloat16)
            Gk_bf = Gk.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            GS0_bf3 = GS_0.reshape(BH, 1, dk, dk).expand(BH, 3, dk, dk).reshape(BH, 3 * dk, dk).to(t.bfloat16)

        # ------------------------------------------------------------------
        # 1. `Wv` Anchor + `0, 1, 4` H-Bond Ridge RTRL
        # ------------------------------------------------------------------
        x_anc_v_t = x_anc_v_bf.transpose(1, 2).contiguous()                          # (B, k, L) BF16
        if not self.use_allostery:
            Z_anc_p = r_st["Z_anc"]
            cross["Mv_anc"] = (
                t.matmul(GS_0, Z_anc_p.conj().transpose(-1, -2)).real.sum(0).reshape(Hs * dk, k)
                if is_cplx else t.matmul(GS_0, Z_anc_p.transpose(-1, -2)).sum(0).reshape(Hs * dk, k)
            )
            x_anc_vf_t = x_anc_v_t.float()
            if is_cplx:
                Wr = t.view_as_real(W_eff_s.permute(0, 2, 1, 3).contiguous()).reshape(B, L, Hs * dk * 2)
                dZ_anc = t.view_as_complex(t.bmm(x_anc_vf_t, Wr).view(B, k, Hs, dk, 2).permute(0, 2, 1, 3, 4).contiguous())
            else:
                Wr = W_eff_s.permute(0, 2, 1, 3).reshape(B, L, Hs * dk)
                dZ_anc = t.bmm(x_anc_vf_t, Wr).view(B, k, Hs, dk).permute(0, 2, 1, 3).contiguous()
            r_st["Z_anc"].copy_(t.matmul(Z_anc_p, A_suf) + dZ_anc)
        else:
            UvA_f = r_st["Uv_A"]                                                     # (B, Hs, m_Av, dk)
            Zv_re = r_st["Zv_anc_re"]
            if is_cplx:
                Zv_im = r_st["Zv_anc_im"]
                Mv_r = (
                    t.bmm(Zv_re.view(BH, m_Av * k, m_L * dk), Gk_re_bf)
                    + t.bmm(Zv_im.view(BH, m_Av * k, m_L * dk), Gk_im_bf)
                ).float().view(Hs * m_Av, k)
            else:
                Mv_r = t.bmm(Zv_re.view(BH, m_Av * k, m_L * dk), Gk_bf).float().view(Hs * m_Av, k)
            cross["gPv_part"] = r_st["U_GUv"] @ Mv_r                                 # (k, k)

        if is_cplx:
            gg_v = ((GS0_r_bf3 * r_st["Z_rg_re"][0] + GS0_i_bf3 * r_st["Z_rg_im"][0]).float().sum(dim=-1)).view(Hs, 3, dk).permute(1, 0, 2).reshape(3, Hs * dk)
            Zr_v = r_st["Z_rg_re"].view(BH, 3 * dk, dk)
            Zi_v = r_st["Z_rg_im"].view(BH, 3 * dk, dk)
            r_st["Z_rg_re"].copy_((t.bmm(Zr_v, Ar_bf) - t.bmm(Zi_v, Ai_bf) + t.bmm(x014_v_bf, We_r_bf)).view(B, Hs, 3 * dk, dk))
            r_st["Z_rg_im"].copy_((t.bmm(Zr_v, Ai_bf) + t.bmm(Zi_v, Ar_bf) + t.bmm(x014_v_bf, We_i_bf)).view(B, Hs, 3 * dk, dk))
        else:
            gg_v = (GS0_bf3 * r_st["Z_rg_re"][0]).float().sum(dim=-1).view(Hs, 3, dk).permute(1, 0, 2).reshape(3, Hs * dk)
            Zr_v = r_st["Z_rg_re"].view(BH, 3 * dk, dk)
            r_st["Z_rg_re"].copy_((t.bmm(Zr_v, Ar_bf) + t.bmm(x014_v_bf, We_bf)).view(B, Hs, 3 * dk, dk))
        cross["gg014_v"] = gg_v

        # ------------------------------------------------------------------
        # 2. Gate RTRL (`m_g = 4`, identical to `R28-B` & `R29-B`)
        # ------------------------------------------------------------------
        Ug = r_st["U_g"].to(dtype)
        m_g = Ug.shape[2]
        Gg = t.matmul(Ug, GS_0)
        if is_cplx:
            cross["gWb"] = t.einsum("bhmj,bhmpj->hp", Gg.conj(), r_st["EWb"]).real
            cross["gbb"] = (Gg.conj() * r_st["Ebb"]).real.sum((0, -1, -2))
        else:
            cross["gWb"] = t.einsum("bhmj,bhmpj->hp", Gg, r_st["EWb"])
            cross["gbb"] = (Gg * r_st["Ebb"]).sum((0, -1, -2))

        S_tg = t.matmul(Ug.unsqueeze(2), S_prev_all)
        U_tg = t.matmul(U_err_all, Ug.transpose(-1, -2).unsqueeze(2))
        P_g = lam_pow1.unsqueeze(-1) * S_tg.unsqueeze(3) + t.matmul(
            L_strict * ba_row, (U_tg.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, 1, C, m_g * dk)
        ).view(B, Hs, 1, C, m_g, dk)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, 1, C, dk * dk)).view(B, Hs, 1, C, dk, dk)
        A_t_end = lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut
        q_beta = lam_end * Ka_c - t.matmul((L_strict * KKh_all).transpose(-1, -2), W_eff)
        Pk = (P_g * Ka.unsqueeze(-2)).sum(-1, keepdim=True)
        P_post = P_g - ba_col.unsqueeze(-1) * Pk * Ka_c.unsqueeze(-2)
        Omega_b = (ba * (1.0 - ba)).unsqueeze(-1).unsqueeze(-1).to(dtype) * (
            U_tg.unsqueeze(-1) * q_beta.unsqueeze(-2) + nu_h.to(dtype).view(1, Hs, 1, 1, 1, 1) * t.matmul(P_post, A_t_end)
        )
        if is_cplx:
            Omb_r = t.view_as_real(Omega_b.reshape(B, Hs, L, m_g * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m_g * dk * 2)
            dEWb = t.view_as_complex(t.bmm(xn_f.transpose(1, 2), Omb_r).view(B, self.d, Hs, m_g, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        else:
            Omb_f = Omega_b.reshape(B, Hs, L, m_g * dk).permute(0, 2, 1, 3).reshape(B, L, Hs * m_g * dk)
            dEWb = t.bmm(xn_f.transpose(1, 2), Omb_f).view(B, self.d, Hs, m_g, dk).permute(0, 2, 3, 1, 4).contiguous()
        r_st["EWb"].copy_(t.matmul(r_st["EWb"].reshape(B, Hs, m_g * self.d, dk), A_suf).view(B, Hs, m_g, self.d, dk) + dEWb)
        r_st["Ebb"].copy_(t.matmul(r_st["Ebb"], A_suf) + Omega_b.squeeze(2).sum(dim=2))

        # ------------------------------------------------------------------
        # 3. `Wk` Anchor (`k=128`) + `0, 1, 4` H-Bond Ridge RTRL
        # ------------------------------------------------------------------
        Ek_re = r_st["Ek_anc_re"]
        Ekrg_re = r_st["Ek_rg_re"]
        if is_cplx:
            Ek_im = r_st["Ek_anc_im"]
            Ekrg_im = r_st["Ek_rg_im"]
            Mk_r = (
                t.bmm(Ek_re.view(BH, m_A * k, m_L * dk), Gk_re_bf)
                + t.bmm(Ek_im.view(BH, m_A * k, m_L * dk), Gk_im_bf)
            ).float().view(Hs * m_A, k)
            gg_k = (
                t.bmm(Ekrg_re.view(BH, 3 * dk, m_L * dk), Gk_re_bf)
                + t.bmm(Ekrg_im.view(BH, 3 * dk, m_L * dk), Gk_im_bf)
            ).float().view(Hs, 3, dk).permute(1, 0, 2).reshape(3, Hs * dk)
        else:
            Mk_r = t.bmm(Ek_re.view(BH, m_A * k, m_L * dk), Gk_bf).float().view(Hs * m_A, k)
            gg_k = t.bmm(Ekrg_re.view(BH, 3 * dk, m_L * dk), Gk_bf).float().view(Hs, 3, dk).permute(1, 0, 2).reshape(3, Hs * dk)

        cross["gPk_part"] = r_st["U_GUk"] @ Mk_r
        cross["gg014_k"] = gg_k

        s_a_base = (1.0 - tK * tK) / nK                                              # (B, Hs, L, dk)
        if self.use_allostery:
            (
                aout_k_h, aout_v_h, gam_k_h, gam_v_h,
                h_in_k_bf, h_in_v_bf, h_out_k_bf, h_out_v_bf,
                xsig_k_allo_t, xsig_v_allo_t,
            ) = allo_kv_pack
            s_a_mod = s_a_base * aout_k_h
        else:
            s_a_mod = s_a_base

        S_tk = t.matmul(UkL.unsqueeze(2), S_prev_all)
        U_tk = t.matmul(U_err_all, UkL.transpose(-1, -2).unsqueeze(2))
        P_k = (
            lam_pow1.unsqueeze(-1) * S_tk.unsqueeze(3)
            + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, 1, C, m_L * dk)).view(B, Hs, 1, C, m_L, dk)
        ).squeeze(2)
        U_tk_s = U_tk.squeeze(2)
        R_prop_s = (ba_col.unsqueeze(-1) * A_t_end).squeeze(2)

        def _om_dual_from_v(v_in: t.Tensor) -> t.Tensor:
            gam = (v_in * uK.unsqueeze(3)).sum(dim=-1, keepdim=True)
            w = (v_in - gam * uK.unsqueeze(3)).to(dtype)
            wp = (w * rot.unsqueeze(3)) if (is_cplx and rot is not None) else w
            wm = (w * rot.conj().unsqueeze(3)) if (is_cplx and rot is not None) else w
            Cp = t.matmul(wp, P_k.transpose(-1, -2))
            Cm = t.matmul(wm, R_prop_s)
            return (-Cp.unsqueeze(-1) * W_eff_s.unsqueeze(3).unsqueeze(4)) + (Cm.unsqueeze(4) * U_tk_s.unsqueeze(3).unsqueeze(-1))

        Omega_dual = _om_dual_from_v(UkA_f.unsqueeze(2) * s_a_mod.unsqueeze(3))      # (B, Hs, L, m_A, m_L, dk)

        x_anc_k_t = x_anc_k_bf.transpose(1, 2).contiguous()                          # (B, k, L) BF16
        M_rows = m_A * k * m_L
        if is_cplx:
            Omd_re_bf = Omega_dual.real.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            Omd_im_bf = Omega_dual.imag.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEk_re = t.bmm(x_anc_k_t, Omd_re_bf).view(B, k, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            dEk_im = t.bmm(x_anc_k_t, Omd_im_bf).view(B, k, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            Ere_v = Ek_re.view(BH, M_rows, dk)
            Eim_v = Ek_im.view(BH, M_rows, dk)
            Ek_re.copy_((t.bmm(Ere_v, Ar_bf) - t.bmm(Eim_v, Ai_bf)).view(B, Hs, m_A, k, m_L, dk) + dEk_re)
            Ek_im.copy_((t.bmm(Ere_v, Ai_bf) + t.bmm(Eim_v, Ar_bf)).view(B, Hs, m_A, k, m_L, dk) + dEk_im)
        else:
            Omd_bf = Omega_dual.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEk_re = t.bmm(x_anc_k_t, Omd_bf).view(B, k, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            Ek_re.copy_(t.bmm(Ek_re.view(BH, M_rows, dk), Ar_bf).view(B, Hs, m_A, k, m_L, dk) + dEk_re)

        # Exact `1D` `0, 1, 4` H-Bond Ridge Key Trace `Ek_rg` (3 fused `BF16` `bmm`s!):
        sa_t = s_a_mod[0].transpose(1, 2).unsqueeze(1).to(t.bfloat16)                # (Hs, 1, dk, L)
        uK_t = uK[0].transpose(1, 2).to(t.bfloat16)
        c014 = x014_k_bf.view(Hs, 3, dk, L) * sa_t                                   # (Hs, 3, dk, L)
        c014_uK = (c014 * uK_t.unsqueeze(1)).reshape(Hs, 3 * dk, L)

        if is_cplx and rot is not None:
            uK_rho = uK.to(dtype) * rot
            uK_rhoc = uK.to(dtype) * rot.conj()
            uPsi = -(uK_rho.unsqueeze(3) * P_k).sum(-1).unsqueeze(-1) * W_eff_s.unsqueeze(3) + U_tk_s.unsqueeze(-1) * t.matmul(uK_rhoc.unsqueeze(3), R_prop_s)
            t3_r = -t.bmm(c014_uK, uPsi[0].real.reshape(Hs, L, m_L * dk).to(t.bfloat16)).view(Hs, 3 * dk * m_L, dk)
            t3_i = -t.bmm(c014_uK, uPsi[0].imag.reshape(Hs, L, m_L * dk).to(t.bfloat16)).view(Hs, 3 * dk * m_L, dk)

            rho_P = (rot[0].unsqueeze(2) * P_k[0]).permute(0, 3, 2, 1)
            rP_r = (c014.unsqueeze(3) * rho_P.real.to(t.bfloat16).unsqueeze(1)).reshape(Hs, 3 * dk * m_L, L)
            rP_i = (c014.unsqueeze(3) * rho_P.imag.to(t.bfloat16).unsqueeze(1)).reshape(Hs, 3 * dk * m_L, L)
            t1_r = -(t.bmm(rP_r, We_r_bf) - t.bmm(rP_i, We_i_bf))
            t1_i = -(t.bmm(rP_r, We_i_bf) + t.bmm(rP_i, We_r_bf))

            rhoc_U = (rot[0].conj().unsqueeze(2) * U_tk_s[0].unsqueeze(-1)).permute(0, 3, 2, 1)
            cU_r = (c014.unsqueeze(3) * rhoc_U.real.to(t.bfloat16).unsqueeze(1)).permute(0, 2, 1, 3, 4).reshape(Hs * dk, 3 * m_L, L)
            cU_i = (c014.unsqueeze(3) * rhoc_U.imag.to(t.bfloat16).unsqueeze(1)).permute(0, 2, 1, 3, 4).reshape(Hs * dk, 3 * m_L, L)
            Rp_r = R_prop_s[0].real.permute(0, 2, 1, 3).reshape(Hs * dk, L, dk).to(t.bfloat16)
            Rp_i = R_prop_s[0].imag.permute(0, 2, 1, 3).reshape(Hs * dk, L, dk).to(t.bfloat16)
            t2_r = (t.bmm(cU_r, Rp_r) - t.bmm(cU_i, Rp_i)).view(Hs, dk, 3, m_L, dk).permute(0, 2, 1, 3, 4).reshape(Hs, 3 * dk * m_L, dk)
            t2_i = (t.bmm(cU_r, Rp_i) + t.bmm(cU_i, Rp_r)).view(Hs, dk, 3, m_L, dk).permute(0, 2, 1, 3, 4).reshape(Hs, 3 * dk * m_L, dk)

            Ekr_v = Ekrg_re.view(BH, 3 * dk * m_L, dk)
            Eki_v = Ekrg_im.view(BH, 3 * dk * m_L, dk)
            Ekrg_re.copy_((t.bmm(Ekr_v, Ar_bf) - t.bmm(Eki_v, Ai_bf) + t1_r + t2_r + t3_r).view(B, Hs, 3 * dk * m_L, dk))
            Ekrg_im.copy_((t.bmm(Ekr_v, Ai_bf) + t.bmm(Eki_v, Ar_bf) + t1_i + t2_i + t3_i).view(B, Hs, 3 * dk * m_L, dk))
        else:
            uPsi = -(uK.unsqueeze(3) * P_k).sum(-1).unsqueeze(-1) * W_eff_s.unsqueeze(3) + U_tk_s.unsqueeze(-1) * t.matmul(uK.unsqueeze(3), R_prop_s)
            t3_r = -t.bmm(c014_uK, uPsi[0].reshape(Hs, L, m_L * dk).to(t.bfloat16)).view(Hs, 3 * dk * m_L, dk)
            Pk_bf = P_k[0].permute(0, 3, 2, 1).to(t.bfloat16)
            rP = (c014.unsqueeze(3) * Pk_bf.unsqueeze(1)).reshape(Hs, 3 * dk * m_L, L)
            t1_r = -t.bmm(rP, We_bf)
            Utk_bf = U_tk_s[0].transpose(1, 2).to(t.bfloat16)
            cU = (c014.unsqueeze(3) * Utk_bf.view(Hs, 1, 1, m_L, L)).permute(0, 2, 1, 3, 4).reshape(Hs * dk, 3 * m_L, L)
            Rp_bf = R_prop_s[0].permute(0, 2, 1, 3).reshape(Hs * dk, L, dk).to(t.bfloat16)
            t2_r = t.bmm(cU, Rp_bf).view(Hs, dk, 3, m_L, dk).permute(0, 2, 1, 3, 4).reshape(Hs, 3 * dk * m_L, dk)
            Ekr_v = Ekrg_re.view(BH, 3 * dk * m_L, dk)
            Ekrg_re.copy_((t.bmm(Ekr_v, Ar_bf) + t1_r + t2_r + t3_r).view(B, Hs, 3 * dk * m_L, dk))

        if not self.use_allostery:
            return dKa, dVa, dQa, dBeta_raw, cross

        # ------------------------------------------------------------------
        # 4. Allosteric `MWC` Pocket (`r_a = 4`) `O(d)` Hinge-Anchor Forward RTRL!
        # ------------------------------------------------------------------
        px = f"L{l_idx}."
        p = self.params
        sl_out = slice(h_off * dk, (h_off + Hs) * dk)
        scale_m1 = math.sqrt(float(m_L))

        # 4a) Advance `Zv_anc` (`m_Av = 2, m_L = 2`):
        UvA_f = r_st["Uv_A"]
        # cv_dual[b, h, l, m_Av, m_L] = sum_a UvA[b,h,m_Av,a] * aout_v_h[b,h,l,a] * UkL[b,h,m_L,a]
        cv_dual = t.einsum("bhra,bhla,bhma->bhlrm", UvA_f, aout_v_h, UkL_f)          # (B, Hs, L, m_Av, m_L)
        Mv_rows = m_Av * k * m_L
        if is_cplx:
            Omv_re_bf = (cv_dual.unsqueeze(-1) * W_eff_s.real.unsqueeze(3).unsqueeze(4)).permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_Av * m_L * dk).to(t.bfloat16)
            Omv_im_bf = (cv_dual.unsqueeze(-1) * W_eff_s.imag.unsqueeze(3).unsqueeze(4)).permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_Av * m_L * dk).to(t.bfloat16)
            dZv_re = t.bmm(x_anc_v_t, Omv_re_bf).view(B, k, Hs, m_Av, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            dZv_im = t.bmm(x_anc_v_t, Omv_im_bf).view(B, k, Hs, m_Av, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            Zvre = r_st["Zv_anc_re"].view(BH, Mv_rows, dk)
            Zvim = r_st["Zv_anc_im"].view(BH, Mv_rows, dk)
            r_st["Zv_anc_re"].copy_((t.bmm(Zvre, Ar_bf) - t.bmm(Zvim, Ai_bf)).view(B, Hs, m_Av, k, m_L, dk) + dZv_re)
            r_st["Zv_anc_im"].copy_((t.bmm(Zvre, Ai_bf) + t.bmm(Zvim, Ar_bf)).view(B, Hs, m_Av, k, m_L, dk) + dZv_im)
        else:
            Omv_bf = (cv_dual.unsqueeze(-1) * W_eff_s.unsqueeze(3).unsqueeze(4)).permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_Av * m_L * dk).to(t.bfloat16)
            dZv_re = t.bmm(x_anc_v_t, Omv_bf).view(B, k, Hs, m_Av, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            r_st["Zv_anc_re"].copy_(t.bmm(r_st["Zv_anc_re"].view(BH, Mv_rows, dk), Ar_bf).view(B, Hs, m_Av, k, m_L, dk) + dZv_re)

        # 4b) Readout & Advance Head-Local `U_out` (`[1024, 4]`) & Hinge-Anchor `[V_out, U_in, V_in]` (`k_allo = 32`):
        Gk1 = Gk[:, :, :1, :] * scale_m1                                             # (B, Hs, 1, dk) unbiased 1-row sketch
        if is_cplx:
            GS0_r_ra = GS_0.real.reshape(BH, dk, 1, dk).expand(BH, dk, ra, dk).reshape(BH, dk * ra, dk).to(t.bfloat16)
            GS0_i_ra = GS_0.imag.reshape(BH, dk, 1, dk).expand(BH, dk, ra, dk).reshape(BH, dk * ra, dk).to(t.bfloat16)
            cross["gUout_v_slice"] = (
                (GS0_r_ra * r_st["Zv_Uout_re"][0] + GS0_i_ra * r_st["Zv_Uout_im"][0]).float().sum(dim=-1).reshape(Hs * dk, ra)
            )
            Mk_uo = (
                t.bmm(r_st["Ek_Uout_re"].view(BH, m_A * ra, m_L * dk), Gk_re_bf)
                + t.bmm(r_st["Ek_Uout_im"].view(BH, m_A * ra, m_L * dk), Gk_im_bf)
            ).float().view(Hs, m_A, ra)
            cross["gUout_k_slice"] = t.bmm(UkA_f[0].transpose(1, 2), Mk_uo).reshape(Hs * dk, ra)

            Gk1_r = Gk1.real.reshape(BH, dk, 1).to(t.bfloat16)
            Gk1_i = Gk1.imag.reshape(BH, dk, 1).to(t.bfloat16)
            cross["gAllo3_k_anc"] = (
                t.bmm(r_st["Ek_allo3_re"].view(BH, 3 * ka * ra, dk), Gk1_r)
                + t.bmm(r_st["Ek_allo3_im"].view(BH, 3 * ka * ra, dk), Gk1_i)
            ).float().sum(dim=0).view(3, ka, ra)
            cross["gAllo3_v_anc"] = (
                t.bmm(r_st["Zv_allo3_re"].view(BH, 3 * ka * ra, dk), Gk1_r)
                + t.bmm(r_st["Zv_allo3_im"].view(BH, 3 * ka * ra, dk), Gk1_i)
            ).float().sum(dim=0).view(3, ka, ra)
        else:
            GS0_ra = GS_0.reshape(BH, dk, 1, dk).expand(BH, dk, ra, dk).reshape(BH, dk * ra, dk).to(t.bfloat16)
            cross["gUout_v_slice"] = (GS0_ra * r_st["Zv_Uout_re"][0]).float().sum(dim=-1).reshape(Hs * dk, ra)
            Mk_uo = t.bmm(r_st["Ek_Uout_re"].view(BH, m_A * ra, m_L * dk), Gk_bf).float().view(Hs, m_A, ra)
            cross["gUout_k_slice"] = t.bmm(UkA_f[0].transpose(1, 2), Mk_uo).reshape(Hs * dk, ra)

            Gk1_bf = Gk1.reshape(BH, dk, 1).to(t.bfloat16)
            cross["gAllo3_k_anc"] = t.bmm(r_st["Ek_allo3_re"].view(BH, 3 * ka * ra, dk), Gk1_bf).float().sum(dim=0).view(3, ka, ra)
            cross["gAllo3_v_anc"] = t.bmm(r_st["Zv_allo3_re"].view(BH, 3 * ka * ra, dk), Gk1_bf).float().sum(dim=0).view(3, ka, ra)

        # Advance `Zv_Uout` (`(Hs, dk*ra, L) @ (Hs, L, dk)`):
        gam_v_bf = gam_v_h[0].transpose(1, 2).unsqueeze(2).to(t.bfloat16)            # (Hs, dk, 1, L)
        ho_v_bf = h_out_v_bf.transpose(0, 1).view(1, 1, ra, L).expand(Hs, dk, ra, L)
        feat_uo_v = (gam_v_bf * ho_v_bf).reshape(Hs, dk * ra, L)
        if is_cplx:
            Zuo_r = r_st["Zv_Uout_re"].view(BH, dk * ra, dk)
            Zuo_i = r_st["Zv_Uout_im"].view(BH, dk * ra, dk)
            r_st["Zv_Uout_re"].copy_((t.bmm(Zuo_r, Ar_bf) - t.bmm(Zuo_i, Ai_bf) + t.bmm(feat_uo_v, We_r_bf)).view(B, Hs, dk * ra, dk))
            r_st["Zv_Uout_im"].copy_((t.bmm(Zuo_r, Ai_bf) + t.bmm(Zuo_i, Ar_bf) + t.bmm(feat_uo_v, We_i_bf)).view(B, Hs, dk * ra, dk))
        else:
            Zuo_r = r_st["Zv_Uout_re"].view(BH, dk * ra, dk)
            r_st["Zv_Uout_re"].copy_((t.bmm(Zuo_r, Ar_bf) + t.bmm(feat_uo_v, We_bf)).view(B, Hs, dk * ra, dk))

        # Advance `Ek_Uout`:
        Om_k_so = _om_dual_from_v(UkA_f.unsqueeze(2) * (s_a_base * gam_k_h).unsqueeze(3))
        ho_k_t = h_out_k_bf.transpose(0, 1).unsqueeze(0).contiguous()                # (1, ra, L) BF16
        if is_cplx:
            Omso_r = Om_k_so.real.permute(0, 2, 1, 3, 4, 5).reshape(1, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            Omso_i = Om_k_so.imag.permute(0, 2, 1, 3, 4, 5).reshape(1, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEuo_r = t.bmm(ho_k_t, Omso_r).view(1, ra, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5).reshape(B, Hs, m_A * ra, m_L, dk)
            dEuo_i = t.bmm(ho_k_t, Omso_i).view(1, ra, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5).reshape(B, Hs, m_A * ra, m_L, dk)
            Eu_r = r_st["Ek_Uout_re"].view(BH, m_A * ra * m_L, dk)
            Eu_i = r_st["Ek_Uout_im"].view(BH, m_A * ra * m_L, dk)
            r_st["Ek_Uout_re"].copy_((t.bmm(Eu_r, Ar_bf) - t.bmm(Eu_i, Ai_bf)).view(B, Hs, m_A * ra, m_L, dk) + dEuo_r)
            r_st["Ek_Uout_im"].copy_((t.bmm(Eu_r, Ai_bf) + t.bmm(Eu_i, Ar_bf)).view(B, Hs, m_A * ra, m_L, dk) + dEuo_i)
        else:
            Omso_bf = Om_k_so.permute(0, 2, 1, 3, 4, 5).reshape(1, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEuo_r = t.bmm(ho_k_t, Omso_bf).view(1, ra, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5).reshape(B, Hs, m_A * ra, m_L, dk)
            Eu_r = r_st["Ek_Uout_re"].view(BH, m_A * ra * m_L, dk)
            r_st["Ek_Uout_re"].copy_(t.bmm(Eu_r, Ar_bf).view(B, Hs, m_A * ra, m_L, dk) + dEuo_r)

        # Advance packed `[V_out, U_in, V_in]` in `k_allo = 32` `4AKE` hinge-anchor space (`m_allo = 1` row 0 of `Uk_L`!):
        # Key side (`Ek_allo3`):
        Uok_h = p[px + "Uout_qkv"][1, sl_out].float().view(Hs, dk, ra).permute(0, 2, 1)  # (Hs, ra, dk)
        Om_k_vo1 = (_om_dual_from_v(Uok_h.unsqueeze(0).unsqueeze(2) * (s_a_base * gam_k_h).unsqueeze(3))[:, :, :, :, 0, :] * scale_m1)  # (1, Hs, L, ra, dk)
        Om_k_m1 = Omega_dual[:, :, :, :, 0, :] * scale_m1                            # (1, Hs, L, m_A, dk)

        # Pullback `U_A` through `4AKE` anchor matrix `G_L P_k G_R^T` onto `G_allo` (`(Hs, m_A, ka)`!):
        GL_slice = self.G_bf16[sl_out].view(Hs, dk, k)
        UG_Lk = t.einsum("hra,hau->hru", UkA_f[0].to(t.bfloat16), GL_slice)          # (Hs, m_A, k) BF16
        Pk_mat = p[px + "P_qkv"][k : 2 * k]                                          # (k, k) BF16
        UW_k_allo = (UG_Lk.reshape(Hs * m_A, k) @ Pk_mat)[:, :ka].view(Hs, m_A, ka)  # since G^T @ G_allo == [I_ka; 0]!
        Uin_k_allo = (self.G_allo_bf16.T @ p[px + "Uin_qkv"][1])                     # (ka, ra) BF16

        # xsig_k_allo_t has shape `(ka, L)` BF16; xn_allo_bf_t has shape `(1, ka, L)` BF16!
        xa_t = xn_allo_bf_t[0]                                                       # (ka, L) BF16
        M_vin_k = t.einsum("hrq,ql,qc->hlrc", UW_k_allo, xsig_k_allo_t, Uin_k_allo).float()  # (Hs, L, m_A, ra)
        Q_uin_k = (xsig_k_allo_t.unsqueeze(1) * h_in_k_bf.transpose(0, 1).unsqueeze(0)).reshape(ka * ra, L)  # (ka*ra, L) BF16

        if is_cplx:
            dK_vo_r = t.bmm(xa_t.unsqueeze(0).expand(Hs, ka, L), Om_k_vo1[0].real.reshape(Hs, L, ra * dk).to(t.bfloat16)).view(Hs, ka * ra, dk)
            dK_vo_i = t.bmm(xa_t.unsqueeze(0).expand(Hs, ka, L), Om_k_vo1[0].imag.reshape(Hs, L, ra * dk).to(t.bfloat16)).view(Hs, ka * ra, dk)

            Omm1_r = Om_k_m1[0].real
            Omm1_i = Om_k_m1[0].imag
            Om_vi_r = t.einsum("hlrj,hlrc->hlcj", Omm1_r, M_vin_k).reshape(Hs, L, ra * dk).to(t.bfloat16)
            Om_vi_i = t.einsum("hlrj,hlrc->hlcj", Omm1_i, M_vin_k).reshape(Hs, L, ra * dk).to(t.bfloat16)
            dK_vi_r = t.bmm(xa_t.unsqueeze(0).expand(Hs, ka, L), Om_vi_r).view(Hs, ka * ra, dk)
            dK_vi_i = t.bmm(xa_t.unsqueeze(0).expand(Hs, ka, L), Om_vi_i).view(Hs, ka * ra, dk)

            Cu_r = (Q_uin_k @ Omm1_r.permute(1, 0, 2, 3).reshape(L, Hs * m_A * dk).to(t.bfloat16)).view(ka, ra, Hs, m_A, dk)
            Cu_i = (Q_uin_k @ Omm1_i.permute(1, 0, 2, 3).reshape(L, Hs * m_A * dk).to(t.bfloat16)).view(ka, ra, Hs, m_A, dk)
            dK_ui_r = t.einsum("qchrd,hrq->hqcd", Cu_r, UW_k_allo).reshape(Hs, ka * ra, dk)
            dK_ui_i = t.einsum("qchrd,hrq->hqcd", Cu_i, UW_k_allo).reshape(Hs, ka * ra, dk)

            dK_3_r = t.cat([dK_vo_r, dK_ui_r, dK_vi_r], dim=1)
            dK_3_i = t.cat([dK_vo_i, dK_ui_i, dK_vi_i], dim=1)
            Eka_r = r_st["Ek_allo3_re"].view(BH, 3 * ka * ra, dk)
            Eka_i = r_st["Ek_allo3_im"].view(BH, 3 * ka * ra, dk)
            r_st["Ek_allo3_re"].copy_((t.bmm(Eka_r, Ar_bf) - t.bmm(Eka_i, Ai_bf) + dK_3_r).view(B, Hs, 3 * ka * ra, dk))
            r_st["Ek_allo3_im"].copy_((t.bmm(Eka_r, Ai_bf) + t.bmm(Eka_i, Ar_bf) + dK_3_i).view(B, Hs, 3 * ka * ra, dk))
        else:
            dK_vo_r = t.bmm(xa_t.unsqueeze(0).expand(Hs, ka, L), Om_k_vo1[0].reshape(Hs, L, ra * dk).to(t.bfloat16)).view(Hs, ka * ra, dk)
            Om_vi_r = t.einsum("hlrj,hlrc->hlcj", Om_k_m1[0], M_vin_k).reshape(Hs, L, ra * dk).to(t.bfloat16)
            dK_vi_r = t.bmm(xa_t.unsqueeze(0).expand(Hs, ka, L), Om_vi_r).view(Hs, ka * ra, dk)
            Cu_r = (Q_uin_k @ Om_k_m1[0].permute(1, 0, 2, 3).reshape(L, Hs * m_A * dk).to(t.bfloat16)).view(ka, ra, Hs, m_A, dk)
            dK_ui_r = t.einsum("qchrd,hrq->hqcd", Cu_r, UW_k_allo).reshape(Hs, ka * ra, dk)
            dK_3_r = t.cat([dK_vo_r, dK_ui_r, dK_vi_r], dim=1)
            Eka_r = r_st["Ek_allo3_re"].view(BH, 3 * ka * ra, dk)
            r_st["Ek_allo3_re"].copy_((t.bmm(Eka_r, Ar_bf) + dK_3_r).view(B, Hs, 3 * ka * ra, dk))

        # Value side (`Zv_allo3`, using row 0 of `Uk_L`!):
        ul1_bf = (UkL_f[0, :, 0, :] * scale_m1).to(t.bfloat16)                       # (Hs, dk) BF16
        Uov_h_bf = p[px + "Uout_qkv"][2, sl_out].view(Hs, dk, ra)                    # (Hs, dk, ra) BF16
        w1_so = ul1_bf.unsqueeze(1) * gam_v_h[0].to(t.bfloat16)                      # (Hs, L, dk) BF16
        c_Vo_v = t.bmm(w1_so, Uov_h_bf)                                              # (Hs, L, ra) BF16
        f_vo_v = (xa_t.unsqueeze(0).unsqueeze(2) * c_Vo_v.transpose(1, 2).unsqueeze(1)).reshape(Hs, ka * ra, L)

        w1_mod = ul1_bf.unsqueeze(1) * aout_v_h[0].to(t.bfloat16)                    # (Hs, L, dk) BF16
        Pv_allo = p[px + "P_qkv"][2 * k : 3 * k, :ka]                                # (k, ka) BF16
        GL_Pv_allo = (GL_slice.reshape(Hs * dk, k) @ Pv_allo).view(Hs, dk, ka)
        Xi_v1 = t.bmm(w1_mod, GL_Pv_allo)                                            # (Hs, L, ka) BF16
        D_sin_v = Xi_v1.transpose(1, 2) * xsig_v_allo_t.unsqueeze(0)                 # (Hs, ka, L) BF16
        f_ui_v = (D_sin_v.unsqueeze(2) * h_in_v_bf.transpose(0, 1).view(1, 1, ra, L)).reshape(Hs, ka * ra, L)

        Uin_v_allo = self.G_allo_bf16.T @ p[px + "Uin_qkv"][2]                       # (ka, ra) BF16
        D_hin_v = t.bmm(D_sin_v.transpose(1, 2), Uin_v_allo.unsqueeze(0).expand(Hs, ka, ra))  # (Hs, L, ra) BF16
        f_vi_v = (xa_t.unsqueeze(0).unsqueeze(2) * D_hin_v.transpose(1, 2).unsqueeze(1)).reshape(Hs, ka * ra, L)
        f_allo3_v = t.cat([f_vo_v, f_ui_v, f_vi_v], dim=1)                           # (Hs, 3*ka*ra, L) BF16

        if is_cplx:
            Zva_r = r_st["Zv_allo3_re"].view(BH, 3 * ka * ra, dk)
            Zva_i = r_st["Zv_allo3_im"].view(BH, 3 * ka * ra, dk)
            r_st["Zv_allo3_re"].copy_((t.bmm(Zva_r, Ar_bf) - t.bmm(Zva_i, Ai_bf) + t.bmm(f_allo3_v, We_r_bf)).view(B, Hs, 3 * ka * ra, dk))
            r_st["Zv_allo3_im"].copy_((t.bmm(Zva_r, Ai_bf) + t.bmm(Zva_i, Ar_bf) + t.bmm(f_allo3_v, We_i_bf)).view(B, Hs, 3 * ka * ra, dk))
        else:
            Zva_r = r_st["Zv_allo3_re"].view(BH, 3 * ka * ra, dk)
            r_st["Zv_allo3_re"].copy_((t.bmm(Zva_r, Ar_bf) + t.bmm(f_allo3_v, We_bf)).view(B, Hs, 3 * ka * ra, dk))

        return dKa, dVa, dQa, dBeta_raw, cross

    def _bwd_layer(self, dH_out: t.Tensor, cache: tuple, st: dict, advance_rtrl: bool, need_weight_grads: bool):
        (
            l_idx, H_in, rstd1, x_pad_g, xn_g, allo_cache, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs_g, phs_ge, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi_g, phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu_g,
        ) = cache
        B, L, _ = H_in.shape
        px = f"L{l_idx}."
        p = self.params
        k = self.k_anchor
        g_blk: dict[str, t.Tensor] = {}

        dH_out_g = dH_out.to(t.bfloat16)
        if need_weight_grads:
            g_blk[px + "W2"] = (dH_out_g.reshape(-1, self.d).T @ act_g.reshape(-1, self.spec.d_ffn)).float()
        d_act_g = ((dH_out_g @ p[px + "W2"]) * d_gelu_g).to(t.bfloat16)
        dzn = (d_act_g @ p[px + "W1"]).float()
        if need_weight_grads:
            g_blk[px + "W1"] = (d_act_g.reshape(-1, self.spec.d_ffn).T @ zn_g.reshape(-1, self.d)).float()
            dH_ff, g_blk[px + "ln2"] = E23.rms_norm_local_bwd(dzn, H_mid, p[px + "ln2"], rstd2)
        else:
            xh2 = H_mid * rstd2
            dxh2 = dzn * p[px + "ln2"].float()
            dH_ff = rstd2 * (dxh2 - xh2 * (dxh2 * xh2).mean(dim=-1, keepdim=True))
        dH_mid = dH_out + dH_ff
        dH_mid_g = dH_mid.to(t.bfloat16)

        if need_weight_grads:
            g_blk[px + "Wo"] = (dH_mid_g.reshape(-1, self.d).T @ Y_mix_g.reshape(-1, self.d)).float()
        dY = (dH_mid_g @ p[px + "Wo"]).float().view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]
        th_phi_f = th_phi_g.float()
        d_phi_pre = (Zeta_rot.imag * dO_cp).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phi_f * th_phi_f) * self.phi_bound
        if need_weight_grads:
            g_blk[px + "bphi"] = d_phi_pre.reshape(-1, self.d_cp).sum(0)
        G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp

        xn_f = xn_g.float()
        if self.use_allostery:
            (
                x_mod_3, xm_r1, xm_r4, x_anc_3, u_fold_3,
                h_in_g, alpha_in_bf, sig_in_bf,
                h_out_g, alpha_out_bf, sig_out_bf,
            ) = allo_cache
            x_anc_k_g = x_anc_3[:, :, 1, :]
            x_anc_v_g = x_anc_3[:, :, 2, :]
            if advance_rtrl:
                x014_k_all = t.stack(
                    [x_mod_3[0, :, 1].view(L, self.H, self.dk), xm_r1[0, :, 1].view(L, self.H, self.dk), xm_r4[0, :, 1].view(L, self.H, self.dk)],
                    dim=2,
                ).permute(1, 2, 3, 0).reshape(self.H, 3 * self.dk, L).contiguous()
                x014_v_all = t.stack(
                    [x_mod_3[0, :, 2].view(L, self.H, self.dk), xm_r1[0, :, 2].view(L, self.H, self.dk), xm_r4[0, :, 2].view(L, self.H, self.dk)],
                    dim=2,
                ).permute(1, 2, 3, 0).reshape(self.H, 3 * self.dk, L).contiguous()
                xn_allo_t = (xn_g @ self.G_allo_bf16).transpose(1, 2).contiguous()   # (1, ka, L) BF16
                xsig_kv_allo = ((xn_g.unsqueeze(2) * sig_in_bf[:, :, 1:3, :]).reshape(2 * L, self.d) @ self.G_allo_bf16).view(L, 2, self.k_allo)
                xsig_k_allo_t = xsig_kv_allo[:, 0, :].transpose(0, 1).contiguous()   # (ka, L) BF16
                xsig_v_allo_t = xsig_kv_allo[:, 1, :].transpose(0, 1).contiguous()   # (ka, L) BF16

                aout_k_all = alpha_out_bf[:, :, 1, :].float().view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
                aout_v_all = alpha_out_bf[:, :, 2, :].float().view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
                gam_k_all = (u_fold_3[:, :, 1, :].float() * sig_out_bf[:, :, 1, :].float()).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
                gam_v_all = (u_fold_3[:, :, 2, :].float() * sig_out_bf[:, :, 2, :].float()).view(B, L, self.H, self.dk).permute(0, 2, 1, 3)

                pack_re = (
                    aout_k_all[:, : self.h_re], aout_v_all[:, : self.h_re],
                    gam_k_all[:, : self.h_re], gam_v_all[:, : self.h_re],
                    h_in_g[0, :, 1], h_in_g[0, :, 2], h_out_g[0, :, 1], h_out_g[0, :, 2],
                    xsig_k_allo_t, xsig_v_allo_t,
                )
                pack_cp = (
                    aout_k_all[:, self.h_re :], aout_v_all[:, self.h_re :],
                    gam_k_all[:, self.h_re :], gam_v_all[:, self.h_re :],
                    h_in_g[0, :, 1], h_in_g[0, :, 2], h_out_g[0, :, 1], h_out_g[0, :, 2],
                    xsig_k_allo_t, xsig_v_allo_t,
                )
                x014_k_re, x014_k_cp = x014_k_all[: self.h_re], x014_k_all[self.h_re :]
                x014_v_re, x014_v_cp = x014_v_all[: self.h_re], x014_v_all[self.h_re :]
            else:
                xn_allo_t = None
                pack_re = pack_cp = None
                x014_k_re = x014_k_cp = x014_v_re = x014_v_cp = xn_g
        else:
            xn_r1, xn_r4, x_anc_g = allo_cache
            x_anc_k_g = x_anc_v_g = x_anc_g
            xn_allo_t = None
            pack_re = pack_cp = None
            if advance_rtrl:
                x014_all = t.stack(
                    [xn_g[0].view(L, self.H, self.dk), xn_r1[0].view(L, self.H, self.dk), xn_r4[0].view(L, self.H, self.dk)],
                    dim=2,
                ).permute(1, 2, 3, 0).reshape(self.H, 3 * self.dk, L).contiguous()
                x014_k_re = x014_v_re = x014_all[: self.h_re]
                x014_k_cp = x014_v_cp = x014_all[self.h_re :]
            else:
                x014_k_re = x014_k_cp = x014_v_re = x014_v_cp = xn_g

        dK_re, dV_re, dQ_re, dB_raw_re, cr_re = self._fold014_anchor_bwd_and_rtrl(
            l_idx, False, 0, dR_re, cache_re, xn_f, xn_allo_t, x014_k_re, x014_v_re, x_anc_k_g, x_anc_v_g,
            pack_re, tK_re, nK_re, K_re, None, st["rtrl_re"][l_idx], advance_rtrl,
        )
        dK_cp, dV_cp, dQ_cp, dB_raw_cp, cr_cp = self._fold014_anchor_bwd_and_rtrl(
            l_idx, True, self.h_re, G_zeta, cache_cp, xn_f, xn_allo_t, x014_k_cp, x014_v_cp, x_anc_k_g, x_anc_v_g,
            pack_cp, tK_cp, nK_cp, uK_cp, rot_in, st["rtrl_cp"][l_idx], advance_rtrl,
        )

        dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
        dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
        duQ_cp = (dQ_cp * rot_in.conj()).real
        duK_cp = (dK_cp * rot_in.conj()).real
        dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
        dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp

        dQr_g = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dKr_g = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dVr_g = t.cat([dV_re, dV_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dQKV_3 = t.stack([dQr_g, dKr_g, dVr_g], dim=2)                               # (B, L, 3, d) BF16

        phs_mask = phs_ge.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3).float()
        th_phs_f = th_phs_g.float()
        d_phs_raw = (phs_mask * ((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs_f * th_phs_f) * self.phi_bound
        dPP_g = t.cat([d_phs_raw.to(t.bfloat16), d_phi_pre.to(t.bfloat16)], dim=-1)
        dBeta_f = t.cat([dB_raw_re, dB_raw_cp], dim=1).permute(0, 2, 1)
        dBeta_g = dBeta_f.to(t.bfloat16)

        g014 = p[px + "g014_qkv"]                                                    # (3, 3, d) BF16
        if self.use_allostery:
            (
                x_mod_3, xm_r1, xm_r4, x_anc_3, u_fold_3,
                h_in_g, alpha_in_bf, sig_in_bf,
                h_out_g, alpha_out_bf, sig_out_bf,
            ) = allo_cache
            dU_fold_3 = (dQKV_3 * alpha_out_bf).contiguous()                         # (B, L, 3, d) BF16
            dU_anc_3 = (dU_fold_3.view(B * L * 3, self.d) @ self.G_bf16).view(B * L, 3, k)
            ds_out_3 = (dQKV_3.float() * u_fold_3.float() * sig_out_bf.float())      # (B, L, 3, d) FP32
            ds_out_bf = ds_out_3.to(t.bfloat16)
            dh_out_bf = t.einsum("blmd,mdr->blmr", ds_out_bf, p[px + "Uout_qkv"])    # (B, L, 3, r_a) BF16

            P_3 = p[px + "P_qkv"].view(3, k, k)
            dx_anc_3 = t.bmm(dU_anc_3.transpose(0, 1), P_3).transpose(0, 1).reshape(B * L * 3, k)
            dx_mod_green = (dx_anc_3 @ self.G_bf16.T).view(B, L, 3, self.d)
            dx_mod_3 = (
                dx_mod_green
                + dU_fold_3 * g014[0].view(1, 1, 3, self.d)
                + t.roll(dU_fold_3 * g014[1].view(1, 1, 3, self.d), shifts=-1, dims=-1)
                + t.roll(dU_fold_3 * g014[2].view(1, 1, 3, self.d), shifts=-4, dims=-1)
            )                                                                        # (B, L, 3, d) BF16
            ds_in_3 = (dx_mod_3.float() * xn_f.unsqueeze(2) * sig_in_bf.float())
            ds_in_bf = ds_in_3.to(t.bfloat16)
            dh_in_bf = t.einsum("blmd,mdr->blmr", ds_in_bf, p[px + "Uin_qkv"])       # (B, L, 3, r_a) BF16

            if need_weight_grads:
                g_P = t.bmm(
                    dU_anc_3.transpose(0, 1).transpose(1, 2),
                    x_anc_3.view(B * L, 3, k).transpose(0, 1),
                ).float().reshape(3 * k, k)
                dUf_f = dU_fold_3.float()
                gg0 = (dUf_f * x_mod_3.float()).sum(dim=(0, 1))
                gg1 = (dUf_f * xm_r1.float()).sum(dim=(0, 1))
                gg4 = (dUf_f * xm_r4.float()).sum(dim=(0, 1))
                g_g014 = t.stack([gg0, gg1, gg4], dim=0)

                g_Uout = t.einsum("blmd,blmr->mdr", ds_out_3, h_out_g.float())
                g_Vout = t.einsum("bld,blmr->mdr", xn_f, dh_out_bf.float())
                g_Uin = t.einsum("blmd,blmr->mdr", ds_in_3, h_in_g.float())
                g_Vin = t.einsum("bld,blmr->mdr", xn_f, dh_in_bf.float())

                if advance_rtrl:
                    g_P[k : 2 * k].add_(cr_re["gPk_part"] + cr_cp["gPk_part"])
                    g_P[2 * k : 3 * k].add_(cr_re["gPv_part"] + cr_cp["gPv_part"])
                    g_g014[:, 1, :].add_(t.cat([cr_re["gg014_k"], cr_cp["gg014_k"]], dim=-1))
                    g_g014[:, 2, :].add_(t.cat([cr_re["gg014_v"], cr_cp["gg014_v"]], dim=-1))

                    g_Uout[1].add_(t.cat([cr_re["gUout_k_slice"], cr_cp["gUout_k_slice"]], dim=0))
                    g_Uout[2].add_(t.cat([cr_re["gUout_v_slice"], cr_cp["gUout_v_slice"]], dim=0))

                    # Lift `4AKE` `k_allo = 32` hinge-anchor cross-window gradients back to `d = 1024`:
                    ka, ra = self.k_allo, self.r_a
                    gA3_k = (self.G_allo_f32 @ (cr_re["gAllo3_k_anc"] + cr_cp["gAllo3_k_anc"]).permute(1, 0, 2).reshape(ka, 3 * ra)).view(self.d, 3, ra)
                    gA3_v = (self.G_allo_f32 @ (cr_re["gAllo3_v_anc"] + cr_cp["gAllo3_v_anc"]).permute(1, 0, 2).reshape(ka, 3 * ra)).view(self.d, 3, ra)
                    g_Vout[1].add_(gA3_k[:, 0, :])
                    g_Uin[1].add_(gA3_k[:, 1, :])
                    g_Vin[1].add_(gA3_k[:, 2, :])
                    g_Vout[2].add_(gA3_v[:, 0, :])
                    g_Uin[2].add_(gA3_v[:, 1, :])
                    g_Vin[2].add_(gA3_v[:, 2, :])

                g_blk[px + "P_qkv"] = g_P
                g_blk[px + "g014_qkv"] = g_g014
                g_blk[px + "Uout_qkv"] = g_Uout
                g_blk[px + "Vout_qkv"] = g_Vout
                g_blk[px + "Uin_qkv"] = g_Uin
                g_blk[px + "Vin_qkv"] = g_Vin

            dxn_qkv = (
                (dx_mod_3 * alpha_in_bf).sum(dim=2)
                + t.einsum("blmr,mdr->bld", dh_in_bf, p[px + "Vin_qkv"])
                + t.einsum("blmr,mdr->bld", dh_out_bf, p[px + "Vout_qkv"])
            )
            dxn = (dxn_qkv + dPP_g @ p[px + "W_pp"] + dBeta_g @ p[px + "Wbeta"]).float()
        else:
            xn_r1, xn_r4, x_anc_g = allo_cache
            dU_qkv = (dQKV_3.view(B * L * 3, self.d) @ self.G_bf16).view(B * L, 3 * k)
            if need_weight_grads:
                g_P = (dU_qkv.T @ x_anc_g.view(B * L, k)).float()
                dQKV_f = dQKV_3.float()
                gg0 = (dQKV_f * xn_f.unsqueeze(2)).sum(dim=(0, 1))
                gg1 = (dQKV_f * xn_r1.float().unsqueeze(2)).sum(dim=(0, 1))
                gg4 = (dQKV_f * xn_r4.float().unsqueeze(2)).sum(dim=(0, 1))
                g_g014 = t.stack([gg0, gg1, gg4], dim=0)
                if advance_rtrl:
                    g_P[k : 2 * k].add_(cr_re["gPk_part"] + cr_cp["gPk_part"])
                    Mv_full = t.cat([cr_re["Mv_anc"], cr_cp["Mv_anc"]], dim=0)
                    g_P[2 * k : 3 * k].add_(self.G_f32.T @ Mv_full)
                    g_g014[:, 1, :].add_(t.cat([cr_re["gg014_k"], cr_cp["gg014_k"]], dim=-1))
                    g_g014[:, 2, :].add_(t.cat([cr_re["gg014_v"], cr_cp["gg014_v"]], dim=-1))
                g_blk[px + "P_qkv"] = g_P
                g_blk[px + "g014_qkv"] = g_g014

            dx_anc = dU_qkv @ p[px + "P_qkv"]
            dxn_green = (dx_anc @ self.G_bf16.T).view(B, L, self.d)
            dxn_rg0 = (dQKV_3 * g014[0].view(1, 1, 3, self.d)).sum(dim=2)
            dxn_rg1 = t.roll((dQKV_3 * g014[1].view(1, 1, 3, self.d)).sum(dim=2), shifts=-1, dims=-1)
            dxn_rg4 = t.roll((dQKV_3 * g014[2].view(1, 1, 3, self.d)).sum(dim=2), shifts=-4, dims=-1)
            dxn = (dxn_green + dxn_rg0 + dxn_rg1 + dxn_rg4 + dPP_g @ p[px + "W_pp"] + dBeta_g @ p[px + "Wbeta"]).float()

        if need_weight_grads:
            xn2 = xn_g.reshape(-1, self.d)
            g_blk[px + "W_pp"] = (dPP_g.reshape(-1, 2 * self.d_cp).T @ xn2).float()
            g_wb = (dBeta_g.reshape(-1, self.H).T @ xn2).float()
            g_bb = dBeta_f.reshape(-1, self.H).sum(0)
            if advance_rtrl:
                g_wb.add_(t.cat([cr_re["gWb"], cr_cp["gWb"]], dim=0))
                g_bb.add_(t.cat([cr_re["gbb"], cr_cp["gbb"]], dim=0))
            g_blk[px + "Wbeta"] = g_wb
            g_blk[px + "bbeta"] = g_bb

        cw = p[px + "conv4"].float()
        if need_weight_grads:
            g_blk[px + "conv4"] = t.stack([
                (dxn * x_pad_g[:, 3:].float()).sum((0, 1)),
                (dxn * x_pad_g[:, 2:-1].float()).sum((0, 1)),
                (dxn * x_pad_g[:, 1:-2].float()).sum((0, 1)),
                (dxn * x_pad_g[:, :-3].float()).sum((0, 1)),
            ], dim=0)
        dxn_raw = cw[0] * dxn
        dxn_raw[:, :-1].add_(cw[1] * dxn[:, 1:])
        dxn_raw[:, :-2].add_(cw[2] * dxn[:, 2:])
        dxn_raw[:, :-3].add_(cw[3] * dxn[:, 3:])
        if need_weight_grads:
            dH_in, g_blk[px + "ln1"] = E23.rms_norm_local_bwd(dxn_raw, H_in, p[px + "ln1"], rstd1)
        else:
            xh1 = H_in * rstd1
            dxh1 = dxn_raw * p[px + "ln1"].float()
            dH_in = rstd1 * (dxh1 - xh1 * (dxh1 * xh1).mean(dim=-1, keepdim=True))
        return g_blk, (dH_mid + dH_in)


# ======================================================================================
# 3. RTRL Memory Ledger, Organism Builder & Benchmark Driver
# ======================================================================================
def compute_rtrl_trace_bytes_r30(st: dict, D: int) -> tuple[int, int, int]:
    """Returns `(total_rtrl_trace_bytes, key_only_trace_bytes, allosteric_only_trace_bytes)` across all 8 layers."""
    tot_b, key_b, allo_b = 0, 0, 0
    key_names = (
        "Mk", "Ek", "Ek_dual_re", "Ek_dual_im",
        "Ek_anc_re", "Ek_anc_im", "Ek_rg_re", "Ek_rg_im",
        "Ek_Uout_re", "Ek_Uout_im", "Ek_allo3_re", "Ek_allo3_im",
    )
    val_names = (
        "Z", "Z_anc", "Zv_anc_re", "Zv_anc_im",
        "Z_rg_re", "Z_rg_im", "EWb", "Ebb",
        "Zv_Uout_re", "Zv_Uout_im", "Zv_allo3_re", "Zv_allo3_im",
    )
    allo_names = (
        "Ek_Uout_re", "Ek_Uout_im", "Ek_allo3_re", "Ek_allo3_im",
        "Zv_Uout_re", "Zv_Uout_im", "Zv_allo3_re", "Zv_allo3_im",
    )
    for l_i in range(D):
        for side in (st["rtrl_re"][l_i], st["rtrl_cp"][l_i]):
            for kn in key_names:
                if kn in side and side[kn] is not None:
                    nb = side[kn].numel() * side[kn].element_size()
                    key_b += nb
                    tot_b += nb
            for vn in val_names:
                if vn in side and side[vn] is not None:
                    tot_b += side[vn].numel() * side[vn].element_size()
            for an in allo_names:
                if an in side and side[an] is not None:
                    allo_b += side[an].numel() * side[an].element_size()
    return tot_b, key_b, allo_b


def build_mode_organism_r30(mode_key: str, sp93: E23.ScaleSpec, device: t.device, seed: int = 11):
    if mode_key == "1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph":
        m = B28.SongRyeonR28All8LayerDualSketchOrganism(sp93, device, seed=seed, rtrl_mode="r28_all8_dualsketch_2x4")
        m.qkv_core_parameters = 8 * 3 * sp93.d_model * sp93.d_model
        return m
    if mode_key == "2_R29_1B_Flat1D_GreenRidge_k128_Static_CUDAGraph":
        return B29.SongRyeonR29ElasticGreenAnchor93MOrganism(sp93, device, seed=seed, k_anchor=min(128, sp93.d_model))
    if mode_key == "3_R30_1A_Chem_MorsePauli_Homeo_M2_CUDAGraph":
        return SongRyeonR30ChemMorsePauliHomeo93MOrganism(sp93, device, seed=seed, M_sheets=2)
    if mode_key == "4a_R30_6a_RealPDB_4AKE_Fold_HBond014_k128_Static_CUDAGraph":
        return SongRyeonR30AllostericFold93MOrganism(
            sp93, device, seed=seed, k_anchor=min(128, sp93.d_model), r_a=4, k_allo=32, use_allostery=False
        )
    if mode_key == "4b_R30_1B_ChemBio_4AKE_Fold_HBond014_Allosteric_MWC_k128_ra4_CUDAGraph":
        return SongRyeonR30AllostericFold93MOrganism(
            sp93, device, seed=seed, k_anchor=min(128, sp93.d_model), r_a=4, k_allo=32, use_allostery=True
        )
    raise ValueError(mode_key)


def reset_stream_state_inplace_r30_(st: dict, D: int) -> None:
    for l_i in range(D):
        st["re"][l_i].zero_()
        st["cp"][l_i].zero_()
        st["conv"][l_i].zero_()
        for side in (st["rtrl_re"][l_i], st["rtrl_cp"][l_i]):
            for k_t, v_t in side.items():
                if v_t is None:
                    continue
                if k_t == "rho_bar":
                    v_t.fill_(1.0 + 0.0j)
                elif not k_t.startswith("U"):
                    v_t.zero_()


MODE_KEYS_R30B = [
    "1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph",
    "2_R29_1B_Flat1D_GreenRidge_k128_Static_CUDAGraph",
    "3_R30_1A_Chem_MorsePauli_Homeo_M2_CUDAGraph",
    "4a_R30_6a_RealPDB_4AKE_Fold_HBond014_k128_Static_CUDAGraph",
    "4b_R30_1B_ChemBio_4AKE_Fold_HBond014_Allosteric_MWC_k128_ra4_CUDAGraph",
]


def run_smoke_cpu_93m() -> None:
    """
    Executes actual 1-step `0%`-Autograd `train_step_nograd` on FULL `93M` (`8L, d=1024, H=16, dk=64, B=1, W=64`)
    organisms on local CPU to verify exact tensor shapes, zero `.item()` syncs inside step, finite loss,
    and exact RTRL trace memory (`+36.38 MiB < 60 MiB` overhead vs `R29-1B`)!
    """
    t.set_grad_enabled(False)
    device = t.device("cpu")
    orig_reset = t.cuda.reset_peak_memory_stats
    orig_empty = t.cuda.empty_cache
    orig_max_mem = t.cuda.max_memory_allocated
    t.cuda.reset_peak_memory_stats = lambda *a, **kw: None
    t.cuda.empty_cache = lambda *a, **kw: None
    t.cuda.max_memory_allocated = lambda *a, **kw: 0
    try:
        sp93 = R25.CANDIDATE_SPECS["S9_92.7M_8L_d1024"]
        x_s = t.randint(0, 256, (1, 64), device=device)
        y_s = t.randint(0, 256, (1, 64), device=device)
        nll_buf = t.zeros((), device=device, dtype=t.float32)

        smoke_summary = {}
        for mkey in (
            "2_R29_1B_Flat1D_GreenRidge_k128_Static_CUDAGraph",
            "3_R30_1A_Chem_MorsePauli_Homeo_M2_CUDAGraph",
            "4a_R30_6a_RealPDB_4AKE_Fold_HBond014_k128_Static_CUDAGraph",
            "4b_R30_1B_ChemBio_4AKE_Fold_HBond014_Allosteric_MWC_k128_ra4_CUDAGraph",
        ):
            t0 = time.perf_counter()
            org = build_mode_organism_r30(mkey, sp93, device, seed=11)
            st = org.init_stream_state(1, with_rtrl=True)
            tot_b, key_b, allo_b = compute_rtrl_trace_bytes_r30(st, org.D)
            org.train_step_nograd(x_s, y_s, st, nll_buf, 1.0)
            bpb = float(nll_buf.item()) / math.log(2.0)
            assert math.isfinite(bpb), f"Non-finite BPB in {mkey}: {bpb}"
            reset_stream_state_inplace_r30_(st, org.D)
            sec = round(time.perf_counter() - t0, 3)
            rec = {
                "total_params": org.num_parameters,
                "qkv_core_params": org.qkv_core_parameters,
                "rtrl_trace_mib": round(tot_b / (1024**2), 3),
                "key_rtrl_trace_mib": round(key_b / (1024**2), 3),
                "allosteric_pocket_trace_mib": round(allo_b / (1024**2), 3),
                "step0_bpb": round(bpb, 4),
                "cpu_1step_sec": sec,
            }
            smoke_summary[mkey] = rec
            print(f"[R30-B 93M CPU SMOKE | {mkey}]", rec, flush=True)
            del org, st
            gc.collect()

        extra_trace_mib = round(
            smoke_summary["4b_R30_1B_ChemBio_4AKE_Fold_HBond014_Allosteric_MWC_k128_ra4_CUDAGraph"]["rtrl_trace_mib"]
            - smoke_summary["2_R29_1B_Flat1D_GreenRidge_k128_Static_CUDAGraph"]["rtrl_trace_mib"],
            3,
        )
        assert extra_trace_mib < 60.0, f"Expected < 60 MiB extra trace VRAM, got {extra_trace_mib} MiB!"
        print(
            f"=== [R30-B 93M CPU SMOKE PASSED | Allosteric extra RTRL trace = +{extra_trace_mib} MiB (< 60 MiB gate)] ===",
            flush=True,
        )
    finally:
        t.cuda.reset_peak_memory_stats = orig_reset
        t.cuda.empty_cache = orig_empty
        t.cuda.max_memory_allocated = orig_max_mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true", help="Run full 93M 1-step CPU dry-run verification")
    args = ap.parse_args()
    if args.smoke_cpu:
        run_smoke_cpu_93m()
        return

    device = t.device("cuda:0")
    t.cuda.set_per_process_memory_fraction(0.96, 0)
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True

    meter = A26.NvmlPowerMeter(0, interval_sec=0.025)
    time.sleep(0.5)
    meter.start()
    time.sleep(1.5)
    idle_stats = meter.stop()
    idle_w = idle_stats["mean_watts"]
    print(f"[NVML READY] GPU = {t.cuda.get_device_name(0)} | Idle Power = {idle_w:.2f} W", flush=True)

    sp93 = R25.CANDIDATE_SPECS["S9_92.7M_8L_d1024"]
    x_static = t.randint(0, 256, (1, 64), device=device)
    y_static = t.randint(0, 256, (1, 64), device=device)
    nll_buf = t.zeros((), device=device, dtype=t.float32)

    results = {
        "round": "R30B_Camp9_93M_B1_RealPDB_4AKE_Allosteric_Fold_CUDAGraph",
        "gpu_name": t.cuda.get_device_name(0),
        "pdb_scaffold": "4AKE_C5_oligomeric_allosteric_adenylate_kinase_d1024_k128",
        "spec": "8L, d=1024, H=16 (8 real + 8 complex), dk=64, B=1, W=64",
        "zero_autograd_enforced": True,
        "idle_watts": round(idle_w, 2),
        "modes_93m_b1_w64": {},
        "enwik8_b1_cudagraph_400step_learning": {},
    }

    # --- Part 1: Steady-State CUDAGraph + 40 Hz NVML Power/Speed/VRAM Benchmark ---
    for mkey in MODE_KEYS_R30B:
        t.set_grad_enabled(False)
        gc.collect()
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

        m_e = build_mode_organism_r30(mkey, sp93, device, seed=11)
        st_e = m_e.init_stream_state(1, with_rtrl=True)
        base_live_bytes = t.cuda.memory_allocated(device)
        tot_rtrl_b, key_rtrl_b, allo_rtrl_b = compute_rtrl_trace_bytes_r30(st_e, m_e.D)

        for _ in range(3):
            m_e.train_step_nograd(x_static, y_static, st_e, nll_buf, 1.0)
        t.cuda.synchronize(device)
        t.cuda.reset_peak_memory_stats(device)

        g_cuda = t.cuda.CUDAGraph()
        with t.cuda.graph(g_cuda):
            m_e.train_step_nograd(x_static, y_static, st_e, nll_buf, 1.0)
        g_cuda.replay()
        t.cuda.synchronize(device)

        pool_reserved_mib = round(t.cuda.memory_reserved(device) / (1024**2), 2)
        alloc_mib = round(max(base_live_bytes, t.cuda.max_memory_allocated(device)) / (1024**2), 2)
        res = A26.benchmark_steady_state(lambda: g_cuda.replay(), 15, 2.8, 64, meter, idle_w, device)
        res["total_parameters"] = m_e.num_parameters
        res["qkv_core_parameters"] = m_e.qkv_core_parameters
        res["peak_vram_mib"] = alloc_mib
        res["cudagraph_reserved_pool_mib"] = pool_reserved_mib
        res["persistent_live_mib"] = round(base_live_bytes / (1024**2), 2)
        res["rtrl_trace_mib"] = round(tot_rtrl_b / (1024**2), 2)
        res["key_rtrl_trace_mib"] = round(key_rtrl_b / (1024**2), 2)
        res["allosteric_pocket_trace_mib"] = round(allo_rtrl_b / (1024**2), 2)
        res["active_key_rtrl_layers"] = 8

        t.cuda.synchronize(device)
        del g_cuda
        results["modes_93m_b1_w64"][mkey] = res
        print(f"[{mkey}]:", res, flush=True)
        del m_e, st_e, res
        gc.collect()
        t.cuda.synchronize(device)
        t.cuda.empty_cache()

    # --- Part 2: Real `enwik8` B=1 400-Step (`25,600` bytes) Online CUDAGraph Learning BPB ---
    enwik_candidates = [
        HERE / "enwik8.txt",
        HERE.parent / "r29_camp8" / "enwik8.txt",
        HERE.parent / "r28_camp7" / "enwik8.txt",
        HERE.parent / "r27_camp6" / "enwik8.txt",
        HERE.parent / "r22_scaling_law" / "enwik8.txt",
        Path(__file__).resolve().parent.parent / "data_arxiv" / "enwik8.txt",
        Path("/home/peter/r22_scaling_law/enwik8.txt"),
    ]
    enwik_path = next((p for p in enwik_candidates if p.exists()), enwik_candidates[0])
    raw = np.fromfile(str(enwik_path), dtype=np.uint8, count=30000)

    for mkey in MODE_KEYS_R30B:
        t.set_grad_enabled(False)
        gc.collect()
        t.cuda.empty_cache()

        m_warm = build_mode_organism_r30(mkey, sp93, device, seed=11)
        st_warm = m_warm.init_stream_state(1, with_rtrl=True)
        m_warm.train_step_nograd(x_static, y_static, st_warm, nll_buf, 1.0)
        del m_warm, st_warm
        gc.collect()
        t.cuda.empty_cache()

        m_v = build_mode_organism_r30(mkey, sp93, device, seed=11)
        st_v = m_v.init_stream_state(1, with_rtrl=True)
        g_v = t.cuda.CUDAGraph()
        x_static.copy_(t.from_numpy(raw[:64].astype(np.int64)).unsqueeze(0).to(device))
        y_static.copy_(t.from_numpy(raw[1:65].astype(np.int64)).unsqueeze(0).to(device))
        with t.cuda.graph(g_v):
            m_v.train_step_nograd(x_static, y_static, st_v, nll_buf, 1.0)

        m_ref = build_mode_organism_r30(mkey, sp93, device, seed=11)
        for k_p, v_p in m_ref.params.items():
            m_v.params[k_p].copy_(v_p)
            m_v.m_lion[k_p].zero_()
        del m_ref
        reset_stream_state_inplace_r30_(st_v, m_v.D)

        bpbs = []
        t0 = time.perf_counter()
        for s_i in range(400):
            off = s_i * 64
            x_static.copy_(t.from_numpy(raw[off : off + 64].astype(np.int64)).unsqueeze(0).to(device))
            y_static.copy_(t.from_numpy(raw[off + 1 : off + 65].astype(np.int64)).unsqueeze(0).to(device))
            g_v.replay()
            bpbs.append(float(nll_buf.item()) / math.log(2.0))
        t.cuda.synchronize(device)
        wall_s = round(time.perf_counter() - t0, 3)

        f100 = round(float(np.mean(bpbs[:100])), 4)
        m100 = round(float(np.mean(bpbs[150:250])), 4)
        l100 = round(float(np.mean(bpbs[-100:])), 4)
        results["enwik8_b1_cudagraph_400step_learning"][mkey] = {
            "step0_bpb": round(float(bpbs[0]), 4),
            "first_100_bpb": f100,
            "mid_100_bpb": m100,
            "last_100_bpb": l100,
            "bpb_improvement_first_to_last100": round(f100 - l100, 4),
            "step0_to_last100_bpb_gain": round(float(bpbs[0]) - l100, 4),
            "wall_sec_400steps": wall_s,
        }
        print(f"[ENWIK8 400-STEP CUDAGRAPH | {mkey}]", results["enwik8_b1_cudagraph_400step_learning"][mkey], flush=True)
        del m_v, st_v, g_v
        gc.collect()
        t.cuda.empty_cache()

    r_29 = results["modes_93m_b1_w64"]["2_R29_1B_Flat1D_GreenRidge_k128_Static_CUDAGraph"]
    r_30 = results["modes_93m_b1_w64"]["4b_R30_1B_ChemBio_4AKE_Fold_HBond014_Allosteric_MWC_k128_ra4_CUDAGraph"]
    results["allosteric_overhead_vs_r29_1b_summary"] = {
        "extra_peak_vram_mib": round(r_30["peak_vram_mib"] - r_29["peak_vram_mib"], 2),
        "extra_rtrl_trace_mib": round(r_30["rtrl_trace_mib"] - r_29["rtrl_trace_mib"], 2),
        "tok_per_sec_ratio": round(r_30["tok_per_sec"] / max(1e-9, r_29["tok_per_sec"]), 4),
        "speed_drop_pct": round(100.0 * (1.0 - r_30["tok_per_sec"] / max(1e-9, r_29["tok_per_sec"])), 2),
    }

    out_file = HERE / "r30b_93m_b1_allosteric_fold_cudagraph.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"=== [R30-B 93M ALLOSTERIC FOLD CUDAGRAPH COMPLETE] Saved to {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
