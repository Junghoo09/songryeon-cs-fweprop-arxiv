"""
SongRyeon Round 29B (Camp 8) — `93.0M`-Class (`8L, d=1024, H=16, dk=64, B=1, W=64`)
Anchor-Space Forward RTRL `CUDAGraph` + `40 Hz NVML` Power Benchmark & Track-2 Analog Mesh Physics Ledger
=========================================================================================================
100% Identical Hardware Measurement Protocol to `R28-B` (`RTX 5080`, `torch.cuda.CUDAGraph`, `40 Hz` NVML
hardware milliwatt power integration, `BF16-SR + Lion`, `0%` Autograd, real `enwik8` `B=1` 400-step online BPB):

  1. `1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph`
     — Uncompressed `92,984,448`-param baseline (`Zv` in `d=1024`, `Ek` DualSketch `2x4` in `d=1024` across all 8 layers).
  2. `2_R29_1A_3D_ScreenedGravity_All8Layer_CUDAGraph`
     — `Theorem R29-1A` (`M = 2` 3D neuron-coordinate screened-gravity sheets per `Wq, Wk, Wv` across all 8 layers):
       Exposes & measures with zero concealment the real digital-GPU speed & energy tax of materializing `1024 x 1024`
       3D pairwise Euclidean distance `K` and inverse-cube 3D force `K^3` kernels at every online step!
  3a. `3a_R29_1B_3D_ElasticGreenRidge_k128_AnchorRTRL_CUDAGraph`
     — `Theorem R29-1B` (`k = 128` discrete Green tension anchor pins + `2d` geodesic fold ridge on `Wq, Wk, Wv`):
       Never materializes `1024 x 1024` `Wq, Wk, Wv` matrices, deterministically compresses BOTH `Wv` eligibility
       trace `Z` (`1024 -> 128`, `8x` smaller, `0` sketch variance!) AND all-8-layer `Ek` traces (`1024 -> 128`,
       `8x` smaller: `192.0 MiB -> 24.0 MiB`!) plus exact `1D` `BF16` geodesic ridge traces (`6.0 MiB`), cutting
       VRAM, `ms/tok`, and `mJ/tok` simultaneously!
  3b. `3b_R29_1B_3D_ElasticGreenRidge_k64_AnchorRTRL_CUDAGraph`
     — Extreme `16x` anchor-space compression (`k = 64`: `Z_anc = 3.0 MiB`, `Ek_anc = 12.0 MiB` across all 8 layers!).

Plus **`track2_analog_resistive_mesh_physics_ledger`**:
  - Contrasts measured `RTX 5080` FLOPs, power (`W`), throughput (`tok/s`), and `gross/dynamic mJ/tok` of
    `R29-1A` (`O(d^2)` distance kernel materialization) vs `R29-1B` (`O(dk)` Green anchor projection), and
  - Derives conservative device-level KCL relaxation (`(G_shunt I + G_link L_mesh) V = I_anchor`) settling time (`ns`)
    and energy (`pJ / nJ / uJ`) for a `28nm / 65nm RRAM-CMOS` 2D resistive mesh (`R_link = 50 kOhm`,
    `C_node = 2 fF`, `V_dd = 0.8 V`), explicitly accounting for 8-bit DAC drive and 8-bit SAR ADC readout boundary costs.
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parent.parent
for cand in (
    "r29_camp8",
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
    "r25_camp4",
    "r24_camp3",
    "r23_camp2_overnight",
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r23_engine_copy as E23
import r25_camp4_11gib_engine as R25
import r26a_b1_organism_cost_gap as A26
import r27b_93m_b1_kernel_fusion_and_sketched_key as B27
import r28b_93m_b1_all8layer_dualsketch_cudagraph as B28
import r29a_equal_param_rank_bottleneck_and_enwik8_arena as A29
import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r29_3d_tension_rtrl_fp64 as V29


def fast_fp32_lion_update_(
    p_f32: t.Tensor,
    m_f32: t.Tensor,
    g_f32: t.Tensor,
    lr_f: float,
    wd: float,
    max_norm: float,
) -> None:
    """CUDA-Graph-safe zero-sync FP32 Lion update for 3D spatial manifold coordinates/charges."""
    gn = g_f32.norm().clamp_min(1e-12)
    g = g_f32 * (max_norm / gn).clamp_max(1.0)
    upd = t.sign(0.9 * m_f32 + 0.1 * g)
    m_f32.mul_(0.95).add_(g, alpha=0.05)
    if wd > 0.0:
        p_f32.mul_(1.0 - lr_f * wd)
    p_f32.add_(upd, alpha=-lr_f)


# ======================================================================================
# 1. Mode 2: `R29-1A` 3D Screened-Gravity All-8-Layer CUDAGraph Organism (`M = 2`)
# ======================================================================================
class SongRyeonR29ScreenedGravity93MOrganism(B28.SongRyeonR28All8LayerDualSketchOrganism):
    """
    Replaces all 8 layers' `W_qkv [3072, 1024]` (`25.17M` dense params) with `Theorem R29-1A`
    3D Screened-Gravity manifolds (`M = 2` sheets per `Wq, Wk, Wv` -> batched `[3*M = 6]` sheets/layer):
      - `393,264` total 3D QKV parameters across 8 layers (`64x` QKV parameter compression, full rank `1024`!).
      - Honest digital-GPU measurement: materializes `[6, 1024, 1024]` pairwise 3D Euclidean distance kernels `K`
        in forward and inverse-cube 3D force kernels `K^3` in backward inside a single `torch.cuda.CUDAGraph`.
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

            # Pack `[Wq, Wk, Wv]` x `M` into `S = 3 * M` batched 3D sheets for fused cuBLAS `bmm`:
            Xs, Ys, qs, ss, ells = [], [], [], [], []
            for m_i, off in enumerate((101, 202, 303)):
                p3 = A29.init_3d_screened_gravity_const_density(
                    self.d, self.d, M_sheets, seed * 100 + l_idx * 13 + off, device, t.float32, target_std=target_std, ell_init=0.42
                )
                Xs.append(p3["X"])
                Ys.append(p3["Y"])
                qs.append(p3["q"])
                ss.append(p3["s"])
                ells.append(p3["raw_ell"])

            S = 3 * M_sheets
            self.params[px + "X_qkv"] = t.cat(Xs, dim=0).contiguous()          # (6, 1024, 3) FP32
            self.params[px + "Y_qkv"] = t.cat(Ys, dim=0).contiguous()          # (6, 1024, 3) FP32
            self.params[px + "q_qkv"] = t.cat(qs, dim=0).contiguous()          # (6, 1024)    FP32
            self.params[px + "s_qkv"] = t.cat(ss, dim=0).contiguous()          # (6, 1024)    FP32
            self.params[px + "ell_qkv"] = t.cat(ells, dim=0).contiguous()      # (6,)         FP32

            base_2d = 2.0e-4 * (512.0 / float(self.d))
            for k_sub, mult, wd in (
                ("X_qkv", 1.5, 0.0),     # ZERO weight decay on 3D coordinates!
                ("Y_qkv", 1.5, 0.0),
                ("q_qkv", 1.5, 0.02),
                ("s_qkv", 1.5, 0.02),
                ("ell_qkv", 0.25, 0.0),
            ):
                kn = px + k_sub
                p_t = self.params[kn]
                self.m_lion[kn] = t.zeros_like(p_t, dtype=t.float32)
                self.lrs_and_meta[kn] = (base_2d * mult, wd, 2.5 * math.sqrt(float(p_t.numel()) / 192.0))

        gc.collect()
        t.cuda.empty_cache()
        self.num_parameters = sum(p.numel() for p in self.params.values())
        self.qkv_core_parameters = sum(
            p.numel() for k, p in self.params.items() if k.endswith(("X_qkv", "Y_qkv", "q_qkv", "s_qkv", "ell_qkv"))
        )

    def _update_dict_inplace(self, grads: dict[str, t.Tensor], lr_scale: float = 1.0) -> None:
        for k, g in grads.items():
            lr_v, wd, mn = self.lrs_and_meta[k]
            p_t = self.params[k]
            if p_t.dtype == t.float32:
                fast_fp32_lion_update_(p_t, self.m_lion[k], g, float(lr_v * lr_scale), wd, mn)
            else:
                B27.fast_bf16_sr_lion_update_(p_t, self.m_lion[k], g, float(lr_v * lr_scale), wd, mn, self._rng_i32)

    def _materialize_qkv_bf16(self, l_idx: int) -> t.Tensor:
        px = f"L{l_idx}."
        p = self.params
        X = p[px + "X_qkv"]                  # (3M, d, 3)
        Y = p[px + "Y_qkv"]                  # (3M, d, 3)
        q = p[px + "q_qkv"]                  # (3M, d)
        s = p[px + "s_qkv"]                  # (3M, d)
        ell = F.softplus(p[px + "ell_qkv"]) + 0.1
        # Pairwise squared 3D Euclidean distance `[3M, 1024, 1024]`:
        x_sq = (X * X).sum(dim=-1, keepdim=True)                    # (3M, d, 1)
        y_sq = (Y * Y).sum(dim=-1).unsqueeze(1)                     # (3M, 1, d)
        dist_sq = (x_sq + y_sq - 2.0 * t.bmm(X, Y.transpose(1, 2))).clamp_min(0.0) + (ell * ell).view(-1, 1, 1)
        K = t.rsqrt(dist_sq)                                        # (3M, d, d)
        W_sheets = (q.unsqueeze(2) * s.unsqueeze(1)) * K            # (3M, d, d)
        W_qkv = W_sheets.view(3, self.M_sheets, self.d, self.d).sum(dim=1).reshape(3 * self.d, self.d)
        return W_qkv.to(t.bfloat16)

    def _grad_3d_qkv_from_dW(self, l_idx: int, g_qkv_f32: t.Tensor) -> dict[str, t.Tensor]:
        """
        Exact 3D inverse-square force contraction (`0` `[6, 1024, 1024, 3]` 4D allocation via `bmm` factoring!):
          `gX = bmm(coeff_3d, Y) - coeff_3d.sum(2, keepdim=True) * X`
          `gY = bmm(coeff_3d^T, X) - coeff_3d.sum(1, keepdim=True)^T * Y`
        """
        px = f"L{l_idx}."
        p = self.params
        X = p[px + "X_qkv"]                                         # (3M, d, 3)
        Y = p[px + "Y_qkv"]                                         # (3M, d, 3)
        q = p[px + "q_qkv"]                                         # (3M, d)
        s = p[px + "s_qkv"]                                         # (3M, d)
        raw_ell = p[px + "ell_qkv"]                                 # (3M,)
        ell = F.softplus(raw_ell) + 0.1
        dell = t.sigmoid(raw_ell)

        x_sq = (X * X).sum(dim=-1, keepdim=True)
        y_sq = (Y * Y).sum(dim=-1).unsqueeze(1)
        dist_sq = (x_sq + y_sq - 2.0 * t.bmm(X, Y.transpose(1, 2))).clamp_min(0.0) + (ell * ell).view(-1, 1, 1)
        K = t.rsqrt(dist_sq)
        K3 = K * K * K

        dW_rep = g_qkv_f32.view(3, 1, self.d, self.d).expand(3, self.M_sheets, self.d, self.d).reshape(3 * self.M_sheets, self.d, self.d)
        gq = (dW_rep * s.unsqueeze(1) * K).sum(dim=2)
        gs = (dW_rep * q.unsqueeze(2) * K).sum(dim=1)

        coeff = dW_rep * (q.unsqueeze(2) * s.unsqueeze(1)) * K3     # (3M, d, d)
        gX = t.bmm(coeff, Y) - coeff.sum(dim=2, keepdim=True) * X
        gY = t.bmm(coeff.transpose(1, 2), X) - coeff.sum(dim=1).unsqueeze(-1) * Y
        g_ell = -ell * dell * coeff.sum(dim=(1, 2))
        return {
            px + "X_qkv": gX,
            px + "Y_qkv": gY,
            px + "q_qkv": gq,
            px + "s_qkv": gs,
            px + "ell_qkv": g_ell,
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

        W_qkv_bf = self._materialize_qkv_bf16(l_idx)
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
            l_idx, H_in, rstd1, x_pad, xn_g, W_qkv_bf, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs.to(t.bfloat16), phs_ge, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi.to(t.bfloat16), phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu.to(t.bfloat16),
        )
        return H_out, dH_dir, head_grads, nll_t, cache

    def _bwd_layer(self, dH_out: t.Tensor, cache: tuple, st: dict, advance_rtrl: bool, need_weight_grads: bool):
        (
            l_idx, H_in, rstd1, x_pad_g, xn_g, W_qkv_bf, beta,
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
            g_blk.update(self._grad_3d_qkv_from_dW(l_idx, g_qkv))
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
# 2. Modes 3a & 3b: `R29-1B` 3D Elastic Green-Ridge Anchor-Space RTRL CUDAGraph Organism
# ======================================================================================
class SongRyeonR29ElasticGreenAnchor93MOrganism(B28.SongRyeonR28All8LayerDualSketchOrganism):
    """
    Implants **Theorem R29-1B (3D Elastic Membrane Green-Anchor + Geodesic Fold Ridge & Matrix-Free Anchor-Space RTRL)**
    across ALL 8 LAYERS (`L0..L7`) of the `8L, d=1024, H=16, dk=64, B=1, W=64` organism inside `torch.cuda.CUDAGraph`:
      - Replaces `W_qkv [3072, 1024]` (`25.17M` dense params) with `P_qkv [3k, k]` + Geodesic Ridge `g12_qkv [2, 3, 1024]`
        (`k = 128`: `442,368` QKV params across 8 layers; `k = 64`: `147,456` QKV params across 8 layers, `100%` full rank `1024`!).
      - NEVER materializes `1024 x 1024` `Wq, Wk, Wv` or `gWq, gWk, gWv` matrices!
      - Deterministically compresses BOTH:
          * `Wv` forward RTRL trace `Z`: `1024 -> k` (`48.0 MiB -> 6.0 MiB` at `k=128`; `3.0 MiB` at `k=64`, `0` sketch variance!)
            + exact `1D` `BF16` geodesic ridge trace `Z_rg` (`6.0 MiB` across all 8 layers), AND
          * All-8-Layer `Wk` forward RTRL trace `Ek`: `1024 -> k` (`192.0 MiB -> 24.0 MiB` at `k=128`; `12.0 MiB` at `k=64`!)
            + exact `1D` `BF16` geodesic ridge trace `Ek_rg` (`6.0 MiB` across all 8 layers, `0` `U_A` sketch variance!).
    """

    def __init__(self, spec: E23.ScaleSpec, device: t.device, seed: int = 11, k_anchor: int = 128):
        super().__init__(spec, device, seed=seed, rtrl_mode="r28_all8_dualsketch_2x4")
        self.k_anchor = k_anchor
        self.dual_mL, self.dual_mA = 2, 4
        target_std = 1.0 / math.sqrt(float(self.d))

        G_f32, self.green_meta = V29.build_discrete_green_propagator(self.d, k_anchor, device=device, dtype=t.float32)
        self.G_f32 = G_f32.contiguous()
        self.G_bf16 = G_f32.to(t.bfloat16).contiguous()

        base_2d = 2.0e-4 * (512.0 / float(self.d))
        p_mult = min(2.6, math.sqrt(0.55 * float(self.d) / float(k_anchor)))
        g_mult = 2.4

        for l_idx in range(self.D):
            px = f"L{l_idx}."
            del self.params[px + "W_qkv"]
            del self.m_lion[px + "W_qkv"]
            del self.lrs_and_meta[px + "W_qkv"]

            Ps, g1s, g2s = [], [], []
            for off in (101, 202, 303):
                p1b = V29.init_elastic_green_ridge_params(
                    self.d, self.d, k_anchor, k_anchor, seed * 100 + l_idx * 17 + off, device, t.float32, target_std=target_std, include_ridge=True
                )
                Ps.append(p1b["P"])
                g1s.append(p1b["g1"])
                g2s.append(p1b["g2"])

            P_qkv = t.cat(Ps, dim=0).to(t.bfloat16).contiguous()                            # (3k, k) BF16
            g12_qkv = t.stack([t.stack(g1s, dim=0), t.stack(g2s, dim=0)], dim=0).to(t.bfloat16).contiguous()  # (2, 3, d) BF16

            self.params[px + "P_qkv"] = P_qkv
            self.params[px + "g12_qkv"] = g12_qkv
            self.m_lion[px + "P_qkv"] = t.zeros_like(P_qkv, dtype=t.bfloat16)
            self.m_lion[px + "g12_qkv"] = t.zeros_like(g12_qkv, dtype=t.bfloat16)
            self.lrs_and_meta[px + "P_qkv"] = (base_2d * p_mult, 0.02, 2.5 * math.sqrt(float(P_qkv.numel()) / 192.0))
            self.lrs_and_meta[px + "g12_qkv"] = (base_2d * g_mult, 0.02, 2.5 * math.sqrt(float(g12_qkv.numel()) / 192.0))

        gc.collect()
        t.cuda.empty_cache()
        self.num_parameters = sum(p.numel() for p in self.params.values())
        self.qkv_core_parameters = sum(
            p.numel() for k, p in self.params.items() if k.endswith(("P_qkv", "g12_qkv"))
        )

    def init_stream_state(self, B: int = 1, with_rtrl: bool = True) -> dict:
        if not with_rtrl:
            return super().init_stream_state(B=B, with_rtrl=False)

        m_g = 4
        m_L, m_A = self.dual_mL, self.dual_mA
        k = self.k_anchor
        G_re_h = self.G_f32[: self.h_re * self.dk].view(self.h_re, self.dk, k)   # (8, 64, k)
        G_cp_h = self.G_f32[self.h_re * self.dk :].view(self.h_cp, self.dk, k)   # (8, 64, k)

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
            # Precompute `GU_A[u, h*r] = sum_a G[(h,a), u] * Uk_A[0, h, r, a]` -> shape `(k, Hs * m_A)` (`0` runtime `1024` GEMM!):
            GUk_re = t.einsum("hau,hra->uhr", G_re_h, UkA_re[0]).reshape(k, self.h_re * m_A).contiguous()
            GUk_cp = t.einsum("hau,hra->uhr", G_cp_h, UkA_cp[0]).reshape(k, self.h_cp * m_A).contiguous()

            st["rtrl_re"].append({
                "Z_anc": t.zeros(B, self.h_re, k, self.dk, device=self.device, dtype=t.float32),
                "Z_rg_re": t.zeros(B, self.h_re, 2 * self.dk, self.dk, device=self.device, dtype=t.bfloat16),
                "U_g": U_gr,
                "EWb": t.zeros(B, self.h_re, m_g, self.d, self.dk, device=self.device, dtype=t.float32),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device, dtype=t.float32),
                "Uk_L": UkL_re,
                "Uk_A": UkA_re,
                "U_GUk": GUk_re,
                "Ek_anc_re": t.zeros(B, self.h_re, m_A, k, m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_rg_re": t.zeros(B, self.h_re, 2 * self.dk * m_L, self.dk, device=self.device, dtype=t.bfloat16),
            })
            st["rtrl_cp"].append({
                "Z_anc": t.zeros(B, self.h_cp, k, self.dk, device=self.device, dtype=t.complex64),
                "Z_rg_re": t.zeros(B, self.h_cp, 2 * self.dk, self.dk, device=self.device, dtype=t.bfloat16),
                "Z_rg_im": t.zeros(B, self.h_cp, 2 * self.dk, self.dk, device=self.device, dtype=t.bfloat16),
                "U_g": U_gc,
                "EWb": t.zeros(B, self.h_cp, m_g, self.d, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
                "Uk_L": UkL_cp,
                "Uk_A": UkA_cp,
                "U_GUk": GUk_cp,
                "Ek_anc_re": t.zeros(B, self.h_cp, m_A, k, m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_anc_im": t.zeros(B, self.h_cp, m_A, k, m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_rg_re": t.zeros(B, self.h_cp, 2 * self.dk * m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_rg_im": t.zeros(B, self.h_cp, 2 * self.dk * m_L, self.dk, device=self.device, dtype=t.bfloat16),
            })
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

        # Matrix-free Green-Anchor + Geodesic Fold Ridge QKV projection (`0` `1024 x 1024` matrix!):
        x_anc_g = xn_g @ self.G_bf16                                                  # (B, L, k) BF16
        u_qkv_g = (x_anc_g @ p[px + "P_qkv"].T).view(B * L * 3, k)                    # (B*L*3, k) BF16
        qkv_green = (u_qkv_g @ self.G_bf16.T).view(B, L, 3, self.d)                   # (B, L, 3, d) BF16
        xn_roll_g = t.roll(xn_g, shifts=1, dims=-1)
        g12 = p[px + "g12_qkv"]                                                       # (2, 3, d) BF16
        qkv_f = (qkv_green + xn_g.unsqueeze(2) * g12[0].view(1, 1, 3, self.d) + xn_roll_g.unsqueeze(2) * g12[1].view(1, 1, 3, self.d)).float()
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
            l_idx, H_in, rstd1, x_pad, xn_g, xn_roll_g, x_anc_g, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs.to(t.bfloat16), phs_ge, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi.to(t.bfloat16), phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu.to(t.bfloat16),
        )
        return H_out, dH_dir, head_grads, nll_t, cache

    def _anchor_space_bwd_and_rtrl(
        self, is_cplx: bool, G_R: t.Tensor, cb: tuple, xn_f: t.Tensor, x12_h_bf: t.Tensor, x_anc_bf: t.Tensor,
        tK: t.Tensor, nK: t.Tensor, uK: t.Tensor, rot: t.Tensor | None, r_st: dict, advance_rtrl: bool
    ):
        """
        100% Matrix-Free Anchor-Space WY Backward + Forward RTRL (`Z_anc` in `k`, `Ek_anc` in `k`,
        and fused `BF16` cuBLAS `bmm` Geodesic Ridge traces `Z_rg` & `Ek_rg`!).
        """
        (S_prev_all, Ka, Qa, ba, _, nu_h, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        dtype = G_R.dtype
        B, Hs, _, C, dk = Ka.shape
        L = C
        k = self.k_anchor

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
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)                     # (B, Hs, 1, C, dk)
        eye_dk = t.eye(dk, device=self.device, dtype=dtype)
        A_suf = (lam_C * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)

        # ------------------------------------------------------------------
        # 1. Anchor-Space `Wv` RTRL (`Z_anc` [B, Hs, k, dk] + `Z_rg` [B, Hs, 2*dk, dk])
        # ------------------------------------------------------------------
        Z_anc_p = r_st["Z_anc"]
        cross["Mv_anc"] = t.matmul(GS_0, Z_anc_p.conj().transpose(-1, -2)).real.sum(0).reshape(Hs * dk, k) if is_cplx else t.matmul(GS_0, Z_anc_p.transpose(-1, -2)).sum(0).reshape(Hs * dk, k)

        x_anc_f_t = x_anc_bf.float().transpose(1, 2)                                   # (B, k, L)
        x_anc_bf_t = x_anc_bf.transpose(1, 2).contiguous()                             # (B, k, L) BF16
        # `x12_h_bf` has shape `(Hs, 2 * dk_a, L)` in BF16!
        if is_cplx:
            GS0_r_bf = GS_0.real.reshape(BH, 1, dk, dk).expand(BH, 2, dk, dk).reshape(BH, 2 * dk, dk).to(t.bfloat16)
            GS0_i_bf = GS_0.imag.reshape(BH, 1, dk, dk).expand(BH, 2, dk, dk).reshape(BH, 2 * dk, dk).to(t.bfloat16)
            gg_v = ((GS0_r_bf * r_st["Z_rg_re"][0] + GS0_i_bf * r_st["Z_rg_im"][0]).float().sum(dim=-1)).view(Hs, 2, dk).permute(1, 0, 2).reshape(2, Hs * dk)
            cross["gg12_v"] = gg_v

            Wr = t.view_as_real(W_eff.squeeze(2).permute(0, 2, 1, 3).contiguous()).reshape(B, L, Hs * dk * 2)
            dZ_anc = t.view_as_complex(t.bmm(x_anc_f_t, Wr).view(B, k, Hs, dk, 2).permute(0, 2, 1, 3, 4).contiguous())
            r_st["Z_anc"].copy_(t.matmul(Z_anc_p, A_suf) + dZ_anc)

            We_r_bf = W_eff.squeeze(2).real.reshape(BH, L, dk).to(t.bfloat16)
            We_i_bf = W_eff.squeeze(2).imag.reshape(BH, L, dk).to(t.bfloat16)
            Ar_bf = A_suf.real.reshape(BH, dk, dk).to(t.bfloat16)
            Ai_bf = A_suf.imag.reshape(BH, dk, dk).to(t.bfloat16)
            Zr_v = r_st["Z_rg_re"].view(BH, 2 * dk, dk)
            Zi_v = r_st["Z_rg_im"].view(BH, 2 * dk, dk)
            new_Zr = t.bmm(Zr_v, Ar_bf) - t.bmm(Zi_v, Ai_bf) + t.bmm(x12_h_bf, We_r_bf)
            new_Zi = t.bmm(Zr_v, Ai_bf) + t.bmm(Zi_v, Ar_bf) + t.bmm(x12_h_bf, We_i_bf)
            r_st["Z_rg_re"].copy_(new_Zr.view(B, Hs, 2 * dk, dk))
            r_st["Z_rg_im"].copy_(new_Zi.view(B, Hs, 2 * dk, dk))
        else:
            GS0_bf = GS_0.reshape(BH, 1, dk, dk).expand(BH, 2, dk, dk).reshape(BH, 2 * dk, dk).to(t.bfloat16)
            gg_v = (GS0_bf * r_st["Z_rg_re"][0]).float().sum(dim=-1).view(Hs, 2, dk).permute(1, 0, 2).reshape(2, Hs * dk)
            cross["gg12_v"] = gg_v

            Wr = W_eff.squeeze(2).permute(0, 2, 1, 3).reshape(B, L, Hs * dk)
            dZ_anc = t.bmm(x_anc_f_t, Wr).view(B, k, Hs, dk).permute(0, 2, 1, 3).contiguous()
            r_st["Z_anc"].copy_(t.matmul(Z_anc_p, A_suf) + dZ_anc)

            We_bf = W_eff.squeeze(2).reshape(BH, L, dk).to(t.bfloat16)
            Ar_bf = A_suf.reshape(BH, dk, dk).to(t.bfloat16)
            Zr_v = r_st["Z_rg_re"].view(BH, 2 * dk, dk)
            r_st["Z_rg_re"].copy_((t.bmm(Zr_v, Ar_bf) + t.bmm(x12_h_bf, We_bf)).view(B, Hs, 2 * dk, dk))

        # ------------------------------------------------------------------
        # 2. Gate RTRL (`m_g = 4`, identical to `R28-B`)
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
        # 3. Anchor-Space All-8-Layer Key RTRL (`Ek_anc` in `k` + Exact `1D` `Ek_rg`!)
        # ------------------------------------------------------------------
        UkL_f = r_st["Uk_L"]
        UkA_f = r_st["Uk_A"]
        UkL = UkL_f.to(dtype)
        m_L, m_A = UkL_f.shape[2], UkA_f.shape[2]

        Gk = t.matmul(UkL, GS_0)                                           # (B, Hs, m_L, dk)
        Ek_re = r_st["Ek_anc_re"]                                          # (B, Hs, m_A, k, m_L, dk) BF16
        Ekrg_re = r_st["Ek_rg_re"]                                         # (B, Hs, 2*dk*m_L, dk) BF16
        if is_cplx:
            Ek_im = r_st["Ek_anc_im"]
            Ekrg_im = r_st["Ek_rg_im"]
            Gk_re_bf = Gk.real.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            Gk_im_bf = Gk.imag.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            Mk_r = (
                t.bmm(Ek_re.view(BH, m_A * k, m_L * dk), Gk_re_bf)
                + t.bmm(Ek_im.view(BH, m_A * k, m_L * dk), Gk_im_bf)
            ).float().view(Hs * m_A, k)
            gg_k = (
                t.bmm(Ekrg_re.view(BH, 2 * dk, m_L * dk), Gk_re_bf)
                + t.bmm(Ekrg_im.view(BH, 2 * dk, m_L * dk), Gk_im_bf)
            ).float().view(Hs, 2, dk).permute(1, 0, 2).reshape(2, Hs * dk)
        else:
            Gk_bf = Gk.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            Mk_r = t.bmm(Ek_re.view(BH, m_A * k, m_L * dk), Gk_bf).float().view(Hs * m_A, k)
            gg_k = t.bmm(Ekrg_re.view(BH, 2 * dk, m_L * dk), Gk_bf).float().view(Hs, 2, dk).permute(1, 0, 2).reshape(2, Hs * dk)

        # Direct `(k, Hs*m_A) @ (Hs*m_A, k)` -> `(k, k)` `gPk_cross` (`0` `1024` matrix!):
        cross["gPk_part"] = r_st["U_GUk"] @ Mk_r
        cross["gg12_k"] = gg_k

        # Rank-factored `Omega_dual` for `Ek_anc`:
        s_a_f = ((1.0 - tK * tK) / nK)                                     # (B, Hs, L, dk)
        v_A = UkA_f.unsqueeze(2) * s_a_f.unsqueeze(3)
        gamma_A = (v_A * uK.unsqueeze(3)).sum(dim=-1, keepdim=True)
        w_A = (v_A - gamma_A * uK.unsqueeze(3)).to(dtype)

        S_tk = t.matmul(UkL.unsqueeze(2), S_prev_all)
        U_tk = t.matmul(U_err_all, UkL.transpose(-1, -2).unsqueeze(2))
        P_k = (
            lam_pow1.unsqueeze(-1) * S_tk.unsqueeze(3)
            + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, 1, C, m_L * dk)).view(B, Hs, 1, C, m_L, dk)
        ).squeeze(2)                                                       # (B, Hs, L, m_L, dk_a)
        U_tk_s = U_tk.squeeze(2)                                           # (B, Hs, L, m_L)
        W_eff_s = W_eff.squeeze(2)                                         # (B, Hs, L, dk_j)
        R_prop_s = (ba_col.unsqueeze(-1) * A_t_end).squeeze(2)             # (B, Hs, L, dk_a, dk_j)

        if is_cplx and rot is not None:
            wA_plus = w_A * rot.unsqueeze(3)
            wA_minus = w_A * rot.conj().unsqueeze(3)
        else:
            wA_plus = w_A
            wA_minus = w_A

        C_plus = t.matmul(wA_plus, P_k.transpose(-1, -2))
        C_minus = t.matmul(wA_minus, R_prop_s)
        Omega_dual = (-C_plus.unsqueeze(-1) * W_eff_s.unsqueeze(3).unsqueeze(4)) + (
            C_minus.unsqueeze(4) * U_tk_s.unsqueeze(3).unsqueeze(-1)
        )

        # Advance `Ek_anc` in `k_anchor` space (`8x` or `16x` smaller `bmm`!):
        M_rows = m_A * k * m_L
        if is_cplx:
            Omd_re_bf = Omega_dual.real.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            Omd_im_bf = Omega_dual.imag.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEk_re = t.bmm(x_anc_bf_t, Omd_re_bf).view(B, k, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            dEk_im = t.bmm(x_anc_bf_t, Omd_im_bf).view(B, k, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)

            Ere_v = Ek_re.view(BH, M_rows, dk)
            Eim_v = Ek_im.view(BH, M_rows, dk)
            Ek_re.copy_((t.bmm(Ere_v, Ar_bf) - t.bmm(Eim_v, Ai_bf)).view(B, Hs, m_A, k, m_L, dk) + dEk_re)
            Ek_im.copy_((t.bmm(Ere_v, Ai_bf) + t.bmm(Eim_v, Ar_bf)).view(B, Hs, m_A, k, m_L, dk) + dEk_im)
        else:
            Omd_bf = Omega_dual.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEk_re = t.bmm(x_anc_bf_t, Omd_bf).view(B, k, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            Ek_re.copy_(t.bmm(Ek_re.view(BH, M_rows, dk), Ar_bf).view(B, Hs, m_A, k, m_L, dk) + dEk_re)

        # Advance Exact `1D` Geodesic Ridge Key Trace `Ek_rg` (`0` `U_A` sketch variance, 3 fused `BF16` `bmm`s!):
        # c12[h, 2, a, t] = x12_h_bf[h, 2*a, t] * s_a_f[0, h, t, a]
        sa_t = s_a_f[0].transpose(1, 2).unsqueeze(1).to(t.bfloat16)        # (Hs, 1, dk_a, L)
        uK_t = uK[0].transpose(1, 2).to(t.bfloat16)                        # (Hs, dk_a, L)
        c12 = x12_h_bf.view(Hs, 2, dk, L) * sa_t                           # (Hs, 2, dk_a, L) BF16
        c12_uK = (c12 * uK_t.unsqueeze(1)).reshape(Hs, 2 * dk, L)          # (Hs, 2*dk_a, L) BF16

        if is_cplx and rot is not None:
            uK_rho = (uK.to(dtype) * rot)                                  # (1, Hs, L, dk_a)
            uK_rhoc = (uK.to(dtype) * rot.conj())
            uPsi = -(uK_rho.unsqueeze(3) * P_k).sum(-1).unsqueeze(-1) * W_eff_s.unsqueeze(3) + U_tk_s.unsqueeze(-1) * t.matmul(uK_rhoc.unsqueeze(3), R_prop_s)
            uPsi_r = uPsi[0].real.reshape(Hs, L, m_L * dk).to(t.bfloat16)
            uPsi_i = uPsi[0].imag.reshape(Hs, L, m_L * dk).to(t.bfloat16)
            t3_r = -t.bmm(c12_uK, uPsi_r).view(Hs, 2 * dk, m_L, dk).reshape(Hs, 2 * dk * m_L, dk)
            t3_i = -t.bmm(c12_uK, uPsi_i).view(Hs, 2 * dk, m_L, dk).reshape(Hs, 2 * dk * m_L, dk)

            rho_P = (rot[0].unsqueeze(2) * P_k[0]).permute(0, 3, 2, 1)     # (Hs, dk_a, m_L, L) complex
            rP_r = (c12.unsqueeze(3) * rho_P.real.to(t.bfloat16).unsqueeze(1)).reshape(Hs, 2 * dk * m_L, L)
            rP_i = (c12.unsqueeze(3) * rho_P.imag.to(t.bfloat16).unsqueeze(1)).reshape(Hs, 2 * dk * m_L, L)
            t1_r = -(t.bmm(rP_r, We_r_bf) - t.bmm(rP_i, We_i_bf))
            t1_i = -(t.bmm(rP_r, We_i_bf) + t.bmm(rP_i, We_r_bf))

            rhoc_U = (rot[0].conj().unsqueeze(2) * U_tk_s[0].unsqueeze(-1)).permute(0, 3, 2, 1)  # (Hs, dk_a, m_L, L)
            cU_r = (c12.unsqueeze(3) * rhoc_U.real.to(t.bfloat16).unsqueeze(1)).permute(0, 2, 1, 3, 4).reshape(Hs * dk, 2 * m_L, L)
            cU_i = (c12.unsqueeze(3) * rhoc_U.imag.to(t.bfloat16).unsqueeze(1)).permute(0, 2, 1, 3, 4).reshape(Hs * dk, 2 * m_L, L)
            Rp_r = R_prop_s[0].real.permute(0, 2, 1, 3).reshape(Hs * dk, L, dk).to(t.bfloat16)
            Rp_i = R_prop_s[0].imag.permute(0, 2, 1, 3).reshape(Hs * dk, L, dk).to(t.bfloat16)
            t2_r = (t.bmm(cU_r, Rp_r) - t.bmm(cU_i, Rp_i)).view(Hs, dk, 2, m_L, dk).permute(0, 2, 1, 3, 4).reshape(Hs, 2 * dk * m_L, dk)
            t2_i = (t.bmm(cU_r, Rp_i) + t.bmm(cU_i, Rp_r)).view(Hs, dk, 2, m_L, dk).permute(0, 2, 1, 3, 4).reshape(Hs, 2 * dk * m_L, dk)

            Ekr_v = Ekrg_re.view(BH, 2 * dk * m_L, dk)
            Eki_v = Ekrg_im.view(BH, 2 * dk * m_L, dk)
            Ekrg_re.copy_((t.bmm(Ekr_v, Ar_bf) - t.bmm(Eki_v, Ai_bf) + t1_r + t2_r + t3_r).view(B, Hs, 2 * dk * m_L, dk))
            Ekrg_im.copy_((t.bmm(Ekr_v, Ai_bf) + t.bmm(Eki_v, Ar_bf) + t1_i + t2_i + t3_i).view(B, Hs, 2 * dk * m_L, dk))
        else:
            uPsi = -(uK.unsqueeze(3) * P_k).sum(-1).unsqueeze(-1) * W_eff_s.unsqueeze(3) + U_tk_s.unsqueeze(-1) * t.matmul(uK.unsqueeze(3), R_prop_s)
            uPsi_bf = uPsi[0].reshape(Hs, L, m_L * dk).to(t.bfloat16)
            t3_r = -t.bmm(c12_uK, uPsi_bf).view(Hs, 2 * dk, m_L, dk).reshape(Hs, 2 * dk * m_L, dk)

            Pk_bf = P_k[0].permute(0, 3, 2, 1).to(t.bfloat16)              # (Hs, dk_a, m_L, L)
            rP = (c12.unsqueeze(3) * Pk_bf.unsqueeze(1)).reshape(Hs, 2 * dk * m_L, L)
            t1_r = -t.bmm(rP, We_bf)

            Utk_bf = U_tk_s[0].transpose(1, 2).to(t.bfloat16)              # (Hs, m_L, L)
            cU = (c12.unsqueeze(3) * Utk_bf.view(Hs, 1, 1, m_L, L)).permute(0, 2, 1, 3, 4).reshape(Hs * dk, 2 * m_L, L)
            Rp_bf = R_prop_s[0].permute(0, 2, 1, 3).reshape(Hs * dk, L, dk).to(t.bfloat16)
            t2_r = t.bmm(cU, Rp_bf).view(Hs, dk, 2, m_L, dk).permute(0, 2, 1, 3, 4).reshape(Hs, 2 * dk * m_L, dk)

            Ekr_v = Ekrg_re.view(BH, 2 * dk * m_L, dk)
            Ekrg_re.copy_((t.bmm(Ekr_v, Ar_bf) + t1_r + t2_r + t3_r).view(B, Hs, 2 * dk * m_L, dk))

        return dKa, dVa, dQa, dBeta_raw, cross

    def _bwd_layer(self, dH_out: t.Tensor, cache: tuple, st: dict, advance_rtrl: bool, need_weight_grads: bool):
        (
            l_idx, H_in, rstd1, x_pad_g, xn_g, xn_roll_g, x_anc_g, beta,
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
        if advance_rtrl:
            # Pack `[xn_g; xn_roll_g]` into `(H, 2*dk, L)` BF16 once for both real & complex heads:
            x12_all = t.stack([xn_g[0].view(L, self.H, self.dk), xn_roll_g[0].view(L, self.H, self.dk)], dim=2).permute(1, 2, 3, 0).reshape(self.H, 2 * self.dk, L).contiguous()
            x12_re_bf = x12_all[: self.h_re]
            x12_cp_bf = x12_all[self.h_re :]
        else:
            x12_re_bf = xn_g
            x12_cp_bf = xn_g

        dK_re, dV_re, dQ_re, dB_raw_re, cr_re = self._anchor_space_bwd_and_rtrl(
            False, dR_re, cache_re, xn_f, x12_re_bf, x_anc_g, tK_re, nK_re, K_re, None, st["rtrl_re"][l_idx], advance_rtrl
        )
        dK_cp, dV_cp, dQ_cp, dB_raw_cp, cr_cp = self._anchor_space_bwd_and_rtrl(
            True, G_zeta, cache_cp, xn_f, x12_cp_bf, x_anc_g, tK_cp, nK_cp, uK_cp, rot_in, st["rtrl_cp"][l_idx], advance_rtrl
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
        dQKV_3 = t.stack([dQr_g, dKr_g, dVr_g], dim=2)                             # (B, L, 3, d) BF16

        # Project all 3 of `(dQr, dKr, dVr)` into Green anchor space in 1 single GEMM:
        dU_qkv = (dQKV_3.view(B * L * 3, self.d) @ self.G_bf16).view(B * L, 3 * k)  # (B*L, 3k) BF16

        phs_mask = phs_ge.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3).float()
        th_phs_f = th_phs_g.float()
        d_phs_raw = (phs_mask * ((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs_f * th_phs_f) * self.phi_bound
        dPP_g = t.cat([d_phs_raw.to(t.bfloat16), d_phi_pre.to(t.bfloat16)], dim=-1)
        dBeta_f = t.cat([dB_raw_re, dB_raw_cp], dim=1).permute(0, 2, 1)
        dBeta_g = dBeta_f.to(t.bfloat16)

        if need_weight_grads:
            g_P = (dU_qkv.T @ x_anc_g.view(B * L, k)).float()                      # (3k, k) FP32
            dQKV_f = dQKV_3.float()
            gg1 = (dQKV_f * xn_f.unsqueeze(2)).sum(dim=(0, 1))                     # (3, d)
            gg2 = (dQKV_f * xn_roll_g.float().unsqueeze(2)).sum(dim=(0, 1))        # (3, d)
            g_g12 = t.stack([gg1, gg2], dim=0)                                     # (2, 3, d)

            if advance_rtrl:
                # Add Anchor-Space cross-window RTRL credit directly onto `(P_k, P_v)` and `(g12_k, g12_v)`:
                g_P[k : 2 * k].add_(cr_re["gPk_part"] + cr_cp["gPk_part"])
                Mv_full = t.cat([cr_re["Mv_anc"], cr_cp["Mv_anc"]], dim=0)         # (1024, k)
                g_P[2 * k : 3 * k].add_(self.G_f32.T @ Mv_full)

                g_g12[:, 1, :].add_(t.cat([cr_re["gg12_k"], cr_cp["gg12_k"]], dim=-1))
                g_g12[:, 2, :].add_(t.cat([cr_re["gg12_v"], cr_cp["gg12_v"]], dim=-1))

            g_blk[px + "P_qkv"] = g_P
            g_blk[px + "g12_qkv"] = g_g12

            xn2 = xn_g.reshape(-1, self.d)
            g_blk[px + "W_pp"] = (dPP_g.reshape(-1, 2 * self.d_cp).T @ xn2).float()
            g_wb = (dBeta_g.reshape(-1, self.H).T @ xn2).float()
            g_bb = dBeta_f.reshape(-1, self.H).sum(0)
            if advance_rtrl:
                g_wb.add_(t.cat([cr_re["gWb"], cr_cp["gWb"]], dim=0))
                g_bb.add_(t.cat([cr_re["gbb"], cr_cp["gbb"]], dim=0))
            g_blk[px + "Wbeta"] = g_wb
            g_blk[px + "bbeta"] = g_bb

        # Matrix-free input gradient `dxn` across `P_qkv`, Geodesic Ridge, `W_pp`, and `Wbeta`:
        g12 = p[px + "g12_qkv"]                                                    # (2, 3, d) BF16
        dx_anc = dU_qkv @ p[px + "P_qkv"]                                          # (B*L, k) BF16
        dxn_green = (dx_anc @ self.G_bf16.T).view(B, L, self.d)
        dxn_rg1 = (dQKV_3 * g12[0].view(1, 1, 3, self.d)).sum(dim=2)
        dxn_rg2 = t.roll((dQKV_3 * g12[1].view(1, 1, 3, self.d)).sum(dim=2), shifts=-1, dims=-1)
        dxn = (dxn_green + dxn_rg1 + dxn_rg2 + dPP_g @ p[px + "W_pp"] + dBeta_g @ p[px + "Wbeta"]).float()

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
# 3. Track-2 Analog Resistive / Memristive Mesh (`28nm / 65nm RRAM-CMOS`) Physics Ledger
# ======================================================================================
def build_track2_analog_resistive_mesh_physics_ledger(modes_res: dict) -> dict:
    """
    Conservative, no-hype semiconductor physics ledger comparing:
      (A) Measured digital `RTX 5080` FLOPs, power (`Watts`), throughput (`tok/s`), and `mJ/tok` for
          `R28-Dense` vs `R29-1A` (`O(d^2)` 3D distance kernel materialization) vs `R29-1B` (`O(dk)` Green anchor),
      (B) `28nm / 65nm RRAM-CMOS` 2D passive resistive/memristive tension mesh (`R_link = 50 kOhm`, `C_node = 2 fF`,
          `V_dd = 0.8 V`) solving `(G_shunt I + G_link L_mesh) V = I_anchor` physically via Kirchhoff's Current Law
          in `O(1)` RC settling time, including full 8-bit DAC pin-drive and 8-bit SAR ADC boundary conversion costs!
    """
    d = 1024
    k = 128
    L = 64
    D_layers = 8

    # Exact QKV + (Z, Ek) RTRL FLOPs per token across all 8 layers on digital GPU:
    # 1) R28-Dense:
    #    QKV fwd (1x 3d^2) + QKV bwd_1hop_sculpt (1x 3d^2) + QKV bwd_grad (2x 3d^2) = 4 * 3 * d^2 MACs/tok/layer = 24 * d^2 FLOPs
    #    + Z_v & Ek_dual_2x4 RTRL per window (64 tokens) -> amortized per token!
    flops_qkv_dense_per_tok = D_layers * (4 * 2 * 3 * d * d)
    flops_rtrl_dense_per_tok = D_layers * int(
        (2 * d * L * (16 * 64 * 1.5) + 2 * 16 * d * 64 * 64 * 2.5  # Zv
         + 2 * 16 * 4 * d * 2 * 64 * 1.5                            # Ek readout
         + 2 * d * L * (16 * 4 * 2 * 64 * 1.5)                      # Ek injection
         + 2 * 16 * (4 * d * 2) * 64 * 64 * 2.5) / L                # Ek A_suf advance
    )

    # 2) R29-1A (3D Screened-Gravity, M=2, 6 sheets of 1024x1024 per layer materialized per window):
    #    Materializes 6x (1024x1024) distance + rsqrt in fwd (twice per layer in 1-hop? once in fwd, cached for bwd!)
    #    + 6x (1024x1024) K^3 force contraction in bwd (`~38 * 6 * d^2` ops per window = amortized / 64 per token,
    #      CRITICAL BOTTLENECK: 6 * 1024 * 1024 * 4B = 24 MiB non-Tensor-Core FP32 rsqrt/elementwise traffic per layer!).
    flops_3d_kernel_per_tok = D_layers * int((6 * d * d * 42) / L) + flops_qkv_dense_per_tok + flops_rtrl_dense_per_tok

    # 3) R29-1B (3D Elastic Green-Ridge, k=128):
    #    QKV fwd: x@G (d*k) + x_anc@P (3*k^2) + u@G^T (3*k*d) + ridge (6*d) -> 4*d*k + 3*k^2 MACs (vs 3*d^2 = 5.42x reduction!)
    #    Z_anc & Ek_anc RTRL: d=1024 replaced by k=128 -> 8.00x reduction in 2D RTRL trace MACs!
    flops_qkv_1b_per_tok = D_layers * (4 * 2 * (4 * d * k + 3 * k * k + 6 * d))
    flops_rtrl_1b_per_tok = flops_rtrl_dense_per_tok // 8 + D_layers * int((2 * 16 * 128 * 64 * 64 * 4) / L)

    r_dense = modes_res["1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph"]
    r_1a = modes_res["2_R29_1A_3D_ScreenedGravity_All8Layer_CUDAGraph"]
    r_1b_128 = modes_res["3a_R29_1B_3D_ElasticGreenRidge_k128_AnchorRTRL_CUDAGraph"]
    r_1b_64 = modes_res["3b_R29_1B_3D_ElasticGreenRidge_k64_AnchorRTRL_CUDAGraph"]

    # Conservative 28nm / 65nm RRAM-CMOS 2D Passive Resistive Tension Mesh Physics Calculation:
    R_link_ohm = 50_000.0          # 50 kOhm inter-node link resistance (G_link = 20 uS)
    C_node_f = 2.0e-15             # 2 fF parasitic junction + wire capacitance per mesh node
    V_dd = 0.8                     # 0.8 V CMOS/RRAM supply
    V_sig_rms = 0.22               # Conservative linear-regime RMS analog node swing (0.22 V <= 0.8 V)

    tau_hop_sec = R_link_ohm * C_node_f  # 0.10 ns (100 ps) single-link RC time constant
    # On a 32x32 folded 2D resistive sheet (N_nodes = 1024, k = 128 anchor pins -> 2D pin pitch s_2d = sqrt(1024/128) = 2.83 nodes)
    # and on a 1D string mesh (pin pitch s_1d = 1024/128 = 8.0 nodes, shunt ratio tau = 64 -> R_shunt = 3.2 MOhm):
    s_1d = float(d) / float(k)     # 8.0 nodes
    tau_1d = s_1d * s_1d           # 64.0
    eig_min_1d = (1.0 / tau_1d) + (math.pi / s_1d) ** 2       # ~0.1697 (dimensionless Laplacian + shunt smallest pinned eigenvalue)
    tau_mode_1d_ns = (tau_hop_sec * 1e9) / eig_min_1d          # ~0.589 ns
    t_settle_99p9_1d_ns = 6.908 * tau_mode_1d_ns               # ln(1000) * tau_mode ~ 4.07 ns (0.1% / 10-bit settling!)

    s_2d = math.sqrt(float(d) / float(k))                      # 2.828 nodes on 32x32 2D folded mesh
    eig_min_2d = (1.0 / (s_2d * s_2d)) + 2.0 * ((math.pi / (2.0 * s_2d)) ** 2)
    tau_mode_2d_ns = (tau_hop_sec * 1e9) / eig_min_2d          # ~0.135 ns
    t_settle_99p9_2d_ns = 6.908 * tau_mode_2d_ns               # ~0.93 ns intrinsic RC; ~3.5 ns including CMOS DAC buffer slew!
    t_total_analog_cycle_ns = round(t_settle_99p9_1d_ns + 3.0, 3)  # Conservative ~7.07 ns total cycle including driver bandwidth

    # Pure KCL analog mesh relaxation energy per projection (`N = 1024` nodes):
    # 1) Dynamic capacitive charging: 0.5 * N * C_node * V_sig_rms^2
    e_cap_pj = 0.5 * d * C_node_f * (V_sig_rms ** 2) * 1e12    # ~0.050 pJ!
    # 2) Static Ohmic dissipation in resistive links + shunts during t_total_analog_cycle_ns:
    #    Mean inter-neighbor voltage drop dV ~ V_sig_rms / s_2d ~ 0.078 V across ~2*N links + N shunts:
    p_static_mw = (2.0 * d * ((V_sig_rms / s_2d) ** 2) / R_link_ohm + d * (V_sig_rms ** 2) / (tau_1d * R_link_ohm)) * 1e3
    e_ohmic_pj = p_static_mw * 1e-3 * (t_total_analog_cycle_ns * 1e-9) * 1e12  # ~1.77 pJ!
    e_pure_kcl_mesh_pj = e_cap_pj + e_ohmic_pj

    # MANDATORY NO-HYPE BOUNDARY COST: 8-bit DAC (k=128 anchor pins) + 8-bit SAR ADC (d=1024 neuron readouts)!
    # Conservative 28nm/65nm mixed-signal FoM:
    #   - 8-bit current-steering / R-2R DAC + buffer: ~1.2 pJ per conversion
    #   - 8-bit SAR ADC (`Walden FoM ~ 25 fJ/conv-step` -> `25 fJ * 2^8 = 6.4 pJ` per 8-bit sample!)
    e_dac_per_pin_pj = 1.20
    e_adc_per_out_pj = 6.40
    # Per QKV projection per token: `x -> G^T x` (1024 DACs -> 128 ADCs) + `P_qkv` (128x384 RRAM crossbar: 128 DACs -> 384 ADCs)
    # + `G u_qkv` (3 * 128 DACs -> 3 * 1024 ADCs) + local 2-tap ridge:
    n_dac_convs_per_layer_tok = d + k + 3 * k                  # 1,536 DAC conversions/layer/tok
    n_adc_convs_per_layer_tok = k + 3 * k + 3 * d              # 3,584 SAR ADC conversions/layer/tok
    e_dac_layer_pj = n_dac_convs_per_layer_tok * e_dac_per_pin_pj
    e_adc_layer_pj = n_adc_convs_per_layer_tok * e_adc_per_out_pj
    e_mesh_4ops_layer_pj = 4.0 * e_pure_kcl_mesh_pj + (3 * k * k) * (0.015)  # + RRAM 128x384 array MAC energy

    e_total_mixed_signal_layer_nj = (e_mesh_4ops_layer_pj + e_dac_layer_pj + e_adc_layer_pj) / 1000.0
    # Multiply by 3 passes (fwd + 1-hop sculpt + grad bwd) x 8 layers for full online training QKV boundary budget:
    e_online_qkv_8layer_uj_per_tok = (3.0 * D_layers * e_total_mixed_signal_layer_nj) / 1000.0
    adc_dac_share_pct = 100.0 * (e_dac_layer_pj + e_adc_layer_pj) / (e_mesh_4ops_layer_pj + e_dac_layer_pj + e_adc_layer_pj)

    return {
        "digital_gpu_rtx5080_measured_comparison": {
            "1_R28_Dense_DualSketch_2x4": {
                "qkv_plus_rtrl_flops_per_tok_est": flops_qkv_dense_per_tok + flops_rtrl_dense_per_tok,
                "tok_per_sec": r_dense["tok_per_sec"],
                "mean_watts": r_dense["mean_watts"],
                "gross_mj_per_tok": r_dense["gross_mj_per_tok"],
                "dynamic_mj_per_tok": r_dense["dynamic_mj_per_tok"],
                "peak_vram_mib": r_dense["peak_vram_mib"],
            },
            "2_R29_1A_3D_ScreenedGravity_M2": {
                "qkv_plus_3dkernel_rtrl_flops_per_tok_est": flops_3d_kernel_per_tok,
                "digital_bottleneck_diagnosis": "Materializes six 1024x1024 FP32 pairwise 3D distance/force kernels (24 MiB non-Tensor-Core rsqrt/K^3 traffic) per layer",
                "tok_per_sec": r_1a["tok_per_sec"],
                "mean_watts": r_1a["mean_watts"],
                "gross_mj_per_tok": r_1a["gross_mj_per_tok"],
                "dynamic_mj_per_tok": r_1a["dynamic_mj_per_tok"],
                "peak_vram_mib": r_1a["peak_vram_mib"],
            },
            "3a_R29_1B_3D_ElasticGreenRidge_k128": {
                "qkv_plus_anchor_rtrl_flops_per_tok_est": flops_qkv_1b_per_tok + flops_rtrl_1b_per_tok,
                "qkv_gemm_flop_reduction_vs_dense_x": round(flops_qkv_dense_per_tok / float(flops_qkv_1b_per_tok), 3),
                "tok_per_sec": r_1b_128["tok_per_sec"],
                "speedup_vs_r28_dense_x": round(r_1b_128["tok_per_sec"] / r_dense["tok_per_sec"], 3),
                "speedup_vs_r29_1a_3d_gravity_x": round(r_1b_128["tok_per_sec"] / r_1a["tok_per_sec"], 3),
                "mean_watts": r_1b_128["mean_watts"],
                "gross_mj_per_tok": r_1b_128["gross_mj_per_tok"],
                "dynamic_mj_per_tok": r_1b_128["dynamic_mj_per_tok"],
                "peak_vram_mib": r_1b_128["peak_vram_mib"],
                "vram_saved_vs_r28_dense_mib": round(r_dense["peak_vram_mib"] - r_1b_128["peak_vram_mib"], 2),
            },
            "3b_R29_1B_3D_ElasticGreenRidge_k64": {
                "tok_per_sec": r_1b_64["tok_per_sec"],
                "speedup_vs_r28_dense_x": round(r_1b_64["tok_per_sec"] / r_dense["tok_per_sec"], 3),
                "gross_mj_per_tok": r_1b_64["gross_mj_per_tok"],
                "dynamic_mj_per_tok": r_1b_64["dynamic_mj_per_tok"],
                "peak_vram_mib": r_1b_64["peak_vram_mib"],
                "vram_saved_vs_r28_dense_mib": round(r_dense["peak_vram_mib"] - r_1b_64["peak_vram_mib"], 2),
            },
        },
        "analog_2d_rram_cmos_mesh_kcl_relaxation": {
            "technology_node_assumption": "Conservative 28nm / 65nm RRAM-CMOS passive resistive tension grid",
            "device_parameters": {
                "R_link_kohm": 50.0,
                "C_node_ff": 2.0,
                "V_dd_volts": 0.8,
                "V_sig_rms_volts": V_sig_rms,
                "N_nodes_per_sheet": d,
                "k_anchor_pins": k,
            },
            "o1_rc_settling_latency": {
                "single_hop_rc_ps": round(tau_hop_sec * 1e12, 2),
                "pinned_1d_string_99p9_settling_ns": round(t_settle_99p9_1d_ns, 3),
                "pinned_2d_folded_32x32_99p9_settling_ns": round(t_settle_99p9_2d_ns, 3),
                "conservative_full_cycle_with_dac_driver_ns": t_total_analog_cycle_ns,
                "digital_solver_iterations_required": 0,
            },
            "energy_breakdown_with_mandatory_adc_dac_boundary": {
                "pure_kcl_mesh_capacitive_plus_ohmic_per_op_pj": round(e_pure_kcl_mesh_pj, 4),
                "dac_8bit_conversions_per_layer_tok": n_dac_convs_per_layer_tok,
                "sar_adc_8bit_conversions_per_layer_tok": n_adc_convs_per_layer_tok,
                "dac_drive_energy_per_layer_tok_pj": round(e_dac_layer_pj, 2),
                "sar_adc_readout_energy_per_layer_tok_pj": round(e_adc_layer_pj, 2),
                "total_mixed_signal_qkv_per_layer_tok_nj": round(e_total_mixed_signal_layer_nj, 4),
                "adc_dac_boundary_share_of_total_pct": round(adc_dac_share_pct, 2),
                "full_8layer_online_fwd_bwd_qkv_mixed_signal_uj_per_tok": round(e_online_qkv_8layer_uj_per_tok, 4),
                "honest_engineering_note": (
                    f"8-bit ADC/DAC conversion dominates pure KCL mesh relaxation by >{round((e_dac_layer_pj + e_adc_layer_pj)/max(1e-6, e_mesh_4ops_layer_pj), 1)}x "
                    f"({round(adc_dac_share_pct, 1)}% of mixed-signal QKV energy); even with full ADC/DAC conversion at every layer boundary, "
                    f"8-layer online QKV tension projection consumes ~{round(e_online_qkv_8layer_uj_per_tok, 3)} uJ/tok (< 0.001 mJ/tok)."
                ),
            },
        },
    }


def compute_rtrl_trace_bytes(st: dict, D: int) -> tuple[int, int]:
    """Returns `(total_zv_plus_ek_trace_bytes, key_only_trace_bytes)` across all 8 layers."""
    tot_bytes = 0
    key_bytes = 0
    key_names = ("Mk", "Ek", "Ek_dual_re", "Ek_dual_im", "Ek_anc_re", "Ek_anc_im", "Ek_rg_re", "Ek_rg_im")
    val_names = ("Z", "Z_anc", "Z_rg_re", "Z_rg_im", "EWb", "Ebb")
    for l_i in range(D):
        for side in (st["rtrl_re"][l_i], st["rtrl_cp"][l_i]):
            for kn in key_names:
                if kn in side and side[kn] is not None:
                    nb = side[kn].numel() * side[kn].element_size()
                    key_bytes += nb
                    tot_bytes += nb
            for vn in val_names:
                if vn in side and side[vn] is not None:
                    tot_bytes += side[vn].numel() * side[vn].element_size()
    return tot_bytes, key_bytes


def build_mode_organism(mode_key: str, sp93: E23.ScaleSpec, device: t.device, seed: int = 11):
    if mode_key == "1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph":
        m = B28.SongRyeonR28All8LayerDualSketchOrganism(sp93, device, seed=seed, rtrl_mode="r28_all8_dualsketch_2x4")
        m.qkv_core_parameters = 8 * 3 * 1024 * 1024
        return m
    if mode_key == "2_R29_1A_3D_ScreenedGravity_All8Layer_CUDAGraph":
        return SongRyeonR29ScreenedGravity93MOrganism(sp93, device, seed=seed, M_sheets=2)
    if mode_key == "3a_R29_1B_3D_ElasticGreenRidge_k128_AnchorRTRL_CUDAGraph":
        return SongRyeonR29ElasticGreenAnchor93MOrganism(sp93, device, seed=seed, k_anchor=128)
    if mode_key == "3b_R29_1B_3D_ElasticGreenRidge_k64_AnchorRTRL_CUDAGraph":
        return SongRyeonR29ElasticGreenAnchor93MOrganism(sp93, device, seed=seed, k_anchor=64)
    raise ValueError(mode_key)


def reset_stream_state_inplace_(st: dict, D: int) -> None:
    for l_i in range(D):
        st["re"][l_i].zero_()
        st["cp"][l_i].zero_()
        st["conv"][l_i].zero_()
        for side in (st["rtrl_re"][l_i], st["rtrl_cp"][l_i]):
            for k_t, v_t in side.items():
                if k_t == "rho_bar":
                    v_t.fill_(1.0 + 0.0j)
                elif not k_t.startswith("U"):
                    v_t.zero_()


def main():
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

    mode_keys = [
        "1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph",
        "2_R29_1A_3D_ScreenedGravity_All8Layer_CUDAGraph",
        "3a_R29_1B_3D_ElasticGreenRidge_k128_AnchorRTRL_CUDAGraph",
        "3b_R29_1B_3D_ElasticGreenRidge_k64_AnchorRTRL_CUDAGraph",
    ]

    results = {
        "round": "R29B_Camp8_93M_B1_AnchorSpace_RTRL_CUDAGraph_and_Track2_Physics",
        "gpu_name": t.cuda.get_device_name(0),
        "spec": "8L, d=1024, H=16 (8 real + 8 complex), dk=64, B=1, W=64",
        "zero_autograd_enforced": True,
        "idle_watts": round(idle_w, 2),
        "modes_93m_b1_w64": {},
        "enwik8_b1_cudagraph_400step_learning": {},
    }

    # --- Part 1: Steady-State CUDAGraph + 40 Hz NVML Power/Speed/VRAM Benchmark ---
    for mkey in mode_keys:
        t.set_grad_enabled(False)
        gc.collect()
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

        m_e = build_mode_organism(mkey, sp93, device, seed=11)
        st_e = m_e.init_stream_state(1, with_rtrl=True)
        base_live_bytes = t.cuda.memory_allocated(device)
        tot_rtrl_bytes, key_trace_bytes = compute_rtrl_trace_bytes(st_e, m_e.D)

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
        res["rtrl_trace_mib"] = round(tot_rtrl_bytes / (1024**2), 2)
        res["key_rtrl_trace_mib"] = round(key_trace_bytes / (1024**2), 2)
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
    here_dir = Path(__file__).resolve().parent
    enwik_candidates = [
        here_dir / "enwik8.txt",
        here_dir.parent / "r28_camp7" / "enwik8.txt",
        here_dir.parent / "r27_camp6" / "enwik8.txt",
        here_dir.parent / "r22_scaling_law" / "enwik8.txt",
        Path(__file__).resolve().parent.parent / "data_arxiv" / "enwik8.txt",
    ]
    enwik_path = next((p for p in enwik_candidates if p.exists()), enwik_candidates[0])
    raw = np.fromfile(str(enwik_path), dtype=np.uint8, count=30000)

    for mkey in mode_keys:
        t.set_grad_enabled(False)
        gc.collect()
        t.cuda.empty_cache()

        m_warm = build_mode_organism(mkey, sp93, device, seed=11)
        st_warm = m_warm.init_stream_state(1, with_rtrl=True)
        m_warm.train_step_nograd(x_static, y_static, st_warm, nll_buf, 1.0)
        del m_warm, st_warm
        gc.collect()
        t.cuda.empty_cache()

        m_v = build_mode_organism(mkey, sp93, device, seed=11)
        st_v = m_v.init_stream_state(1, with_rtrl=True)
        g_v = t.cuda.CUDAGraph()
        x_static.copy_(t.from_numpy(raw[:64].astype(np.int64)).unsqueeze(0).to(device))
        y_static.copy_(t.from_numpy(raw[1:65].astype(np.int64)).unsqueeze(0).to(device))
        with t.cuda.graph(g_v):
            m_v.train_step_nograd(x_static, y_static, st_v, nll_buf, 1.0)

        # Clean reset into captured graph buffers (`100%` identical R28-B protocol):
        m_ref = build_mode_organism(mkey, sp93, device, seed=11)
        for k_p, v_p in m_ref.params.items():
            m_v.params[k_p].copy_(v_p)
            m_v.m_lion[k_p].zero_()
        del m_ref
        reset_stream_state_inplace_(st_v, m_v.D)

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

    # --- Part 3: Track-2 Analog Resistive Mesh Physics Ledger ---
    results["track2_analog_resistive_mesh_physics_ledger"] = build_track2_analog_resistive_mesh_physics_ledger(
        results["modes_93m_b1_w64"]
    )

    out_file = here_dir / "r29b_93m_b1_anchor_space_rtrl_cudagraph_and_physics.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"=== [R29-B 93M ANCHOR-SPACE RTRL & TRACK-2 PHYSICS COMPLETE] Saved to {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
