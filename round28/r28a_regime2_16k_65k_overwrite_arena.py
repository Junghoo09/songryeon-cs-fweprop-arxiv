"""
SongRyeon Round 28A (Camp 7) — `Regime II` (`Delta = 4,096 / 16,384 / 65,536`) 6-Entity Overwrite Causal Arena
==============================================================================================================
Directly attacks Camp 6 (`v3.5.0`) Limitation #2 (`Regime II` 6-entity multiplexed associative overwrite at
`Delta = 16,384`, where all 8 algorithms in Camp 6 collapsed to `9.9%..15.2%` near `12.5%` chance) on the
**BIT-IDENTICAL** `build_extreme_horizon_stream` generator (`0` hints, `0` resets, `0` replay for online arms,
3 Locked Seeds `101, 102, 103`, identical `B = 64/48` and `train_windows = 880 / 1,650 / 2,800`).

Zero-Confound Causal Decomposition (`2x2` Factorial + `Oja Trap` Control + Equal-Budget Competitor Suite):
  1. `Frozen_Write_TTT_R28`            — `Theorem R28-2` Subtractive Adapter + `AdamW (wd=0.04)`, `Wk,Wv,Wphs,Wbeta` FROZEN; `Wq,Wo` trained (`tests mere retrieval!`)
  2. `Stateful_TBPTT64_R28`            — `Theorem R28-2` Subtractive Adapter + `AdamW (wd=0.04)`, `100%` Autograd within `W=64`, `.detach()` carry (`No Replay`)
  3. `Selective_1D_SSM_RTRL_R28_Iso384`— `Theorem R27-2` Selective 1D Complex SSM upgraded to `N=192` complex = **`384` real state scalars** (exact `384 == 384` state-scalar parity with SongRyeon!) + IDENTICAL `R28-2` Subtractive Adapter + `AdamW (wd=0.04)`, exact `0%`-Autograd RTRL (`No Replay`)
  4. `SongRyeon_R27_Baseline_Ex`       — `2x2` Cell `(Adapt=OFF, WD=0.00)`: exact R27 baseline (`384` state scalars, `H=4, dk=8`)
  5. `SongRyeon_R28_NoAdapt_WD004`     — `2x2` Cell `(Adapt=OFF, WD=0.04)`: isolates `AdamW` synaptic decay without `R28-2` Subtractive Adapter
  6. `SongRyeon_R28_OjaTrap_Control`   — Online Rank-8 Sanger/Oja PCA on centered salient bursts + `WD=0.04` + Exact RTRL (`empirically tests Commander's Oja Trap warning on 3 locked seeds!`)
  7. `SongRyeon_R28_Adapt_WD000`       — `2x2` Cell `(Adapt=ON,  WD=0.00)`: isolates pure `Theorem R28-2` Subtractive Common-Mode Adapter without weight decay
  8. `SongRyeon_R28_DualSketch_4x4`    — `Theorem R28-1` Dual-Sketched Key/Phase RTRL (`m_L=4, m_A=4`, `4x` compressed `Ek/Ephs`) + Exact Diagonal `Ev` + `Theorem R28-2` `(Adapt=ON, WD=0.04)` (`0%` Autograd, `No Replay`)
  9. `SongRyeon_R28_Exact`             — Full-Rank Key/Phase RTRL (`m_L=8, m_A=8`) + Exact Diagonal `Ev` + `Theorem R28-2` `(Adapt=ON, WD=0.04)` (`0%` Autograd, `No Replay`)
 10. `Checkpointing_BPTT_R28`          — `100%` Autograd with `O(Delta)` raw token replay buffer + chunk-64 checkpoints + IDENTICAL `R28-2` Subtractive Adapter + `AdamW (wd=0.04)`

Plus Supplementary Iso-Capacity Diagnostic (`Delta = 16,384`, 3 seeds `101..103`):
  Compares `H=4, dk=8 (384 scalars)` vs `H=4, dk=16 (1,536 scalars, variance-matched init)` against
  `Selective_1D_SSM_RTRL (N=768 complex = 1,536 scalars)` to separate pure state capacity from 2D Householder RTRL!
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt

ROOT = Path(__file__).resolve().parent.parent
for cand in (
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
    "songryeon_r26_camp5",
    "songryeon_r25_camp4",
    "songryeon_r24_camp3",
    "songryeon_r23_camp2_overnight",
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
    "r25_camp4",
    "r24_camp3",
    "r23_camp2_overnight",
    "round27",
    "round26",
    "round25",
    "round24",
    "round23",
    "songryeon_arxiv_private_repo/round27",
    "songryeon_arxiv_private_repo/round26",
    "songryeon_arxiv_private_repo/round25",
    "songryeon_arxiv_private_repo/round24",
    "songryeon_arxiv_private_repo/round23",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r27a_extreme_horizon_credit_arena as A27
import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r28_dual_sketched_key_and_whitening_fp64 as V28


class OnlineOjaTrapAdapter:
    """
    Control Adapter testing Commander Meokbit's `Oja Trap` prediction (`0` labels, online rank-8 Sanger/Oja PCA
    on centered salient events): demonstrates how `16-D` `3.6`-amplitude one-shot nuisance (`lambda = 0.81`)
    hijacks Oja's principal subspace (`lambda_entity = 0.88 >> lambda_class = 0.45`) and destroys class write info!
    """

    def __init__(self, d_x: int, seed: int, device: t.device, rank_k: int = 8):
        self.d_raw = d_x - 1
        self.mu_ev = t.zeros(self.d_raw, device=device)
        self.ev_count = 0.0
        g = t.Generator(device="cpu").manual_seed(seed + 313)
        Q0, _ = t.linalg.qr(t.randn(self.d_raw, rank_k, generator=g))
        self.W_oja = Q0.to(device)

    def adapt_window(self, xw: t.Tensor, update_ema: bool = True) -> t.Tensor:
        xr = xw[..., :-1]
        sc = xw[..., -1:]
        w_ev = (sc * sc) / (sc * sc + 0.10)
        if update_ema:
            w_sum = float(w_ev.sum().item())
            if w_sum > 0.5:
                wf = w_ev.reshape(-1, 1)
                xf = xr.reshape(-1, self.d_raw)
                b_mu = (wf * xf).sum(0) / w_sum
                alpha = min(0.15, w_sum / (self.ev_count + w_sum + 8.0))
                self.mu_ev.lerp_(b_mu.detach(), alpha)
                self.ev_count += w_sum
                xc_f = xf - self.mu_ev.unsqueeze(0)
                y_oja = (wf * xc_f) @ self.W_oja
                self.W_oja.add_(0.04 * (xc_f.T @ y_oja) / w_sum)
                self.W_oja, _ = t.linalg.qr(self.W_oja)
        xc = xr - w_ev * self.mu_ev.view(1, 1, self.d_raw)
        x_proj = (xc @ self.W_oja) @ self.W_oja.T
        x_out = (1.0 - w_ev) * xc + w_ev * x_proj
        return t.cat([x_out, (1.0 - w_ev) * sc], dim=-1)


class SongRyeonR28OverwriteCell:
    """
    `0%`-Autograd Event-Clocked Complex WY Fast-Weight Cell equipped with:
      - `Theorem R28-1`: Dual-Sketched Rank-Factored Key & Phase Forward RTRL (`Ek, Ephs` of shape
        `[B, Hs, m_L, m_A, d_x, dk]`) + Exact Diagonal Nonlinear Value RTRL (`Ev_diag` of shape
        `[B, Hs, dk, d_x, dk]`, `0%` sketch variance and `8x` smaller than R27's `Ev`!).
      - `Theorem R28-2`: Optional `GateSeparatedSubtractiveAdapter` (`adapt_mode = "subtractive"`, `"oja_trap"`, or `"none"`)
        + Decoupled Synaptic Weight Decay (`content_wd` on 2D content matrices `Wq, Wk, Wv, Wphs, Wo`).
    """

    def __init__(
        self,
        d_x: int,
        n_cls: int,
        seed: int,
        device: t.device,
        H: int = 4,
        dk: int = 8,
        m_L: int = 8,
        m_A: int = 8,
        adapt_mode: str = "subtractive",  # "none", "subtractive", "oja_trap"
        content_wd: float = 0.04,
        freeze_write_params: bool = False,
        sketch_var_calib: bool = False,
    ):
        self.d_x, self.n_cls, self.device = d_x, n_cls, device
        self.H, self.h_re, self.h_cp, self.dk = H, H // 2, H - (H // 2), dk
        self.d = self.H * self.dk
        self.d_cp = self.h_cp * self.dk
        self.m_L, self.m_A = min(m_L, dk), min(m_A, dk)
        self.phi_bound = 0.40 * math.pi
        self.content_wd = content_wd
        self.freeze_write_params = freeze_write_params
        self.sketch_var_calib = sketch_var_calib
        self.lr = 6.0e-3

        if adapt_mode == "subtractive":
            self.adapter = V28.GateSeparatedSubtractiveAdapter(d_x, device=device, dtype=t.float32)
        elif adapt_mode == "oja_trap":
            self.adapter = OnlineOjaTrapAdapter(d_x, seed=seed, device=device, rank_k=8)
        elif adapt_mode == "none":
            self.adapter = None
        else:
            raise ValueError(adapt_mode)

        if (H, dk) == (4, 8):
            ref = A27.ExtremeHorizonSongRyeonCell(d_x, n_cls, True, 8, freeze_write_params, seed, device)
            self.params = {k: v.clone() for k, v in ref.params.items()}
            self.nu_re, self.nu_cp = ref.nu_re, ref.nu_cp
        else:
            # Variance-matched wide-slot initialization (`|K^H Q| ~ 1/sqrt(dk)` compensated by `sqrt(dk/8)` on Wo!):
            g = t.Generator(device="cpu").manual_seed(seed)
            sx = 1.0 / math.sqrt(float(d_x))
            sd = math.sqrt(float(dk) / 8.0) / math.sqrt(float(self.d))
            Wb_i = (t.randn(self.H, d_x, generator=g) * (0.25 * sx)).to(device)
            Wb_i[:, -1] = 5.8
            bb_i = t.tensor([-10.5, -11.8, -10.5, -11.8], dtype=t.float32, device=device) if self.H == 4 else t.linspace(-10.5, -11.8, self.H, device=device)
            self.params = {
                "Wq": (t.randn(self.d, d_x, generator=g) * sx).to(device),
                "Wk": (t.randn(self.d, d_x, generator=g) * sx).to(device),
                "Wv": (t.randn(self.d, d_x, generator=g) * (1.25 * sx)).to(device),
                "Wbeta": Wb_i,
                "bbeta": bb_i,
                "Wphs": (t.randn(self.d_cp, d_x, generator=g) * (0.35 * sx)).to(device),
                "Wo": (t.randn(n_cls, self.d + d_x, generator=g) * sd).to(device),
                "bo": t.zeros(n_cls, device=device),
            }
            self.nu_re = t.tensor([-0.06, -0.004], dtype=t.float32, device=device)
            self.nu_cp = t.complex(t.tensor([-0.05, -0.004], device=device), t.tensor([0.12, -0.03], device=device))

        self.m_opt = {k: t.zeros_like(p) for k, p in self.params.items()}
        self.v_opt = {k: t.zeros_like(p) for k, p in self.params.items()}
        self.step_num = 0

    def init_state(self, B: int) -> dict:
        if self.freeze_write_params:
            return {
                "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
                "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            }
        g_re = t.Generator(device="cpu").manual_seed(9101 + self.m_L * 17 + self.m_A)
        g_cp = t.Generator(device="cpu").manual_seed(9202 + self.m_L * 17 + self.m_A)
        UL_re, UA_re = V28.sample_dual_hadamard_sketches(B, self.h_re, self.dk, self.m_L, self.m_A, self.device, t.float32, g_re)
        UL_cp, UA_cp = V28.sample_dual_hadamard_sketches(B, self.h_cp, self.dk, self.m_L, self.m_A, self.device, t.float32, g_cp)
        m_g = min(4, self.dk) if self.m_L < self.dk else self.dk
        Ug_re = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_g, self.device, t.float32)
        Ug_cp = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_g, self.device, t.float32)
        return {
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "rtrl_re": {
                "Z": None,
                "Ev_diag": t.zeros(B, self.h_re, self.dk, self.d_x, self.dk, device=self.device),
                "U_L": UL_re,
                "U_A": UA_re,
                "U_g": Ug_re,
                "Ek": t.zeros(B, self.h_re, self.m_L, self.m_A, self.d_x, self.dk, device=self.device),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_re, m_g, self.d_x, self.dk, device=self.device),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device),
            },
            "rtrl_cp": {
                "Z": None,
                "Ev_diag": t.zeros(B, self.h_cp, self.dk, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "U_L": UL_cp,
                "U_A": UA_cp,
                "U_g": Ug_cp,
                "Ek": t.zeros(B, self.h_cp, self.m_L, self.m_A, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": t.zeros(B, self.h_cp, self.m_L, self.m_A, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "EWb": t.zeros(B, self.h_cp, m_g, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
            },
        }

    def _advance_ev_diag(self, GS_0: t.Tensor, cb: tuple, xc: t.Tensor, tV_s: t.Tensor, r_st: dict) -> t.Tensor:
        (_, Ka, _, ba, _, _, T_inv_all, _, _, _, _), (_, _, lp1, le, lC) = cb
        ic = GS_0.is_complex()
        dt = GS_0.dtype
        B, Hs_c, _, W, dk = Ka.shape
        Ev_p = r_st["Ev_diag"]  # (B, Hs, dk_a, d_x, dk_j)
        gWv_c = t.einsum("bhaj,bhapj->hap", GS_0.conj(), Ev_p).real if ic else t.einsum("bhaj,bhapj->hap", GS_0, Ev_p)
        Ka_c = Ka.conj() if ic else Ka
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba.unsqueeze(-1).to(dt)) * Ka_c)
        A_s = (lC * t.eye(dk, device=self.device, dtype=dt).view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)
        Om_v = (1.0 - tV_s * tV_s).to(dt).unsqueeze(-1) * W_eff.reshape(B, Hs_c, W, dk).unsqueeze(-2)
        if ic:
            Om_r = t.view_as_real(Om_v.reshape(B, Hs_c, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs_c * dk * dk * 2)
            dEv = t.view_as_complex(t.bmm(xc.transpose(1, 2), Om_r).view(B, self.d_x, Hs_c, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        else:
            Om_f = Om_v.reshape(B, Hs_c, W, dk * dk).permute(0, 2, 1, 3).reshape(B, W, Hs_c * dk * dk)
            dEv = t.bmm(xc.transpose(1, 2), Om_f).view(B, self.d_x, Hs_c, dk, dk).permute(0, 2, 3, 1, 4).contiguous()
        r_st["Ev_diag"] = t.matmul(Ev_p.reshape(B, Hs_c, dk * self.d_x, dk), A_s).view(B, Hs_c, dk, self.d_x, dk) + dEv
        return gWv_c

    def _intra_dQ_only(self, G_R: t.Tensor, cb: tuple) -> t.Tensor:
        (S_prev_all, Ka, _, ba, _, _, _, U_err_all, _, _, _), (_, L_causal, lam_pow1, _, _) = cb
        ic = G_R.is_complex()
        dt = G_R.dtype
        B, Hs_c, _, C, dk = Ka.shape
        gRa = G_R.reshape(B, Hs_c, 1, C, dk)
        lp1_c = lam_pow1.conj() if ic else lam_pow1
        Sp_c = S_prev_all.conj() if ic else S_prev_all
        Ue_H = U_err_all.conj().transpose(-1, -2) if ic else U_err_all.transpose(-1, -2)
        causal_m = t.tril(t.ones(C, C, device=self.device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
        g_M = t.matmul(gRa, Ue_H) * causal_m
        g_QKh = g_M * (L_causal.conj() if ic else L_causal) * ba.unsqueeze(-2).to(dt)
        return (lp1_c * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)).reshape(B, Hs_c, C, dk)

    def step_window(self, xw_in: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        xc = self.adapter.adapt_window(xw_in, update_ema=True) if self.adapter is not None else xw_in
        B, W, _ = xc.shape
        C = 64
        p = self.params

        Qr = (xc @ p["Wq"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = (xc @ p["Wk"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        tV = t.tanh((xc @ p["Wv"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3))
        beta = t.sigmoid(xw_in @ p["Wbeta"].T + p["bbeta"]).permute(0, 2, 1)

        th_phs = t.tanh((xc @ p["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
        phs = self.phi_bound * th_phs
        dphi_dz = self.phi_bound * (1.0 - th_phs * th_phs)
        rot = t.polar(t.ones_like(phs), phs)

        tQ_re = t.tanh(Qr[:, : self.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
        tK_re = t.tanh(Kr[:, : self.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
        tV_re = tV[:, : self.h_re]

        tQ_cp = t.tanh(Qr[:, self.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
        tK_cp = t.tanh(Kr[:, self.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
        Q_cp = uQ_cp.to(t.complex64) * rot
        K_cp = uK_cp.to(t.complex64) * rot
        tV_cp = tV[:, self.h_re :]

        b_re, b_cp = beta[:, : self.h_re], beta[:, self.h_re :]
        if train:
            R_re, st["S_re"], cb_re = V27.causal_wy_event_clocked_fwd(K_re, tV_re, Q_re, b_re, b_re, self.nu_re, st["S_re"], C, return_cache=True)
            Z_cp, st["S_cp"], cb_cp = V27.causal_wy_event_clocked_fwd(K_cp, tV_cp.to(t.complex64), Q_cp, b_cp, b_cp, self.nu_cp, st["S_cp"], C, return_cache=True)
        else:
            R_re, st["S_re"] = V27.causal_wy_event_clocked_fwd(K_re, tV_re, Q_re, b_re, b_re, self.nu_re, st["S_re"], C, return_cache=False)
            Z_cp, st["S_cp"] = V27.causal_wy_event_clocked_fwd(K_cp, tV_cp.to(t.complex64), Q_cp, b_cp, b_cp, self.nu_cp, st["S_cp"], C, return_cache=False)

        R_mix = t.cat([R_re, Z_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
        feat = t.cat([R_mix, xc], dim=-1)
        logits = feat @ p["Wo"].T + p["bo"]

        valid = (yw >= 0)
        hits, loss_val = [], 0.0
        if valid.any():
            lv = logits[valid]; yv = yw[valid]
            hits = (lv.argmax(dim=-1) == yv).tolist()
            loss_val = float(F.cross_entropy(lv, yv))
        if not train:
            return hits, loss_val

        dlogits = t.zeros_like(logits)
        if valid.any():
            n_v = float(valid.sum().clamp_min(1))
            probs = F.softmax(logits[valid], dim=-1)
            probs.scatter_add_(-1, yw[valid].unsqueeze(-1), t.full((int(valid.sum()), 1), -1.0, device=self.device))
            dlogits[valid] = probs / n_v

        g_Wo = dlogits.reshape(-1, self.n_cls).T @ feat.reshape(-1, self.d + self.d_x)
        g_bo = dlogits.reshape(-1, self.n_cls).sum(0)
        dR_mix = (dlogits @ p["Wo"][:, : self.d]).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)

        if self.freeze_write_params:
            if valid.any():
                dQ_re = self._intra_dQ_only(dR_mix[:, : self.h_re], cb_re)
                dQ_cp = self._intra_dQ_only(dR_mix[:, self.h_re :].to(t.complex64), cb_cp)
                dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
                duQ_cp = (dQ_cp.conj() * rot).real
                dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
                dQr = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
                self._adamw_step({"Wo": g_Wo, "bo": g_bo, "Wq": dQr.T @ xc.reshape(-1, self.d_x)})
            return hits, loss_val

        intra_re, cross_re = V28.causal_wy_event_clocked_dualsketch_bwd_and_rtrl(
            dR_mix[:, : self.h_re], cb_re, xc, tK_re, nK_re, K_re, None, None,
            st["rtrl_re"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, tV_seq=None
        )
        intra_cp, cross_cp = V28.causal_wy_event_clocked_dualsketch_bwd_and_rtrl(
            dR_mix[:, self.h_re :].to(t.complex64), cb_cp, xc, tK_cp, nK_cp, uK_cp, rot, dphi_dz,
            st["rtrl_cp"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, tV_seq=None
        )
        gWv_re = self._advance_ev_diag(intra_re["GS_0"], cb_re, xc, tV_re, st["rtrl_re"])
        gWv_cp = self._advance_ev_diag(intra_cp["GS_0"], cb_cp, xc, tV_cp, st["rtrl_cp"])

        if valid.any():
            dQ_re, dK_re, dV_re = intra_re["dQa"], intra_re["dKa"], intra_re["dVa"]
            dQ_cp, dK_cp, dV_cp = intra_cp["dQa"], intra_cp["dKa"], intra_cp["dVa"]
            dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
            duQ_cp = (dQ_cp.conj() * rot).real
            dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
            dQr = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)

            dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
            duK_cp = (dK_cp.conj() * rot).real
            dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp
            dKr = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            dVr_raw = (t.cat([dV_re, dV_cp.real], dim=1) * (1.0 - tV * tV)).permute(0, 2, 1, 3).reshape(-1, self.d)
            dB_intra = t.cat([intra_re["dBeta_raw"], intra_cp["dBeta_raw"]], dim=1).permute(0, 2, 1).reshape(-1, self.H)
            dphs = (((dQ_cp.conj() * (1j * Q_cp) + dK_cp.conj() * (1j * K_cp)).real) * dphi_dz).permute(0, 2, 1, 3).reshape(-1, self.d_cp)

            xc2 = xc.reshape(-1, self.d_x)
            xin2 = xw_in.reshape(-1, self.d_x)
            grads = {
                "Wo": g_Wo,
                "bo": g_bo,
                "Wq": dQr.T @ xc2,
                "Wk": dKr.T @ xc2 + t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.d_x),
                "Wv": dVr_raw.T @ xc2 + t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.d_x),
                "Wbeta": dB_intra.T @ xin2 + t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0),
                "bbeta": dB_intra.sum(0) + t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0),
                "Wphs": dphs.T @ xc2 + cross_cp["gWphs"].reshape(self.d_cp, self.d_x),
            }
            self._adamw_step(grads)

        return hits, loss_val

    def _adamw_step(self, grads: dict[str, t.Tensor]) -> None:
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
        content_2d = {"Wq", "Wk", "Wv", "Wphs", "Wo"}
        for k, gr in grads.items():
            gn = gr.norm()
            gr = gr * (3.0 / gn.clamp_min(1e-14)).clamp_max(1.0)
            if self.content_wd > 0.0 and k in content_2d:
                self.params[k].mul_(1.0 - self.lr * self.content_wd)
            self.m_opt[k].mul_(b1).add_(gr, alpha=1.0 - b1)
            if self.sketch_var_calib and k in ("Wk", "Wphs") and (self.m_L < self.dk or self.m_A < self.dk):
                # Denoised second-moment estimator (`m_t^2 / bc1^2`) prevents single-draw Hadamard sketch variance
                # `(dk^2 / (m_L * m_A))` from shrinking Adam's effective step size on Wk/Wphs relative to Wq/Wv/Wo!
                m_corr = self.m_opt[k] / bc1
                self.v_opt[k].mul_(b2).addcmul_(m_corr, m_corr, value=1.0 - b2)
            else:
                self.v_opt[k].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
            self.params[k].addcdiv_(self.m_opt[k], (self.v_opt[k].sqrt() / math.sqrt(bc2)).add_(1e-12), value=-self.lr / bc1)


class AutogradR28ControlCell(nn.Module):
    """
    100%-Autograd `Stateful TBPTT-64` & `Chunk-64 Checkpointing BPTT` upgraded with the EXACT SAME
    `Theorem R28-2` `GateSeparatedSubtractiveAdapter` (`xc` for content, `xw_in` for gate) and `AdamW (wd=0.04)`!
    """

    def __init__(self, ref: SongRyeonR28OverwriteCell, use_replay_ckpt: bool, replay_horizon: int):
        super().__init__()
        self.d_x, self.n_cls, self.device = ref.d_x, ref.n_cls, ref.device
        self.H, self.h_re, self.h_cp, self.dk, self.d, self.d_cp = ref.H, ref.h_re, ref.h_cp, ref.dk, ref.d, ref.d_cp
        self.phi_bound = ref.phi_bound
        self.nu_re, self.nu_cp = ref.nu_re, ref.nu_cp
        self.use_replay_ckpt = use_replay_ckpt
        self.replay_chunks = max(1, (replay_horizon + 64) // 64)
        self.adapter = V28.GateSeparatedSubtractiveAdapter(self.d_x, device=self.device, dtype=t.float32)
        self.p = nn.ParameterDict({k: nn.Parameter(v.clone()) for k, v in ref.params.items()})
        content_2d = {"Wq", "Wk", "Wv", "Wphs", "Wo"}
        pg_decay = [v for k, v in self.p.items() if k in content_2d]
        pg_nodecay = [v for k, v in self.p.items() if k not in content_2d]
        self.opt = t.optim.AdamW(
            [{"params": pg_decay, "weight_decay": ref.content_wd}, {"params": pg_nodecay, "weight_decay": 0.0}],
            lr=ref.lr,
            betas=(0.9, 0.98),
            eps=1e-12,
        )

    def init_state(self, B: int) -> dict:
        return {
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "hist_xc": [],
            "hist_xg": [],
            "hist_y": [],
            "hist_S0": [],
            "pending_steps": 0,
        }

    def _chunk_fwd(self, xc: t.Tensor, xg: t.Tensor, s_re: t.Tensor, s_cp: t.Tensor):
        B, W, _ = xc.shape
        Qr = (xc @ self.p["Wq"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = (xc @ self.p["Wk"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        tV = t.tanh((xc @ self.p["Wv"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3))
        beta = t.sigmoid(xg @ self.p["Wbeta"].T + self.p["bbeta"]).permute(0, 2, 1)
        phs = self.phi_bound * t.tanh((xc @ self.p["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
        rot = t.polar(t.ones_like(phs), phs)

        Q_re = F.normalize(t.tanh(Qr[:, : self.h_re]), dim=-1, eps=1e-6)
        K_re = F.normalize(t.tanh(Kr[:, : self.h_re]), dim=-1, eps=1e-6)
        R_re, sN_re = A27._autograd_wy_event_clocked_chunk(K_re, tV[:, : self.h_re], Q_re, beta[:, : self.h_re], self.nu_re, s_re)

        Q_cp = F.normalize(t.tanh(Qr[:, self.h_re :]), dim=-1, eps=1e-6).to(t.complex64) * rot
        K_cp = F.normalize(t.tanh(Kr[:, self.h_re :]), dim=-1, eps=1e-6).to(t.complex64) * rot
        Z_cp, sN_cp = A27._autograd_wy_event_clocked_chunk(K_cp, tV[:, self.h_re :].to(t.complex64), Q_cp, beta[:, self.h_re :], self.nu_cp, s_cp)

        R_mix = t.cat([R_re, Z_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
        logits = t.cat([R_mix, xc], dim=-1) @ self.p["Wo"].T + self.p["bo"]
        return logits, sN_re, sN_cp

    def step_window(self, xw_in: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        xc = self.adapter.adapt_window(xw_in, update_ema=True)
        valid = (yw >= 0)
        if not train:
            with t.no_grad():
                lg, st["S_re"], st["S_cp"] = self._chunk_fwd(xc, xw_in, st["S_re"], st["S_cp"])
                if not valid.any():
                    return [], 0.0
                return (lg[valid].argmax(-1) == yw[valid]).tolist(), float(F.cross_entropy(lg[valid], yw[valid]))

        if not self.use_replay_ckpt:
            t.set_grad_enabled(True)
            lg, s_re1, s_cp1 = self._chunk_fwd(xc, xw_in, st["S_re"].detach(), st["S_cp"].detach())
            st["S_re"], st["S_cp"] = s_re1.detach(), s_cp1.detach()
            hits, lv = [], 0.0
            if valid.any():
                loss = F.cross_entropy(lg[valid], yw[valid])
                hits = (lg[valid].detach().argmax(-1) == yw[valid]).tolist()
                lv = float(loss.detach())
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                self.opt.step()
            t.set_grad_enabled(False)
            return hits, lv

        with t.no_grad():
            st["hist_S0"].append((st["S_re"].detach().clone(), st["S_cp"].detach().clone()))
            st["hist_xc"].append(xc.detach().clone())
            st["hist_xg"].append(xw_in.detach().clone())
            st["hist_y"].append(yw.detach().clone())
            if len(st["hist_xc"]) > self.replay_chunks:
                st["hist_xc"].pop(0); st["hist_xg"].pop(0); st["hist_y"].pop(0); st["hist_S0"].pop(0)
            lg_now, s_re1, s_cp1 = self._chunk_fwd(xc, xw_in, st["S_re"], st["S_cp"])
            st["S_re"], st["S_cp"] = s_re1.detach(), s_cp1.detach()
            if not valid.any():
                return [], 0.0
            hits = (lg_now[valid].argmax(-1) == yw[valid]).tolist()
            lv = float(F.cross_entropy(lg_now[valid], yw[valid]))

        st["pending_steps"] += 1
        stride = 4 if self.replay_chunks <= 20 else (12 if self.replay_chunks <= 70 else (28 if self.replay_chunks <= 280 else 64))
        if st["pending_steps"] % stride != 0:
            return hits, lv
        for pg in self.opt.param_groups:
            pg["lr"] = 6.0e-3 * min(2.5, math.sqrt(float(stride)))

        t.set_grad_enabled(True)
        sr, sc = st["hist_S0"][0][0].detach(), st["hist_S0"][0][1].detach()
        n_tail = min(stride, len(st["hist_xc"]))
        split_idx = len(st["hist_xc"]) - n_tail
        losses_tail = []
        for ic in range(len(st["hist_xc"])):
            xc_i, xg_i = st["hist_xc"][ic], st["hist_xg"][ic]
            if ic < split_idx:
                _, sr, sc = torch_ckpt(self._chunk_fwd, xc_i, xg_i, sr, sc, use_reentrant=False)
            else:
                lg_c, sr, sc = self._chunk_fwd(xc_i, xg_i, sr, sc)
                yc = st["hist_y"][ic]
                vc = (yc >= 0)
                if vc.any():
                    losses_tail.append(F.cross_entropy(lg_c[vc], yc[vc]))
        if losses_tail:
            loss = t.stack(losses_tail).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.opt.step()
        t.set_grad_enabled(False)
        return hits, lv


class Selective1DSSMR28IsoRunner:
    """
    `Theorem R27-2` Event-Clocked Selective 1D Complex SSM upgraded with:
      1) **100% Exact State-Scalar Budget Parity** (`d_state = 192` complex = `384` real state scalars matching
         SongRyeon's `2x8x8 real + 2x8x8 complex = 384` scalars; or `d_state = 768` complex = `1,536` scalars
         for wide-capacity control!).
      2) **100% Identical `Theorem R28-2` `GateSeparatedSubtractiveAdapter` (`xc` feeding `B_re, B_im, D_skip, Wo`,
         `xw_in` feeding `Wbeta`) + `AdamW (wd=0.04)`** (`0` feature or optimizer confounds!).
    """

    def __init__(self, d_x: int, n_cls: int, seed: int, device: t.device, d_state_complex: int = 192, content_wd: float = 0.04):
        self.d_x, self.n_cls, self.device = d_x, n_cls, device
        self.content_wd = content_wd
        self.adapter = V28.GateSeparatedSubtractiveAdapter(d_x, device=device, dtype=t.float32)
        self.ssm = V27.ChunkParallelSelective1DSSM(d_in=d_x, d_state=d_state_complex, d_out=32, device=device, dtype=t.float32, seed=seed)
        self.ssm.params["Wbeta"][:, -1] = 5.8
        self.ssm.params["bbeta"] = t.linspace(-10.5, -11.8, d_state_complex, dtype=t.float32, device=device)
        self.ssm.params["kappa_log"] = t.linspace(math.log(0.06), math.log(0.004), d_state_complex, dtype=t.float32, device=device)
        g = t.Generator(device="cpu").manual_seed(seed + 77)
        self.Wo = (t.randn(n_cls, 32 + d_x, generator=g) / math.sqrt(32.0)).to(device)
        self.bo = t.zeros(n_cls, device=device)
        self.all_params = {**self.ssm.params, "Wo": self.Wo, "bo": self.bo}
        self.m = {k: t.zeros_like(p) for k, p in self.all_params.items()}
        self.v = {k: t.zeros_like(p) for k, p in self.all_params.items()}
        self.step_num = 0
        self.lr = 6.0e-3

    def init_state(self, B: int) -> dict:
        return self.ssm.init_state(B, with_rtrl=True)

    def step_window(self, xw_in: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        xc = self.adapter.adapt_window(xw_in, update_ema=True)
        valid = (yw >= 0)
        p = self.ssm.params
        B, L, _ = xc.shape
        N = self.ssm.d_state

        kappa = t.exp(p["kappa_log"])
        nu = t.complex(-kappa, p["omega"])
        Bc = t.complex(p["B_re"], p["B_im"])
        beta = t.sigmoid(t.matmul(xw_in, p["Wbeta"].T) + p["bbeta"].view(1, 1, N))
        u = t.matmul(xc.to(t.complex64), Bc.T)
        xi = beta.to(t.complex64) * nu.view(1, 1, N)
        g = t.cumsum(xi, dim=1)
        causal = t.tril(t.ones(L, L, device=self.device, dtype=t.bool)).view(1, L, L, 1)
        strict = t.tril(t.ones(L, L, device=self.device, dtype=t.bool), diagonal=-1).view(1, L, L, 1)
        dg = g.unsqueeze(2) - g.unsqueeze(1)
        exp_dg = t.exp(t.where(causal, dg, t.zeros_like(dg)))
        Lc = exp_dg * causal
        Ls = exp_dg * strict
        lp1 = t.exp(g)
        h0 = st["h"]
        bu = beta.to(t.complex64) * u
        h_seq = lp1 * h0.unsqueeze(1) + t.einsum("btsn,bsn->btn", Lc, bu)
        y_ssm = t.matmul(h_seq.real, p["C_re"].T) + t.matmul(h_seq.imag, p["C_im"].T) + t.matmul(xc, p["D_skip"].T)

        act_y = t.tanh(y_ssm)
        d_act = 1.0 - act_y * act_y
        feat = t.cat([act_y, xc], dim=-1)
        lg = feat @ self.Wo.T + self.bo

        hits, lv = [], 0.0
        if valid.any():
            hits = (lg[valid].argmax(-1) == yw[valid]).tolist()
            lv = float(F.cross_entropy(lg[valid], yw[valid]))
        if not train:
            st["h"] = h_seq[:, -1, :]
            return hits, lv

        dlg = t.zeros_like(lg)
        if valid.any():
            nv = float(valid.sum().clamp_min(1))
            pr = F.softmax(lg[valid], dim=-1)
            pr.scatter_add_(-1, yw[valid].unsqueeze(-1), t.full((int(valid.sum()), 1), -1.0, device=self.device))
            dlg[valid] = pr / nv

        dy_ssm = (dlg @ self.Wo[:, :32]) * d_act
        gh = t.complex(t.matmul(dy_ssm, p["C_re"]), t.matmul(dy_ssm, p["C_im"]))
        gC_re = t.einsum("blo,bln->on", dy_ssm, h_seq.real)
        gC_im = t.einsum("blo,bln->on", dy_ssm, h_seq.imag)
        gD = t.einsum("blo,blp->op", dy_ssm, xc)

        gh0 = (gh * lp1.conj()).sum(dim=1)
        g_bu = t.einsum("btn,btsn->bsn", gh, Lc.conj())
        gu_intra = g_bu * beta.to(t.complex64)
        c_lp1 = gh.conj() * h0.unsqueeze(1) * lp1
        F_ts = gh.conj().unsqueeze(2) * bu.unsqueeze(1) * Ls
        c_g = c_lp1 + F_ts.sum(dim=2) - F_ts.sum(dim=1)
        rev_cg = t.flip(t.cumsum(t.flip(c_g, dims=[1]), dim=1), dims=[1])

        gnu_intra = (rev_cg * beta.to(t.complex64)).sum(dim=(0, 1))
        gbeta_intra = (g_bu.conj() * u).real + (rev_cg * nu.view(1, 1, N)).real
        gzb_intra = gbeta_intra * beta * (1.0 - beta)

        gB_re = t.einsum("bln,blp->np", gu_intra.real, xc) + (gh0.conj().unsqueeze(-1) * st["E_B"]).real.sum(0)
        gB_im = t.einsum("bln,blp->np", gu_intra.imag, xc) + (gh0.conj().unsqueeze(-1) * (1j * st["E_B"])).real.sum(0)
        gnu_cross_c = gh0.conj() * st["E_nu"]
        gkappa_log = (-kappa * gnu_intra.real) + (-kappa * gnu_cross_c.real).sum(0)
        gomega = (-gnu_intra.imag) + (-gnu_cross_c.imag).sum(0)
        gWb = t.einsum("bln,blp->np", gzb_intra, xw_in) + (gh0.conj().unsqueeze(-1) * st["E_Wb"]).real.sum(0)
        gbb = gzb_intra.sum((0, 1)) + (gh0.conj() * st["E_bb"]).real.sum(0)

        g_last = g[:, -1, :]
        lam_L = t.exp(g_last)
        lam_end = t.exp(g_last.unsqueeze(1) - g)
        h_prev_seq = t.cat([h0.unsqueeze(1), h_seq[:, :-1, :]], dim=1)
        st["h"] = h_seq[:, -1, :]
        st["E_B"] = lam_L.unsqueeze(-1) * st["E_B"] + t.einsum("bln,blp->bnp", lam_end * beta.to(t.complex64), xc.to(t.complex64))
        inj_clock_base = lam_end * t.exp(xi) * h_prev_seq
        st["E_nu"] = lam_L * st["E_nu"] + (beta.to(t.complex64) * inj_clock_base).sum(1)
        inj_zb = (beta * (1.0 - beta)).to(t.complex64) * (nu.view(1, 1, N) * inj_clock_base + lam_end * u)
        st["E_Wb"] = lam_L.unsqueeze(-1) * st["E_Wb"] + t.einsum("bln,blp->bnp", inj_zb, xw_in.to(t.complex64))
        st["E_bb"] = lam_L * st["E_bb"] + inj_zb.sum(1)

        if valid.any():
            grads = {
                "kappa_log": gkappa_log,
                "omega": gomega,
                "Wbeta": gWb,
                "bbeta": gbb,
                "B_re": gB_re,
                "B_im": gB_im,
                "C_re": gC_re,
                "C_im": gC_im,
                "D_skip": gD,
                "Wo": dlg.reshape(-1, self.n_cls).T @ feat.reshape(-1, 32 + self.d_x),
                "bo": dlg.reshape(-1, self.n_cls).sum(0),
            }
            content_2d = {"B_re", "B_im", "C_re", "C_im", "D_skip", "Wo"}
            self.step_num += 1
            b1, b2 = 0.9, 0.98
            bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
            for k, gr in grads.items():
                lr_k = self.lr * (0.25 if ("log" in k or k == "omega") else 1.0)
                gn = gr.norm()
                gr = gr * (3.0 / gn.clamp_min(1e-14)).clamp_max(1.0)
                if self.content_wd > 0.0 and k in content_2d:
                    self.all_params[k].mul_(1.0 - lr_k * self.content_wd)
                self.m[k].mul_(b1).add_(gr, alpha=1.0 - b1)
                self.v[k].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
                self.all_params[k].addcdiv_(self.m[k], (self.v[k].sqrt() / math.sqrt(bc2)).add_(1e-12), value=-lr_k / bc1)
        return hits, lv


def build_runner(alg: str, d_x: int, delta: int, seed: int, device: t.device):
    if alg == "Frozen_Write_TTT_R28":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.04, freeze_write_params=True)
    if alg == "Stateful_TBPTT64_R28":
        ref = SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.04)
        return AutogradR28ControlCell(ref, use_replay_ckpt=False, replay_horizon=delta)
    if alg == "Selective_1D_SSM_RTRL_R28_Iso384":
        return Selective1DSSMR28IsoRunner(d_x, 8, seed, device, d_state_complex=192, content_wd=0.04)
    if alg == "SongRyeon_R27_Baseline_Ex":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "none", 0.00)
    if alg == "SongRyeon_R28_NoAdapt_WD004":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "none", 0.04)
    if alg == "SongRyeon_R28_OjaTrap_Control":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "oja_trap", 0.04)
    if alg == "SongRyeon_R28_Adapt_WD000":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.00)
    if alg == "SongRyeon_R28_DualSketch_4x4":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 4, 4, "subtractive", 0.04, sketch_var_calib=False)
    if alg == "SongRyeon_R28_DualSketch_4x4_VarCalib":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 4, 4, "subtractive", 0.04, sketch_var_calib=True)
    if alg == "SongRyeon_R28_Exact":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.04)
    if alg == "Checkpointing_BPTT_R28":
        ref = SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.04)
        return AutogradR28ControlCell(ref, use_replay_ckpt=True, replay_horizon=delta)
    if alg == "SongRyeon_R28_Wide_H4_dk16_1536":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 16, 16, 16, "subtractive", 0.04)
    if alg == "SongRyeon_R28_Wide_DualSketch4x4_1536":
        return SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 16, 4, 4, "subtractive", 0.04, sketch_var_calib=True)
    if alg == "Selective_1D_SSM_RTRL_Wide_N768_1536":
        return Selective1DSSMR28IsoRunner(d_x, 8, seed, device, d_state_complex=768, content_wd=0.04)
    raise ValueError(alg)


def evaluate_arm(alg: str, X_stream: t.Tensor, Y_stream: t.Tensor, ww: int, tw: int, ew: int, delta: int, seed: int, device: t.device) -> dict:
    t.set_grad_enabled(False)
    t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats(device)
    B = X_stream.shape[1]
    d_x = X_stream.shape[-1]

    runner = build_runner(alg, d_x, delta, seed, device)
    st = runner.init_state(B)
    t0 = time.perf_counter()
    for w in range(ww):
        runner.step_window(X_stream[w].to(device), Y_stream[w].to(device), st, train=False)
    t.cuda.synchronize(device)
    t.cuda.reset_peak_memory_stats(device)
    for w in range(ww, ww + tw):
        runner.step_window(X_stream[w].to(device), Y_stream[w].to(device), st, train=True)
    t.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_mib = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)

    eval_hits = []
    for w in range(ww + tw, ww + tw + ew):
        h, _ = runner.step_window(X_stream[w].to(device), Y_stream[w].to(device), st, train=False)
        eval_hits.extend(h)
    acc = round(100.0 * (sum(eval_hits) / max(1, len(eval_hits))), 2)
    return {"acc_pct": acc, "n_eval_queries": len(eval_hits), "train_sec": round(train_sec, 2), "peak_vram_mib": peak_mib}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", type=str, default="4096,16384,65536")
    ap.add_argument("--run-cycle-matched-16k", action="store_true")
    args = ap.parse_args()
    target_deltas = [int(x) for x in args.deltas.split(",") if x.strip()]

    device = t.device("cuda:0")
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True

    seeds = [101, 102, 103]
    cfg_by_delta = {
        4096:  (64, 880),
        16384: (64, 1650),
        65536: (48, 2800),
    }

    arms_by_delta = {
        4096: [
            "Frozen_Write_TTT_R28",
            "Stateful_TBPTT64_R28",
            "Selective_1D_SSM_RTRL_R28_Iso384",
            "SongRyeon_R27_Baseline_Ex",
            "SongRyeon_R28_OjaTrap_Control",
            "SongRyeon_R28_DualSketch_4x4",
            "SongRyeon_R28_DualSketch_4x4_VarCalib",
            "SongRyeon_R28_Exact",
            "Checkpointing_BPTT_R28",
        ],
        16384: [
            "Frozen_Write_TTT_R28",
            "Stateful_TBPTT64_R28",
            "Selective_1D_SSM_RTRL_R28_Iso384",
            "SongRyeon_R27_Baseline_Ex",
            "SongRyeon_R28_NoAdapt_WD004",
            "SongRyeon_R28_OjaTrap_Control",
            "SongRyeon_R28_Adapt_WD000",
            "SongRyeon_R28_DualSketch_4x4",
            "SongRyeon_R28_DualSketch_4x4_VarCalib",
            "SongRyeon_R28_Exact",
            "Checkpointing_BPTT_R28",
        ],
        65536: [
            "Frozen_Write_TTT_R28",
            "Stateful_TBPTT64_R28",
            "Selective_1D_SSM_RTRL_R28_Iso384",
            "SongRyeon_R27_Baseline_Ex",
            "SongRyeon_R28_OjaTrap_Control",
            "SongRyeon_R28_DualSketch_4x4",
            "SongRyeon_R28_DualSketch_4x4_VarCalib",
            "SongRyeon_R28_Exact",
            "Checkpointing_BPTT_R28",
        ],
    }

    out_path = Path(__file__).resolve().parent / "r28a_regime2_16k_65k_overwrite_arena.json"
    out = {
        "regime": "regime2_associative_overwrite (6 entities, mid-flight overwrite, 16-D amp-3.6 on-event nuisance, 8-way class)",
        "locked_seeds": seeds,
        "chance_baseline_pct": 12.5,
        "state_scalar_budget_iso": 384,
        "config_B_and_train_windows_by_delta": {str(k): {"B": v[0], "train_windows": v[1]} for k, v in cfg_by_delta.items()},
        "results_by_delta": {},
        "iso_wide_capacity_1536scalars_control_delta16384": {},
    }
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            out["results_by_delta"] = prev.get("results_by_delta", {})
            out["iso_wide_capacity_1536scalars_control_delta16384"] = prev.get("iso_wide_capacity_1536scalars_control_delta16384", {})
            if "supplementary_query_matched_13_75_cycles_tw3520_delta16384" in prev:
                out["supplementary_query_matched_13_75_cycles_tw3520_delta16384"] = prev["supplementary_query_matched_13_75_cycles_tw3520_delta16384"]
        except Exception:
            pass

    for delta in target_deltas:
        d_key = f"Delta_{delta}"
        out["results_by_delta"].setdefault(d_key, {})
        arms = arms_by_delta[delta]
        if all(a in out["results_by_delta"][d_key] for a in arms) and (
            delta != 16384 or len(out["iso_wide_capacity_1536scalars_control_delta16384"]) == 3
        ):
            print(f"[SKIP COMPLETED] {d_key}", flush=True)
            continue

        B_use, tw = cfg_by_delta[delta]
        W = 64
        ww = (delta // W) + 2
        ew = max(80, (delta // W) + 8)
        streams = {
            sd: A27.build_extreme_horizon_stream("regime2_associative_overwrite", delta, B_use, ww + tw + ew, W, sd, device, True)
            for sd in seeds
        }

        for alg in arms:
            if alg in out["results_by_delta"][d_key]:
                continue
            use_seeds = seeds[:2] if (delta == 65536 and alg == "Checkpointing_BPTT_R28") else seeds
            runs = [evaluate_arm(alg, streams[sd][0], streams[sd][1], ww, tw, ew, delta, sd, device) for sd in use_seeds]
            accs = [r["acc_pct"] for r in runs]
            summary = {
                "mean_acc_pct": round(statistics.mean(accs), 2),
                "std_acc_pct": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                "seed_accs": accs,
                "mean_train_sec": round(statistics.mean(r["train_sec"] for r in runs), 2),
                "peak_vram_mib": max(r["peak_vram_mib"] for r in runs),
                "n_eval_queries_per_seed": runs[0]["n_eval_queries"],
            }
            out["results_by_delta"][d_key][alg] = summary
            print(
                f"[RegimeII | Delta={delta:5d} | {alg:34s}] Acc={summary['mean_acc_pct']:6.2f}% +- {summary['std_acc_pct']:5.2f}% "
                f"{accs} | VRAM={summary['peak_vram_mib']:7.2f} MiB | {summary['mean_train_sec']:5.2f}s",
                flush=True,
            )
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

        if delta == 16384:
            for w_alg in (
                "Selective_1D_SSM_RTRL_Wide_N768_1536",
                "SongRyeon_R28_Wide_DualSketch4x4_1536",
                "SongRyeon_R28_Wide_H4_dk16_1536",
            ):
                if w_alg in out["iso_wide_capacity_1536scalars_control_delta16384"]:
                    continue
                runs = [evaluate_arm(w_alg, streams[sd][0], streams[sd][1], ww, tw, ew, delta, sd, device) for sd in seeds]
                accs = [r["acc_pct"] for r in runs]
                summary = {
                    "mean_acc_pct": round(statistics.mean(accs), 2),
                    "std_acc_pct": round(statistics.stdev(accs), 2),
                    "seed_accs": accs,
                    "mean_train_sec": round(statistics.mean(r["train_sec"] for r in runs), 2),
                    "peak_vram_mib": max(r["peak_vram_mib"] for r in runs),
                    "n_eval_queries_per_seed": runs[0]["n_eval_queries"],
                }
                out["iso_wide_capacity_1536scalars_control_delta16384"][w_alg] = summary
                print(
                    f"[Wide1536 | Delta=16384 | {w_alg:34s}] Acc={summary['mean_acc_pct']:6.2f}% +- {summary['std_acc_pct']:5.2f}% "
                    f"{accs} | VRAM={summary['peak_vram_mib']:7.2f} MiB | {summary['mean_train_sec']:5.2f}s",
                    flush=True,
                )
                out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

        del streams
        t.cuda.empty_cache()

    if args.run_cycle_matched_16k:
        # Supplementary Causal Audit: Match Delta=16,384 query/cycle budget to Delta=4,096's 13.75*Delta cycles
        # (`tw = 3520` windows = `13.75 * 256`, `~2,630` queries, `0` replay, locked seeds `101, 102, 103`),
        # testing whether `tw = 1650` (`6.45` cycles) failed due to 16K gradient death or query-cycle starvation!
        out.setdefault("supplementary_query_matched_13_75_cycles_tw3520_delta16384", {})
        delta_cm, B_cm, tw_cm, W_cm = 16384, 64, 3520, 64
        ww_cm = (delta_cm // W_cm) + 2
        ew_cm = (delta_cm // W_cm) + 8
        streams_cm = {
            sd: A27.build_extreme_horizon_stream("regime2_associative_overwrite", delta_cm, B_cm, ww_cm + tw_cm + ew_cm, W_cm, sd, device, True)
            for sd in seeds
        }
        for cm_alg in (
            "Frozen_Write_TTT_R28",
            "Selective_1D_SSM_RTRL_R28_Iso384",
            "SongRyeon_R27_Baseline_Ex",
            "SongRyeon_R28_OjaTrap_Control",
            "SongRyeon_R28_DualSketch_4x4_VarCalib",
            "SongRyeon_R28_Exact",
        ):
            if cm_alg in out["supplementary_query_matched_13_75_cycles_tw3520_delta16384"]:
                continue
            runs = [evaluate_arm(cm_alg, streams_cm[sd][0], streams_cm[sd][1], ww_cm, tw_cm, ew_cm, delta_cm, sd, device) for sd in seeds]
            accs = [r["acc_pct"] for r in runs]
            summary = {
                "mean_acc_pct": round(statistics.mean(accs), 2),
                "std_acc_pct": round(statistics.stdev(accs), 2),
                "seed_accs": accs,
                "mean_train_sec": round(statistics.mean(r["train_sec"] for r in runs), 2),
                "peak_vram_mib": max(r["peak_vram_mib"] for r in runs),
                "n_eval_queries_per_seed": runs[0]["n_eval_queries"],
            }
            out["supplementary_query_matched_13_75_cycles_tw3520_delta16384"][cm_alg] = summary
            print(
                f"[CycleMatched_13.75x | Delta=16384 (tw=3520) | {cm_alg:36s}] Acc={summary['mean_acc_pct']:6.2f}% +- {summary['std_acc_pct']:5.2f}% "
                f"{accs} | VRAM={summary['peak_vram_mib']:7.2f} MiB | {summary['mean_train_sec']:5.2f}s",
                flush=True,
            )
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
        del streams_cm
        t.cuda.empty_cache()

    print(f"=== [R28-A REGIME II OVERWRITE ARENA COMPLETE] Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
