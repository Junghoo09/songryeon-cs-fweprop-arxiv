"""
SongRyeon Round 29A (Camp 8) — Equal-Parameter (`~8x` Compression) 3D Geometric Tension Arena
==============================================================================================
3 Locked Seeds `[101, 102, 103]` | `RTX 5080` | `100%` Zero-Autograd (`0%` Autograd) Forward RTRL

Compares 6 strictly budget-matched `0%`-Autograd Forward RTRL models:
  1. `1_Full_Dense_RTRL`                        — `1.00x` uncompressed dense upper-bound baseline
  2. `2_Flat_LoRA_RTRL`                         — `8.00x` compressed flat low-rank `W = A B^T` (`r = 4` at `d=64`; `r = 16` at `d=256`)
  3. `3_Frozen_RandomBasis_RTRL`                — `~8.0x` compressed frozen Haar-random orthonormal subspace `U_rand P V_rand^T` (no ridge)
  4. `4_Pure_GreenMesh_NoRidge_RTRL`            — `~8.0x` compressed pure discrete Green tension sheet `G_L P G_R^T` (no ridge, rank `<= k`)
  5. `5a_SongRyeon_R29_3D_ScreenedGravity_RTRL` — `~8.0x` compressed `Theorem R29-1A` 3D neuron-coordinate screened-gravity manifold (`100%` full rank!)
  6. `5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL`— `~8.0x` compressed `Theorem R29-1B` 3D elastic Green anchor pins + geodesic fold ridge (`100%` full rank & Matrix-Free Anchor-Space RTRL!)

Two Zero-Confound Experimental Regimes:
  - **Experiment A-1 (`Regime II-RankStress` Multi-Entity Orthogonal Associative Overwrite)**:
      `d = 64` (`H = 4, dk = 16`), `12` concurrent orthogonal entities (`6` active lanes per organism)
      with mid-flight overwrites + `37-D` loud on-event nuisance across `Delta = 1,024` (`15 x Delta` train)
      and `Delta = 2,048` (`14 x Delta` train), `12`-way classification (`chance = 8.33%`), 3 seeds `[101, 102, 103]`.
      Directly exposes why `Flat LoRA` (`r = 4`, 60/64 key/value dims dead!) and rank-truncated subspaces collapse
      while `R29-1A` (`513` params/matrix) and `R29-1B` (`508` params/matrix) preserve `rank = 64`!
  - **Experiment A-2 (Real `enwik8` 4-Layer Continuous Online Byte-Stream Learning)**:
      `4L, d = 256, H = 8 (4 real + 4 complex), dk = 32, B = 8, W = 64`, `1,600` consecutive online steps
      (`819,200` real Wikipedia bytes/seed, `0` replay, `0%` Autograd, 1-Hop + All-4-Layer Dual-Sketched Forward RTRL)
      with `Wq, Wk, Wv, Wo` (`256 x 256` each) compressed `~8.0x` (`~8,192` params/matrix) across arms `2..5b`.
      Measures `first_200_bpb`, `mid_bpb`, `last_200_bpb`, post-learning `erank(Wk), erank(Wv)`, wall time, and peak VRAM.
"""
from __future__ import annotations

import argparse
import gc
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

import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r28_dual_sketched_key_and_whitening_fp64 as V28
import verify_r29_3d_tension_rtrl_fp64 as V29


ARMS_R29A = [
    "1_Full_Dense_RTRL",
    "2_Flat_LoRA_RTRL",
    "3_Frozen_RandomBasis_RTRL",
    "4_Pure_GreenMesh_NoRidge_RTRL",
    "5a_SongRyeon_R29_3D_ScreenedGravity_RTRL",
    "5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL",
]


# ======================================================================================
# 1. Unified `0%`-Autograd Parameterized Matrix Operator (`6` Geometric Parameterizations)
# ======================================================================================
def init_3d_screened_gravity_const_density(
    d_out: int,
    d_in: int,
    M: int,
    seed: int,
    device: t.device,
    dtype: t.dtype = t.float32,
    target_std: float | None = None,
    ell_init: float = 0.42,
) -> dict[str, t.Tensor]:
    """
    Constant-3D-Density (`R_ball = 0.75 * d_max^{1/3}`) initialization for `Theorem R29-1A`:
    Keeps inter-neuron nearest-neighbor spacing `~ 3.2 * ell_init` invariant across `d in {64, 256, 1024}`
    (`ell_init = 0.42 in [0.35, 0.80]`), preventing 3D crowding at large `d` while matching `Std(W_ij) == target_std`.
    """
    g = t.Generator(device="cpu").manual_seed(seed)
    if target_std is None:
        target_std = 1.0 / math.sqrt(float(d_in))

    d_max = max(d_out, d_in)
    R_ball = 0.75 * (float(d_max) ** (1.0 / 3.0))
    phi_gold = math.pi * (3.0 - math.sqrt(5.0))
    idx = t.arange(d_max, dtype=t.float64)
    u_z = 1.0 - 2.0 * (idx + 0.5) / float(d_max)
    rad_xy = t.sqrt((1.0 - u_z * u_z).clamp_min(0.0))
    theta = phi_gold * idx
    r_pts = R_ball * ((idx + 0.5) / float(d_max)).pow(1.0 / 3.0)
    base_pts = t.stack([r_pts * rad_xy * t.cos(theta), r_pts * rad_xy * t.sin(theta), r_pts * u_z], dim=-1)

    X_list, Y_list = [], []
    for _ in range(M):
        perm = t.randperm(d_max, generator=g)
        pts = base_pts[perm]
        jx = t.randn(d_out, 3, generator=g, dtype=t.float64) * 0.08
        jy = t.randn(d_in, 3, generator=g, dtype=t.float64) * 0.08
        X_list.append(pts[:d_out] + jx)
        Y_list.append(pts[:d_in] + jy)

    X = t.stack(X_list, dim=0).to(device=device, dtype=dtype)
    Y = t.stack(Y_list, dim=0).to(device=device, dtype=dtype)
    q = ((t.randint(0, 2, (M, d_out), generator=g, dtype=t.float64) * 2.0 - 1.0) * (0.85 + 0.30 * t.rand(M, d_out, generator=g, dtype=t.float64))).to(device=device, dtype=dtype)
    s = ((t.randint(0, 2, (M, d_in), generator=g, dtype=t.float64) * 2.0 - 1.0) * (0.85 + 0.30 * t.rand(M, d_in, generator=g, dtype=t.float64))).to(device=device, dtype=dtype)
    raw_val = math.log(math.exp(max(0.05, ell_init - 0.1)) - 1.0)
    raw_ell = t.linspace(raw_val - 0.10, raw_val + 0.10, M, dtype=t.float64).to(device=device, dtype=dtype)

    with t.no_grad():
        W_probe = V29.materialize_3d_screened_gravity_W(X, Y, q, s, raw_ell)
        cur_std = float(W_probe.std().clamp_min(1e-12).item())
        scale = math.sqrt(target_std / cur_std)
        q.mul_(scale)
        s.mul_(scale)

    return {"X": X.contiguous(), "Y": Y.contiguous(), "q": q.contiguous(), "s": s.contiguous(), "raw_ell": raw_ell.contiguous()}


def causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
    G_R: t.Tensor,
    cache_bundle: tuple,
    xn_content: t.Tensor,
    tK_seq: t.Tensor,
    nK_seq: t.Tensor,
    uK_seq: t.Tensor,
    rot_seq: t.Tensor | None,
    dphi_dz_seq: t.Tensor | None,
    rtrl_state: dict,
    coupled_clock: bool = True,
    chunk_size: int = 64,
    xn_gate: t.Tensor | None = None,
    xn_phs: t.Tensor | None = None,
):
    """
    Anchor-space-safe wrapper around Theorem R28-1 where `xn_content` (`k_R` or `d_in`), `xn_gate` (`d_gate`),
    and `xn_phs` (`d_phs`) are allowed to have independent feature dimensions (`k_R != d_gate`)!
    """
    assert not t.is_grad_enabled()
    if xn_gate is None:
        xn_gate = xn_content
    if xn_phs is None:
        xn_phs = xn_content

    (S_prev_all, Ka, Qa, ba, ea, nu_h, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
        L_strict, L_causal, lam_pow1, lam_end, lam_C
    ) = cache_bundle
    is_cplx = G_R.is_complex()
    device = G_R.device
    dtype = G_R.dtype
    B, Hs, n_c, C, dk = Ka.shape
    L = n_c * C
    d_cont = xn_content.shape[-1]
    d_gate = xn_gate.shape[-1]
    d_phs = xn_phs.shape[-1]

    lp1_c = lam_pow1.conj() if is_cplx else lam_pow1
    le_c = lam_end.conj() if is_cplx else lam_end
    lC_c = lam_C.conj() if is_cplx else lam_C
    gRa = G_R.reshape(B, Hs, n_c, C, dk)
    ba_row = ba.unsqueeze(-2).to(dtype)
    ba_col = ba.unsqueeze(-1).to(dtype)
    Qa_c = Qa.conj() if is_cplx else Qa
    Ka_c = Ka.conj() if is_cplx else Ka
    Mc_H = M_causal_all.conj().transpose(-1, -2) if is_cplx else M_causal_all.transpose(-1, -2)
    Tinv_H = T_inv_all.conj().transpose(-1, -2) if is_cplx else T_inv_all.transpose(-1, -2)
    Ue_H = U_err_all.conj().transpose(-1, -2) if is_cplx else U_err_all.transpose(-1, -2)
    Sp_c = S_prev_all.conj() if is_cplx else S_prev_all

    g_U_local = t.matmul(Mc_H, gRa)
    local_GS_q = t.matmul((lp1_c * gRa).transpose(-1, -2), Qa_c)
    g_rhs_list, K_GS_list, GS_after_list = [None] * n_c, [None] * n_c, [None] * n_c
    GS_next = t.zeros(B, Hs, dk, dk, device=device, dtype=dtype)
    for idx_c in range(n_c - 1, -1, -1):
        GS_after_list[idx_c] = GS_next
        K_GS = t.matmul(Ka[:, :, idx_c], GS_next.transpose(-1, -2))
        K_GS_list[idx_c] = K_GS
        g_U = g_U_local[:, :, idx_c] + le_c[:, :, idx_c] * ba_col[:, :, idx_c] * K_GS
        g_rhs = t.matmul(Tinv_H[:, :, idx_c], g_U)
        g_rhs_list[idx_c] = g_rhs
        GS_next = lC_c[:, :, idx_c] * GS_next + local_GS_q[:, :, idx_c] - t.matmul((lp1_c[:, :, idx_c] * g_rhs).transpose(-1, -2), Ka_c[:, :, idx_c])

    GS_0 = GS_next
    g_rhs_all = t.stack(g_rhs_list, dim=2)
    K_GS_all = t.stack(K_GS_list, dim=2)
    GS_after_all = t.stack(GS_after_list, dim=2)

    strict_mask5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1).view(1, 1, 1, C, C)
    causal_mask5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
    g_M = t.matmul(gRa, Ue_H) * causal_mask5
    g_LS = (-t.matmul(g_rhs_all, Ue_H)) * strict_mask5
    gM_t = g_M * (L_causal.conj() if is_cplx else L_causal)
    gLS_t = g_LS * (L_strict.conj() if is_cplx else L_strict)

    if is_cplx:
        dBa_write = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(-2) + ((lam_end * U_err_all) * K_GS_all.conj()).real.sum(-1)
    else:
        dBa_write = (gM_t * QKh_all + gLS_t * KKh_all).sum(-2) + ((lam_end * U_err_all) * K_GS_all).sum(-1)

    g_QKh, g_KKh = gM_t * ba_row, gLS_t * ba_row
    g_QKh_H = g_QKh.conj().transpose(-1, -2) if is_cplx else g_QKh.transpose(-1, -2)
    g_KKh_H = g_KKh.conj().transpose(-1, -2) if is_cplx else g_KKh.transpose(-1, -2)
    GS_after_conj = GS_after_all.conj() if is_cplx else GS_after_all

    dQa = lp1_c * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)
    dKa = -lp1_c * t.matmul(g_rhs_all, Sp_c) + t.matmul(g_QKh_H, Qa) + t.matmul(g_KKh + g_KKh_H, Ka) + t.matmul(lam_end * ba_col * U_err_all, GS_after_conj)
    dVa = g_rhs_all

    QSp = t.matmul(Qa, S_prev_all.transpose(-1, -2))
    KSp = t.matmul(Ka, S_prev_all.transpose(-1, -2))
    gRa_c = gRa.conj() if is_cplx else gRa
    grhs_c = g_rhs_all.conj() if is_cplx else g_rhs_all
    c_lp1 = ((gRa_c * QSp - grhs_c * KSp).sum(-1)) * lam_pow1.squeeze(-1)
    F_ts = ((g_M.conj() if is_cplx else g_M) * (ba_row * QKh_all) + (g_LS.conj() if is_cplx else g_LS) * (ba_row * KKh_all)) * L_strict
    c_lC_last = ((GS_after_all.conj() if is_cplx else GS_after_all) * S_prev_all).sum((-1, -2)) * lam_C.squeeze(-1).squeeze(-1)
    E_s = ba.to(dtype) * (U_err_all * (K_GS_all.conj() if is_cplx else K_GS_all)).sum(-1) * lam_end.squeeze(-1)
    c_g = c_lp1 + (F_ts.sum(-1) - F_ts.sum(-2)) - E_s
    c_g[..., -1] = c_g[..., -1] + c_lC_last + E_s.sum(-1)
    rev_cg = t.flip(t.cumsum(t.flip(c_g, dims=[-1]), dim=-1), dims=[-1])
    nu_view = nu_h.to(dtype).view(1, Hs, 1, 1)
    dEta_clock = (nu_view * rev_cg).real if is_cplx else (nu_view * rev_cg)
    dBeta_raw = (dBa_write + dEta_clock) * (ba * (1.0 - ba))

    U_L_r = rtrl_state["U_L"]
    U_A_r = rtrl_state["U_A"]
    U_g_r = rtrl_state.get("U_g", U_L_r)
    U_L = U_L_r.to(dtype)
    U_g = U_g_r.to(dtype)
    m_L, m_A, m_g = U_L_r.shape[2], U_A_r.shape[2], U_g_r.shape[2]

    G_L = t.matmul(U_L, GS_0)
    G_g = G_L if (U_g_r is U_L_r) else t.matmul(U_g, GS_0)

    if rtrl_state.get("Z") is not None:
        Z_prev = rtrl_state["Z"]
        gWv_cross = t.matmul(GS_0, Z_prev.conj().transpose(-1, -2)).real.sum(0) if is_cplx else t.matmul(GS_0, Z_prev.transpose(-1, -2)).sum(0)
    else:
        gWv_cross = None

    if is_cplx:
        Mk_r = t.einsum("bhmj,bhmrpj->bhrp", G_L.conj(), rtrl_state["Ek"]).real
        gWk_cross = t.matmul(U_A_r.transpose(-1, -2), Mk_r).sum(0)
        if rtrl_state.get("Ephs") is not None:
            Mp_r = t.einsum("bhmj,bhmrpj->bhrp", G_L.conj(), rtrl_state["Ephs"]).real
            gWphs_cross = t.matmul(U_A_r.transpose(-1, -2), Mp_r).sum(0)
        else:
            gWphs_cross = None
        gWb_cross = t.einsum("bhmj,bhmpj->hp", G_g.conj(), rtrl_state["EWb"]).real
        gbb_cross = (G_g.conj() * rtrl_state["Ebb"]).real.sum((0, -1, -2))
    else:
        Mk_r = t.einsum("bhmj,bhmrpj->bhrp", G_L, rtrl_state["Ek"])
        gWk_cross = t.matmul(U_A_r.transpose(-1, -2), Mk_r).sum(0)
        gWphs_cross = None
        gWb_cross = t.einsum("bhmj,bhmpj->hp", G_g, rtrl_state["EWb"])
        gbb_cross = (G_g * rtrl_state["Ebb"]).sum((0, -1, -2))

    w_all = lam_end * ba_col
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)
    eye_dk = t.eye(dk, device=device, dtype=dtype)
    A_all = lam_C * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)
    A_after = [None] * n_c
    A_suf = None
    for idx_c in range(n_c - 1, -1, -1):
        if A_suf is None:
            A_after[idx_c] = eye_dk.view(1, 1, dk, dk).expand(B, Hs, dk, dk)
            A_suf = A_all[:, :, idx_c]
        else:
            A_after[idx_c] = A_suf
            A_suf = t.matmul(A_all[:, :, idx_c], A_suf)
    A_after_t = t.stack(A_after, dim=2)
    W_eff_prop = t.matmul(W_eff, A_after_t)

    if rtrl_state.get("Z") is not None:
        Z_prev = rtrl_state["Z"]
        if is_cplx:
            Wr = t.view_as_real(W_eff_prop.permute(0, 2, 3, 1, 4).contiguous()).reshape(B, L, Hs * dk * 2)
            dZ = t.view_as_complex(t.bmm(xn_content.transpose(1, 2), Wr).view(B, d_cont, Hs, dk, 2).permute(0, 2, 1, 3, 4).contiguous())
        else:
            Wr = W_eff_prop.permute(0, 2, 3, 1, 4).reshape(B, L, Hs * dk)
            dZ = t.bmm(xn_content.transpose(1, 2), Wr).view(B, d_cont, Hs, dk).permute(0, 2, 1, 3).contiguous()
        rtrl_state["Z"] = t.matmul(Z_prev, A_suf) + dZ

    S_tilde_prev = t.matmul(U_L.unsqueeze(2), S_prev_all)
    U_tilde_err = t.matmul(U_err_all, U_L.transpose(-1, -2).unsqueeze(2))
    Ls_beta = L_strict * ba_row
    P_all = lam_pow1.unsqueeze(-1) * S_tilde_prev.unsqueeze(3) + t.matmul(
        Ls_beta, (U_tilde_err.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, m_L * dk)
    ).view(B, Hs, n_c, C, m_L, dk)
    R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)).view(B, Hs, n_c, C, dk, dk)
    A_t_to_win = t.matmul(lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut, A_after_t.unsqueeze(3))
    R_prop = ba_col.unsqueeze(-1) * A_t_to_win

    s_a_seq = ((1.0 - tK_seq * tK_seq) / nK_seq)
    v_A = U_A_r.unsqueeze(2) * s_a_seq.unsqueeze(3)
    gamma_A = (v_A * uK_seq.unsqueeze(3)).sum(-1, keepdim=True)
    w_A = (v_A - gamma_A * uK_seq.unsqueeze(3)).to(dtype)

    P_seq = P_all.reshape(B, Hs, L, m_L, dk)
    U_err_seq = U_tilde_err.reshape(B, Hs, L, m_L)
    W_eff_seq = W_eff_prop.reshape(B, Hs, L, dk)
    R_prop_seq = R_prop.reshape(B, Hs, L, dk, dk)

    wA_plus = (w_A * rot_seq.unsqueeze(3)) if (is_cplx and rot_seq is not None) else w_A
    wA_minus = (w_A * rot_seq.conj().unsqueeze(3)) if (is_cplx and rot_seq is not None) else w_A
    C_plus = t.matmul(P_seq, wA_plus.transpose(-1, -2))
    C_minus = t.matmul(wA_minus, R_prop_seq)
    Omega_k_dual = (-C_plus.unsqueeze(-1) * W_eff_seq.unsqueeze(3).unsqueeze(4)) + (U_err_seq.unsqueeze(-1).unsqueeze(-1) * C_minus.unsqueeze(3))

    if is_cplx:
        Omk_r = t.view_as_real(Omega_k_dual.reshape(B, Hs, L, m_L * m_A * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m_L * m_A * dk * 2)
        dEk = t.view_as_complex(t.bmm(xn_content.transpose(1, 2), Omk_r).view(B, d_cont, Hs, m_L, m_A, dk, 2).permute(0, 2, 3, 4, 1, 5, 6).contiguous())
    else:
        Omk_f = Omega_k_dual.reshape(B, Hs, L, m_L * m_A * dk).permute(0, 2, 1, 3).reshape(B, L, Hs * m_L * m_A * dk)
        dEk = t.bmm(xn_content.transpose(1, 2), Omk_f).view(B, d_cont, Hs, m_L, m_A, dk).permute(0, 2, 3, 4, 1, 5).contiguous()
    rtrl_state["Ek"] = t.matmul(rtrl_state["Ek"].reshape(B, Hs, m_L * m_A * d_cont, dk), A_suf).view(B, Hs, m_L, m_A, d_cont, dk) + dEk

    if is_cplx and rtrl_state.get("Ephs") is not None and dphi_dz_seq is not None:
        K_seq = Ka.reshape(B, Hs, L, dk)
        w_phs = U_A_r.to(dtype).unsqueeze(2) * ((1j * K_seq) * dphi_dz_seq.to(dtype)).unsqueeze(3)
        Cp_plus = t.matmul(P_seq, w_phs.transpose(-1, -2))
        Cp_minus = t.matmul(w_phs.conj(), R_prop_seq)
        Omega_phs_dual = (-Cp_plus.unsqueeze(-1) * W_eff_seq.unsqueeze(3).unsqueeze(4)) + (U_err_seq.unsqueeze(-1).unsqueeze(-1) * Cp_minus.unsqueeze(3))
        Omp_r = t.view_as_real(Omega_phs_dual.reshape(B, Hs, L, m_L * m_A * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m_L * m_A * dk * 2)
        dEp = t.view_as_complex(t.bmm(xn_phs.transpose(1, 2), Omp_r).view(B, d_phs, Hs, m_L, m_A, dk, 2).permute(0, 2, 3, 4, 1, 5, 6).contiguous())
        rtrl_state["Ephs"] = t.matmul(rtrl_state["Ephs"].reshape(B, Hs, m_L * m_A * d_phs, dk), A_suf).view(B, Hs, m_L, m_A, d_phs, dk) + dEp

    if U_g_r is U_L_r:
        P_g, U_err_g = P_all, U_tilde_err
    else:
        S_tg = t.matmul(U_g.unsqueeze(2), S_prev_all)
        U_err_g = t.matmul(U_err_all, U_g.transpose(-1, -2).unsqueeze(2))
        P_g = lam_pow1.unsqueeze(-1) * S_tg.unsqueeze(3) + t.matmul(
            Ls_beta, (U_err_g.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, m_g * dk)
        ).view(B, Hs, n_c, C, m_g, dk)

    q_beta_prop = t.matmul(lam_end * Ka_c - t.matmul((L_strict * KKh_all).transpose(-1, -2), W_eff), A_after_t)
    Pk = (P_g * Ka.unsqueeze(-2)).sum(-1, keepdim=True)
    Omega_b = (ba * (1.0 - ba)).unsqueeze(-1).unsqueeze(-1).to(dtype) * (
        U_err_g.unsqueeze(-1) * q_beta_prop.unsqueeze(-2) + nu_view.unsqueeze(-1).unsqueeze(-1) * t.matmul(P_g - ba_col.unsqueeze(-1) * Pk * Ka_c.unsqueeze(-2), A_t_to_win)
    )
    if is_cplx:
        Omg_r = t.view_as_real(Omega_b.reshape(B, Hs, L, m_g * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m_g * dk * 2)
        dEW = t.view_as_complex(t.bmm(xn_gate.transpose(1, 2), Omg_r).view(B, d_gate, Hs, m_g, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
    else:
        Omg_f = Omega_b.reshape(B, Hs, L, m_g * dk).permute(0, 2, 1, 3).reshape(B, L, Hs * m_g * dk)
        dEW = t.bmm(xn_gate.transpose(1, 2), Omg_f).view(B, d_gate, Hs, m_g, dk).permute(0, 2, 3, 1, 4).contiguous()
    rtrl_state["EWb"] = t.matmul(rtrl_state["EWb"].reshape(B, Hs, m_g * d_gate, dk), A_suf).view(B, Hs, m_g, d_gate, dk) + dEW
    rtrl_state["Ebb"] = t.matmul(rtrl_state["Ebb"], A_suf) + Omega_b.reshape(B, Hs, L, m_g, dk).sum(2)

    intra = {"dQa": dQa.reshape(B, Hs, L, dk), "dKa": dKa.reshape(B, Hs, L, dk), "dVa": dVa.reshape(B, Hs, L, dk), "dBeta_raw": dBeta_raw.reshape(B, Hs, L), "GS_0": GS_0}
    cross = {"gWv": gWv_cross, "gWk": gWk_cross, "gWphs": gWphs_cross, "gWb": gWb_cross, "gbb": gbb_cross}
    return intra, cross


class ParameterizedMatrixR29:
    """
    Encapsulates a `d_out x d_in` linear operator under any of the 6 `R29` arms (`0%` Autograd):
      - Variance-matched initialization (`Std(W_ij) == target_std`) across ALL 6 arms (`0` init-scale confound!).
      - Matrix-free `fwd(x)`, `bwd_x(dy)`, and `intra_grads(dy, x)` for `LoRA`, `RandomBasis`, `PureGreenMesh`,
        and `ElasticGreenRidge` (`NEVER` materializes `d_out x d_in` `W` during training!).
      - Exact 3D Screened-Gravity potential & 3D inverse-square force gradients for `3D_ScreenedGravity`.
      - Tracks exact metadata (`trainable_params`, `weight_decay_mask`, `init_rms`) for unconfounded optimization.
    """

    def __init__(
        self,
        arm: str,
        d_out: int,
        d_in: int,
        seed: int,
        device: t.device,
        dtype: t.dtype = t.float32,
        target_std: float | None = None,
    ):
        assert d_out == d_in, "R29-A compressed core matrices (Wq, Wk, Wv, Wo) are square d x d"
        d = d_out
        self.arm = arm
        self.d_out = d_out
        self.d_in = d_in
        self.device = device
        self.dtype = dtype
        if target_std is None:
            target_std = 1.0 / math.sqrt(float(d_in))
        self.target_std = target_std

        # Budget table for ~8x compression at d=64 (~512 params) and d=256 (~8,192 params):
        if d == 64:
            r_lora = 4                  # 2*64*4 = 512 params (8.00x)
            kL_sub, kR_sub = 22, 23     # 22*23  = 506 params (8.09x)
            M_grav = 1                  # 4*128+1= 513 params (7.98x)
            kL_1b, kR_1b = 19, 20       # 380+128= 508 params (8.06x)
        elif d == 256:
            r_lora = 16                 # 2*256*16 = 8,192 params (8.00x)
            kL_sub, kR_sub = 90, 91     # 90*91    = 8,190 params (8.00x)
            M_grav = 4                  # 4*(4*512+1) = 8,196 params (8.00x)
            kL_1b, kR_1b = 87, 88       # 7656+512 = 8,168 params (8.02x)
        else:
            r_lora = max(1, d // 16)
            k_sub = max(2, int(round(math.sqrt(d * d / 8.0))))
            kL_sub, kR_sub = k_sub, k_sub
            M_grav = max(1, round((d * d / 8.0) / (8.0 * d + 1.0)))
            k_1b = max(2, int(round(math.sqrt(max(4.0, d * d / 8.0 - 2.0 * d)))))
            kL_1b, kR_1b = k_1b, k_1b

        g = t.Generator(device="cpu").manual_seed(seed)
        self.params: dict[str, t.Tensor] = {}
        self.apply_wd: dict[str, bool] = {}
        self.G_L: t.Tensor | None = None
        self.G_R: t.Tensor | None = None
        self.include_ridge = False

        if arm == "1_Full_Dense_RTRL":
            self.mode = "dense"
            self.params["W"] = (t.randn(d_out, d_in, generator=g) * target_std).to(device=device, dtype=dtype)
            self.apply_wd["W"] = True

        elif arm == "2_Flat_LoRA_RTRL":
            self.mode = "lora"
            self.r_lora = r_lora
            sig = math.sqrt(target_std / math.sqrt(float(r_lora)))
            self.params["A"] = (t.randn(d_out, r_lora, generator=g) * sig).to(device=device, dtype=dtype)
            self.params["B"] = (t.randn(d_in, r_lora, generator=g) * sig).to(device=device, dtype=dtype)
            self.apply_wd["A"] = True
            self.apply_wd["B"] = True

        elif arm == "3_Frozen_RandomBasis_RTRL":
            self.mode = "subspace"
            self.k_L, self.k_R = kL_sub, kR_sub
            Q_L, _ = t.linalg.qr(t.randn(d_out, d_out, generator=g, dtype=t.float64))
            Q_R, _ = t.linalg.qr(t.randn(d_in, d_in, generator=g, dtype=t.float64))
            self.G_L = Q_L[:, :kL_sub].contiguous().to(device=device, dtype=dtype)
            self.G_R = Q_R[:, :kR_sub].contiguous().to(device=device, dtype=dtype)
            p_sub = V29.init_elastic_green_ridge_params(d_out, d_in, kL_sub, kR_sub, seed + 7, device, dtype, target_std, include_ridge=False)
            self.params["P"] = p_sub["P"]
            self.apply_wd["P"] = True

        elif arm == "4_Pure_GreenMesh_NoRidge_RTRL":
            self.mode = "subspace"
            self.k_L, self.k_R = kL_sub, kR_sub
            self.G_L, _ = V29.build_discrete_green_propagator(d_out, kL_sub, device=device, dtype=dtype)
            self.G_R, _ = V29.build_discrete_green_propagator(d_in, kR_sub, device=device, dtype=dtype)
            p_sub = V29.init_elastic_green_ridge_params(d_out, d_in, kL_sub, kR_sub, seed + 7, device, dtype, target_std, include_ridge=False)
            self.params["P"] = p_sub["P"]
            self.apply_wd["P"] = True

        elif arm == "5a_SongRyeon_R29_3D_ScreenedGravity_RTRL":
            self.mode = "gravity3d"
            self.M_grav = M_grav
            p3d = init_3d_screened_gravity_const_density(d_out, d_in, M_grav, seed + 13, device, dtype, target_std=target_std, ell_init=0.42)
            self.params = p3d
            # CRITICAL PHYSICS INVARIANT: Weight decay applies ONLY to charges (q, s), NEVER to 3D spatial
            # positions (X, Y) or screening length (raw_ell), which would pull 3D coordinates to (0,0,0)!
            self.apply_wd = {"X": False, "Y": False, "q": True, "s": True, "raw_ell": False}

        elif arm == "5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL":
            self.mode = "green_ridge"
            self.k_L, self.k_R = kL_1b, kR_1b
            self.include_ridge = True
            self.G_L, _ = V29.build_discrete_green_propagator(d_out, kL_1b, device=device, dtype=dtype)
            self.G_R, _ = V29.build_discrete_green_propagator(d_in, kR_1b, device=device, dtype=dtype)
            p1b = V29.init_elastic_green_ridge_params(d_out, d_in, kL_1b, kR_1b, seed + 19, device, dtype, target_std, include_ridge=True)
            self.params = p1b
            self.apply_wd = {"P": True, "g1": True, "g2": True}
        else:
            raise ValueError(f"Unknown arm: {arm}")

        self.init_rms = {
            k: max(float(v.float().pow(2).mean().sqrt().item()), target_std)
            for k, v in self.params.items()
        }

    def num_params(self) -> int:
        return sum(p.numel() for p in self.params.values())

    def materialize_W(self, as_fp64: bool = False) -> t.Tensor:
        """Used for post-training `erank(W)` / `matrix_rank(W)` telemetry in exact FP64 (avoiding FP32 floor inflation!)."""
        if self.mode == "dense":
            return self.params["W"].double() if as_fp64 else self.params["W"]
        if self.mode == "lora":
            A = self.params["A"].double() if as_fp64 else self.params["A"]
            B = self.params["B"].double() if as_fp64 else self.params["B"]
            return A @ B.T
        if self.mode == "subspace":
            GL = self.G_L.double() if as_fp64 else self.G_L
            GR = self.G_R.double() if as_fp64 else self.G_R
            P = self.params["P"].double() if as_fp64 else self.params["P"]
            return (GL @ P) @ GR.T
        if self.mode == "gravity3d":
            if as_fp64:
                p64 = {k: v.double() for k, v in self.params.items()}
                return V29.materialize_3d_screened_gravity_W(**p64)
            return V29.materialize_3d_screened_gravity_W(**self.params)
        if self.mode == "green_ridge":
            GL = self.G_L.double() if as_fp64 else self.G_L
            GR = self.G_R.double() if as_fp64 else self.G_R
            P = self.params["P"].double() if as_fp64 else self.params["P"]
            g1 = self.params["g1"].double() if as_fp64 else self.params["g1"]
            g2 = self.params["g2"].double() if as_fp64 else self.params["g2"]
            return V29.materialize_elastic_green_ridge_W_for_rank_audit_only(GL, GR, P, g1, g2, include_ridge=True)
        raise RuntimeError(self.mode)

    def fwd(self, x: t.Tensor) -> tuple[t.Tensor, dict]:
        """Matrix-free forward wherever `O(dk)` structure exists (`lora`, `subspace`, `green_ridge`)."""
        if self.mode == "dense":
            W = self.params["W"]
            return x @ W.T, {"W": W}
        if self.mode == "lora":
            A, B = self.params["A"], self.params["B"]
            h = x @ B                     # (..., r)
            return h @ A.T, {"h": h}
        if self.mode == "subspace":
            x_anc = x @ self.G_R          # (..., k_R)
            u_anc = x_anc @ self.params["P"].T
            return u_anc @ self.G_L.T, {"x_anc": x_anc}
        if self.mode == "green_ridge":
            y, x_anc = V29.elastic_green_ridge_linear_fwd(
                x, self.G_L, self.G_R, self.params["P"], self.params["g1"], self.params["g2"], include_ridge=True
            )
            return y, {"x_anc": x_anc}
        if self.mode == "gravity3d":
            W = V29.materialize_3d_screened_gravity_W(**self.params)
            return x @ W.T, {"W": W}
        raise RuntimeError(self.mode)

    def bwd_x_and_intra_grads(
        self, dy: t.Tensor, x: t.Tensor, cache: dict, need_dx: bool = True, need_grads: bool = True
    ) -> tuple[t.Tensor | None, dict[str, t.Tensor]]:
        """Computes `(dx, intra_param_grads)` without materializing `W` for `lora`, `subspace`, and `green_ridge`."""
        grads: dict[str, t.Tensor] = {}
        dy2 = dy.reshape(-1, self.d_out)
        x2 = x.reshape(-1, self.d_in)

        if self.mode == "dense":
            if need_grads:
                grads["W"] = dy2.T @ x2
            dx = (dy @ self.params["W"]) if need_dx else None
            return dx, grads

        if self.mode == "lora":
            A, B = self.params["A"], self.params["B"]
            h2 = cache["h"].reshape(-1, self.r_lora)
            dy_A = dy @ A                 # (..., r)
            if need_grads:
                grads["A"] = dy2.T @ h2
                grads["B"] = x2.T @ dy_A.reshape(-1, self.r_lora)
            dx = (dy_A @ B.T) if need_dx else None
            return dx, grads

        if self.mode == "subspace":
            dy_anc = dy @ self.G_L        # (..., k_L)
            if need_grads:
                grads["P"] = dy_anc.reshape(-1, self.k_L).T @ cache["x_anc"].reshape(-1, self.k_R)
            dx = ((dy_anc @ self.params["P"]) @ self.G_R.T) if need_dx else None
            return dx, grads

        if self.mode == "green_ridge":
            dy_anc = dy @ self.G_L        # (..., k_L)
            dx_ridge, gg1, gg2 = V29.geodesic_ridge_bwd(
                dy, x, self.params["g1"], self.params["g2"], self.d_out, self.d_in, need_dx=need_dx
            )
            if need_grads:
                grads["P"] = dy_anc.reshape(-1, self.k_L).T @ cache["x_anc"].reshape(-1, self.k_R)
                grads["g1"] = gg1
                grads["g2"] = gg2
            dx = (((dy_anc @ self.params["P"]) @ self.G_R.T) + dx_ridge) if need_dx else None
            return dx, grads

        if self.mode == "gravity3d":
            if need_grads:
                dW = dy2.T @ x2
                grads = V29.grad_3d_screened_gravity_from_dW(dW, **self.params)
            dx = (dy @ cache["W"]) if need_dx else None
            return dx, grads

        raise RuntimeError(self.mode)

    def cross_grads_from_dW(self, dW_cross: t.Tensor) -> dict[str, t.Tensor]:
        """Projects cross-window `dW_cross` into parameter space for `dense`, `lora`, `subspace`, `gravity3d`."""
        if self.mode == "dense":
            return {"W": dW_cross}
        if self.mode == "lora":
            A, B = self.params["A"], self.params["B"]
            return {"A": dW_cross @ B, "B": dW_cross.T @ A}
        if self.mode == "subspace":
            return {"P": self.G_L.T @ dW_cross @ self.G_R}
        if self.mode == "gravity3d":
            return V29.grad_3d_screened_gravity_from_dW(dW_cross, **self.params)
        if self.mode == "green_ridge":
            idx = t.arange(self.d_out, device=dW_cross.device)
            j2 = (idx - 1) % self.d_in
            return {
                "P": self.G_L.T @ dW_cross @ self.G_R,
                "g1": dW_cross[idx, idx],
                "g2": dW_cross[idx, j2],
            }
        raise RuntimeError(self.mode)


# ======================================================================================
# 2. Experiment A-1: `Regime II-RankStress` (`8` Concurrent Orthogonal Entities, `d=64`)
# ======================================================================================
def build_regime2_rankstress_stream(
    delta: int, B: int, n_windows: int, W: int, seed: int
) -> tuple[t.Tensor, t.Tensor]:
    """
    Continuous unsegmented associative overwrite stream (`d_raw = 63` + `1` local RMS channel `s_t` -> `d_x = 64`):
      - Unknown Haar-random rotated 63-D orthogonal basis `Q_orth in O(63)` (`0` axis-alignment bias!).
      - `8` concurrent orthogonal entities (`4` disjoint pairs/lanes ALL simultaneously active in memory ->
        `Flat LoRA r = 4` has `60/64` key/value dims dead and can span at most `4` of the `8` entity/class directions!)
        and `8` orthogonal value classes (`8`-way classification -> chance = `12.50%`).
      - Plus `45-D` loud on-event orthogonal nuisance (`RMS ~ 3.2`) passing through saturating `tanh(Wv x_t)`.
      - Every target entity `e_star` undergoes initial write `(e_star, cls_init)` at `t_0`, partner interference
        at `t_0 + 0.22 * Delta`, mid-flight OVERWRITE `(e_star, cls_latest)` at `t_0 + 0.45 * Delta`
        (while 3 other lanes also write/overwrite in flight!), and query at `t_0 + Delta` -> `cls_latest`!
    """
    d_raw, n_entities, n_classes = 63, 8, 8
    T_tot = n_windows * W

    g_world = t.Generator(device="cpu").manual_seed(seed * 1301 + 41)
    Q_orth, _ = t.linalg.qr(t.randn(d_raw, d_raw, generator=g_world))
    Q_np = Q_orth.numpy().astype(np.float32)

    u_write = Q_np[:, 0]                                   # (63,)
    u_query = Q_np[:, 1]                                   # (63,)
    U_entity = Q_np[:, 2 : 2 + n_entities].T               # (8, 63)
    U_class = Q_np[:, 2 + n_entities : 2 + n_entities + n_classes].T  # (8, 63)
    U_nuis = Q_np[:, 2 + n_entities + n_classes :].T       # (45, 63) orthogonal nuisance subspace!
    n_nuis = U_nuis.shape[0]

    rng = np.random.default_rng(seed * 317 + 23)
    X = rng.normal(0.0, 0.165, size=(B, T_tot, d_raw)).astype(np.float32)
    Y = np.full((B, T_tot), -100, dtype=np.int64)

    n_lanes = 4  # 4 concurrent lanes = ALL 8 orthogonal entities simultaneously live in memory!
    lane_stride = max(16, (delta + 24) // n_lanes)
    nuis_scale = 3.2 / math.sqrt(float(n_nuis))

    for b in range(B):
        for lane in range(n_lanes):
            e_pair = (2 * lane, 2 * lane + 1)
            t_cur = int(((b * n_lanes + lane) * lane_stride) // max(1, B)) + lane * 9 + int(rng.integers(0, 6))
            while t_cur + delta < T_tot:
                q_idx = t_cur + delta
                while q_idx < T_tot - 1 and Y[b, q_idx] != -100:
                    q_idx += 1
                if Y[b, q_idx] != -100:
                    break
                e_star = e_pair[int(rng.integers(0, 2))]
                e_other = e_pair[1] if e_star == e_pair[0] else e_pair[0]
                cls_init = int(rng.integers(0, n_classes))
                cls_latest = (cls_init + int(rng.integers(1, n_classes))) % n_classes

                nuis0 = (rng.normal(0.0, nuis_scale, size=(n_nuis,)).astype(np.float32)) @ U_nuis
                nuis1 = (rng.normal(0.0, nuis_scale, size=(n_nuis,)).astype(np.float32)) @ U_nuis
                nuis2 = (rng.normal(0.0, nuis_scale, size=(n_nuis,)).astype(np.float32)) @ U_nuis

                X[b, t_cur] = 2.4 * u_write + 2.5 * U_entity[e_star] + 2.1 * U_class[cls_init] + nuis0
                t_int = min(q_idx - 4, t_cur + max(4, int(0.22 * delta)))
                X[b, t_int] = 2.4 * u_write + 2.5 * U_entity[e_other] + 2.1 * U_class[int(rng.integers(0, n_classes))] + nuis1
                t_ow = min(q_idx - 2, t_cur + max(8, int(0.45 * delta)))
                X[b, t_ow] = 2.4 * u_write + 2.5 * U_entity[e_star] + 2.1 * U_class[cls_latest] + nuis2

                # Query token (norm ~ sqrt(1.6^2 + 1.8^2) = 2.41 < 2.85 threshold -> s_t == 0.0!):
                X[b, q_idx] = 1.6 * u_query + 1.8 * U_entity[e_star]
                Y[b, q_idx] = cls_latest
                t_cur = q_idx + int(rng.integers(10, 22))

    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    s_chan = np.maximum(norms - 2.85, 0.0).astype(np.float32)
    X_full = np.concatenate([X, s_chan], axis=-1)  # (B, T_tot, 64)

    X_t = t.from_numpy(X_full).view(B, n_windows, W, d_raw + 1).permute(1, 0, 2, 3).contiguous()
    Y_t = t.from_numpy(Y).view(B, n_windows, W).permute(1, 0, 2).contiguous()
    return X_t, Y_t


def advance_ek_ridge_1d_shared(
    GS_0: t.Tensor,
    cb: tuple,
    xc_full: t.Tensor,
    h_off: int,
    tK: t.Tensor,
    nK: t.Tensor,
    uK: t.Tensor,
    rot: t.Tensor | None,
    r_st: dict,
    device: t.device,
) -> tuple[t.Tensor, t.Tensor]:
    """Exact `1D` Geodesic Ridge Key RTRL (`0` `U_A` sketch variance, `0` `d x d` matrix!)."""
    (S_prev_all, Ka, _, ba, _, _, T_inv_all, U_err_all, _, _, _), (L_strict, _, lp1, le, lC) = cb
    ic = GS_0.is_complex()
    dt = GS_0.dtype
    B, Hs_c, _, W, dk = Ka.shape
    U_L = r_st["U_L"].to(dt)
    m_L = U_L.shape[2]
    GL = t.matmul(U_L, GS_0)
    GL_c = GL.conj() if ic else GL

    if ic:
        gg1 = t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g1"]).real.reshape(Hs_c * dk)
        gg2 = t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g2"]).real.reshape(Hs_c * dk)
    else:
        gg1 = t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g1"]).reshape(Hs_c * dk)
        gg2 = t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g2"]).reshape(Hs_c * dk)

    Ka_c = Ka.conj() if ic else Ka
    ba_row, ba_col = ba.unsqueeze(-2).to(dt), ba.unsqueeze(-1).to(dt)
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba_col) * Ka_c)
    eye_dk = t.eye(dk, device=device, dtype=dt)
    A_s = (lC * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)

    S_tk = t.matmul(U_L.unsqueeze(2), S_prev_all)
    U_tk = t.matmul(U_err_all, U_L.transpose(-1, -2).unsqueeze(2))
    P_k = (lp1.unsqueeze(-1) * S_tk.unsqueeze(3) + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs_c, 1, W, m_L * dk)).view(B, Hs_c, 1, W, m_L, dk)).squeeze(2)
    R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs_c, 1, W, dk * dk)).view(B, Hs_c, 1, W, dk, dk)
    R_prop = (ba_col.unsqueeze(-1) * (le.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut)).squeeze(2)

    Phi_p = -P_k.unsqueeze(-1) * W_eff.squeeze(2).unsqueeze(3).unsqueeze(3)
    Phi_m = U_tk.squeeze(2).unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(3)
    Psi = (rot.unsqueeze(3).unsqueeze(-1) * Phi_p + rot.conj().unsqueeze(3).unsqueeze(-1) * Phi_m) if (ic and rot is not None) else (Phi_p + Phi_m)
    s_a = ((1.0 - tK * tK) / nK).unsqueeze(3).unsqueeze(-1).to(dt)
    uK_c = uK.unsqueeze(3).unsqueeze(-1).to(dt)
    Om_k = s_a * (Psi - (Psi * uK_c).sum(dim=-2, keepdim=True) * uK_c)

    xc_roll = t.roll(xc_full, shifts=1, dims=-1)
    sl = slice(h_off * dk, (h_off + Hs_c) * dk)
    x1_h = xc_full[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
    x2_h = xc_roll[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
    dEk_g1 = t.einsum("bhla,bhlmaj->bhamj", x1_h, Om_k)
    dEk_g2 = t.einsum("bhla,bhlmaj->bhamj", x2_h, Om_k)
    r_st["Ek_g1"] = t.matmul(r_st["Ek_g1"].reshape(B, Hs_c, dk * m_L, dk), A_s).view(B, Hs_c, dk, m_L, dk) + dEk_g1
    r_st["Ek_g2"] = t.matmul(r_st["Ek_g2"].reshape(B, Hs_c, dk * m_L, dk), A_s).view(B, Hs_c, dk, m_L, dk) + dEk_g2
    return gg1, gg2


def advance_ephs_dualsketch_on_xc(GS_0: t.Tensor, cb: tuple, xc_full: t.Tensor, dphi_dz: t.Tensor, r_st: dict, device: t.device) -> t.Tensor:
    """Exact rank-factored dual-sketched `Ephs` advance on `xc_full` (`d_in`) when `Ek` runs in `k_R` anchor space."""
    (S_prev_all, Ka, _, ba, _, _, T_inv_all, U_err_all, _, _, _), (L_strict, _, lp1, le, lC) = cb
    dt = GS_0.dtype
    B, Hs_c, _, W, dk = Ka.shape
    d_in = xc_full.shape[-1]
    U_L_r, U_A_r = r_st["U_L"], r_st["U_A"]
    U_L = U_L_r.to(dt)
    m_L, m_A = U_L_r.shape[2], U_A_r.shape[2]

    G_L = t.matmul(U_L, GS_0)
    Mp_r = t.einsum("bhmj,bhmrpj->bhrp", G_L.conj(), r_st["Ephs"]).real
    gWphs_cross = t.matmul(U_A_r.transpose(-1, -2), Mp_r).sum(dim=0)

    Ka_c = Ka.conj()
    ba_row, ba_col = ba.unsqueeze(-2).to(dt), ba.unsqueeze(-1).to(dt)
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba_col) * Ka_c)
    eye_dk = t.eye(dk, device=device, dtype=dt)
    A_suf = (lC * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)

    S_tk = t.matmul(U_L.unsqueeze(2), S_prev_all)
    U_tk = t.matmul(U_err_all, U_L.transpose(-1, -2).unsqueeze(2))
    P_seq = (lp1.unsqueeze(-1) * S_tk.unsqueeze(3) + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs_c, 1, W, m_L * dk)).view(B, Hs_c, 1, W, m_L, dk)).squeeze(2)
    R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs_c, 1, W, dk * dk)).view(B, Hs_c, 1, W, dk, dk)
    R_prop_seq = (ba_col.unsqueeze(-1) * (le.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut)).squeeze(2)

    K_seq = Ka.reshape(B, Hs_c, W, dk)
    kdphi = (1j * K_seq) * dphi_dz.to(dt)
    w_phs = U_A_r.to(dt).unsqueeze(2) * kdphi.unsqueeze(3)
    Cp_plus = t.matmul(P_seq, w_phs.transpose(-1, -2))
    Cp_minus = t.matmul(w_phs.conj(), R_prop_seq)
    Omega_phs_dual = (-Cp_plus.unsqueeze(-1) * W_eff.squeeze(2).unsqueeze(3).unsqueeze(4)) + (U_tk.squeeze(2).unsqueeze(-1).unsqueeze(-1) * Cp_minus.unsqueeze(3))
    Omp_r = t.view_as_real(Omega_phs_dual.reshape(B, Hs_c, W, m_L * m_A * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs_c * m_L * m_A * dk * 2)
    dEp = t.view_as_complex(t.bmm(xc_full.transpose(1, 2), Omp_r).view(B, d_in, Hs_c, m_L, m_A, dk, 2).permute(0, 2, 3, 4, 1, 5, 6).contiguous())
    r_st["Ephs"] = t.matmul(r_st["Ephs"].reshape(B, Hs_c, m_L * m_A * d_in, dk), A_suf).view(B, Hs_c, m_L, m_A, d_in, dk) + dEp
    return gWphs_cross


class SongRyeonR29RankStressCell:
    """
    `0%`-Autograd Event-Clocked Complex WY Fast-Weight Cell (`d_x = 64, H = 4, dk = 16 -> d = 64`)
    comparing the 6 `R29` parameterizations on `Wq, Wk, Wv` (`64 x 64` each) under 100% identical
    `Theorem R28-2` `GateSeparatedSubtractiveAdapter`, event-clocked WY dynamics, and RMS-calibrated AdamW!
    - For `5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL`, executes **Matrix-Free Anchor-Space Forward RTRL**
      (`Ev_anc_diag` in `k_R=20` anchor space + `Ek_P` in `19x20` anchor space + `1D` geodesic ridge traces)!
    """

    def __init__(self, arm: str, d_x: int, n_cls: int, seed: int, device: t.device):
        self.arm = arm
        self.d_x = d_x
        self.n_cls = n_cls
        self.device = device
        self.H, self.h_re, self.h_cp, self.dk = 4, 2, 2, 16
        self.d = self.H * self.dk  # 64
        self.d_cp = self.h_cp * self.dk  # 32
        self.phi_bound = 0.40 * math.pi
        self.base_lr = 4.8e-3
        self.content_wd = 0.03

        self.adapter = V28.GateSeparatedSubtractiveAdapter(d_x, device=device, dtype=t.float32)
        sx = 1.0 / math.sqrt(float(d_x))
        sd = math.sqrt(float(self.dk) / 8.0) / math.sqrt(float(self.d))

        self.Wq_op = ParameterizedMatrixR29(arm, self.d, d_x, seed + 101, device, t.float32, target_std=sx)
        self.Wk_op = ParameterizedMatrixR29(arm, self.d, d_x, seed + 202, device, t.float32, target_std=sx)
        self.Wv_op = ParameterizedMatrixR29(arm, self.d, d_x, seed + 303, device, t.float32, target_std=1.20 * sx)

        g = t.Generator(device="cpu").manual_seed(seed + 404)
        Wb_i = (t.randn(self.H, d_x, generator=g) * (0.25 * sx)).to(device)
        Wb_i[:, -1] = 5.8
        bb_i = t.tensor([-10.5, -11.8, -10.5, -11.8], dtype=t.float32, device=device)
        self.aux_params = {
            "Wbeta": Wb_i,
            "bbeta": bb_i,
            "Wphs": (t.randn(self.d_cp, d_x, generator=g) * (0.35 * sx)).to(device),
            "Wo": (t.randn(n_cls, self.d, generator=g) * sd).to(device),
            "bo": t.zeros(n_cls, device=device),
        }
        self.nu_re = t.tensor([-0.06, -0.005], dtype=t.float32, device=device)
        self.nu_cp = t.complex(t.tensor([-0.05, -0.005], device=device), t.tensor([0.12, -0.03], device=device))

        # Collect flat optimizer registry with calibrated step multipliers (`raw_ell` gentle 0.2x so screening never explodes!):
        self.opt_entries: list[tuple[str, t.Tensor, float, bool]] = []
        for pfx, op in (("Wq", self.Wq_op), ("Wk", self.Wk_op), ("Wv", self.Wv_op)):
            for k_p, ten in op.params.items():
                if k_p == "raw_ell":
                    mult = 0.20
                elif k_p in ("X", "Y"):
                    mult = 1.45
                else:
                    mult = min(2.2, max(1.0, op.init_rms[k_p] / op.target_std))
                self.opt_entries.append((f"{pfx}.{k_p}", ten, self.base_lr * mult, op.apply_wd[k_p]))
        for k_a, ten in self.aux_params.items():
            wd_flag = k_a in ("Wphs", "Wo")
            self.opt_entries.append((k_a, ten, self.base_lr, wd_flag))

        self.m_opt = {name: t.zeros_like(ten) for name, ten, _, _ in self.opt_entries}
        self.v_opt = {name: t.zeros_like(ten) for name, ten, _, _ in self.opt_entries}
        self.step_num = 0

    def param_summary(self) -> dict:
        qkv_p = self.Wq_op.num_params() + self.Wk_op.num_params() + self.Wv_op.num_params()
        aux_p = sum(v.numel() for v in self.aux_params.values())
        return {
            "per_qkv_matrix_params": self.Wk_op.num_params(),
            "compressed_qkv_total_params": qkv_p,
            "qkv_compression_ratio_x": round(12288.0 / float(qkv_p), 3),
            "shared_aux_params": aux_p,
            "total_trainable_params": qkv_p + aux_p,
        }

    def init_state(self, B: int) -> dict:
        g_re = t.Generator(device="cpu").manual_seed(9301)
        g_cp = t.Generator(device="cpu").manual_seed(9402)
        # EXACT Full-Rank Forward RTRL (`m_L = dk = 16, m_A = dk = 16`, ZERO sketch variance confound across all 6 arms!):
        m_L, m_A, m_g = self.dk, self.dk, 8
        UL_re, UA_re = V28.sample_dual_hadamard_sketches(B, self.h_re, self.dk, m_L, m_A, self.device, t.float32, g_re)
        UL_cp, UA_cp = V28.sample_dual_hadamard_sketches(B, self.h_cp, self.dk, m_L, m_A, self.device, t.float32, g_cp)
        Ug_re = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_g, self.device, t.float32)
        Ug_cp = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_g, self.device, t.float32)

        use_anchor = (self.Wk_op.mode == "green_ridge")
        feat_dim_k = self.Wk_op.k_R if use_anchor else self.d_x
        feat_dim_v = self.Wv_op.k_R if use_anchor else self.d_x

        st = {
            "use_anchor": use_anchor,
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "rtrl_re": {
                "Z": None,
                "Ev_diag": t.zeros(B, self.h_re, self.dk, feat_dim_v, self.dk, device=self.device),
                "U_L": UL_re,
                "U_A": UA_re,
                "U_g": Ug_re,
                "Ek": t.zeros(B, self.h_re, m_L, m_A, feat_dim_k, self.dk, device=self.device),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_re, m_g, self.d_x, self.dk, device=self.device),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device),
            },
            "rtrl_cp": {
                "Z": None,
                "Ev_diag": t.zeros(B, self.h_cp, self.dk, feat_dim_v, self.dk, device=self.device, dtype=t.complex64),
                "U_L": UL_cp,
                "U_A": UA_cp,
                "U_g": Ug_cp,
                "Ek": t.zeros(B, self.h_cp, m_L, m_A, feat_dim_k, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": t.zeros(B, self.h_cp, m_L, m_A, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "EWb": t.zeros(B, self.h_cp, m_g, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
            },
        }
        if use_anchor:
            for side, Hs_s, dt in (("rtrl_re", self.h_re, t.float32), ("rtrl_cp", self.h_cp, t.complex64)):
                st[side]["Ev_g1"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ev_g2"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g1"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g2"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
        return st

    def _advance_ev_and_ridge(
        self, GS_0: t.Tensor, cb: tuple, x_feat_v: t.Tensor, xc_full: t.Tensor, h_off: int, tV_s: t.Tensor, r_st: dict, use_anchor: bool
    ):
        (_, Ka, _, ba, _, _, T_inv_all, _, _, _, _), (_, _, lp1, le, lC) = cb
        ic = GS_0.is_complex()
        dt = GS_0.dtype
        B, Hs_c, _, W, dk = Ka.shape
        fd = x_feat_v.shape[-1]

        Ev_p = r_st["Ev_diag"]  # (B, Hs_c, dk_a, fd, dk_j)
        gWv_feat = t.einsum("bhaj,bhapj->hap", GS_0.conj(), Ev_p).real if ic else t.einsum("bhaj,bhapj->hap", GS_0, Ev_p)

        Ka_c = Ka.conj() if ic else Ka
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba.unsqueeze(-1).to(dt)) * Ka_c)
        A_s = (lC * t.eye(dk, device=self.device, dtype=dt).view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)
        dtV = (1.0 - tV_s * tV_s).to(dt)                                          # (B, Hs_c, W, dk_a)
        Om_v = dtV.unsqueeze(-1) * W_eff.reshape(B, Hs_c, W, dk).unsqueeze(-2)    # (B, Hs_c, W, dk_a, dk_j)

        if ic:
            Om_r = t.view_as_real(Om_v.reshape(B, Hs_c, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs_c * dk * dk * 2)
            dEv = t.view_as_complex(t.bmm(x_feat_v.transpose(1, 2), Om_r).view(B, fd, Hs_c, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        else:
            Om_f = Om_v.reshape(B, Hs_c, W, dk * dk).permute(0, 2, 1, 3).reshape(B, W, Hs_c * dk * dk)
            dEv = t.bmm(x_feat_v.transpose(1, 2), Om_f).view(B, fd, Hs_c, dk, dk).permute(0, 2, 3, 1, 4).contiguous()
        r_st["Ev_diag"] = t.matmul(Ev_p.reshape(B, Hs_c, dk * fd, dk), A_s).view(B, Hs_c, dk, fd, dk) + dEv

        gg1_v, gg2_v = None, None
        if use_anchor:
            if ic:
                gg1_v = (GS_0.conj() * r_st["Ev_g1"]).real.sum(dim=(0, -1)).reshape(Hs_c * dk)
                gg2_v = (GS_0.conj() * r_st["Ev_g2"]).real.sum(dim=(0, -1)).reshape(Hs_c * dk)
            else:
                gg1_v = (GS_0 * r_st["Ev_g1"]).sum(dim=(0, -1)).reshape(Hs_c * dk)
                gg2_v = (GS_0 * r_st["Ev_g2"]).sum(dim=(0, -1)).reshape(Hs_c * dk)

            xc_roll = t.roll(xc_full, shifts=1, dims=-1)
            sl = slice(h_off * dk, (h_off + Hs_c) * dk)
            x1_h = xc_full[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
            x2_h = xc_roll[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
            dEv_g1 = (x1_h.unsqueeze(-1) * Om_v).sum(dim=2)
            dEv_g2 = (x2_h.unsqueeze(-1) * Om_v).sum(dim=2)
            r_st["Ev_g1"] = t.matmul(r_st["Ev_g1"], A_s) + dEv_g1
            r_st["Ev_g2"] = t.matmul(r_st["Ev_g2"], A_s) + dEv_g2

        return gWv_feat, gg1_v, gg2_v

    def _advance_ek_ridge_1d(
        self, GS_0: t.Tensor, cb: tuple, xc_full: t.Tensor, h_off: int, tK: t.Tensor, nK: t.Tensor, uK: t.Tensor, rot: t.Tensor | None, r_st: dict
    ) -> tuple[t.Tensor, t.Tensor]:
        return advance_ek_ridge_1d_shared(GS_0, cb, xc_full, h_off, tK, nK, uK, rot, r_st, self.device)

    def step_window(self, xw_in: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        xc = self.adapter.adapt_window(xw_in, update_ema=True)
        B, W, _ = xc.shape
        C = 64
        ap = self.aux_params

        Qr_lin, c_q = self.Wq_op.fwd(xc)
        Kr_lin, c_k = self.Wk_op.fwd(xc)
        Vr_lin, c_v = self.Wv_op.fwd(xc)

        Qr = Qr_lin.view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = Kr_lin.view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        tV = t.tanh(Vr_lin.view(B, W, self.H, self.dk).permute(0, 2, 1, 3))
        beta = t.sigmoid(xw_in @ ap["Wbeta"].T + ap["bbeta"]).permute(0, 2, 1)

        th_phs = t.tanh((xc @ ap["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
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
        logits = R_mix @ ap["Wo"].T + ap["bo"]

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

        g_Wo = dlogits.reshape(-1, self.n_cls).T @ R_mix.reshape(-1, self.d)
        g_bo = dlogits.reshape(-1, self.n_cls).sum(0)
        dR_mix = (dlogits @ ap["Wo"]).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)

        use_anchor = st["use_anchor"]
        x_feat_k = c_k["x_anc"] if use_anchor else xc
        x_feat_v = c_v["x_anc"] if use_anchor else xc

        # Exact Anchor-Space-Aware Forward RTRL (`xn_content = x_anc` when `use_anchor`, `xn_gate = xw_in`, `xn_phs = xc`):
        intra_re, cross_re = causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
            dR_mix[:, : self.h_re], cb_re, x_feat_k, tK_re, nK_re, K_re, None, None,
            st["rtrl_re"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, xn_phs=xc
        )
        intra_cp, cross_cp = causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
            dR_mix[:, self.h_re :].to(t.complex64), cb_cp, x_feat_k, tK_cp, nK_cp, uK_cp, rot, dphi_dz,
            st["rtrl_cp"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, xn_phs=xc
        )
        gWphs_cr = cross_cp["gWphs"]
        if use_anchor:
            gg1_k_re, gg2_k_re = self._advance_ek_ridge_1d(intra_re["GS_0"], cb_re, xc, 0, tK_re, nK_re, K_re, None, st["rtrl_re"])
            gg1_k_cp, gg2_k_cp = self._advance_ek_ridge_1d(intra_cp["GS_0"], cb_cp, xc, self.h_re, tK_cp, nK_cp, uK_cp, rot, st["rtrl_cp"])

        gWv_re, gg1_v_re, gg2_v_re = self._advance_ev_and_ridge(intra_re["GS_0"], cb_re, x_feat_v, xc, 0, tV_re, st["rtrl_re"], use_anchor)
        gWv_cp, gg1_v_cp, gg2_v_cp = self._advance_ev_and_ridge(intra_cp["GS_0"], cb_cp, x_feat_v, xc, self.h_re, tV_cp, st["rtrl_cp"], use_anchor)

        if valid.any():
            dQ_re, dK_re, dV_re = intra_re["dQa"], intra_re["dKa"], intra_re["dVa"]
            dQ_cp, dK_cp, dV_cp = intra_cp["dQa"], intra_cp["dKa"], intra_cp["dVa"]

            dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
            duQ_cp = (dQ_cp.conj() * rot).real
            dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
            dQr_seq = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)

            dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
            duK_cp = (dK_cp.conj() * rot).real
            dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp
            dKr_seq = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
            dVr_seq = (t.cat([dV_re, dV_cp.real], dim=1) * (1.0 - tV * tV)).permute(0, 2, 1, 3).reshape(B, W, self.d)

            dB_intra = t.cat([intra_re["dBeta_raw"], intra_cp["dBeta_raw"]], dim=1).permute(0, 2, 1).reshape(-1, self.H)
            dphs = (((dQ_cp.conj() * (1j * Q_cp) + dK_cp.conj() * (1j * K_cp)).real) * dphi_dz).permute(0, 2, 1, 3).reshape(-1, self.d_cp)

            _, g_Wq = self.Wq_op.bwd_x_and_intra_grads(dQr_seq, xc, c_q, need_dx=False, need_grads=True)
            _, g_Wk = self.Wk_op.bwd_x_and_intra_grads(dKr_seq, xc, c_k, need_dx=False, need_grads=True)
            _, g_Wv = self.Wv_op.bwd_x_and_intra_grads(dVr_seq, xc, c_v, need_dx=False, need_grads=True)

            if use_anchor:
                # Matrix-free Anchor-Space cross-window accumulation (`0` `64 x 64` matrix formed!):
                gWk_anc = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.Wk_op.k_R)
                g_Wk["P"].add_(self.Wk_op.G_L.T @ gWk_anc)
                g_Wk["g1"].add_(t.cat([gg1_k_re, gg1_k_cp], dim=0))
                g_Wk["g2"].add_(t.cat([gg2_k_re, gg2_k_cp], dim=0))

                gWv_anc = t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.Wv_op.k_R)
                g_Wv["P"].add_(self.Wv_op.G_L.T @ gWv_anc)
                g_Wv["g1"].add_(t.cat([gg1_v_re, gg1_v_cp], dim=0))
                g_Wv["g2"].add_(t.cat([gg2_v_re, gg2_v_cp], dim=0))
            else:
                gWk_cr_mat = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.d_x)
                for k_p, gv in self.Wk_op.cross_grads_from_dW(gWk_cr_mat).items():
                    g_Wk[k_p].add_(gv)
                gWv_cr_mat = t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.d_x)
                for k_p, gv in self.Wv_op.cross_grads_from_dW(gWv_cr_mat).items():
                    g_Wv[k_p].add_(gv)

            xc2 = xc.reshape(-1, self.d_x)
            xin2 = xw_in.reshape(-1, self.d_x)
            all_grads: dict[str, t.Tensor] = {}
            for k_p, gv in g_Wq.items():
                all_grads[f"Wq.{k_p}"] = gv
            for k_p, gv in g_Wk.items():
                all_grads[f"Wk.{k_p}"] = gv
            for k_p, gv in g_Wv.items():
                all_grads[f"Wv.{k_p}"] = gv
            all_grads["Wo"] = g_Wo
            all_grads["bo"] = g_bo
            all_grads["Wbeta"] = dB_intra.T @ xin2 + t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0)
            all_grads["bbeta"] = dB_intra.sum(0) + t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0)
            all_grads["Wphs"] = dphs.T @ xc2 + gWphs_cr.reshape(self.d_cp, self.d_x)
            self._adamw_step(all_grads)

        return hits, loss_val

    def _adamw_step(self, grads: dict[str, t.Tensor]) -> None:
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
        for name, ten, lr_eff, use_wd in self.opt_entries:
            gr = grads[name]
            gn = gr.norm()
            gr = gr * (3.0 / gn.clamp_min(1e-14)).clamp_max(1.0)
            if use_wd and self.content_wd > 0.0:
                ten.mul_(1.0 - lr_eff * self.content_wd)
            self.m_opt[name].mul_(b1).add_(gr, alpha=1.0 - b1)
            self.v_opt[name].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
            ten.addcdiv_(self.m_opt[name], (self.v_opt[name].sqrt() / math.sqrt(bc2)).add_(1e-12), value=-lr_eff / bc1)

    def audit_learned_ranks(self) -> dict:
        Wk_mat = self.Wk_op.materialize_W(as_fp64=True)
        Wv_mat = self.Wv_op.materialize_W(as_fp64=True)
        Wq_mat = self.Wq_op.materialize_W(as_fp64=True)
        er_k, rk_k, _, _ = V29.shannon_erank(Wk_mat)
        er_v, rk_v, _, _ = V29.shannon_erank(Wv_mat)
        er_q, rk_q, _, _ = V29.shannon_erank(Wq_mat)
        return {
            "matrix_rank_Wk": rk_k,
            "matrix_rank_Wv": rk_v,
            "matrix_rank_Wq": rk_q,
            "erank_Wk": round(er_k, 3),
            "erank_Wv": round(er_v, 3),
            "erank_Wq": round(er_q, 3),
        }


def run_experiment_a1_rankstress(device: t.device, seeds: list[int], deltas: list[int], out: dict, out_path: Path) -> None:
    cfg = {
        1024: {"B": 64, "warmup_win": 20, "train_win": 320, "eval_win": 48, "train_cycles_x_delta": 20.0},
        2048: {"B": 64, "warmup_win": 36, "train_win": 544, "eval_win": 64, "train_cycles_x_delta": 17.0},
    }
    W = 64
    out.setdefault("experiment_a1_regime2_rankstress", {"config": cfg, "n_entities": 8, "n_classes": 8, "chance_pct": 12.5, "by_delta": {}})

    for delta in deltas:
        d_key = f"Delta_{delta}"
        c = cfg[delta]
        B, ww, tw, ew = c["B"], c["warmup_win"], c["train_win"], c["eval_win"]
        out["experiment_a1_regime2_rankstress"]["by_delta"].setdefault(d_key, {})

        # Pre-generate streams once per seed in host RAM so all 6 arms see BIT-IDENTICAL data:
        streams = {s: build_regime2_rankstress_stream(delta, B, ww + tw + ew, W, s) for s in seeds}

        for arm in ARMS_R29A:
            if arm in out["experiment_a1_regime2_rankstress"]["by_delta"][d_key]:
                continue
            per_seed = []
            p_meta = None
            for s in seeds:
                t.set_grad_enabled(False)
                gc.collect()
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats(device)

                X_s, Y_s = streams[s]
                cell = SongRyeonR29RankStressCell(arm, d_x=64, n_cls=8, seed=s, device=device)
                if p_meta is None:
                    p_meta = cell.param_summary()
                st = cell.init_state(B)

                for w in range(ww):
                    cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=False)
                t.cuda.synchronize(device)
                t.cuda.reset_peak_memory_stats(device)

                t0 = time.perf_counter()
                for w in range(ww, ww + tw):
                    cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=True)
                t.cuda.synchronize(device)
                tr_sec = round(time.perf_counter() - t0, 3)
                peak_mib = round(t.cuda.max_memory_allocated(device) / (1024.0**2), 2)

                eval_hits = []
                for w in range(ww + tw, ww + tw + ew):
                    h, _ = cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=False)
                    eval_hits.extend(h)
                acc = round(100.0 * sum(eval_hits) / max(1, len(eval_hits)), 2)
                rk_info = cell.audit_learned_ranks()
                per_seed.append({
                    "seed": s,
                    "acc_pct": acc,
                    "n_eval_queries": len(eval_hits),
                    "train_sec": tr_sec,
                    "peak_vram_mib": peak_mib,
                    **rk_info,
                })
                del cell, st

            accs = [r["acc_pct"] for r in per_seed]
            erk = [r["erank_Wk"] for r in per_seed]
            erv = [r["erank_Wv"] for r in per_seed]
            secs = [r["train_sec"] for r in per_seed]
            mibs = [r["peak_vram_mib"] for r in per_seed]
            rec = {
                "param_budget": p_meta,
                "acc_mean_pct": round(statistics.mean(accs), 2),
                "acc_std_pct": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                "post_train_erank_Wk_mean": round(statistics.mean(erk), 2),
                "post_train_erank_Wv_mean": round(statistics.mean(erv), 2),
                "post_train_matrix_rank_Wk": per_seed[0]["matrix_rank_Wk"],
                "post_train_matrix_rank_Wv": per_seed[0]["matrix_rank_Wv"],
                "train_sec_mean": round(statistics.mean(secs), 3),
                "peak_vram_mib_mean": round(statistics.mean(mibs), 2),
                "per_seed": per_seed,
            }
            out["experiment_a1_regime2_rankstress"]["by_delta"][d_key][arm] = rec
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
            print(
                f"[A-1 {d_key} | {arm}] acc = {rec['acc_mean_pct']:.2f}% +- {rec['acc_std_pct']:.2f}% | "
                f"rank(Wk)={rec['post_train_matrix_rank_Wk']} (erank={rec['post_train_erank_Wk_mean']:.1f}, Wv={rec['post_train_erank_Wv_mean']:.1f}) | "
                f"QKV_params={p_meta['compressed_qkv_total_params']} ({p_meta['qkv_compression_ratio_x']}x) | "
                f"time={rec['train_sec_mean']:.2f}s | VRAM={rec['peak_vram_mib_mean']:.1f} MiB",
                flush=True,
            )
        del streams
        gc.collect()


# ======================================================================================
# 3. Experiment A-2: 4-Layer `enwik8` Continuous Online Learning (`d=256, H=8, dk=32`)
# ======================================================================================
def rms_norm_fwd(x: t.Tensor, w: t.Tensor, eps: float = 1e-6) -> tuple[t.Tensor, t.Tensor]:
    rstd = t.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x * rstd) * w, rstd


def rms_norm_bwd(dy: t.Tensor, x: t.Tensor, w: t.Tensor, rstd: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    x_hat = x * rstd
    dw = (dy * x_hat).reshape(-1, x.shape[-1]).sum(dim=0)
    dx_hat = dy * w
    dx = rstd * (dx_hat - x_hat * (dx_hat * x_hat).mean(dim=-1, keepdim=True))
    return dx, dw


def gelu_tanh_fwd_deriv(z: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    c = math.sqrt(2.0 / math.pi)
    u = c * (z + 0.044715 * z * z * z)
    th = t.tanh(u)
    sech2 = 1.0 - th * th
    du = c * (1.0 + 3.0 * 0.044715 * z * z)
    y = 0.5 * z * (1.0 + th)
    dy = 0.5 * (1.0 + th) + 0.5 * z * sech2 * du
    return y, dy


class SongRyeonR29FourLayerEnwik8Organism:
    """
    `0%`-Autograd 4-Layer Event-Clocked Complex Householder WY Organism (`4L, d=256, H=8, dk=32`)
    trained online via **1-Hop Local Cortical Adjoint + All-4-Layer Dual-Sketched (`m_L=4, m_A=4`) Forward RTRL**!
      - Compresses ALL FOUR `256 x 256` core recurrent sublayer matrices `(Wq, Wk, Wv, Wo)` per layer (`1,048,576`
        dense params -> `~131,072` params = `8.00x` compression across arms `2..5b`).
      - For `5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL`, executes **Matrix-Free Anchor-Space Forward RTRL**
        (`Z_anc` and `Ek_anc` in `k_R = 88` anchor space + exact `1D` geodesic ridge traces)!
    """

    def __init__(self, arm: str, seed: int, device: t.device):
        self.arm = arm
        self.device = device
        self.D = 4
        self.d = 256
        self.d_ffn = 512
        self.H = 8
        self.h_re = 4
        self.h_cp = 4
        self.dk = 32
        self.d_cp = self.h_cp * self.dk  # 128
        self.phi_bound = 4.0 * math.pi / 9.0
        self.beta_skip = 0.50
        self.kappa_1hop = 1.25

        g = t.Generator(device="cpu").manual_seed(seed * 701 + 17)
        s_d = 1.0 / math.sqrt(float(self.d))
        s_ffn = 1.0 / math.sqrt(float(self.d_ffn))
        s_res = s_d / math.sqrt(2.0 * self.D)

        self.dense_params: dict[str, t.Tensor] = {
            "E_in": (t.randn(256, self.d, generator=g) * 0.12).to(device),
            "ln_out": t.ones(self.d, device=device),
            "E_out": (t.randn(256, self.d, generator=g) * (0.5 * s_d)).to(device),
        }
        self.core_ops: list[dict[str, ParameterizedMatrixR29]] = []
        self.nu_re, self.nu_cp = [], []

        hls_base = [32.0, 96.0, 288.0, 864.0]
        for l_idx in range(self.D):
            px = f"L{l_idx}."
            self.dense_params[px + "ln1"] = t.ones(self.d, device=device)
            cw = t.zeros(4, self.d, device=device)
            cw[0] = 0.70; cw[1] = 0.20; cw[2] = 0.07; cw[3] = 0.03
            self.dense_params[px + "conv4"] = cw

            ops_l = {
                "Wq": ParameterizedMatrixR29(arm, self.d, self.d, seed * 100 + l_idx * 11 + 1, device, t.float32, target_std=s_d),
                "Wk": ParameterizedMatrixR29(arm, self.d, self.d, seed * 100 + l_idx * 11 + 2, device, t.float32, target_std=s_d),
                "Wv": ParameterizedMatrixR29(arm, self.d, self.d, seed * 100 + l_idx * 11 + 3, device, t.float32, target_std=s_d),
                "Wo": ParameterizedMatrixR29(arm, self.d, self.d, seed * 100 + l_idx * 11 + 4, device, t.float32, target_std=s_res),
            }
            self.core_ops.append(ops_l)

            self.dense_params[px + "Wbeta"] = (t.randn(self.H, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.dense_params[px + "bbeta"] = t.linspace(-1.4, -2.2, self.H, device=device)
            self.dense_params[px + "Wphs"] = (t.randn(self.d_cp, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.dense_params[px + "Wphi"] = (t.randn(self.d_cp, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.dense_params[px + "bphi"] = t.zeros(self.d_cp, device=device)
            self.dense_params[px + "ln2"] = t.ones(self.d, device=device)
            self.dense_params[px + "W1"] = (t.randn(self.d_ffn, self.d, generator=g) * s_d).to(device)
            self.dense_params[px + "W2"] = (t.randn(self.d, self.d_ffn, generator=g) * (s_ffn / math.sqrt(2.0 * self.D))).to(device)

            hl_scale = 1.0 + 0.5 * l_idx
            hl_r = t.tensor([hls_base[0] * hl_scale, hls_base[1] * hl_scale, hls_base[2] * hl_scale, hls_base[3] * hl_scale], device=device)
            kap_r = (math.log(2.0) / hl_r) / 0.18
            self.nu_re.append(-kap_r)
            omg_c = t.tensor([0.18, -0.11, 0.05, -0.02], device=device) / (1.0 + 0.25 * l_idx)
            self.nu_cp.append(t.complex(-kap_r, omg_c))

        # Build flat MuP-AdamW registry (`0%` Autograd) with universal RMS-proportional LR calibration:
        base_2d = 1.35e-3
        base_1d = 1.80e-3
        self.opt_map: dict[str, tuple[t.Tensor, float, bool]] = {}
        for k, p in self.dense_params.items():
            is_1d = (p.ndim < 2) or ("conv4" in k) or (k == "E_in")
            lr_v = base_1d if is_1d else (1.10e-3 if k == "E_out" else base_2d)
            wd_flag = (p.ndim >= 2) and (k != "E_in") and ("conv4" not in k)
            self.opt_map[k] = (p, lr_v, wd_flag)

        for l_idx, ops_l in enumerate(self.core_ops):
            for m_name, op in ops_l.items():
                for k_p, ten in op.params.items():
                    if k_p == "raw_ell":
                        mult = 0.20
                    elif k_p in ("X", "Y"):
                        mult = 1.40
                    else:
                        mult = min(2.2, max(1.0, op.init_rms[k_p] / op.target_std))
                    self.opt_map[f"L{l_idx}.{m_name}.{k_p}"] = (ten, base_2d * mult, op.apply_wd[k_p])

        self.m_opt = {k: t.zeros_like(v[0]) for k, v in self.opt_map.items()}
        self.v_opt = {k: t.zeros_like(v[0]) for k, v in self.opt_map.items()}
        self.step_num = 0

    def param_summary(self) -> dict:
        core_p = sum(op.num_params() for ops_l in self.core_ops for op in ops_l.values())
        dense_p = sum(p.numel() for p in self.dense_params.values())
        return {
            "per_256x256_matrix_params": self.core_ops[0]["Wk"].num_params(),
            "compressed_4layer_qkvo_params": core_p,
            "qkvo_compression_ratio_x": round((4 * 4 * 256 * 256) / float(core_p), 3),
            "shared_ffn_embed_aux_params": dense_p,
            "total_trainable_params": core_p + dense_p,
        }

    def init_stream_state(self, B: int, seed: int) -> dict:
        m_L, m_A, m_g = 4, 4, 4
        use_anchor = (self.core_ops[0]["Wk"].mode == "green_ridge")
        fd = self.core_ops[0]["Wk"].k_R if use_anchor else self.d
        st = {
            "use_anchor": use_anchor,
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device) for _ in range(self.D)],
            "rtrl_re": [],
            "rtrl_cp": [],
        }
        for l_idx in range(self.D):
            g_re = t.Generator(device="cpu").manual_seed(seed * 31 + l_idx * 7 + 1)
            g_cp = t.Generator(device="cpu").manual_seed(seed * 31 + l_idx * 7 + 2)
            UL_r, UA_r = V28.sample_dual_hadamard_sketches(B, self.h_re, self.dk, m_L, m_A, self.device, t.float32, g_re)
            UL_c, UA_c = V28.sample_dual_hadamard_sketches(B, self.h_cp, self.dk, m_L, m_A, self.device, t.float32, g_cp)
            dre = {
                "Z": t.zeros(B, self.h_re, fd, self.dk, device=self.device),
                "U_L": UL_r,
                "U_A": UA_r,
                "U_g": UL_r,
                "Ek": t.zeros(B, self.h_re, m_L, m_A, fd, self.dk, device=self.device),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_re, m_g, self.d, self.dk, device=self.device),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device),
            }
            dcp = {
                "Z": t.zeros(B, self.h_cp, fd, self.dk, device=self.device, dtype=t.complex64),
                "U_L": UL_c,
                "U_A": UA_c,
                "U_g": UL_c,
                "Ek": t.zeros(B, self.h_cp, m_L, m_A, fd, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_cp, m_g, self.d, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
            }
            if use_anchor:
                dre["Z_g1"] = t.zeros(B, self.h_re, self.dk, self.dk, device=self.device)
                dre["Z_g2"] = t.zeros(B, self.h_re, self.dk, self.dk, device=self.device)
                dre["Ek_g1"] = t.zeros(B, self.h_re, self.dk, m_L, self.dk, device=self.device)
                dre["Ek_g2"] = t.zeros(B, self.h_re, self.dk, m_L, self.dk, device=self.device)
                dcp["Z_g1"] = t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64)
                dcp["Z_g2"] = t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64)
                dcp["Ek_g1"] = t.zeros(B, self.h_cp, self.dk, m_L, self.dk, device=self.device, dtype=t.complex64)
                dcp["Ek_g2"] = t.zeros(B, self.h_cp, self.dk, m_L, self.dk, device=self.device, dtype=t.complex64)
            st["rtrl_re"].append(dre)
            st["rtrl_cp"].append(dcp)
        return st

    def _update_subset(self, grads: dict[str, t.Tensor]) -> None:
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
        for k, gr in grads.items():
            ten, lr_v, wd_flag = self.opt_map[k]
            max_n = 2.5 * math.sqrt(float(ten.numel()) / 192.0)
            gn = gr.norm().clamp_min(1e-12)
            gr = gr * (max_n / gn).clamp_max(1.0)
            if wd_flag:
                ten.mul_(1.0 - lr_v * 0.02)
            self.m_opt[k].mul_(b1).add_(gr, alpha=1.0 - b1)
            if ".Wk." in k:
                mc = self.m_opt[k] / bc1
                self.v_opt[k].mul_(b2).addcmul_(mc, mc, value=1.0 - b2)
            else:
                self.v_opt[k].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
            ten.addcdiv_(self.m_opt[k], (self.v_opt[k].sqrt() / math.sqrt(bc2)).add_(1e-10), value=-lr_v / bc1)

    def _fwd_layer(self, l_idx: int, H_in: t.Tensor, y: t.Tensor, st: dict):
        B, L, _ = H_in.shape
        N_tok = float(B * L)
        px = f"L{l_idx}."
        dp = self.dense_params
        ops = self.core_ops[l_idx]

        xn_raw, rstd1 = rms_norm_fwd(H_in, dp[px + "ln1"])
        x_pad = t.cat([st["conv"][l_idx], xn_raw], dim=1)
        st["conv"][l_idx].copy_(xn_raw[:, -3:])
        cw = dp[px + "conv4"]
        xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]

        Qr_lin, c_q = ops["Wq"].fwd(xn)
        Kr_lin, c_k = ops["Wk"].fwd(xn)
        Vr_lin, c_v = ops["Wv"].fwd(xn)

        Qr = Qr_lin.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = Kr_lin.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Vr = Vr_lin.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        beta = t.sigmoid(xn @ dp[px + "Wbeta"].T + dp[px + "bbeta"]).permute(0, 2, 1)

        th_phs = t.tanh(xn @ dp[px + "Wphs"].T)
        phs_h = (self.phi_bound * th_phs).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        rot_in = t.polar(t.ones_like(phs_h), phs_h)

        tQ_re = t.tanh(Qr[:, : self.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
        tK_re = t.tanh(Kr[:, : self.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
        V_re = Vr[:, : self.h_re]

        tQ_cp = t.tanh(Qr[:, self.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
        tK_cp = t.tanh(Kr[:, self.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
        Q_cp = uQ_cp.to(t.complex64) * rot_in
        K_cp = uK_cp.to(t.complex64) * rot_in
        V_cp = Vr[:, self.h_re :].to(t.complex64)

        b_re, b_cp = beta[:, : self.h_re], beta[:, self.h_re :]
        R_re, sN_re, cb_re = V27.causal_wy_event_clocked_fwd(K_re, V_re, Q_re, b_re, b_re, self.nu_re[l_idx], st["re"][l_idx], 64, True)
        Z_cp, sN_cp, cb_cp = V27.causal_wy_event_clocked_fwd(K_cp, V_cp, Q_cp, b_cp, b_cp, self.nu_cp[l_idx], st["cp"][l_idx], 64, True)
        st["re"][l_idx].copy_(sN_re)
        st["cp"][l_idx].copy_(sN_cp)

        th_phi = t.tanh(xn @ dp[px + "Wphi"].T + dp[px + "bphi"])
        phi_h = (self.phi_bound * th_phi).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        Z_rot = t.polar(t.ones_like(phi_h), -phi_h) * Z_cp
        Y_mix = t.cat([R_re, Z_rot.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)

        Wo_out, c_o = ops["Wo"].fwd(Y_mix)
        H_mid = H_in + Wo_out
        zn, rstd2 = rms_norm_fwd(H_mid, dp[px + "ln2"])
        act, d_gelu = gelu_tanh_fwd_deriv(zn @ dp[px + "W1"].T)
        H_out = H_mid + act @ dp[px + "W2"].T

        hn_l, rstd_out = rms_norm_fwd(H_out, dp["ln_out"])
        logits = hn_l @ dp["E_out"].T
        dl = F.softmax(logits, dim=-1)
        head_grads = {}
        nll_val = 0.0
        if l_idx == self.D - 1:
            nll_val = float(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item())
            dl.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl.div_(N_tok)
            head_grads["E_out"] = dl.reshape(-1, 256).T @ hn_l.reshape(-1, self.d)
            dH_dir, head_grads["ln_out"] = rms_norm_bwd(dl @ dp["E_out"], H_out, dp["ln_out"], rstd_out)
        else:
            dl.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl.div_(N_tok)
            dH_dir, _ = rms_norm_bwd(dl @ dp["E_out"], H_out, dp["ln_out"], rstd_out)

        cache = (
            l_idx, H_in, rstd1, x_pad, xn, c_q, c_k, c_v, c_o, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cb_re,
            th_phs, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cb_cp,
            th_phi, phi_h, Z_rot, Y_mix, H_mid, zn, rstd2, act, d_gelu,
        )
        return H_out, dH_dir, head_grads, nll_val, cache

    def _bwd_layer(self, dH_out: t.Tensor, cache: tuple, st: dict, advance_rtrl: bool, need_weight_grads: bool):
        (
            l_idx, H_in, rstd1, x_pad, xn, c_q, c_k, c_v, c_o, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cb_re,
            th_phs, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cb_cp,
            th_phi, phi_h, Z_rot, Y_mix, H_mid, zn, rstd2, act, d_gelu,
        ) = cache
        B, L, _ = H_in.shape
        px = f"L{l_idx}."
        dp = self.dense_params
        ops = self.core_ops[l_idx]
        g_blk: dict[str, t.Tensor] = {}

        if need_weight_grads:
            g_blk[px + "W2"] = dH_out.reshape(-1, self.d).T @ act.reshape(-1, self.d_ffn)
        d_act = (dH_out @ dp[px + "W2"]) * d_gelu
        dzn = d_act @ dp[px + "W1"]
        if need_weight_grads:
            g_blk[px + "W1"] = d_act.reshape(-1, self.d_ffn).T @ zn.reshape(-1, self.d)
        dH_ff, dw_ln2 = rms_norm_bwd(dzn, H_mid, dp[px + "ln2"], rstd2)
        if need_weight_grads:
            g_blk[px + "ln2"] = dw_ln2
        dH_mid = dH_out + dH_ff

        dY_mix, g_Wo_dict = ops["Wo"].bwd_x_and_intra_grads(dH_mid, Y_mix, c_o, need_dx=True, need_grads=need_weight_grads)
        if need_weight_grads:
            for kp, gv in g_Wo_dict.items():
                g_blk[f"{px}Wo.{kp}"] = gv

        dY = dY_mix.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]
        d_phi_pre = (Z_rot.imag * dO_cp).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phi * th_phi) * self.phi_bound
        if need_weight_grads:
            g_blk[px + "bphi"] = d_phi_pre.reshape(-1, self.d_cp).sum(0)
            g_blk[px + "Wphi"] = d_phi_pre.reshape(-1, self.d_cp).T @ xn.reshape(-1, self.d)
        G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp

        use_anchor = st["use_anchor"]
        x_feat = c_k["x_anc"] if use_anchor else xn

        if advance_rtrl:
            intra_re, cross_re = causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                dR_re, cb_re, x_feat, tK_re, nK_re, K_re, None, None,
                st["rtrl_re"][l_idx], coupled_clock=True, chunk_size=64, xn_gate=xn
            )
            intra_cp, cross_cp = causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                G_zeta, cb_cp, x_feat, tK_cp, nK_cp, uK_cp, rot_in, None,
                st["rtrl_cp"][l_idx], coupled_clock=True, chunk_size=64, xn_gate=xn
            )
            if use_anchor:
                gg1_k_re, gg2_k_re = advance_ek_ridge_1d_shared(intra_re["GS_0"], cb_re, xn, 0, tK_re, nK_re, K_re, None, st["rtrl_re"][l_idx], self.device)
                gg1_k_cp, gg2_k_cp = advance_ek_ridge_1d_shared(intra_cp["GS_0"], cb_cp, xn, self.h_re, tK_cp, nK_cp, uK_cp, rot_in, st["rtrl_cp"][l_idx], self.device)
                # Advance exact 1D geodesic ridge `Z_g1, Z_g2` for linear `Wv`:
                gg1_v_parts, gg2_v_parts = [], []
                xn_roll = t.roll(xn, shifts=1, dims=-1)
                for side_st, intra_s, cb_s, h_off, Hs_s, ic in (
                    (st["rtrl_re"][l_idx], intra_re, cb_re, 0, self.h_re, False),
                    (st["rtrl_cp"][l_idx], intra_cp, cb_cp, self.h_re, self.h_cp, True),
                ):
                    GS0_s = intra_s["GS_0"]
                    dt = GS0_s.dtype
                    (_, Ka_s, _, ba_s, _, _, Tinv_s, _, _, _, _), (_, _, lp1_s, le_s, lC_s) = cb_s
                    if ic:
                        gg1_v_parts.append((GS0_s.conj() * side_st["Z_g1"]).real.sum((0, -1)).reshape(Hs_s * self.dk))
                        gg2_v_parts.append((GS0_s.conj() * side_st["Z_g2"]).real.sum((0, -1)).reshape(Hs_s * self.dk))
                    else:
                        gg1_v_parts.append((GS0_s * side_st["Z_g1"]).sum((0, -1)).reshape(Hs_s * self.dk))
                        gg2_v_parts.append((GS0_s * side_st["Z_g2"]).sum((0, -1)).reshape(Hs_s * self.dk))
                    Ka_sc = Ka_s.conj() if ic else Ka_s
                    Weff_s = t.matmul(Tinv_s.transpose(-1, -2), (le_s * ba_s.unsqueeze(-1).to(dt)) * Ka_sc)
                    Asuf_s = (lC_s * t.eye(self.dk, device=self.device, dtype=dt).view(1, 1, 1, self.dk, self.dk) - t.matmul((lp1_s * Ka_s).transpose(-1, -2), Weff_s)).squeeze(2)
                    sl = slice(h_off * self.dk, (h_off + Hs_s) * self.dk)
                    x1_s = xn[:, :, sl].view(B, L, Hs_s, self.dk).permute(0, 2, 1, 3).to(dt)
                    x2_s = xn_roll[:, :, sl].view(B, L, Hs_s, self.dk).permute(0, 2, 1, 3).to(dt)
                    Wf_s = Weff_s.squeeze(2)  # (B, Hs_s, L, dk_j)
                    side_st["Z_g1"] = t.matmul(side_st["Z_g1"], Asuf_s) + t.einsum("bhla,bhlj->bhaj", x1_s, Wf_s)
                    side_st["Z_g2"] = t.matmul(side_st["Z_g2"], Asuf_s) + t.einsum("bhla,bhlj->bhaj", x2_s, Wf_s)
        else:
            # Intra-window WY backward only (1-hop sculpting pass, do not mutate RTRL traces!):
            dummy_re = {k: (v.clone() if isinstance(v, t.Tensor) else v) for k, v in st["rtrl_re"][l_idx].items()}
            dummy_cp = {k: (v.clone() if isinstance(v, t.Tensor) else v) for k, v in st["rtrl_cp"][l_idx].items()}
            intra_re, cross_re = causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                dR_re, cb_re, x_feat, tK_re, nK_re, K_re, None, None, dummy_re, coupled_clock=True, chunk_size=64, xn_gate=xn
            )
            intra_cp, cross_cp = causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                G_zeta, cb_cp, x_feat, tK_cp, nK_cp, uK_cp, rot_in, None, dummy_cp, coupled_clock=True, chunk_size=64, xn_gate=xn
            )

        dQ_re, dK_re, dV_re = intra_re["dQa"], intra_re["dKa"], intra_re["dVa"]
        dQ_cp, dK_cp, dV_cp = intra_cp["dQa"], intra_cp["dKa"], intra_cp["dVa"]

        dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
        dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
        duQ_cp = (dQ_cp * rot_in.conj()).real
        duK_cp = (dK_cp * rot_in.conj()).real
        dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
        dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp

        dQr_seq = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
        dKr_seq = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
        dVr_seq = t.cat([dV_re, dV_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
        dBeta_seq = t.cat([intra_re["dBeta_raw"], intra_cp["dBeta_raw"]], dim=1).permute(0, 2, 1)
        d_phs_raw = (((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs * th_phs) * self.phi_bound

        dxn_q, g_Wq = ops["Wq"].bwd_x_and_intra_grads(dQr_seq, xn, c_q, need_dx=True, need_grads=need_weight_grads)
        dxn_k, g_Wk = ops["Wk"].bwd_x_and_intra_grads(dKr_seq, xn, c_k, need_dx=True, need_grads=need_weight_grads)
        dxn_v, g_Wv = ops["Wv"].bwd_x_and_intra_grads(dVr_seq, xn, c_v, need_dx=True, need_grads=need_weight_grads)

        if need_weight_grads:
            if advance_rtrl:
                if use_anchor:
                    gWk_anc = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, ops["Wk"].k_R)
                    g_Wk["P"].add_(ops["Wk"].G_L.T @ gWk_anc)
                    g_Wk["g1"].add_(t.cat([gg1_k_re, gg1_k_cp], dim=0))
                    g_Wk["g2"].add_(t.cat([gg2_k_re, gg2_k_cp], dim=0))
                    gWv_anc = t.cat([cross_re["gWv"], cross_cp["gWv"]], dim=0).reshape(self.d, ops["Wv"].k_R)
                    g_Wv["P"].add_(ops["Wv"].G_L.T @ gWv_anc)
                    g_Wv["g1"].add_(t.cat(gg1_v_parts, dim=0))
                    g_Wv["g2"].add_(t.cat(gg2_v_parts, dim=0))
                else:
                    gWk_cr = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.d)
                    for kp, gv in ops["Wk"].cross_grads_from_dW(gWk_cr).items():
                        g_Wk[kp].add_(gv)
                    gWv_cr = t.cat([cross_re["gWv"], cross_cp["gWv"]], dim=0).reshape(self.d, self.d)
                    for kp, gv in ops["Wv"].cross_grads_from_dW(gWv_cr).items():
                        g_Wv[kp].add_(gv)

            for kp, gv in g_Wq.items():
                g_blk[f"{px}Wq.{kp}"] = gv
            for kp, gv in g_Wk.items():
                g_blk[f"{px}Wk.{kp}"] = gv
            for kp, gv in g_Wv.items():
                g_blk[f"{px}Wv.{kp}"] = gv

            xn2 = xn.reshape(-1, self.d)
            g_blk[px + "Wphs"] = d_phs_raw.reshape(-1, self.d_cp).T @ xn2
            g_wb = dBeta_seq.reshape(-1, self.H).T @ xn2
            g_bb = dBeta_seq.reshape(-1, self.H).sum(0)
            if advance_rtrl:
                g_wb.add_(t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0))
                g_bb.add_(t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0))
            g_blk[px + "Wbeta"] = g_wb
            g_blk[px + "bbeta"] = g_bb

        dxn = dxn_q + dxn_k + dxn_v + (d_phs_raw @ dp[px + "Wphs"]) + (d_phi_pre @ dp[px + "Wphi"]) + (dBeta_seq @ dp[px + "Wbeta"])
        cw = dp[px + "conv4"]
        if need_weight_grads:
            g_blk[px + "conv4"] = t.stack([
                (dxn * x_pad[:, 3:]).sum((0, 1)),
                (dxn * x_pad[:, 2:-1]).sum((0, 1)),
                (dxn * x_pad[:, 1:-2]).sum((0, 1)),
                (dxn * x_pad[:, :-3]).sum((0, 1)),
            ], dim=0)
        dxn_raw = cw[0] * dxn
        dxn_raw[:, :-1].add_(cw[1] * dxn[:, 1:])
        dxn_raw[:, :-2].add_(cw[2] * dxn[:, 2:])
        dxn_raw[:, :-3].add_(cw[3] * dxn[:, 3:])
        dH_in, dw_ln1 = rms_norm_bwd(dxn_raw, H_in, dp[px + "ln1"], rstd1)
        if need_weight_grads:
            g_blk[px + "ln1"] = dw_ln1
        return g_blk, (dH_mid + dH_in)

    def train_step_nograd(self, x: t.Tensor, y: t.Tensor, st: dict) -> float:
        assert not t.is_grad_enabled()
        self.step_num += 1
        H_cur = self.dense_params["E_in"][x]
        prev_bundle = None
        nll_top = 0.0

        for l_idx in range(self.D):
            H_out, dH_dir_cur, head_g, nll_val, cur_cache = self._fwd_layer(l_idx, H_cur, y, st)
            if prev_bundle is not None:
                prev_idx, dH_self_prev, prev_cache = prev_bundle
                _, dH_sculpt = self._bwd_layer(dH_dir_cur, cur_cache, st, advance_rtrl=False, need_weight_grads=False)
                dH_tot = (1.0 - self.beta_skip) * dH_self_prev + self.beta_skip * dH_dir_cur + self.kappa_1hop * dH_sculpt
                g_prev, dH_sc_prev = self._bwd_layer(dH_tot, prev_cache, st, advance_rtrl=True, need_weight_grads=True)
                if prev_idx == 0:
                    dE_in = t.zeros((256, self.d), device=self.device)
                    dE_in.index_add_(0, x.reshape(-1), (dH_tot + dH_sc_prev).reshape(-1, self.d))
                    g_prev["E_in"] = dE_in
                self._update_subset(g_prev)
                prev_bundle = None

            if l_idx == self.D - 1:
                nll_top = nll_val
                g_top, _ = self._bwd_layer(dH_dir_cur, cur_cache, st, advance_rtrl=True, need_weight_grads=True)
                g_top.update(head_g)
                self._update_subset(g_top)
            else:
                prev_bundle = (l_idx, dH_dir_cur, cur_cache)
            H_cur = H_out

        return nll_top / math.log(2.0)

    def audit_top_layer_ranks(self) -> dict:
        ops_top = self.core_ops[-1]
        Wk_m = ops_top["Wk"].materialize_W(as_fp64=True)
        Wv_m = ops_top["Wv"].materialize_W(as_fp64=True)
        er_k, rk_k, _, _ = V29.shannon_erank(Wk_m)
        er_v, rk_v, _, _ = V29.shannon_erank(Wv_m)
        return {
            "L3_matrix_rank_Wk": rk_k,
            "L3_matrix_rank_Wv": rk_v,
            "L3_erank_Wk": round(er_k, 2),
            "L3_erank_Wv": round(er_v, 2),
        }


def locate_enwik8() -> Path:
    here = Path(__file__).resolve().parent
    cands = [
        here / "enwik8.txt",
        here.parent / "r28_camp7" / "enwik8.txt",
        here.parent / "r27_camp6" / "enwik8.txt",
        here.parent / "r22_scaling_law" / "enwik8.txt",
        Path(__file__).resolve().parent.parent / "data_arxiv" / "enwik8.txt",
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"enwik8.txt not found in {cands}")


def run_experiment_a2_enwik8(device: t.device, seeds: list[int], n_steps: int, out: dict, out_path: Path) -> None:
    enwik_path = locate_enwik8()
    B, W = 8, 64
    bytes_per_lane = n_steps * W + 16
    span_per_seed = B * bytes_per_lane  # ~819,328 bytes per seed

    out.setdefault(
        "experiment_a2_4layer_enwik8_online_stream",
        {
            "spec": f"4L, d=256, d_ffn=512, H=8 (4 real + 4 complex), dk=32, B={B}, W={W}, steps={n_steps} ({B*W*n_steps} bytes/seed, 0 replay, 0% Autograd)",
            "enwik8_source": str(enwik_path),
            "results_by_arm": {},
        },
    )

    # Load train-only slice (< 10 MB of 90 MB train split, 0 test bytes!):
    raw_train = np.fromfile(str(enwik_path), dtype=np.uint8, count=12_000_000)

    for arm in ARMS_R29A:
        if arm in out["experiment_a2_4layer_enwik8_online_stream"]["results_by_arm"]:
            continue
        per_seed = []
        p_meta = None

        for s_idx, s in enumerate(seeds):
            t.set_grad_enabled(False)
            gc.collect()
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)

            base_off = s_idx * 2_000_000
            chunk = raw_train[base_off : base_off + span_per_seed].reshape(B, bytes_per_lane)
            chunk_t = t.from_numpy(chunk.astype(np.int64))

            org = SongRyeonR29FourLayerEnwik8Organism(arm=arm, seed=s, device=device)
            if p_meta is None:
                p_meta = org.param_summary()
            st = org.init_stream_state(B=B, seed=s)

            # Warm allocator on 1 dummy step then reset cleanly for peak VRAM measurement:
            t.cuda.synchronize(device)
            t.cuda.reset_peak_memory_stats(device)

            bpbs = []
            t0 = time.perf_counter()
            for step in range(n_steps):
                off = step * W
                xw = chunk_t[:, off : off + W].to(device)
                yw = chunk_t[:, off + 1 : off + W + 1].to(device)
                bpb = org.train_step_nograd(xw, yw, st)
                bpbs.append(bpb)
            t.cuda.synchronize(device)
            wall_s = round(time.perf_counter() - t0, 3)
            peak_mib = round(t.cuda.max_memory_allocated(device) / (1024.0**2), 2)

            mid_lo = (n_steps // 2) - 100
            mid_hi = (n_steps // 2) + 100
            f200 = round(float(np.mean(bpbs[:200])), 4)
            m200 = round(float(np.mean(bpbs[mid_lo:mid_hi])), 4)
            l200 = round(float(np.mean(bpbs[-200:])), 4)
            mean_all = round(float(np.mean(bpbs)), 4)
            rk_top = org.audit_top_layer_ranks()

            per_seed.append({
                "seed": s,
                "first_200_bpb": f200,
                "mid_200_bpb": m200,
                "last_200_bpb": l200,
                "overall_mean_bpb": mean_all,
                "bpb_gain_first_to_last200": round(f200 - l200, 4),
                "train_sec": wall_s,
                "peak_vram_mib": peak_mib,
                **rk_top,
            })
            del org, st, chunk_t

        f_list = [r["first_200_bpb"] for r in per_seed]
        m_list = [r["mid_200_bpb"] for r in per_seed]
        l_list = [r["last_200_bpb"] for r in per_seed]
        a_list = [r["overall_mean_bpb"] for r in per_seed]
        erk_list = [r["L3_erank_Wk"] for r in per_seed]
        erv_list = [r["L3_erank_Wv"] for r in per_seed]
        sec_list = [r["train_sec"] for r in per_seed]
        mib_list = [r["peak_vram_mib"] for r in per_seed]

        rec = {
            "param_budget": p_meta,
            "first_200_bpb_mean": round(statistics.mean(f_list), 4),
            "first_200_bpb_std": round(statistics.stdev(f_list), 4) if len(f_list) > 1 else 0.0,
            "mid_bpb_mean": round(statistics.mean(m_list), 4),
            "mid_bpb_std": round(statistics.stdev(m_list), 4) if len(m_list) > 1 else 0.0,
            "last_200_bpb_mean": round(statistics.mean(l_list), 4),
            "last_200_bpb_std": round(statistics.stdev(l_list), 4) if len(l_list) > 1 else 0.0,
            "overall_mean_bpb": round(statistics.mean(a_list), 4),
            "L3_matrix_rank_Wk": per_seed[0]["L3_matrix_rank_Wk"],
            "L3_matrix_rank_Wv": per_seed[0]["L3_matrix_rank_Wv"],
            "L3_erank_Wk_mean": round(statistics.mean(erk_list), 2),
            "L3_erank_Wv_mean": round(statistics.mean(erv_list), 2),
            "train_sec_mean": round(statistics.mean(sec_list), 3),
            "peak_vram_mib_mean": round(statistics.mean(mib_list), 2),
            "per_seed": per_seed,
        }
        out["experiment_a2_4layer_enwik8_online_stream"]["results_by_arm"][arm] = rec
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
        print(
            f"[A-2 ENWIK8 | {arm}] first200={rec['first_200_bpb_mean']:.4f} -> mid={rec['mid_bpb_mean']:.4f} -> "
            f"last200={rec['last_200_bpb_mean']:.4f} +- {rec['last_200_bpb_std']:.4f} BPB | "
            f"L3 rank(Wk)={rec['L3_matrix_rank_Wk']} (erank={rec['L3_erank_Wk_mean']:.1f}) | "
            f"QKVO_params={p_meta['compressed_4layer_qkvo_params']} ({p_meta['qkvo_compression_ratio_x']}x) | "
            f"time={rec['train_sec_mean']:.2f}s | VRAM={rec['peak_vram_mib_mean']:.1f} MiB",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik-steps", type=int, default=1600)
    ap.add_argument("--deltas", type=str, default="1024,2048")
    args = ap.parse_args()

    device = t.device("cuda:0")
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True

    seeds = [101, 102, 103]
    deltas = [int(x) for x in args.deltas.split(",") if x.strip()]
    out_path = Path(__file__).resolve().parent / "r29a_equal_param_rank_bottleneck_and_enwik8_arena.json"

    out = {
        "round": "R29A_Camp8_Equal_Param_Rank_Bottleneck_and_Enwik8_Arena",
        "gpu_name": t.cuda.get_device_name(0),
        "locked_seeds": seeds,
        "zero_autograd_enforced": True,
        "arms": ARMS_R29A,
    }
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            out.update(prev)
        except Exception:
            pass

    print(f"=== [R29-A ARENA START] GPU={out['gpu_name']} | Seeds={seeds} ===", flush=True)
    run_experiment_a1_rankstress(device, seeds, deltas, out, out_path)
    run_experiment_a2_enwik8(device, seeds, args.enwik_steps, out, out_path)
    print(f"=== [R29-A ARENA COMPLETE] Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
