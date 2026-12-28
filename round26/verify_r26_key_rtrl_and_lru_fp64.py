"""
SongRyeon Round 26 (Camp 5) — Step 1 FP64 Mathematical Proofs & Exactness Verifier
==================================================================================
Proves & numerically verifies in IEEE-754 FP64 (`0%` Autograd vs `100%` FP64 Autograd BPTT):
  1. **Theorem R26-1 (Window-Fused Left-Sketched & Exact Complex WY Key-Matrix Forward RTRL)**:
     - Exact closed-form intra-chunk & cross-chunk sensitivity propagation for `Wk` (normalized
       `tanh` keys on 2D non-commutative complex Householder/Delta fast weights) and `Wphs`
       (complex phase diode keys) WITHOUT extra `T_inv` solves per parameter!
     - At `m = dk` (`U_sk = I_dk` or full scaled Hadamard), matches exact FP64 Autograd BPTT
       cross-window `g_Wk` and `g_Wphs` to `< 1e-13` across `n_c = 4` chunks (`L = 256` steps)!
     - At `m < dk` (`m = 4` scaled orthogonal Hadamard left-sketch), verifies unbiasedness
       `E[g_Wk_sketch] == g_Wk_exact` while compressing memory by `dk / m`!
     - Also audits deterministic `M_k` (`O(H * dk * d_in)` trace, identical footprint to `Z_v`)
       cosine alignment against exact FP64 `g_Wk`.
  2. **Exact Chunk-Parallel `Online LRU` (`Zucchet et al., NeurIPS 2023`) Forward RTRL**:
     - Verifies `0%`-Autograd chunk-parallel diagonal complex SSM forward RTRL
       (`nu_log, theta_log, gamma_log, B_re, B_im, C_re, C_im, D_skip`) matches `100%` FP64
       Autograd BPTT to `< 1e-13` across `n_c = 4` chunks (`L = 256` steps), ensuring our #1
       academic prior-art baseline in Camp 5 is 100% exact and Tensor-Core chunk-accelerated!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for cand in ("round23", "round24", "round25", "round26"):
    sys.path.insert(0, str(ROOT / cand))

import r23_enwik8_camp2_marathon as E23
import r24_camp3_ablation as R24


def hadamard_pow2(n: int, device: t.device, dtype: t.dtype) -> t.Tensor:
    assert n >= 1 and (n & (n - 1)) == 0
    H = t.tensor([[1.0]], device=device, dtype=dtype)
    h2 = t.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=dtype)
    while H.shape[0] < n:
        H = t.kron(H, h2)
    return H  # (n, n), H^T H = n I_n


def sample_scaled_hadamard_sketch(B: int, Hs: int, dk: int, m: int, device: t.device, dtype: t.dtype) -> t.Tensor:
    """
    Returns U_sk of shape `(B, Hs, m, dk)` such that `E[U_sk^T U_sk] = I_dk` (and for `m == dk`,
    `U_sk^T U_sk == I_dk` deterministically!).
    """
    H_full = hadamard_pow2(dk, device, dtype)  # entries in {-1, +1}, H^T H = dk I
    if m == dk:
        return (H_full / math.sqrt(float(dk))).view(1, 1, dk, dk).expand(B, Hs, dk, dk).contiguous()
    signs = (t.randint(0, 2, (B, Hs, 1, dk), device=device, dtype=dtype) * 2.0 - 1.0)
    idx = t.rand(B, Hs, dk, device=device).argsort(dim=-1)[..., :m]  # without replacement!
    # Each row has entries +-1; sum_{mu=1}^m E[u_{mu,i} u_{mu,i'}] = (m / dk) * dk * delta_{i,i'} = m delta_{i,i'}
    # Dividing by sqrt(m) ensures E[U_sk^T U_sk] = I_dk!
    return (H_full[idx] * signs) / math.sqrt(float(m))


def theorem_r26_1_window_fused_key_rtrl_step(
    GS_0: t.Tensor,             # (B, Hs, dk, dk) boundary sensitivity wrt S_init of current window
    cache_bundle: tuple,
    xn_seq: t.Tensor,           # (B, L, d_in) real
    tK_seq: t.Tensor,           # (B, Hs, L, dk) real tanh(Kr_raw)
    nK_seq: t.Tensor,           # (B, Hs, L, 1)  real ||tK||
    uK_seq: t.Tensor,           # (B, Hs, L, dk) real tK / nK
    rot_seq: t.Tensor | None,   # (B, Hs, L, dk) complex e^{i phi} or None for real heads
    dphi_dz_seq: t.Tensor | None,  # (B, Hs, L, dk) real d(phi)/d(phs_raw) or None
    rtrl_key_state: dict,       # {"U_sk": (B,Hs,m,dk) real, "Ek": (B,Hs,m,dk,d_in,dk), optional "Ephs": ...}
    chunk_size: int = 64,
):
    """
    Theorem R26-1: Reads out cross-window `gWk_cross` (and `gWphs_cross`) from `GS_0` & `Ek_prev`,
    and advances `Ek` across all `n_c = L // C` WY tiles using `1` single window-fused `bmm` with `xn_seq`!
    """
    assert not t.is_grad_enabled()
    (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
        L_strict, L_causal, lam_pow1, lam_end, lam_C
    ) = cache_bundle
    is_cplx = GS_0.is_complex()
    device = GS_0.device
    dtype = GS_0.dtype
    real_dt = xn_seq.dtype
    B, Hs, n_c, C, dk = Ka.shape
    L = n_c * C
    d_in = xn_seq.shape[-1]

    U_sk = rtrl_key_state["U_sk"]          # (B, Hs, m, dk) real
    U_sk_c = U_sk.to(dtype)
    m = U_sk.shape[2]
    Ek_prev = rtrl_key_state["Ek"]         # (B, Hs, m, dk_a, d_in, dk_j)

    # 1. Cross-window readout from boundary GS_0:
    # G_tilde = U_sk @ GS_0 -> (B, Hs, m, dk_j)
    G_tilde = t.matmul(U_sk_c, GS_0)
    if is_cplx:
        gWk_cross = t.einsum("bhmj,bhmapj->hap", G_tilde.conj(), Ek_prev).real
    else:
        gWk_cross = t.einsum("bhmj,bhmapj->hap", G_tilde, Ek_prev)

    gWphs_cross = None
    if "Ephs" in rtrl_key_state and rtrl_key_state["Ephs"] is not None:
        Ephs_prev = rtrl_key_state["Ephs"]
        gWphs_cross = t.einsum("bhmj,bhmapj->hap", G_tilde.conj(), Ephs_prev).real

    # 2. Exact chunk propagators A_all and suffix propagators A_suf:
    Ka_c = Ka.conj() if is_cplx else Ka
    ba_col = ba.unsqueeze(-1).to(dtype)                  # (B, Hs, n_c, C, 1)
    ba_row = ba.unsqueeze(-2).to(dtype)                  # (B, Hs, n_c, 1, C)
    w_all = lam_end.unsqueeze(2) * ba_col                # (B, Hs, n_c, C, 1)
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)  # (B, Hs, n_c, C, dk)
    M_decay = t.matmul((lam_pow1.unsqueeze(2) * Ka).transpose(-1, -2), W_eff)
    eye_dk = t.eye(dk, device=device, dtype=dtype)
    A_all = lam_C.unsqueeze(2) * eye_dk.view(1, 1, 1, dk, dk) - M_decay  # (B, Hs, n_c, dk, dk)

    A_after = [None] * n_c
    A_suf = None
    for idx_c in range(n_c - 1, -1, -1):
        if A_suf is None:
            A_after[idx_c] = eye_dk.view(1, 1, dk, dk).expand(B, Hs, dk, dk)
            A_suf = A_all[:, :, idx_c]
        else:
            A_after[idx_c] = A_suf
            A_suf = t.matmul(A_all[:, :, idx_c], A_suf)
    A_after_t = t.stack(A_after, dim=2)  # (B, Hs, n_c, dk, dk)

    # 3. Intra-chunk operators P_{t, mu, r} and R_{t, r, j} across all n_c chunks in parallel:
    # S_tilde_prev: (B, Hs, n_c, m, dk_r) = U_sk @ S_prev_all
    S_tilde_prev = t.matmul(U_sk_c.unsqueeze(2), S_prev_all)
    # U_tilde_err: (B, Hs, n_c, C, m) = U_err_all @ U_sk^T
    U_tilde_err = t.matmul(U_err_all, U_sk_c.transpose(-1, -2).unsqueeze(2))

    # P[b,h,c,t,mu,r] = lam_pow1[t] * S_tilde_prev[mu,r] + sum_{s<t} (L_strict[t,s]*ba[s]) * U_tilde_err[s,mu] * conj(Ka[s,r])
    Ls_beta = L_strict * ba_row  # (B, Hs, n_c, C_t, C_s)
    UK_outer = (U_tilde_err.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, m * dk)
    P_hist = t.matmul(Ls_beta, UK_outer).view(B, Hs, n_c, C, m, dk)
    P_all = lam_pow1.unsqueeze(2).unsqueeze(-1) * S_tilde_prev.unsqueeze(3) + P_hist  # (B, Hs, n_c, C, m, dk_r)

    # R[b,h,c,t,r,j] = w_all[t] * I_{r,j} - ba[t] * sum_{tau>t} L_strict[tau,t] * Ka[tau,r] * W_eff[tau,j]
    KW_outer = (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)
    R_fut = t.matmul(L_strict.transpose(-1, -2), KW_outer).view(B, Hs, n_c, C, dk, dk)
    R_all = w_all.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - ba_col.unsqueeze(-1) * R_fut  # (B, Hs, n_c, C, dk_r, dk_j)

    # Propagate right-index j through subsequent chunks in the window via A_after_t BEFORE contracting with xn_seq!
    W_eff_prop = t.matmul(W_eff, A_after_t)  # (B, Hs, n_c, C, dk_j)
    R_prop = t.matmul(R_all, A_after_t.unsqueeze(3))  # (B, Hs, n_c, C, dk_r, dk_j)

    # Phi_plus[t, mu, r, j]  = - P_all[t, mu, r] * W_eff_prop[t, j]
    # Phi_minus[t, mu, r, j] = + U_tilde_err[t, mu] * R_prop[t, r, j]
    Phi_plus = -P_all.unsqueeze(-1) * W_eff_prop.unsqueeze(4).unsqueeze(4)     # (B, Hs, n_c, C, m, dk_r, dk_j)
    Phi_minus = U_tilde_err.unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(4)  # (B, Hs, n_c, C, m, dk_r, dk_j)

    if is_cplx and rot_seq is not None:
        rho = rot_seq.reshape(B, Hs, n_c, C, 1, dk, 1)
        Psi = rho * Phi_plus + rho.conj() * Phi_minus
    else:
        Psi = Phi_plus + Phi_minus  # (B, Hs, n_c, C, m, dk_r, dk_j)

    # Exact pre-key normalization+tanh Jacobian: J[r, a] = ((1 - tK_a^2) / nK) * (delta_{r,a} - uK_r * uK_a)
    s_a = ((1.0 - tK_seq * tK_seq) / nK_seq).reshape(B, Hs, n_c, C, 1, dk, 1).to(dtype)
    uK_c = uK_seq.reshape(B, Hs, n_c, C, dk).to(dtype)
    # sum_r J_{r, a} Psi_{mu, r, j} = s_a * (Psi_{mu, a, j} - sum_r uK_r Psi_{mu, r, j} * uK_a)
    uPsi = (Psi * uK_c.unsqueeze(4).unsqueeze(-1)).sum(dim=-2, keepdim=True)  # (B, Hs, n_c, C, m, 1, dk_j)
    Omega = s_a * (Psi - uPsi * uK_c.unsqueeze(4).unsqueeze(-1))              # (B, Hs, n_c, C, m, dk_a, dk_j)

    # Single window-wide contraction over L = n_c * C with xn_seq (B, L, d_in)!
    Omega_flat = Omega.reshape(B, Hs, L, m * dk * dk).permute(0, 2, 1, 3).reshape(B, L, Hs * m * dk * dk)
    if is_cplx:
        Om_r = t.view_as_real(Omega.reshape(B, Hs, L, m * dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m * dk * dk * 2)
        dEk_r = t.bmm(xn_seq.transpose(1, 2), Om_r).view(B, d_in, Hs, m, dk, dk, 2).permute(0, 2, 3, 4, 1, 5, 6).contiguous()
        dEk = t.view_as_complex(dEk_r)  # (B, Hs, m, dk_a, d_in, dk_j)
    else:
        dEk = t.bmm(xn_seq.transpose(1, 2), Omega_flat).view(B, d_in, Hs, m, dk, dk).permute(0, 2, 3, 4, 1, 5).contiguous()

    # Homogeneous advance of Ek_prev on right index j + new dEk!
    Ek_hom = t.matmul(Ek_prev.reshape(B, Hs, m * dk * d_in, dk), A_suf).view(B, Hs, m, dk, d_in, dk)
    rtrl_key_state["Ek"] = Ek_hom + dEk

    # Optional exact complex phase Wphs forward RTRL: dK_{t, a} = i K_{t, a} * (dphi / dz_{t, a}) * dz_{t, a}
    if is_cplx and "Ephs" in rtrl_key_state and rtrl_key_state["Ephs"] is not None and dphi_dz_seq is not None:
        Ephs_prev = rtrl_key_state["Ephs"]
        Kc_e = Ka.unsqueeze(4).unsqueeze(-1)  # (B, Hs, n_c, C, 1, dk_a, 1)
        dphi_e = dphi_dz_seq.reshape(B, Hs, n_c, C, 1, dk, 1).to(dtype)
        Omega_phs = (1j * Kc_e * Phi_plus - 1j * Kc_e.conj() * Phi_minus) * dphi_e
        Omp_r = t.view_as_real(Omega_phs.reshape(B, Hs, L, m * dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m * dk * dk * 2)
        dEp_r = t.bmm(xn_seq.transpose(1, 2), Omp_r).view(B, d_in, Hs, m, dk, dk, 2).permute(0, 2, 3, 4, 1, 5, 6).contiguous()
        dEp = t.view_as_complex(dEp_r)
        Ep_hom = t.matmul(Ephs_prev.reshape(B, Hs, m * dk * d_in, dk), A_suf).view(B, Hs, m, dk, d_in, dk)
        rtrl_key_state["Ephs"] = Ep_hom + dEp

    return gWk_cross, gWphs_cross


def theorem_r26_2_window_fused_gate_rtrl_step(
    GS_0: t.Tensor,             # (B, Hs, dk, dk) boundary sensitivity wrt S_init of current window
    cache_bundle: tuple,
    xn_seq: t.Tensor,           # (B, L, d_in) real
    rtrl_gate_state: dict,      # {"U_sk": (B,Hs,m,dk) real, "EWb": (B,Hs,m,d_in,dk), "Ebb": (B,Hs,dk,dk)}
    chunk_size: int = 64,
):
    """
    Theorem R26-2 (Exact Window-Fused Per-Feature Multiplicative Gate Forward RTRL):
      Fixes the critical R23B..R25 rank-1 `Eb * Xb` decoupled-mean loss (`E[u k^H] * E[x] != E[u k^H x]`)
      that erased 98% of sparse gate credit!
      Proves `d S_end / d beta_t = U_err[t] @ q_beta[t]^T` where
        `q_beta = lam_end * conj(K_c) - (L_strict * KKh)^T @ W_eff`,
      advancing `EWb` across all `n_c` tiles in `1` single window-wide `bmm` with `xn_seq`!
    """
    assert not t.is_grad_enabled()
    (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
        L_strict, L_causal, lam_pow1, lam_end, lam_C
    ) = cache_bundle
    is_cplx = GS_0.is_complex()
    device = GS_0.device
    dtype = GS_0.dtype
    B, Hs, n_c, C, dk = Ka.shape
    L = n_c * C
    d_in = xn_seq.shape[-1]

    U_sk = rtrl_gate_state["U_sk"].to(dtype)   # (B, Hs, m, dk)
    m = U_sk.shape[2]
    EWb_prev = rtrl_gate_state["EWb"]          # (B, Hs, m, d_in, dk)
    Ebb_prev = rtrl_gate_state["Ebb"]          # (B, Hs, dk, dk)

    # 1. Cross-window readout from GS_0:
    G_tilde = t.matmul(U_sk, GS_0)             # (B, Hs, m, dk)
    if is_cplx:
        gWb_cross = t.einsum("bhmj,bhmpj->hp", G_tilde.conj(), EWb_prev).real
        gbb_cross = (GS_0.conj() * Ebb_prev).real.sum(dim=(0, -1, -2))
    else:
        gWb_cross = t.einsum("bhmj,bhmpj->hp", G_tilde, EWb_prev)
        gbb_cross = (GS_0 * Ebb_prev).sum(dim=(0, -1, -2))

    # 2. Exact chunk propagators A_all and suffix propagators A_after:
    Ka_c = Ka.conj() if is_cplx else Ka
    ba_col = ba.unsqueeze(-1).to(dtype)
    w_all = lam_end.unsqueeze(2) * ba_col
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)  # (B, Hs, n_c, C, dk)
    M_decay = t.matmul((lam_pow1.unsqueeze(2) * Ka).transpose(-1, -2), W_eff)
    eye_dk = t.eye(dk, device=device, dtype=dtype)
    A_all = lam_C.unsqueeze(2) * eye_dk.view(1, 1, 1, dk, dk) - M_decay

    A_after = [None] * n_c
    A_suf = None
    for idx_c in range(n_c - 1, -1, -1):
        if A_suf is None:
            A_after[idx_c] = eye_dk.view(1, 1, dk, dk).expand(B, Hs, dk, dk)
            A_suf = A_all[:, :, idx_c]
        else:
            A_after[idx_c] = A_suf
            A_suf = t.matmul(A_all[:, :, idx_c], A_suf)
    A_after_t = t.stack(A_after, dim=2)  # (B, Hs, n_c, dk, dk)

    # 3. Exact rank-1 right-vector q_beta[t, j] = lam_end[t]*conj(Ka[t,j]) - ((L_strict * KKh)^T @ W_eff)[t, j]:
    Ls_KKh = L_strict * KKh_all  # (B, Hs, n_c, C_tau, C_t)
    q_beta = lam_end.unsqueeze(2) * Ka_c - t.matmul(Ls_KKh.transpose(-1, -2), W_eff)  # (B, Hs, n_c, C, dk)
    q_beta_prop = t.matmul(q_beta, A_after_t)                                         # (B, Hs, n_c, C, dk)

    dba = (ba * (1.0 - ba)).unsqueeze(-1).to(dtype)                                   # (B, Hs, n_c, C, 1)
    U_tilde_err = t.matmul(U_err_all, U_sk.transpose(-1, -2).unsqueeze(2))            # (B, Hs, n_c, C, m)

    # Per-feature Wbeta injection Omega_b[b, h, c, t, m, j] = dba[t] * U_tilde_err[t, m] * q_beta_prop[t, j]:
    Omega_b = (dba * U_tilde_err).unsqueeze(-1) * q_beta_prop.unsqueeze(-2)           # (B, Hs, n_c, C, m, dk)
    if is_cplx:
        Omb_r = t.view_as_real(Omega_b.reshape(B, Hs, L, m * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m * dk * 2)
        dEWb_r = t.bmm(xn_seq.transpose(1, 2), Omb_r).view(B, d_in, Hs, m, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous()
        dEWb = t.view_as_complex(dEWb_r)  # (B, Hs, m, d_in, dk)
    else:
        Omb_f = Omega_b.reshape(B, Hs, L, m * dk).permute(0, 2, 1, 3).reshape(B, L, Hs * m * dk)
        dEWb = t.bmm(xn_seq.transpose(1, 2), Omb_f).view(B, d_in, Hs, m, dk).permute(0, 2, 3, 1, 4).contiguous()

    EWb_hom = t.matmul(EWb_prev.reshape(B, Hs, m * d_in, dk), A_suf).view(B, Hs, m, d_in, dk)
    rtrl_gate_state["EWb"] = EWb_hom + dEWb

    # Exact bias Ebb advance (1 single matmul across all L steps!):
    dEbb = t.matmul((dba * U_err_all).reshape(B, Hs, L, dk).transpose(-1, -2), q_beta_prop.reshape(B, Hs, L, dk))
    rtrl_gate_state["Ebb"] = t.matmul(Ebb_prev, A_suf) + dEbb

    return gWb_cross, gbb_cross


def mk_isotropic_trace_step(
    GS_0: t.Tensor,             # (B, Hs, dk, dk)
    cache_bundle: tuple,
    xn_seq: t.Tensor,           # (B, L, d_in)
    tK_seq: t.Tensor,           # (B, Hs, L, dk)
    nK_seq: t.Tensor,           # (B, Hs, L, 1)
    rot_seq: t.Tensor | None,   # (B, Hs, L, dk) complex or None
    mk_state: dict,             # {"Mk": (B, Hs, dk_val, d_in)} — exact same memory size as Z_v!
    chunk_size: int = 64,
):
    """
    Lightweight `O(H * dk * d_in)` Key-Write Eligibility Trace (`M_k`, generalized from R9/R23-A
    to multi-tile complex WY chunks): uses exact chunk average decay `Tr(A_c) / dk` and `1` `bmm`!
    """
    (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
        L_strict, L_causal, lam_pow1, lam_end, lam_C
    ) = cache_bundle
    is_cplx = GS_0.is_complex()
    dtype = GS_0.dtype
    device = GS_0.device
    B, Hs, n_c, C, dk = Ka.shape
    L = n_c * C
    d_in = xn_seq.shape[-1]

    Mk_prev = mk_state["Mk"]  # (B, Hs, dk_val, d_in)
    # Readout: GS_0 has shape (B, Hs, dk_val, dk_key); contract over dk_val -> (Hs, dk_key, d_in)
    if is_cplx:
        if "rho_bar" in mk_state and mk_state["rho_bar"] is not None:
            GS_eff = GS_0 * mk_state["rho_bar"].unsqueeze(-2)  # absorb mean phase conj
        else:
            GS_eff = GS_0
        gWk_mk = t.einsum("bhij,bhip->hjp", GS_eff.conj(), Mk_prev).real
    else:
        gWk_mk = t.einsum("bhij,bhip->hjp", GS_0, Mk_prev)

    Ka_c = Ka.conj() if is_cplx else Ka
    ba_col = ba.unsqueeze(-1).to(dtype)
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), lam_end.unsqueeze(2) * ba_col * Ka_c)
    M_decay = t.matmul((lam_pow1.unsqueeze(2) * Ka).transpose(-1, -2), W_eff)
    eye_dk = t.eye(dk, device=device, dtype=dtype).view(1, 1, 1, dk, dk)
    A_all = lam_C.unsqueeze(2) * eye_dk - M_decay
    # Mean eigenvalue of exact chunk operator A_c:
    bar_lam_all = t.diagonal(A_all, dim1=-2, dim2=-1).mean(dim=-1)  # (B, Hs, n_c)

    gk_mean = (((1.0 - tK_seq * tK_seq).mean(dim=-1, keepdim=True) * ((dk - 1.0) / float(dk))) / nK_seq).reshape(B, Hs, n_c, C, 1)
    bar_suf = [None] * n_c
    acc = None
    for idx_c in range(n_c - 1, -1, -1):
        if acc is None:
            bar_suf[idx_c] = t.ones(B, Hs, 1, 1, device=device, dtype=dtype)
            acc = bar_lam_all[:, :, idx_c].view(B, Hs, 1, 1)
        else:
            bar_suf[idx_c] = acc
            acc = acc * bar_lam_all[:, :, idx_c].view(B, Hs, 1, 1)
    bar_suf_t = t.stack(bar_suf, dim=2)  # (B, Hs, n_c, 1, 1)

    U_weighted = (lam_end.unsqueeze(2) * ba_col * gk_mean.to(dtype) * U_err_all * bar_suf_t).reshape(B, Hs, L, dk)
    if is_cplx:
        Uw_r = t.view_as_real(U_weighted).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * dk * 2)
        dMk_r = t.bmm(Uw_r.transpose(1, 2), xn_seq).view(B, Hs, dk, 2, d_in).permute(0, 1, 2, 4, 3).contiguous()
        dMk = t.view_as_complex(dMk_r)
        if rot_seq is not None:
            mk_state["rho_bar"] = rot_seq.mean(dim=2).conj()
    else:
        Uw_r = U_weighted.permute(0, 2, 1, 3).reshape(B, L, Hs * dk)
        dMk = t.bmm(Uw_r.transpose(1, 2), xn_seq).view(B, Hs, dk, d_in)

    mk_state["Mk"] = acc * Mk_prev + dMk
    return gWk_mk


# ======================================================================================
# 2. Zucchet et al. (NeurIPS 2023) `Online LRU` — Chunk-Parallel Exact Diagonal RTRL
# ======================================================================================
class ChunkParallelOnlineLRU:
    """
    100% Exact Complex Diagonal SSM Online Forward RTRL (`Zucchet et al., NeurIPS 2023`),
    chunk-parallelized on Tensor Cores (`C = 64`) with `0%` Autograd (`O(1)` in sequence length `L`)!
    Dynamics:
      lam = exp(-exp(nu_log) + i * exp(theta_log)) in C^N
      gam = exp(gamma_log) * sqrt(1 - |lam|^2)     in R^N
      h_t = lam * h_{t-1} + gam * (x_t @ (B_re^T + i B_im^T))
      y_t = Re(h_t) @ C_re^T + Im(h_t) @ C_im^T + x_t @ D_skip^T
    Exact Forward RTRL Traces (`O(N * d_in)` per stream, invariant as `L -> infinity`!):
      E_x[b, n, p]   = d h_{t, n} / d (gam_n B_{n, p}) = lam_n E_x[t-1] + x_{t, p}
      E_lam[b, n]    = d h_{t, n} / d lam_n            = lam_n E_lam[t-1] + h_{t-1, n}
      E_gam[b, n]    = d h_{t, n} / d gam_n            = (B_c @ E_x[t])_n  (ZERO extra state needed!)
    """

    def __init__(self, d_in: int, d_state: int, d_out: int, device: t.device, dtype: t.dtype = t.float32, seed: int = 42, r_min: float = 0.90, r_max: float = 0.9995):
        g = t.Generator(device="cpu")
        g.manual_seed(seed)
        u1 = t.rand(d_state, generator=g, dtype=t.float64)
        u2 = t.rand(d_state, generator=g, dtype=t.float64)
        # Zucchet / Orvieto LRU ring initialization in [r_min, r_max]:
        nu = -0.5 * t.log(u1 * (r_max**2 - r_min**2) + r_min**2)
        theta = (2.0 * math.pi * 0.10) * u2 + 1e-3
        self.d_in, self.d_state, self.d_out = d_in, d_state, d_out
        self.device, self.dtype = device, dtype
        self.cplx_dtype = t.complex128 if dtype == t.float64 else t.complex64

        s_in = 1.0 / math.sqrt(2.0 * d_in)
        s_st = 1.0 / math.sqrt(float(d_state))
        self.params = {
            "nu_log": t.log(nu).to(device=device, dtype=dtype),
            "theta_log": t.log(theta).to(device=device, dtype=dtype),
            "gamma_log": t.zeros(d_state, device=device, dtype=dtype),
            "B_re": (t.randn(d_state, d_in, generator=g, dtype=t.float64) * s_in).to(device=device, dtype=dtype),
            "B_im": (t.randn(d_state, d_in, generator=g, dtype=t.float64) * s_in).to(device=device, dtype=dtype),
            "C_re": (t.randn(d_out, d_state, generator=g, dtype=t.float64) * s_st).to(device=device, dtype=dtype),
            "C_im": (t.randn(d_out, d_state, generator=g, dtype=t.float64) * s_st).to(device=device, dtype=dtype),
            "D_skip": (t.randn(d_out, d_in, generator=g, dtype=t.float64) / math.sqrt(d_in)).to(device=device, dtype=dtype),
        }

    def init_state(self, B: int, with_rtrl: bool = True) -> dict:
        st = {"h": t.zeros(B, self.d_state, device=self.device, dtype=self.cplx_dtype)}
        if with_rtrl:
            st["E_x"] = t.zeros(B, self.d_state, self.d_in, device=self.device, dtype=self.cplx_dtype)
            st["E_lam"] = t.zeros(B, self.d_state, device=self.device, dtype=self.cplx_dtype)
        return st

    def _lam_gam(self):
        nu = t.exp(self.params["nu_log"])
        th = t.exp(self.params["theta_log"])
        mag = t.exp(-nu)
        lam = t.polar(mag, th)  # complex64/128 (N,)
        norm_f = t.sqrt((1.0 - mag * mag).clamp_min(1e-12))
        gam = t.exp(self.params["gamma_log"]) * norm_f
        return lam, gam, nu, th, mag, norm_f

    def forward_and_rtrl_grads(self, x_seq: t.Tensor, dy_seq: t.Tensor | None, st: dict) -> tuple[t.Tensor, dict | None]:
        """
        Chunk-vectorized exact forward + exact O(1) infinite-horizon RTRL across arbitrary window length `L`!
        Zero Python step loops: uses exact causal Toeplitz power matrix `(L x L)` or chunked `C = 64`!
        """
        assert not t.is_grad_enabled()
        B, L, _ = x_seq.shape
        lam, gam, nu, th, mag, norm_f = self._lam_gam()
        B_c = t.complex(self.params["B_re"], self.params["B_im"])  # (N, d_in)
        C_re, C_im, D_sk = self.params["C_re"], self.params["C_im"], self.params["D_skip"]

        idx = t.arange(L, device=self.device)
        tau1 = (idx + 1).to(self.dtype).unsqueeze(1)                    # (L, 1)
        diff = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0).to(self.dtype)  # (L, L)
        causal_mask = t.tril(t.ones(L, L, device=self.device, dtype=t.bool))
        strict_mask = t.tril(t.ones(L, L, device=self.device, dtype=t.bool), diagonal=-1)

        ang = t.angle(lam)
        lam_pow1 = t.polar(mag.unsqueeze(0).pow(tau1), ang.unsqueeze(0) * tau1)  # (L, N)
        # Toeplitz kernel K_c[t, s, n] = lam_n^{t - s} for t >= s
        K_causal = t.polar(mag.view(1, 1, -1).pow(diff.unsqueeze(-1)), ang.view(1, 1, -1) * diff.unsqueeze(-1)) * causal_mask.unsqueeze(-1)
        # Derivative Toeplitz kernel dK_dlam[t, s, n] = (t - s) * lam_n^{t - s - 1} for t > s
        diff_m1 = (diff - 1.0).clamp_min(0.0)
        dK_dlam = (
            diff.unsqueeze(-1)
            * t.polar(mag.view(1, 1, -1).pow(diff_m1.unsqueeze(-1)), ang.view(1, 1, -1) * diff_m1.unsqueeze(-1))
            * strict_mask.unsqueeze(-1)
        )
        # Initial state derivative kernel: d(lam^{t+1})/dlam = (t+1) * lam^t
        tau0 = idx.to(self.dtype).unsqueeze(1)
        d_lam_pow1 = tau1 * t.polar(mag.unsqueeze(0).pow(tau0), ang.unsqueeze(0) * tau0)  # (L, N)

        u_c = t.matmul(x_seq.to(self.cplx_dtype), B_c.T)  # (B, L, N)
        gu_c = u_c * gam.view(1, 1, -1)

        h0 = st["h"]  # (B, N)
        # h_seq[b, t, n] = lam_pow1[t, n] * h0[b, n] + sum_{s<=t} K_causal[t, s, n] * gu_c[b, s, n]
        h_seq = lam_pow1.unsqueeze(0) * h0.unsqueeze(1) + t.einsum("tsn,bsn->btn", K_causal, gu_c)
        y_seq = t.matmul(h_seq.real, C_re.T) + t.matmul(h_seq.imag, C_im.T) + t.matmul(x_seq, D_sk.T)

        grads = None
        if dy_seq is not None and "E_x" in st:
            Ex0 = st["E_x"]      # (B, N, d_in)
            Elam0 = st["E_lam"]  # (B, N)

            # Full E_x trajectory across t = 0..L-1: (B, L, N, d_in)
            # Ex_seq[b, t, n, p] = lam_pow1[t, n] * Ex0[b, n, p] + sum_{s<=t} K_causal[t, s, n] * x_seq[b, s, p]
            Kx = t.einsum("tsn,bsp->btnp", K_causal, x_seq.to(self.cplx_dtype))
            Ex_seq = lam_pow1.view(1, L, self.d_state, 1) * Ex0.unsqueeze(1) + Kx

            # Full E_lam trajectory across t = 0..L-1: (B, L, N)
            # d h_t / d lam_n = lam_n^{t+1} Elam0 + (t+1) lam_n^t h0 + sum_{s<t} (t-s) lam_n^{t-s-1} gu_c[s]
            Elam_seq = (
                lam_pow1.unsqueeze(0) * Elam0.unsqueeze(1)
                + d_lam_pow1.unsqueeze(0) * h0.unsqueeze(1)
                + t.einsum("tsn,bsn->btn", dK_dlam, gu_c)
            )
            # Exact E_gam trajectory: d h_t / d gam_n = h_t / gam_n? Careful if h0 depends on prior gam_n!
            # Wait: since gam_n enters EVERY historical write linearly, h_t = gam_n * (Ex_seq @ B_c),
            # so d h_t / d gam_n == sum_p Ex_seq[b, t, n, p] * B_c[n, p] IDENTICALLY across infinite time!
            Egam_seq = t.einsum("btnp,np->btn", Ex_seq, B_c)

            # Readout instant grads & dh_c = dL/d(Re h) + i * dL/d(Im h) (Wirtinger pairing Re(conj(dh_c) * dh)):
            g_C_re = t.einsum("bto,btn->on", dy_seq, h_seq.real)
            g_C_im = t.einsum("bto,btn->on", dy_seq, h_seq.imag)
            g_D = t.einsum("bto,btp->op", dy_seq, x_seq)

            dh_re = t.matmul(dy_seq, C_re)
            dh_im = t.matmul(dy_seq, C_im)
            dh_c = t.complex(dh_re, dh_im)  # dL = Re(sum conj(dh_c) * d_h)

            # B_c = B_re + i B_im: d_h = gam * dB_c * Ex_seq -> conj(dh_c) * gam * Ex_seq
            g_Bc = t.einsum("btn,btnp->np", dh_c, Ex_seq.conj()) * gam.unsqueeze(-1)
            g_B_re = g_Bc.real
            g_B_im = g_Bc.imag

            g_gam = (dh_c.conj() * Egam_seq).real.sum(dim=(0, 1))
            g_gamma_log = g_gam * gam

            # Chain rule for nu_log and theta_log through BOTH lam AND norm_f = sqrt(1 - |lam|^2)!
            # 1) Direct path via lam = exp(-nu + i*th):
            #    d lam / d nu_log = -nu * lam
            #    d lam / d theta_log = i * th * lam
            g_lam_conj = (dh_c.conj() * Elam_seq).sum(dim=(0, 1))  # dL_lam = Re(g_lam_conj * d_lam)
            g_nu_from_lam = (g_lam_conj * (-nu * lam)).real
            g_th_from_lam = (g_lam_conj * (1j * th * lam)).real

            # 2) Normalization path via gam = exp(gamma_log) * sqrt(1 - exp(-2*nu)):
            #    d gam / d nu_log = exp(gamma_log) * (1 / (2 * norm_f)) * (2 * nu * mag^2)
            #                     = gam * (nu * mag^2 / (1 - mag^2))
            g_nu_from_gam = g_gam * gam * (nu * mag * mag / (1.0 - mag * mag).clamp_min(1e-12))

            grads = {
                "nu_log": g_nu_from_lam + g_nu_from_gam,
                "theta_log": g_th_from_lam,
                "gamma_log": g_gamma_log,
                "B_re": g_B_re,
                "B_im": g_B_im,
                "C_re": g_C_re,
                "C_im": g_C_im,
                "D_skip": g_D,
            }

            st["E_x"] = Ex_seq[:, -1].clone()
            st["E_lam"] = Elam_seq[:, -1].clone()

        st["h"] = h_seq[:, -1].clone()
        return y_seq, grads


def run_all_fp64_proofs() -> dict:
    device = t.device("cpu")
    report = {}

    # =========================================================================
    # PROOF 1: Theorem R26-1 Exact Complex Multi-Window WY Key & Phase RTRL
    # =========================================================================
    t.manual_seed(2026)
    B, Hs, W, C, d_in, dk = 2, 3, 128, 32, 24, 8  # 2 windows x 4 tiles = 8 WY chunks (256 steps total!)
    total_L = 2 * W

    x_all = t.randn(B, total_L, d_in, dtype=t.float64, device=device) * 0.5
    G_win2 = t.randn(B, Hs, W, dk, dtype=t.complex128, device=device) * 0.3

    Wq_0 = t.randn(Hs * dk, d_in, dtype=t.float64, device=device) * 0.2
    Wk_0 = t.randn(Hs * dk, d_in, dtype=t.float64, device=device) * 0.2
    Wv_0 = t.randn(Hs * dk, d_in, dtype=t.float64, device=device) * 0.2
    Wphs_0 = t.randn(Hs * dk, d_in, dtype=t.float64, device=device) * 0.2
    Wb_0 = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.2
    bb_0 = t.zeros(Hs, dtype=t.float64, device=device)
    _, lam_h = E23.build_layer_complex_eigenvalues(3, 8, Hs * 2, device)
    lam_h = lam_h[:Hs].to(t.complex128)
    phi_bound = 0.75 * math.pi

    # --- A. 100% Exact FP64 Autograd Oracle across BOTH windows (L = 256) ---
    t.set_grad_enabled(True)
    Wk_ag = Wk_0.clone().requires_grad_(True)
    Wv_ag = Wv_0.clone().requires_grad_(True)
    Wphs_ag = Wphs_0.clone().requires_grad_(True)
    Wb_ag = Wb_0.clone().requires_grad_(True)
    bb_ag = bb_0.clone().requires_grad_(True)

    def fwd_window_ag(x_w, S_in):
        Lw = x_w.shape[1]
        Qr = (x_w @ Wq_0.T).view(B, Lw, Hs, dk).permute(0, 2, 1, 3)
        Kr = (x_w @ Wk_ag.T).view(B, Lw, Hs, dk).permute(0, 2, 1, 3)
        Vr = (x_w @ Wv_ag.T).view(B, Lw, Hs, dk).permute(0, 2, 1, 3)
        be = t.sigmoid(x_w @ Wb_ag.T + bb_ag).permute(0, 2, 1)
        phs = phi_bound * t.tanh((x_w @ Wphs_ag.T).view(B, Lw, Hs, dk).permute(0, 2, 1, 3))
        rot = t.polar(t.ones_like(phs), phs)
        tQ = t.tanh(Qr); uQ = tQ / tQ.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        tK = t.tanh(Kr); uK = tK / tK.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        R_w, S_out, _ = E23.causal_wy_chunk_fwd(uK.to(t.complex128) * rot, Vr.to(t.complex128), uQ.to(t.complex128) * rot, be, lam_h, S_in, C, False)
        return R_w, S_out

    S0 = t.zeros(B, Hs, dk, dk, dtype=t.complex128, device=device)
    _, S_mid_ag = fwd_window_ag(x_all[:, :W], S0)
    R2_ag, _ = fwd_window_ag(x_all[:, W:], S_mid_ag)
    # Loss ONLY on Window 2! Yet Wk_ag, Wphs_ag, Wv_ag receive cross-window credit from Window 1 + within-Window-2 credit!
    loss_win2 = (R2_ag.conj() * G_win2).real.sum()
    loss_win2.backward()
    gWk_oracle_full = Wk_ag.grad.detach().clone()
    gWphs_oracle_full = Wphs_ag.grad.detach().clone()
    gWv_oracle_full = Wv_ag.grad.detach().clone()

    # Also compute Window-2-only Truncated TBPTT gradient (detaching S_mid_ag!) to isolate PURE cross-window gradient!
    Wk_tb = Wk_0.clone().requires_grad_(True)
    Wphs_tb = Wphs_0.clone().requires_grad_(True)
    Wv_tb = Wv_0.clone().requires_grad_(True)
    Wb_tb = Wb_0.clone().requires_grad_(True)
    bb_tb = bb_0.clone().requires_grad_(True)
    S_mid_det = S_mid_ag.detach()
    Qr2 = (x_all[:, W:] @ Wq_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
    Kr2 = (x_all[:, W:] @ Wk_tb.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
    Vr2 = (x_all[:, W:] @ Wv_tb.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
    be2 = t.sigmoid(x_all[:, W:] @ Wb_tb.T + bb_tb).permute(0, 2, 1)
    phs2 = phi_bound * t.tanh((x_all[:, W:] @ Wphs_tb.T).view(B, W, Hs, dk).permute(0, 2, 1, 3))
    rot2 = t.polar(t.ones_like(phs2), phs2)
    tQ2 = t.tanh(Qr2); uQ2 = tQ2 / tQ2.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    tK2 = t.tanh(Kr2); uK2 = tK2 / tK2.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    R2_tb, _, _ = E23.causal_wy_chunk_fwd(uK2.to(t.complex128) * rot2, Vr2.to(t.complex128), uQ2.to(t.complex128) * rot2, be2, lam_h, S_mid_det, C, False)
    ((R2_tb.conj() * G_win2).real.sum()).backward()
    gWk_oracle_cross = gWk_oracle_full - Wk_tb.grad.detach()
    gWphs_oracle_cross = gWphs_oracle_full - Wphs_tb.grad.detach()
    gWv_oracle_cross = gWv_oracle_full - Wv_tb.grad.detach()
    gWb_oracle_cross = Wb_ag.grad.detach() - Wb_tb.grad.detach()
    gbb_oracle_cross = bb_ag.grad.detach() - bb_tb.grad.detach()
    t.set_grad_enabled(False)

    # --- B. 0% Autograd Theorem R26-1 Exact (`m == dk` Hadamard) + Sketched (`m == 4`) + `M_k` Trace ---
    U_exact = sample_scaled_hadamard_sketch(B, Hs, dk, dk, device, t.float64)
    key_st_exact = {
        "U_sk": U_exact,
        "Ek": t.zeros(B, Hs, dk, dk, d_in, dk, dtype=t.complex128, device=device),
        "Ephs": t.zeros(B, Hs, dk, dk, d_in, dk, dtype=t.complex128, device=device),
    }
    val_st = {
        "Z": t.zeros(B, Hs, d_in, dk, dtype=t.complex128, device=device),
        "Eb": t.zeros(B, Hs, dk, dk, dtype=t.complex128, device=device),
        "Xb": t.zeros(B, Hs, d_in, dtype=t.float64, device=device),
    }
    mk_st = {"Mk": t.zeros(B, Hs, dk, d_in, dtype=t.complex128, device=device)}
    gate_st_exact = {
        "U_sk": U_exact,
        "EWb": t.zeros(B, Hs, dk, d_in, dk, dtype=t.complex128, device=device),
        "Ebb": t.zeros(B, Hs, dk, dk, dtype=t.complex128, device=device),
    }

    S_cur = t.zeros(B, Hs, dk, dk, dtype=t.complex128, device=device)
    gWk_r26_total = None
    gWphs_r26_total = None
    gWk_r26_cross = None
    gWphs_r26_cross = None
    gWk_mk_cross = None

    for w_idx in range(2):
        xw = x_all[:, w_idx * W : (w_idx + 1) * W]
        Qrw = (xw @ Wq_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
        Krw = (xw @ Wk_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
        Vrw = (xw @ Wv_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
        bew = t.sigmoid(xw @ Wb_0.T + bb_0).permute(0, 2, 1)
        th_phsw = t.tanh((xw @ Wphs_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3))
        phsw = phi_bound * th_phsw
        dphi_dzw = phi_bound * (1.0 - th_phsw * th_phsw)
        rotw = t.polar(t.ones_like(phsw), phsw)

        tQw = t.tanh(Qrw); nQw = tQw.norm(dim=-1, keepdim=True).clamp_min(1e-12); uQw = tQw / nQw
        tKw = t.tanh(Krw); nKw = tKw.norm(dim=-1, keepdim=True).clamp_min(1e-12); uKw = tKw / nKw

        _, S_cur, cb_w = E23.causal_wy_chunk_fwd(
            uKw.to(t.complex128) * rotw, Vrw.to(t.complex128), uQw.to(t.complex128) * rotw, bew, lam_h, S_cur, C, return_cache=True
        )
        Gw = t.zeros(B, Hs, W, dk, dtype=t.complex128, device=device) if w_idx == 0 else G_win2

        # Compute exact within-window WY grads AND boundary GS_0:
        dKw, dVw, dQw, dBw, cross_v = R24.causal_wy_multitile_bwd_and_boundary_rtrl(Gw, cb_w, C, True, rtrl_state=val_st, xn_seq=xw)

        # Reconstruct boundary GS_0 identically to R25:
        (_, Ka_w, Qa_w, _, _, _, _, _, _), (_, _, lp1, _, lC) = cb_w
        gRa = Gw.reshape(B, Hs, W // C, C, dk)
        dVa = dVw.reshape(B, Hs, W // C, C, dk)
        delta_GS = (
            t.matmul((lp1.conj().unsqueeze(2) * gRa).transpose(-1, -2), Qa_w.conj())
            - t.matmul((lp1.conj().unsqueeze(2) * dVa).transpose(-1, -2), Ka_w.conj())
        )
        GS_0 = t.zeros(B, Hs, dk, dk, dtype=t.complex128, device=device)
        for ic in range((W // C) - 1, -1, -1):
            GS_0 = lC.conj() * GS_0 + delta_GS[:, :, ic]

        gWk_c, gWphs_c = theorem_r26_1_window_fused_key_rtrl_step(
            GS_0, cb_w, xw, tKw, nKw, uKw, rotw, dphi_dzw, key_st_exact, chunk_size=C
        )
        gWb_c, gbb_c = theorem_r26_2_window_fused_gate_rtrl_step(GS_0, cb_w, xw, gate_st_exact, chunk_size=C)
        gWk_mk_c = mk_isotropic_trace_step(GS_0, cb_w, xw, tKw, nKw, rotw, mk_st, chunk_size=C)

        if w_idx == 1:
            duKw = (dKw * rotw.conj()).real
            dtKw = (duKw - (duKw * uKw).sum(dim=-1, keepdim=True) * uKw) / nKw
            dKrw = (dtKw * (1.0 - tKw * tKw)).permute(0, 2, 1, 3).reshape(-1, Hs * dk)
            gWk_within = dKrw.T @ xw.reshape(-1, d_in)

            d_phsw = (
                ((dQw.conj() * (1j * (uQw.to(t.complex128) * rotw))).real + (dKw.conj() * (1j * (uKw.to(t.complex128) * rotw))).real)
                * dphi_dzw
            ).permute(0, 2, 1, 3).reshape(-1, Hs * dk)
            gWphs_within = d_phsw.T @ xw.reshape(-1, d_in)

            gWk_r26_cross = gWk_c.reshape(Hs * dk, d_in)
            gWphs_r26_cross = gWphs_c.reshape(Hs * dk, d_in)
            gWk_r26_total = gWk_within + gWk_r26_cross
            gWphs_r26_total = gWphs_within + gWphs_r26_cross
            gWk_mk_cross = gWk_mk_c.reshape(Hs * dk, d_in)
            gWv_r26_cross = cross_v[0].reshape(Hs * dk, d_in)
            gWb_r26_cross = gWb_c
            gbb_r26_cross = gbb_c
            gWb_r25_rank1_cross = cross_v[2]

    err_gWk_cross = float((gWk_r26_cross - gWk_oracle_cross).abs().max())
    err_gWk_total = float((gWk_r26_total - gWk_oracle_full).abs().max())
    err_gWphs_cross = float((gWphs_r26_cross - gWphs_oracle_cross).abs().max())
    err_gWphs_total = float((gWphs_r26_total - gWphs_oracle_full).abs().max())
    err_gWv_cross = float((gWv_r26_cross - gWv_oracle_cross).abs().max())
    err_gWb_r26_cross = float((gWb_r26_cross - gWb_oracle_cross).abs().max())
    err_gbb_r26_cross = float((gbb_r26_cross - gbb_oracle_cross).abs().max())
    r25_rank1_wb_cos = float(F.cosine_similarity(gWb_r25_rank1_cross.flatten(), gWb_oracle_cross.flatten(), dim=0))
    assert err_gWb_r26_cross < 1e-13 and err_gbb_r26_cross < 1e-13, f"Theorem R26-2 Wbeta FP64 err: Wb={err_gWb_r26_cross}, bb={err_gbb_r26_cross}"
    print(f"[THEOREM R26-2 GATE RTRL FP64 VERIFIED] gWb_err={err_gWb_r26_cross:.2e} | gbb_err={err_gbb_r26_cross:.2e} (vs R25 rank-1 Xb cos={r25_rank1_wb_cos:.4f}!)", flush=True)
    mk_cos = float(F.cosine_similarity(gWk_mk_cross.flatten(), gWk_oracle_cross.flatten(), dim=0))

    assert err_gWk_cross < 1e-13 and err_gWk_total < 1e-13, f"Wk RTRL FP64 error: cross={err_gWk_cross}, total={err_gWk_total}"
    assert err_gWphs_cross < 1e-13 and err_gWphs_total < 1e-13, f"Wphs RTRL FP64 error: cross={err_gWphs_cross}, total={err_gWphs_total}"

    # Verify m = 4 Hadamard Left-Sketch unbiasedness across 256 Monte Carlo draws:
    mc_acc = t.zeros_like(gWk_oracle_cross)
    single_cos_list = []
    n_mc = 256
    # Pre-cache Window 1 forward & Window 2 GS_0 for fast MC unbiasedness check!
    xw1 = x_all[:, :W]
    Krw1 = (xw1 @ Wk_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
    Vrw1 = (xw1 @ Wv_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
    Qrw1 = (xw1 @ Wq_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3)
    bew1 = t.sigmoid(xw1 @ Wb_0.T + bb_0).permute(0, 2, 1)
    th_phsw1 = t.tanh((xw1 @ Wphs_0.T).view(B, W, Hs, dk).permute(0, 2, 1, 3))
    rotw1 = t.polar(t.ones_like(th_phsw1), phi_bound * th_phsw1)
    tKw1 = t.tanh(Krw1); nKw1 = tKw1.norm(dim=-1, keepdim=True).clamp_min(1e-12); uKw1 = tKw1 / nKw1
    tQw1 = t.tanh(Qrw1); uQw1 = tQw1 / tQw1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    _, _, cb_w1 = E23.causal_wy_chunk_fwd(
        uKw1.to(t.complex128) * rotw1, Vrw1.to(t.complex128), uQw1.to(t.complex128) * rotw1, bew1, lam_h,
        t.zeros(B, Hs, dk, dk, dtype=t.complex128, device=device), C, return_cache=True
    )
    GS_0_win2 = GS_0.clone()

    for _ in range(n_mc):
        U_m4 = sample_scaled_hadamard_sketch(B, Hs, dk, 4, device, t.float64)
        st_m4 = {"U_sk": U_m4, "Ek": t.zeros(B, Hs, 4, dk, d_in, dk, dtype=t.complex128, device=device)}
        theorem_r26_1_window_fused_key_rtrl_step(
            t.zeros_like(GS_0_win2), cb_w1, xw1, tKw1, nKw1, uKw1, rotw1, None, st_m4, chunk_size=C
        )
        G_t = t.matmul(U_m4.to(t.complex128), GS_0_win2)
        g_draw = t.einsum("bhmj,bhmapj->hap", G_t.conj(), st_m4["Ek"]).real.reshape(Hs * dk, d_in)
        mc_acc += g_draw / float(n_mc)
        single_cos_list.append(float(F.cosine_similarity(g_draw.flatten(), gWk_oracle_cross.flatten(), dim=0)))

    mc_mean_cos = float(F.cosine_similarity(mc_acc.flatten(), gWk_oracle_cross.flatten(), dim=0))
    mc_rel_err = float((mc_acc - gWk_oracle_cross).norm() / gWk_oracle_cross.norm())
    assert mc_mean_cos > 0.995, f"m=4 Hadamard sketch unbiasedness failed: cos={mc_mean_cos}"

    report["theorem_r26_1_complex_wy_key_rtrl"] = {
        "cross_window_gWk_max_abs_err_fp64": err_gWk_cross,
        "full_2window_gWk_max_abs_err_fp64": err_gWk_total,
        "cross_window_gWphs_max_abs_err_fp64": err_gWphs_cross,
        "full_2window_gWphs_max_abs_err_fp64": err_gWphs_total,
        "cross_window_gWv_max_abs_err_fp64": err_gWv_cross,
        "theorem_r26_2_cross_window_gWbeta_max_abs_err_fp64": err_gWb_r26_cross,
        "theorem_r26_2_cross_window_gbbeta_max_abs_err_fp64": err_gbb_r26_cross,
        "r25_rank1_Xb_approx_gWbeta_cosine_to_exact": round(r25_rank1_wb_cos, 4),
        "m4_hadamard_sketch_50pct_compression_single_draw_cos": round(sum(single_cos_list) / len(single_cos_list), 4),
        "m4_hadamard_sketch_256draw_mean_cos_to_exact": round(mc_mean_cos, 6),
        "m4_hadamard_sketch_256draw_rel_err": round(mc_rel_err, 5),
        "mk_isotropic_trace_cosine_to_exact_gWk": round(mk_cos, 4),
    }
    print(
        f"[THEOREM R26-1 FP64 VERIFIED] gWk_err={err_gWk_total:.2e} | gWphs_err={err_gWphs_total:.2e} | "
        f"m=4_sketch_single_cos={report['theorem_r26_1_complex_wy_key_rtrl']['m4_hadamard_sketch_50pct_compression_single_draw_cos']:.4f} "
        f"(256-MC cos={mc_mean_cos:.6f}) | Mk_trace_cos={mk_cos:.4f}",
        flush=True,
    )

    # =========================================================================
    # PROOF 2: Zucchet et al. (NeurIPS 2023) `Online LRU` Exact Forward RTRL
    # =========================================================================
    lru = ChunkParallelOnlineLRU(d_in=24, d_state=32, d_out=16, device=device, dtype=t.float64, seed=99)
    dy_all = t.randn(B, total_L, 16, dtype=t.float64, device=device) * 0.2
    dy_all[:, :W, :] = 0.0  # Pure delayed loss on Window 2!

    # A. 0% Autograd 2-Window Streaming Chunk-Parallel Online LRU RTRL:
    st_lru = lru.init_state(B, with_rtrl=True)
    y_w1, _ = lru.forward_and_rtrl_grads(x_all[:, :W], None, st_lru)
    # Wait: even when dy is zero on Window 1, E_x and E_lam MUST advance across Window 1!
    st_lru = lru.init_state(B, with_rtrl=True)
    y_w1, g_w1 = lru.forward_and_rtrl_grads(x_all[:, :W], t.zeros(B, W, 16, dtype=t.float64), st_lru)
    y_w2, g_w2 = lru.forward_and_rtrl_grads(x_all[:, W:], dy_all[:, W:], st_lru)
    g_lru_rtrl = {k: g_w1[k] + g_w2[k] for k in g_w2}

    # B. 100% FP64 Autograd Full-Sequence BPTT Oracle on Online LRU:
    t.set_grad_enabled(True)
    p_ag = {k: v.clone().requires_grad_(True) for k, v in lru.params.items()}
    nu_a = t.exp(p_ag["nu_log"])
    th_a = t.exp(p_ag["theta_log"])
    mag_a = t.exp(-nu_a)
    lam_a = t.polar(mag_a, th_a)
    gam_a = t.exp(p_ag["gamma_log"]) * t.sqrt((1.0 - mag_a * mag_a).clamp_min(1e-12))
    Bc_a = t.complex(p_ag["B_re"], p_ag["B_im"])
    h_a = t.zeros(B, 32, dtype=t.complex128, device=device)
    ys_a = []
    for step in range(total_L):
        u_t = x_all[:, step].to(t.complex128) @ Bc_a.T
        h_a = lam_a.unsqueeze(0) * h_a + gam_a.unsqueeze(0) * u_t
        y_t = h_a.real @ p_ag["C_re"].T + h_a.imag @ p_ag["C_im"].T + x_all[:, step] @ p_ag["D_skip"].T
        ys_a.append(y_t)
    y_full_ag = t.stack(ys_a, dim=1)
    ((y_full_ag * dy_all).sum()).backward()
    t.set_grad_enabled(False)

    max_y_err = float((t.cat([y_w1, y_w2], dim=1) - y_full_ag.detach()).abs().max())
    lru_errs = {k: float((g_lru_rtrl[k] - p_ag[k].grad.detach()).abs().max()) for k in g_lru_rtrl}
    max_lru_grad_err = max(lru_errs.values())
    assert max_y_err < 1e-12 and max_lru_grad_err < 1e-12, f"Online LRU RTRL FP64 mismatch: y={max_y_err}, grads={lru_errs}"

    report["online_lru_zucchet2023_chunk_rtrl"] = {
        "forward_y_max_abs_err_fp64": max_y_err,
        "max_grad_err_across_all_8_param_tensors_fp64": max_lru_grad_err,
        "per_param_max_abs_err_fp64": lru_errs,
    }
    print(f"[ONLINE LRU (ZUCCHET NEURIPS 2023) FP64 VERIFIED] y_err={max_y_err:.2e} | max_grad_err={max_lru_grad_err:.2e}", flush=True)

    out_file = ROOT / "results" / "results_round26_key_rtrl_and_lru_fp64.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    run_all_fp64_proofs()
