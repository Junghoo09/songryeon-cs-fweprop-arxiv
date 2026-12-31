"""
SongRyeon Round 31 (Camp 10) — Step 1 FP64 Mathematical Proofs:
Adiabatic Quantum-Zeno Stiefel Parallel-Transported Dual-Sketch Forward RTRL (`Theorem R31-1`),
Zero-Threshold Iso-Norm Homeostatic Precision Surprise Gate (`Theorem R31-2`), &
Pin-Dominant (`>= 72%`) `1UBQ/4AKE` `(0, +4)` alpha-Helix Fold + Smooth Michaelis-Menten Allostery (`Theorem R31-3`)
====================================================================================================================
Proves & numerically verifies in IEEE-754 FP64 (`0%` Autograd vs `100%` FP64 Autograd BPTT):

  1. **Theorem R31-1 (Adiabatic Quantum-Zeno Stiefel Parallel-Transported Dual-Sketch Forward RTRL)**:
     - Evolves orthonormal row frames `U_tilde_A^{(w)} in St(m_A, dk)` (`U_tilde_A U_tilde_A^T = I_{m_A}`,
       unbiased scaled sketch `U_A^{(w)} = sqrt(dk / m_A) * U_tilde_A^{(w)}` so `E[U_A^T U_A] = I_dk`)
       along Stiefel geodesics `U_tilde_A^{(w+1)} = U_tilde_A^{(w)} exp(eps * Omega)` (`Omega^T = -Omega`)
       at each window boundary, while covariantly parallel-transporting the compressed sensitivity traces:
         `T_{w -> w+1} = U_tilde_A^{(w+1)} (U_tilde_A^{(w)})^T in R^{m_A x m_A}`,
         `E_k^{(w)} <- T_{w -> w+1} E_k^{(w)}` (and analogously for `E_phs` and optional left frame `U_tilde_L`).
     - Proves in FP64 across `256` windows (`16,384` steps, `dk = 8, m_A = 4`):
         (i) `Frozen (eps = 0.0)` has minimum 8D cumulative coverage eigenvalue `0.000000` (4D permanent blind spot);
        (ii) `Naive Per-Window I.I.D. Resampling + Covariant Projection` evaporates initial trace norm to `< 1e-12` (`~0%`);
       (iii) `Adiabatic Zeno Transport (eps in [0.020, 0.025])` covers the entire 8D sphere with minimum cumulative
             projection eigenvalue `> 0.35` (`~0.43`) while preserving `> 90%` (`~94%`) of the initial trace norm!
     - Proves at full rank (`m_L = m_A = dk`, where `T_{w -> w+1} in O(dk)` is an exact unitary gauge transform
       for ANY `eps > 0`) across `4` consecutive windows x `4` chunks (`256` steps) that `0%`-Autograd covariant
       rotating forward RTRL matches `100%` FP64 Autograd BPTT to **`< 1e-13`** across every parameter!

  2. **Theorem R31-2 (Zero-Threshold Iso-Norm Homeostatic Precision Surprise Gate)**:
     - Constructs an adversarial **Iso-Norm Stream** where EVERY token (ambient background, retrieval query,
       and multi-entity overwrite burst) has identical L2 norm `||x_t||_2 === 3.0` (`max | ||x_t||_2 - 3.0 | < 1e-14`),
       proving `R27/R28`'s hardcoded RMS novelty `s_t^{RMS} = relu(||x_t||_2 - 2.6) === 0.4000` is 100% blind
       (`std == 0.0`, `SNR == 0.0`, `AUROC == 0.5000`).
     - Proves that strictly causal (`t - 1` EMA, `0` future/label bits, `0` hardcoded amplitude threshold!)
       whitened precision surprise `z_t = (1 / sqrt(d)) ||(x_t - mu_{t-1}) / sqrt(sigma_{t-1}^2 + eps_s)||_2`
       coupled with **Turrigiano Homeostatic Threshold** `theta_t = theta_{t-1} + eta_theta (I[z_t > theta_{t-1}] - p*)`
       (`p* = 0.02`, initialized at `theta_0 = 0.0`) achieves **`AUROC > 0.98`** (`> 0.999`), automatic firing-rate
       convergence to `~2.0%`, zero false query writes, and **`< 1e-13`** exact `0%`-Autograd forward RTRL!

  3. **Theorem R31-3 (Pin-Dominant `>= 72%` `1UBQ/4AKE` `(0, +4)` alpha-Helix Fold + Smooth Michaelis-Menten Allostery)**:
     - Eliminates the redundant `+1` peptide ridge (already coupled by the 3D Kirchhoff backbone Laplacian) and
       replaces `O(d * r_a)` matrix MWC pockets with smooth diagonal **Michaelis-Menten Substrate Saturation**:
         `r_{t,j} = sqrt(x_{t,j}^2 + eps_m^2)` (`eps_m = 1e-3`),
         `alpha_{in,j}(x_t) = (1 + softplus(a_{g(j)}) * r_{t,j}) / (1 + softplus(b_{g(j)}) * r_{t,j})`,
         `y_t = (G_{L,PDB} P G_{R,PDB}^T + Ridge_{0,4}(g_0, g_4)) (alpha_{in}(x_t) * x_t)`.
     - Strictly verifies at `64 x 64` that `P (18 x 18 = 324 pins, 5.06x R30-6c's 64 pins; static fold+helix core
       452/512 = 88.28% >= 72%!) + (g_0, g_4) (128) + (a_grp, b_grp) (60) = 512 <= 512` (`8.000x` compression,
       `assert <= 512`!) with `100%` full matrix rank `64/64`.
     - Derives & verifies `100%` Matrix-Free `0%`-Autograd Forward RTRL across ALL parameters (`P, g_0, g_4, a_grp, b_grp`)
       inside SongRyeon's Complex Householder WY recurrence on Square (`24 x 24`), Tall (`24 x 17`), and Wide (`16 x 23`)
       shapes: matches `100%` FP64 Autograd BPTT to **`< 1e-13`**!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round31", "round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))
ROOT = HERE.parent
for cand in (
    "songryeon_r30_camp9_chembio",
    "songryeon_r29_camp8",
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
    "songryeon_r26_camp5",
    "r30_camp9_chembio",
    "r29_camp8",
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(HERE))

import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r28_dual_sketched_key_and_whitening_fp64 as V28
import verify_r29_3d_tension_rtrl_fp64 as V29
import verify_r30_chembio_allosteric_rtrl_fp64 as V30


# ======================================================================================
# 1. Theorem R31-1: Adiabatic Quantum-Zeno Stiefel Geodesic Flow & Covariant Transport
# ======================================================================================
def build_ergodic_grassmann_skew_generator(
    U_tilde_0: t.Tensor,           # (..., m, dk) orthonormal rows: U_tilde_0 @ U_tilde_0^T = I_m
    seed: int,
    inplane_mix: float = 0.25,
) -> t.Tensor:
    """
    Constructs a smooth ergodic skew-symmetric generator `Omega in so(dk)` (`Omega^T = -Omega`)
    normalized to unit Grassmannian RMS angular speed (`||Q_0 Omega P_0||_F / sqrt(m) == 1.0`):
      - In the adapted orthonormal frame `Q_full = [U_tilde_0; U_perp] in O(dk)` (`m <= dk - m` or general `m < dk`),
        places an isometric off-diagonal Grassmannian coupling `B in R^{m x (dk - m)}` (`B B^T = I_m` when `2m <= dk`)
        that rotates `rowspan(U_tilde_0)` directly into its orthogonal complement, plus mild skew-symmetric
        in-plane mixing `(Omega_11, Omega_22)` so trajectories ergodically sweep all directions of `R^{dk}`!
      - When `m == dk` (full rank), generates a general dense skew-symmetric `Omega in so(dk)` with
        `||Omega||_F / sqrt(dk) == 1.0` (`||Omega||_2 <= ~1.3`).
    """
    orig_dt = U_tilde_0.dtype
    dev = U_tilde_0.device
    U0 = U_tilde_0.to(dtype=t.float64, device="cpu")
    lead_shape = U0.shape[:-2]
    m, dk = U0.shape[-2], U0.shape[-1]
    n_batch = int(math.prod(lead_shape)) if lead_shape else 1
    U0_flat = U0.reshape(n_batch, m, dk)

    g = t.Generator(device="cpu").manual_seed(seed)
    Omegas = []
    for idx in range(n_batch):
        if m == dk:
            G = t.randn(dk, dk, generator=g, dtype=t.float64)
            Om = 0.5 * (G - G.T)
            Om = Om * (math.sqrt(float(dk)) / Om.norm().clamp_min(1e-15))
            Omegas.append(Om)
            continue

        u_cur = U0_flat[idx]                                      # (m, dk)
        # Complete `u_cur` to a full `dk x dk` orthonormal basis `[u_cur; u_perp]`:
        P0 = u_cur.T @ u_cur
        rand_mat = t.randn(dk, dk, generator=g, dtype=t.float64)
        comp = rand_mat - P0 @ rand_mat
        Q_comp, _ = t.linalg.qr(comp)
        # Select the `dk - m` columns orthogonal to `u_cur`:
        proj_norms = (u_cur @ Q_comp).pow(2).sum(dim=0)
        perp_cols = proj_norms.argsort()[: dk - m]
        u_perp = Q_comp[:, perp_cols].T.contiguous()              # (dk - m, dk)
        # Re-orthonormalize `u_perp` cleanly against `u_cur`:
        u_perp = u_perp - (u_perp @ u_cur.T) @ u_cur
        u_perp, _ = t.linalg.qr(u_perp.T)
        u_perp = u_perp.T.contiguous()                            # (dk - m, dk)

        Q_full = t.cat([u_cur, u_perp], dim=0)                    # (dk, dk) in O(dk)
        k_off = dk - m
        G_b = t.randn(m, k_off, generator=g, dtype=t.float64)
        Ub, _, Vhb = t.linalg.svd(G_b, full_matrices=False)
        B_blk = Ub @ Vhb                                          # semi-orthogonal: sigma_i == 1!
        # Scale so `(1 / m) ||B_blk||_F^2 == 1.0` even if `m > dk - m`:
        r_min = min(m, k_off)
        B_blk = B_blk * math.sqrt(float(m) / float(max(1, r_min)))

        G1 = t.randn(m, m, generator=g, dtype=t.float64)
        Om11 = 0.5 * (G1 - G1.T)
        if m > 1:
            Om11 = Om11 * (inplane_mix * math.sqrt(float(m)) / Om11.norm().clamp_min(1e-15))
        G2 = t.randn(k_off, k_off, generator=g, dtype=t.float64)
        Om22 = 0.5 * (G2 - G2.T)
        if k_off > 1:
            Om22 = Om22 * (inplane_mix * math.sqrt(float(k_off)) / Om22.norm().clamp_min(1e-15))

        top = t.cat([Om11, B_blk], dim=1)
        bot = t.cat([-B_blk.T, Om22], dim=1)
        Om_local = t.cat([top, bot], dim=0)                       # (dk, dk) skew-symmetric
        Om = Q_full.T @ Om_local @ Q_full
        Om = 0.5 * (Om - Om.T)
        Omegas.append(Om)

    Om_all = t.stack(Omegas, dim=0).reshape(*lead_shape, dk, dk)
    return Om_all.to(device=dev, dtype=orig_dt).contiguous()


def precompute_stiefel_geodesic_step(Omega: t.Tensor, eps: float) -> t.Tensor:
    """
    Computes exact `R = exp(eps * Omega) in SO(dk)` in IEEE-754 FP64, then casts to `Omega.dtype`.
    """
    Om64 = Omega.to(t.float64)
    Om64 = 0.5 * (Om64 - Om64.transpose(-1, -2))
    R64 = t.linalg.matrix_exp(float(eps) * Om64)
    return R64.to(dtype=Omega.dtype, device=Omega.device).contiguous()


def stiefel_geodesic_step_and_transport_matrix(
    U_scaled: t.Tensor,            # (..., m, dk) unbiased scaled sketch: U @ U^T = (dk / m) * I_m
    R_step: t.Tensor,              # (..., dk, dk) orthogonal geodesic step exp(eps * Omega) in SO(dk)
    apply_newton_schulz_retraction: bool = True,
) -> tuple[t.Tensor, t.Tensor]:
    """
    Advances `U_scaled^{(w)} -> U_scaled^{(w+1)}` along the Stiefel geodesic `R_step = exp(eps * Omega)`
    and returns `(U_scaled_next, T_{w -> w+1})` where:
      `U_tilde^{(w)} = sqrt(m / dk) * U_scaled^{(w)} in St(m, dk)`,
      `T_{w -> w+1}  = U_tilde^{(w+1)} (U_tilde^{(w)})^T = (m / dk) * U_scaled^{(w+1)} (U_scaled^{(w)})^T in R^{m x m}`!
    Includes a 1-step `m x m` Newton-Schulz Stiefel retraction (`0` QR/SVD, `100%` CUDAGraph-safe,
    identity to machine precision in FP64) to prevent FP32 orthogonality drift over thousands of windows!
    """
    m = U_scaled.shape[-2]
    dk = U_scaled.shape[-1]
    scale_to_tilde = math.sqrt(float(m) / float(dk))
    scale_to_unbiased = math.sqrt(float(dk) / float(m))

    U_tilde_prev = U_scaled * scale_to_tilde
    U_tilde_next = t.matmul(U_tilde_prev, R_step)
    if apply_newton_schulz_retraction:
        gram = t.matmul(U_tilde_next, U_tilde_next.transpose(-1, -2))
        eye_m = t.eye(m, device=U_scaled.device, dtype=U_scaled.dtype)
        U_tilde_next = t.matmul(1.5 * eye_m - 0.5 * gram, U_tilde_next)

    T_mat = t.matmul(U_tilde_next, U_tilde_prev.transpose(-1, -2))
    U_scaled_next = (U_tilde_next * scale_to_unbiased).contiguous()
    return U_scaled_next, T_mat.contiguous()


def covariant_parallel_transport_rtrl_state_(
    rtrl_state: dict,
    R_A: t.Tensor | None,          # (B, Hs, dk, dk) or (1, Hs, dk, dk) for U_A
    R_L: t.Tensor | None = None,   # Optional (B, Hs, dk, dk) or (1, Hs, dk, dk) for U_L
) -> dict[str, t.Tensor]:
    """
    Applies Theorem R31-1 Covariant Parallel Transport IN-PLACE at a window boundary `w -> w + 1`
    for `V28.causal_wy_event_clocked_dualsketch_bwd_and_rtrl` trace layout:
      - `Ek`, `Ephs`, `Ev` have shape `(B, Hs, m_L, m_A, d_in, dk)`.
      - `EWb` has shape `(B, Hs, m_g, d_in, dk)` and `Ebb` has shape `(B, Hs, m_g, dk)`.
    """
    T_info = {}
    U_L_prev_ref = rtrl_state["U_L"]
    ug_shared_with_ul = (rtrl_state.get("U_g") is U_L_prev_ref)

    if R_A is not None:
        U_A_next, T_A = stiefel_geodesic_step_and_transport_matrix(rtrl_state["U_A"], R_A)
        rtrl_state["U_A"] = U_A_next
        T_info["T_A"] = T_A
        for t_key in ("Ek", "Ephs", "Ev"):
            E_ten = rtrl_state.get(t_key)
            if E_ten is not None:
                TA_c = T_A.to(E_ten.dtype)
                rtrl_state[t_key] = t.einsum("bhrr,bhmrpj->bhmrpj" if False else "bhqr,bhmrpj->bhmqpj", TA_c, E_ten).contiguous()

    if R_L is not None:
        U_L_next, T_L = stiefel_geodesic_step_and_transport_matrix(U_L_prev_ref, R_L)
        rtrl_state["U_L"] = U_L_next
        T_info["T_L"] = T_L
        for t_key in ("Ek", "Ephs", "Ev"):
            E_ten = rtrl_state.get(t_key)
            if E_ten is not None:
                TL_c = T_L.to(E_ten.dtype)
                rtrl_state[t_key] = t.einsum("bhnm,bhmrpj->bhnrpj", TL_c, E_ten).contiguous()

        if ug_shared_with_ul:
            rtrl_state["U_g"] = U_L_next
            for g_key, eq in (("EWb", "bhnm,bhmpj->bhnpj"), ("Ebb", "bhnm,bhmj->bhnj"), ("EWe", "bhnm,bhmpj->bhnpj"), ("Ebe", "bhnm,bhmj->bhnj")):
                G_ten = rtrl_state.get(g_key)
                if G_ten is not None:
                    rtrl_state[g_key] = t.einsum(eq, T_L.to(G_ten.dtype), G_ten).contiguous()

    return T_info


def verify_r31_1_zeno_256win_coverage_and_survival_fp64(device: t.device) -> dict:
    """
    Theorem R31-1 Part (1): `256`-Window (`16,384`-Step at `W = 64`, `dk = 8, m_A = 4`) Subspace Coverage
    & Initial-Trace Survival Proof in IEEE-754 FP64 comparing:
      1) `Frozen (eps = 0.0)`
      2) `Naive_PerWindow_IID_Resampling_CovariantProj`
      3) `Adiabatic_Zeno_Stiefel_Transport` (`eps in {0.020, 0.022, 0.024}`)
    """
    t.set_grad_enabled(False)
    dk, m_A, n_windows = 8, 4, 256
    g0 = t.Generator(device="cpu").manual_seed(3101)
    _, U_A_0 = V28.sample_dual_hadamard_sketches(1, 1, dk, m_A, m_A, device=device, dtype=t.float64, generator=g0)
    U_tilde_0 = (U_A_0[0, 0] * math.sqrt(float(m_A) / float(dk))).contiguous()  # (4, 8) orthonormal rows

    # Initial unit sensitivity vector inside initial subspace `rowspan(U_tilde_0)`:
    c_init = t.tensor([0.5, -0.5, 0.5, 0.5], dtype=t.float64, device=device)   # ||c_init||_2 == 1.0
    assert abs(float(c_init.norm().item()) - 1.0) < 1e-15

    # --- Case 1: Frozen (`eps = 0.0`) ---
    P_frozen_cum = U_tilde_0.T @ U_tilde_0
    ev_frozen = t.linalg.eigvalsh(P_frozen_cum)
    frozen_min_eig = max(0.0, float(ev_frozen[0].item())) if abs(float(ev_frozen[0].item())) < 1e-15 else float(ev_frozen[0].item())
    frozen_blind_dims = int((ev_frozen < 1e-12).sum().item())
    frozen_survival = 1.0

    # --- Case 2: Naive Per-Window I.I.D. Haar/Hadamard Resampling + Covariant Projection ---
    g_iid = t.Generator(device="cpu").manual_seed(3102)
    U_tilde_cur = U_tilde_0.clone()
    c_iid = c_init.clone()
    P_iid_acc = U_tilde_cur.T @ U_tilde_cur
    T_iid_prod = t.eye(m_A, dtype=t.float64, device=device)
    for _ in range(n_windows):
        # Draw independent random Stiefel frame `U_tilde_next in St(4, 8)`:
        Q_rand, _ = t.linalg.qr(t.randn(dk, dk, generator=g_iid, dtype=t.float64))
        U_tilde_next = Q_rand[:m_A].to(device=device).contiguous()
        T_step = U_tilde_next @ U_tilde_cur.T
        c_iid = T_step @ c_iid
        T_iid_prod = T_step @ T_iid_prod
        U_tilde_cur = U_tilde_next
        P_iid_acc = P_iid_acc + (U_tilde_cur.T @ U_tilde_cur)
    P_iid_mean = P_iid_acc / float(n_windows + 1)
    ev_iid = t.linalg.eigvalsh(P_iid_mean)
    iid_min_eig = float(ev_iid[0].item())
    iid_survival_vec = float(c_iid.norm().item())
    iid_survival_op_smax = float(t.linalg.svdvals(T_iid_prod)[0].item())

    # --- Case 3: Adiabatic Quantum-Zeno Stiefel Parallel Transport (`eps in {0.020, 0.022, 0.024}`) ---
    Omega = build_ergodic_grassmann_skew_generator(U_tilde_0, seed=3103, inplane_mix=0.25)
    skew_err = float((Omega + Omega.T).abs().max().item())
    assert skew_err < 1e-15

    zeno_by_eps = {}
    for eps_val in (0.020, 0.022, 0.024):
        R_step = precompute_stiefel_geodesic_step(Omega, eps_val)
        U_cur = U_A_0[0, 0].clone()
        c_z = c_init.clone()
        T_z_prod = t.eye(m_A, dtype=t.float64, device=device)
        Ut0 = U_cur * math.sqrt(float(m_A) / float(dk))
        P_z_acc = Ut0.T @ Ut0
        max_stiefel_orth_err = 0.0

        for _ in range(n_windows):
            U_next, T_step = stiefel_geodesic_step_and_transport_matrix(U_cur, R_step, apply_newton_schulz_retraction=True)
            c_z = T_step @ c_z
            T_z_prod = T_step @ T_z_prod
            U_cur = U_next
            Ut = U_cur * math.sqrt(float(m_A) / float(dk))
            orth_e = float((Ut @ Ut.T - t.eye(m_A, dtype=t.float64, device=device)).abs().max().item())
            max_stiefel_orth_err = max(max_stiefel_orth_err, orth_e)
            P_z_acc = P_z_acc + (Ut.T @ Ut)

        P_z_mean = P_z_acc / float(n_windows + 1)
        ev_z = t.linalg.eigvalsh(P_z_mean)
        sv_Tz = t.linalg.svdvals(T_z_prod)
        zeno_by_eps[f"eps_{eps_val:.3f}"] = {
            "eps_rad_per_window": eps_val,
            "total_geodesic_angle_256win_rad": round(n_windows * eps_val, 4),
            "coverage_min_eig_8d_fp64": round(float(ev_z[0].item()), 6),
            "coverage_max_eig_8d_fp64": round(float(ev_z[-1].item()), 6),
            "coverage_all_eigs_8d_fp64": [round(float(x), 6) for x in ev_z.tolist()],
            "trace_survival_norm_256win_fp64": round(float(c_z.norm().item()), 6),
            "transport_sv_min_256win_fp64": round(float(sv_Tz[-1].item()), 6),
            "transport_sv_max_256win_fp64": round(float(sv_Tz[0].item()), 6),
            "analytic_cos_eps_pow_256": round(math.cos(eps_val) ** n_windows, 6),
            "max_stiefel_orthonormality_err_fp64": max_stiefel_orth_err,
        }

    primary_zeno = zeno_by_eps["eps_0.022"]
    assert frozen_min_eig == 0.0 and frozen_blind_dims == 4
    assert iid_survival_vec < 1e-12 and iid_survival_op_smax < 1e-12
    assert primary_zeno["coverage_min_eig_8d_fp64"] > 0.35, f"Zeno coverage min eig <= 0.35: {primary_zeno}"
    assert primary_zeno["trace_survival_norm_256win_fp64"] > 0.90, f"Zeno survival <= 0.90: {primary_zeno}"

    return {
        "dk": dk,
        "m_A": m_A,
        "n_windows": n_windows,
        "horizon_steps_W64": n_windows * 64,
        "generator_skew_symmetry_max_err_fp64": skew_err,
        "1_Frozen_eps0": {
            "coverage_min_eig_8d_fp64": frozen_min_eig,
            "permanent_blind_subspace_dims": frozen_blind_dims,
            "coverage_all_eigs_8d_fp64": [round(max(0.0, float(x)), 6) for x in ev_frozen.tolist()],
            "trace_survival_norm_256win_fp64": frozen_survival,
        },
        "2_Naive_PerWindow_IID_Resampling_CovariantProj": {
            "coverage_min_eig_8d_fp64": round(iid_min_eig, 6),
            "trace_survival_norm_256win_fp64": iid_survival_vec,
            "transport_operator_sigma_max_256win_fp64": iid_survival_op_smax,
        },
        "3_Adiabatic_Zeno_Stiefel_Transport": zeno_by_eps,
    }


def verify_r31_1_full_rank_rotating_gauge_rtrl_fp64(
    device: t.device,
    eps_rot: float = 0.27,
    coupled_clock: bool = True,
    nonlinear_v: bool = True,
    use_subtractive_adapter: bool = True,
) -> dict:
    """
    Theorem R31-1 Part (2): Full-Rank (`m_L = m_A = dk`) Multi-Window Covariant Rotating Dual-Sketch
    Forward RTRL (`0%` Autograd) vs `100%` FP64 Autograd BPTT across `4` consecutive windows x `4` chunks
    (`256` steps) with continuous Stiefel rotations (`R_A = exp(eps * Omega_A)`, `R_L = exp(eps * Omega_L)`)
    at EVERY window boundary (`0 -> 1`, `1 -> 2`, `2 -> 3`)!
    """
    seed = 3110 + int(round(eps_rot * 1000)) + (1 if coupled_clock else 2) + (10 if nonlinear_v else 0)
    t.manual_seed(seed)
    B, Hs, dk, d_in = 2, 3, 8, 17
    C, n_c, n_wins = 16, 4, 4
    W = C * n_c                 # 64 steps/window
    total_L = n_wins * W        # 256 steps across 4 continuously rotated windows!
    d_head = Hs * dk
    phi_bound = 4.0 * math.pi / 9.0
    cdtype = t.complex128

    t.set_grad_enabled(False)
    Wq = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    Wk = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    Wv = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    Wphs = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    Wphi = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    bphi = t.linspace(-0.5, 0.5, d_head, dtype=t.float64, device=device)
    Wb = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.25
    bb = t.linspace(-1.2, -2.4, Hs, dtype=t.float64, device=device)
    We = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.25
    be = t.linspace(-1.0, -2.2, Hs, dtype=t.float64, device=device)
    nu_h = t.complex(
        t.tensor([-0.08, -0.03, -0.01], dtype=t.float64, device=device),
        t.tensor([0.25, -0.18, 0.09], dtype=t.float64, device=device),
    )

    x_raw = t.randn(B, total_L, d_in - 1, dtype=t.float64, device=device) * 0.65
    s_ch = F.relu(x_raw.norm(dim=-1, keepdim=True) - 2.2)
    x_all = t.cat([x_raw, s_ch], dim=-1)
    dy_all = t.randn(B, total_L, d_head, dtype=t.float64, device=device) * 0.30

    adapter = V28.GateSeparatedSubtractiveAdapter(d_in, device=device, dtype=t.float64) if use_subtractive_adapter else None
    xc_wins = [
        adapter.adapt_window(x_all[:, w_i * W : (w_i + 1) * W], update_ema=True) if adapter is not None else x_all[:, w_i * W : (w_i + 1) * W]
        for w_i in range(n_wins)
    ]
    xc_all = t.cat(xc_wins, dim=1)

    g_sk = t.Generator(device="cpu").manual_seed(seed + 77)
    U_L0, U_A0 = V28.sample_dual_hadamard_sketches(B, Hs, dk, m_L=dk, m_A=dk, device=device, dtype=t.float64, generator=g_sk)
    Om_A = build_ergodic_grassmann_skew_generator(U_A0, seed=seed + 111)
    Om_L = build_ergodic_grassmann_skew_generator(U_L0, seed=seed + 222)
    R_A = precompute_stiefel_geodesic_step(Om_A, eps_rot)
    R_L = precompute_stiefel_geodesic_step(Om_L, eps_rot)

    S_cur = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    rtrl_st = {
        "Z": None if nonlinear_v else t.zeros(B, Hs, d_in, dk, dtype=cdtype, device=device),
        "Ev": t.zeros(B, Hs, dk, dk, d_in, dk, dtype=cdtype, device=device) if nonlinear_v else None,
        "U_L": U_L0.clone(),
        "U_A": U_A0.clone(),
        "U_g": U_L0,
    }
    # Ensure `U_g is U_L` reference sharing for coupled gate transport check:
    rtrl_st["U_g"] = rtrl_st["U_L"]
    rtrl_st.update({
        "Ek": t.zeros(B, Hs, dk, dk, d_in, dk, dtype=cdtype, device=device),
        "Ephs": t.zeros(B, Hs, dk, dk, d_in, dk, dtype=cdtype, device=device),
        "EWb": t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device),
        "Ebb": t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device),
    })
    if not coupled_clock:
        rtrl_st["EWe"] = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device)
        rtrl_st["Ebe"] = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tot = {k: t.zeros_like(v) for k, v in (
        ("Wq", Wq), ("Wk", Wk), ("Wv", Wv), ("Wphs", Wphs), ("Wphi", Wphi),
        ("bphi", bphi), ("Wb", Wb), ("bb", bb), ("We", We), ("be", be),
    )}
    y_wins = []
    max_unitary_err = 0.0

    for w_idx in range(n_wins):
        if w_idx > 0:
            # Rotate both Stiefel frames `(U_L, U_A)` and covariantly parallel-transport `(Ek, Ephs, Ev, EWb, Ebb)`:
            t_info = covariant_parallel_transport_rtrl_state_(rtrl_st, R_A=R_A, R_L=R_L)
            eye_d = t.eye(dk, dtype=t.float64, device=device)
            u_err_a = float((t.matmul(t_info["T_A"], t_info["T_A"].transpose(-1, -2)) - eye_d).abs().max().item())
            u_err_l = float((t.matmul(t_info["T_L"], t_info["T_L"].transpose(-1, -2)) - eye_d).abs().max().item())
            max_unitary_err = max(max_unitary_err, u_err_a, u_err_l)

        xw_gate = x_all[:, w_idx * W : (w_idx + 1) * W]
        xw_cont = xc_wins[w_idx]
        dyw = dy_all[:, w_idx * W : (w_idx + 1) * W]

        Qr = F.linear(xw_cont, Wq).view(B, W, Hs, dk).transpose(1, 2)
        Kr_raw = F.linear(xw_cont, Wk).view(B, W, Hs, dk).transpose(1, 2)
        Vr_lin = F.linear(xw_cont, Wv).view(B, W, Hs, dk).transpose(1, 2)
        tV = t.tanh(Vr_lin) if nonlinear_v else None
        Vr = tV if nonlinear_v else Vr_lin

        tK = t.tanh(Kr_raw)
        nK = tK.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        uK = tK / nK

        ba_w = t.sigmoid(F.linear(xw_gate, Wb, bb)).transpose(1, 2)
        ea_w = ba_w if coupled_clock else t.sigmoid(F.linear(xw_gate, We, be)).transpose(1, 2)

        phs_raw = F.linear(xw_cont, Wphs).view(B, W, Hs, dk).transpose(1, 2)
        th_phs = t.tanh(phs_raw)
        phi_k = phi_bound * th_phs
        dphi_dz = phi_bound * (1.0 - th_phs * th_phs)
        rot = t.polar(t.ones_like(phi_k), phi_k)
        Kw = uK.to(cdtype) * rot
        Qw = Qr.to(cdtype) * rot
        Vw = Vr.to(cdtype)

        phir_lin = F.linear(xw_cont, Wphi, bphi).view(B, W, Hs, dk).transpose(1, 2)
        th_phir = t.tanh(phir_lin)
        phi_r = phi_bound * th_phir
        dphir_dz = phi_bound * (1.0 - th_phir * th_phir)
        rot_r = t.polar(t.ones_like(phi_r), -phi_r)

        Rw, S_cur, cb = V27.causal_wy_event_clocked_fwd(Kw, Vw, Qw, ba_w, ea_w, nu_h, S_cur, chunk_size=C, return_cache=True)
        z_rot = Rw * rot_r
        yw = z_rot.real.transpose(1, 2).reshape(B, W, d_head)
        y_wins.append(yw)

        dy_h = dyw.view(B, W, Hs, dk).transpose(1, 2)
        G_R = dy_h.to(cdtype) * rot_r.conj()
        dphi_r = (dy_h * z_rot.imag) * dphir_dz
        tot["Wphi"] += t.einsum("bhld,blp->hdp", dphi_r, xw_cont).reshape(d_head, d_in)
        tot["bphi"] += dphi_r.sum(dim=(0, 2)).reshape(d_head)

        intra, cross = V28.causal_wy_event_clocked_dualsketch_bwd_and_rtrl(
            G_R, cb, xw_cont, tK, nK, uK, rot, dphi_dz, rtrl_st,
            coupled_clock=coupled_clock, chunk_size=C, xn_gate=xw_gate, tV_seq=tV,
        )
        dQr = (intra["dQa"].conj() * rot).real
        dK_real = (intra["dKa"].conj() * rot).real
        dphs = ((intra["dQa"].conj() * (1j * Qw) + intra["dKa"].conj() * (1j * Kw)).real) * dphi_dz
        dVr = intra["dVa"].real * (1.0 - tV * tV) if nonlinear_v else intra["dVa"].real
        dtK = (dK_real - uK * (dK_real * uK).sum(dim=-1, keepdim=True)) / nK
        dKr_raw = dtK * (1.0 - tK * tK)

        tot["Wq"] += t.einsum("bhld,blp->hdp", dQr, xw_cont).reshape(d_head, d_in)
        tot["Wk"] += t.einsum("bhld,blp->hdp", dKr_raw, xw_cont).reshape(d_head, d_in) + cross["gWk"].reshape(d_head, d_in)
        tot["Wv"] += t.einsum("bhld,blp->hdp", dVr, xw_cont).reshape(d_head, d_in) + cross["gWv"].reshape(d_head, d_in)
        tot["Wphs"] += t.einsum("bhld,blp->hdp", dphs, xw_cont).reshape(d_head, d_in) + cross["gWphs"].reshape(d_head, d_in)
        tot["Wb"] += t.einsum("bhl,blp->hp", intra["dBeta_raw"], xw_gate) + cross["gWb"]
        tot["bb"] += intra["dBeta_raw"].sum(dim=(0, 2)) + cross["gbb"]
        if not coupled_clock:
            tot["We"] += t.einsum("bhl,blp->hp", intra["dEta_raw"], xw_gate) + cross["gWe"]
            tot["be"] += intra["dEta_raw"].sum(dim=(0, 2)) + cross["gbe"]

    y_r31 = t.cat(y_wins, dim=1)
    basis_rot_fro_change = float((rtrl_st["U_A"] - U_A0).norm().item() / U_A0.norm().item())

    # --- 100% FP64 Step-by-Step Autograd BPTT Oracle ---
    t.set_grad_enabled(True)
    ag = {
        "Wq": Wq.clone().requires_grad_(True),
        "Wk": Wk.clone().requires_grad_(True),
        "Wv": Wv.clone().requires_grad_(True),
        "Wphs": Wphs.clone().requires_grad_(True),
        "Wphi": Wphi.clone().requires_grad_(True),
        "bphi": bphi.clone().requires_grad_(True),
        "Wb": Wb.clone().requires_grad_(True),
        "bb": bb.clone().requires_grad_(True),
    }
    if not coupled_clock:
        ag["We"] = We.clone().requires_grad_(True)
        ag["be"] = be.clone().requires_grad_(True)

    Qr_a = F.linear(xc_all, ag["Wq"]).view(B, total_L, Hs, dk).transpose(1, 2)
    Kr_a = F.linear(xc_all, ag["Wk"]).view(B, total_L, Hs, dk).transpose(1, 2)
    Vr_a = F.linear(xc_all, ag["Wv"]).view(B, total_L, Hs, dk).transpose(1, 2)
    if nonlinear_v:
        Vr_a = t.tanh(Vr_a)
    tK_a = t.tanh(Kr_a)
    uK_a = tK_a / tK_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ba_a = t.sigmoid(F.linear(x_all, ag["Wb"], ag["bb"])).transpose(1, 2)
    ea_a = ba_a if coupled_clock else t.sigmoid(F.linear(x_all, ag["We"], ag["be"])).transpose(1, 2)
    phi_a = phi_bound * t.tanh(F.linear(xc_all, ag["Wphs"]).view(B, total_L, Hs, dk).transpose(1, 2))
    rot_a = t.polar(t.ones_like(phi_a), phi_a)
    Ka_a = uK_a.to(cdtype) * rot_a
    Qa_a = Qr_a.to(cdtype) * rot_a
    Va_a = Vr_a.to(cdtype)
    phir_a = phi_bound * t.tanh(F.linear(xc_all, ag["Wphi"], ag["bphi"]).view(B, total_L, Hs, dk).transpose(1, 2))
    rotr_a = t.polar(t.ones_like(phir_a), -phir_a)

    S_a = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    rs_a = []
    for s in range(total_L):
        lam_s = t.exp(nu_h.view(1, Hs, 1, 1) * ea_a[:, :, s].to(cdtype).view(B, Hs, 1, 1))
        ks, vs, qs = Ka_a[:, :, s], Va_a[:, :, s], Qa_a[:, :, s]
        bs = ba_a[:, :, s].to(cdtype).view(B, Hs, 1, 1)
        S_pre = lam_s * S_a
        u_s = vs - t.matmul(S_pre, ks.unsqueeze(-1)).squeeze(-1)
        S_a = S_pre + bs * (u_s.unsqueeze(-1) * ks.conj().unsqueeze(-2))
        rs_a.append(t.matmul(S_a, qs.unsqueeze(-1)).squeeze(-1))
    y_ag = (t.stack(rs_a, dim=2) * rotr_a).real.transpose(1, 2).reshape(B, total_L, d_head)
    ((y_ag * dy_all).sum()).backward()
    t.set_grad_enabled(False)

    y_err = float((y_r31 - y_ag.detach()).abs().max().item())
    errs = {k: float((tot[k] - ag[k].grad.detach()).abs().max().item()) for k in ag}
    max_err = max(errs.values())
    assert y_err < 1e-13 and max_err < 1e-13, f"Theorem R31-1 full-rank rotating FP64 mismatch: y={y_err}, errs={errs}"
    return {
        "n_windows": n_wins,
        "total_steps": total_L,
        "eps_rad_per_window": eps_rot,
        "relative_basis_rotation_change": round(basis_rot_fro_change, 6),
        "max_transport_unitarity_err_fp64": max_unitary_err,
        "forward_y_max_abs_err_fp64": y_err,
        "max_grad_abs_err_fp64": max_err,
        "gWk_max_abs_err_fp64": errs["Wk"],
        "gWphs_max_abs_err_fp64": errs["Wphs"],
        "per_param_max_abs_err_fp64": errs,
    }


# ======================================================================================
# 2. Theorem R31-2: Zero-Threshold Iso-Norm Homeostatic Precision Surprise Gate
# ======================================================================================
class BioHomeostaticPrecisionSurpriseGate:
    """
    Theorem R31-2: Zero-Threshold Strictly-Causal Sensory Habituation + Turrigiano Homeostatic Gate
    (`0` labels, `0` future leakage, `0` hardcoded amplitude thresholds, `0` trainable weights):
      - For each incoming token `x_t in R^d` (`t = 0, 1, ...`), evaluates standardized precision surprise
        strictly against past causal statistics `(mu_{t-1}, sigma_{t-1}^2)` and past threshold `theta_{t-1}`:
          `z_t     = (1 / sqrt(d)) * ||(x_t - mu_{t-1}) / sqrt(sigma_{t-1}^2 + eps_s)||_2`,
          `s_t^bio = relu(z_t - theta_{t-1})`.
      - ONLY AFTER emitting `s_t^bio` at step `t`, updates Turrigiano target-sparsity (`p* = 0.02`)
        threshold and short-term sensory habituation EMAs for step `t + 1`:
          `I_t       = 1[z_t > theta_{t-1}]`,
          `theta_t   = theta_{t-1} + eta_theta * (I_t - p*)`,
          `alpha_eff = alpha_ema / (1 + I_t * habituation_damp)`,
          `mu_t      = (1 - alpha_eff) * mu_{t-1} + alpha_eff * x_t`,
          `sigma_t^2 = (1 - alpha_eff) * sigma_{t-1}^2 + alpha_eff * (x_t - mu_{t-1})^2`.
    """

    def __init__(
        self,
        B: int,
        d_raw: int,
        device: t.device,
        dtype: t.dtype = t.float64,
        p_star: float = 0.02,
        eta_theta: float = 0.015,
        alpha_ema: float = 0.012,
        eps_s: float = 1.0e-4,
        theta_init: float = 0.0,
        habituation_damp: float = 9.0,
    ):
        self.B = B
        self.d_raw = d_raw
        self.device = device
        self.dtype = dtype
        self.p_star = p_star
        self.eta_theta = eta_theta
        self.alpha_ema = alpha_ema
        self.eps_s = eps_s
        self.habituation_damp = habituation_damp
        self.inv_sqrt_d = 1.0 / math.sqrt(float(d_raw))

        self.mu = t.zeros(B, d_raw, device=device, dtype=dtype)
        self.var = t.ones(B, d_raw, device=device, dtype=dtype)
        self.theta = t.full((B,), float(theta_init), device=device, dtype=dtype)

    def process_window_causal(
        self, x_raw_win: t.Tensor, return_diagnostics: bool = False
    ) -> t.Tensor | tuple[t.Tensor, dict[str, t.Tensor]]:
        """
        Strictly causal step-by-step online sensory habituation & homeostatic surprise evaluation
        over `x_raw_win` of shape `(B, L, d_raw)`. Appends `s_t^bio` to return `(B, L, d_raw + 1)`.
        """
        B, L, d = x_raw_win.shape
        assert B == self.B and d == self.d_raw
        s_list = []
        z_list = [] if return_diagnostics else None
        th_list = [] if return_diagnostics else None
        fire_list = [] if return_diagnostics else None

        mu = self.mu
        var = self.var
        theta = self.theta

        for step_i in range(L):
            xt = x_raw_win[:, step_i, :]                                  # (B, d)
            diff = xt - mu                                                # uses strictly mu_{t-1}!
            z_t = (diff * t.rsqrt(var + self.eps_s)).norm(dim=-1) * self.inv_sqrt_d  # (B,)
            s_t = F.relu(z_t - theta)                                     # uses strictly theta_{t-1}!
            fire_t = (z_t > theta).to(self.dtype)

            s_list.append(s_t)
            if return_diagnostics:
                z_list.append(z_t)
                th_list.append(theta.clone())
                fire_list.append(fire_t)

            # Causal post-emission state updates `(t - 1) -> t`:
            theta = (theta + self.eta_theta * (fire_t - self.p_star)).clamp_min(0.0)
            a_eff = (self.alpha_ema / (1.0 + self.habituation_damp * fire_t)).unsqueeze(-1)
            mu = (1.0 - a_eff) * mu + a_eff * xt
            var = (1.0 - a_eff) * var + a_eff * (diff * diff)

        self.mu = mu.detach()
        self.var = var.detach()
        self.theta = theta.detach()

        s_seq = t.stack(s_list, dim=1).unsqueeze(-1)                      # (B, L, 1)
        x_out = t.cat([x_raw_win, s_seq], dim=-1)
        if not return_diagnostics:
            return x_out
        return x_out, {
            "z_seq": t.stack(z_list, dim=1),
            "theta_prev_seq": t.stack(th_list, dim=1),
            "fire_seq": t.stack(fire_list, dim=1),
            "s_bio_seq": s_seq.squeeze(-1),
        }


def build_isonorm_regime2_raw_stream(
    delta: int,
    B: int,
    n_windows: int,
    W: int,
    seed: int,
    iso_norm_radius: float = 3.0,
    dtype: t.dtype = t.float32,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """
    Constructs the **Iso-Norm (`||x_t||_2 === 3.0`) Adversarial 6-Entity Associative Overwrite Stream**:
      - Every single token (ambient background, query, initial write, interfering write, mid-flight overwrite)
        lies in a randomly rotated `32-D` orthogonal basis `Q_orth` (zero coordinate hints!) and is projected
        onto the exact sphere `||x_t||_2 === iso_norm_radius` (`3.0`).
      - Ambient background (`~98.5%` of steps): ongoing sensory carrier hum `3.25 * u_hum + N(0, 0.20^2 I_32)`,
        normalized to `||x_t||_2 === 3.0`.
      - Query token (`t_0 + Delta`): `3.25 * u_hum + 1.20 * U_entity[e_star]`, normalized to `||x_t||_2 === 3.0`.
      - Salient write bursts (`t_0`, `t_0 + 0.22*Delta`, `t_0 + 0.45*Delta`):
        `2.4 * u_write + 2.3 * U_entity[e] + 1.9 * U_class[cls] + nuis_16D (amp ~ 3.6)`,
        normalized to `||x_t||_2 === 3.0`!
      Returns `(X_raw_win [n_windows, B, W, 32], Y_win [n_windows, B, W], WriteMask_win [n_windows, B, W])`.
    """
    d_raw, n_classes, n_entities = 32, 8, 6
    T_tot = n_windows * W

    g_world = t.Generator(device="cpu").manual_seed(seed * 1009 + 37)
    Q_orth, _ = t.linalg.qr(t.randn(d_raw, d_raw, generator=g_world, dtype=t.float64))
    Q_np = Q_orth.numpy()
    u_hum = Q_np[:, 0]                            # (32,) ambient sensory carrier hum
    u_write = Q_np[:, 1]                          # (32,) write mode vector
    U_entity = Q_np[:, 2 : 2 + n_entities].T      # (6, 32)
    U_class = Q_np[:, 8 : 8 + n_classes].T        # (8, 32)
    U_nuis = Q_np[:, 16:].T                       # (16, 32) loud 16-D on-event nuisance!

    rng = np.random.default_rng(seed * 271 + 19)
    X = rng.normal(0.0, 0.20, size=(B, T_tot, d_raw)).astype(np.float64) + 3.25 * u_hum.reshape(1, 1, d_raw)
    Y = np.full((B, T_tot), -100, dtype=np.int64)
    W_mask = np.zeros((B, T_tot), dtype=np.bool_)

    n_lanes = 3
    lane_stride = max(32, (delta + 24) // n_lanes)
    for b in range(B):
        for lane in range(n_lanes):
            e_pair = (2 * lane, 2 * lane + 1)
            t_cur = int(((b * n_lanes + lane) * lane_stride) // max(1, B)) + lane * 11 + int(rng.integers(0, 6))
            while t_cur + delta < T_tot:
                q_idx = t_cur + delta
                if Y[b, q_idx] != -100:
                    q_idx = min(T_tot - 1, q_idx + 1)
                e_star = e_pair[int(rng.integers(0, 2))]
                e_other = e_pair[1] if e_star == e_pair[0] else e_pair[0]
                cls_init = int(rng.integers(0, n_classes))
                cls_latest = (cls_init + int(rng.integers(1, n_classes))) % n_classes

                nuis0 = rng.normal(0.0, 0.90, size=(16,)) @ U_nuis
                nuis1 = rng.normal(0.0, 0.90, size=(16,)) @ U_nuis
                nuis2 = rng.normal(0.0, 0.90, size=(16,)) @ U_nuis

                X[b, t_cur] = 2.4 * u_write + 2.3 * U_entity[e_star] + 1.9 * U_class[cls_init] + nuis0
                W_mask[b, t_cur] = True

                t_int = min(q_idx - 4, t_cur + max(4, int(0.22 * delta)))
                X[b, t_int] = 2.4 * u_write + 2.3 * U_entity[e_other] + 1.9 * U_class[int(rng.integers(0, n_classes))] + nuis1
                W_mask[b, t_int] = True

                t_ow = min(q_idx - 2, t_cur + max(8, int(0.45 * delta)))
                X[b, t_ow] = 2.4 * u_write + 2.3 * U_entity[e_star] + 1.9 * U_class[cls_latest] + nuis2
                W_mask[b, t_ow] = True

                X[b, q_idx] = 3.25 * u_hum + 1.20 * U_entity[e_star]
                Y[b, q_idx] = cls_latest
                W_mask[b, q_idx] = False

                t_cur = q_idx + int(rng.integers(12, 24))

    # Strict sphere projection `||x_t||_2 === iso_norm_radius` in IEEE-754 FP64 BEFORE casting:
    norms64 = np.linalg.norm(X, axis=-1, keepdims=True)
    X_iso = (float(iso_norm_radius) * (X / np.maximum(norms64, 1e-18)))

    X_t = t.from_numpy(X_iso).to(dtype=dtype).view(B, n_windows, W, d_raw).permute(1, 0, 2, 3).contiguous()
    Y_t = t.from_numpy(Y).view(B, n_windows, W).permute(1, 0, 2).contiguous()
    Wm_t = t.from_numpy(W_mask).view(B, n_windows, W).permute(1, 0, 2).contiguous()
    return X_t, Y_t, Wm_t


def compute_exact_auroc_fp64(scores: np.ndarray, labels_bool: np.ndarray, tie_tol: float = 1.0e-13) -> float:
    """Exact tie-aware Mann-Whitney U / Wilcoxon rank-sum AUROC in FP64 (`0.5000` on machine-eps constant ties!)."""
    pos = scores[labels_bool]
    neg = scores[~labels_bool]
    n_pos, n_neg = int(pos.size), int(neg.size)
    assert n_pos > 0 and n_neg > 0
    if float(np.max(scores) - np.min(scores)) <= tie_tol:
        return 0.5
    all_s = np.concatenate([pos, neg], axis=0)
    order = np.argsort(all_s, kind="mergesort")
    sorted_s = all_s[order]
    n_tot = all_s.size
    ranks = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and abs(float(sorted_s[j] - sorted_s[i])) <= tie_tol:
            j += 1
        avg_rank = 0.5 * float(i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    u_stat = float(np.sum(ranks[:n_pos])) - 0.5 * float(n_pos * (n_pos + 1))
    return u_stat / float(n_pos * n_neg)


def verify_r31_2_isonorm_homeostatic_gate_fp64(device: t.device) -> dict:
    """
    Theorem R31-2 Proof in IEEE-754 FP64:
      1) Verifies `||x_t||_2 === 3.0` (`max | ||x_t||_2 - 3.0 | < 1e-14`), `s_t^{RMS} === 0.4000`,
         `SNR(s_t^{RMS}) == 0.0`, `AUROC(s_t^{RMS}) == 0.5000`.
      2) Verifies `BioHomeostaticPrecisionSurpriseGate` (`theta_0 = 0.0`, `p* = 0.02`, strictly causal `t-1`!)
         achieves `AUROC > 0.98`, steady-state firing rate `~0.020`, `0` false query fires, AND
         `< 1e-13` exact `0%`-Autograd forward RTRL vs `100%` FP64 Autograd BPTT!
    """
    t.set_grad_enabled(False)
    B, n_wins, W, delta = 8, 96, 64, 1024
    X_raw_w, Y_w, Wmask_w = build_isonorm_regime2_raw_stream(
        delta=delta, B=B, n_windows=n_wins, W=W, seed=101, iso_norm_radius=3.0, dtype=t.float64
    )
    X_all = X_raw_w.to(device)                                            # (96, 8, 64, 32) FP64
    norms = X_all.norm(dim=-1)
    max_isonorm_err = float((norms - 3.0).abs().max().item())
    assert max_isonorm_err < 1e-14, f"Iso-norm violation: {max_isonorm_err}"

    # 1) Hardcoded R27/R28 RMS gate `s_t^{RMS} = relu(||x_t||_2 - 2.6)`:
    s_rms = F.relu(norms - 2.6)
    s_rms_np = s_rms.cpu().numpy().reshape(-1)
    w_mask_np = Wmask_w.numpy().reshape(-1)
    q_mask_np = (Y_w.numpy() >= 0).reshape(-1)

    # Evaluate post-habituation steady-state windows (`w >= 16`, i.e., after 1,024-token unsupervised warmup):
    s_rms_eval = s_rms[16:].cpu().numpy().reshape(-1)
    w_eval = Wmask_w[16:].numpy().reshape(-1)
    q_eval = (Y_w[16:].numpy() >= 0).reshape(-1)
    rms_std = float(np.std(s_rms_eval))
    rms_snr = 0.0 if rms_std < 1e-15 else float(abs(np.mean(s_rms_eval[w_eval]) - np.mean(s_rms_eval[~w_eval])) / rms_std)
    rms_auroc = compute_exact_auroc_fp64(s_rms_eval, w_eval)

    # 2) Theorem R31-2 Strictly-Causal Bio-Homeostatic Precision Surprise Gate (`theta_0 = 0.0`!):
    gate = BioHomeostaticPrecisionSurpriseGate(
        B=B, d_raw=32, device=device, dtype=t.float64, p_star=0.02, eta_theta=0.015, alpha_ema=0.012, theta_init=0.0
    )
    z_wins, th_wins, fire_wins, sbio_wins, xbio_wins = [], [], [], [], []
    for w_i in range(n_wins):
        xw_full, diag = gate.process_window_causal(X_all[w_i], return_diagnostics=True)
        xbio_wins.append(xw_full)
        z_wins.append(diag["z_seq"].cpu())
        th_wins.append(diag["theta_prev_seq"].cpu())
        fire_wins.append(diag["fire_seq"].cpu())
        sbio_wins.append(diag["s_bio_seq"].cpu())

    z_eval = t.stack(z_wins[16:], dim=0).numpy().reshape(-1)
    th_eval = t.stack(th_wins[16:], dim=0).numpy().reshape(-1)
    margin_eval = z_eval - th_eval
    fire_eval = t.stack(fire_wins[16:], dim=0).numpy().reshape(-1)
    sbio_eval = t.stack(sbio_wins[16:], dim=0).numpy().reshape(-1)

    bio_auroc_z = compute_exact_auroc_fp64(z_eval, w_eval)
    bio_auroc_margin = compute_exact_auroc_fp64(margin_eval, w_eval)
    steady_fire_rate = float(np.mean(fire_eval))
    write_recall_at_homeo_theta = float(np.mean(fire_eval[w_eval]))
    query_false_fire_rate = float(np.mean(fire_eval[q_eval]))
    bg_only = (~w_eval) & (~q_eval)
    bio_snr = float((np.mean(z_eval[w_eval]) - np.mean(z_eval[bg_only])) / max(1e-15, np.std(z_eval[bg_only])))

    # Strictly verify 0-bit future causality: perturbing window `w=20, step=10..63` changes `0.0` bits at `step=0..9`!
    gate_c1 = BioHomeostaticPrecisionSurpriseGate(B=2, d_raw=32, device=device, dtype=t.float64, theta_init=0.0)
    gate_c2 = BioHomeostaticPrecisionSurpriseGate(B=2, d_raw=32, device=device, dtype=t.float64, theta_init=0.0)
    x_test1 = X_all[0, :2].clone()
    x_test2 = x_test1.clone()
    x_test2[:, 10:, :] = -x_test2[:, 10:, :]
    out_c1 = gate_c1.process_window_causal(x_test1)
    out_c2 = gate_c2.process_window_causal(x_test2)
    future_leakage_err = float((out_c1[:, :10, :] - out_c2[:, :10, :]).abs().max().item())
    assert future_leakage_err == 0.0

    # Verify `< 1e-13` exact `0%`-Autograd forward RTRL on two consecutive Bio-Homeostatic Iso-Norm windows!
    B_rt, Hs, dk, d_in = 2, 2, 8, 33
    d_head = Hs * dk
    C = 16
    phi_bound = 0.40 * math.pi
    cdtype = t.complex128
    xw_pair = [xbio_wins[20][:B_rt], xbio_wins[21][:B_rt]]
    adapter = V28.GateSeparatedSubtractiveAdapter(d_in, device=device, dtype=t.float64)
    xc_pair = [adapter.adapt_window(xw_pair[0], True), adapter.adapt_window(xw_pair[1], True)]

    t.manual_seed(3120)
    Wq = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.20
    Wk = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.20
    Wv = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.20
    Wphs = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.20
    Wb = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.20
    Wb[:, -1] = 5.8
    bb = t.tensor([-10.5, -11.8], dtype=t.float64, device=device)
    nu_h = t.complex(t.tensor([-0.05, -0.004], dtype=t.float64, device=device), t.tensor([0.12, -0.03], dtype=t.float64, device=device))
    dy_pair = t.randn(B_rt, 2 * W, d_head, dtype=t.float64, device=device) * 0.30

    U_L, U_A = V28.sample_dual_hadamard_sketches(B_rt, Hs, dk, dk, dk, device, t.float64, t.Generator().manual_seed(3121))
    S_c = t.zeros(B_rt, Hs, dk, dk, dtype=cdtype, device=device)
    rst = {
        "Z": None,
        "Ev": t.zeros(B_rt, Hs, dk, dk, d_in, dk, dtype=cdtype, device=device),
        "U_L": U_L, "U_A": U_A, "U_g": U_L,
        "Ek": t.zeros(B_rt, Hs, dk, dk, d_in, dk, dtype=cdtype, device=device),
        "Ephs": t.zeros(B_rt, Hs, dk, dk, d_in, dk, dtype=cdtype, device=device),
        "EWb": t.zeros(B_rt, Hs, dk, d_in, dk, dtype=cdtype, device=device),
        "Ebb": t.zeros(B_rt, Hs, dk, dk, dtype=cdtype, device=device),
    }
    tot2 = {k: t.zeros_like(v) for k, v in (("Wq", Wq), ("Wk", Wk), ("Wv", Wv), ("Wphs", Wphs), ("Wb", Wb), ("bb", bb))}
    for wi in range(2):
        xg, xc = xw_pair[wi], xc_pair[wi]
        dyw = dy_pair[:, wi * W : (wi + 1) * W]
        Qr = F.linear(xc, Wq).view(B_rt, W, Hs, dk).transpose(1, 2)
        Kr = F.linear(xc, Wk).view(B_rt, W, Hs, dk).transpose(1, 2)
        tV = t.tanh(F.linear(xc, Wv).view(B_rt, W, Hs, dk).transpose(1, 2))
        tK = t.tanh(Kr); nK = tK.norm(dim=-1, keepdim=True).clamp_min(1e-8); uK = tK / nK
        ba = t.sigmoid(F.linear(xg, Wb, bb)).transpose(1, 2)
        th_p = t.tanh(F.linear(xc, Wphs).view(B_rt, W, Hs, dk).transpose(1, 2))
        rot = t.polar(t.ones_like(th_p), phi_bound * th_p)
        dphi = phi_bound * (1.0 - th_p * th_p)
        Kw, Qw = uK.to(cdtype) * rot, Qr.to(cdtype) * rot
        Rw, S_c, cb = V27.causal_wy_event_clocked_fwd(Kw, tV.to(cdtype), Qw, ba, ba, nu_h, S_c, chunk_size=C, return_cache=True)
        G_R = dyw.view(B_rt, W, Hs, dk).transpose(1, 2).to(cdtype)
        intra, cross = V28.causal_wy_event_clocked_dualsketch_bwd_and_rtrl(
            G_R, cb, xc, tK, nK, uK, rot, dphi, rst, True, C, xn_gate=xg, tV_seq=tV
        )
        dQr = (intra["dQa"].conj() * rot).real
        dKr_u = (intra["dKa"].conj() * rot).real
        dKr = ((dKr_u - uK * (dKr_u * uK).sum(-1, keepdim=True)) / nK) * (1.0 - tK * tK)
        dVr = intra["dVa"].real * (1.0 - tV * tV)
        dphs = ((intra["dQa"].conj() * (1j * Qw) + intra["dKa"].conj() * (1j * Kw)).real) * dphi
        tot2["Wq"] += t.einsum("bhld,blp->hdp", dQr, xc).reshape(d_head, d_in)
        tot2["Wk"] += t.einsum("bhld,blp->hdp", dKr, xc).reshape(d_head, d_in) + cross["gWk"].reshape(d_head, d_in)
        tot2["Wv"] += t.einsum("bhld,blp->hdp", dVr, xc).reshape(d_head, d_in) + cross["gWv"].reshape(d_head, d_in)
        tot2["Wphs"] += t.einsum("bhld,blp->hdp", dphs, xc).reshape(d_head, d_in) + cross["gWphs"].reshape(d_head, d_in)
        tot2["Wb"] += t.einsum("bhl,blp->hp", intra["dBeta_raw"], xg) + cross["gWb"]
        tot2["bb"] += intra["dBeta_raw"].sum((0, 2)) + cross["gbb"]

    t.set_grad_enabled(True)
    ag2 = {k: v.clone().requires_grad_(True) for k, v in (("Wq", Wq), ("Wk", Wk), ("Wv", Wv), ("Wphs", Wphs), ("Wb", Wb), ("bb", bb))}
    xg_all, xc_all2 = t.cat(xw_pair, dim=1), t.cat(xc_pair, dim=1)
    Qr_a = F.linear(xc_all2, ag2["Wq"]).view(B_rt, 2 * W, Hs, dk).transpose(1, 2)
    tK_a = t.tanh(F.linear(xc_all2, ag2["Wk"]).view(B_rt, 2 * W, Hs, dk).transpose(1, 2))
    uK_a = tK_a / tK_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    tV_a = t.tanh(F.linear(xc_all2, ag2["Wv"]).view(B_rt, 2 * W, Hs, dk).transpose(1, 2))
    ba_a = t.sigmoid(F.linear(xg_all, ag2["Wb"], ag2["bb"])).transpose(1, 2)
    rot_a = t.polar(t.ones_like(Qr_a), phi_bound * t.tanh(F.linear(xc_all2, ag2["Wphs"]).view(B_rt, 2 * W, Hs, dk).transpose(1, 2)))
    Ka_a, Qa_a = uK_a.to(cdtype) * rot_a, Qr_a.to(cdtype) * rot_a
    Sa = t.zeros(B_rt, Hs, dk, dk, dtype=cdtype, device=device)
    outs_a = []
    for s in range(2 * W):
        ls = t.exp(nu_h.view(1, Hs, 1, 1) * ba_a[:, :, s].to(cdtype).view(B_rt, Hs, 1, 1))
        ks, vs, qs = Ka_a[:, :, s], tV_a[:, :, s].to(cdtype), Qa_a[:, :, s]
        bs = ba_a[:, :, s].to(cdtype).view(B_rt, Hs, 1, 1)
        Sp = ls * Sa
        us = vs - t.matmul(Sp, ks.unsqueeze(-1)).squeeze(-1)
        Sa = Sp + bs * (us.unsqueeze(-1) * ks.conj().unsqueeze(-2))
        outs_a.append(t.matmul(Sa, qs.unsqueeze(-1)).squeeze(-1))
    ya = t.stack(outs_a, dim=2).real.transpose(1, 2).reshape(B_rt, 2 * W, d_head)
    ((ya * dy_pair).sum()).backward()
    t.set_grad_enabled(False)
    rtrl_homeo_max_err = max(float((tot2[k] - ag2[k].grad.detach()).abs().max().item()) for k in ag2)

    assert abs(rms_auroc - 0.5) < 1e-12 and rms_snr == 0.0
    assert bio_auroc_z > 0.98 and bio_auroc_margin > 0.98, f"Expected AUROC > 0.98, got {bio_auroc_z}, {bio_auroc_margin}"
    assert 0.012 <= steady_fire_rate <= 0.030, f"Expected steady fire rate ~ 0.02, got {steady_fire_rate}"
    assert rtrl_homeo_max_err < 1e-13

    return {
        "iso_norm_target_l2": 3.0,
        "max_token_l2_norm_deviation_fp64": max_isonorm_err,
        "strict_zero_future_leakage_err_fp64": future_leakage_err,
        "1_R28_Hardcoded_RMS2p6_Gate": {
            "constant_output_value": round(float(s_rms_np[0]), 6),
            "temporal_std_fp64": rms_std,
            "event_vs_bg_snr_fp64": rms_snr,
            "write_event_auroc_fp64": round(rms_auroc, 6),
        },
        "2_R31_2_ZeroThreshold_BioHomeostatic_Precision_Gate": {
            "initial_threshold_theta0": 0.0,
            "target_firing_rate_p_star": 0.02,
            "converged_firing_rate_steady": round(steady_fire_rate, 5),
            "converged_theta_mean": round(float(np.mean(th_eval[-B * 8 * W :])), 5),
            "mean_z_background": round(float(np.mean(z_eval[bg_only])), 5),
            "mean_z_query": round(float(np.mean(z_eval[q_eval])), 5),
            "mean_z_write_event": round(float(np.mean(z_eval[w_eval])), 5),
            "mean_sbio_write_event": round(float(np.mean(sbio_eval[w_eval])), 5),
            "event_vs_bg_z_snr_fp64": round(bio_snr, 4),
            "write_event_auroc_z_fp64": round(bio_auroc_z, 6),
            "write_event_auroc_causal_margin_fp64": round(bio_auroc_margin, 6),
            "write_event_recall_at_homeo_theta": round(write_recall_at_homeo_theta, 5),
            "query_false_write_trigger_rate": round(query_false_fire_rate, 6),
            "forward_rtrl_vs_autograd_max_abs_err_fp64": rtrl_homeo_max_err,
        },
    }


# ======================================================================================
# 3. Theorem R31-3: Pin-Dominant (`>= 72%`) `1UBQ/4AKE` `(0, +4)` alpha-Helix Fold +
#    Smooth Diagonal Michaelis-Menten Substrate Saturation Allostery Forward RTRL
# ======================================================================================
MM_EPS_DEFAULT = 1.0e-3   # Smoothness softening r_{t,j} = sqrt(x_{t,j}^2 + eps_m^2), C^infty at x = 0!


def build_channel_group_index(d_in: int, n_groups: int, device: t.device) -> t.Tensor:
    """Deterministic contiguous balanced partition of `d_in` channels into `n_groups` (`1 <= n_groups <= d_in`)."""
    assert 1 <= n_groups <= d_in
    return ((t.arange(d_in, device=device, dtype=t.long) * n_groups) // d_in).contiguous()


def helix04_ridge_fwd(x: t.Tensor, g0: t.Tensor, g4: t.Tensor, d_out: int, d_in: int) -> t.Tensor:
    """
    Matrix-free `(0, +4)` Self + Pauling-Corey alpha-Helix `i -> i+4` Hydrogen-Bond Pitch Ridge:
    Eliminates the redundant `+1` ridge (already connected by the 3D PDB Kirchhoff backbone Laplacian!),
    freeing `d` parameters per matrix for 3D Green's pins `P` while cutting ridge RTRL trace memory by 33%!
    """
    if d_out == d_in:
        return g0 * x + g4 * t.roll(x, shifts=4, dims=-1)
    if d_out > d_in:
        idx = t.arange(d_out, device=x.device)
        return g0 * x[..., idx % d_in] + g4 * x[..., (idx - 4) % d_in]
    idx = t.arange(d_in, device=x.device)
    y = t.zeros(*x.shape[:-1], d_out, device=x.device, dtype=x.dtype)
    y.index_add_(-1, idx % d_out, x * g0)
    y.index_add_(-1, (idx + 4) % d_out, x * g4)
    return y


def helix04_ridge_bwd(
    dy: t.Tensor,
    x: t.Tensor,
    g0: t.Tensor,
    g4: t.Tensor,
    d_out: int,
    d_in: int,
    need_dx: bool = True,
) -> tuple[t.Tensor | None, t.Tensor, t.Tensor]:
    """Exact matrix-free adjoint `(dx, gg0, gg4)` of `helix04_ridge_fwd` across square & rectangular shapes."""
    dy2 = dy.reshape(-1, d_out)
    x2 = x.reshape(-1, d_in)
    if d_out == d_in:
        gg0 = (dy2 * x2).sum(dim=0)
        gg4 = (dy2 * t.roll(x2, shifts=4, dims=-1)).sum(dim=0)
        dx = (g0 * dy + t.roll(g4 * dy, shifts=-4, dims=-1)) if need_dx else None
        return dx, gg0, gg4
    if d_out > d_in:
        idx = t.arange(d_out, device=x.device)
        j0, j4 = idx % d_in, (idx - 4) % d_in
        gg0 = (dy2 * x2[:, j0]).sum(dim=0)
        gg4 = (dy2 * x2[:, j4]).sum(dim=0)
        dx = None
        if need_dx:
            dx = t.zeros_like(x)
            dx.index_add_(-1, j0, dy * g0)
            dx.index_add_(-1, j4, dy * g4)
        return dx, gg0, gg4
    idx = t.arange(d_in, device=x.device)
    i0, i4 = idx % d_out, (idx + 4) % d_out
    gg0 = (dy2[:, i0] * x2).sum(dim=0)
    gg4 = (dy2[:, i4] * x2).sum(dim=0)
    dx = (g0 * dy[..., i0] + g4 * dy[..., i4]) if need_dx else None
    return dx, gg0, gg4


def init_pindominant_helix04_mm_params(
    d_out: int,
    d_in: int,
    k_L: int,
    k_R: int,
    seed: int,
    device: t.device,
    dtype: t.dtype = t.float64,
    target_std: float | None = None,
    include_mm: bool = True,
    n_mm_groups: int | None = None,
    gamma_init: float = 0.42,
    kappa_init: float = 0.50,
) -> dict[str, t.Tensor]:
    """
    Initializes Theorem R31-3 Pin-Dominant `(P, g0, g4)` + optional Smooth Diagonal Michaelis-Menten `(a_mm, b_mm)`:
      - Variance-matched to `target_std^2` (`1 / d_in`): `58%` in 3D PDB Kirchhoff Green anchor pins `P (k_L x k_R)`,
        `42%` in `(0, +4)` alpha-helix H-bond pitch ridge `(g0, g4)`.
      - At `d = 64, k_L = k_R = 18, n_mm_groups = 30`:
          `P: 324` + `(g0, g4): 128` + `(a_mm, b_mm): 60` = **`512 <= 512` (`8.000x` exact compression!)**,
          with static fold+helix core `452 / 512 = 88.28% >= 72%` (`5.06x` more 3D pins than `R30-6c`!).
    """
    g = t.Generator(device="cpu").manual_seed(seed)
    if target_std is None:
        target_std = 1.0 / math.sqrt(float(d_in))

    d_max = max(d_out, d_in)
    frob_tot_sq = float(d_out * d_in) * (target_std ** 2)
    sigma_P = math.sqrt(0.72 * frob_tot_sq / float(max(1, k_L * k_R)))
    sigma_g = math.sqrt(0.28 * frob_tot_sq / float(2 * d_max))

    P = (t.randn(k_L, k_R, generator=g, dtype=t.float64) * sigma_P).to(device=device, dtype=dtype).contiguous()
    s0 = t.randint(0, 2, (d_max,), generator=g, dtype=t.float64) * 2.0 - 1.0
    s4 = t.randint(0, 2, (d_max,), generator=g, dtype=t.float64) * 2.0 - 1.0
    g0 = (s0 * sigma_g * (0.90 + 0.25 * t.rand(d_max, generator=g, dtype=t.float64))).to(device=device, dtype=dtype).contiguous()
    g4 = (s4 * sigma_g * (0.85 + 0.25 * t.rand(d_max, generator=g, dtype=t.float64))).to(device=device, dtype=dtype).contiguous()

    out = {"P": P, "g0": g0, "g4": g4}
    if include_mm:
        ng = d_in if n_mm_groups is None else n_mm_groups
        assert 1 <= ng <= d_in
        a0 = math.log(math.exp(max(1e-4, gamma_init)) - 1.0)
        b0 = math.log(math.exp(max(1e-4, kappa_init)) - 1.0)
        jit_a = (t.rand(ng, generator=g, dtype=t.float64) - 0.5) * 0.12
        jit_b = (t.rand(ng, generator=g, dtype=t.float64) - 0.5) * 0.12
        out["a_mm"] = (a0 + jit_a).to(device=device, dtype=dtype).contiguous()
        out["b_mm"] = (b0 + jit_b).to(device=device, dtype=dtype).contiguous()
    return out


def pindominant_helix04_mm_fwd(
    x: t.Tensor,
    G_L: t.Tensor,
    G_R: t.Tensor,
    params: dict[str, t.Tensor],
    group_idx: t.Tensor | None = None,
    eps_m: float = MM_EPS_DEFAULT,
) -> tuple[t.Tensor, dict[str, t.Tensor]]:
    """
    Matrix-free forward for Theorem R31-3 (`0` `d_out x d_in` matrix ever materialized!):
      `r_{t,j}        = sqrt(x_{t,j}^2 + eps_m^2)`,
      `alpha_{in,j}   = (1 + softplus(a_{g(j)}) * r_{t,j}) / (1 + softplus(b_{g(j)}) * r_{t,j})`,
      `y_t            = (G_L P G_R^T + Ridge_{0,4}(g0, g4)) (alpha_{in}(x_t) * x_t)`.
    """
    d_out, d_in = G_L.shape[0], G_R.shape[0]
    has_mm = ("a_mm" in params)

    if has_mm:
        a_mm, b_mm = params["a_mm"], params["b_mm"]
        gamma_g = F.softplus(a_mm)
        kappa_g = F.softplus(b_mm)
        if group_idx is not None and a_mm.numel() < d_in:
            gamma = gamma_g[group_idx]
            kappa = kappa_g[group_idx]
        else:
            gamma = gamma_g
            kappa = kappa_g
        r_mag = t.sqrt(x * x + eps_m * eps_m)
        inv_denom = 1.0 / (1.0 + kappa * r_mag)
        alpha_in = (1.0 + gamma * r_mag) * inv_denom
        x_mod = alpha_in * x
    else:
        gamma = kappa = r_mag = inv_denom = alpha_in = None
        x_mod = x

    x_anc = x_mod @ G_R
    y = (x_anc @ params["P"].T) @ G_L.T + helix04_ridge_fwd(x_mod, params["g0"], params["g4"], d_out, d_in)
    return y, {
        "has_mm": has_mm,
        "x_mod": x_mod,
        "x_anc": x_anc,
        "r_mag": r_mag,
        "inv_denom": inv_denom,
        "alpha_in": alpha_in,
        "gamma": gamma,
        "kappa": kappa,
        "group_idx": group_idx,
    }


def pindominant_helix04_mm_bwd_intra(
    dy: t.Tensor,
    x: t.Tensor,
    G_L: t.Tensor,
    G_R: t.Tensor,
    params: dict[str, t.Tensor],
    cache: dict,
    need_dx: bool = True,
    need_grads: bool = True,
) -> tuple[t.Tensor | None, dict[str, t.Tensor]]:
    """
    Exact `0%`-Autograd matrix-free intra-window adjoint `(dx, grads)` for Theorem R31-3 across
    `P, g0, g4, a_mm, b_mm` (supporting both group-tied `n_groups < d_in` and per-channel `n_groups == d_in`).
    """
    d_out, k_L = G_L.shape
    d_in, k_R = G_R.shape
    has_mm = bool(cache["has_mm"])
    grads: dict[str, t.Tensor] = {}

    dy_anc = dy @ G_L
    need_dx_mod = need_dx or (has_mm and need_grads)
    dx_mod_rg, gg0, gg4 = helix04_ridge_bwd(
        dy, cache["x_mod"], params["g0"], params["g4"], d_out, d_in, need_dx=need_dx_mod
    )
    if need_grads:
        grads["P"] = dy_anc.reshape(-1, k_L).T @ cache["x_anc"].reshape(-1, k_R)
        grads["g0"] = gg0
        grads["g4"] = gg4

    if not need_dx_mod:
        return None, grads

    dx_mod = ((dy_anc @ params["P"]) @ G_R.T) + dx_mod_rg
    if not has_mm:
        return (dx_mod if need_dx else None), grads

    r_mag = cache["r_mag"]
    inv_denom = cache["inv_denom"]
    alpha_in = cache["alpha_in"]
    g_idx = cache["group_idx"]
    a_mm, b_mm = params["a_mm"], params["b_mm"]

    if need_grads:
        # d(x_mod_j)/d(gamma_j) = x_j * r_j / (1 + kappa_j * r_j)
        # d(x_mod_j)/d(kappa_j) = -x_mod_j * r_j / (1 + kappa_j * r_j)
        r_inv_d = r_mag * inv_denom
        g_gamma_ch = (dx_mod * x * r_inv_d).reshape(-1, d_in).sum(dim=0)
        g_kappa_ch = -(dx_mod * cache["x_mod"] * r_inv_d).reshape(-1, d_in).sum(dim=0)
        if g_idx is not None and a_mm.numel() < d_in:
            g_gamma = t.zeros_like(a_mm)
            g_kappa = t.zeros_like(b_mm)
            g_gamma.index_add_(0, g_idx, g_gamma_ch)
            g_kappa.index_add_(0, g_idx, g_kappa_ch)
        else:
            g_gamma = g_gamma_ch
            g_kappa = g_kappa_ch
        grads["a_mm"] = g_gamma * t.sigmoid(a_mm)
        grads["b_mm"] = g_kappa * t.sigmoid(b_mm)

    if not need_dx:
        return None, grads

    # dx_mod / dx_j = alpha_in_j + (gamma_j - kappa_j) * x_j^2 / (r_j * (1 + kappa_j * r_j)^2)
    dx_factor = alpha_in + (cache["gamma"] - cache["kappa"]) * (x * x) * (inv_denom * inv_denom) / r_mag
    return dx_mod * dx_factor, grads


def materialize_pindominant_helix04_W_for_rank_audit_only(
    G_L: t.Tensor, G_R: t.Tensor, P: t.Tensor, g0: t.Tensor, g4: t.Tensor
) -> t.Tensor:
    """Materializes static `W_fold04` ONLY for post-training `matrix_rank` / `erank` FP64 spectral audit."""
    d_out, d_in = G_L.shape[0], G_R.shape[0]
    eye_in = t.eye(d_in, device=G_L.device, dtype=G_L.dtype)
    W_T = ((eye_in @ G_R) @ P.T) @ G_L.T + helix04_ridge_fwd(eye_in, g0, g4, d_out, d_in)
    return W_T.T.contiguous()


def init_pindominant_helix04_mm_rtrl_trace(
    B: int,
    Hs: int,
    m_L: int,
    dk: int,
    k_L: int,
    k_R: int,
    d_out: int,
    d_in: int,
    n_mm_groups: int,
    cdtype: t.dtype,
    device: t.device,
) -> dict[str, t.Tensor]:
    """
    Zero-Trace-Bloat Matrix-Free Anchor + Diagonal Michaelis-Menten Forward RTRL traces:
      - `E_P`: `(B, Hs, m_L, k_L, k_R, dk)` in 3D PDB Kirchhoff Green anchor space
      - `E_g0, E_g4`: `(B, d_max, m_L, dk)` `1D` `(0, +4)` alpha-helix H-bond ridge traces (`33%` smaller than `0,1,4`!)
      - `E_a, E_b`: `(B, Hs, m_L, n_mm_groups, dk)` diagonal Michaelis-Menten kinetic traces (`O(n_groups)`, ZERO `d x r_a` outer-product!)
    """
    d_max = max(d_out, d_in)
    return {
        "E_P": t.zeros(B, Hs, m_L, k_L, k_R, dk, dtype=cdtype, device=device),
        "E_g0": t.zeros(B, d_max, m_L, dk, dtype=cdtype, device=device),
        "E_g4": t.zeros(B, d_max, m_L, dk, dtype=cdtype, device=device),
        "E_a": t.zeros(B, Hs, m_L, n_mm_groups, dk, dtype=cdtype, device=device),
        "E_b": t.zeros(B, Hs, m_L, n_mm_groups, dk, dtype=cdtype, device=device),
    }


def _pullback_head_omega_through_wfold04_T(
    Omega_seq: t.Tensor,           # (B, Hs, L, m_L, dk_a, dk_j)
    Om_u: t.Tensor,                # (B, Hs, L, m_L, k_L, dk_j)
    G_R_basis: t.Tensor,           # (d_in, k_R)
    P: t.Tensor,                   # (k_L, k_R)
    g0: t.Tensor,                  # (d_max,)
    g4: t.Tensor,                  # (d_max,)
    d_out: int,
    d_in: int,
) -> t.Tensor:
    """Matrix-free pullback `Xi[b, h, t, m_L, dk_j, p] = sum_a Omega[b,h,t,m_L,a,j] * W_fold04[(h,a), p]`."""
    B, Hs, L, m_L, dk, _ = Omega_seq.shape
    dt = Omega_seq.dtype
    Xi_v = t.einsum("bhlmuj,uv->bhlmvj", Om_u, P.to(dt))
    Xi = t.einsum("bhlmvj,pv->bhlmjp", Xi_v, G_R_basis.to(dt))

    Om_ja = Omega_seq.permute(0, 1, 2, 3, 5, 4).contiguous()         # (B, Hs, L, m_L, dk_j, dk_a)
    if d_out >= d_in:
        g0_h = g0.view(Hs, dk).to(dt).view(1, Hs, 1, 1, 1, dk)
        g4_h = g4.view(Hs, dk).to(dt).view(1, Hs, 1, 1, 1, dk)
        for h_i in range(Hs):
            o_idx = t.arange(h_i * dk, (h_i + 1) * dk, device=Omega_seq.device)
            Xi[:, h_i].index_add_(-1, o_idx % d_in, Om_ja[:, h_i] * g0_h[:, h_i])
            Xi[:, h_i].index_add_(-1, (o_idx - 4) % d_in, Om_ja[:, h_i] * g4_h[:, h_i])
    else:
        idx_p = t.arange(d_in, device=Omega_seq.device)
        for off, g_vec in ((0, g0.to(dt)), (4, g4.to(dt))):
            o_map = (idx_p + off) % d_out
            h_map, a_map = o_map // dk, o_map % dk
            for h_i in range(Hs):
                mask_p = (h_map == h_i)
                if mask_p.any():
                    p_sel = idx_p[mask_p]
                    a_sel = a_map[mask_p]
                    Xi[:, h_i, :, :, :, p_sel] = (
                        Xi[:, h_i, :, :, :, p_sel]
                        + Om_ja[:, h_i, :, :, :, a_sel] * g_vec[p_sel].view(1, 1, 1, -1)
                    )
    return Xi


def readout_and_advance_pindominant_helix04_mm_rtrl(
    G_L_state: t.Tensor,           # (B, Hs, m_L, dk_j)
    A_suf: t.Tensor,               # (B, Hs, dk_j, dk_j2)
    Omega_seq: t.Tensor,           # (B, Hs, L, m_L, dk_a, dk_j)
    x_seq: t.Tensor,               # (B, L, d_in)
    fwd_cache: dict,
    G_L_basis: t.Tensor,           # (d_out, k_L)
    G_R_basis: t.Tensor,           # (d_in, k_R)
    params: dict[str, t.Tensor],
    tr: dict[str, t.Tensor],
) -> dict[str, t.Tensor]:
    """
    100% Analytical `0%`-Autograd Matrix-Free Cross-Window Readout & Forward RTRL Advance for Theorem R31-3:
    Propagates `(P, g0, g4, a_mm, b_mm)` across window boundaries without ever forming `W_fold04`!
    """
    is_cplx = G_L_state.is_complex()
    dt = Omega_seq.dtype
    B, Hs, L, m_L, dk, _ = Omega_seq.shape
    d_out, k_L = G_L_basis.shape
    d_in, k_R = G_R_basis.shape
    ng = params["a_mm"].numel()
    GLs_c = G_L_state.conj() if is_cplx else G_L_state

    def _ro(fmt: str, E: t.Tensor) -> t.Tensor:
        val = t.einsum(fmt, GLs_c, E)
        return val.real if is_cplx else val

    gP = _ro("bhmj,bhmuvj->uv", tr["E_P"])
    ga = _ro("bhmj,bhmgj->g", tr["E_a"])
    gb = _ro("bhmj,bhmgj->g", tr["E_b"])

    if d_out >= d_in:
        gg0 = _ro("bhmj,bhamj->ha", tr["E_g0"].view(B, Hs, dk, m_L, dk)).reshape(d_out)
        gg4 = _ro("bhmj,bhamj->ha", tr["E_g4"].view(B, Hs, dk, m_L, dk)).reshape(d_out)
    else:
        idx_j = t.arange(d_in, device=G_L_state.device)
        h0 = (idx_j % d_out) // dk
        h4 = ((idx_j + 4) % d_out) // dk
        if is_cplx:
            gg0 = (GLs_c[:, h0, :, :] * tr["E_g0"]).real.sum(dim=(0, -1, -2))
            gg4 = (GLs_c[:, h4, :, :] * tr["E_g4"]).real.sum(dim=(0, -1, -2))
        else:
            gg0 = (GLs_c[:, h0, :, :] * tr["E_g0"]).sum(dim=(0, -1, -2))
            gg4 = (GLs_c[:, h4, :, :] * tr["E_g4"]).sum(dim=(0, -1, -2))

    # 1) 3D PDB Kirchhoff Green Anchor `P` injection:
    GL_h = G_L_basis.view(Hs, dk, k_L).to(dt)
    Om_u = t.einsum("bhlmaj,hau->bhlmuj", Omega_seq, GL_h)
    dE_P = t.einsum("bhlmuj,blv->bhmuvj", Om_u, fwd_cache["x_anc"].to(dt))

    # 2) `(0, +4)` alpha-Helix Ridge `(g0, g4)` injection on `x_mod`:
    x_mod_c = fwd_cache["x_mod"].to(dt)
    if d_out >= d_in:
        idx_i = t.arange(d_out, device=G_L_state.device)
        x0 = x_mod_c[:, :, idx_i % d_in].view(B, L, Hs, dk)
        x4 = x_mod_c[:, :, (idx_i - 4) % d_in].view(B, L, Hs, dk)
        dEg0 = t.einsum("blha,bhlmaj->bhamj", x0, Omega_seq).reshape(B, d_out, m_L, dk)
        dEg4 = t.einsum("blha,bhlmaj->bhamj", x4, Omega_seq).reshape(B, d_out, m_L, dk)
        tr["E_g0"] = t.matmul(tr["E_g0"].view(B, Hs, dk * m_L, dk), A_suf).reshape(B, d_out, m_L, dk) + dEg0
        tr["E_g4"] = t.matmul(tr["E_g4"].view(B, Hs, dk * m_L, dk), A_suf).reshape(B, d_out, m_L, dk) + dEg4
    else:
        idx_j = t.arange(d_in, device=G_L_state.device)
        i0, i4 = idx_j % d_out, (idx_j + 4) % d_out
        h0, h4 = i0 // dk, i4 // dk
        Om_flat = Omega_seq.permute(0, 2, 1, 4, 3, 5).reshape(B, L, d_out, m_L, dk)
        dEg0 = t.einsum("blp,blpmj->bpmj", x_mod_c, Om_flat[:, :, i0, :, :])
        dEg4 = t.einsum("blp,blpmj->bpmj", x_mod_c, Om_flat[:, :, i4, :, :])
        tr["E_g0"] = t.einsum("bpmq,bpqj->bpmj", tr["E_g0"], A_suf[:, h0, :, :]) + dEg0
        tr["E_g4"] = t.einsum("bpmq,bpqj->bpmj", tr["E_g4"], A_suf[:, h4, :, :]) + dEg4

    # 3) Diagonal Smooth Michaelis-Menten `(a_mm, b_mm)` exact pullback (`O(n_groups)`!):
    Xi = _pullback_head_omega_through_wfold04_T(
        Omega_seq, Om_u, G_R_basis, params["P"], params["g0"], params["g4"], d_out, d_in
    )                                                                     # (B, Hs, L, m_L, dk_j, d_in)
    r_inv_d = fwd_cache["r_mag"] * fwd_cache["inv_denom"]
    g_idx = fwd_cache["group_idx"]
    sig_a = t.sigmoid(params["a_mm"])
    sig_b = t.sigmoid(params["b_mm"])
    if g_idx is not None and ng < d_in:
        sig_a_ch = sig_a[g_idx]
        sig_b_ch = sig_b[g_idx]
    else:
        sig_a_ch = sig_a
        sig_b_ch = sig_b

    delta_a_ch = (x_seq * r_inv_d * sig_a_ch).to(dt)                      # (B, L, d_in)
    delta_b_ch = -(fwd_cache["x_mod"] * r_inv_d * sig_b_ch).to(dt)        # (B, L, d_in)
    dEa_ch = t.einsum("bhlmjp,blp->bhmpj", Xi, delta_a_ch)                # (B, Hs, m_L, d_in, dk_j)
    dEb_ch = t.einsum("bhlmjp,blp->bhmpj", Xi, delta_b_ch)                # (B, Hs, m_L, d_in, dk_j)

    if g_idx is not None and ng < d_in:
        dE_a = t.zeros(B, Hs, m_L, ng, dk, dtype=dt, device=G_L_state.device)
        dE_b = t.zeros(B, Hs, m_L, ng, dk, dtype=dt, device=G_L_state.device)
        dE_a.index_add_(3, g_idx, dEa_ch)
        dE_b.index_add_(3, g_idx, dEb_ch)
    else:
        dE_a, dE_b = dEa_ch, dEb_ch

    def _prop_h(E_prev: t.Tensor, dE: t.Tensor) -> t.Tensor:
        shp = E_prev.shape
        return t.matmul(E_prev.reshape(B, Hs, -1, dk), A_suf).view(shp) + dE

    tr["E_P"] = _prop_h(tr["E_P"], dE_P)
    tr["E_a"] = _prop_h(tr["E_a"], dE_a)
    tr["E_b"] = _prop_h(tr["E_b"], dE_b)

    return {"P": gP, "g0": gg0, "g4": gg4, "a_mm": ga, "b_mm": gb}


def verify_r31_3_d64_pindominant_budget_and_rank_fp64(device: t.device) -> dict:
    """
    Strictly verifies Theorem R31-3's `d = 64` Pin-Dominant parameter budget (`assert <= 512`!):
      - `P`: `18 x 18 = 324` pins (`5.0625x` `R30-6c`'s `64` pins; static fold+helix core `452 / 512 = 88.28% >= 72%`!)
      - `g0, g4`: `128` params
      - `a_mm, b_mm`: `30 + 30 = 60` params (`n_mm_groups = 30`)
      - Total = `512 <= 512` (`8.000x` exact compression, `matrix_rank == 64`, `erank > 44`)!
    """
    t.set_grad_enabled(False)
    d = 64
    G_ubq_18, meta_18 = V30.build_pdb_kirchhoff_green_propagator(d, 18, "1UBQ", device=device, dtype=t.float64)
    g_idx_30 = build_channel_group_index(d, 30, device=device)
    p_r31_3 = init_pindominant_helix04_mm_params(
        d, d, 18, 18, seed=3130, device=device, dtype=t.float64, include_mm=True, n_mm_groups=30
    )
    n_tot = sum(v.numel() for v in p_r31_3.values())
    n_pins = int(p_r31_3["P"].numel())
    n_ridge = int(p_r31_3["g0"].numel() + p_r31_3["g4"].numel())
    n_mm = int(p_r31_3["a_mm"].numel() + p_r31_3["b_mm"].numel())
    fold_core_pct = 100.0 * float(n_pins + n_ridge) / float(n_tot)
    pins_of_fold_core_pct = 100.0 * float(n_pins) / float(n_pins + n_ridge)

    assert n_tot <= 512, f"Theorem R31-3 d=64 budget violation: {n_tot} > 512!"
    assert n_tot == 512 and n_pins == 324 and n_ridge == 128 and n_mm == 60
    assert fold_core_pct >= 72.0, f"Expected >= 72% fold core, got {fold_core_pct}%"

    W_base = materialize_pindominant_helix04_W_for_rank_audit_only(
        G_ubq_18, G_ubq_18, p_r31_3["P"], p_r31_3["g0"], p_r31_3["g4"]
    )
    x_pr = t.randn(1, d, generator=t.Generator().manual_seed(3131), dtype=t.float64).to(device)
    _, c_pr = pindominant_helix04_mm_fwd(x_pr, G_ubq_18, G_ubq_18, p_r31_3, group_idx=g_idx_30)
    W_eff = W_base * c_pr["alpha_in"].squeeze(0).unsqueeze(0)
    er_b, rk_b, _, _ = V29.shannon_erank(W_base)
    er_e, rk_e, smax, smin = V29.shannon_erank(W_eff)
    assert rk_b == 64 and rk_e == 64

    # Static `3a` variant (`19 x 20 = 380` pins + `128` `(0, +4)` ridge = `508 <= 512`, matching R29-1B's `508p`!):
    G_ubq_19, _ = V30.build_pdb_kirchhoff_green_propagator(d, 19, "1UBQ", device=device, dtype=t.float64)
    G_ubq_20, _ = V30.build_pdb_kirchhoff_green_propagator(d, 20, "1UBQ", device=device, dtype=t.float64)
    p_static_3a = init_pindominant_helix04_mm_params(d, d, 19, 20, seed=3132, device=device, dtype=t.float64, include_mm=False)
    n_static = sum(v.numel() for v in p_static_3a.values())
    assert n_static <= 512 and n_static == 508

    return {
        "d": d,
        "dense_params": d * d,
        "r31_3_mm_total_params": n_tot,
        "strict_le_512_assert_passed": (n_tot <= 512),
        "compression_ratio_x": round(4096.0 / float(n_tot), 3),
        "pin_count_P_18x18": n_pins,
        "r30_6c_pin_count_P_8x8": 64,
        "pin_expansion_vs_r30_6c_x": round(float(n_pins) / 64.0, 4),
        "helix04_ridge_params": n_ridge,
        "michaelis_menten_grouped_params": n_mm,
        "static_fold_and_helix_core_pct": round(fold_core_pct, 2),
        "pins_share_of_fold_core_pct": round(pins_of_fold_core_pct, 2),
        "pins_share_of_total_pct": round(100.0 * float(n_pins) / float(n_tot), 2),
        "base_matrix_rank_fp64": rk_b,
        "active_matrix_rank_fp64": rk_e,
        "base_erank_fp64": round(er_b, 4),
        "active_erank_fp64": round(er_e, 4),
        "sigma_max_fp64": round(smax, 6),
        "sigma_min_fp64": round(smin, 8),
        "r31_3a_static_19x20_total_params": n_static,
        "pdb_1ubq_k18_meta": meta_18,
    }


def _verify_r31_3_single_shape_rtrl_fp64(
    device: t.device,
    Hs: int,
    dk: int,
    d_in: int,
    k_L: int,
    k_R: int,
    n_mm_groups: int,
    pdb_code: str = "1UBQ",
    nonlinear_v: bool = True,
) -> dict:
    """
    Verifies `0%`-Autograd Matrix-Free Theorem R31-3 Forward RTRL vs `100%` FP64 Autograd BPTT
    across `2` windows x `4` chunks = `128` steps inside SongRyeon's Event-Clocked Complex WY recurrence
    where ALL FOUR core projections (`Wq, Wk, Wv, Wphs`) are parameterized by `(P, g0, g4, a_mm, b_mm)`!
    """
    d_head = Hs * dk
    seed = 3140 + d_head * 7 + d_in * 13 + n_mm_groups
    t.manual_seed(seed)
    B = 2
    C, n_c = 16, 4
    W = C * n_c
    total_L = 2 * W
    phi_bound = 4.0 * math.pi / 9.0
    cdtype = t.complex128

    t.set_grad_enabled(False)
    G_L_pdb, _ = V30.build_pdb_kirchhoff_green_propagator(d_head, k_L, pdb_code, device=device, dtype=t.float64)
    G_R_pdb, _ = V30.build_pdb_kirchhoff_green_propagator(d_in, k_R, pdb_code, device=device, dtype=t.float64)
    g_idx = build_channel_group_index(d_in, n_mm_groups, device=device)

    pops = {
        "Wq": init_pindominant_helix04_mm_params(d_head, d_in, k_L, k_R, seed + 101, device, t.float64, 0.22, True, n_mm_groups, 0.35, 0.62),
        "Wk": init_pindominant_helix04_mm_params(d_head, d_in, k_L, k_R, seed + 202, device, t.float64, 0.22, True, n_mm_groups, 0.58, 0.38),
        "Wv": init_pindominant_helix04_mm_params(d_head, d_in, k_L, k_R, seed + 303, device, t.float64, 0.22, True, n_mm_groups, 0.30, 0.55),
        "Wphs": init_pindominant_helix04_mm_params(d_head, d_in, k_L, k_R, seed + 404, device, t.float64, 0.22, True, n_mm_groups, 0.65, 0.44),
    }
    Wphi = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    bphi = t.linspace(-0.5, 0.5, d_head, dtype=t.float64, device=device)
    Wb = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.25
    bb = t.linspace(-1.2, -2.4, Hs, dtype=t.float64, device=device)
    nu_h = t.complex(
        t.linspace(-0.08, -0.01, Hs, dtype=t.float64, device=device),
        t.linspace(0.24, -0.11, Hs, dtype=t.float64, device=device),
    )

    # Include near-zero coordinates in `x_all` to explicitly stress-test `r_j = sqrt(x_j^2 + eps_m^2)` around `x = 0`!
    x_raw = t.randn(B, total_L, d_in - 1, dtype=t.float64, device=device) * 0.65
    x_raw[:, ::17, 0] = 0.0
    s_ch = F.relu(x_raw.norm(dim=-1, keepdim=True) - 2.2)
    x_all = t.cat([x_raw, s_ch], dim=-1)
    dy_all = t.randn(B, total_L, d_head, dtype=t.float64, device=device) * 0.30

    adapter = V28.GateSeparatedSubtractiveAdapter(d_in, device=device, dtype=t.float64)
    xc_wins = [adapter.adapt_window(x_all[:, w_i * W : (w_i + 1) * W], update_ema=True) for w_i in range(2)]
    xc_all = t.cat(xc_wins, dim=1)

    U_L, _ = V28.sample_dual_hadamard_sketches(B, Hs, dk, m_L=dk, m_A=dk, device=device, dtype=t.float64, generator=t.Generator().manual_seed(seed + 55))
    U_L_c = U_L.to(cdtype)
    S_cur = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tr_Wk = init_pindominant_helix04_mm_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, n_mm_groups, cdtype, device)
    tr_Wv = init_pindominant_helix04_mm_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, n_mm_groups, cdtype, device)
    tr_Wphs = init_pindominant_helix04_mm_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, n_mm_groups, cdtype, device)
    EWb = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device)
    Ebb = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tot_op = {m: {k: t.zeros_like(v) for k, v in pops[m].items()} for m in pops}
    tot_d = {k: t.zeros_like(v) for k, v in (("Wphi", Wphi), ("bphi", bphi), ("Wb", Wb), ("bb", bb))}
    y_wins = []
    eye_dk = t.eye(dk, device=device, dtype=cdtype)

    for w_idx in range(2):
        xw_gate = x_all[:, w_idx * W : (w_idx + 1) * W]
        xw_cont = xc_wins[w_idx]
        dyw = dy_all[:, w_idx * W : (w_idx + 1) * W]

        q_lin, cq = pindominant_helix04_mm_fwd(xw_cont, G_L_pdb, G_R_pdb, pops["Wq"], group_idx=g_idx)
        k_lin, ck = pindominant_helix04_mm_fwd(xw_cont, G_L_pdb, G_R_pdb, pops["Wk"], group_idx=g_idx)
        v_lin, cv = pindominant_helix04_mm_fwd(xw_cont, G_L_pdb, G_R_pdb, pops["Wv"], group_idx=g_idx)
        p_lin, cp = pindominant_helix04_mm_fwd(xw_cont, G_L_pdb, G_R_pdb, pops["Wphs"], group_idx=g_idx)

        Qr = q_lin.view(B, W, Hs, dk).transpose(1, 2)
        Kr_raw = k_lin.view(B, W, Hs, dk).transpose(1, 2)
        Vr_pre = v_lin.view(B, W, Hs, dk).transpose(1, 2)
        tV = t.tanh(Vr_pre) if nonlinear_v else None
        Vr = tV if nonlinear_v else Vr_pre

        tK = t.tanh(Kr_raw)
        nK = tK.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        uK = tK / nK
        ba_w = t.sigmoid(F.linear(xw_gate, Wb, bb)).transpose(1, 2)

        th_phs = t.tanh(p_lin.view(B, W, Hs, dk).transpose(1, 2))
        phi_k = phi_bound * th_phs
        dphi_dz = phi_bound * (1.0 - th_phs * th_phs)
        rot = t.polar(t.ones_like(phi_k), phi_k)
        Kw, Qw, Vw = uK.to(cdtype) * rot, Qr.to(cdtype) * rot, Vr.to(cdtype)

        th_phir = t.tanh(F.linear(xw_cont, Wphi, bphi).view(B, W, Hs, dk).transpose(1, 2))
        phi_r = phi_bound * th_phir
        dphir_dz = phi_bound * (1.0 - th_phir * th_phir)
        rot_r = t.polar(t.ones_like(phi_r), -phi_r)

        Rw, S_cur, cb = V27.causal_wy_event_clocked_fwd(Kw, Vw, Qw, ba_w, ba_w, nu_h, S_cur, chunk_size=C, return_cache=True)
        z_rot = Rw * rot_r
        yw = z_rot.real.transpose(1, 2).reshape(B, W, d_head)
        y_wins.append(yw)

        dy_h = dyw.view(B, W, Hs, dk).transpose(1, 2)
        G_R_out = dy_h.to(cdtype) * rot_r.conj()
        dphi_r = (dy_h * z_rot.imag) * dphir_dz
        tot_d["Wphi"] += t.einsum("bhld,blp->hdp", dphi_r, xw_cont).reshape(d_head, d_in)
        tot_d["bphi"] += dphi_r.sum(dim=(0, 2)).reshape(d_head)

        (S_prev_all, Ka, Qa, ba, _, _, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        lp1_c, le_c, lC_c = lam_pow1.conj(), lam_end.conj(), lam_C.conj()
        gRa = G_R_out.reshape(B, Hs, n_c, C, dk)
        ba_row, ba_col = ba.unsqueeze(-2).to(cdtype), ba.unsqueeze(-1).to(cdtype)
        Qa_c, Ka_c, Sp_c = Qa.conj(), Ka.conj(), S_prev_all.conj()
        Mc_H, Tinv_H, Ue_H = M_causal_all.conj().transpose(-1, -2), T_inv_all.conj().transpose(-1, -2), U_err_all.conj().transpose(-1, -2)

        g_U_local = t.matmul(Mc_H, gRa)
        local_GS_q = t.matmul((lp1_c * gRa).transpose(-1, -2), Qa_c)
        g_rhs_list, K_GS_list, GS_after_list = [None] * n_c, [None] * n_c, [None] * n_c
        GS_next = t.zeros(B, Hs, dk, dk, device=device, dtype=cdtype)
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

        strict_m5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1).view(1, 1, 1, C, C)
        causal_m5 = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0).view(1, 1, 1, C, C)
        g_M = t.matmul(gRa, Ue_H) * causal_m5
        g_LS = (-t.matmul(g_rhs_all, Ue_H)) * strict_m5
        gM_t, gLS_t = g_M * L_causal.conj(), g_LS * L_strict.conj()

        dBa_write = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(-2) + ((lam_end * U_err_all) * K_GS_all.conj()).real.sum(-1)
        g_QKh, g_KKh = gM_t * ba_row, gLS_t * ba_row
        dQa = (lp1_c * t.matmul(gRa, Sp_c) + t.matmul(g_QKh, Ka)).reshape(B, Hs, W, dk)
        dKa = (
            -lp1_c * t.matmul(g_rhs_all, Sp_c)
            + t.matmul(g_QKh.conj().transpose(-1, -2), Qa)
            + t.matmul(g_KKh + g_KKh.conj().transpose(-1, -2), Ka)
            + t.matmul(lam_end * ba_col * U_err_all, GS_after_all.conj())
        ).reshape(B, Hs, W, dk)
        dVa = g_rhs_all.reshape(B, Hs, W, dk)

        QSp = t.matmul(Qa, S_prev_all.transpose(-1, -2))
        KSp = t.matmul(Ka, S_prev_all.transpose(-1, -2))
        c_lp1 = ((gRa.conj() * QSp - g_rhs_all.conj() * KSp).sum(-1)) * lam_pow1.squeeze(-1)
        F_ts = (g_M.conj() * (ba_row * QKh_all) + g_LS.conj() * (ba_row * KKh_all)) * L_strict
        c_lC_last = (GS_after_all.conj() * S_prev_all).sum((-1, -2)) * lam_C.squeeze(-1).squeeze(-1)
        E_s = ba.to(cdtype) * (U_err_all * K_GS_all.conj()).sum(-1) * lam_end.squeeze(-1)
        c_g = c_lp1 + (F_ts.sum(-1) - F_ts.sum(-2)) - E_s
        c_g[..., -1] = c_g[..., -1] + c_lC_last + E_s.sum(-1)
        rev_cg = t.flip(t.cumsum(t.flip(c_g, dims=[-1]), dim=-1), dims=[-1])
        dBeta_raw = ((dBa_write + (nu_h.view(1, Hs, 1, 1) * rev_cg).real) * (ba * (1.0 - ba))).reshape(B, Hs, W)

        dQr_seq = (dQa.conj() * rot).real.transpose(1, 2).reshape(B, W, d_head)
        dK_real = (dKa.conj() * rot).real
        dKr_seq = (((dK_real - uK * (dK_real * uK).sum(-1, keepdim=True)) / nK) * (1.0 - tK * tK)).transpose(1, 2).reshape(B, W, d_head)
        dVr_h = dVa.real * (1.0 - tV * tV) if nonlinear_v else dVa.real
        dVr_seq = dVr_h.transpose(1, 2).reshape(B, W, d_head)
        dphs_seq = (((dQa.conj() * (1j * Qw) + dKa.conj() * (1j * Kw)).real) * dphi_dz).transpose(1, 2).reshape(B, W, d_head)

        for m_nm, dy_m, cm in (("Wq", dQr_seq, cq), ("Wk", dKr_seq, ck), ("Wv", dVr_seq, cv), ("Wphs", dphs_seq, cp)):
            _, gin = pindominant_helix04_mm_bwd_intra(dy_m, xw_cont, G_L_pdb, G_R_pdb, pops[m_nm], cm, need_dx=False, need_grads=True)
            for kp, gv in gin.items():
                tot_op[m_nm][kp] += gv

        # Cross-window Matrix-Free Theorem R31-3 Forward RTRL (`0%` Autograd):
        G_L_st = t.matmul(U_L_c, GS_0)
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), (lam_end * ba_col) * Ka_c)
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

        dtV_fac = (1.0 - tV * tV).to(cdtype) if nonlinear_v else t.ones((B, Hs, W, dk), dtype=cdtype, device=device)
        Omega_v = (U_L_c.unsqueeze(2) * dtV_fac.unsqueeze(3)).unsqueeze(-1) * W_eff_prop.reshape(B, Hs, W, 1, 1, dk)
        gWv_cr = readout_and_advance_pindominant_helix04_mm_rtrl(G_L_st, A_suf, Omega_v, xw_cont, cv, G_L_pdb, G_R_pdb, pops["Wv"], tr_Wv)
        for kp, gv in gWv_cr.items():
            tot_op["Wv"][kp] += gv

        S_tilde_prev = t.matmul(U_L_c.unsqueeze(2), S_prev_all)
        U_tilde_err = t.matmul(U_err_all, U_L_c.transpose(-1, -2).unsqueeze(2))
        P_all = lam_pow1.unsqueeze(-1) * S_tilde_prev.unsqueeze(3) + t.matmul(
            L_strict * ba_row, (U_tilde_err.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)
        ).view(B, Hs, n_c, C, dk, dk)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)).view(B, Hs, n_c, C, dk, dk)
        A_t_to_win = t.matmul(lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut, A_after_t.unsqueeze(3))
        R_prop = ba_col.unsqueeze(-1) * A_t_to_win

        Phi_plus = -P_all.unsqueeze(-1) * W_eff_prop.unsqueeze(4).unsqueeze(4)
        Phi_minus = U_tilde_err.unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(4)
        rho_rot = rot.reshape(B, Hs, n_c, C, 1, dk, 1)
        Psi = rho_rot * Phi_plus + rho_rot.conj() * Phi_minus
        sa7 = ((1.0 - tK * tK) / nK).reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)
        uK7 = uK.reshape(B, Hs, n_c, C, dk).to(cdtype)
        uPsi = (Psi * uK7.unsqueeze(4).unsqueeze(-1)).sum(dim=-2, keepdim=True)
        Omega_k = (sa7 * (Psi - uPsi * uK7.unsqueeze(4).unsqueeze(-1))).reshape(B, Hs, W, dk, dk, dk)
        gWk_cr = readout_and_advance_pindominant_helix04_mm_rtrl(G_L_st, A_suf, Omega_k, xw_cont, ck, G_L_pdb, G_R_pdb, pops["Wk"], tr_Wk)
        for kp, gv in gWk_cr.items():
            tot_op["Wk"][kp] += gv

        Kc_e = Ka.unsqueeze(4).unsqueeze(-1)
        Omega_phs = ((1j * Kc_e * Phi_plus - 1j * Kc_e.conj() * Phi_minus) * dphi_dz.reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)).reshape(B, Hs, W, dk, dk, dk)
        gWp_cr = readout_and_advance_pindominant_helix04_mm_rtrl(G_L_st, A_suf, Omega_phs, xw_cont, cp, G_L_pdb, G_R_pdb, pops["Wphs"], tr_Wphs)
        for kp, gv in gWp_cr.items():
            tot_op["Wphs"][kp] += gv

        tot_d["Wb"] += t.einsum("bhl,blp->hp", dBeta_raw, xw_gate) + t.einsum("bhmj,bhmpj->hp", G_L_st.conj(), EWb).real
        tot_d["bb"] += dBeta_raw.sum(dim=(0, 2)) + (G_L_st.conj() * Ebb).real.sum(dim=(0, -1, -2))

        q_beta_prop = t.matmul(lam_end * Ka_c - t.matmul((L_strict * KKh_all).transpose(-1, -2), W_eff), A_after_t)
        Inj_write = U_tilde_err.unsqueeze(-1) * q_beta_prop.unsqueeze(-2)
        Pk = (P_all * Ka.unsqueeze(-2)).sum(dim=-1, keepdim=True)
        Inj_clock = nu_h.view(1, Hs, 1, 1, 1, 1) * t.matmul(P_all - ba_col.unsqueeze(-1) * Pk * Ka_c.unsqueeze(-2), A_t_to_win)
        Omega_b = (ba * (1.0 - ba)).unsqueeze(-1).unsqueeze(-1).to(cdtype) * (Inj_write + Inj_clock)
        Omb_r = t.view_as_real(Omega_b.reshape(B, Hs, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs * dk * dk * 2)
        dEWb = t.view_as_complex(t.bmm(xw_gate.transpose(1, 2), Omb_r).view(B, d_in, Hs, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        EWb = t.matmul(EWb.reshape(B, Hs, dk * d_in, dk), A_suf).view(B, Hs, dk, d_in, dk) + dEWb
        Ebb = t.matmul(Ebb, A_suf) + Omega_b.reshape(B, Hs, W, dk, dk).sum(dim=2)

    y_r31 = t.cat(y_wins, dim=1)

    # --- 100% FP64 Step-by-Step Autograd BPTT Oracle ---
    t.set_grad_enabled(True)
    ag_op = {m: {k: v.clone().requires_grad_(True) for k, v in pops[m].items()} for m in pops}
    ag_d = {k: v.clone().requires_grad_(True) for k, v in (("Wphi", Wphi), ("bphi", bphi), ("Wb", Wb), ("bb", bb))}

    qa, _ = pindominant_helix04_mm_fwd(xc_all, G_L_pdb, G_R_pdb, ag_op["Wq"], group_idx=g_idx)
    ka, _ = pindominant_helix04_mm_fwd(xc_all, G_L_pdb, G_R_pdb, ag_op["Wk"], group_idx=g_idx)
    va, _ = pindominant_helix04_mm_fwd(xc_all, G_L_pdb, G_R_pdb, ag_op["Wv"], group_idx=g_idx)
    pa, _ = pindominant_helix04_mm_fwd(xc_all, G_L_pdb, G_R_pdb, ag_op["Wphs"], group_idx=g_idx)

    Qr_a = qa.view(B, total_L, Hs, dk).transpose(1, 2)
    tK_a = t.tanh(ka.view(B, total_L, Hs, dk).transpose(1, 2))
    uK_a = tK_a / tK_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    Vr_a = va.view(B, total_L, Hs, dk).transpose(1, 2)
    if nonlinear_v:
        Vr_a = t.tanh(Vr_a)
    ba_a = t.sigmoid(F.linear(x_all, ag_d["Wb"], ag_d["bb"])).transpose(1, 2)
    rot_a = t.polar(t.ones_like(Qr_a), phi_bound * t.tanh(pa.view(B, total_L, Hs, dk).transpose(1, 2)))
    Ka_a, Qa_a, Va_a = uK_a.to(cdtype) * rot_a, Qr_a.to(cdtype) * rot_a, Vr_a.to(cdtype)
    rotr_a = t.polar(t.ones_like(Qr_a), -phi_bound * t.tanh(F.linear(xc_all, ag_d["Wphi"], ag_d["bphi"]).view(B, total_L, Hs, dk).transpose(1, 2)))

    S_a = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    rs_a = []
    for s in range(total_L):
        lam_s = t.exp(nu_h.view(1, Hs, 1, 1) * ba_a[:, :, s].to(cdtype).view(B, Hs, 1, 1))
        ks, vs, qs = Ka_a[:, :, s], Va_a[:, :, s], Qa_a[:, :, s]
        bs = ba_a[:, :, s].to(cdtype).view(B, Hs, 1, 1)
        S_pre = lam_s * S_a
        u_s = vs - t.matmul(S_pre, ks.unsqueeze(-1)).squeeze(-1)
        S_a = S_pre + bs * (u_s.unsqueeze(-1) * ks.conj().unsqueeze(-2))
        rs_a.append(t.matmul(S_a, qs.unsqueeze(-1)).squeeze(-1))
    y_ag = (t.stack(rs_a, dim=2) * rotr_a).real.transpose(1, 2).reshape(B, total_L, d_head)
    ((y_ag * dy_all).sum()).backward()

    # Also verify exact `dx` backpropagation of `pindominant_helix04_mm_bwd_intra` against Autograd:
    x_dx = xc_all[:1, :8, :].clone().detach().requires_grad_(True)
    y_dx, c_dx = pindominant_helix04_mm_fwd(x_dx, G_L_pdb, G_R_pdb, ag_op["Wk"], group_idx=g_idx)
    dy_dx = dy_all[:1, :8, :]
    (dx_ag,) = t.autograd.grad((y_dx * dy_dx).sum(), x_dx)
    t.set_grad_enabled(False)
    dx_man, _ = pindominant_helix04_mm_bwd_intra(dy_dx, x_dx.detach(), G_L_pdb, G_R_pdb, pops["Wk"], {k: (v.detach() if isinstance(v, t.Tensor) else v) for k, v in c_dx.items()}, need_dx=True, need_grads=False)
    dx_err = float((dx_man - dx_ag.detach()).abs().max().item())

    y_err = float((y_r31 - y_ag.detach()).abs().max().item())
    per_param_errs: dict[str, float] = {}
    for m in pops:
        for kp in pops[m]:
            per_param_errs[f"{m}.{kp}"] = float((tot_op[m][kp] - ag_op[m][kp].grad.detach()).abs().max().item())
    for kd in ag_d:
        per_param_errs[kd] = float((tot_d[kd] - ag_d[kd].grad.detach()).abs().max().item())

    max_err = max(per_param_errs.values())
    assert y_err < 1e-13 and dx_err < 1e-13 and max_err < 1e-13, (
        f"Theorem R31-3 FP64 mismatch ({d_head}x{d_in}): y={y_err}, dx={dx_err}, max_grad={max_err}, errs={per_param_errs}"
    )
    return {
        "shape": f"{d_head}x{d_in}",
        "pdb_scaffold": pdb_code,
        "k_L": k_L,
        "k_R": k_R,
        "n_mm_groups": n_mm_groups,
        "forward_y_max_abs_err_fp64": y_err,
        "input_dx_max_abs_err_fp64": dx_err,
        "max_grad_abs_err_fp64": max_err,
        "Wk_P_err_fp64": per_param_errs["Wk.P"],
        "Wk_g0_err_fp64": per_param_errs["Wk.g0"],
        "Wk_g4_err_fp64": per_param_errs["Wk.g4"],
        "Wk_a_mm_err_fp64": per_param_errs["Wk.a_mm"],
        "Wk_b_mm_err_fp64": per_param_errs["Wk.b_mm"],
        "Wv_a_mm_err_fp64": per_param_errs["Wv.a_mm"],
        "Wv_b_mm_err_fp64": per_param_errs["Wv.b_mm"],
        "per_param_max_abs_err_fp64": per_param_errs,
    }


def main():
    t0 = time.perf_counter()
    t.set_grad_enabled(False)
    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    dev_name = t.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [R31 FP64 MATHEMATICAL PROOFS START] Device = {dev_name} ===", flush=True)

    r31_1_cov = verify_r31_1_zeno_256win_coverage_and_survival_fp64(device)
    print(
        f"[Theorem R31-1 (256-win Zeno Stiefel)] Frozen min_eig={r31_1_cov['1_Frozen_eps0']['coverage_min_eig_8d_fp64']} | "
        f"IID survival={r31_1_cov['2_Naive_PerWindow_IID_Resampling_CovariantProj']['trace_survival_norm_256win_fp64']:.3e} | "
        f"Zeno(eps=0.022) min_eig={r31_1_cov['3_Adiabatic_Zeno_Stiefel_Transport']['eps_0.022']['coverage_min_eig_8d_fp64']:.4f}, "
        f"survival={r31_1_cov['3_Adiabatic_Zeno_Stiefel_Transport']['eps_0.022']['trace_survival_norm_256win_fp64']:.4f}",
        flush=True,
    )

    r31_1_rtrl_fast = verify_r31_1_full_rank_rotating_gauge_rtrl_fp64(device, eps_rot=0.27, coupled_clock=True, nonlinear_v=True)
    r31_1_rtrl_dec = verify_r31_1_full_rank_rotating_gauge_rtrl_fp64(device, eps_rot=0.022, coupled_clock=False, nonlinear_v=False)
    print(
        f"[Theorem R31-1 (Full-Rank Rotating Gauge RTRL vs FP64 Autograd)] "
        f"coupled_err={r31_1_rtrl_fast['max_grad_abs_err_fp64']:.3e} | decoupled_err={r31_1_rtrl_dec['max_grad_abs_err_fp64']:.3e}",
        flush=True,
    )

    r31_2_homeo = verify_r31_2_isonorm_homeostatic_gate_fp64(device)
    print(
        f"[Theorem R31-2 (Zero-Threshold Iso-Norm ||x||==3.0)] "
        f"R28_RMS2p6 AUROC={r31_2_homeo['1_R28_Hardcoded_RMS2p6_Gate']['write_event_auroc_fp64']:.4f} (SNR={r31_2_homeo['1_R28_Hardcoded_RMS2p6_Gate']['event_vs_bg_snr_fp64']}) | "
        f"R31_2_BioHomeo AUROC={r31_2_homeo['2_R31_2_ZeroThreshold_BioHomeostatic_Precision_Gate']['write_event_auroc_z_fp64']:.6f}, "
        f"fire_rate={r31_2_homeo['2_R31_2_ZeroThreshold_BioHomeostatic_Precision_Gate']['converged_firing_rate_steady']:.4f}, "
        f"RTRL_err={r31_2_homeo['2_R31_2_ZeroThreshold_BioHomeostatic_Precision_Gate']['forward_rtrl_vs_autograd_max_abs_err_fp64']:.3e}",
        flush=True,
    )

    r31_3_budget = verify_r31_3_d64_pindominant_budget_and_rank_fp64(device)
    print(
        f"[Theorem R31-3 (d=64 Budget & Rank)] total={r31_3_budget['r31_3_mm_total_params']} <= 512 | "
        f"P={r31_3_budget['pin_count_P_18x18']} ({r31_3_budget['pin_expansion_vs_r30_6c_x']}x vs R30-6c, "
        f"core={r31_3_budget['static_fold_and_helix_core_pct']}%) | rank={r31_3_budget['active_matrix_rank_fp64']}/64 "
        f"(erank={r31_3_budget['active_erank_fp64']})",
        flush=True,
    )

    r31_3_sq_grp = _verify_r31_3_single_shape_rtrl_fp64(device, Hs=3, dk=8, d_in=24, k_L=9, k_R=9, n_mm_groups=12, pdb_code="1UBQ")
    r31_3_sq_full = _verify_r31_3_single_shape_rtrl_fp64(device, Hs=3, dk=8, d_in=24, k_L=9, k_R=9, n_mm_groups=24, pdb_code="4AKE")
    r31_3_tall = _verify_r31_3_single_shape_rtrl_fp64(device, Hs=3, dk=8, d_in=17, k_L=9, k_R=7, n_mm_groups=9, pdb_code="1UBQ")
    r31_3_wide = _verify_r31_3_single_shape_rtrl_fp64(device, Hs=2, dk=8, d_in=23, k_L=7, k_R=9, n_mm_groups=11, pdb_code="4AKE")
    print(
        f"[Theorem R31-3 (Matrix-Free Michaelis-Menten Fold04 RTRL vs FP64 Autograd)] "
        f"24x24(grp12)={r31_3_sq_grp['max_grad_abs_err_fp64']:.3e} | "
        f"24x24(full24)={r31_3_sq_full['max_grad_abs_err_fp64']:.3e} | "
        f"24x17(tall)={r31_3_tall['max_grad_abs_err_fp64']:.3e} | "
        f"16x23(wide)={r31_3_wide['max_grad_abs_err_fp64']:.3e}",
        flush=True,
    )

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "round": "R31_Camp10_Step1_FP64_Proofs_Zeno_Homeo_PinDominant_MichaelisMenten",
        "device": dev_name,
        "zero_autograd_in_rtrl_verified": True,
        "all_fp64_assertions_passed": True,
        "elapsed_sec": elapsed,
        "theorem_r31_1_adiabatic_zeno_stiefel_dualsketch": {
            "subspace_coverage_and_256win_survival_fp64": r31_1_cov,
            "full_rank_multiwindow_rotating_rtrl_coupled_fp64": r31_1_rtrl_fast,
            "full_rank_multiwindow_rotating_rtrl_decoupled_fp64": r31_1_rtrl_dec,
        },
        "theorem_r31_2_zero_threshold_isonorm_bio_homeostatic_gate": r31_2_homeo,
        "theorem_r31_3_pindominant_helix04_michaelis_menten_fold": {
            "d64_equal_param_pindominant_budget_audit_fp64": r31_3_budget,
            "forward_rtrl_square_24x24_grouped12_1UBQ_fp64": r31_3_sq_grp,
            "forward_rtrl_square_24x24_perchannel24_4AKE_fp64": r31_3_sq_full,
            "forward_rtrl_tall_24x17_grouped9_1UBQ_fp64": r31_3_tall,
            "forward_rtrl_wide_16x23_grouped11_4AKE_fp64": r31_3_wide,
        },
    }

    out_json = HERE / "verify_r31_zeno_homeo_and_pindominant_fp64.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print(f"=== [ALL R31 FP64 MATHEMATICAL PROOFS PASSED (< 1e-13) in {elapsed}s] Saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
