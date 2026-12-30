"""
SongRyeon Round 29 (Camp 8) — Step 1 FP64 Mathematical Proofs & Gate-0 Falsification:
3D Screened-Gravity Manifold (`Theorem R29-1A`) & 3D Elastic Green-Anchor + Geodesic Ridge (`Theorem R29-1B`)
=============================================================================================================
Proves & numerically verifies in IEEE-754 FP64 (`0%` Autograd vs `100%` FP64 Autograd BPTT) on RTX 5080:

  0. **Gate-0 (Falsification of Naive Pairwise 3D Gravity Among `N = d^2` Weight Particles)**:
     - Treating each scalar entry of a `d x d` (`d = 64`, `N = 4,096`) weight matrix as a 3D particle
       interacting via all-pairs Newtonian gravity `sum_{b != a} m_a m_b (r_b - r_a) / (||r_b - r_a||^2 + eps)^{3/2}`:
         (i) Explodes algorithmic complexity from `O(d^2) = 4,096` to `O(N^2) = O(d^4) = 16,777,216` pairs
             (`4,096x` at `d=64`; `1,048,576x` = `1.10e12` pairs at `d=1024`), empirically measured in FP64 on RTX 5080.
        (ii) Under 50 steps of unanchored internal gravity (`-grad L = 0`), collapses the weight matrix's
             effective rank `erank(W)` from `> 45.0` down to `~1.0000` (`Rank-1 Gravitational Collapse`).

  1. **Theorem R29-1A (3D Screened-Gravity / Softened Coulomb-Yukawa Point-Manifold & Exact 3D Forward RTRL)**:
     - Places `d_out` output neurons and `d_in` input neurons in `R^3` across `M` screened potential sheets:
       `W_{ij}(X, Y, q, s, raw_ell) = sum_{m=1}^M q_{m,i} s_{m,j} (||X_{m,i} - Y_{m,j}||_2^2 + ell_m^2)^{-1/2}`,
       `ell_m = softplus(raw_ell_m) + 0.1`.
     - At equal `~8x` (`64x64`: `513` vs `Flat LoRA r=4` `512` params) and `~16x` (`128x128`: `1,025` vs
       `Flat LoRA r=4` `1,024` params; plus `64x64` tied-3D-coord `257` vs `Flat LoRA r=2` `256` params)
       parameter compression, `Flat LoRA` is algebraically trapped at `rank = 4` (or `2`), whereas `R29-1A`
       preserves `100%` full matrix rank (`64/64` and `128/128`) by Schoenberg-Micchelli radial strict
       positive definiteness!
     - Derives & verifies **Direct 3D-Manifold-Space Forward RTRL (`0%` Autograd, tracking `dS_t / d(X,Y,q,s,raw_ell)`
       directly via 3D inverse-square forces `propto (x_i - y_j) / (||x_i - y_j||^2 + ell^2)^{3/2}` without
       materializing any `d_out x d_in` RTRL trace)** inside SongRyeon's Event-Clocked Complex Householder WY
       recurrence (`2` windows x `4` chunks = `128` steps): matches `100%` FP64 Autograd BPTT to **`< 1e-13`**
       across EVERY 3D coordinate, charge, and screening-length parameter!

  2. **Theorem R29-1B (3D Elastic Membrane Green's-Function Anchor-Pin + Geodesic Fold Ridge & Matrix-Free Anchor RTRL)**:
     - Models `W` as an equilibrium 2D elastic tension sheet pinned at `k_L x k_R` anchors via polar-orthonormalized
       discrete Helmholtz-Laplace Green's propagators `G_d = orth((I + tau L_d)^{-1} S_d^T) in R^{d x k}` plus a
       Geodesic Fold Ridge `Ridge(g_1, g_2)` (generalized cleanly to rectangular `d_out != d_in` matrices):
       `W(P, g_1, g_2) = G_L P G_R^T + Ridge(g_1, g_2)`.
     - Preserves `100%` full matrix rank (`64/64` at `~8x` compression `508` params; `128/128` at `~16x` compression
       `1,012` params) while **never materializing `W in R^{d_out x d_in}`**!
     - Derives & verifies **Matrix-Free Anchor-Space Forward RTRL (`0%` Autograd)** across both square (`24x24`)
       and rectangular (`24x17` and `12x17`) projections in SongRyeon's Event-Clocked Complex Householder WY
       recurrence (`128` steps): matches `100%` FP64 Autograd BPTT to **`< 1e-13`** across all `(P, g_1, g_2)`!
"""
from __future__ import annotations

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

import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for cand in (
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r28_dual_sketched_key_and_whitening_fp64 as V28


# ======================================================================================
# 0. Spectral & Rank Utilities (`IEEE-754 FP64`)
# ======================================================================================
def shannon_erank(W: t.Tensor, eps: float = 1e-15) -> tuple[float, int, float, float]:
    """Returns `(erank, numerical_rank, sigma_max, sigma_min)` of `W` in FP64."""
    Wf = W.to(t.float64)
    s = t.linalg.svdvals(Wf)
    num_rank = int(t.linalg.matrix_rank(Wf).item())
    s_pos = s.clamp_min(eps)
    p = s_pos / s_pos.sum()
    ent = -(p * t.log(p)).sum()
    er = float(t.exp(ent).item())
    return er, num_rank, float(s[0].item()), float(s[-1].item())


# ======================================================================================
# 1. Gate-0: Naive Pairwise 3D Gravity Among `N = d^2` Weight Particles (`Falsification`)
# ======================================================================================
def verify_gate0_naive_pairwise_3d_gravity_fp64(device: t.device, d: int = 64, n_steps: int = 50) -> dict:
    """
    Falsifies naive `O(N^2) = O(d^4)` pairwise 3D Newtonian gravity among `N = d^2 = 4,096` weight particles:
      1) Measures exact FP64 execution time of 1 step of `N x N = 16,777,216` 3D pairwise gravitational forces
         against `d x d` matrix-vector (`W @ x`) and batch-64 GEMM (`W @ X`) on RTX 5080.
      2) Demonstrates `Rank-1 Gravitational Collapse`: under 50 steps of internal pairwise attraction without
         external error anchor (`-grad L = 0`), `erank(W)` collapses from `> 45` down to `~1.0000`!
    """
    t.set_grad_enabled(False)
    g = t.Generator(device="cpu").manual_seed(2900)
    N = d * d  # 4,096 particles

    # Initialize 3D particle cloud with mild CoM offset (0.20) so W_ij = r_{ij, z} starts with
    # full matrix rank 64 and initial Shannon erank ~ 48.3 (> 45.0), and collapses to CoM rank-1:
    r_init = (t.randn(N, 3, generator=g, dtype=t.float64) + 0.20).to(device)
    masses = (0.85 + 0.30 * t.rand(N, generator=g, dtype=t.float64)).to(device)
    eps_sq = 1.0  # Plummer softening scale eps = 1.0; Jeans runaway collapses cloud monotonically at constant eta
    eta_grav = 2.0e-4

    def _pairwise_gravity_force(pos: t.Tensor) -> t.Tensor:
        # diff[a, b, c] = pos[b, c] - pos[a, c], shape (N, N, 3) -> N^2 = d^4 = 16,777,216 pairs!
        diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # (N, N, 3)
        dist_sq = (diff * diff).sum(dim=-1) + eps_sq
        inv_r3 = dist_sq.pow(-1.5)
        inv_r3.fill_diagonal_(0.0)
        weights = (masses.unsqueeze(1) * masses.unsqueeze(0)) * inv_r3  # (N, N)
        return (weights.unsqueeze(-1) * diff).sum(dim=1)  # (N, 3)

    # --- A) Empirical FP64 Complexity & Wall-Clock Ratio on RTX 5080 ---
    W_bench = r_init[:, 2].view(d, d).contiguous()
    x_vec = t.randn(d, 1, dtype=t.float64, device=device)
    X_b64 = t.randn(d, 64, dtype=t.float64, device=device)

    for _ in range(3):
        _ = _pairwise_gravity_force(r_init)
        _ = W_bench @ x_vec
        _ = W_bench @ X_b64
    if device.type == "cuda":
        t.cuda.synchronize(device)

    n_grav_iters = 20
    t0 = time.perf_counter()
    for _ in range(n_grav_iters):
        _ = _pairwise_gravity_force(r_init)
    if device.type == "cuda":
        t.cuda.synchronize(device)
    grav_ms = 1000.0 * (time.perf_counter() - t0) / n_grav_iters

    n_gemm_iters = 2000
    t0 = time.perf_counter()
    for _ in range(n_gemm_iters):
        _ = W_bench @ x_vec
    if device.type == "cuda":
        t.cuda.synchronize(device)
    matvec_ms = 1000.0 * (time.perf_counter() - t0) / n_gemm_iters

    t0 = time.perf_counter()
    for _ in range(n_gemm_iters):
        _ = W_bench @ X_b64
    if device.type == "cuda":
        t.cuda.synchronize(device)
    gemm64_ms = 1000.0 * (time.perf_counter() - t0) / n_gemm_iters

    # --- B) 50-Step Unanchored Free Gravitational Evolution -> Rank-1 Collapse ---
    pos = r_init.clone()
    W0 = pos[:, 2].view(d, d)
    er0, rk0, s0_max, s0_min = shannon_erank(W0)
    trajectory = [{"step": 0, "erank": round(er0, 6), "matrix_rank": rk0, "cloud_rms_radius": round(float(pos.std(dim=0).norm().item()), 6)}]

    for step in range(1, n_steps + 1):
        F_grav = _pairwise_gravity_force(pos)
        pos = pos + eta_grav * F_grav
        if step in (10, 20, 30, 40, n_steps):
            r_center = (masses.unsqueeze(-1) * pos).sum(dim=0, keepdim=True) / masses.sum()
            Wt = pos[:, 2].view(d, d)
            ert, rkt, _, _ = shannon_erank(Wt)
            trajectory.append({
                "step": step,
                "erank": round(ert, 6),
                "matrix_rank": rkt,
                "cloud_rms_radius": round(float((pos - r_center).norm(dim=-1).mean().item()), 8),
            })

    W_end = pos[:, 2].view(d, d)
    er_end, rk_end, s_end_max, s_end_min = shannon_erank(W_end)
    assert er0 >= 45.0, f"Gate-0 expected initial erank >= 45.0, got {er0}"
    assert er_end < 1.005, f"Gate-0 expected collapsed erank ~ 1.0, got {er_end}"

    return {
        "d": d,
        "num_weight_particles_N": N,
        "pairwise_interactions_N2_eq_d4": N * N,
        "matvec_macs_d2": d * d,
        "theoretical_pair_to_matvec_ratio_d64": (N * N) // (d * d),
        "theoretical_pair_to_matvec_ratio_d1024": (1024**4) // (1024**2),
        "rtx5080_fp64_step_ms": {
            "naive_pairwise_3d_gravity_ms": round(grav_ms, 4),
            "matvec_d64_ms": round(matvec_ms, 5),
            "batch64_gemm_d64_ms": round(gemm64_ms, 5),
            "measured_time_ratio_vs_matvec": round(grav_ms / max(1e-9, matvec_ms), 2),
            "measured_time_ratio_vs_batch64_gemm": round(grav_ms / max(1e-9, gemm64_ms), 2),
        },
        "gravitational_collapse_50steps": {
            "initial_matrix_rank": rk0,
            "initial_erank": round(er0, 6),
            "initial_sigma_max": round(s0_max, 6),
            "initial_sigma_min": round(s0_min, 6),
            "step50_matrix_rank": rk_end,
            "step50_erank": round(er_end, 6),
            "step50_sigma_max": round(s_end_max, 6),
            "step50_sigma_min": round(s_end_min, 12),
            "trajectory": trajectory,
            "verdict": "REJECTED_AS_PREDICTED (O(d^4) compute blowup + Rank-1 Gravitational Collapse erank -> 1.0000)",
        },
    }


# ======================================================================================
# 2. Theorem R29-1A: 3D Screened-Gravity Manifold & Direct 3D-Coordinate Forward RTRL
# ======================================================================================
def init_3d_screened_gravity_params(
    d_out: int,
    d_in: int,
    M: int,
    seed: int,
    device: t.device,
    dtype: t.dtype = t.float64,
    target_std: float | None = None,
    ell_init: float = 0.42,
) -> dict[str, t.Tensor]:
    """
    Initializes `(X, Y, q, s, raw_ell)` in `R^3` using a stratified 3D golden-spiral ball cloud
    so distinct neurons sit at well-separated 3D positions (`X != Y` free parameters, `ell_0 in [0.35, 0.8]`),
    guaranteeing full Schoenberg-Micchelli positive-definite rank AND variance-matched `Std(W_ij) == target_std`!
    """
    g = t.Generator(device="cpu").manual_seed(seed)
    if target_std is None:
        target_std = 1.0 / math.sqrt(float(d_in))

    d_max = max(d_out, d_in)
    X_list, Y_list = [], []
    phi_gold = math.pi * (3.0 - math.sqrt(5.0))
    idx = t.arange(d_max, dtype=t.float64)
    # 3D volumetric Fibonacci ball in [-1.6, 1.6]^3:
    u_z = 1.0 - 2.0 * (idx + 0.5) / float(d_max)
    rad_xy = t.sqrt((1.0 - u_z * u_z).clamp_min(0.0))
    theta = phi_gold * idx
    r_ball = 1.65 * ((idx + 0.5) / float(d_max)).pow(1.0 / 3.0)
    base_pts = t.stack([r_ball * rad_xy * t.cos(theta), r_ball * rad_xy * t.sin(theta), r_ball * u_z], dim=-1)

    for _ in range(M):
        perm = t.randperm(d_max, generator=g)
        pts = base_pts[perm]
        # Distinct free 3D coordinates X != Y with small independent 3D jitter:
        jx = t.randn(d_out, 3, generator=g, dtype=t.float64) * 0.06
        jy = t.randn(d_in, 3, generator=g, dtype=t.float64) * 0.06
        X_list.append(pts[:d_out] + jx)
        Y_list.append(pts[:d_in] + jy)

    X = t.stack(X_list, dim=0).to(device=device, dtype=dtype)  # (M, d_out, 3)
    Y = t.stack(Y_list, dim=0).to(device=device, dtype=dtype)  # (M, d_in, 3)

    # Random bipolar-Gaussian charges scaled to exact target_std:
    q = ((t.randint(0, 2, (M, d_out), generator=g, dtype=t.float64) * 2.0 - 1.0) * (0.85 + 0.30 * t.rand(M, d_out, generator=g, dtype=t.float64))).to(device=device, dtype=dtype)
    s = ((t.randint(0, 2, (M, d_in), generator=g, dtype=t.float64) * 2.0 - 1.0) * (0.85 + 0.30 * t.rand(M, d_in, generator=g, dtype=t.float64))).to(device=device, dtype=dtype)
    raw_val = math.log(math.exp(max(0.05, ell_init - 0.1)) - 1.0)
    raw_ell = t.linspace(raw_val - 0.12, raw_val + 0.12, M, dtype=t.float64).to(device=device, dtype=dtype)

    with t.no_grad():
        W_probe = materialize_3d_screened_gravity_W(X, Y, q, s, raw_ell)
        cur_std = float(W_probe.std().clamp_min(1e-12).item())
        scale = math.sqrt(target_std / cur_std)
        q.mul_(scale)
        s.mul_(scale)

    return {"X": X.contiguous(), "Y": Y.contiguous(), "q": q.contiguous(), "s": s.contiguous(), "raw_ell": raw_ell.contiguous()}


def materialize_3d_screened_gravity_W(
    X: t.Tensor, Y: t.Tensor, q: t.Tensor, s: t.Tensor, raw_ell: t.Tensor
) -> t.Tensor:
    """`W_{ij} = sum_{m=1}^M q_{m,i} s_{m,j} (||X_{m,i} - Y_{m,j}||_2^2 + ell_m^2)^{-1/2}` (`ell_m = softplus(raw_ell_m) + 0.1`)."""
    ell = F.softplus(raw_ell) + 0.1                       # (M,)
    diff = X.unsqueeze(2) - Y.unsqueeze(1)                # (M, d_out, d_in, 3)
    dist_sq = (diff * diff).sum(dim=-1) + (ell * ell).view(-1, 1, 1)
    K = t.rsqrt(dist_sq)                                  # (M, d_out, d_in)
    return ((q.unsqueeze(2) * s.unsqueeze(1)) * K).sum(dim=0)


def grad_3d_screened_gravity_from_dW(
    dW: t.Tensor, X: t.Tensor, Y: t.Tensor, q: t.Tensor, s: t.Tensor, raw_ell: t.Tensor
) -> dict[str, t.Tensor]:
    """
    Exact closed-form 3D inverse-square force & charge/screening gradients given `dW = dL / dW` (`0%` Autograd):
      `dL / dX_{m,i} = - sum_j dW_{ij} q_{m,i} s_{m,j} (X_{m,i} - Y_{m,j}) / (||X_{m,i} - Y_{m,j}||^2 + ell_m^2)^{3/2}`
      `dL / dY_{m,j} = + sum_i dW_{ij} q_{m,i} s_{m,j} (X_{m,i} - Y_{m,j}) / (||X_{m,i} - Y_{m,j}||^2 + ell_m^2)^{3/2}`
    """
    ell = F.softplus(raw_ell) + 0.1                       # (M,)
    dell_draw = t.sigmoid(raw_ell)                        # (M,)
    diff = X.unsqueeze(2) - Y.unsqueeze(1)                # (M, d_out, d_in, 3)
    dist_sq = (diff * diff).sum(dim=-1) + (ell * ell).view(-1, 1, 1)
    K = t.rsqrt(dist_sq)                                  # (M, d_out, d_in)
    K3 = K * K * K                                        # (M, d_out, d_in)

    dW_m = dW.unsqueeze(0)                                # (1, d_out, d_in)
    qs = q.unsqueeze(2) * s.unsqueeze(1)                  # (M, d_out, d_in)
    gq = (dW_m * s.unsqueeze(1) * K).sum(dim=2)           # (M, d_out)
    gs = (dW_m * q.unsqueeze(2) * K).sum(dim=1)           # (M, d_in)

    coeff_3d = dW_m * qs * K3                             # (M, d_out, d_in)
    f_vec = coeff_3d.unsqueeze(-1) * diff                 # (M, d_out, d_in, 3)
    gX = -f_vec.sum(dim=2)                                # (M, d_out, 3)
    gY = f_vec.sum(dim=1)                                 # (M, d_in, 3)
    g_raw_ell = -ell * dell_draw * coeff_3d.sum(dim=(1, 2))
    return {"X": gX, "Y": gY, "q": gq, "s": gs, "raw_ell": g_raw_ell}


def init_3d_manifold_rtrl_trace(
    B: int, Hs: int, m_L: int, dk: int, M: int, d_in: int, cdtype: t.dtype, device: t.device
) -> dict[str, t.Tensor]:
    """
    Direct 3D-Manifold-Space Forward RTRL state (`0` `d_out x d_in` matrix traces!):
      - Output-side `(X, q)` ONLY affects its own head `h` (`M * 4 * dk` scalars per head)!
      - Input-side `(Y, s, raw_ell)` has `M * (4 * d_in + 1)` scalars per head!
    """
    return {
        "EX": t.zeros(B, Hs, m_L, M, dk, 3, dk, dtype=cdtype, device=device),
        "Eq": t.zeros(B, Hs, m_L, M, dk, dk, dtype=cdtype, device=device),
        "EY": t.zeros(B, Hs, m_L, M, d_in, 3, dk, dtype=cdtype, device=device),
        "Es": t.zeros(B, Hs, m_L, M, d_in, dk, dtype=cdtype, device=device),
        "Eell": t.zeros(B, Hs, m_L, M, dk, dtype=cdtype, device=device),
    }


def readout_and_advance_3d_manifold_rtrl_trace(
    G_L: t.Tensor,                 # (B, Hs, m_L, dk_j)
    A_suf: t.Tensor,               # (B, Hs, dk_j, dk_j2)
    Omega_seq: t.Tensor,           # (B, Hs, L, m_L, dk_a, dk_j) sensitivity d(U_L S_end)/dz_{t, (h,a)}
    x_seq: t.Tensor,               # (B, L, d_in) real
    p3d: dict[str, t.Tensor],      # {"X", "Y", "q", "s", "raw_ell"}
    tr: dict[str, t.Tensor],       # Direct 3D-manifold RTRL trace dict
) -> dict[str, t.Tensor]:
    """
    100% Analytical `0%`-Autograd Direct 3D-Manifold-Space Cross-Window Readout & Forward RTRL Advance:
    Propagates `d(U_L S_t) / d(X, Y, q, s, raw_ell)` directly in `O(M * (d_out + d_in))` 3D parameter space!
    """
    is_cplx = G_L.is_complex()
    B, Hs, L, m_L, dk, _ = Omega_seq.shape
    M, d_out, _ = p3d["X"].shape
    d_in = p3d["Y"].shape[1]
    assert d_out == Hs * dk

    # 1) Cross-window readout at window entry (`G_L = U_L @ GS_0`):
    GL_c = G_L.conj() if is_cplx else G_L  # (B, Hs, m_L, dk_j)
    gX = (t.einsum("bhmj,bhmpacj->phac", GL_c, tr["EX"]).real if is_cplx else t.einsum("bhmj,bhmpacj->phac", GL_c, tr["EX"])).reshape(M, d_out, 3)
    gq = (t.einsum("bhmj,bhmpaj->pha", GL_c, tr["Eq"]).real if is_cplx else t.einsum("bhmj,bhmpaj->pha", GL_c, tr["Eq"])).reshape(M, d_out)
    gY = t.einsum("bhmj,bhmpicj->pic", GL_c, tr["EY"]).real if is_cplx else t.einsum("bhmj,bhmpicj->pic", GL_c, tr["EY"])
    gs = t.einsum("bhmj,bhmpij->pi", GL_c, tr["Es"]).real if is_cplx else t.einsum("bhmj,bhmpij->pi", GL_c, tr["Es"])
    gell = t.einsum("bhmj,bhmpj->p", GL_c, tr["Eell"]).real if is_cplx else t.einsum("bhmj,bhmpj->p", GL_c, tr["Eell"])

    # 2) Compute 3D kernels & inverse-square gravitational force operators (`0%` Autograd):
    X, Y, q, s, raw_ell = p3d["X"], p3d["Y"], p3d["q"], p3d["s"], p3d["raw_ell"]
    ell = F.softplus(raw_ell) + 0.1
    dell_draw = t.sigmoid(raw_ell)
    diff = X.unsqueeze(2) - Y.unsqueeze(1)                            # (M, d_out, d_in, 3)
    dist_sq = (diff * diff).sum(dim=-1) + (ell * ell).view(-1, 1, 1)
    K = t.rsqrt(dist_sq)                                              # (M, d_out, d_in)
    K3 = K * K * K
    qs_K3 = (q.unsqueeze(2) * s.unsqueeze(1)) * K3                    # (M, d_out, d_in)
    F_vec = qs_K3.unsqueeze(-1) * diff                                # (M, d_out, d_in, 3) inverse-square 3D force!

    # Per-step local derivatives of z_{b, t, (h,a)} wrt output-side `(q, X)` and global `raw_ell`:
    # dz/dq_{p, o} = sum_i (s_{p,i} K_{p,o,i}) x_{b, t, i}
    sK = (s.unsqueeze(1) * K).reshape(M * d_out, d_in)                # (M*d_out, d_in)
    dz_dq = (x_seq @ sK.T).view(B, L, M, Hs, dk).permute(0, 3, 1, 2, 4).to(Omega_seq.dtype)  # (B, Hs, L, M, dk_a)

    # dz/dX_{p, o, c} = - sum_i F_vec_{p, o, i, c} x_{b, t, i}
    F_flat = F_vec.permute(0, 1, 3, 2).reshape(M * d_out * 3, d_in)
    dz_dX = -(x_seq @ F_flat.T).view(B, L, M, Hs, dk, 3).permute(0, 3, 1, 2, 4, 5).to(Omega_seq.dtype)  # (B, Hs, L, M, dk_a, 3)

    # dz/draw_ell_p = - ell_p * sigmoid(raw_ell_p) * sum_i qs_K3_{p, o, i} x_{b, t, i}
    ell_coeff = (-ell * dell_draw).view(M, 1, 1) * qs_K3              # (M, d_out, d_in)
    dz_dell = (x_seq @ ell_coeff.reshape(M * d_out, d_in).T).view(B, L, M, Hs, dk).permute(0, 3, 1, 2, 4).to(Omega_seq.dtype)

    dEq = t.einsum("bhlmaj,bhlpa->bhmpaj", Omega_seq, dz_dq)
    dEX = t.einsum("bhlmaj,bhlpac->bhmpacj", Omega_seq, dz_dX)
    dEell = t.einsum("bhlmaj,bhlpa->bhmpj", Omega_seq, dz_dell)

    # Input-side `(s, Y)`: contract `Omega_seq` over `t` with `x_seq` per head, then push through 3D force/potential!
    # Wait: even cleaner & strictly `O(M * d_in)` without storing any `d_out x d_in` persistent state:
    # sum_{t, a} Omega[b, h, t, m, a, j] * x[b, t, i] * (dW_{(h,a), i} / dxi)
    # First contract `Psi_om[b, h, a, m, j, t]` over `L = 64` with `x_seq[b, t, i]` OR push `Omega` through `(q*K)_h` (`dk x d_in`) first:
    # Pushing `Omega` (`dk_a`) -> `d_in` per head FIRST does `(M, Hs, d_in, dk) @ (B, Hs, L, dk, m_L*dk_j)` -> ZERO `(d_out, d_in, m_L, dk)` tensor!
    qK_h = (q.unsqueeze(2) * K).view(M, Hs, dk, d_in).to(Omega_seq.dtype)           # (M, Hs, dk_a, d_in)
    Fv_h = F_vec.view(M, Hs, dk, d_in, 3).to(Omega_seq.dtype)                       # (M, Hs, dk_a, d_in, 3)
    x_c = x_seq.to(Omega_seq.dtype)                                                 # (B, L, d_in)

    # Beta_s[b, h, t, p, i, m, j] -> contract t with x_c[b, t, i] in two steps:
    # Easier: C_xom[b, h, m, j, a, i] = sum_t Omega[b, h, t, m, a, j] * x_c[b, t, i] (`dk * d_in` per head, temporary local tile!),
    # then contract `(a)` with `qK_h` and `Fv_h` so `(a)` disappears immediately!
    C_xom = t.einsum("bhlmaj,bli->bhmjai", Omega_seq, x_c)                          # (B, Hs, m_L, dk_j, dk_a, d_in)
    dEs = t.einsum("bhmjai,phai->bhmpij", C_xom, qK_h)                              # (B, Hs, m_L, M, d_in, dk_j)
    dEY = t.einsum("bhmjai,phaic->bhmpicj", C_xom, Fv_h)                            # (B, Hs, m_L, M, d_in, 3, dk_j)

    # 3) Advance all 5 3D-manifold RTRL traces via right-multiplication by `A_suf`:
    def _prop(E_prev: t.Tensor, dE: t.Tensor) -> t.Tensor:
        shp = E_prev.shape
        lead = math.prod(shp[2:-1])
        return t.matmul(E_prev.reshape(B, Hs, lead, dk), A_suf).view(shp) + dE

    tr["EX"] = _prop(tr["EX"], dEX)
    tr["Eq"] = _prop(tr["Eq"], dEq)
    tr["EY"] = _prop(tr["EY"], dEY)
    tr["Es"] = _prop(tr["Es"], dEs)
    tr["Eell"] = _prop(tr["Eell"], dEell)

    return {"X": gX, "Y": gY, "q": gq, "s": gs, "raw_ell": gell}


# ======================================================================================
# 3. Theorem R29-1B: 3D Elastic Membrane Green-Anchor + Geodesic Fold Ridge & Anchor RTRL
# ======================================================================================
def build_discrete_green_propagator(
    d: int, k: int, device: t.device, dtype: t.dtype = t.float64, tau: float | None = None
) -> tuple[t.Tensor, dict]:
    """
    Constructs the polar-orthonormalized Discrete Helmholtz-Laplace Green's Tension Propagator
    `G_d = PolarOrth((I_d + tau * L_d)^{-1} S_d^T) in R^{d x k}`:
      - `L_d`: 1D tridiagonal second-difference Neumann Laplacian (`L_d >= 0`).
      - `S_d`: `k` evenly spaced physical anchor pins along `{0..d-1}`.
      - `tau`: membrane tension-to-stiffness ratio (default `(d / k)^2`, matching inter-pin diffusion scale).
      - Symmetric Löwdin/Polar orthonormalization `G_d = U V^T` (from SVD of `G_raw = U Sigma V^T`)
        spans the EXACT SAME physical Green's-function subspace while stabilizing condition number `kappa(G_d) == 1.0`!
    """
    assert 1 <= k <= d
    if tau is None:
        tau = (float(d) / float(k)) ** 2

    L_d = t.zeros(d, d, dtype=t.float64)
    if d > 1:
        idx = t.arange(d)
        L_d[idx, idx] = 2.0
        L_d[0, 0] = 1.0
        L_d[d - 1, d - 1] = 1.0
        L_d[idx[:-1], idx[1:]] = -1.0
        L_d[idx[1:], idx[:-1]] = -1.0

    pin_idx = t.round(t.linspace(0, d - 1, k, dtype=t.float64)).long() if k > 1 else t.tensor([d // 2], dtype=t.long)
    S_T = t.zeros(d, k, dtype=t.float64)
    S_T[pin_idx, t.arange(k)] = 1.0

    A_helm = t.eye(d, dtype=t.float64) + tau * L_d
    G_raw = t.linalg.solve(A_helm, S_T)  # (d, k)
    s_raw = t.linalg.svdvals(G_raw)
    cond_raw = float((s_raw[0] / s_raw[-1].clamp_min(1e-18)).item())

    U, _, Vh = t.linalg.svd(G_raw, full_matrices=False)
    G_orth = (U @ Vh).contiguous()       # Symmetric Löwdin polar orthonormalization: colspan(G_orth) == colspan(G_raw)!
    s_orth = t.linalg.svdvals(G_orth)
    cond_orth = float((s_orth[0] / s_orth[-1].clamp_min(1e-18)).item())
    orth_err = float((G_orth.T @ G_orth - t.eye(k, dtype=t.float64)).abs().max().item())

    meta = {
        "d": d,
        "k": k,
        "tau": round(tau, 4),
        "raw_green_cond": round(cond_raw, 4),
        "stabilized_green_cond": round(cond_orth, 6),
        "orthonormality_max_err_fp64": orth_err,
    }
    return G_orth.to(device=device, dtype=dtype), meta


def init_elastic_green_ridge_params(
    d_out: int,
    d_in: int,
    k_L: int,
    k_R: int,
    seed: int,
    device: t.device,
    dtype: t.dtype = t.float64,
    target_std: float | None = None,
    include_ridge: bool = True,
) -> dict[str, t.Tensor]:
    """
    Initializes `P in R^{k_L x k_R}` and Geodesic Fold Ridge `g1, g2 in R^{max(d_out, d_in)}`
    such that `W(P, g1, g2) = G_L P G_R^T + Ridge(g1, g2)` has variance matched to `target_std^2` (`1 / d_in`).
    """
    g = t.Generator(device="cpu").manual_seed(seed)
    if target_std is None:
        target_std = 1.0 / math.sqrt(float(d_in))

    d_max = max(d_out, d_in)
    if include_ridge:
        # Split output variance 55% smooth Green tension sheet + 45% local geodesic ridge:
        # Var((G_L P G_R^T x)_i) ~ (k_R / d_in) * (k_L / d_out) * k_R * Var(P) * d_in?
        # Wait: ||G_L P G_R^T||_F^2 == ||P||_F^2 = k_L * k_R * sigma_P^2, while dense ||W||_F^2 = d_out * d_in * target_std^2!
        frob_tot_sq = float(d_out * d_in) * (target_std ** 2)
        sigma_P = math.sqrt(0.55 * frob_tot_sq / float(max(1, k_L * k_R)))
        sigma_g = math.sqrt(0.45 * frob_tot_sq / float(2 * d_max))
        P = (t.randn(k_L, k_R, generator=g, dtype=t.float64) * sigma_P).to(device=device, dtype=dtype)
        # Keep ridge bounded away from 0 at init (`+-sigma_g` jittered) so rank == min(d_out, d_in) with strong singular floor:
        s1 = t.randint(0, 2, (d_max,), generator=g, dtype=t.float64) * 2.0 - 1.0
        s2 = t.randint(0, 2, (d_max,), generator=g, dtype=t.float64) * 2.0 - 1.0
        g1 = (s1 * sigma_g * (0.85 + 0.30 * t.rand(d_max, generator=g, dtype=t.float64))).to(device=device, dtype=dtype)
        g2 = (s2 * sigma_g * (0.75 + 0.30 * t.rand(d_max, generator=g, dtype=t.float64))).to(device=device, dtype=dtype)
    else:
        frob_tot_sq = float(d_out * d_in) * (target_std ** 2)
        sigma_P = math.sqrt(frob_tot_sq / float(max(1, k_L * k_R)))
        P = (t.randn(k_L, k_R, generator=g, dtype=t.float64) * sigma_P).to(device=device, dtype=dtype)
        g1 = t.zeros(d_max, device=device, dtype=dtype)
        g2 = t.zeros(d_max, device=device, dtype=dtype)
    return {"P": P.contiguous(), "g1": g1.contiguous(), "g2": g2.contiguous()}


def geodesic_ridge_fwd(x: t.Tensor, g1: t.Tensor, g2: t.Tensor, d_out: int, d_in: int) -> t.Tensor:
    """
    Matrix-free Geodesic Fold Ridge forward `y = Ridge(g1, g2) x` (`O(max(d_out, d_in))` ops, `0` `d x d` matrix!):
      - Square `d_out == d_in`: `g1 * x + g2 * roll(x, 1, dim=-1)`.
      - Rectangular `d_out > d_in`: `g1 * x[..., i % d_in] + g2 * x[..., (i - 1) % d_in]`.
      - Rectangular `d_out < d_in`: transpose modulo-wrapped fold (`index_add` onto `j % d_out` and `(j + 1) % d_out`).
    """
    if d_out == d_in:
        return g1 * x + g2 * t.roll(x, shifts=1, dims=-1)
    if d_out > d_in:
        idx = t.arange(d_out, device=x.device)
        j1 = idx % d_in
        j2 = (idx - 1) % d_in
        return g1 * x[..., j1] + g2 * x[..., j2]
    # d_out < d_in:
    idx = t.arange(d_in, device=x.device)
    i1 = idx % d_out
    i2 = (idx + 1) % d_out
    y = t.zeros(*x.shape[:-1], d_out, device=x.device, dtype=x.dtype)
    y.index_add_(-1, i1, x * g1)
    y.index_add_(-1, i2, x * g2)
    return y


def geodesic_ridge_bwd(
    dy: t.Tensor, x: t.Tensor, g1: t.Tensor, g2: t.Tensor, d_out: int, d_in: int, need_dx: bool = True
) -> tuple[t.Tensor | None, t.Tensor, t.Tensor]:
    """Matrix-free adjoint `(dx, gg1, gg2)` of `geodesic_ridge_fwd` (`0` `d_out x d_in` matrix!)."""
    dy2 = dy.reshape(-1, d_out)
    x2 = x.reshape(-1, d_in)
    if d_out == d_in:
        gg1 = (dy2 * x2).sum(dim=0)
        gg2 = (dy2 * t.roll(x2, shifts=1, dims=-1)).sum(dim=0)
        dx = (g1 * dy + t.roll(g2 * dy, shifts=-1, dims=-1)) if need_dx else None
        return dx, gg1, gg2
    if d_out > d_in:
        idx = t.arange(d_out, device=x.device)
        j1 = idx % d_in
        j2 = (idx - 1) % d_in
        gg1 = (dy2 * x2[:, j1]).sum(dim=0)
        gg2 = (dy2 * x2[:, j2]).sum(dim=0)
        dx = None
        if need_dx:
            dx = t.zeros_like(x)
            dx.index_add_(-1, j1, dy * g1)
            dx.index_add_(-1, j2, dy * g2)
        return dx, gg1, gg2
    # d_out < d_in:
    idx = t.arange(d_in, device=x.device)
    i1 = idx % d_out
    i2 = (idx + 1) % d_out
    gg1 = (dy2[:, i1] * x2).sum(dim=0)
    gg2 = (dy2[:, i2] * x2).sum(dim=0)
    dx = (g1 * dy[..., i1] + g2 * dy[..., i2]) if need_dx else None
    return dx, gg1, gg2


def elastic_green_ridge_linear_fwd(
    x: t.Tensor, G_L: t.Tensor, G_R: t.Tensor, P: t.Tensor, g1: t.Tensor, g2: t.Tensor, include_ridge: bool = True
) -> tuple[t.Tensor, t.Tensor]:
    """
    Matrix-free `y = G_L (P (G_R^T x)) + Ridge(g1, g2) x` (`O((d_in + d_out) k)` ops, NEVER materializes `W`!).
    Returns `(y, x_anchor)` where `x_anchor = x @ G_R` (`[..., k_R]`).
    """
    x_anc = x @ G_R                    # (..., k_R)
    u_anc = x_anc @ P.T                # (..., k_L)
    y = u_anc @ G_L.T                  # (..., d_out)
    if include_ridge:
        y = y + geodesic_ridge_fwd(x, g1, g2, G_L.shape[0], G_R.shape[0])
    return y, x_anc


def materialize_elastic_green_ridge_W_for_rank_audit_only(
    G_L: t.Tensor, G_R: t.Tensor, P: t.Tensor, g1: t.Tensor, g2: t.Tensor, include_ridge: bool = True
) -> t.Tensor:
    """Materializes `W` ONLY for `matrix_rank(W)` / `erank(W)` audit (`never` called inside Anchor-Space RTRL!)."""
    d_out, d_in = G_L.shape[0], G_R.shape[0]
    eye_in = t.eye(d_in, device=G_L.device, dtype=G_L.dtype)
    W, _ = elastic_green_ridge_linear_fwd(eye_in, G_L, G_R, P, g1, g2, include_ridge=include_ridge)
    return W.T.contiguous()


# ======================================================================================
# 4. Equal-Parameter Rank & `erank` Audits (`~8x` and `~16x` Compression in FP64)
# ======================================================================================
def verify_equal_param_rank_preservation_fp64(device: t.device) -> dict:
    t.set_grad_enabled(False)
    results = {}

    # --- A) `64 x 64` Matrix (`4,096` dense params) at `~8x` Compression (`~512` params) ---
    d = 64
    g = t.Generator(device="cpu").manual_seed(2911)
    W_dense = (t.randn(d, d, generator=g, dtype=t.float64) / math.sqrt(d)).to(device)

    # Flat LoRA r = 4 -> 2 * 64 * 4 = 512 params (8.00x compression):
    r_lora = 4
    A_l = (t.randn(d, r_lora, generator=g, dtype=t.float64) / math.sqrt(math.sqrt(d * r_lora))).to(device)
    B_l = (t.randn(d, r_lora, generator=g, dtype=t.float64) / math.sqrt(math.sqrt(d * r_lora))).to(device)
    W_lora = A_l @ B_l.T

    # Pure GreenMesh NoRidge: P (22 x 23) = 506 params (8.09x compression):
    G64_22, meta_g22 = build_discrete_green_propagator(d, 22, device=device, dtype=t.float64)
    G64_23, _ = build_discrete_green_propagator(d, 23, device=device, dtype=t.float64)
    p_pure = init_elastic_green_ridge_params(d, d, 22, 23, seed=2912, device=device, dtype=t.float64, include_ridge=False)
    W_pure_green = materialize_elastic_green_ridge_W_for_rank_audit_only(G64_22, G64_23, p_pure["P"], p_pure["g1"], p_pure["g2"], include_ridge=False)

    # Theorem R29-1A (3D Screened-Gravity, M = 1): 4*(64+64) + 1 = 513 params (7.98x compression):
    p_1a_64 = init_3d_screened_gravity_params(d, d, M=1, seed=2913, device=device, dtype=t.float64)
    W_1a_64 = materialize_3d_screened_gravity_W(**p_1a_64)

    # Theorem R29-1B (3D ElasticGreenRidge): P (19 x 20 = 380) + g1, g2 (128) = 508 params (8.06x compression):
    G64_19, meta_g19 = build_discrete_green_propagator(d, 19, device=device, dtype=t.float64)
    G64_20, _ = build_discrete_green_propagator(d, 20, device=device, dtype=t.float64)
    p_1b_64 = init_elastic_green_ridge_params(d, d, 19, 20, seed=2914, device=device, dtype=t.float64, include_ridge=True)
    W_1b_64 = materialize_elastic_green_ridge_W_for_rank_audit_only(G64_19, G64_20, p_1b_64["P"], p_1b_64["g1"], p_1b_64["g2"], include_ridge=True)

    def _rec(W: t.Tensor, n_p: int, dense_p: int) -> dict:
        er, rk, smax, smin = shannon_erank(W)
        return {
            "num_params": n_p,
            "compression_ratio_x": round(float(dense_p) / float(n_p), 3),
            "matrix_rank_fp64": rk,
            "full_rank_pct": round(100.0 * rk / min(W.shape), 2),
            "erank_fp64": round(er, 4),
            "sigma_max": round(smax, 6),
            "sigma_min": round(smin, 8),
        }

    results["compression_8x_d64x64"] = {
        "Full_Dense_64x64": _rec(W_dense, d * d, d * d),
        "Flat_LoRA_r4": _rec(W_lora, 2 * d * r_lora, d * d),
        "Pure_GreenMesh_NoRidge_22x23": _rec(W_pure_green, 22 * 23, d * d),
        "R29_1A_3D_ScreenedGravity_M1": _rec(W_1a_64, sum(v.numel() for v in p_1a_64.values()), d * d),
        "R29_1B_3D_ElasticGreenRidge_19x20_plus_2d": _rec(W_1b_64, 19 * 20 + 2 * d, d * d),
        "green_operator_conditioning": {"k22": meta_g22, "k19": meta_g19},
    }
    assert results["compression_8x_d64x64"]["Flat_LoRA_r4"]["matrix_rank_fp64"] == 4
    assert results["compression_8x_d64x64"]["R29_1A_3D_ScreenedGravity_M1"]["matrix_rank_fp64"] == 64
    assert results["compression_8x_d64x64"]["R29_1B_3D_ElasticGreenRidge_19x20_plus_2d"]["matrix_rank_fp64"] == 64

    # --- B) `~16x` Compression Audit (`128 x 128` -> `~1,024` params AND `64 x 64` tied-3D -> `~256` params) ---
    d2 = 128
    W_lora_128 = (t.randn(d2, 4, generator=g, dtype=t.float64) @ t.randn(4, d2, generator=g, dtype=t.float64) / math.sqrt(4 * d2)).to(device)
    p_1a_128 = init_3d_screened_gravity_params(d2, d2, M=1, seed=2921, device=device, dtype=t.float64)
    W_1a_128 = materialize_3d_screened_gravity_W(**p_1a_128)
    G128_27, meta_g128 = build_discrete_green_propagator(d2, 27, device=device, dtype=t.float64)
    G128_28, _ = build_discrete_green_propagator(d2, 28, device=device, dtype=t.float64)
    p_1b_128 = init_elastic_green_ridge_params(d2, d2, 27, 28, seed=2922, device=device, dtype=t.float64, include_ridge=True)
    W_1b_128 = materialize_elastic_green_ridge_W_for_rank_audit_only(G128_27, G128_28, p_1b_128["P"], p_1b_128["g1"], p_1b_128["g2"], include_ridge=True)

    # Also 64x64 at 16x compression (256..257 params): Flat LoRA r=2 (256p) vs Symmetric/Tied-3D-Coord R29-1A (X in R^{64x3}, q in R^{64}, ell in R^1 = 257p) vs R29-1B (P 11x11 + 2*64 = 249p):
    W_lora_64_r2 = (t.randn(d, 2, generator=g, dtype=t.float64) @ t.randn(2, d, generator=g, dtype=t.float64) / math.sqrt(2 * d)).to(device)
    X_tied = p_1a_64["X"]
    q_tied = p_1a_64["q"]
    W_1a_64_16x = materialize_3d_screened_gravity_W(X_tied, X_tied, q_tied, q_tied, p_1a_64["raw_ell"])
    G64_11, _ = build_discrete_green_propagator(d, 11, device=device, dtype=t.float64)
    p_1b_64_16x = init_elastic_green_ridge_params(d, d, 11, 11, seed=2923, device=device, dtype=t.float64, include_ridge=True)
    W_1b_64_16x = materialize_elastic_green_ridge_W_for_rank_audit_only(G64_11, G64_11, p_1b_64_16x["P"], p_1b_64_16x["g1"], p_1b_64_16x["g2"], include_ridge=True)

    results["compression_16x_d128x128"] = {
        "Flat_LoRA_r4_128x128": _rec(W_lora_128, 2 * d2 * 4, d2 * d2),
        "R29_1A_3D_ScreenedGravity_M1_128x128": _rec(W_1a_128, sum(v.numel() for v in p_1a_128.values()), d2 * d2),
        "R29_1B_3D_ElasticGreenRidge_27x28_plus_2d_128x128": _rec(W_1b_128, 27 * 28 + 2 * d2, d2 * d2),
        "green_operator_conditioning_d128_k27": meta_g128,
    }
    results["compression_16x_d64x64"] = {
        "Flat_LoRA_r2_64x64": _rec(W_lora_64_r2, 2 * d * 2, d * d),
        "R29_1A_Tied3DCoord_64x64": _rec(W_1a_64_16x, d * 3 + d + 1, d * d),
        "R29_1B_3D_ElasticGreenRidge_11x11_plus_2d_64x64": _rec(W_1b_64_16x, 11 * 11 + 2 * d, d * d),
    }
    assert results["compression_16x_d128x128"]["Flat_LoRA_r4_128x128"]["matrix_rank_fp64"] == 4
    assert results["compression_16x_d128x128"]["R29_1A_3D_ScreenedGravity_M1_128x128"]["matrix_rank_fp64"] == 128
    assert results["compression_16x_d128x128"]["R29_1B_3D_ElasticGreenRidge_27x28_plus_2d_128x128"]["matrix_rank_fp64"] == 128
    assert results["compression_16x_d64x64"]["Flat_LoRA_r2_64x64"]["matrix_rank_fp64"] == 2
    assert results["compression_16x_d64x64"]["R29_1A_Tied3DCoord_64x64"]["matrix_rank_fp64"] == 64
    assert results["compression_16x_d64x64"]["R29_1B_3D_ElasticGreenRidge_11x11_plus_2d_64x64"]["matrix_rank_fp64"] == 64
    return results


# ======================================================================================
# 5. FP64 Exactness Proof for Theorem R29-1A (`0%` Autograd Direct 3D RTRL vs BPTT)
# ======================================================================================
def verify_theorem_r29_1a_forward_rtrl_fp64(
    device: t.device, coupled_clock: bool = True, use_subtractive_adapter: bool = True
) -> dict:
    """
    Parameterizes ALL core projections (`Wq, Wk, Wv, Wphs`) of SongRyeon's Event-Clocked Complex Householder WY
    recurrence by `Theorem R29-1A` 3D Screened-Gravity manifolds (`M = 2` sheets in `R^3`), and verifies across
    `2` windows x `4` chunks = `128` steps that **Direct 3D-Manifold-Space Forward RTRL (`0%` Autograd)**
    matches `100%` FP64 step-by-step Autograd BPTT to `< 1e-13` across EVERY 3D coordinate, charge, and screening length!
    """
    seed = 2930 + (1 if coupled_clock else 2) + (10 if use_subtractive_adapter else 0)
    t.manual_seed(seed)
    B, Hs, dk, d_in = 2, 3, 8, 19
    M = 2
    C, n_c = 16, 4
    W = C * n_c          # 64 steps/window
    total_L = 2 * W      # 128 steps
    d_head = Hs * dk     # 24 (rectangular 24 x 19 -> tests general d_out != d_in as well!)
    phi_bound = 4.0 * math.pi / 9.0
    cdtype = t.complex128

    t.set_grad_enabled(False)
    p3d = {
        "Wq": init_3d_screened_gravity_params(d_head, d_in, M, seed + 101, device, t.float64, target_std=0.22),
        "Wk": init_3d_screened_gravity_params(d_head, d_in, M, seed + 202, device, t.float64, target_std=0.22),
        "Wv": init_3d_screened_gravity_params(d_head, d_in, M, seed + 303, device, t.float64, target_std=0.22),
        "Wphs": init_3d_screened_gravity_params(d_head, d_in, M, seed + 404, device, t.float64, target_std=0.22),
    }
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
    xc_wins = []
    for w_idx in range(2):
        xw = x_all[:, w_idx * W : (w_idx + 1) * W]
        xc_wins.append(adapter.adapt_window(xw, update_ema=True) if adapter is not None else xw)
    xc_all = t.cat(xc_wins, dim=1)

    # --- A) 0% Autograd Direct 3D-Manifold-Space Forward RTRL (`E_X, E_Y, E_q, E_s, E_ell`) ---
    g_sk = t.Generator(device="cpu").manual_seed(seed + 55)
    U_L, _ = V28.sample_dual_hadamard_sketches(B, Hs, dk, m_L=dk, m_A=dk, device=device, dtype=t.float64, generator=g_sk)
    U_L_c = U_L.to(cdtype)
    S_cur = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tr_Wk = init_3d_manifold_rtrl_trace(B, Hs, dk, dk, M, d_in, cdtype, device)
    tr_Wv = init_3d_manifold_rtrl_trace(B, Hs, dk, dk, M, d_in, cdtype, device)
    tr_Wphs = init_3d_manifold_rtrl_trace(B, Hs, dk, dk, M, d_in, cdtype, device)
    EWb = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device)
    Ebb = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    EWe = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device) if not coupled_clock else None
    Ebe = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device) if not coupled_clock else None

    tot_3d = {m_name: {k: t.zeros_like(v) for k, v in p3d[m_name].items()} for m_name in p3d}
    tot_dense = {
        "Wphi": t.zeros_like(Wphi),
        "bphi": t.zeros_like(bphi),
        "Wb": t.zeros_like(Wb),
        "bb": t.zeros_like(bb),
        "We": t.zeros_like(We),
        "be": t.zeros_like(be),
    }
    y_wins = []
    eye_dk = t.eye(dk, device=device, dtype=cdtype)

    for w_idx in range(2):
        xw_gate = x_all[:, w_idx * W : (w_idx + 1) * W]
        xw_cont = xc_wins[w_idx]
        dyw = dy_all[:, w_idx * W : (w_idx + 1) * W]

        Wq_mat = materialize_3d_screened_gravity_W(**p3d["Wq"])
        Wk_mat = materialize_3d_screened_gravity_W(**p3d["Wk"])
        Wv_mat = materialize_3d_screened_gravity_W(**p3d["Wv"])
        Wphs_mat = materialize_3d_screened_gravity_W(**p3d["Wphs"])

        Qr = F.linear(xw_cont, Wq_mat).view(B, W, Hs, dk).transpose(1, 2)
        Kr_raw = F.linear(xw_cont, Wk_mat).view(B, W, Hs, dk).transpose(1, 2)
        Vr = F.linear(xw_cont, Wv_mat).view(B, W, Hs, dk).transpose(1, 2)

        tK = t.tanh(Kr_raw)
        nK = tK.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        uK = tK / nK

        ba_w = t.sigmoid(F.linear(xw_gate, Wb, bb)).transpose(1, 2)
        ea_w = ba_w if coupled_clock else t.sigmoid(F.linear(xw_gate, We, be)).transpose(1, 2)

        phs_raw = F.linear(xw_cont, Wphs_mat).view(B, W, Hs, dk).transpose(1, 2)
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
        tot_dense["Wphi"] += t.einsum("bhld,blp->hdp", dphi_r, xw_cont).reshape(d_head, d_in)
        tot_dense["bphi"] += dphi_r.sum(dim=(0, 2)).reshape(d_head)

        # Closed-form intra-window WY adjoint + window propagators (`0%` Autograd):
        (S_prev_all, Ka, Qa, ba, ea, _, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        lp1_c, le_c, lC_c = lam_pow1.conj(), lam_end.conj(), lam_C.conj()
        gRa = G_R.reshape(B, Hs, n_c, C, dk)
        ba_row = ba.unsqueeze(-2).to(cdtype)
        ba_col = ba.unsqueeze(-1).to(cdtype)
        Qa_c, Ka_c, Sp_c = Qa.conj(), Ka.conj(), S_prev_all.conj()
        Mc_H = M_causal_all.conj().transpose(-1, -2)
        Tinv_H = T_inv_all.conj().transpose(-1, -2)
        Ue_H = U_err_all.conj().transpose(-1, -2)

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
        gM_t = g_M * L_causal.conj()
        gLS_t = g_LS * L_strict.conj()

        dBa_write = ((gM_t.conj() * QKh_all) + (gLS_t.conj() * KKh_all)).real.sum(-2) + ((lam_end * U_err_all) * K_GS_all.conj()).real.sum(-1)
        g_QKh = gM_t * ba_row
        g_KKh = gLS_t * ba_row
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
        dEta_clock = (nu_h.view(1, Hs, 1, 1) * rev_cg).real

        if coupled_clock:
            dBeta_raw = ((dBa_write + dEta_clock) * (ba * (1.0 - ba))).reshape(B, Hs, W)
            dEta_raw = None
        else:
            dBeta_raw = (dBa_write * (ba * (1.0 - ba))).reshape(B, Hs, W)
            dEta_raw = (dEta_clock * (ea * (1.0 - ea))).reshape(B, Hs, W)

        # Intra-window pre-activation sensitivities wrt `Wq, Wk, Wv, Wphs`:
        dQr = (dQa.conj() * rot).real
        dK_real = (dKa.conj() * rot).real
        dphs_intra = ((dQa.conj() * (1j * Qw) + dKa.conj() * (1j * Kw)).real) * dphi_dz
        dVr = dVa.real
        dtK = (dK_real - uK * (dK_real * uK).sum(-1, keepdim=True)) / nK
        dKr_raw = dtK * (1.0 - tK * tK)

        dWq_intra = t.einsum("bhld,blp->hdp", dQr, xw_cont).reshape(d_head, d_in)
        dWk_intra = t.einsum("bhld,blp->hdp", dKr_raw, xw_cont).reshape(d_head, d_in)
        dWv_intra = t.einsum("bhld,blp->hdp", dVr, xw_cont).reshape(d_head, d_in)
        dWphs_intra = t.einsum("bhld,blp->hdp", dphs_intra, xw_cont).reshape(d_head, d_in)

        for m_name, dW_in in (("Wq", dWq_intra), ("Wk", dWk_intra), ("Wv", dWv_intra), ("Wphs", dWphs_intra)):
            g_in = grad_3d_screened_gravity_from_dW(dW_in, **p3d[m_name])
            for k_p in g_in:
                tot_3d[m_name][k_p] += g_in[k_p]

        # Window-Fused Propagators & Direct 3D-Manifold-Space Cross-Window Forward RTRL:
        G_L = t.matmul(U_L_c, GS_0)  # (B, Hs, m_L, dk_j)
        w_all = lam_end * ba_col
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)
        M_decay = t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)
        A_all = lam_C * eye_dk.view(1, 1, 1, dk, dk) - M_decay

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
        W_eff_prop = t.matmul(W_eff, A_after_t)  # (B, Hs, n_c, C, dk_j)

        # 1) `Wv` Direct 3D-Manifold RTRL (`Omega_v[b, h, t, m_L, a, j] = U_L[b, h, m_L, a] * W_eff_prop[b, h, t, j]`):
        Omega_v = U_L_c.unsqueeze(2).unsqueeze(-1) * W_eff_prop.reshape(B, Hs, W, 1, 1, dk)
        gWv_cr_3d = readout_and_advance_3d_manifold_rtrl_trace(G_L, A_suf, Omega_v, xw_cont, p3d["Wv"], tr_Wv)
        for k_p in gWv_cr_3d:
            tot_3d["Wv"][k_p] += gWv_cr_3d[k_p]

        # 2) `Wk` & `Wphs` Direct 3D-Manifold RTRL:
        S_tilde_prev = t.matmul(U_L_c.unsqueeze(2), S_prev_all)
        U_tilde_err = t.matmul(U_err_all, U_L_c.transpose(-1, -2).unsqueeze(2))
        Ls_beta = L_strict * ba_row
        P_all = lam_pow1.unsqueeze(-1) * S_tilde_prev.unsqueeze(3) + t.matmul(
            Ls_beta, (U_tilde_err.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)
        ).view(B, Hs, n_c, C, dk, dk)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)).view(B, Hs, n_c, C, dk, dk)
        A_t_to_win = t.matmul(lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut, A_after_t.unsqueeze(3))
        R_prop = ba_col.unsqueeze(-1) * A_t_to_win

        Phi_plus = -P_all.unsqueeze(-1) * W_eff_prop.unsqueeze(4).unsqueeze(4)
        Phi_minus = U_tilde_err.unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(4)
        rho = rot.reshape(B, Hs, n_c, C, 1, dk, 1)
        Psi = rho * Phi_plus + rho.conj() * Phi_minus
        sa7 = ((1.0 - tK * tK) / nK).reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)
        uK7 = uK.reshape(B, Hs, n_c, C, dk).to(cdtype)
        uPsi = (Psi * uK7.unsqueeze(4).unsqueeze(-1)).sum(dim=-2, keepdim=True)
        Omega_k = (sa7 * (Psi - uPsi * uK7.unsqueeze(4).unsqueeze(-1))).reshape(B, Hs, W, dk, dk, dk)

        gWk_cr_3d = readout_and_advance_3d_manifold_rtrl_trace(G_L, A_suf, Omega_k, xw_cont, p3d["Wk"], tr_Wk)
        for k_p in gWk_cr_3d:
            tot_3d["Wk"][k_p] += gWk_cr_3d[k_p]

        Kc_e = Ka.unsqueeze(4).unsqueeze(-1)
        Omega_phs = ((1j * Kc_e * Phi_plus - 1j * Kc_e.conj() * Phi_minus) * dphi_dz.reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)).reshape(B, Hs, W, dk, dk, dk)
        gWphs_cr_3d = readout_and_advance_3d_manifold_rtrl_trace(G_L, A_suf, Omega_phs, xw_cont, p3d["Wphs"], tr_Wphs)
        for k_p in gWphs_cr_3d:
            tot_3d["Wphs"][k_p] += gWphs_cr_3d[k_p]

        # 3) Gate & Clock RTRL:
        tot_dense["Wb"] += t.einsum("bhl,blp->hp", dBeta_raw, xw_gate) + t.einsum("bhmj,bhmpj->hp", G_L.conj(), EWb).real
        tot_dense["bb"] += dBeta_raw.sum((0, 2)) + (G_L.conj() * Ebb).real.sum((0, -1, -2))
        if not coupled_clock:
            tot_dense["We"] += t.einsum("bhl,blp->hp", dEta_raw, xw_gate) + t.einsum("bhmj,bhmpj->hp", G_L.conj(), EWe).real
            tot_dense["be"] += dEta_raw.sum((0, 2)) + (G_L.conj() * Ebe).real.sum((0, -1, -2))

        q_beta_prop = t.matmul(lam_end * Ka_c - t.matmul((L_strict * KKh_all).transpose(-1, -2), W_eff), A_after_t)
        Inj_write = U_tilde_err.unsqueeze(-1) * q_beta_prop.unsqueeze(-2)
        Pk = (P_all * Ka.unsqueeze(-2)).sum(-1, keepdim=True)
        Inj_clock = nu_h.view(1, Hs, 1, 1, 1, 1) * t.matmul(P_all - ba_col.unsqueeze(-1) * Pk * Ka_c.unsqueeze(-2), A_t_to_win)
        dba = (ba * (1.0 - ba)).unsqueeze(-1).unsqueeze(-1).to(cdtype)
        Om_b = dba * (Inj_write + Inj_clock) if coupled_clock else dba * Inj_write

        def _adv_gate(EW_p, Eb_p, Om_g):
            Om_r = t.view_as_real(Om_g.reshape(B, Hs, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs * dk * dk * 2)
            dEW = t.view_as_complex(t.bmm(xw_gate.transpose(1, 2), Om_r).view(B, d_in, Hs, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
            return (
                t.matmul(EW_p.reshape(B, Hs, dk * d_in, dk), A_suf).view(B, Hs, dk, d_in, dk) + dEW,
                t.matmul(Eb_p, A_suf) + Om_g.reshape(B, Hs, W, dk, dk).sum(2),
            )

        EWb, Ebb = _adv_gate(EWb, Ebb, Om_b)
        if not coupled_clock:
            dea = (ea * (1.0 - ea)).unsqueeze(-1).unsqueeze(-1).to(cdtype)
            EWe, Ebe = _adv_gate(EWe, Ebe, dea * Inj_clock)

    y_rtrl = t.cat(y_wins, dim=1)

    # --- B) 100% FP64 Step-by-Step Autograd BPTT Ground Truth ---
    t.set_grad_enabled(True)
    ag_3d = {m_name: {k: v.clone().requires_grad_(True) for k, v in p3d[m_name].items()} for m_name in p3d}
    ag_dense = {
        "Wphi": Wphi.clone().requires_grad_(True),
        "bphi": bphi.clone().requires_grad_(True),
        "Wb": Wb.clone().requires_grad_(True),
        "bb": bb.clone().requires_grad_(True),
    }
    if not coupled_clock:
        ag_dense["We"] = We.clone().requires_grad_(True)
        ag_dense["be"] = be.clone().requires_grad_(True)

    Wq_a = materialize_3d_screened_gravity_W(**ag_3d["Wq"])
    Wk_a = materialize_3d_screened_gravity_W(**ag_3d["Wk"])
    Wv_a = materialize_3d_screened_gravity_W(**ag_3d["Wv"])
    Wphs_a = materialize_3d_screened_gravity_W(**ag_3d["Wphs"])

    Qr_a = F.linear(xc_all, Wq_a).view(B, total_L, Hs, dk).transpose(1, 2)
    Kr_a = F.linear(xc_all, Wk_a).view(B, total_L, Hs, dk).transpose(1, 2)
    Vr_a = F.linear(xc_all, Wv_a).view(B, total_L, Hs, dk).transpose(1, 2)
    tK_a = t.tanh(Kr_a)
    K_real_a = tK_a / tK_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ba_a = t.sigmoid(F.linear(x_all, ag_dense["Wb"], ag_dense["bb"])).transpose(1, 2)
    ea_a = ba_a if coupled_clock else t.sigmoid(F.linear(x_all, ag_dense["We"], ag_dense["be"])).transpose(1, 2)

    phi_a = phi_bound * t.tanh(F.linear(xc_all, Wphs_a).view(B, total_L, Hs, dk).transpose(1, 2))
    rot_a = t.polar(t.ones_like(phi_a), phi_a)
    Ka_a = K_real_a.to(cdtype) * rot_a
    Qa_a = Qr_a.to(cdtype) * rot_a
    Va_a = Vr_a.to(cdtype)
    phir_a = phi_bound * t.tanh(F.linear(xc_all, ag_dense["Wphi"], ag_dense["bphi"]).view(B, total_L, Hs, dk).transpose(1, 2))
    rotr_a = t.polar(t.ones_like(phir_a), -phir_a)

    S_a = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    rs_a = []
    for s_idx in range(total_L):
        lam_s = t.exp(nu_h.view(1, Hs, 1, 1) * ea_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1))
        ks = Ka_a[:, :, s_idx]
        vs = Va_a[:, :, s_idx]
        qs = Qa_a[:, :, s_idx]
        bs = ba_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1)
        S_pre = lam_s * S_a
        u_s = vs - t.matmul(S_pre, ks.unsqueeze(-1)).squeeze(-1)
        S_a = S_pre + bs * (u_s.unsqueeze(-1) * ks.conj().unsqueeze(-2))
        rs_a.append(t.matmul(S_a, qs.unsqueeze(-1)).squeeze(-1))
    R_ag = t.stack(rs_a, dim=2)
    y_ag = (R_ag * rotr_a).real.transpose(1, 2).reshape(B, total_L, d_head)
    ((y_ag * dy_all).sum()).backward()
    t.set_grad_enabled(False)

    y_err = float((y_rtrl - y_ag.detach()).abs().max().item())
    errs_3d = {}
    for m_name in ag_3d:
        for k_p, v_ag in ag_3d[m_name].items():
            errs_3d[f"{m_name}.{k_p}"] = float((tot_3d[m_name][k_p] - v_ag.grad.detach()).abs().max().item())
    errs_dense = {k: float((tot_dense[k] - ag_dense[k].grad.detach()).abs().max().item()) for k in ag_dense}

    max_3d_err = max(errs_3d.values())
    max_all_err = max(max_3d_err, max(errs_dense.values()))
    assert y_err < 1e-13 and max_all_err < 1e-13, f"Theorem R29-1A FP64 mismatch: y={y_err}, max={max_all_err}, errs_3d={errs_3d}"
    return {
        "forward_y_max_abs_err_fp64": y_err,
        "max_3d_param_grad_abs_err_fp64": max_3d_err,
        "max_all_param_grad_abs_err_fp64": max_all_err,
        "per_3d_param_max_abs_err_fp64": errs_3d,
        "per_aux_param_max_abs_err_fp64": errs_dense,
    }


# ======================================================================================
# 6. FP64 Exactness Proof for Theorem R29-1B (Matrix-Free Anchor-Space RTRL vs BPTT)
# ======================================================================================
def init_anchor_space_rtrl_trace(
    B: int, Hs: int, m_L: int, dk: int, k_L: int, k_R: int, d_out: int, d_in: int, cdtype: t.dtype, device: t.device, is_linear_v: bool = False
) -> dict[str, t.Tensor]:
    """
    Matrix-Free Anchor-Space Forward RTRL state (`NEVER` materializes `W` or `d_out x d_in` RTRL traces!):
      - For `Wv` (`is_linear_v=True`):
          * `Z_anc` of shape `(B, Hs, k_R, dk)` (`d_in / k_R` = `8x..16x` deterministic reduction!)
          * `Z_g1, Z_g2` of shape `(B, d_max, dk)` (`1D` geodesic ridge traces!)
      - For `Wk` / `Wphs` (`is_linear_v=False`):
          * `E_P` of shape `(B, Hs, m_L, k_L, k_R, dk)` (exact in `(k_L x k_R)` anchor space!)
          * `E_g1, E_g2` of shape `(B, d_max, m_L, dk)` (exact `1D` geodesic ridge traces!)
    """
    d_max = max(d_out, d_in)
    if is_linear_v:
        return {
            "Z_anc": t.zeros(B, Hs, k_R, dk, dtype=cdtype, device=device),
            "Z_g1": t.zeros(B, d_max, dk, dtype=cdtype, device=device),
            "Z_g2": t.zeros(B, d_max, dk, dtype=cdtype, device=device),
        }
    return {
        "E_P": t.zeros(B, Hs, m_L, k_L, k_R, dk, dtype=cdtype, device=device),
        "E_g1": t.zeros(B, d_max, m_L, dk, dtype=cdtype, device=device),
        "E_g2": t.zeros(B, d_max, m_L, dk, dtype=cdtype, device=device),
    }


def readout_and_advance_anchor_v_rtrl(
    GS_0: t.Tensor,                # (B, Hs, dk_a, dk_j)
    A_suf: t.Tensor,               # (B, Hs, dk_j, dk_j2)
    W_eff_prop: t.Tensor,          # (B, Hs, L, dk_j)
    x_seq: t.Tensor,               # (B, L, d_in) real
    x_anc: t.Tensor,               # (B, L, k_R) real
    G_L: t.Tensor,                 # (d_out, k_L) real
    d_in: int,
    tr_v: dict[str, t.Tensor],
) -> dict[str, t.Tensor]:
    """Matrix-free cross-window readout & advance for `Wv(P, g1, g2) = G_L P G_R^T + Ridge(g1, g2)` (`0` `d_out x d_in` matrix!)."""
    is_cplx = GS_0.is_complex()
    B, Hs, dk, _ = GS_0.shape
    L, k_R = x_anc.shape[1], x_anc.shape[2]
    d_out = Hs * dk

    # 1) Cross-window readout wrt `(P, g1, g2)`:
    Z_anc_p = tr_v["Z_anc"]  # (B, Hs, k_R, dk_j)
    # M_v[h, a, v] = sum_{b, j} Re(GS_0[b, h, a, j] * conj(Z_anc_p[b, h, v, j])) -> (Hs*dk, k_R)
    if is_cplx:
        M_v = t.matmul(GS_0, Z_anc_p.conj().transpose(-1, -2)).real.sum(dim=0).reshape(d_out, k_R)
    else:
        M_v = t.matmul(GS_0, Z_anc_p.transpose(-1, -2)).sum(dim=0).reshape(d_out, k_R)
    gP = G_L.T @ M_v  # (k_L, k_R) — ZERO `d_out x d_in` matrix!

    if d_out >= d_in:
        GS_flat = GS_0.reshape(B, d_out, dk)
        if is_cplx:
            gg1 = (GS_flat.conj() * tr_v["Z_g1"]).real.sum(dim=(0, -1))
            gg2 = (GS_flat.conj() * tr_v["Z_g2"]).real.sum(dim=(0, -1))
        else:
            gg1 = (GS_flat * tr_v["Z_g1"]).sum(dim=(0, -1))
            gg2 = (GS_flat * tr_v["Z_g2"]).sum(dim=(0, -1))
    else:
        idx_j = t.arange(d_in, device=GS_0.device)
        i1 = idx_j % d_out
        i2 = (idx_j + 1) % d_out
        GS_flat = GS_0.reshape(B, d_out, dk)
        if is_cplx:
            gg1 = (GS_flat[:, i1, :].conj() * tr_v["Z_g1"]).real.sum(dim=(0, -1))
            gg2 = (GS_flat[:, i2, :].conj() * tr_v["Z_g2"]).real.sum(dim=(0, -1))
        else:
            gg1 = (GS_flat[:, i1, :] * tr_v["Z_g1"]).sum(dim=(0, -1))
            gg2 = (GS_flat[:, i2, :] * tr_v["Z_g2"]).sum(dim=(0, -1))

    # 2) Advance `Z_anc` (`k_R x dk`) and `Z_g1, Z_g2`:
    xc_anc = x_anc.to(GS_0.dtype)
    dZ_anc = t.einsum("blv,bhlj->bhvj", xc_anc, W_eff_prop)
    tr_v["Z_anc"] = t.matmul(Z_anc_p, A_suf) + dZ_anc

    xc_in = x_seq.to(GS_0.dtype)
    if d_out >= d_in:
        idx_i = t.arange(d_out, device=GS_0.device)
        j1 = idx_i % d_in
        j2 = (idx_i - 1) % d_in
        x1 = xc_in[:, :, j1].view(B, L, Hs, dk)
        x2 = xc_in[:, :, j2].view(B, L, Hs, dk)
        dZ_g1 = t.einsum("blha,bhlj->bhaj", x1, W_eff_prop).reshape(B, d_out, dk)
        dZ_g2 = t.einsum("blha,bhlj->bhaj", x2, W_eff_prop).reshape(B, d_out, dk)
        tr_v["Z_g1"] = t.matmul(tr_v["Z_g1"].view(B, Hs, dk, dk), A_suf).reshape(B, d_out, dk) + dZ_g1
        tr_v["Z_g2"] = t.matmul(tr_v["Z_g2"].view(B, Hs, dk, dk), A_suf).reshape(B, d_out, dk) + dZ_g2
    else:
        idx_j = t.arange(d_in, device=GS_0.device)
        i1 = idx_j % d_out
        i2 = (idx_j + 1) % d_out
        h1, h2 = i1 // dk, i2 // dk
        dZ_g1 = t.einsum("blp,bplj->bpj", xc_in, W_eff_prop[:, h1, :, :])
        dZ_g2 = t.einsum("blp,bplj->bpj", xc_in, W_eff_prop[:, h2, :, :])
        tr_v["Z_g1"] = t.einsum("bpq,bpqj->bpj", tr_v["Z_g1"], A_suf[:, h1, :, :]) + dZ_g1
        tr_v["Z_g2"] = t.einsum("bpq,bpqj->bpj", tr_v["Z_g2"], A_suf[:, h2, :, :]) + dZ_g2

    return {"P": gP, "g1": gg1, "g2": gg2}


def readout_and_advance_anchor_k_or_phs_rtrl(
    G_L_state: t.Tensor,           # (B, Hs, m_L, dk_j)
    A_suf: t.Tensor,               # (B, Hs, dk_j, dk_j2)
    Omega_seq: t.Tensor,           # (B, Hs, L, m_L, dk_a, dk_j)
    x_seq: t.Tensor,               # (B, L, d_in) real
    x_anc: t.Tensor,               # (B, L, k_R) real
    G_L_basis: t.Tensor,           # (d_out, k_L) real
    d_in: int,
    tr_k: dict[str, t.Tensor],
) -> dict[str, t.Tensor]:
    """
    Matrix-free Anchor-Space Forward RTRL readout & advance for `Wk(P, g1, g2)` or `Wphs(P, g1, g2)`:
    Contracts `Omega_seq` directly with `G_L_basis` (`k_L`) on output axis `a` and `x_anc` (`k_R`) on input axis `v`!
    """
    is_cplx = G_L_state.is_complex()
    B, Hs, L, m_L, dk, _ = Omega_seq.shape
    d_out, k_L = G_L_basis.shape
    k_R = x_anc.shape[2]
    GLs_c = G_L_state.conj() if is_cplx else G_L_state

    # 1) Cross-window readout wrt `(P, g1, g2)`:
    if is_cplx:
        gP = t.einsum("bhmj,bhmuvj->uv", GLs_c, tr_k["E_P"]).real
    else:
        gP = t.einsum("bhmj,bhmuvj->uv", GLs_c, tr_k["E_P"])

    if d_out >= d_in:
        Eg1_h = tr_k["E_g1"].view(B, Hs, dk, m_L, dk)
        Eg2_h = tr_k["E_g2"].view(B, Hs, dk, m_L, dk)
        if is_cplx:
            gg1 = t.einsum("bhmj,bhamj->ha", GLs_c, Eg1_h).real.reshape(d_out)
            gg2 = t.einsum("bhmj,bhamj->ha", GLs_c, Eg2_h).real.reshape(d_out)
        else:
            gg1 = t.einsum("bhmj,bhamj->ha", GLs_c, Eg1_h).reshape(d_out)
            gg2 = t.einsum("bhmj,bhamj->ha", GLs_c, Eg2_h).reshape(d_out)
    else:
        idx_j = t.arange(d_in, device=G_L_state.device)
        h1 = (idx_j % d_out) // dk
        h2 = ((idx_j + 1) % d_out) // dk
        if is_cplx:
            gg1 = (GLs_c[:, h1, :, :] * tr_k["E_g1"]).real.sum(dim=(0, -1, -2))
            gg2 = (GLs_c[:, h2, :, :] * tr_k["E_g2"]).real.sum(dim=(0, -1, -2))
        else:
            gg1 = (GLs_c[:, h1, :, :] * tr_k["E_g1"]).sum(dim=(0, -1, -2))
            gg2 = (GLs_c[:, h2, :, :] * tr_k["E_g2"]).sum(dim=(0, -1, -2))

    # 2) Advance `E_P` in `(k_L x k_R)` anchor space (`0` `d_out x d_in` matrix!):
    GL_h = G_L_basis.view(Hs, dk, k_L).to(Omega_seq.dtype)     # (Hs, dk_a, k_L)
    xc_anc = x_anc.to(Omega_seq.dtype)                         # (B, L, k_R)
    Om_u = t.einsum("bhlmaj,hau->bhlmuj", Omega_seq, GL_h)     # (B, Hs, L, m_L, k_L, dk_j)
    dE_P = t.einsum("bhlmuj,blv->bhmuvj", Om_u, xc_anc)        # (B, Hs, m_L, k_L, k_R, dk_j)
    tr_k["E_P"] = t.matmul(tr_k["E_P"].reshape(B, Hs, m_L * k_L * k_R, dk), A_suf).view(B, Hs, m_L, k_L, k_R, dk) + dE_P

    # 3) Advance `1D` Geodesic Ridge traces `E_g1, E_g2`:
    xc_in = x_seq.to(Omega_seq.dtype)
    if d_out >= d_in:
        idx_i = t.arange(d_out, device=G_L_state.device)
        j1 = idx_i % d_in
        j2 = (idx_i - 1) % d_in
        x1 = xc_in[:, :, j1].view(B, L, Hs, dk)
        x2 = xc_in[:, :, j2].view(B, L, Hs, dk)
        dEg1 = t.einsum("blha,bhlmaj->bhamj", x1, Omega_seq).reshape(B, d_out, m_L, dk)
        dEg2 = t.einsum("blha,bhlmaj->bhamj", x2, Omega_seq).reshape(B, d_out, m_L, dk)
        tr_k["E_g1"] = t.matmul(tr_k["E_g1"].view(B, Hs, dk * m_L, dk), A_suf).reshape(B, d_out, m_L, dk) + dEg1
        tr_k["E_g2"] = t.matmul(tr_k["E_g2"].view(B, Hs, dk * m_L, dk), A_suf).reshape(B, d_out, m_L, dk) + dEg2
    else:
        idx_j = t.arange(d_in, device=G_L_state.device)
        i1 = idx_j % d_out
        i2 = (idx_j + 1) % d_out
        h1, a1 = i1 // dk, i1 % dk
        h2, a2 = i2 // dk, i2 % dk
        Om_flat = Omega_seq.permute(0, 2, 1, 4, 3, 5).reshape(B, L, d_out, m_L, dk)
        dEg1 = t.einsum("blp,blpmj->bpmj", xc_in, Om_flat[:, :, i1, :, :])
        dEg2 = t.einsum("blp,blpmj->bpmj", xc_in, Om_flat[:, :, i2, :, :])
        tr_k["E_g1"] = t.einsum("bpmq,bpqj->bpmj", tr_k["E_g1"], A_suf[:, h1, :, :]) + dEg1
        tr_k["E_g2"] = t.einsum("bpmq,bpqj->bpmj", tr_k["E_g2"], A_suf[:, h2, :, :]) + dEg2

    return {"P": gP, "g1": gg1, "g2": gg2}


def verify_theorem_r29_1b_anchor_rtrl_fp64(
    device: t.device, d_in: int = 24, coupled_clock: bool = True
) -> dict:
    """
    Verifies **Matrix-Free Anchor-Space Forward RTRL (`Theorem R29-1B`, `0%` Autograd)** against
    `100%` FP64 step-by-step Autograd BPTT across `2` windows x `4` chunks = `128` steps:
      - Tests BOTH Square (`d_head = 24, d_in = 24`) AND Rectangular (`d_head = 24, d_in = 17` and `d_head = 16, d_in = 23` -> `d_out < d_in`!)
      - NEVER materializes `W` in forward, intra-window backward, OR cross-window Forward RTRL!
    """
    is_sub = (d_in > 20 and d_in != 24)
    Hs = 2 if is_sub else 3
    dk = 8
    d_head = Hs * dk  # 24 (when d_in in {24, 17}) or 16 (when d_in == 23 -> tests d_out < d_in!)
    k_L = min(d_head, 7)
    k_R = min(d_in, 6)
    seed = 2960 + d_in * 3 + (1 if coupled_clock else 2)
    t.manual_seed(seed)

    B, C, n_c = 2, 16, 4
    W = C * n_c
    total_L = 2 * W
    phi_bound = 4.0 * math.pi / 9.0
    cdtype = t.complex128

    t.set_grad_enabled(False)
    G_L_b, _ = build_discrete_green_propagator(d_head, k_L, device=device, dtype=t.float64)
    G_R_b, _ = build_discrete_green_propagator(d_in, k_R, device=device, dtype=t.float64)

    p1b = {
        "Wq": init_elastic_green_ridge_params(d_head, d_in, k_L, k_R, seed + 11, device, t.float64, target_std=0.22),
        "Wk": init_elastic_green_ridge_params(d_head, d_in, k_L, k_R, seed + 22, device, t.float64, target_std=0.22),
        "Wv": init_elastic_green_ridge_params(d_head, d_in, k_L, k_R, seed + 33, device, t.float64, target_std=0.22),
        "Wphs": init_elastic_green_ridge_params(d_head, d_in, k_L, k_R, seed + 44, device, t.float64, target_std=0.22),
    }
    Wphi = t.randn(d_head, d_in, dtype=t.float64, device=device) * 0.22
    bphi = t.linspace(-0.5, 0.5, d_head, dtype=t.float64, device=device)
    Wb = t.randn(Hs, d_in, dtype=t.float64, device=device) * 0.25
    bb = t.linspace(-1.2, -2.4, Hs, dtype=t.float64, device=device)
    nu_h = t.complex(
        t.linspace(-0.08, -0.015, Hs, dtype=t.float64, device=device),
        t.linspace(0.24, -0.14, Hs, dtype=t.float64, device=device),
    )

    x_raw = t.randn(B, total_L, d_in - 1, dtype=t.float64, device=device) * 0.65
    s_ch = F.relu(x_raw.norm(dim=-1, keepdim=True) - 2.2)
    x_all = t.cat([x_raw, s_ch], dim=-1)
    dy_all = t.randn(B, total_L, d_head, dtype=t.float64, device=device) * 0.30

    adapter = V28.GateSeparatedSubtractiveAdapter(d_in, device=device, dtype=t.float64)
    xc_wins = [adapter.adapt_window(x_all[:, w_i * W : (w_i + 1) * W], update_ema=True) for w_i in range(2)]
    xc_all = t.cat(xc_wins, dim=1)

    # --- A) 0% Autograd Matrix-Free Anchor-Space Forward RTRL ---
    g_sk = t.Generator(device="cpu").manual_seed(seed + 99)
    U_L, _ = V28.sample_dual_hadamard_sketches(B, Hs, dk, m_L=dk, m_A=dk, device=device, dtype=t.float64, generator=g_sk)
    U_L_c = U_L.to(cdtype)
    S_cur = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tr_Wv = init_anchor_space_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, cdtype, device, is_linear_v=True)
    tr_Wk = init_anchor_space_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, cdtype, device, is_linear_v=False)
    tr_Wphs = init_anchor_space_rtrl_trace(B, Hs, dk, dk, k_L, k_R, d_head, d_in, cdtype, device, is_linear_v=False)
    EWb = t.zeros(B, Hs, dk, d_in, dk, dtype=cdtype, device=device)
    Ebb = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)

    tot_1b = {m_name: {k: t.zeros_like(v) for k, v in p1b[m_name].items()} for m_name in p1b}
    tot_aux = {"Wphi": t.zeros_like(Wphi), "bphi": t.zeros_like(bphi), "Wb": t.zeros_like(Wb), "bb": t.zeros_like(bb)}
    y_wins = []
    eye_dk = t.eye(dk, device=device, dtype=cdtype)

    for w_idx in range(2):
        xw_gate = x_all[:, w_idx * W : (w_idx + 1) * W]
        xw_cont = xc_wins[w_idx]
        dyw = dy_all[:, w_idx * W : (w_idx + 1) * W]

        # Matrix-free forward projections (`0` `d_head x d_in` weight matrix materialized!):
        Qr_f, x_anc = elastic_green_ridge_linear_fwd(xw_cont, G_L_b, G_R_b, p1b["Wq"]["P"], p1b["Wq"]["g1"], p1b["Wq"]["g2"])
        Kr_f, _ = elastic_green_ridge_linear_fwd(xw_cont, G_L_b, G_R_b, p1b["Wk"]["P"], p1b["Wk"]["g1"], p1b["Wk"]["g2"])
        Vr_f, _ = elastic_green_ridge_linear_fwd(xw_cont, G_L_b, G_R_b, p1b["Wv"]["P"], p1b["Wv"]["g1"], p1b["Wv"]["g2"])
        phs_f, _ = elastic_green_ridge_linear_fwd(xw_cont, G_L_b, G_R_b, p1b["Wphs"]["P"], p1b["Wphs"]["g1"], p1b["Wphs"]["g2"])

        Qr = Qr_f.view(B, W, Hs, dk).transpose(1, 2)
        Kr_raw = Kr_f.view(B, W, Hs, dk).transpose(1, 2)
        Vr = Vr_f.view(B, W, Hs, dk).transpose(1, 2)
        phs_raw = phs_f.view(B, W, Hs, dk).transpose(1, 2)

        tK = t.tanh(Kr_raw)
        nK = tK.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        uK = tK / nK
        ba_w = t.sigmoid(F.linear(xw_gate, Wb, bb)).transpose(1, 2)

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

        Rw, S_cur, cb = V27.causal_wy_event_clocked_fwd(Kw, Vw, Qw, ba_w, ba_w, nu_h, S_cur, chunk_size=C, return_cache=True)
        z_rot = Rw * rot_r
        yw = z_rot.real.transpose(1, 2).reshape(B, W, d_head)
        y_wins.append(yw)

        dy_h = dyw.view(B, W, Hs, dk).transpose(1, 2)
        G_R_out = dy_h.to(cdtype) * rot_r.conj()
        dphi_r = (dy_h * z_rot.imag) * dphir_dz
        tot_aux["Wphi"] += t.einsum("bhld,blp->hdp", dphi_r, xw_cont).reshape(d_head, d_in)
        tot_aux["bphi"] += dphi_r.sum(dim=(0, 2)).reshape(d_head)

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

        # Matrix-free intra-window parameter gradients `(gP_intra, gg1_intra, gg2_intra)` (`0` `d_head x d_in` matrix!):
        dQr_seq = (dQa.conj() * rot).real.transpose(1, 2).reshape(B, W, d_head)
        dK_real = (dKa.conj() * rot).real
        dtK = (dK_real - uK * (dK_real * uK).sum(-1, keepdim=True)) / nK
        dKr_seq = (dtK * (1.0 - tK * tK)).transpose(1, 2).reshape(B, W, d_head)
        dVr_seq = dVa.real.transpose(1, 2).reshape(B, W, d_head)
        dphs_seq = (((dQa.conj() * (1j * Qw) + dKa.conj() * (1j * Kw)).real) * dphi_dz).transpose(1, 2).reshape(B, W, d_head)

        x_anc2 = x_anc.reshape(-1, k_R)
        for m_name, dy_seq in (("Wq", dQr_seq), ("Wk", dKr_seq), ("Wv", dVr_seq), ("Wphs", dphs_seq)):
            dy_anc = dy_seq.reshape(-1, d_head) @ G_L_b  # (B*W, k_L)
            tot_1b[m_name]["P"] += dy_anc.T @ x_anc2     # (k_L, k_R)
            _, gg1_in, gg2_in = geodesic_ridge_bwd(dy_seq, xw_cont, p1b[m_name]["g1"], p1b[m_name]["g2"], d_head, d_in, need_dx=False)
            tot_1b[m_name]["g1"] += gg1_in
            tot_1b[m_name]["g2"] += gg2_in

        # Cross-window Matrix-Free Anchor-Space Forward RTRL:
        G_L_st = t.matmul(U_L_c, GS_0)
        w_all = lam_end * ba_col
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)
        M_decay = t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)
        A_all = lam_C * eye_dk.view(1, 1, 1, dk, dk) - M_decay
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
        W_eff_prop = t.matmul(W_eff, A_after_t).reshape(B, Hs, W, dk)

        gWv_cr = readout_and_advance_anchor_v_rtrl(GS_0, A_suf, W_eff_prop, xw_cont, x_anc, G_L_b, d_in, tr_Wv)
        for k_p in gWv_cr:
            tot_1b["Wv"][k_p] += gWv_cr[k_p]

        S_tilde_prev = t.matmul(U_L_c.unsqueeze(2), S_prev_all)
        U_tilde_err = t.matmul(U_err_all, U_L_c.transpose(-1, -2).unsqueeze(2))
        Ls_beta = L_strict * ba_row
        P_all = lam_pow1.unsqueeze(-1) * S_tilde_prev.unsqueeze(3) + t.matmul(
            Ls_beta, (U_tilde_err.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)
        ).view(B, Hs, n_c, C, dk, dk)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, n_c, C, dk * dk)).view(B, Hs, n_c, C, dk, dk)
        A_t_to_win = t.matmul(lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut, A_after_t.unsqueeze(3))
        R_prop = ba_col.unsqueeze(-1) * A_t_to_win

        Phi_plus = -P_all.unsqueeze(-1) * W_eff_prop.reshape(B, Hs, n_c, C, 1, 1, dk)
        Phi_minus = U_tilde_err.unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(4)
        rho = rot.reshape(B, Hs, n_c, C, 1, dk, 1)
        Psi = rho * Phi_plus + rho.conj() * Phi_minus
        sa7 = ((1.0 - tK * tK) / nK).reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)
        uK7 = uK.reshape(B, Hs, n_c, C, dk).to(cdtype)
        uPsi = (Psi * uK7.unsqueeze(4).unsqueeze(-1)).sum(dim=-2, keepdim=True)
        Omega_k = (sa7 * (Psi - uPsi * uK7.unsqueeze(4).unsqueeze(-1))).reshape(B, Hs, W, dk, dk, dk)

        gWk_cr = readout_and_advance_anchor_k_or_phs_rtrl(G_L_st, A_suf, Omega_k, xw_cont, x_anc, G_L_b, d_in, tr_Wk)
        for k_p in gWk_cr:
            tot_1b["Wk"][k_p] += gWk_cr[k_p]

        Kc_e = Ka.unsqueeze(4).unsqueeze(-1)
        Omega_phs = ((1j * Kc_e * Phi_plus - 1j * Kc_e.conj() * Phi_minus) * dphi_dz.reshape(B, Hs, n_c, C, 1, dk, 1).to(cdtype)).reshape(B, Hs, W, dk, dk, dk)
        gWphs_cr = readout_and_advance_anchor_k_or_phs_rtrl(G_L_st, A_suf, Omega_phs, xw_cont, x_anc, G_L_b, d_in, tr_Wphs)
        for k_p in gWphs_cr:
            tot_1b["Wphs"][k_p] += gWphs_cr[k_p]

        tot_aux["Wb"] += t.einsum("bhl,blp->hp", dBeta_raw, xw_gate) + t.einsum("bhmj,bhmpj->hp", G_L_st.conj(), EWb).real
        tot_aux["bb"] += dBeta_raw.sum((0, 2)) + (G_L_st.conj() * Ebb).real.sum((0, -1, -2))

        q_beta_prop = t.matmul(lam_end * Ka_c - t.matmul((L_strict * KKh_all).transpose(-1, -2), W_eff), A_after_t)
        Inj_write = U_tilde_err.unsqueeze(-1) * q_beta_prop.unsqueeze(-2)
        Pk = (P_all * Ka.unsqueeze(-2)).sum(-1, keepdim=True)
        Inj_clock = nu_h.view(1, Hs, 1, 1, 1, 1) * t.matmul(P_all - ba_col.unsqueeze(-1) * Pk * Ka_c.unsqueeze(-2), A_t_to_win)
        Om_b = (ba * (1.0 - ba)).unsqueeze(-1).unsqueeze(-1).to(cdtype) * (Inj_write + Inj_clock)
        Om_r = t.view_as_real(Om_b.reshape(B, Hs, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs * dk * dk * 2)
        dEW = t.view_as_complex(t.bmm(xw_gate.transpose(1, 2), Om_r).view(B, d_in, Hs, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        EWb = t.matmul(EWb.reshape(B, Hs, dk * d_in, dk), A_suf).view(B, Hs, dk, d_in, dk) + dEW
        Ebb = t.matmul(Ebb, A_suf) + Om_b.reshape(B, Hs, W, dk, dk).sum(2)

    y_rtrl = t.cat(y_wins, dim=1)

    # --- B) 100% FP64 Step-by-Step Autograd BPTT Ground Truth ---
    t.set_grad_enabled(True)
    ag_1b = {m_name: {k: v.clone().requires_grad_(True) for k, v in p1b[m_name].items()} for m_name in p1b}
    ag_aux = {
        "Wphi": Wphi.clone().requires_grad_(True),
        "bphi": bphi.clone().requires_grad_(True),
        "Wb": Wb.clone().requires_grad_(True),
        "bb": bb.clone().requires_grad_(True),
    }

    Qr_af, _ = elastic_green_ridge_linear_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wq"]["P"], ag_1b["Wq"]["g1"], ag_1b["Wq"]["g2"])
    Kr_af, _ = elastic_green_ridge_linear_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wk"]["P"], ag_1b["Wk"]["g1"], ag_1b["Wk"]["g2"])
    Vr_af, _ = elastic_green_ridge_linear_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wv"]["P"], ag_1b["Wv"]["g1"], ag_1b["Wv"]["g2"])
    phs_af, _ = elastic_green_ridge_linear_fwd(xc_all, G_L_b, G_R_b, ag_1b["Wphs"]["P"], ag_1b["Wphs"]["g1"], ag_1b["Wphs"]["g2"])

    Qr_a = Qr_af.view(B, total_L, Hs, dk).transpose(1, 2)
    Kr_a = Kr_af.view(B, total_L, Hs, dk).transpose(1, 2)
    Vr_a = Vr_af.view(B, total_L, Hs, dk).transpose(1, 2)
    tK_a = t.tanh(Kr_a)
    K_real_a = tK_a / tK_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    ba_a = t.sigmoid(F.linear(x_all, ag_aux["Wb"], ag_aux["bb"])).transpose(1, 2)

    phi_a = phi_bound * t.tanh(phs_af.view(B, total_L, Hs, dk).transpose(1, 2))
    rot_a = t.polar(t.ones_like(phi_a), phi_a)
    Ka_a = K_real_a.to(cdtype) * rot_a
    Qa_a = Qr_a.to(cdtype) * rot_a
    Va_a = Vr_a.to(cdtype)
    phir_a = phi_bound * t.tanh(F.linear(xc_all, ag_aux["Wphi"], ag_aux["bphi"]).view(B, total_L, Hs, dk).transpose(1, 2))
    rotr_a = t.polar(t.ones_like(phir_a), -phir_a)

    S_a = t.zeros(B, Hs, dk, dk, dtype=cdtype, device=device)
    rs_a = []
    for s_idx in range(total_L):
        lam_s = t.exp(nu_h.view(1, Hs, 1, 1) * ba_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1))
        ks = Ka_a[:, :, s_idx]
        vs = Va_a[:, :, s_idx]
        qs = Qa_a[:, :, s_idx]
        bs = ba_a[:, :, s_idx].to(cdtype).view(B, Hs, 1, 1)
        S_pre = lam_s * S_a
        u_s = vs - t.matmul(S_pre, ks.unsqueeze(-1)).squeeze(-1)
        S_a = S_pre + bs * (u_s.unsqueeze(-1) * ks.conj().unsqueeze(-2))
        rs_a.append(t.matmul(S_a, qs.unsqueeze(-1)).squeeze(-1))
    R_ag = t.stack(rs_a, dim=2)
    y_ag = (R_ag * rotr_a).real.transpose(1, 2).reshape(B, total_L, d_head)
    ((y_ag * dy_all).sum()).backward()
    t.set_grad_enabled(False)

    y_err = float((y_rtrl - y_ag.detach()).abs().max().item())
    errs_1b = {}
    for m_name in ag_1b:
        for k_p, v_ag in ag_1b[m_name].items():
            errs_1b[f"{m_name}.{k_p}"] = float((tot_1b[m_name][k_p] - v_ag.grad.detach()).abs().max().item())
    errs_aux = {k: float((tot_aux[k] - ag_aux[k].grad.detach()).abs().max().item()) for k in ag_aux}

    max_1b_err = max(errs_1b.values())
    max_all_err = max(max_1b_err, max(errs_aux.values()))
    assert y_err < 1e-13 and max_all_err < 1e-13, f"Theorem R29-1B FP64 mismatch: y={y_err}, max={max_all_err}, errs={errs_1b}"
    return {
        "shape_tested": f"d_out={d_head} x d_in={d_in} (anchor k_L={k_L} x k_R={k_R})",
        "forward_y_max_abs_err_fp64": y_err,
        "max_anchor_ridge_param_grad_abs_err_fp64": max_1b_err,
        "max_all_param_grad_abs_err_fp64": max_all_err,
        "per_anchor_ridge_param_max_abs_err_fp64": errs_1b,
        "per_aux_param_max_abs_err_fp64": errs_aux,
    }


def main():
    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    gpu_name = t.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[R29 FP64 VERIFY START] device={device} ({gpu_name})", flush=True)

    gate0 = verify_gate0_naive_pairwise_3d_gravity_fp64(device=device, d=64, n_steps=50)
    print(
        f"[GATE-0 FALSIFIED] d=64 (N=4096): N^2/d^2 = {gate0['theoretical_pair_to_matvec_ratio_d64']}x | "
        f"RTX 5080 FP64 time ratio vs matvec = {gate0['rtx5080_fp64_step_ms']['measured_time_ratio_vs_matvec']}x | "
        f"erank collapse: {gate0['gravitational_collapse_50steps']['initial_erank']} -> "
        f"{gate0['gravitational_collapse_50steps']['step50_erank']}",
        flush=True,
    )

    rank_audit = verify_equal_param_rank_preservation_fp64(device=device)
    r8 = rank_audit["compression_8x_d64x64"]
    print(
        f"[EQUAL-PARAM ~8x RANK AUDIT (64x64)] Flat_LoRA(r=4, {r8['Flat_LoRA_r4']['num_params']}p): "
        f"rank={r8['Flat_LoRA_r4']['matrix_rank_fp64']}, erank={r8['Flat_LoRA_r4']['erank_fp64']} | "
        f"R29-1A(3D-Grav, {r8['R29_1A_3D_ScreenedGravity_M1']['num_params']}p): "
        f"rank={r8['R29_1A_3D_ScreenedGravity_M1']['matrix_rank_fp64']}, erank={r8['R29_1A_3D_ScreenedGravity_M1']['erank_fp64']} | "
        f"R29-1B(3D-GreenRidge, {r8['R29_1B_3D_ElasticGreenRidge_19x20_plus_2d']['num_params']}p): "
        f"rank={r8['R29_1B_3D_ElasticGreenRidge_19x20_plus_2d']['matrix_rank_fp64']}, erank={r8['R29_1B_3D_ElasticGreenRidge_19x20_plus_2d']['erank_fp64']}",
        flush=True,
    )

    r29_1a_coupled = verify_theorem_r29_1a_forward_rtrl_fp64(device=device, coupled_clock=True, use_subtractive_adapter=True)
    r29_1a_decoupled = verify_theorem_r29_1a_forward_rtrl_fp64(device=device, coupled_clock=False, use_subtractive_adapter=False)
    print(
        f"[THEOREM R29-1A FP64 EXACT] Coupled max_3d_grad_err = {r29_1a_coupled['max_3d_param_grad_abs_err_fp64']:.3e} | "
        f"Decoupled max_3d_grad_err = {r29_1a_decoupled['max_3d_param_grad_abs_err_fp64']:.3e}",
        flush=True,
    )

    r29_1b_square = verify_theorem_r29_1b_anchor_rtrl_fp64(device=device, d_in=24, coupled_clock=True)
    r29_1b_rect_tall = verify_theorem_r29_1b_anchor_rtrl_fp64(device=device, d_in=17, coupled_clock=True)
    r29_1b_rect_wide = verify_theorem_r29_1b_anchor_rtrl_fp64(device=device, d_in=23, coupled_clock=True)
    print(
        f"[THEOREM R29-1B FP64 EXACT] Square(24x24) max_err = {r29_1b_square['max_anchor_ridge_param_grad_abs_err_fp64']:.3e} | "
        f"Rect-Tall(24x17) max_err = {r29_1b_rect_tall['max_anchor_ridge_param_grad_abs_err_fp64']:.3e} | "
        f"Rect-Wide(16x23) max_err = {r29_1b_rect_wide['max_anchor_ridge_param_grad_abs_err_fp64']:.3e}",
        flush=True,
    )

    overall_max_err = max(
        r29_1a_coupled["max_all_param_grad_abs_err_fp64"],
        r29_1a_decoupled["max_all_param_grad_abs_err_fp64"],
        r29_1b_square["max_all_param_grad_abs_err_fp64"],
        r29_1b_rect_tall["max_all_param_grad_abs_err_fp64"],
        r29_1b_rect_wide["max_all_param_grad_abs_err_fp64"],
    )
    assert overall_max_err < 1e-13

    out = {
        "round": "R29_Camp8_Step1_FP64_Proofs",
        "device": gpu_name,
        "overall_max_rtrl_vs_autograd_bptt_abs_err_fp64": overall_max_err,
        "all_fp64_gates_passed_lt_1e13": bool(overall_max_err < 1e-13),
        "gate0_naive_pairwise_3d_gravity_falsification": gate0,
        "equal_budget_rank_and_erank_audit_fp64": rank_audit,
        "theorem_r29_1a_3d_screened_gravity_forward_rtrl_fp64": {
            "coupled_complex_with_subtractive_adapter": r29_1a_coupled,
            "decoupled_complex_raw_input": r29_1a_decoupled,
        },
        "theorem_r29_1b_3d_elastic_green_ridge_anchor_rtrl_fp64": {
            "square_24x24": r29_1b_square,
            "rectangular_tall_24x17": r29_1b_rect_tall,
            "rectangular_wide_16x23": r29_1b_rect_wide,
        },
    }
    out_path = Path(__file__).resolve().parent / "verify_r29_3d_tension_rtrl_fp64.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(f"=== [R29 FP64 PROOFS ALL PASSED: max_err = {overall_max_err:.3e} < 1e-13] Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
