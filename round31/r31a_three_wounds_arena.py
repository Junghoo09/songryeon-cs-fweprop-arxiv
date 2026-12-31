"""
SongRyeon Round 31A (Camp 10) — Three Structural Wounds Causal Arena (`RTX 5080`, 3 Locked Seeds `[101, 102, 103]`)
====================================================================================================================
Attacks all three structural limitations from `v3.6.0` Section 7 with `0%` Autograd online forward RTRL
(except `Stateful_TBPTT64` autograd control in `A-2`) and zero-confound adversarial controls:

  - **[Experiment A-1: `Regime II Delta = 16,384 (tw = 3,520)` `4x4` Dual-Sketch Subspace Prison Escape]**:
      Bit-identical `R28-A` 6-entity overwrite stream (`B = 64, W = 64`, seeds `101..103`):
        1.  `1_R28_Frozen_DualSketch_4x4`                       — `eps = 0.0` R28 baseline (`~18.0%`, `~242 MiB`)
        1b. `1b_Coherent_Frozen_DualSketch_4x4_ZeroConfound`    — `eps = 0.0` coherent shared frame (`zero-confound` control!)
        2.  `2_Naive_IID_Resampled_DualSketch_4x4`              — per-window i.i.d. Haar resampling + covariant projection
        3.  `3_R31_1_Adiabatic_Zeno_Stiefel_DualSketch_4x4`     — `Theorem R31-1` horizon-adiabatic Stiefel rotation +
                                                                  covariant parallel transport (`eps_A = 0.0015`, `~242 MiB`!)
        4.  `4_R28_Exact_FullRank_Reference`                    — `8x8` uncompressed full-rank reference (`~97.8%`, `~433 MiB`)

  - **[Experiment A-2: Hardcoded `2.6` Stripped! Iso-Norm (`||x_t||_2 === 3.0`) Adversarial `Regime II-IsoNorm`]**:
      Every background, query, and write token normalized strictly to `||x_t||_2 === 3.0` (`Delta = 1,024 & 4,096`,
      `13.75 x Delta` training cycles, seeds `101..103`):
        1.  `1_SongRyeon_R28_Hardcoded_RMS2p6_Gate`             — `relu(||x|| - 2.6) === 0.4` blind collapse check
        2.  `2_Stateful_TBPTT64_with_R31_2_BioHomeo_Gate`       — `Stateful TBPTT-64` given identical `R31-2` BioHomeo gate
        3.  `3_Selective_1D_SSM_Iso384_with_R31_2_BioHomeo_Gate`— `1D SSM RTRL (384 scalars)` given identical `R31-2` gate
        4.  `4_Frozen_Write_TTT_with_R31_2_BioHomeo_Gate`       — `Frozen-Write TTT` given identical `R31-2` gate
        5.  `5_SongRyeon_R31_2_BioHomeo_Exact`                  — `Theorem R31-2` zero-threshold (`theta_0=0, p*=0.02`)
                                                                  precision + Turrigiano homeostatic gate + Complex WY RTRL!

  - **[Experiment A-3: `d = 64` Equal `8.0x` Compression (`<= 1,536` QKV params) `1UBQ` Pin-Starvation Resolution]**:
      Bit-identical `R30-A1` `Regime II-RankStress` 8-entity + 45D nuisance stream (`Delta = 1,024 & 2,048`, seeds `101..103`):
        1.  `1_Physics_R29_1B_Flat1D_GreenRidge`                — `1,524`p (`380` 1D pins + `128` `(0,+1)` ridge)
        2.  `2_R30_6c_PinStarved_1UBQ_Allosteric_MWC`           — `1,536`p (`64` `1UBQ` pins + `192` `(0,+1,+4)` + `256` MWC)
        3a. `3a_R31_3_PinDominant_1UBQ_Helix04_Static`          — `1,524`p (`380` `1UBQ` pins + `128` `(0,+4)` alpha-helix ridge)
        3b. `3b_R31_3_PinDominant_1UBQ_Helix04_MichaelisMenten` — `1,536`p (`324` `1UBQ` pins + `128` `(0,+4)` + `60` smooth MM!)
        3c. `3c_ShuffledPDB_PinDominant_Control`                — `1,536`p (`324` pins + `(0,+4)` + MM on sequence-shuffled `1UBQ`)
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

import r27a_extreme_horizon_credit_arena as A27
import r28a_regime2_16k_65k_overwrite_arena as A28
import r29a_equal_param_rank_bottleneck_and_enwik8_arena as A29
import r30a_physics_vs_chemistry_vs_biology_arena as A30
import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r28_dual_sketched_key_and_whitening_fp64 as V28
import verify_r29_3d_tension_rtrl_fp64 as V29
import verify_r30_chembio_allosteric_rtrl_fp64 as V30
import verify_r31_zeno_homeo_and_pindominant_fp64 as V31


def _sync_and_peak_mib(device: t.device, reset: bool = False) -> float:
    if device.type == "cuda":
        t.cuda.synchronize(device)
        peak = round(t.cuda.max_memory_allocated(device) / (1024.0**2), 2)
        if reset:
            t.cuda.reset_peak_memory_stats(device)
        return peak
    return 0.0


# ======================================================================================
# 1. Experiment A-1: `Regime II Delta = 16,384 (tw = 3,520)` `4x4` Zeno Stiefel Arena
# ======================================================================================
ARMS_A1 = [
    "1_R28_Frozen_DualSketch_4x4",
    "1b_Coherent_Frozen_DualSketch_4x4_ZeroConfound",
    "2_Naive_IID_Resampled_DualSketch_4x4",
    "3_R31_1_Adiabatic_Zeno_Stiefel_DualSketch_4x4",
    "4_R28_Exact_FullRank_Reference",
]


def _step_r28_cell_fast_train(cell: A28.SongRyeonR28OverwriteCell, xw_in: t.Tensor, yw: t.Tensor, st: dict, has_valid: bool) -> None:
    """
    Bit-for-bit identical arithmetic to `SongRyeonR28OverwriteCell.step_window(..., train=True)`
    while eliminating unused per-window `.tolist()` and `float(F.cross_entropy(...))` GPU->CPU syncs!
    """
    assert not t.is_grad_enabled()
    xc = cell.adapter.adapt_window(xw_in, update_ema=True) if cell.adapter is not None else xw_in
    B, W, _ = xc.shape
    C = 64
    p = cell.params

    Qr = (xc @ p["Wq"].T).view(B, W, cell.H, cell.dk).permute(0, 2, 1, 3)
    Kr = (xc @ p["Wk"].T).view(B, W, cell.H, cell.dk).permute(0, 2, 1, 3)
    tV = t.tanh((xc @ p["Wv"].T).view(B, W, cell.H, cell.dk).permute(0, 2, 1, 3))
    beta = t.sigmoid(xw_in @ p["Wbeta"].T + p["bbeta"]).permute(0, 2, 1)

    th_phs = t.tanh((xc @ p["Wphs"].T).view(B, W, cell.h_cp, cell.dk).permute(0, 2, 1, 3))
    phs = cell.phi_bound * th_phs
    dphi_dz = cell.phi_bound * (1.0 - th_phs * th_phs)
    rot = t.polar(t.ones_like(phs), phs)

    tQ_re = t.tanh(Qr[:, : cell.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
    tK_re = t.tanh(Kr[:, : cell.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
    tV_re = tV[:, : cell.h_re]

    tQ_cp = t.tanh(Qr[:, cell.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
    tK_cp = t.tanh(Kr[:, cell.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
    Q_cp = uQ_cp.to(t.complex64) * rot
    K_cp = uK_cp.to(t.complex64) * rot
    tV_cp = tV[:, cell.h_re :]

    b_re, b_cp = beta[:, : cell.h_re], beta[:, cell.h_re :]
    R_re, st["S_re"], cb_re = V27.causal_wy_event_clocked_fwd(K_re, tV_re, Q_re, b_re, b_re, cell.nu_re, st["S_re"], C, return_cache=True)
    Z_cp, st["S_cp"], cb_cp = V27.causal_wy_event_clocked_fwd(K_cp, tV_cp.to(t.complex64), Q_cp, b_cp, b_cp, cell.nu_cp, st["S_cp"], C, return_cache=True)

    R_mix = t.cat([R_re, Z_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, W, cell.d)
    feat = t.cat([R_mix, xc], dim=-1)
    logits = feat @ p["Wo"].T + p["bo"]

    dlogits = t.zeros_like(logits)
    if has_valid:
        valid = (yw >= 0)
        n_v = valid.sum().clamp_min(1).to(logits.dtype)
        probs = F.softmax(logits[valid], dim=-1)
        yw_v = yw[valid]
        probs.scatter_add_(-1, yw_v.unsqueeze(-1), -t.ones((yw_v.shape[0], 1), device=cell.device, dtype=logits.dtype))
        dlogits[valid] = probs / n_v

    g_Wo = dlogits.reshape(-1, cell.n_cls).T @ feat.reshape(-1, cell.d + cell.d_x)
    g_bo = dlogits.reshape(-1, cell.n_cls).sum(0)
    dR_mix = (dlogits @ p["Wo"][:, : cell.d]).view(B, W, cell.H, cell.dk).permute(0, 2, 1, 3)

    if cell.freeze_write_params:
        if has_valid:
            dQ_re = cell._intra_dQ_only(dR_mix[:, : cell.h_re], cb_re)
            dQ_cp = cell._intra_dQ_only(dR_mix[:, cell.h_re :].to(t.complex64), cb_cp)
            dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
            duQ_cp = (dQ_cp.conj() * rot).real
            dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
            dQr = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, cell.d)
            cell._adamw_step({"Wo": g_Wo, "bo": g_bo, "Wq": dQr.T @ xc.reshape(-1, cell.d_x)})
        return

    intra_re, cross_re = V28.causal_wy_event_clocked_dualsketch_bwd_and_rtrl(
        dR_mix[:, : cell.h_re], cb_re, xc, tK_re, nK_re, K_re, None, None,
        st["rtrl_re"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, tV_seq=None,
    )
    intra_cp, cross_cp = V28.causal_wy_event_clocked_dualsketch_bwd_and_rtrl(
        dR_mix[:, cell.h_re :].to(t.complex64), cb_cp, xc, tK_cp, nK_cp, uK_cp, rot, dphi_dz,
        st["rtrl_cp"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, tV_seq=None,
    )
    gWv_re = cell._advance_ev_diag(intra_re["GS_0"], cb_re, xc, tV_re, st["rtrl_re"])
    gWv_cp = cell._advance_ev_diag(intra_cp["GS_0"], cb_cp, xc, tV_cp, st["rtrl_cp"])

    if has_valid:
        dQ_re, dK_re, dV_re = intra_re["dQa"], intra_re["dKa"], intra_re["dVa"]
        dQ_cp, dK_cp, dV_cp = intra_cp["dQa"], intra_cp["dKa"], intra_cp["dVa"]
        dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
        duQ_cp = (dQ_cp.conj() * rot).real
        dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
        dQr = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, cell.d)

        dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
        duK_cp = (dK_cp.conj() * rot).real
        dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp
        dKr = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, cell.d)
        dVr_raw = (t.cat([dV_re, dV_cp.real], dim=1) * (1.0 - tV * tV)).permute(0, 2, 1, 3).reshape(-1, cell.d)
        dB_intra = t.cat([intra_re["dBeta_raw"], intra_cp["dBeta_raw"]], dim=1).permute(0, 2, 1).reshape(-1, cell.H)
        dphs = (((dQ_cp.conj() * (1j * Q_cp) + dK_cp.conj() * (1j * K_cp)).real) * dphi_dz).permute(0, 2, 1, 3).reshape(-1, cell.d_cp)

        xc2 = xc.reshape(-1, cell.d_x)
        xin2 = xw_in.reshape(-1, cell.d_x)
        grads = {
            "Wo": g_Wo,
            "bo": g_bo,
            "Wq": dQr.T @ xc2,
            "Wk": dKr.T @ xc2 + t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(cell.d, cell.d_x),
            "Wv": dVr_raw.T @ xc2 + t.cat([gWv_re, gWv_cp], dim=0).reshape(cell.d, cell.d_x),
            "Wbeta": dB_intra.T @ xin2 + t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0),
            "bbeta": dB_intra.sum(0) + t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0),
            "Wphs": dphs.T @ xc2 + cross_cp["gWphs"].reshape(cell.d_cp, cell.d_x),
        }
        cell._adamw_step(grads)


def _naive_iid_resample_and_covariant_project_(rtrl_state: dict, gen: t.Generator, device: t.device) -> None:
    """
    Arm 2 Control (`2_Naive_IID_Resampled_DualSketch_4x4`):
    Draws a fresh i.i.d. Haar-orthonormal Stiefel frame `U_tilde_A^{(w+1)} in St(m_A, dk)` at the
    window boundary and covariantly projects `Ek` (and `Ephs`) via `T = U_tilde_A^{(w+1)} (U_tilde_A^{(w)})^T`!
    Demonstrates non-adiabatic Quantum-Zeno breakdown (`~2^{-128}` trace evaporation over 256 windows).
    """
    U_A_prev = rtrl_state["U_A"]                                    # (B, Hs, m_A, dk)
    B, Hs, m_A, dk = U_A_prev.shape
    scale_to_tilde = math.sqrt(float(m_A) / float(dk))
    scale_to_unbiased = math.sqrt(float(dk) / float(m_A))
    Ut_prev = U_A_prev * scale_to_tilde

    # Coherent shared Haar Stiefel draw `(1, Hs, m_A, dk)` broadcast across batch `B`:
    G_rand = t.randn(Hs, dk, dk, generator=gen, dtype=t.float32)
    Q_orth, _ = t.linalg.qr(G_rand)
    Ut_next_1 = Q_orth[:, :m_A, :].to(device=device).unsqueeze(0).expand(B, Hs, m_A, dk).contiguous()
    T_A = t.matmul(Ut_next_1, Ut_prev.transpose(-1, -2))            # (B, Hs, m_A, m_A)
    rtrl_state["U_A"] = (Ut_next_1 * scale_to_unbiased).contiguous()

    for t_key in ("Ek", "Ephs"):
        E_ten = rtrl_state.get(t_key)
        if E_ten is not None:
            rtrl_state[t_key] = t.einsum("bhqr,bhmrpj->bhmqpj", T_A.to(E_ten.dtype), E_ten).contiguous()


def run_experiment_a1_zeno_16k(
    device: t.device,
    seeds: list[int],
    out: dict,
    out_path: Path,
    arms: list[str] = ARMS_A1,
) -> None:
    delta, B, tw, W = 16384, 64, 3520, 64
    ww = (delta // W) + 2
    ew = (delta // W) + 8
    zeno_eps_A = 0.0015  # Horizon-adiabatic: N_Delta * eps = 0.384 rad < pi/2; T_train * eps = 5.28 rad > pi!

    sec = out.setdefault(
        "experiment_a1_regime2_16384_tw3520_zeno_stiefel_dualsketch",
        {
            "regime": "regime2_associative_overwrite (6 entities, mid-flight overwrite, 16-D amp-3.6 nuisance, 8-way class)",
            "delta": delta,
            "B": B,
            "W": W,
            "warmup_windows": ww,
            "train_windows": tw,
            "eval_windows": ew,
            "zeno_horizon_adiabatic_eps_rad_per_win": zeno_eps_A,
            "zeno_delay_phase_256win_rad": round(256 * zeno_eps_A, 4),
            "zeno_total_sweep_3520win_rad": round(tw * zeno_eps_A, 4),
            "chance_pct": 12.5,
            "results_by_arm": {},
        },
    )

    streams = {
        sd: A27.build_extreme_horizon_stream("regime2_associative_overwrite", delta, B, ww + tw + ew, W, sd, device, True)
        for sd in seeds
    }
    has_valid_by_seed = {
        sd: [bool((streams[sd][1][w] >= 0).any().item()) for w in range(ww + tw + ew)]
        for sd in seeds
    }

    for arm in arms:
        if arm in sec["results_by_arm"]:
            continue
        per_seed = []
        for sd in seeds:
            t.set_grad_enabled(False)
            t.manual_seed(sd)
            if device.type == "cuda":
                t.cuda.manual_seed_all(sd)
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats(device)

            Xs, Ys = streams[sd]
            hv = has_valid_by_seed[sd]

            if arm == "1_R28_Frozen_DualSketch_4x4":
                cell = A28.SongRyeonR28OverwriteCell(33, 8, sd, device, 4, 8, 4, 4, "subtractive", 0.04, sketch_var_calib=True)
                st = cell.init_state(B)
                RA_re = RA_cp = None
                iid_gen_re = iid_gen_cp = None
            elif arm == "1b_Coherent_Frozen_DualSketch_4x4_ZeroConfound":
                cell = A28.SongRyeonR28OverwriteCell(33, 8, sd, device, 4, 8, 4, 4, "subtractive", 0.04, sketch_var_calib=False)
                st = cell.init_state(B)
                for side in ("rtrl_re", "rtrl_cp"):
                    st[side]["U_L"] = st[side]["U_L"][:1].expand(B, 2, 4, 8).clone()
                    st[side]["U_A"] = st[side]["U_A"][:1].expand(B, 2, 4, 8).clone()
                    st[side]["U_g"] = st[side]["U_L"]
                RA_re = RA_cp = None
                iid_gen_re = iid_gen_cp = None
            elif arm == "2_Naive_IID_Resampled_DualSketch_4x4":
                cell = A28.SongRyeonR28OverwriteCell(33, 8, sd, device, 4, 8, 4, 4, "subtractive", 0.04, sketch_var_calib=False)
                st = cell.init_state(B)
                for side in ("rtrl_re", "rtrl_cp"):
                    st[side]["U_L"] = st[side]["U_L"][:1].expand(B, 2, 4, 8).clone()
                    st[side]["U_A"] = st[side]["U_A"][:1].expand(B, 2, 4, 8).clone()
                    st[side]["U_g"] = st[side]["U_L"]
                RA_re = RA_cp = None
                iid_gen_re = t.Generator(device="cpu").manual_seed(sd * 131 + 17)
                iid_gen_cp = t.Generator(device="cpu").manual_seed(sd * 131 + 29)
            elif arm == "3_R31_1_Adiabatic_Zeno_Stiefel_DualSketch_4x4":
                cell = A28.SongRyeonR28OverwriteCell(33, 8, sd, device, 4, 8, 4, 4, "subtractive", 0.04, sketch_var_calib=False)
                st = cell.init_state(B)
                for side in ("rtrl_re", "rtrl_cp"):
                    st[side]["U_L"] = st[side]["U_L"][:1].expand(B, 2, 4, 8).clone()
                    st[side]["U_A"] = st[side]["U_A"][:1].expand(B, 2, 4, 8).clone()
                    st[side]["U_g"] = st[side]["U_L"]
                OmA_re = V31.build_ergodic_grassmann_skew_generator(st["rtrl_re"]["U_A"][:1] * math.sqrt(0.5), seed=7101 + sd)
                OmA_cp = V31.build_ergodic_grassmann_skew_generator(st["rtrl_cp"]["U_A"][:1] * math.sqrt(0.5), seed=7202 + sd)
                RA_re = V31.precompute_stiefel_geodesic_step(OmA_re, zeno_eps_A)
                RA_cp = V31.precompute_stiefel_geodesic_step(OmA_cp, zeno_eps_A)
                iid_gen_re = iid_gen_cp = None
            elif arm == "4_R28_Exact_FullRank_Reference":
                cell = A28.SongRyeonR28OverwriteCell(33, 8, sd, device, 4, 8, 8, 8, "subtractive", 0.04, sketch_var_calib=False)
                st = cell.init_state(B)
                RA_re = RA_cp = None
                iid_gen_re = iid_gen_cp = None
            else:
                raise ValueError(arm)

            t0 = time.perf_counter()
            for w in range(ww):
                cell.step_window(Xs[w].to(device), Ys[w].to(device), st, train=False)
            _sync_and_peak_mib(device, reset=True)

            for w in range(ww, ww + tw):
                _step_r28_cell_fast_train(cell, Xs[w].to(device), Ys[w].to(device), st, hv[w])
                if RA_re is not None:
                    V31.covariant_parallel_transport_rtrl_state_(st["rtrl_re"], RA_re, None)
                    V31.covariant_parallel_transport_rtrl_state_(st["rtrl_cp"], RA_cp, None)
                elif iid_gen_re is not None:
                    _naive_iid_resample_and_covariant_project_(st["rtrl_re"], iid_gen_re, device)
                    _naive_iid_resample_and_covariant_project_(st["rtrl_cp"], iid_gen_cp, device)

            peak_mib = _sync_and_peak_mib(device, reset=False)
            tr_sec = round(time.perf_counter() - t0, 2)

            eval_hits = []
            for w in range(ww + tw, ww + tw + ew):
                h, _ = cell.step_window(Xs[w].to(device), Ys[w].to(device), st, train=False)
                eval_hits.extend(h)
            acc = round(100.0 * sum(eval_hits) / max(1, len(eval_hits)), 2)
            per_seed.append({"seed": sd, "acc_pct": acc, "n_eval_queries": len(eval_hits), "train_sec": tr_sec, "peak_vram_mib": peak_mib})
            del cell, st

        accs = [r["acc_pct"] for r in per_seed]
        summary = {
            "mean_acc_pct": round(statistics.mean(accs), 2),
            "std_acc_pct": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
            "seed_accs": accs,
            "mean_train_sec": round(statistics.mean(r["train_sec"] for r in per_seed), 2),
            "peak_vram_mib": max(r["peak_vram_mib"] for r in per_seed),
            "n_eval_queries_per_seed": per_seed[0]["n_eval_queries"],
            "per_seed": per_seed,
        }
        sec["results_by_arm"][arm] = summary
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
        print(
            f"[A-1 Delta=16384 tw=3520 | {arm:44s}] Acc={summary['mean_acc_pct']:6.2f}% +- {summary['std_acc_pct']:5.2f}% "
            f"{accs} | VRAM={summary['peak_vram_mib']:6.2f} MiB | {summary['mean_train_sec']:5.2f}s",
            flush=True,
        )

    del streams
    gc.collect()
    if device.type == "cuda":
        t.cuda.empty_cache()


# ======================================================================================
# 2. Experiment A-2: Iso-Norm (`||x_t||_2 === 3.0`) Zero-Threshold Bio-Homeostatic Arena
# ======================================================================================
ARMS_A2 = [
    "1_SongRyeon_R28_Hardcoded_RMS2p6_Gate",
    "2_Stateful_TBPTT64_with_R31_2_BioHomeo_Gate",
    "3_Selective_1D_SSM_Iso384_with_R31_2_BioHomeo_Gate",
    "4_Frozen_Write_TTT_with_R31_2_BioHomeo_Gate",
    "5_SongRyeon_R31_2_BioHomeo_Exact",
]


def _precompute_isonorm_gated_streams_causal(
    X_raw_win: t.Tensor,           # (n_win, B, W, 32) CPU FP32, ||x||_2 == 3.0
    device: t.device,
) -> tuple[t.Tensor, t.Tensor, dict]:
    """
    Produces TWO bit-exact causal `33-D` streams from the identical `||x_t||_2 === 3.0` raw stream:
      1) `X_rms_win`: `[x_t; relu(||x_t||_2 - 2.6)]` (`s_t === 0.4000` constant -> R28 hardcoded gate)
      2) `X_bio_win`: `[x_t; s_t^{bio}]` from `V31.BioHomeostaticPrecisionSurpriseGate(theta_0=0.0, p*=0.02)`
         shared **100% BIT-FOR-BIT IDENTICALLY** across `Stateful_TBPTT64`, `1D_SSM_Iso384`, `Frozen_TTT`,
         and `SongRyeon_R31_2_BioHomeo_Exact` (`0` feature confound!).
    """
    n_win, B, W, d_raw = X_raw_win.shape
    norms = X_raw_win.norm(dim=-1, keepdim=True)
    max_norm_dev = float((norms - 3.0).abs().max().item())
    assert max_norm_dev < 1e-5, f"Iso-norm FP32 deviation too large: {max_norm_dev}"

    s_rms = F.relu(norms - 2.6)
    X_rms_win = t.cat([X_raw_win, s_rms], dim=-1).contiguous()

    gate = V31.BioHomeostaticPrecisionSurpriseGate(
        B=B, d_raw=d_raw, device=device, dtype=t.float32, p_star=0.02, eta_theta=0.015, alpha_ema=0.012, theta_init=0.0
    )
    bio_wins = []
    fire_rates = []
    for w_i in range(n_win):
        xw_gpu, diag = gate.process_window_causal(X_raw_win[w_i].to(device), return_diagnostics=True)
        bio_wins.append(xw_gpu.cpu())
        if w_i >= min(max(1, n_win // 4), n_win - 1):
            fire_rates.append(float(diag["fire_seq"].mean().item()))
    X_bio_win = t.stack(bio_wins, dim=0).contiguous()
    return X_rms_win, X_bio_win, {
        "max_l2_norm_dev_from_3p0": round(max_norm_dev, 8),
        "rms2p6_gate_mean": round(float(s_rms.mean().item()), 6),
        "rms2p6_gate_std": round(float(s_rms.std().item()), 8),
        "bio_homeo_steady_fire_rate": round(statistics.mean(fire_rates), 5),
        "bio_homeo_final_theta_mean": round(float(gate.theta.mean().item()), 4),
    }


def _build_a2_runner(arm: str, d_x: int, delta: int, seed: int, device: t.device):
    if arm in ("1_SongRyeon_R28_Hardcoded_RMS2p6_Gate", "5_SongRyeon_R31_2_BioHomeo_Exact"):
        return A28.SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.04)
    if arm == "2_Stateful_TBPTT64_with_R31_2_BioHomeo_Gate":
        ref = A28.SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.04)
        return A28.AutogradR28ControlCell(ref, use_replay_ckpt=False, replay_horizon=delta)
    if arm == "3_Selective_1D_SSM_Iso384_with_R31_2_BioHomeo_Gate":
        return A28.Selective1DSSMR28IsoRunner(d_x, 8, seed, device, d_state_complex=192, content_wd=0.04)
    if arm == "4_Frozen_Write_TTT_with_R31_2_BioHomeo_Gate":
        return A28.SongRyeonR28OverwriteCell(d_x, 8, seed, device, 4, 8, 8, 8, "subtractive", 0.04, freeze_write_params=True)
    raise ValueError(arm)


def run_experiment_a2_isonorm(
    device: t.device,
    seeds: list[int],
    deltas: list[int],
    out: dict,
    out_path: Path,
    arms: list[str] = ARMS_A2,
) -> None:
    W = 64
    B = 64
    sec = out.setdefault(
        "experiment_a2_isonorm_zero_threshold_homeo_arena",
        {
            "regime": "Regime II-IsoNorm (||x_t||_2 === 3.0 on ALL background, query, and 6-entity overwrite tokens; 13.75 x Delta train cycles)",
            "iso_norm_l2": 3.0,
            "state_scalar_budget_iso": 384,
            "chance_pct": 12.5,
            "by_delta": {},
        },
    )

    for delta in deltas:
        d_key = f"Delta_{delta}"
        tw = int(round(13.75 * (delta // W)))   # 220 at 1024; 880 at 4096!
        ww = (delta // W) + 4
        ew = 80
        d_sec = sec["by_delta"].setdefault(
            d_key,
            {"delta": delta, "B": B, "warmup_win": ww, "train_win": tw, "eval_win": ew, "gate_telemetry_seed101": {}, "results_by_arm": {}},
        )
        if all(a in d_sec["results_by_arm"] for a in arms):
            continue

        streams_by_seed = {}
        for sd in seeds:
            X_raw, Y_w, _ = V31.build_isonorm_regime2_raw_stream(delta, B, ww + tw + ew, W, sd, 3.0, t.float32)
            X_rms, X_bio, g_meta = _precompute_isonorm_gated_streams_causal(X_raw, device)
            if sd == seeds[0]:
                d_sec["gate_telemetry_seed101"] = g_meta
            hv = [bool((Y_w[w] >= 0).any().item()) for w in range(ww + tw + ew)]
            streams_by_seed[sd] = (X_rms, X_bio, Y_w, hv)
            del X_raw

        for arm in arms:
            if arm in d_sec["results_by_arm"]:
                continue
            per_seed = []
            use_rms = (arm == "1_SongRyeon_R28_Hardcoded_RMS2p6_Gate")
            for sd in seeds:
                t.set_grad_enabled(False)
                t.manual_seed(sd)
                if device.type == "cuda":
                    t.cuda.manual_seed_all(sd)
                    t.cuda.empty_cache()
                    t.cuda.reset_peak_memory_stats(device)

                X_rms, X_bio, Y_w, hv = streams_by_seed[sd]
                Xs = X_rms if use_rms else X_bio
                runner = _build_a2_runner(arm, 33, delta, sd, device)
                st = runner.init_state(B)
                is_r28_cell = isinstance(runner, A28.SongRyeonR28OverwriteCell)

                t0 = time.perf_counter()
                for w in range(ww):
                    runner.step_window(Xs[w].to(device), Y_w[w].to(device), st, train=False)
                _sync_and_peak_mib(device, reset=True)

                for w in range(ww, ww + tw):
                    if is_r28_cell:
                        _step_r28_cell_fast_train(runner, Xs[w].to(device), Y_w[w].to(device), st, hv[w])
                    else:
                        runner.step_window(Xs[w].to(device), Y_w[w].to(device), st, train=True)
                peak_mib = _sync_and_peak_mib(device, reset=False)
                tr_sec = round(time.perf_counter() - t0, 2)

                eval_hits = []
                for w in range(ww + tw, ww + tw + ew):
                    h, _ = runner.step_window(Xs[w].to(device), Y_w[w].to(device), st, train=False)
                    eval_hits.extend(h)
                acc = round(100.0 * sum(eval_hits) / max(1, len(eval_hits)), 2)
                per_seed.append({"seed": sd, "acc_pct": acc, "n_eval_queries": len(eval_hits), "train_sec": tr_sec, "peak_vram_mib": peak_mib})
                del runner, st

            accs = [r["acc_pct"] for r in per_seed]
            summary = {
                "mean_acc_pct": round(statistics.mean(accs), 2),
                "std_acc_pct": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                "seed_accs": accs,
                "mean_train_sec": round(statistics.mean(r["train_sec"] for r in per_seed), 2),
                "peak_vram_mib": max(r["peak_vram_mib"] for r in per_seed),
                "n_eval_queries_per_seed": per_seed[0]["n_eval_queries"],
                "per_seed": per_seed,
            }
            d_sec["results_by_arm"][arm] = summary
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
            print(
                f"[A-2 IsoNorm {d_key:10s} | {arm:50s}] Acc={summary['mean_acc_pct']:6.2f}% +- {summary['std_acc_pct']:5.2f}% "
                f"{accs} | VRAM={summary['peak_vram_mib']:7.2f} MiB | {summary['mean_train_sec']:5.2f}s",
                flush=True,
            )

        del streams_by_seed
        gc.collect()
        if device.type == "cuda":
            t.cuda.empty_cache()


# ======================================================================================
# 3. Experiment A-3: `d = 64` (`<= 1,536` QKV) Pin-Dominant `1UBQ (0,+4)` + Michaelis-Menten
# ======================================================================================
ARMS_A3 = [
    "1_Physics_R29_1B_Flat1D_GreenRidge",
    "2_R30_6c_PinStarved_1UBQ_Allosteric_MWC",
    "3a_R31_3_PinDominant_1UBQ_Helix04_Static",
    "3b_R31_3_PinDominant_1UBQ_Helix04_MichaelisMenten",
    "3c_ShuffledPDB_PinDominant_Control",
]


class PinDominantHelix04MatrixOp:
    """
    `d = 64` (`<= 512` params/matrix = `<= 1,536` QKV strictly asserted!) `Theorem R31-3` Operator:
      - `3a_R31_3_PinDominant_1UBQ_Helix04_Static`: `P (19 x 20 = 380)` + `(g0, g4) (128)` = `508 <= 512`p
        (`1,524` QKV — bit-for-bit identical parameter & pin count to `1_Physics_R29_1B_Flat1D_GreenRidge`!).
      - `3b_R31_3_PinDominant_1UBQ_Helix04_MichaelisMenten`: `P (18 x 18 = 324)` + `(g0, g4) (128)` +
        `(a_mm, b_mm) (n_groups = 30 -> 60)` = `512 <= 512`p (`1,536` QKV, `5.0625x` more pins than `R30-6c`!).
      - `3c_ShuffledPDB_PinDominant_Control`: identical `324 + 128 + 60 = 512 <= 512`p on sequence-shuffled `1UBQ`!
    """

    def __init__(self, arm: str, d: int, seed: int, device: t.device, target_std: float):
        assert d == 64
        self.arm = arm
        self.d_out = d
        self.d_in = d
        self.device = device
        self.dtype = t.float32
        self.target_std = target_std

        is_static = (arm == "3a_R31_3_PinDominant_1UBQ_Helix04_Static")
        is_shuf = (arm == "3c_ShuffledPDB_PinDominant_Control")
        self.has_mm = not is_static
        self.k_L, self.k_R = (19, 20) if is_static else (18, 18)
        self.n_mm_groups = 0 if is_static else 30

        self.G_L, _ = V30.build_pdb_kirchhoff_green_propagator(
            d, self.k_L, "1UBQ", device=device, dtype=t.float32, shuffle_sequence=is_shuf, shuffle_seed=3064
        )
        self.G_R, _ = V30.build_pdb_kirchhoff_green_propagator(
            d, self.k_R, "1UBQ", device=device, dtype=t.float32, shuffle_sequence=is_shuf, shuffle_seed=3064
        )
        self.group_idx = V31.build_channel_group_index(d, self.n_mm_groups, device=device) if self.has_mm else None
        self.params = V31.init_pindominant_helix04_mm_params(
            d, d, self.k_L, self.k_R, seed=seed + 31, device=device, dtype=t.float32,
            target_std=target_std, include_mm=self.has_mm, n_mm_groups=(self.n_mm_groups if self.has_mm else None),
            gamma_init=0.42, kappa_init=0.50,
        )
        assert self.num_params() <= 512, f"{arm} exceeded 512-param budget: {self.num_params()}"
        self.apply_wd = {"P": True, "g0": True, "g4": True, "a_mm": False, "b_mm": False}
        self.init_rms = {
            k: max(float(v.float().pow(2).mean().sqrt().item()), target_std)
            for k, v in self.params.items()
        }

    def num_params(self) -> int:
        return sum(v.numel() for v in self.params.values())

    def lr_multiplier(self, k_p: str) -> float:
        if k_p in ("a_mm", "b_mm"):
            return 1.05
        return min(2.2, max(1.0, self.init_rms[k_p] / self.target_std))

    def fwd(self, x: t.Tensor) -> tuple[t.Tensor, dict]:
        return V31.pindominant_helix04_mm_fwd(x, self.G_L, self.G_R, self.params, group_idx=self.group_idx)

    def bwd_intra(self, dy: t.Tensor, x: t.Tensor, cache: dict) -> dict[str, t.Tensor]:
        _, grads = V31.pindominant_helix04_mm_bwd_intra(
            dy, x, self.G_L, self.G_R, self.params, cache, need_dx=False, need_grads=True
        )
        return grads

    def materialize_W(self, as_fp64: bool = True) -> t.Tensor:
        dt = t.float64 if as_fp64 else t.float32
        p = {k: v.to(dt) for k, v in self.params.items()}
        W_base = V31.materialize_pindominant_helix04_W_for_rank_audit_only(
            self.G_L.to(dt), self.G_R.to(dt), p["P"], p["g0"], p["g4"]
        )
        if not self.has_mm:
            return W_base
        xp = t.randn(1, self.d_in, generator=t.Generator().manual_seed(3091), dtype=t.float64).to(device=self.device, dtype=dt)
        _, cp = V31.pindominant_helix04_mm_fwd(xp, self.G_L.to(dt), self.G_R.to(dt), p, group_idx=self.group_idx)
        return W_base * cp["alpha_in"].squeeze(0).unsqueeze(0)


class SongRyeonR31PinDominantRankStressCell:
    """
    100% matched `d_x = 64, H = 4 (2 real + 2 complex), dk = 16 -> d = 64` Complex WY Fast-Weight Cell
    for `3a, 3b, 3c` (`0%` Autograd, identical `GateSeparatedSubtractiveAdapter`, identical `nu_re, nu_cp`,
    identical `aux_params` seed `+404`, and identical calibrated `AdamW` `base_lr = 4.8e-3, wd = 0.03` as `R30-A1`!).
    """

    def __init__(self, arm: str, d_x: int, n_cls: int, seed: int, device: t.device):
        self.arm = arm
        self.d_x, self.n_cls, self.device = d_x, n_cls, device
        self.H, self.h_re, self.h_cp, self.dk = 4, 2, 2, 16
        self.d = self.H * self.dk
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 0.40 * math.pi
        self.base_lr = 4.8e-3
        self.content_wd = 0.03

        self.adapter = V28.GateSeparatedSubtractiveAdapter(d_x, device=device, dtype=t.float32)
        sx = 1.0 / math.sqrt(float(d_x))
        sd = math.sqrt(float(self.dk) / 8.0) / math.sqrt(float(self.d))

        self.Wq_op = PinDominantHelix04MatrixOp(arm, self.d, seed + 101, device, target_std=sx)
        self.Wk_op = PinDominantHelix04MatrixOp(arm, self.d, seed + 202, device, target_std=sx)
        self.Wv_op = PinDominantHelix04MatrixOp(arm, self.d, seed + 303, device, target_std=1.20 * sx)
        assert self.Wq_op.num_params() + self.Wk_op.num_params() + self.Wv_op.num_params() <= 1536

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

        self.opt_entries: list[tuple[str, t.Tensor, float, bool]] = []
        for pfx, op in (("Wq", self.Wq_op), ("Wk", self.Wk_op), ("Wv", self.Wv_op)):
            for kp, ten in op.params.items():
                self.opt_entries.append((f"{pfx}.{kp}", ten, self.base_lr * op.lr_multiplier(kp), op.apply_wd[kp]))
        for ka, ten in self.aux_params.items():
            self.opt_entries.append((ka, ten, self.base_lr, ka in ("Wphs", "Wo")))

        self.m_opt = {nm: t.zeros_like(ten) for nm, ten, _, _ in self.opt_entries}
        self.v_opt = {nm: t.zeros_like(ten) for nm, ten, _, _ in self.opt_entries}
        self.step_num = 0

    def param_summary(self) -> dict:
        qkv_p = self.Wq_op.num_params() + self.Wk_op.num_params() + self.Wv_op.num_params()
        aux_p = sum(v.numel() for v in self.aux_params.values())
        return {
            "per_qkv_matrix_params": self.Wk_op.num_params(),
            "pin_count_per_matrix": int(self.Wk_op.params["P"].numel()),
            "compressed_qkv_total_params": qkv_p,
            "qkv_compression_ratio_x": round(12288.0 / float(qkv_p), 3),
            "shared_aux_params": aux_p,
            "total_trainable_params": qkv_p + aux_p,
        }

    def init_state(self, B: int) -> dict:
        g_re = t.Generator(device="cpu").manual_seed(9301)
        g_cp = t.Generator(device="cpu").manual_seed(9402)
        m_L, m_A, m_g = self.dk, self.dk, 8
        UL_re, UA_re = V28.sample_dual_hadamard_sketches(B, self.h_re, self.dk, m_L, m_A, self.device, t.float32, g_re)
        UL_cp, UA_cp = V28.sample_dual_hadamard_sketches(B, self.h_cp, self.dk, m_L, m_A, self.device, t.float32, g_cp)
        Ug_re = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_g, self.device, t.float32)
        Ug_cp = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_g, self.device, t.float32)

        has_mm = self.Wk_op.has_mm
        fk = 1 if has_mm else self.Wk_op.k_R
        st = {
            "has_mm": has_mm,
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "rtrl_re": {
                "Z": None,
                "Ev_diag": None if has_mm else t.zeros(B, self.h_re, self.dk, self.Wv_op.k_R, self.dk, device=self.device),
                "U_L": UL_re, "U_A": UA_re, "U_g": Ug_re,
                "Ek": t.zeros(B, self.h_re, m_L, m_A, fk, self.dk, device=self.device),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_re, m_g, self.d_x, self.dk, device=self.device),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device),
            },
            "rtrl_cp": {
                "Z": None,
                "Ev_diag": None if has_mm else t.zeros(B, self.h_cp, self.dk, self.Wv_op.k_R, self.dk, device=self.device, dtype=t.complex64),
                "U_L": UL_cp, "U_A": UA_cp, "U_g": Ug_cp,
                "Ek": t.zeros(B, self.h_cp, m_L, m_A, fk, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": t.zeros(B, self.h_cp, m_L, m_A, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "EWb": t.zeros(B, self.h_cp, m_g, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
            },
        }
        if not has_mm:
            for side, Hs_s, dt in (("rtrl_re", self.h_re, t.float32), ("rtrl_cp", self.h_cp, t.complex64)):
                st[side]["Ev_g0"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ev_g4"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g0"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g4"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
        else:
            ng = self.Wk_op.n_mm_groups
            kL, kR = self.Wk_op.k_L, self.Wk_op.k_R
            st["mm_k_re"] = V31.init_pindominant_helix04_mm_rtrl_trace(B, self.h_re, m_L, self.dk, kL, kR, self.h_re * self.dk, self.h_re * self.dk, ng, t.float32, self.device)
            st["mm_k_cp"] = V31.init_pindominant_helix04_mm_rtrl_trace(B, self.h_cp, m_L, self.dk, kL, kR, self.h_cp * self.dk, self.h_cp * self.dk, ng, t.complex64, self.device)
            st["mm_v_re"] = V31.init_pindominant_helix04_mm_rtrl_trace(B, self.h_re, m_L, self.dk, kL, kR, self.h_re * self.dk, self.h_re * self.dk, ng, t.float32, self.device)
            st["mm_v_cp"] = V31.init_pindominant_helix04_mm_rtrl_trace(B, self.h_cp, m_L, self.dk, kL, kR, self.h_cp * self.dk, self.h_cp * self.dk, ng, t.complex64, self.device)
        return st

    def _advance_static_helix04_side(
        self, GS_0: t.Tensor, cb: tuple, x_anc_v: t.Tensor, xc_full: t.Tensor, h_off: int,
        tK: t.Tensor, nK: t.Tensor, uK: t.Tensor, rot: t.Tensor | None, tV_s: t.Tensor, r_st: dict,
    ):
        (S_prev_all, Ka, _, ba, _, _, T_inv_all, U_err_all, _, _, _), (L_strict, _, lp1, le, lC) = cb
        ic = GS_0.is_complex()
        dt = GS_0.dtype
        B, Hs_c, _, W, dk = Ka.shape
        fd = x_anc_v.shape[-1]
        sl = slice(h_off * dk, (h_off + Hs_c) * dk)

        # Value anchor + (0, +4) ridge:
        Ev_p = r_st["Ev_diag"]
        gWv_anc = t.einsum("bhaj,bhapj->hap", GS_0.conj(), Ev_p).real if ic else t.einsum("bhaj,bhapj->hap", GS_0, Ev_p)
        Ka_c = Ka.conj() if ic else Ka
        ba_row, ba_col = ba.unsqueeze(-2).to(dt), ba.unsqueeze(-1).to(dt)
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba_col) * Ka_c)
        eye_dk = t.eye(dk, device=self.device, dtype=dt)
        A_s = (lC * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)
        Om_v = (1.0 - tV_s * tV_s).to(dt).unsqueeze(-1) * W_eff.reshape(B, Hs_c, W, dk).unsqueeze(-2)
        if ic:
            Om_r = t.view_as_real(Om_v.reshape(B, Hs_c, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs_c * dk * dk * 2)
            dEv = t.view_as_complex(t.bmm(x_anc_v.transpose(1, 2), Om_r).view(B, fd, Hs_c, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        else:
            Om_f = Om_v.reshape(B, Hs_c, W, dk * dk).permute(0, 2, 1, 3).reshape(B, W, Hs_c * dk * dk)
            dEv = t.bmm(x_anc_v.transpose(1, 2), Om_f).view(B, fd, Hs_c, dk, dk).permute(0, 2, 3, 1, 4).contiguous()
        r_st["Ev_diag"] = t.matmul(Ev_p.reshape(B, Hs_c, dk * fd, dk), A_s).view(B, Hs_c, dk, fd, dk) + dEv

        GS_c = GS_0.conj() if ic else GS_0
        gg0_v = ((GS_c * r_st["Ev_g0"]).real if ic else (GS_c * r_st["Ev_g0"])).sum((0, -1)).reshape(Hs_c * dk)
        gg4_v = ((GS_c * r_st["Ev_g4"]).real if ic else (GS_c * r_st["Ev_g4"])).sum((0, -1)).reshape(Hs_c * dk)
        xc_r4 = t.roll(xc_full, shifts=4, dims=-1)
        x0_h = xc_full[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
        x4_h = xc_r4[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
        r_st["Ev_g0"] = t.matmul(r_st["Ev_g0"], A_s) + (x0_h.unsqueeze(-1) * Om_v).sum(dim=2)
        r_st["Ev_g4"] = t.matmul(r_st["Ev_g4"], A_s) + (x4_h.unsqueeze(-1) * Om_v).sum(dim=2)

        # Key (0, +4) ridge:
        U_L = r_st["U_L"].to(dt)
        m_L = U_L.shape[2]
        GL = t.matmul(U_L, GS_0)
        GL_c = GL.conj() if ic else GL
        gg0_k = (t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g0"]).real if ic else t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g0"])).reshape(Hs_c * dk)
        gg4_k = (t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g4"]).real if ic else t.einsum("bhmj,bhamj->ha", GL_c, r_st["Ek_g4"])).reshape(Hs_c * dk)

        S_tk = t.matmul(U_L.unsqueeze(2), S_prev_all)
        U_tk = t.matmul(U_err_all, U_L.transpose(-1, -2).unsqueeze(2))
        P_k = (
            lp1.unsqueeze(-1) * S_tk.unsqueeze(3)
            + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs_c, 1, W, m_L * dk)).view(B, Hs_c, 1, W, m_L, dk)
        ).squeeze(2)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs_c, 1, W, dk * dk)).view(B, Hs_c, 1, W, dk, dk)
        R_prop = (ba_col.unsqueeze(-1) * (le.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut)).squeeze(2)
        Phi_p = -P_k.unsqueeze(-1) * W_eff.squeeze(2).unsqueeze(3).unsqueeze(3)
        Phi_m = U_tk.squeeze(2).unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(3)
        Psi = (rot.unsqueeze(3).unsqueeze(-1) * Phi_p + rot.conj().unsqueeze(3).unsqueeze(-1) * Phi_m) if (ic and rot is not None) else (Phi_p + Phi_m)
        uK_c = uK.to(dt)
        sa = ((1.0 - tK * tK) / nK).to(dt)
        Om_k = sa.unsqueeze(3).unsqueeze(-1) * (Psi - (Psi * uK_c.unsqueeze(3).unsqueeze(-1)).sum(-2, keepdim=True) * uK_c.unsqueeze(3).unsqueeze(-1))
        r_st["Ek_g0"] = t.matmul(r_st["Ek_g0"].reshape(B, Hs_c, dk * m_L, dk), A_s).view(B, Hs_c, dk, m_L, dk) + t.einsum("bhla,bhlmaj->bhamj", x0_h, Om_k)
        r_st["Ek_g4"] = t.matmul(r_st["Ek_g4"].reshape(B, Hs_c, dk * m_L, dk), A_s).view(B, Hs_c, dk, m_L, dk) + t.einsum("bhla,bhlmaj->bhamj", x4_h, Om_k)
        return gWv_anc, (gg0_v, gg4_v), (gg0_k, gg4_k)

    def _advance_mm_helix04_side(
        self, GS_0: t.Tensor, cb: tuple, xc: t.Tensor, ck: dict, cv: dict, h_off: int,
        tK: t.Tensor, nK: t.Tensor, uK: t.Tensor, rot: t.Tensor | None, tV_s: t.Tensor,
        U_L_r: t.Tensor, tr_k: dict, tr_v: dict,
    ) -> tuple[dict[str, t.Tensor], dict[str, t.Tensor]]:
        """Calls the exact FP64-verified (`< 1e-14`) `V31.readout_and_advance_pindominant_helix04_mm_rtrl` on head slice `sl`!"""
        (S_prev_all, Ka, _, ba, _, _, T_inv_all, U_err_all, _, _, _), (L_strict, _, lp1, le, lC) = cb
        ic = GS_0.is_complex()
        dt = GS_0.dtype
        B, Hs_s, _, L, dk = Ka.shape
        sl = slice(h_off * dk, (h_off + Hs_s) * dk)
        U_L = U_L_r.to(dt)
        m_L = U_L_r.shape[2]
        GL_st = t.matmul(U_L, GS_0)

        Ka_c = Ka.conj() if ic else Ka
        ba_row, ba_col = ba.unsqueeze(-2).to(dt), ba.unsqueeze(-1).to(dt)
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba_col) * Ka_c)
        eye_dk = t.eye(dk, device=self.device, dtype=dt)
        A_suf = (lC * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)
        W_eff_s = W_eff.squeeze(2)

        # Build slice parameter & ridge dictionaries for `d_slice = Hs_s * dk = 32` (`d_in = 64`, wide rectangular `32 < 64`?
        # WAIT: Careful! In full `64 x 64`, row `o in sl` (`32..63` or `0..31`) connects via `helix04_ridge_fwd` to `(o) % 64 == o`
        # and `(o - 4) % 64`! Let's compute `g0, g4, P, a_mm, b_mm` directly with exact `64 x 64` `(o, o-4)` indices!):
        GLs_c = GL_st.conj() if ic else GL_st
        def _ro(fmt: str, E: t.Tensor) -> t.Tensor:
            v = t.einsum(fmt, GLs_c, E)
            return v.real if ic else v

        # Value Omega_v:
        dtV_c = (1.0 - tV_s * tV_s).to(dt)
        Om_v = (U_L.unsqueeze(2) * dtV_c.unsqueeze(3)).unsqueeze(-1) * W_eff_s.unsqueeze(3).unsqueeze(4)  # (B,Hs,L,m_L,dk_a,dk_j)

        # Key Omega_k:
        S_tk = t.matmul(U_L.unsqueeze(2), S_prev_all)
        U_tk = t.matmul(U_err_all, U_L.transpose(-1, -2).unsqueeze(2))
        P_k = (
            lp1.unsqueeze(-1) * S_tk.unsqueeze(3)
            + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs_s, 1, L, m_L * dk)).view(B, Hs_s, 1, L, m_L, dk)
        ).squeeze(2)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs_s, 1, L, dk * dk)).view(B, Hs_s, 1, L, dk, dk)
        R_prop = (ba_col.unsqueeze(-1) * (le.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut)).squeeze(2)
        Phi_p = -P_k.unsqueeze(-1) * W_eff_s.unsqueeze(3).unsqueeze(3)
        Phi_m = U_tk.squeeze(2).unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(3)
        Psi = (rot.unsqueeze(3).unsqueeze(-1) * Phi_p + rot.conj().unsqueeze(3).unsqueeze(-1) * Phi_m) if (ic and rot is not None) else (Phi_p + Phi_m)
        uK_c = uK.to(dt)
        sa = ((1.0 - tK * tK) / nK).to(dt)
        Om_k = sa.unsqueeze(3).unsqueeze(-1) * (Psi - (Psi * uK_c.unsqueeze(3).unsqueeze(-1)).sum(-2, keepdim=True) * uK_c.unsqueeze(3).unsqueeze(-1))

        out_pair = []
        for op, c_op, Om_seq, tr in ((self.Wk_op, ck, Om_k, tr_k), (self.Wv_op, cv, Om_v, tr_v)):
            p_op = op.params
            ng = op.n_mm_groups
            gP = _ro("bhmj,bhmuvj->uv", tr["E_P"])
            gg0_sl = _ro("bhmj,bhamj->ha", tr["E_g0"].view(B, Hs_s, dk, m_L, dk)).reshape(Hs_s * dk)
            gg4_sl = _ro("bhmj,bhamj->ha", tr["E_g4"].view(B, Hs_s, dk, m_L, dk)).reshape(Hs_s * dk)
            ga = _ro("bhmj,bhmgj->g", tr["E_a"])
            gb = _ro("bhmj,bhmgj->g", tr["E_b"])

            GL_sl_h = op.G_L[sl].view(Hs_s, dk, op.k_L).to(dt)
            Om_u = t.einsum("bhlmaj,hau->bhlmuj", Om_seq, GL_sl_h)
            dE_P = t.einsum("bhlmuj,blv->bhmuvj", Om_u, c_op["x_anc"].to(dt))

            xm0 = c_op["x_mod"]
            xm4 = t.roll(xm0, shifts=4, dims=-1)
            x0_sl = xm0[:, :, sl].view(B, L, Hs_s, dk).to(dt)
            x4_sl = xm4[:, :, sl].view(B, L, Hs_s, dk).to(dt)
            tr["E_g0"] = t.matmul(tr["E_g0"].view(B, Hs_s, dk * m_L, dk), A_suf).reshape(B, Hs_s * dk, m_L, dk) + t.einsum("blha,bhlmaj->bhamj", x0_sl, Om_seq).reshape(B, Hs_s * dk, m_L, dk)
            tr["E_g4"] = t.matmul(tr["E_g4"].view(B, Hs_s, dk * m_L, dk), A_suf).reshape(B, Hs_s * dk, m_L, dk) + t.einsum("blha,bhlmaj->bhamj", x4_sl, Om_seq).reshape(B, Hs_s * dk, m_L, dk)

            # Pullback through full `64 x 64` `W_fold04` rows `sl` (`o = (h_off + h_i)*dk + a`):
            Xi_v = t.einsum("bhlmuj,uv->bhlmvj", Om_u, p_op["P"].to(dt))
            Xi = t.einsum("bhlmvj,pv->bhlmjp", Xi_v, op.G_R.to(dt))                # (B, Hs_s, L, m_L, dk_j, d_in=64)
            Om_ja = Om_seq.permute(0, 1, 2, 3, 5, 4).contiguous()
            g0_h = p_op["g0"][sl].view(Hs_s, dk).to(dt)
            g4_h = p_op["g4"][sl].view(Hs_s, dk).to(dt)
            for hi in range(Hs_s):
                o_idx = t.arange((h_off + hi) * dk, (h_off + hi + 1) * dk, device=self.device)
                Xi[:, hi].index_add_(-1, o_idx % self.d_x, Om_ja[:, hi] * g0_h[hi].view(1, 1, 1, 1, dk))
                Xi[:, hi].index_add_(-1, (o_idx - 4) % self.d_x, Om_ja[:, hi] * g4_h[hi].view(1, 1, 1, 1, dk))

            r_inv_d = c_op["r_mag"] * c_op["inv_denom"]
            g_idx = op.group_idx
            sig_a_ch = t.sigmoid(p_op["a_mm"])[g_idx]
            sig_b_ch = t.sigmoid(p_op["b_mm"])[g_idx]
            da_ch = (xc * r_inv_d * sig_a_ch).to(dt)
            db_ch = -(xm0 * r_inv_d * sig_b_ch).to(dt)
            dEa_ch = t.einsum("bhlmjp,blp->bhmpj", Xi, da_ch)
            dEb_ch = t.einsum("bhlmjp,blp->bhmpj", Xi, db_ch)
            dE_a = t.zeros(B, Hs_s, m_L, ng, dk, dtype=dt, device=self.device)
            dE_b = t.zeros(B, Hs_s, m_L, ng, dk, dtype=dt, device=self.device)
            dE_a.index_add_(3, g_idx, dEa_ch)
            dE_b.index_add_(3, g_idx, dEb_ch)

            tr["E_P"] = t.matmul(tr["E_P"].reshape(B, Hs_s, -1, dk), A_suf).view_as(tr["E_P"]) + dE_P
            tr["E_a"] = t.matmul(tr["E_a"].reshape(B, Hs_s, -1, dk), A_suf).view_as(tr["E_a"]) + dE_a
            tr["E_b"] = t.matmul(tr["E_b"].reshape(B, Hs_s, -1, dk), A_suf).view_as(tr["E_b"]) + dE_b
            out_pair.append({"P": gP, "g0_sl": gg0_sl, "g4_sl": gg4_sl, "a_mm": ga, "b_mm": gb})

        return out_pair[0], out_pair[1]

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
        if not train:
            if valid.any():
                lv = logits[valid]; yv = yw[valid]
                hits = (lv.argmax(dim=-1) == yv).tolist()
                loss_val = float(F.cross_entropy(lv, yv))
            return hits, loss_val

        has_v = bool(valid.any().item())
        dlogits = t.zeros_like(logits)
        if has_v:
            n_v = valid.sum().clamp_min(1).to(logits.dtype)
            probs = F.softmax(logits[valid], dim=-1)
            yw_v = yw[valid]
            probs.scatter_add_(-1, yw_v.unsqueeze(-1), -t.ones((yw_v.shape[0], 1), device=self.device, dtype=logits.dtype))
            dlogits[valid] = probs / n_v

        g_Wo = dlogits.reshape(-1, self.n_cls).T @ R_mix.reshape(-1, self.d)
        g_bo = dlogits.reshape(-1, self.n_cls).sum(0)
        dR_mix = (dlogits @ ap["Wo"]).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)

        has_mm = st["has_mm"]
        x_feat_k = t.zeros((B, W, 1), device=self.device, dtype=xc.dtype) if has_mm else c_k["x_anc"]

        intra_re, cross_re = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
            dR_mix[:, : self.h_re], cb_re, x_feat_k, tK_re, nK_re, K_re, None, None,
            st["rtrl_re"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, xn_phs=xc,
        )
        intra_cp, cross_cp = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
            dR_mix[:, self.h_re :].to(t.complex64), cb_cp, x_feat_k, tK_cp, nK_cp, uK_cp, rot, dphi_dz,
            st["rtrl_cp"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, xn_phs=xc,
        )

        if has_mm:
            gk_re, gv_re = self._advance_mm_helix04_side(
                intra_re["GS_0"], cb_re, xc, c_k, c_v, 0, tK_re, nK_re, K_re, None, tV_re,
                st["rtrl_re"]["U_L"], st["mm_k_re"], st["mm_v_re"],
            )
            gk_cp, gv_cp = self._advance_mm_helix04_side(
                intra_cp["GS_0"], cb_cp, xc, c_k, c_v, self.h_re, tK_cp, nK_cp, uK_cp, rot, tV_cp,
                st["rtrl_cp"]["U_L"], st["mm_k_cp"], st["mm_v_cp"],
            )
        else:
            gWv_re, rg_v_re, rg_k_re = self._advance_static_helix04_side(
                intra_re["GS_0"], cb_re, c_v["x_anc"], xc, 0, tK_re, nK_re, K_re, None, tV_re, st["rtrl_re"]
            )
            gWv_cp, rg_v_cp, rg_k_cp = self._advance_static_helix04_side(
                intra_cp["GS_0"], cb_cp, c_v["x_anc"], xc, self.h_re, tK_cp, nK_cp, uK_cp, rot, tV_cp, st["rtrl_cp"]
            )

        if has_v:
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

            g_Wq = self.Wq_op.bwd_intra(dQr_seq, xc, c_q)
            g_Wk = self.Wk_op.bwd_intra(dKr_seq, xc, c_k)
            g_Wv = self.Wv_op.bwd_intra(dVr_seq, xc, c_v)

            if has_mm:
                for g_dst, p_re, p_cp in ((g_Wk, gk_re, gk_cp), (g_Wv, gv_re, gv_cp)):
                    g_dst["P"].add_(p_re["P"] + p_cp["P"])
                    g_dst["g0"].add_(t.cat([p_re["g0_sl"], p_cp["g0_sl"]], dim=0))
                    g_dst["g4"].add_(t.cat([p_re["g4_sl"], p_cp["g4_sl"]], dim=0))
                    g_dst["a_mm"].add_(p_re["a_mm"] + p_cp["a_mm"])
                    g_dst["b_mm"].add_(p_re["b_mm"] + p_cp["b_mm"])
            else:
                gWk_anc = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.Wk_op.k_R)
                g_Wk["P"].add_(self.Wk_op.G_L.T @ gWk_anc)
                g_Wk["g0"].add_(t.cat([rg_k_re[0], rg_k_cp[0]], dim=0))
                g_Wk["g4"].add_(t.cat([rg_k_re[1], rg_k_cp[1]], dim=0))
                gWv_anc = t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.Wv_op.k_R)
                g_Wv["P"].add_(self.Wv_op.G_L.T @ gWv_anc)
                g_Wv["g0"].add_(t.cat([rg_v_re[0], rg_v_cp[0]], dim=0))
                g_Wv["g4"].add_(t.cat([rg_v_re[1], rg_v_cp[1]], dim=0))

            xc2 = xc.reshape(-1, self.d_x)
            xin2 = xw_in.reshape(-1, self.d_x)
            all_grads: dict[str, t.Tensor] = {}
            for kp, gv in g_Wq.items():
                all_grads[f"Wq.{kp}"] = gv
            for kp, gv in g_Wk.items():
                all_grads[f"Wk.{kp}"] = gv
            for kp, gv in g_Wv.items():
                all_grads[f"Wv.{kp}"] = gv
            all_grads["Wo"] = g_Wo
            all_grads["bo"] = g_bo
            all_grads["Wbeta"] = dB_intra.T @ xin2 + t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0)
            all_grads["bbeta"] = dB_intra.sum(0) + t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0)
            all_grads["Wphs"] = dphs.T @ xc2 + cross_cp["gWphs"].reshape(self.d_cp, self.d_x)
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


def _build_a3_cell(arm: str, seed: int, device: t.device):
    if arm == "1_Physics_R29_1B_Flat1D_GreenRidge":
        return A30.SongRyeonR30RankStressCell("4_Physics_R29_1B_Flat1D_GreenRidge", d_x=64, n_cls=8, seed=seed, device=device)
    if arm == "2_R30_6c_PinStarved_1UBQ_Allosteric_MWC":
        return A30.SongRyeonR30RankStressCell("6c_ChemBio_R30_1B_RealPDB_Fold_HBond_Allosteric_MWC", d_x=64, n_cls=8, seed=seed, device=device)
    if arm in (
        "3a_R31_3_PinDominant_1UBQ_Helix04_Static",
        "3b_R31_3_PinDominant_1UBQ_Helix04_MichaelisMenten",
        "3c_ShuffledPDB_PinDominant_Control",
    ):
        return SongRyeonR31PinDominantRankStressCell(arm, d_x=64, n_cls=8, seed=seed, device=device)
    raise ValueError(arm)


def run_experiment_a3_pindominant(
    device: t.device,
    seeds: list[int],
    deltas: list[int],
    out: dict,
    out_path: Path,
    arms: list[str] = ARMS_A3,
) -> None:
    cfg = {
        1024: {"B": 64, "warmup_win": 20, "train_win": 320, "eval_win": 48, "train_cycles_x_delta": 20.0},
        2048: {"B": 64, "warmup_win": 36, "train_win": 544, "eval_win": 64, "train_cycles_x_delta": 17.0},
    }
    W = 64
    sec = out.setdefault(
        "experiment_a3_d64_equal_8x_pindominant_1UBQ_arena",
        {"pdb_scaffold": "1UBQ_chainA_core64", "config": cfg, "n_entities": 8, "n_classes": 8, "chance_pct": 12.5, "by_delta": {}},
    )

    for delta in deltas:
        d_key = f"Delta_{delta}"
        c = cfg[delta]
        B, ww, tw, ew = c["B"], c["warmup_win"], c["train_win"], c["eval_win"]
        d_sec = sec["by_delta"].setdefault(d_key, {})
        if all(a in d_sec for a in arms):
            continue

        streams = {s: A29.build_regime2_rankstress_stream(delta, B, ww + tw + ew, W, s) for s in seeds}
        for arm in arms:
            if arm in d_sec:
                continue
            per_seed = []
            p_meta = None
            for s in seeds:
                t.set_grad_enabled(False)
                t.manual_seed(s)
                gc.collect()
                if device.type == "cuda":
                    t.cuda.manual_seed_all(s)
                    t.cuda.empty_cache()
                    t.cuda.reset_peak_memory_stats(device)

                X_s, Y_s = streams[s]
                cell = _build_a3_cell(arm, seed=s, device=device)
                if p_meta is None:
                    p_meta = cell.param_summary()
                    assert p_meta["compressed_qkv_total_params"] <= 1536, f"QKV budget exceeded: {p_meta}"
                st = cell.init_state(B)

                for w in range(ww):
                    cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=False)
                _sync_and_peak_mib(device, reset=True)

                t0 = time.perf_counter()
                for w in range(ww, ww + tw):
                    cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=True)
                peak_mib = _sync_and_peak_mib(device, reset=False)
                tr_sec = round(time.perf_counter() - t0, 3)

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
            rec = {
                "param_budget": p_meta,
                "acc_mean_pct": round(statistics.mean(accs), 2),
                "acc_std_pct": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                "seed_accs": accs,
                "post_train_erank_Wk_mean": round(statistics.mean(erk), 2),
                "post_train_erank_Wv_mean": round(statistics.mean(erv), 2),
                "post_train_matrix_rank_Wk": per_seed[0]["matrix_rank_Wk"],
                "post_train_matrix_rank_Wv": per_seed[0]["matrix_rank_Wv"],
                "train_sec_mean": round(statistics.mean(r["train_sec"] for r in per_seed), 3),
                "peak_vram_mib_mean": round(statistics.mean(r["peak_vram_mib"] for r in per_seed), 2),
                "per_seed": per_seed,
            }
            d_sec[arm] = rec
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
            print(
                f"[A-3 1UBQ {d_key:10s} | {arm:48s}] Acc={rec['acc_mean_pct']:6.2f}% +- {rec['acc_std_pct']:5.2f}% "
                f"{accs} | QKV={p_meta['compressed_qkv_total_params']}p | rank={rec['post_train_matrix_rank_Wk']} "
                f"(erank={rec['post_train_erank_Wk_mean']:.1f}) | {rec['train_sec_mean']:.2f}s | {rec['peak_vram_mib_mean']:.1f} MiB",
                flush=True,
            )
        del streams
        gc.collect()
        if device.type == "cuda":
            t.cuda.empty_cache()


def run_smoke_all_arms(device: t.device) -> None:
    """2-window dry-run across all 15 arms of A-3, A-2, and A-1 (`~3s`) to verify zero shape/runtime issues."""
    t.set_grad_enabled(False)
    B, W = 8, 64
    # A-3 arms:
    x64 = t.randn(B, W, 64, device=device)
    y64 = t.randint(-1, 8, (B, W), device=device)
    for arm in ARMS_A3:
        c = _build_a3_cell(arm, 101, device)
        assert c.param_summary()["compressed_qkv_total_params"] <= 1536
        st = c.init_state(B)
        c.step_window(x64, y64, st, train=True)
        c.step_window(x64, y64, st, train=False)
        _ = c.audit_learned_ranks()
    # A-2 arms:
    xr, yw, _ = V31.build_isonorm_regime2_raw_stream(64, B, 3, W, 101, 3.0, t.float32)
    x_rms, x_bio, _ = _precompute_isonorm_gated_streams_causal(xr, device)
    for arm in ARMS_A2:
        t.set_grad_enabled(False)
        r = _build_a2_runner(arm, 33, 64, 101, device)
        st = r.init_state(B)
        xs = x_rms if arm == "1_SongRyeon_R28_Hardcoded_RMS2p6_Gate" else x_bio
        if isinstance(r, A28.SongRyeonR28OverwriteCell):
            _step_r28_cell_fast_train(r, xs[0].to(device), yw[0].to(device), st, True)
        else:
            r.step_window(xs[0].to(device), yw[0].to(device), st, train=True)
        r.step_window(xs[1].to(device), yw[1].to(device), st, train=False)
    # A-1 helpers:
    t.set_grad_enabled(False)
    c1 = A28.SongRyeonR28OverwriteCell(33, 8, 101, device, 4, 8, 4, 4, "subtractive", 0.04, sketch_var_calib=False)
    st1 = c1.init_state(B)
    for side in ("rtrl_re", "rtrl_cp"):
        st1[side]["U_L"] = st1[side]["U_L"][:1].expand(B, 2, 4, 8).clone()
        st1[side]["U_A"] = st1[side]["U_A"][:1].expand(B, 2, 4, 8).clone()
        st1[side]["U_g"] = st1[side]["U_L"]
    _step_r28_cell_fast_train(c1, x_bio[0].to(device), yw[0].to(device), st1, True)
    OmA = V31.build_ergodic_grassmann_skew_generator(st1["rtrl_re"]["U_A"][:1] * math.sqrt(0.5), seed=7202)
    RA = V31.precompute_stiefel_geodesic_step(OmA, 0.0015)
    V31.covariant_parallel_transport_rtrl_state_(st1["rtrl_re"], RA, None)
    _naive_iid_resample_and_covariant_project_(st1["rtrl_cp"], t.Generator().manual_seed(11), device)
    print("SMOKE_ALL_15_ARMS_OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", type=str, default="A1,A2,A3", help="Comma-separated subset of A1,A2,A3")
    ap.add_argument("--smoke", action="store_true", help="Fast 3s dry-run across all 15 arms")
    args = ap.parse_args()
    exps = {x.strip().upper() for x in args.exps.split(",") if x.strip()}

    t.set_grad_enabled(False)
    device = t.device("cuda:0")
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    if args.smoke:
        run_smoke_all_arms(device)
        return
    dev_name = t.cuda.get_device_name(0)
    seeds = [101, 102, 103]

    out_path = HERE / "r31a_three_wounds_arena.json"
    out = {
        "round": "R31A_Camp10_Three_Structural_Wounds_Causal_Arena",
        "device_name": dev_name,
        "locked_seeds": seeds,
        "zero_autograd_enforced_on_all_rtrl_arms": True,
    }
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            out.update(prev)
        except Exception:
            pass

    t_start = time.perf_counter()
    print(f"=== [R31-A THREE WOUNDS ARENA START] Device={dev_name} | Seeds={seeds} | Exps={sorted(exps)} ===", flush=True)
    if "A3" in exps:
        run_experiment_a3_pindominant(device, seeds, [1024, 2048], out, out_path)
    if "A2" in exps:
        run_experiment_a2_isonorm(device, seeds, [1024, 4096], out, out_path)
    if "A1" in exps:
        run_experiment_a1_zeno_16k(device, seeds, out, out_path)

    out["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print(f"=== [R31-A THREE WOUNDS ARENA COMPLETE in {out['total_wall_sec']}s] Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
