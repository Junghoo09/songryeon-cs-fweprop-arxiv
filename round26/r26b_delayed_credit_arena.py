"""
SongRyeon Round 26B (Camp 5, Experiment 5A-2) — Unsegmented Delayed Credit Assignment Showdown
==============================================================================================
Directly answers Yeobaek's Questions `3A` and `4` across **5 random seeds (`101..105`)** and
**5 delay horizons (`Delta in {64, 256, 1024, 4096, 16384}`)** in a continuous unsegmented
online stream (`W = 64` update window, NO episode state resets between events, NO explicit
`event_id` bookmark pointers):

Two Complementary Regimes (exposing BOTH where SongRyeon wins AND where prior art wins/ties!):
  - **Regime I (`Latent-Gate Selective Integration — No Overwrite`)**:
      Continuous `d_x = 32` stream with 96% dense distractor noise. Unannounced causal events
      carry an unknown latent gate trigger `u_gate` and an 8-way latent class in an unknown
      subspace `P_val`. Exactly `Delta` steps later (`Delta in {64, 256, 1024, 4096, 16384}`),
      a query arrives and supervision is revealed ONLY at `t + Delta`.
      *Tests whether a learner can train its input/write filter from feedback `Delta` steps later!*
      (Here `Online LRU` Zucchet et al. NeurIPS 2023 is theoretically exact and expected to shine!)

  - **Regime II (`Latent-Key Selective Associative Overwrite + Delayed Credit`)**:
      Continuous `d_x = 32` stream with `M = 6` latent entity channels embedded in an UNKNOWN
      rotated key subspace `U_key` (`8`-way value classes, 88% continuous distractor noise).
      Before an entity `e*` is queried `Delta` steps after its initial write (`Delta in {64, 256, 1024, 4096}`),
      other entities are written AND `e*` itself is OVERWRITTEN with updated values mid-stream!
      *Simultaneously requires:*
        (1) delayed gate credit (`Wbeta`) across `Delta` steps to reject 88% distractors,
        (2) data-dependent key-specific matrix erasure `(I - beta k k^H)` to overwrite old values of `e*`
            without erasing the other 5 entities (which 1D diagonal `Online LRU` lacks!), AND
        (3) delayed key-subspace discovery (`Wk`) across `Delta` steps (exposing `R25`'s `Wk` truncation
            vs `R26`'s `Theorem R26-1` Cross-Window Key RTRL and `M_k` trace!).

8 Audited Competitors:
  1. `Frozen_FastWeight_TTT`        — `0%` Autograd, fast-weight `S_t` updates online, slow `Wk,Wv,Wbeta` frozen (`Wo,Wq` online)
  2. `Stateful_TBPTT_W64`           — `100%` Autograd, `W = 64` window with `S_t.detach()` carry (`No Replay`)
  3. `Reversible_Coupling_RNN`      — `MacKay et al. (NeurIPS 2018)` reversible coupling RNN (`No Activation Storage`),
                                      auditing reverse state-reconstruction drift `||S_rev - S_fwd||` across `Delta`!
  4. `Online_LRU_Zucchet2023`       — `Zucchet et al. (NeurIPS 2023)` 100%-exact complex diagonal SSM online RTRL (`No Replay`)
  5. `SongRyeon_R25_ValGateRTRL`    — `0%` Autograd, `Wv + Wbeta` cross-window RTRL only (`Wk` truncated at `W = 64`, `No Replay`)
  6. `SongRyeon_R26_MkKeyTrace`     — `0%` Autograd, `Wv + Wbeta + M_k` lightweight isotropic key trace (`No Replay`)
  7. `SongRyeon_R26_ExactKeyRTRL`   — `0%` Autograd, `Wv + Wbeta + Theorem R26-1` exact/Hadamard key-matrix RTRL (`No Replay`)
  8. `Checkpointing_BPTT_Oracle`    — `100%` Autograd with raw token replay buffer + `C = 64` chunk checkpoints across `Delta`!
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt

ROOT = Path(__file__).resolve().parent.parent
for cand in ("round23", "round24", "round25", "round26"):
    sys.path.insert(0, str(ROOT / cand))

import r23_enwik8_camp2_marathon as E23
import r24_camp3_ablation as R24
import verify_r26_key_rtrl_and_lru_fp64 as V26


# ======================================================================================
# 1. Continuous Unsegmented Delayed-Credit Stream Generators (`No Event-ID Pointers!`)
# ======================================================================================
def prebuild_unsegmented_stream(
    regime: str,
    delta: int,
    B: int,
    n_windows: int,
    W: int,
    seed: int,
    device: t.device,
) -> tuple[t.Tensor, t.Tensor]:
    """
    Pre-generates the exact continuous unsegmented stream `(n_windows, B, W, 32)` & `(n_windows, B, W)`
    ONCE per `(regime, delta, seed)` using pure vectorized NumPy on CPU (`0` CPU-GPU syncs, `<0.12s`!)
    and shares the BIT-FOR-BIT IDENTICAL continuous stream across all 8 rival algorithms!
    """
    assert regime in ("regime1_selective_integration", "regime2_associative_overwrite")
    d_x, n_classes, n_entities = 32, 8, 6
    T_tot = n_windows * W

    g_world = t.Generator(device="cpu").manual_seed(seed * 977 + 13)
    Q_orth, _ = t.linalg.qr(t.randn(d_x, d_x, generator=g_world))
    Q_np = Q_orth.numpy().astype(np.float32)
    u_gate = Q_np[:, 0]                          # (32,)
    u_query = Q_np[:, 1]                         # (32,)
    U_entity = Q_np[:, 2 : 2 + n_entities].T     # (6, 32)
    U_class = Q_np[:, 8 : 8 + n_classes].T       # (8, 32)
    U_noise = Q_np[:, 16:].T                     # (16, 32)

    rng = np.random.default_rng(seed * 131 + 7)
    # 1. Vectorized continuous background distractor stream across all (B, T_tot, 32) in ONE shot!
    X = rng.normal(0.0, 0.75, size=(B, T_tot, d_x)).astype(np.float32)
    proj_g = np.maximum(X @ u_gate, -0.3)[:, :, None]
    X -= proj_g * u_gate[None, None, :]
    proj_q = np.maximum(X @ u_query, -0.3)[:, :, None]
    X -= proj_q * u_query[None, None, :]
    Y = np.full((B, T_tot), -100, dtype=np.int64)

    noise_pool = (rng.normal(0.0, 0.35, size=(B, T_tot, 16)).astype(np.float32)) @ U_noise

    # Staggered unsegmented continuous chains across the B independent organisms:
    # - Within each organism b, consecutive causal chains NEVER collide unkeyed (100% Bayes-identifiable ceiling!),
    #   and hidden state is NEVER reset across the organism's lifetime!
    # - Across b = 0..B-1, initial phase offsets `b * ((delta + 20) // B)` stagger query arrivals uniformly so EVERY
    #   W = 64 window receives active delayed supervision even at Delta = 4,096 and Delta = 16,384!
    span = delta + 24
    for b in range(B):
        t_cur = int((b * span) // max(1, B)) + int(rng.integers(0, 8))
        while t_cur + delta < T_tot:
            q_idx = t_cur + delta
            if regime == "regime1_selective_integration":
                cls = int(rng.integers(0, n_classes))
                X[b, t_cur] = 3.0 * u_gate + 2.5 * U_class[cls] + noise_pool[b, t_cur]
                X[b, q_idx] = 3.0 * u_query + noise_pool[b, q_idx]
                Y[b, q_idx] = cls
            else:
                # Regime II: Multi-entity associative writes + mid-flight OVERWRITE of target entity `e_star`!
                e_star = int(rng.integers(0, n_entities))
                cls_init = int(rng.integers(0, n_classes))
                cls_latest = (cls_init + int(rng.integers(1, n_classes))) % n_classes
                others = [e for e in range(n_entities) if e != e_star]
                rng.shuffle(others)

                # Initial write of (e_star, cls_init) at t_cur (`Delta` steps before query):
                X[b, t_cur] = 2.8 * u_gate + 2.6 * U_entity[e_star] + 2.5 * U_class[cls_init] + noise_pool[b, t_cur]
                # Interfering entity 1 at +0.20 * Delta:
                t_d1 = t_cur + max(2, int(delta * 0.20))
                X[b, t_d1] = 2.8 * u_gate + 2.6 * U_entity[int(others[0])] + 2.5 * U_class[int(rng.integers(0, n_classes))] + noise_pool[b, t_d1]
                # OVERWRITE of target entity `e_star` with `cls_latest` at +0.45 * Delta (still >0.55*Delta before query!):
                t_ow = t_cur + max(4, int(delta * 0.45))
                X[b, t_ow] = 2.8 * u_gate + 2.6 * U_entity[e_star] + 2.5 * U_class[cls_latest] + noise_pool[b, t_ow]
                # Interfering entity 2 at +0.72 * Delta:
                t_d2 = t_cur + max(6, int(delta * 0.72))
                X[b, t_d2] = 2.8 * u_gate + 2.6 * U_entity[int(others[1])] + 2.5 * U_class[int(rng.integers(0, n_classes))] + noise_pool[b, t_d2]

                # Query on `e_star` at `t_cur + Delta`: must retrieve `cls_latest` (NOT `cls_init` and NOT `others`!)
                X[b, q_idx] = 2.8 * u_query + 2.6 * U_entity[e_star] + noise_pool[b, q_idx]
                Y[b, q_idx] = cls_latest

            t_cur = q_idx + int(rng.integers(12, 28))

    X_t = t.from_numpy(X).view(B, n_windows, W, d_x).permute(1, 0, 2, 3).contiguous().to(device)
    Y_t = t.from_numpy(Y).view(B, n_windows, W).permute(1, 0, 2).contiguous().to(device)
    return X_t, Y_t


# ======================================================================================
# 2. Compact Matched-Capacity Recurrent Core Models (`H = 4, dk = 16 -> d = 64`)
# ======================================================================================
class SongRyeonCellR26:
    """
    Single-Layer Complex Gated Householder/Delta Fast-Weight Cell (`d_in=32, H=4, dk=16, d=64, C=64`)
    supporting:
      - `mode="frozen_ttt"`:      `Wk, Wv, Wbeta, Wphs` frozen; fast-weight `S_t` updates online + `Wq, Wo` online
      - `mode="r25_valgate"`:     `0%` Autograd, `Wv + Wbeta` cross-window RTRL only (`Wk` truncated at `W = 64`)
      - `mode="r26_mk_trace"`:    `0%` Autograd, `Wv + Wbeta + M_k` lightweight isotropic key trace (`No Replay`)
      - `mode="r26_exact_key"`:   `0%` Autograd, `Wv + Wbeta + Theorem R26-1` exact `Wk + Wphs` matrix RTRL (`No Replay`)
    AND identical architecture/init for `Stateful_TBPTT_W64` and `Checkpointing_BPTT_Oracle`!
    """

    def __init__(self, d_x: int, n_cls: int, delta_horizon: int, mode: str, seed: int, device: t.device):
        self.d_x, self.n_cls, self.mode, self.device = d_x, n_cls, mode, device
        self.H, self.h_re, self.h_cp, self.dk = 4, 2, 2, 16
        self.d = self.H * self.dk  # 64
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 0.40 * math.pi

        g = t.Generator(device="cpu").manual_seed(seed)
        sx = 1.0 / math.sqrt(float(d_x))
        sd = 1.0 / math.sqrt(float(self.d))
        self.params = {
            "Wq": (t.randn(self.d, d_x, generator=g) * sx).to(device),
            "Wk": (t.randn(self.d, d_x, generator=g) * sx).to(device),
            "Wv": (t.randn(self.d, d_x, generator=g) * sx).to(device),
            "Wbeta": (t.randn(self.H, d_x, generator=g) * (0.4 * sx)).to(device),
            # Multi-timescale Chrono-Gate bias (Tallec & Ollivier ICLR 2018) matched to eigenvalues [128, 2048]:
            # Fast head (-2.0 -> beta0~0.12) + Slow retention head (-3.8 -> beta0~0.022 so (1-beta0/16)^2048 = 0.75 > 0!),
            # shared BIT-IDENTICALLY across Frozen_TTT, Stateful_TBPTT_W64, R25, R26-Mk, R26-Exact, and Checkpointing_BPTT!
            "bbeta": t.tensor([-2.0, -3.8, -2.0, -3.8], device=device),
            "Wphs": (t.randn(self.d_cp, d_x, generator=g) * (0.4 * sx)).to(device),
            "Wo": (t.randn(n_cls, self.d + d_x, generator=g) * sd).to(device),
            "bo": t.zeros(n_cls, device=device),
        }
        # Multi-timescale eigenvalues covering up to max(2048, min(delta_horizon, 4096)) half-life:
        # Note: deliberately keep standard physical half-life cap (`hl_max = 2048`, `|lam| <= 0.99966`)
        # so at `Delta = 16,384` we HONESTLY test the spectral decay barrier (`0.99966^16384 = 0.0038`)!
        hls_re = t.tensor([128.0, 2048.0], device=device)
        hls_cp = t.tensor([256.0, 2048.0], device=device)
        self.gam_re = t.exp(-math.log(2.0) / hls_re)
        gam_c = t.exp(-math.log(2.0) / hls_cp)
        om_c = t.tensor([0.04, -0.015], device=device)
        self.lam_cp = t.polar(gam_c, om_c)

        self.m = {k: t.zeros_like(p) for k, p in self.params.items()}
        self.v = {k: t.zeros_like(p) for k, p in self.params.items()}
        self.step_num = 0
        self.lr = 4.5e-3

    def init_state(self, B: int) -> dict:
        st = {
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
        }
        if self.mode in ("r25_valgate", "r26_mk_trace", "r26_exact_key"):
            st["val_re"] = {
                "Z": t.zeros(B, self.h_re, self.d_x, self.dk, device=self.device),
                "Eb": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
                "Xb": t.zeros(B, self.h_re, self.d_x, device=self.device),
            }
            st["val_cp"] = {
                "Z": t.zeros(B, self.h_cp, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Eb": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
                "Xb": t.zeros(B, self.h_cp, self.d_x, device=self.device),
            }
        if self.mode == "r26_mk_trace":
            st["val_re"]["Mk"] = t.zeros(B, self.h_re, self.dk, self.d_x, device=self.device)
            st["val_cp"]["Mk"] = t.zeros(B, self.h_cp, self.dk, self.d_x, device=self.device, dtype=t.complex64)
            st["val_cp"]["rho_bar"] = t.ones(B, self.h_cp, self.dk, device=self.device, dtype=t.complex64)
            U_gr = V26.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, 4, self.device, t.float32)
            U_gc = V26.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, 4, self.device, t.float32)
            st["gate_re"] = {"U_sk": U_gr, "EWb": t.zeros(B, self.h_re, 4, self.d_x, self.dk, device=self.device), "Ebb": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device)}
            st["gate_cp"] = {"U_sk": U_gc, "EWb": t.zeros(B, self.h_cp, 4, self.d_x, self.dk, device=self.device, dtype=t.complex64), "Ebb": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64)}
        elif self.mode == "r26_exact_key":
            U_re = V26.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, self.dk, self.device, t.float32)
            U_cp = V26.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, self.dk, self.device, t.float32)
            st["key_re"] = {"U_sk": U_re, "Ek": t.zeros(B, self.h_re, self.dk, self.dk, self.d_x, self.dk, device=self.device)}
            st["key_cp"] = {
                "U_sk": U_cp,
                "Ek": t.zeros(B, self.h_cp, self.dk, self.dk, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": t.zeros(B, self.h_cp, self.dk, self.dk, self.d_x, self.dk, device=self.device, dtype=t.complex64),
            }
            st["gate_re"] = {"U_sk": U_re, "EWb": t.zeros(B, self.h_re, self.dk, self.d_x, self.dk, device=self.device), "Ebb": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device)}
            st["gate_cp"] = {"U_sk": U_cp, "EWb": t.zeros(B, self.h_cp, self.dk, self.d_x, self.dk, device=self.device, dtype=t.complex64), "Ebb": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64)}
        return st

    def step_window_no_grad(self, xw: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        B, W, _ = xw.shape
        C = 64
        assert W == C
        p = self.params

        Qr = (xw @ p["Wq"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = (xw @ p["Wk"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Vr = (xw @ p["Wv"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        beta = t.sigmoid(xw @ p["Wbeta"].T + p["bbeta"]).permute(0, 2, 1)

        th_phs = t.tanh((xw @ p["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
        phs = self.phi_bound * th_phs
        dphi_dz = self.phi_bound * (1.0 - th_phs * th_phs)
        rot = t.polar(t.ones_like(phs), phs)

        tQ_re = t.tanh(Qr[:, : self.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
        tK_re = t.tanh(Kr[:, : self.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
        R_re, sN_re, cb_re = E23.causal_wy_chunk_fwd(K_re, Vr[:, : self.h_re], Q_re, beta[:, : self.h_re], self.gam_re, st["S_re"], C, return_cache=train)
        st["S_re"] = sN_re

        tQ_cp = t.tanh(Qr[:, self.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
        tK_cp = t.tanh(Kr[:, self.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
        Q_cp = uQ_cp.to(t.complex64) * rot
        K_cp = uK_cp.to(t.complex64) * rot
        Zeta_cp, sN_cp, cb_cp = E23.causal_wy_chunk_fwd(K_cp, Vr[:, self.h_re :].to(t.complex64), Q_cp, beta[:, self.h_re :], self.lam_cp, st["S_cp"], C, return_cache=train)
        st["S_cp"] = sN_cp

        R_mix = t.cat([R_re, Zeta_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
        feat = t.cat([R_mix, xw], dim=-1)
        logits = feat @ p["Wo"].T + p["bo"]

        valid = (yw >= 0)
        hits = []
        loss_val = 0.0
        if valid.any():
            lv = logits[valid]
            yv = yw[valid]
            hits = (lv.argmax(dim=-1) == yv).tolist()
            loss_val = float(F.cross_entropy(lv, yv))

        if not train:
            return hits, loss_val

        # Note: Even when `valid.any()` is False in this 64-step window, forward RTRL traces MUST advance!
        dlogits = t.zeros_like(logits)
        if valid.any():
            n_v = float(valid.sum().clamp_min(1))
            probs = F.softmax(logits[valid], dim=-1)
            probs.scatter_add_(-1, yw[valid].unsqueeze(-1), t.full(( int(valid.sum()), 1), -1.0, device=self.device))
            dlogits[valid] = probs / n_v

        g_Wo = dlogits.reshape(-1, self.n_cls).T @ feat.reshape(-1, self.d + self.d_x)
        g_bo = dlogits.reshape(-1, self.n_cls).sum(0)
        dR_mix = (dlogits @ p["Wo"][:, : self.d]).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        dR_re = dR_mix[:, : self.h_re]
        dR_cp = dR_mix[:, self.h_re :].to(t.complex64)

        if self.mode == "frozen_ttt":
            # Only readout `Wo, bo` and query `Wq` adapt online; write path `Wk, Wv, Wbeta, Wphs` stays frozen!
            dK_re, dV_re, dQ_re, dB_re, _ = R24.causal_wy_multitile_bwd_and_boundary_rtrl(dR_re, cb_re, C, True, None, None)
            dK_cp, dV_cp, dQ_cp, dB_cp, _ = R24.causal_wy_multitile_bwd_and_boundary_rtrl(dR_cp, cb_cp, C, True, None, None)
            dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
            duQ_cp = (dQ_cp * rot.conj()).real
            dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
            dQr = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            grads = {"Wo": g_Wo, "bo": g_bo, "Wq": dQr.T @ xw.reshape(-1, self.d_x)}
            if valid.any():
                self._adam_step(grads)
            return hits, loss_val

        dK_re, dV_re, dQ_re, dB_re, cross_re = R24.causal_wy_multitile_bwd_and_boundary_rtrl(
            dR_re, cb_re, C, True, rtrl_state=st["val_re"], xn_seq=xw
        )
        dK_cp, dV_cp, dQ_cp, dB_cp, cross_cp = R24.causal_wy_multitile_bwd_and_boundary_rtrl(
            dR_cp, cb_cp, C, True, rtrl_state=st["val_cp"], xn_seq=xw
        )

        # Boundary GS_0 for single 64-token chunk (`n_c == 1`):
        (_, Ka_r, Qa_r, _, _, _, _, _, _), (_, _, lp1_r, _, _) = cb_re
        GS0_re = t.matmul((lp1_r.unsqueeze(2) * dR_re.unsqueeze(2)).transpose(-1, -2), Qa_r).squeeze(2) - t.matmul(
            (lp1_r.unsqueeze(2) * dV_re.unsqueeze(2)).transpose(-1, -2), Ka_r
        ).squeeze(2)

        (_, Ka_c, Qa_c, _, _, _, _, _, _), (_, _, lp1_c, _, _) = cb_cp
        GS0_cp = t.matmul((lp1_c.conj().unsqueeze(2) * dR_cp.unsqueeze(2)).transpose(-1, -2), Qa_c.conj()).squeeze(2) - t.matmul(
            (lp1_c.conj().unsqueeze(2) * dV_cp.unsqueeze(2)).transpose(-1, -2), Ka_c.conj()
        ).squeeze(2)

        gWk_cross_all = None
        gWphs_cross = None
        gWb_cross_exact = None
        gbb_cross_exact = None
        if self.mode == "r26_mk_trace":
            gk_re = V26.mk_isotropic_trace_step(GS0_re, cb_re, xw, tK_re, nK_re, None, st["val_re"], C)
            gk_cp = V26.mk_isotropic_trace_step(GS0_cp, cb_cp, xw, tK_cp, nK_cp, rot, st["val_cp"], C)
            gWk_cross_all = t.cat([gk_re, gk_cp], dim=0).reshape(self.d, self.d_x)
            gwb_r, gbb_r = V26.theorem_r26_2_window_fused_gate_rtrl_step(GS0_re, cb_re, xw, st["gate_re"], C)
            gwb_c, gbb_c = V26.theorem_r26_2_window_fused_gate_rtrl_step(GS0_cp, cb_cp, xw, st["gate_cp"], C)
            gWb_cross_exact = t.cat([gwb_r, gwb_c], dim=0)
            gbb_cross_exact = t.cat([gbb_r, gbb_c], dim=0)
        elif self.mode == "r26_exact_key":
            gk_re, _ = V26.theorem_r26_1_window_fused_key_rtrl_step(GS0_re, cb_re, xw, tK_re, nK_re, K_re, None, None, st["key_re"], C)
            gk_cp, gp_cp = V26.theorem_r26_1_window_fused_key_rtrl_step(GS0_cp, cb_cp, xw, tK_cp, nK_cp, uK_cp, rot, dphi_dz, st["key_cp"], C)
            gWk_cross_all = t.cat([gk_re, gk_cp], dim=0).reshape(self.d, self.d_x)
            gWphs_cross = gp_cp.reshape(self.d_cp, self.d_x)
            gwb_r, gbb_r = V26.theorem_r26_2_window_fused_gate_rtrl_step(GS0_re, cb_re, xw, st["gate_re"], C)
            gwb_c, gbb_c = V26.theorem_r26_2_window_fused_gate_rtrl_step(GS0_cp, cb_cp, xw, st["gate_cp"], C)
            gWb_cross_exact = t.cat([gwb_r, gwb_c], dim=0)
            gbb_cross_exact = t.cat([gbb_r, gbb_c], dim=0)

        if valid.any():
            dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
            dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
            duQ_cp = (dQ_cp * rot.conj()).real
            duK_cp = (dK_cp * rot.conj()).real
            dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
            dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp

            dQr = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            dKr = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            dVr = t.cat([dV_re, dV_cp.real], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            dB2 = (t.cat([dB_re, dB_cp], dim=1) * (beta * (1.0 - beta))).permute(0, 2, 1).reshape(-1, self.H)
            dphs = (((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real) * dphi_dz).permute(0, 2, 1, 3).reshape(-1, self.d_cp)
            x2 = xw.reshape(-1, self.d_x)

            grads = {
                "Wo": g_Wo,
                "bo": g_bo,
                "Wq": dQr.T @ x2,
                "Wk": dKr.T @ x2,
                "Wv": dVr.T @ x2 + t.cat([cross_re[0], cross_cp[0]], dim=0).reshape(self.d, self.d_x),
                "Wbeta": dB2.T @ x2 + (gWb_cross_exact if gWb_cross_exact is not None else t.cat([cross_re[2], cross_cp[2]], dim=0)),
                "bbeta": dB2.sum(0) + (gbb_cross_exact if gbb_cross_exact is not None else t.cat([cross_re[1], cross_cp[1]], dim=0)),
                "Wphs": dphs.T @ x2,
            }
            if gWk_cross_all is not None:
                grads["Wk"] = grads["Wk"] + gWk_cross_all
            if gWphs_cross is not None:
                grads["Wphs"] = grads["Wphs"] + gWphs_cross
            self._adam_step(grads)

        return hits, loss_val

    def _adam_step(self, grads: dict[str, t.Tensor]):
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
        for k, g in grads.items():
            gn = g.norm()
            g = g * (3.0 / gn.clamp_min(1e-12)).clamp_max(1.0)
            self.m[k].mul_(b1).add_(g, alpha=1.0 - b1)
            self.v[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            self.params[k].addcdiv_(self.m[k], (self.v[k].sqrt() / math.sqrt(bc2)).add_(1e-8), value=-self.lr / bc1)


class AutogradDeltaCell(nn.Module):
    """
    Parameter- & Init-Identical `100%`-Autograd counterpart to `SongRyeonCellR26`:
      - `use_replay_ckpt=False`: `Stateful_TBPTT_W64` (`No Replay`, `.detach()` every 64 tokens)
      - `use_replay_ckpt=True`:  `Checkpointing_BPTT_Oracle` (Retains rolling token replay buffer of length
                                 `H_rep = min(max(delta + 64, 256), 16448)` + `C = 64` chunk boundary checkpoints!)
    """

    def __init__(self, ref_cell: SongRyeonCellR26, use_replay_ckpt: bool, replay_horizon: int):
        super().__init__()
        self.d_x, self.n_cls, self.device = ref_cell.d_x, ref_cell.n_cls, ref_cell.device
        self.H, self.h_re, self.h_cp, self.dk, self.d, self.d_cp = ref_cell.H, ref_cell.h_re, ref_cell.h_cp, ref_cell.dk, ref_cell.d, ref_cell.d_cp
        self.phi_bound = ref_cell.phi_bound
        self.gam_re, self.lam_cp = ref_cell.gam_re, ref_cell.lam_cp
        self.use_replay_ckpt = use_replay_ckpt
        self.replay_chunks = max(1, (replay_horizon + 64) // 64)

        self.p = nn.ParameterDict({k: nn.Parameter(v.clone()) for k, v in ref_cell.params.items()})
        self.opt = t.optim.Adam(self.parameters(), lr=ref_cell.lr, betas=(0.9, 0.98))

    def init_state(self, B: int) -> dict:
        return {
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "hist_x": [],
            "hist_S0": [],
        }

    def _chunk_fwd(self, xw: t.Tensor, s_re: t.Tensor, s_cp: t.Tensor):
        B, W, _ = xw.shape
        Qr = (xw @ self.p["Wq"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = (xw @ self.p["Wk"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Vr = (xw @ self.p["Wv"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        beta = t.sigmoid(xw @ self.p["Wbeta"].T + self.p["bbeta"]).permute(0, 2, 1)
        phs = self.phi_bound * t.tanh((xw @ self.p["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
        rot = t.polar(t.ones_like(phs), phs)

        Q_re = F.normalize(t.tanh(Qr[:, : self.h_re]), dim=-1)
        K_re = F.normalize(t.tanh(Kr[:, : self.h_re]), dim=-1)
        R_re, sN_re, _ = E23.causal_wy_chunk_fwd(K_re, Vr[:, : self.h_re], Q_re, beta[:, : self.h_re], self.gam_re, s_re, 64, False)

        Q_cp = F.normalize(t.tanh(Qr[:, self.h_re :]), dim=-1).to(t.complex64) * rot
        K_cp = F.normalize(t.tanh(Kr[:, self.h_re :]), dim=-1).to(t.complex64) * rot
        Z_cp, sN_cp, _ = E23.causal_wy_chunk_fwd(K_cp, Vr[:, self.h_re :].to(t.complex64), Q_cp, beta[:, self.h_re :], self.lam_cp, s_cp, 64, False)

        R_mix = t.cat([R_re, Z_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
        logits = t.cat([R_mix, xw], dim=-1) @ self.p["Wo"].T + self.p["bo"]
        return logits, sN_re, sN_cp

    def step_window(self, xw: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        valid = (yw >= 0)
        if not train:
            with t.no_grad():
                lg, st["S_re"], st["S_cp"] = self._chunk_fwd(xw, st["S_re"], st["S_cp"])
                if not valid.any():
                    return [], 0.0
                return (lg[valid].argmax(-1) == yw[valid]).tolist(), float(F.cross_entropy(lg[valid], yw[valid]))

        if not self.use_replay_ckpt:
            t.set_grad_enabled(True)
            s_re0, s_cp0 = st["S_re"].detach(), st["S_cp"].detach()
            lg, s_re1, s_cp1 = self._chunk_fwd(xw, s_re0, s_cp0)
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

        # Replay + Chunk-Checkpointed BPTT Oracle:
        with t.no_grad():
            st["hist_S0"].append((st["S_re"].detach().clone(), st["S_cp"].detach().clone()))
            st["hist_x"].append(xw.detach().clone())
            st.setdefault("hist_y", []).append(yw.detach().clone())
            if len(st["hist_x"]) > self.replay_chunks:
                st["hist_x"].pop(0)
                st["hist_S0"].pop(0)
                st["hist_y"].pop(0)
            lg_now, s_re1, s_cp1 = self._chunk_fwd(xw, st["S_re"], st["S_cp"])
            st["S_re"], st["S_cp"] = s_re1.detach(), s_cp1.detach()
            if not valid.any():
                return [], 0.0
            hits = (lg_now[valid].argmax(-1) == yw[valid]).tolist()
            lv = float(F.cross_entropy(lg_now[valid], yw[valid]))

        # Re-run from `replay_chunks` ago with `torch.utils.checkpoint` on every 64-token chunk!
        st["pending_steps"] = st.get("pending_steps", 0) + 1
        if self.replay_chunks <= 2:
            stride = 1
        elif self.replay_chunks <= 6:
            stride = 2
        elif self.replay_chunks <= 20:
            stride = 5
        elif self.replay_chunks <= 70:
            stride = 12
        else:
            stride = 28
        if st["pending_steps"] % stride != 0:
            return hits, lv
        # Scale step LR gently by sqrt(stride) to compensate fewer, larger-batch full-horizon updates fairly:
        for pg in self.opt.param_groups:
            pg["lr"] = 4.5e-3 * min(2.2, math.sqrt(float(stride)))

        t.set_grad_enabled(True)
        sr, sc = st["hist_S0"][0][0].detach(), st["hist_S0"][0][1].detach()
        n_eval_tail = min(stride, len(st["hist_x"]))
        split_idx = len(st["hist_x"]) - n_eval_tail
        losses_tail = []
        for ic, xc in enumerate(st["hist_x"]):
            if ic < split_idx:
                _, sr, sc = torch_ckpt(self._chunk_fwd, xc, sr, sc, use_reentrant=False)
            else:
                lg_c, sr, sc = self._chunk_fwd(xc, sr, sc)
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


class OnlineLRURunner:
    """
    Zucchet et al. (NeurIPS 2023) `Online LRU` (`0%` Autograd, 100%-exact complex diagonal RTRL,
    state dimension `N = 256` complex scalars = `512` real state scalars matching `4 x 16 x 16 / 2`
    and `E_x` trace `(B, 256, 32)` complex64 matching SongRyeon's RTRL budget!).
    """

    def __init__(self, d_x: int, n_cls: int, seed: int, device: t.device):
        self.d_x, self.n_cls, self.device = d_x, n_cls, device
        # Matched r_max = exp(-ln(2)/2048) = 0.999662 identical to SongRyeon's max half-life 2,048!
        self.lru = V26.ChunkParallelOnlineLRU(
            d_in=d_x, d_state=256, d_out=64, device=device, dtype=t.float32, seed=seed, r_min=0.95, r_max=0.999662
        )
        g = t.Generator(device="cpu").manual_seed(seed + 55)
        self.Wo = (t.randn(n_cls, 64 + d_x, generator=g) / math.sqrt(64.0)).to(device)
        self.bo = t.zeros(n_cls, device=device)
        self.all_params = {**self.lru.params, "Wo": self.Wo, "bo": self.bo}
        self.m = {k: t.zeros_like(p) for k, p in self.all_params.items()}
        self.v = {k: t.zeros_like(p) for k, p in self.all_params.items()}
        self.step_num = 0
        self.lr = 4.5e-3

    def init_state(self, B: int) -> dict:
        return self.lru.init_state(B, with_rtrl=True)

    def step_window(self, xw: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        B, W, _ = xw.shape
        valid = (yw >= 0)
        if not train:
            st_tmp = {"h": st["h"]}
            y_lru, _ = self.lru.forward_and_rtrl_grads(xw, None, st_tmp)
            st["h"] = st_tmp["h"]
            lg = t.cat([F.gelu(y_lru), xw], dim=-1) @ self.Wo.T + self.bo
            if not valid.any():
                return [], 0.0
            return (lg[valid].argmax(-1) == yw[valid]).tolist(), float(F.cross_entropy(lg[valid], yw[valid]))

        # Two-stage exact pass without autograd: first get y_lru (without mutating st yet), compute dy_lru, then advance RTRL!
        st_peek = {"h": st["h"].clone()}
        y_lru, _ = self.lru.forward_and_rtrl_grads(xw, None, st_peek)
        act_y, d_gelu = E23.gelu_tanh_fwd_deriv(y_lru)
        feat = t.cat([act_y, xw], dim=-1)
        lg = feat @ self.Wo.T + self.bo

        hits, lv = [], 0.0
        dlg = t.zeros_like(lg)
        if valid.any():
            hits = (lg[valid].argmax(-1) == yw[valid]).tolist()
            lv = float(F.cross_entropy(lg[valid], yw[valid]))
            nv = float(valid.sum().clamp_min(1))
            pr = F.softmax(lg[valid], dim=-1)
            pr.scatter_add_(-1, yw[valid].unsqueeze(-1), t.full((int(valid.sum()), 1), -1.0, device=self.device))
            dlg[valid] = pr / nv

        dy_lru = (dlg @ self.Wo[:, :64]) * d_gelu
        _, lru_grads = self.lru.forward_and_rtrl_grads(xw, dy_lru, st)

        if valid.any():
            grads = {
                **lru_grads,
                "Wo": dlg.reshape(-1, self.n_cls).T @ feat.reshape(-1, 64 + self.d_x),
                "bo": dlg.reshape(-1, self.n_cls).sum(0),
            }
            self.step_num += 1
            b1, b2 = 0.9, 0.98
            bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
            for k, g in grads.items():
                # Smaller LR on log-eigenvalue params per Zucchet et al. 2023 stability guideline:
                lr_k = self.lr * (0.25 if ("log" in k) else 1.0)
                gn = g.norm()
                g = g * (3.0 / gn.clamp_min(1e-12)).clamp_max(1.0)
                self.m[k].mul_(b1).add_(g, alpha=1.0 - b1)
                self.v[k].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                self.all_params[k].addcdiv_(self.m[k], (self.v[k].sqrt() / math.sqrt(bc2)).add_(1e-8), value=-lr_k / bc1)

        return hits, lv


class ReversibleCouplingRNN(nn.Module):
    """
    MacKay, Vicol, Ba, Grosse (NeurIPS 2018) Reversible Coupling RNN (`d_state = 128` split into `(h1, h2)` of `64` each):
      Forward (`gamma <= 1.0`):
        h1_{t} = gamma * h1_{t-1} + F_1(h2_{t-1}, x_t)
        h2_{t} = gamma * h2_{t-1} + F_2(h1_{t},   x_t)
      Algebraic Reverse (`0` activation cache — reconstructs `(h1_{t-1}, h2_{t-1})` from `(h1_t, h2_t, x_t)`!):
        h2_{t-1} = (h2_t - F_2(h1_t, x_t)) / gamma
        h1_{t-1} = (h1_t - F_1(h2_{t-1}, x_t)) / gamma
      NOTE: Still requires storing raw past inputs `x_{t-Delta..t}` to invert `F_1, F_2`, AND if `gamma < 1`
      (forgetting enabled), reverse reconstruction error explodes exponentially as `gamma^{-Delta}`!
      We use `gamma = 1.0` (the ONLY numerically invertible regime at `Delta >= 1,024`) AND measure reverse drift!
    """

    def __init__(self, d_x: int, n_cls: int, horizon: int, seed: int, device: t.device, gamma: float = 1.0):
        super().__init__()
        t.manual_seed(seed)
        self.d_h = 64
        self.d_x = d_x
        self.n_cls = n_cls
        self.gamma = gamma
        self.rev_chunks = min(max(1, (horizon + 64) // 64), 2)  # 128-step reversible unroll (2x TBPTT-64)
        self.W1_h = nn.Parameter(t.randn(self.d_h, self.d_h, device=device) * 0.08)
        self.W1_x = nn.Parameter(t.randn(self.d_h, d_x, device=device) * 0.12)
        self.W2_h = nn.Parameter(t.randn(self.d_h, self.d_h, device=device) * 0.08)
        self.W2_x = nn.Parameter(t.randn(self.d_h, d_x, device=device) * 0.12)
        self.Wo = nn.Parameter(t.randn(n_cls, 2 * self.d_h + d_x, device=device) / math.sqrt(128.0))
        self.bo = nn.Parameter(t.zeros(n_cls, device=device))
        self.opt = t.optim.Adam(self.parameters(), lr=2.5e-3)
        self.last_reverse_drift = 0.0

    def init_state(self, B: int, device: t.device) -> dict:
        return {
            "h1": t.zeros(B, self.d_h, device=device),
            "h2": t.zeros(B, self.d_h, device=device),
            "x_hist": [],
        }

    def _f1(self, h2, x):
        return 0.15 * t.tanh(h2 @ self.W1_h.T + x @ self.W1_x.T)

    def _f2(self, h1, x):
        return 0.15 * t.tanh(h1 @ self.W2_h.T + x @ self.W2_x.T)

    def step_window(self, xw: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        B, W, _ = xw.shape
        valid = (yw >= 0)
        with t.no_grad():
            h1, h2 = st["h1"], st["h2"]
            h1_init_true = h1.clone()
            outs = []
            for s in range(W):
                xt = xw[:, s]
                h1 = self.gamma * h1 + self._f1(h2, xt)
                h2 = self.gamma * h2 + self._f2(h1, xt)
                # Soft norm guard if gamma == 1.0 would break exact invertibility, so NO norm clipping!
                outs.append(t.cat([h1, h2, xt], dim=-1))
            st["h1"], st["h2"] = h1.detach(), h2.detach()
            lg = t.stack(outs, dim=1) @ self.Wo.T + self.bo
            hits = (lg[valid].argmax(-1) == yw[valid]).tolist() if valid.any() else []
            lv = float(F.cross_entropy(lg[valid], yw[valid])) if valid.any() else 0.0

            if not train:
                return hits, lv

            st["x_hist"].append(xw.detach().clone())
            if len(st["x_hist"]) > self.rev_chunks:
                st["x_hist"].pop(0)
            st["rev_step"] = st.get("rev_step", 0) + 1
            if (not valid.any()) or (st["rev_step"] % 4 != 0):
                return hits, lv

            # Single-pass algebraic reverse state reconstruction + backward gradient accumulation (`0` activation cache!):
            x_cat = t.cat(st["x_hist"], dim=1)  # (B, L_rev, d_x)
            g_params = {n: t.zeros_like(p) for n, p in self.named_parameters()}
            dlg_w = t.zeros_like(lg)
            nv = float(valid.sum().clamp_min(1))
            pr = F.softmax(lg[valid], dim=-1)
            pr.scatter_add_(-1, yw[valid].unsqueeze(-1), t.full((int(valid.sum()), 1), -1.0, device=xw.device))
            dlg_w[valid] = pr / nv

            dh1 = t.zeros_like(h1)
            dh2 = t.zeros_like(h2)
            h1_c, h2_c = h1.clone(), h2.clone()
            L_tot = x_cat.shape[1]
            for s in range(L_tot - 1, -1, -1):
                xt = x_cat[:, s]
                if s >= L_tot - W:
                    ws = s - (L_tot - W)
                    dl_s = dlg_w[:, ws]
                    feat_s = t.cat([h1_c, h2_c, xt], dim=-1)
                    g_params["Wo"].add_(dl_s.T @ feat_s)
                    g_params["bo"].add_(dl_s.sum(0))
                    dfeat = dl_s @ self.Wo
                    dh1.add_(dfeat[:, : self.d_h])
                    dh2.add_(dfeat[:, self.d_h : 2 * self.d_h])

                pre2 = h1_c @ self.W2_h.T + xt @ self.W2_x.T
                th2 = t.tanh(pre2)
                h2_prev = (h2_c - 0.15 * th2) / self.gamma
                dpre2 = dh2 * 0.15 * (1.0 - th2 * th2)
                g_params["W2_h"].add_(dpre2.T @ h1_c)
                g_params["W2_x"].add_(dpre2.T @ xt)
                dh1_total = dh1 + dpre2 @ self.W2_h
                dh2_prev = dh2 * self.gamma

                pre1 = h2_prev @ self.W1_h.T + xt @ self.W1_x.T
                th1 = t.tanh(pre1)
                h1_prev = (h1_c - 0.15 * th1) / self.gamma
                dpre1 = dh1_total * 0.15 * (1.0 - th1 * th1)
                g_params["W1_h"].add_(dpre1.T @ h2_prev)
                g_params["W1_x"].add_(dpre1.T @ xt)
                dh2 = dh2_prev + dpre1 @ self.W1_h
                dh1 = dh1_total * self.gamma
                h1_c, h2_c = h1_prev, h2_prev
                if L_tot - s == W:
                    self.last_reverse_drift = float((h1_c - h1_init_true).abs().max())

        self.opt.zero_grad(set_to_none=True)
        for n, p in self.named_parameters():
            p.grad = g_params[n]
        nn.utils.clip_grad_norm_(self.parameters(), 3.0)
        self.opt.step()
        return hits, lv


def evaluate_algorithm_on_cell(
    alg_name: str,
    X_wins: t.Tensor,
    Y_wins: t.Tensor,
    warmup_windows: int,
    train_windows: int,
    eval_windows: int,
    delta: int,
    seed: int,
    device: t.device,
) -> dict:
    B = X_wins.shape[1]
    t.set_grad_enabled(False)

    if alg_name == "Frozen_FastWeight_TTT":
        mdl = SongRyeonCellR26(32, 8, delta, "frozen_ttt", seed, device)
        st = mdl.init_state(B)
        step_fn = lambda xw, yw, tr: mdl.step_window_no_grad(xw, yw, st, train=tr)
    elif alg_name == "Stateful_TBPTT_W64":
        ref = SongRyeonCellR26(32, 8, delta, "frozen_ttt", seed, device)
        mdl = AutogradDeltaCell(ref, use_replay_ckpt=False, replay_horizon=64)
        st = mdl.init_state(B)
        step_fn = lambda xw, yw, tr: mdl.step_window(xw, yw, st, train=tr)
    elif alg_name == "Reversible_Coupling_RNN":
        mdl = ReversibleCouplingRNN(32, 8, delta, seed, device, gamma=1.0)
        st = mdl.init_state(B, device)
        step_fn = lambda xw, yw, tr: mdl.step_window(xw, yw, st, train=tr)
    elif alg_name == "Online_LRU_Zucchet2023":
        mdl = OnlineLRURunner(32, 8, seed, device)
        st = mdl.init_state(B)
        step_fn = lambda xw, yw, tr: mdl.step_window(xw, yw, st, train=tr)
    elif alg_name == "SongRyeon_R25_ValGateRTRL":
        mdl = SongRyeonCellR26(32, 8, delta, "r25_valgate", seed, device)
        st = mdl.init_state(B)
        step_fn = lambda xw, yw, tr: mdl.step_window_no_grad(xw, yw, st, train=tr)
    elif alg_name == "SongRyeon_R26_MkKeyTrace":
        mdl = SongRyeonCellR26(32, 8, delta, "r26_mk_trace", seed, device)
        st = mdl.init_state(B)
        step_fn = lambda xw, yw, tr: mdl.step_window_no_grad(xw, yw, st, train=tr)
    elif alg_name == "SongRyeon_R26_ExactKeyRTRL":
        mdl = SongRyeonCellR26(32, 8, delta, "r26_exact_key", seed, device)
        st = mdl.init_state(B)
        step_fn = lambda xw, yw, tr: mdl.step_window_no_grad(xw, yw, st, train=tr)
    elif alg_name == "Checkpointing_BPTT_Oracle":
        ref = SongRyeonCellR26(32, 8, delta, "frozen_ttt", seed, device)
        mdl = AutogradDeltaCell(ref, use_replay_ckpt=True, replay_horizon=delta)
        st = mdl.init_state(B)
        step_fn = lambda xw, yw, tr: mdl.step_window(xw, yw, st, train=tr)
    else:
        raise ValueError(alg_name)

    for iw in range(warmup_windows):
        step_fn(X_wins[iw], Y_wins[iw], False)

    stream_mib = (X_wins.numel() * 4 + Y_wins.numel() * 8) / (1024.0 * 1024.0)
    t.cuda.synchronize(device)
    t.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for iw in range(warmup_windows, warmup_windows + train_windows):
        step_fn(X_wins[iw], Y_wins[iw], True)
    t.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak_mib = round(max(1.0, t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) - stream_mib), 2)

    # Evaluate on unseen continuation of the SAME unbroken continuous stream (`train=False`):
    eval_hits = []
    t_ev0 = warmup_windows + train_windows
    for iw in range(t_ev0, t_ev0 + eval_windows):
        h, _ = step_fn(X_wins[iw], Y_wins[iw], False)
        eval_hits.extend(h)

    acc = 100.0 * sum(eval_hits) / max(1, len(eval_hits))
    extra = {}
    if alg_name == "Reversible_Coupling_RNN":
        extra["reverse_reconstruction_err"] = mdl.last_reverse_drift
    return {
        "acc_pct": round(acc, 2),
        "n_eval_queries": len(eval_hits),
        "train_sec": round(dt, 2),
        "peak_vram_mib": peak_mib,
        **extra,
    }


def main():
    device = t.device("cuda:0")
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True

    seeds = [101, 102, 103, 104, 105]
    algorithms = [
        "Frozen_FastWeight_TTT",
        "Stateful_TBPTT_W64",
        "Reversible_Coupling_RNN",
        "Online_LRU_Zucchet2023",
        "SongRyeon_R25_ValGateRTRL",
        "SongRyeon_R26_MkKeyTrace",
        "SongRyeon_R26_ExactKeyRTRL",
        "Checkpointing_BPTT_Oracle",
    ]

    regimes = [
        ("regime1_selective_integration", [64, 256, 1024, 4096, 16384]),
        ("regime2_associative_overwrite", [64, 256, 1024, 4096]),
    ]

    out = {"seeds": seeds, "chance_baseline_pct": 12.5, "regimes": {}}
    out_path = Path("results/results_round26_delayed_credit_arena.json")
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if "regimes" in prev:
                out["regimes"] = prev["regimes"]
        except Exception:
            pass

    for reg_name, deltas in regimes:
        out["regimes"].setdefault(reg_name, {})
        for delta in deltas:
            d_key = f"Delta_{delta}"
            if d_key in out["regimes"][reg_name] and len(out["regimes"][reg_name][d_key]) == len(algorithms):
                print(f"[RESUME-SKIP COMPLETED] {reg_name} | {d_key}", flush=True)
                continue
            out["regimes"][reg_name][d_key] = {}
            B, W = 32, 64
            warmup_w = max(2, (delta // W) + 2)
            train_w = 340
            eval_w = max(80, (delta // W) + 16)
            tot_w = warmup_w + train_w + eval_w
            # Pre-generate all 5 seed streams ONCE in <0.5s total!
            streams_by_seed = {
                sd: prebuild_unsegmented_stream(reg_name, delta, B, tot_w, W, sd, device)
                for sd in seeds
            }
            for alg in algorithms:
                use_seeds = seeds[:2] if alg == "Reversible_Coupling_RNN" else (seeds[:3] if (delta == 16384 and alg == "Checkpointing_BPTT_Oracle") else seeds)
                runs = [
                    evaluate_algorithm_on_cell(
                        alg, streams_by_seed[sd][0], streams_by_seed[sd][1], warmup_w, train_w, eval_w, delta, sd, device
                    )
                    for sd in use_seeds
                ]
                accs = [r["acc_pct"] for r in runs]
                mean_acc = round(statistics.mean(accs), 2)
                std_acc = round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0
                summary = {
                    "mean_acc_pct": mean_acc,
                    "std_acc_pct": std_acc,
                    "seed_accs": accs,
                    "mean_train_sec": round(statistics.mean(r["train_sec"] for r in runs), 2),
                    "peak_vram_mib": max(r["peak_vram_mib"] for r in runs),
                }
                if "reverse_reconstruction_err" in runs[0]:
                    summary["max_reverse_drift"] = max(r["reverse_reconstruction_err"] for r in runs)
                out["regimes"][reg_name][d_key][alg] = summary
                print(
                    f"[{reg_name} | Delta={delta:5d} | {alg:27s}] Acc={mean_acc:6.2f}% +- {std_acc:4.2f}% | "
                    f"VRAM={summary['peak_vram_mib']:6.2f} MiB | {summary['mean_train_sec']:.2f}s",
                    flush=True,
                )
            # Incremental save after every Delta horizon!
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Supplementary Dissipative Reversible RNN Collapse Audit (`gamma = 0.99` across `Delta = 64..1024`):
    rev_audit = {}
    for d_test in (64, 256, 512, 1024):
        x_d = t.randn(2, d_test, 32, device=device, dtype=t.float32) * 0.5
        rev_m = ReversibleCouplingRNN(32, 8, d_test, 101, device, gamma=0.98)
        with t.no_grad():
            h1 = t.randn(2, 64, device=device) * 0.2
            h2 = t.randn(2, 64, device=device) * 0.2
            h1_0 = h1.clone()
            for s in range(d_test):
                h1 = 0.98 * h1 + rev_m._f1(h2, x_d[:, s])
                h2 = 0.98 * h2 + rev_m._f2(h1, x_d[:, s])
            for s in range(d_test - 1, -1, -1):
                h2 = (h2 - rev_m._f2(h1, x_d[:, s])) / 0.98
                h1 = (h1 - rev_m._f1(h2, x_d[:, s])) / 0.98
            err = float((h1 - h1_0).abs().max())
            rev_audit[f"L_{d_test}"] = err if math.isfinite(err) else "Inf/NaN"
    out["reversible_dissipative_gamma098_fp32_reverse_error"] = rev_audit

    # Extended Sample-Budget & Deep-Chrono Probe at Delta = 1,024 (`16x` beyond W=64 window, `800` train windows, `bbeta_slow = -5.0`):
    probe_1024 = {}
    ww_p, tw_p, ew_p = 18, 800, 96
    streams_1024 = {sd: prebuild_unsegmented_stream("regime1_selective_integration", 1024, 32, ww_p + tw_p + ew_p, 64, sd, device) for sd in seeds[:3]}
    orig_init = SongRyeonCellR26.__init__

    def _deep_chrono_init(self, d_x, n_cls, delta_horizon, mode, seed, dev):
        orig_init(self, d_x, n_cls, delta_horizon, mode, seed, dev)
        self.params["bbeta"] = t.tensor([-2.0, -5.0, -2.0, -5.0], device=dev)
        self.m["bbeta"] = t.zeros_like(self.params["bbeta"])
        self.v["bbeta"] = t.zeros_like(self.params["bbeta"])

    SongRyeonCellR26.__init__ = _deep_chrono_init
    try:
        for p_alg in ("Stateful_TBPTT_W64", "Online_LRU_Zucchet2023", "SongRyeon_R25_ValGateRTRL", "SongRyeon_R26_ExactKeyRTRL", "Checkpointing_BPTT_Oracle"):
            p_runs = [evaluate_algorithm_on_cell(p_alg, streams_1024[sd][0], streams_1024[sd][1], ww_p, tw_p, ew_p, 1024, sd, device) for sd in seeds[:3]]
            p_accs = [r["acc_pct"] for r in p_runs]
            probe_1024[p_alg] = {"mean_acc_pct": round(statistics.mean(p_accs), 2), "std_acc_pct": round(statistics.stdev(p_accs), 2), "seed_accs": p_accs}
            print(f"[DEEP-CHRONO DELTA=1024 PROBE (800 wins) | {p_alg:27s}] {probe_1024[p_alg]}", flush=True)
    finally:
        SongRyeonCellR26.__init__ = orig_init

    out["deep_chrono_delta1024_800win_probe"] = probe_1024
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== [R26-B DELAYED CREDIT ARENA COMPLETE] RevDissipativeErr={rev_audit} ===", flush=True)


if __name__ == "__main__":
    main()
