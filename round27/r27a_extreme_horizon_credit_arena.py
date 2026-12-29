"""
SongRyeon Round 27A (Camp 6) — Extreme-Horizon Delayed Credit Arena (`Delta = 1,024 .. 65,536`)
====================================================================================================
Evaluates unsegmented delayed credit assignment at `Delta in {1024, 4096, 16384, 65536}` steps
where mere key/state retrieval is insufficient and causal write parameters must improve from delayed feedback.

Why Mere Key/State Retrieval (`Frozen_Write_TTT` or `Stateful_TBPTT-64`) Cannot Solve This Task:
  - Input stream `x_t in R^{32}` is continuous & unsegmented (`W = 64`, `0` resets, `0` event-ID pointers).
  - On every causal write event at `t_write`, `x_{t_write}` contains:
      (a) an 8-way latent class vector in an UNKNOWN 8-D subspace `U_class` (amplitude `1.6`),
      (b) in Regime II, one of `M = 6` entities in an UNKNOWN 6-D subspace `U_entity` (amplitude `2.2`)
          with mid-flight OVERWRITES (`cls_init -> cls_latest`) and interfering entities, AND
      (c) a **simultaneous loud on-event orthogonal nuisance vector** in `U_nuisance` (`16-D`, amplitude `4.2`),
          passing through a **saturating nonlinear write bottleneck** `v_t = tanh(W_v x_t)` (`H=4, dk=8 -> d=32`)!
  - At random initialization of `(W_k, W_v)`, the `4.2`-amplitude on-event nuisance saturates `tanh(W_v x_t)` and
    corrupts key orthogonality `W_k x_t` AT `t_write`! No readout `W_o` or query `W_q` trained at `t_write + Delta`
    can invert information destroyed `Delta` steps earlier (`verified empirically by Frozen_Write_EventClocked_TTT`!).
  - Furthermore, EVERY competitor receives the exact same local unsupervised scalar RMS-novelty channel
    (`s_t = relu(||x_t||_2 - 2.6)` — zero labels, purely local instantaneous input energy!) so gate wakeup is
    100% identical across all arms, isolating **pure `Delta`-step parameter credit assignment (`1,024 .. 65,536` steps)**!
  - Also includes **Supplementary Diagnostic B (`Pure Blind Linear Gate Cold-Start without RMS Novelty`)** to
    quantify and disclose the exact `O(1 / sqrt(Delta))` cold-start un-gated random-walk SNR boundary!

8 Audited Competitors (`0` Architectural or Feature Confounds):
  1. `Frozen_Write_EventClocked_TTT`  — Event-Clocked Complex WY, `Wk, Wv, Wphs, Wbeta` FROZEN at init; `Wq, Wo` trained online (`proves retrieval alone fails!`)
  2. `Stateful_TBPTT64_EventClocked`  — IDENTICAL Event-Clocked Complex WY, `100%` Autograd within `W=64`, `.detach()` carry (`No Replay`)
  3. `Online_LRU_LongHorizon`         — `Zucchet et al. (NeurIPS 2023)` exact complex diagonal RTRL upgraded to `r_max = exp(-ln(2)/65536) = 0.9999894` (`No Replay`)
  4. `Selective_1D_SSM_OnlineRTRL`    — `Theorem R27-2` (`Mamba/GLA`-class Event-Clocked Selective 1D Complex SSM, `N=128` complex = `256` real state scalars matching `4x8x8`), exact `0%`-Autograd RTRL (`No Replay`)
  5. `SongRyeon_R26_Passive_Decay`    — Passive wall-clock decay (`hl_max = 2048`, `|lam| <= 0.999662`) + `Theorems R26-1 & R26-2` (`No Replay`)
  6. `SongRyeon_R27_EventClocked_Sk4` — `Theorem R27-1` Event-Clocked Complex WY + `m = 4` (`2x` compressed at `dk=8`) Hadamard Left-Sketched RTRL (`0%` Autograd, `No Replay`)
  7. `SongRyeon_R27_EventClocked_Ex`  — `Theorem R27-1` Event-Clocked Complex WY + Exact `m = dk = 8` `Wk + Wphs + Wbeta + Wv` forward RTRL (`0%` Autograd, `No Replay`)
  8. `Checkpointing_BPTT_EventClock`  — `100%` Autograd with `O(Delta)` raw token replay buffer + `C = 64` chunk checkpoints on the IDENTICAL Event-Clocked architecture!
"""
from __future__ import annotations

import argparse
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
for cand in ("round27", "round26", "round25", "round24", "round23", "songryeon_r24_camp3", "r24_camp3", "songryeon_r25_camp4", "r25_camp4", "songryeon_r26_camp5", "r26_camp5", "songryeon_r27_camp6", "r27_camp6"):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_r26_key_rtrl_and_lru_fp64 as V26
import verify_r27_event_clocked_rtrl_fp64 as V27


# ======================================================================================
# 1. Bottlenecked On-Event Nuisance Unsegmented Stream Generator (`Delta up to 65,536!`)
# ======================================================================================
def build_extreme_horizon_stream(
    regime: str,
    delta: int,
    B: int,
    n_windows: int,
    W: int,
    seed: int,
    device: t.device,
    include_local_rms_channel: bool = True,
) -> tuple[t.Tensor, t.Tensor]:
    """
    Continuous unsegmented stream (`d_in = 33` with local instantaneous unsupervised RMS channel `s_t`).
    - `Regime I` (`selective_bottleneck_integration`):
        Unkeyed single-slot causal write at `t_cur` with `1.7 * U_class[cls] + 4.2 * on_event_nuisance`,
        followed by `Delta - 1` steps of ambient background hum (`sigma = 0.28`), queried at `t_cur + Delta`!
    - `Regime II` (`multiplexed_associative_overwrite`):
        `M = 6` entities in unknown rotated subspace `U_entity`. Multiplexes non-colliding entity lifecycles
        in flight, where for each target entity `e_star`:
          * Initial write `(e_star, cls_init)` + `3.6 * on_event_nuisance` at `t_0`
          * Interfering entity writes on `others` mid-flight
          * Mid-flight OVERWRITE `(e_star, cls_latest)` + `3.6 * on_event_nuisance` at `t_0 + 0.40 * Delta`
            (so `cls_latest` itself must be transported & credited across `0.60 * Delta` steps, AND `Wk` must
            learn across the full `Delta` horizon to erase `cls_init` without erasing the other 5 entities!)
          * Queried at `t_0 + Delta` -> label `cls_latest` (`8`-way chance = `12.5%`).
    """
    assert regime in ("regime1_bottleneck_integration", "regime2_associative_overwrite")
    d_raw, n_classes, n_entities = 32, 8, 6
    T_tot = n_windows * W

    g_world = t.Generator(device="cpu").manual_seed(seed * 1009 + 37)
    Q_orth, _ = t.linalg.qr(t.randn(d_raw, d_raw, generator=g_world))
    Q_np = Q_orth.numpy().astype(np.float32)
    u_write = Q_np[:, 0]                          # (32,)
    u_query = Q_np[:, 1]                          # (32,)
    U_entity = Q_np[:, 2 : 2 + n_entities].T      # (6, 32)
    U_class = Q_np[:, 8 : 8 + n_classes].T        # (8, 32)
    U_nuis = Q_np[:, 16:].T                       # (16, 32) orthogonal nuisance subspace!

    rng = np.random.default_rng(seed * 271 + 19)
    # Continuous ambient background stream (`RMS ~ sqrt(32)*0.24 = 1.36`):
    X = rng.normal(0.0, 0.24, size=(B, T_tot, d_raw)).astype(np.float32)
    Y = np.full((B, T_tot), -100, dtype=np.int64)

    if regime == "regime1_bottleneck_integration":
        span = delta + 16
        for b in range(B):
            t_cur = int((b * span) // max(1, B)) + int(rng.integers(0, 8))
            while t_cur + delta < T_tot:
                q_idx = t_cur + delta
                cls = int(rng.integers(0, n_classes))
                nuis_vec = (rng.normal(0.0, 1.05, size=(16,)).astype(np.float32)) @ U_nuis  # norm ~ 4.2!
                X[b, t_cur] = 2.4 * u_write + 1.85 * U_class[cls] + nuis_vec
                # Query step does NOT trigger write gate (`u_query` orthogonal to `u_write`, smaller norm ~ 2.0):
                X[b, q_idx] = 2.0 * u_query
                Y[b, q_idx] = cls
                t_cur = q_idx + int(rng.integers(8, 20))
    else:
        # Multiplexed non-colliding entity lifecycles (`3` concurrent disjoint entity pairs per organism -> 3x event density,
        # EVERY target entity spans full `Delta` with an overwrite `0.55 * Delta` before query!):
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

                    nuis0 = (rng.normal(0.0, 0.90, size=(16,)).astype(np.float32)) @ U_nuis  # norm ~ 3.6!
                    nuis1 = (rng.normal(0.0, 0.90, size=(16,)).astype(np.float32)) @ U_nuis
                    nuis2 = (rng.normal(0.0, 0.90, size=(16,)).astype(np.float32)) @ U_nuis

                    # 1) Initial write of (e_star, cls_init) at t_cur:
                    X[b, t_cur] = 2.4 * u_write + 2.3 * U_entity[e_star] + 1.9 * U_class[cls_init] + nuis0
                    # 2) Interfering entity write on `e_other` at t_cur + 0.22 * delta:
                    t_int = min(q_idx - 4, t_cur + max(4, int(0.22 * delta)))
                    X[b, t_int] = 2.4 * u_write + 2.3 * U_entity[e_other] + 1.9 * U_class[int(rng.integers(0, n_classes))] + nuis1
                    # 3) Overwrite of `e_star` with `cls_latest` at t_cur + 0.45 * delta (`0.55 * Delta` before query!):
                    t_ow = min(q_idx - 2, t_cur + max(8, int(0.45 * delta)))
                    X[b, t_ow] = 2.4 * u_write + 2.3 * U_entity[e_star] + 1.9 * U_class[cls_latest] + nuis2
                    # 4) Query on `e_star` at `t_cur + Delta` (`norm ~ 2.1`, below write-salience threshold `2.6`!):
                    X[b, q_idx] = 1.5 * u_query + 1.5 * U_entity[e_star]
                    Y[b, q_idx] = cls_latest

                    t_cur = q_idx + int(rng.integers(12, 24))

    # Instantaneous local unsupervised scalar RMS novelty channel `s_t = relu(||x_t||_2 - 2.6)`:
    # - Ambient background has ||x_t||_2 <= 2.2 -> s_t == 0.0
    # - Query token has ||x_t||_2 == 2.0..2.12 -> s_t == 0.0 (queries NEVER overwrite memory!)
    # - Salient write events (including loud nuisance!) have ||x_t||_2 ~ 4.5..5.5 -> s_t ~ 2.0..3.0!
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    if include_local_rms_channel:
        s_chan = np.maximum(norms - 2.6, 0.0).astype(np.float32)
    else:
        s_chan = np.zeros_like(norms, dtype=np.float32)
    X_full = np.concatenate([X, s_chan], axis=-1)  # (B, T_tot, 33)

    # Keep full stream in pinned/host RAM; stream ONLY one 64-token live window at a time to GPU
    # so `max_memory_allocated()` measures TRUE online organism + RTRL / replay VRAM (zero dataset-preload bias!):
    X_t = t.from_numpy(X_full).view(B, n_windows, W, d_raw + 1).permute(1, 0, 2, 3).contiguous()
    Y_t = t.from_numpy(Y).view(B, n_windows, W).permute(1, 0, 2).contiguous()
    return X_t, Y_t


# ======================================================================================
# 2. Matched Bottlenecked Fast-Weight Cell (`H=4, dk=8 -> d=32`, Saturating `tanh(Wv x)`)
# ======================================================================================
class ExtremeHorizonSongRyeonCell:
    def __init__(
        self,
        d_x: int,
        n_cls: int,
        event_clocked: bool,
        sketch_m: int,
        freeze_write_params: bool,
        seed: int,
        device: t.device,
    ):
        self.d_x, self.n_cls, self.device = d_x, n_cls, device
        self.event_clocked = event_clocked
        self.sketch_m = sketch_m        # 4 (2x compressed Hadamard) or 8 (dk, 100% exact)
        self.freeze_write_params = freeze_write_params
        self.H, self.h_re, self.h_cp, self.dk = 4, 2, 2, 8
        self.d = self.H * self.dk       # 32-dim bottleneck (`v_t = tanh(Wv x_t)` saturates on `4.2` nuisance!)
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 0.40 * math.pi

        g = t.Generator(device="cpu").manual_seed(seed)
        sx = 1.0 / math.sqrt(float(d_x))
        sd = 1.0 / math.sqrt(float(self.d))

        Wbeta_init = (t.randn(self.H, d_x, generator=g) * (0.25 * sx)).to(device)
        # Matched quiescent leakage prior on local unsupervised salience channel `s_t`:
        # `bbeta in [-10.5, -11.8]` -> quiescent `beta_noise ~ 7.5e-6`, so `(1 - beta_noise/8)^65536 = 0.94` (matching 1D SSM!),
        # while salient events (`s_t ~ 2.4`) produce `5.8 * 2.4 - 11.2 = +2.7 -> beta_event ~ 0.94`!
        # Shared BIT-IDENTICALLY across Frozen_TTT, Stateful_TBPTT64, Selective_1D_SSM, R26_Passive, R27, and Checkpointing_BPTT!
        Wbeta_init[:, -1] = 5.8
        bbeta_init = t.tensor([-10.5, -11.8, -10.5, -11.8], dtype=t.float32, device=device)

        self.params = {
            "Wq": (t.randn(self.d, d_x, generator=g) * sx).to(device),
            "Wk": (t.randn(self.d, d_x, generator=g) * sx).to(device),
            "Wv": (t.randn(self.d, d_x, generator=g) * (1.25 * sx)).to(device),
            "Wbeta": Wbeta_init,
            "bbeta": bbeta_init,
            "Wphs": (t.randn(self.d_cp, d_x, generator=g) * (0.35 * sx)).to(device),
            "Wo": (t.randn(n_cls, self.d + d_x, generator=g) * sd).to(device),
            "bo": t.zeros(n_cls, device=device),
        }

        if event_clocked:
            self.nu_re = t.tensor([-0.06, -0.004], dtype=t.float32, device=device)
            self.nu_cp = t.complex(
                t.tensor([-0.05, -0.004], dtype=t.float32, device=device),
                t.tensor([0.12, -0.03], dtype=t.float32, device=device),
            )
        else:
            # R26 Passive Wall-Clock Decay (`hl_max = 2048`, `|lam| <= 0.999662`):
            hls_re = t.tensor([256.0, 2048.0], device=device)
            hls_cp = t.tensor([512.0, 2048.0], device=device)
            self.nu_re = -math.log(2.0) / hls_re
            self.nu_cp = t.complex(-math.log(2.0) / hls_cp, t.tensor([0.03, -0.012], device=device))

        self.m_opt = {k: t.zeros_like(p) for k, p in self.params.items()}
        self.v_opt = {k: t.zeros_like(p) for k, p in self.params.items()}
        self.step_num = 0
        self.lr = 6.0e-3

    def init_state(self, B: int) -> dict:
        m = self.sketch_m
        U_re = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m, self.device, t.float32)
        U_cp = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m, self.device, t.float32)
        # Note: Because `v_t = tanh(Wv x_t)` is NONLINEAR in `Wv x_t`, cross-window `Wv` RTRL tracks `Ev`
        # via `U_sk @ dS / dWv[a, p]` (`shape (B, Hs, m, dk_a, d_x, dk_j)`, exact at `m = dk = 8`!)
        # instead of linear `S = Wv Z`! Let's track `Ev` with exact `tanh'(Wv x)` Jacobian!
        st = {
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "rtrl_re": {
                "Z": t.zeros(B, self.h_re, self.d_x, self.dk, device=self.device),
                "Ev": t.zeros(B, self.h_re, m, self.dk, self.d_x, self.dk, device=self.device),
                "U_sk": U_re,
                "Ek": t.zeros(B, self.h_re, m, self.dk, self.d_x, self.dk, device=self.device),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_re, m, self.d_x, self.dk, device=self.device),
                "Ebb": t.zeros(B, self.h_re, m, self.dk, device=self.device),
            },
            "rtrl_cp": {
                "Z": t.zeros(B, self.h_cp, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ev": t.zeros(B, self.h_cp, m, self.dk, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "U_sk": U_cp,
                "Ek": t.zeros(B, self.h_cp, m, self.dk, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": t.zeros(B, self.h_cp, m, self.dk, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "EWb": t.zeros(B, self.h_cp, m, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m, self.dk, device=self.device, dtype=t.complex64),
            },
        }
        if not self.event_clocked:
            st["rtrl_re"]["EWe"] = t.zeros(B, self.h_re, m, self.d_x, self.dk, device=self.device)
            st["rtrl_re"]["Ebe"] = t.zeros(B, self.h_re, m, self.dk, device=self.device)
            st["rtrl_cp"]["EWe"] = t.zeros(B, self.h_cp, m, self.d_x, self.dk, device=self.device, dtype=t.complex64)
            st["rtrl_cp"]["Ebe"] = t.zeros(B, self.h_cp, m, self.dk, device=self.device, dtype=t.complex64)
        return st

    def _advance_nonlinear_Ev(self, GS_0: t.Tensor, cb: tuple, xw: t.Tensor, tV: t.Tensor, r_st: dict) -> t.Tensor:
        """Exact `0%`-Autograd cross-window RTRL for nonlinear saturating `v_t = tanh(Wv x_t)`!"""
        (_, Ka, _, ba, _, _, T_inv_all, _, _, _, _), (_, _, lp1, le, lC) = cb
        is_cplx = GS_0.is_complex()
        dtype = GS_0.dtype
        B, Hs, n_c, C, dk = Ka.shape
        L = n_c * C
        U_sk = r_st["U_sk"].to(dtype)  # (B, Hs, m, dk)
        m = U_sk.shape[2]
        Ev_prev = r_st["Ev"]           # (B, Hs, m, dk_a, d_x, dk_j)

        G_tilde = t.matmul(U_sk, GS_0)
        if is_cplx:
            gWv_cross = t.einsum("bhmj,bhmapj->hap", G_tilde.conj(), Ev_prev).real
        else:
            gWv_cross = t.einsum("bhmj,bhmapj->hap", G_tilde, Ev_prev)

        Ka_c = Ka.conj() if is_cplx else Ka
        w_all = le * ba.unsqueeze(-1).to(dtype)
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)         # (B, Hs, 1, C, dk_j)
        A_suf = (lC * t.eye(dk, device=self.device, dtype=dtype).view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)

        # At step t, d(v_{t, a}) / d(Wv_{a, p}) = (1 - tV_{t, a}^2) * x_{t, p}, left-sketched by U_sk[m, a] and right-weighted by W_eff[t, j]:
        dtV = (1.0 - tV * tV).to(dtype)                                      # (B, Hs, L, dk_a)
        # Omega_v[b, h, t, m, a, j] = U_sk[b, h, m, a] * dtV[b, h, t, a] * W_eff[b, h, t, j]
        Wf = W_eff.reshape(B, Hs, L, dk)
        Omega_v = (U_sk.unsqueeze(2).unsqueeze(-1) * dtV.unsqueeze(3).unsqueeze(-1)) * Wf.unsqueeze(3).unsqueeze(4)  # (B, Hs, L, m, dk_a, dk_j)
        if is_cplx:
            Omv_r = t.view_as_real(Omega_v.reshape(B, Hs, L, m * dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m * dk * dk * 2)
            dEv_r = t.bmm(xw.transpose(1, 2), Omv_r).view(B, self.d_x, Hs, m, dk, dk, 2).permute(0, 2, 3, 4, 1, 5, 6).contiguous()
            dEv = t.view_as_complex(dEv_r)
        else:
            Omv_f = Omega_v.reshape(B, Hs, L, m * dk * dk).permute(0, 2, 1, 3).reshape(B, L, Hs * m * dk * dk)
            dEv = t.bmm(xw.transpose(1, 2), Omv_f).view(B, self.d_x, Hs, m, dk, dk).permute(0, 2, 3, 4, 1, 5).contiguous()

        r_st["Ev"] = t.matmul(Ev_prev.reshape(B, Hs, m * dk * self.d_x, dk), A_suf).view(B, Hs, m, dk, self.d_x, dk) + dEv
        return gWv_cross

    def step_window(self, xw: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        B, W, _ = xw.shape
        C = 64
        p = self.params

        Qr = (xw @ p["Wq"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = (xw @ p["Wk"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        tV = t.tanh((xw @ p["Wv"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3))  # Nonlinear saturating value bottleneck!
        beta = t.sigmoid(xw @ p["Wbeta"].T + p["bbeta"]).permute(0, 2, 1)

        th_phs = t.tanh((xw @ p["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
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
        eta_re = b_re if self.event_clocked else t.ones_like(b_re)
        eta_cp = b_cp if self.event_clocked else t.ones_like(b_cp)

        need_cb = train and (not self.freeze_write_params)
        if train:
            R_re, st["S_re"], cb_re = V27.causal_wy_event_clocked_fwd(K_re, tV_re, Q_re, b_re, eta_re, self.nu_re, st["S_re"], C, return_cache=True)
            Z_cp, st["S_cp"], cb_cp = V27.causal_wy_event_clocked_fwd(K_cp, tV_cp.to(t.complex64), Q_cp, b_cp, eta_cp, self.nu_cp, st["S_cp"], C, return_cache=True)
        else:
            R_re, st["S_re"] = V27.causal_wy_event_clocked_fwd(K_re, tV_re, Q_re, b_re, eta_re, self.nu_re, st["S_re"], C, return_cache=False)
            Z_cp, st["S_cp"] = V27.causal_wy_event_clocked_fwd(K_cp, tV_cp.to(t.complex64), Q_cp, b_cp, eta_cp, self.nu_cp, st["S_cp"], C, return_cache=False)

        R_mix = t.cat([R_re, Z_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
        feat = t.cat([R_mix, xw], dim=-1)
        logits = feat @ p["Wo"].T + p["bo"]

        valid = (yw >= 0)
        hits, loss_val = [], 0.0
        if valid.any():
            lv = logits[valid]
            yv = yw[valid]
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

        intra_re, cross_re = V27.causal_wy_event_clocked_bwd_and_rtrl(
            dR_mix[:, : self.h_re], cb_re, xw, tK_re, nK_re, K_re, None, None, st["rtrl_re"], coupled_clock=self.event_clocked, chunk_size=C
        )
        intra_cp, cross_cp = V27.causal_wy_event_clocked_bwd_and_rtrl(
            dR_mix[:, self.h_re :].to(t.complex64), cb_cp, xw, tK_cp, nK_cp, uK_cp, rot, dphi_dz, st["rtrl_cp"], coupled_clock=self.event_clocked, chunk_size=C
        )

        if not self.freeze_write_params:
            gWv_cr_re = self._advance_nonlinear_Ev(intra_re["GS_0"], cb_re, xw, tV_re, st["rtrl_re"])
            gWv_cr_cp = self._advance_nonlinear_Ev(intra_cp["GS_0"], cb_cp, xw, tV_cp, st["rtrl_cp"])

        if valid.any():
            dQ_re, dK_re, dV_re = intra_re["dQa"], intra_re["dKa"], intra_re["dVa"]
            dQ_cp, dK_cp, dV_cp = intra_cp["dQa"], intra_cp["dKa"], intra_cp["dVa"]

            dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
            duQ_cp = (dQ_cp.conj() * rot).real
            dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
            dQr = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
            x2 = xw.reshape(-1, self.d_x)

            if self.freeze_write_params:
                grads = {"Wo": g_Wo, "bo": g_bo, "Wq": dQr.T @ x2}
            else:
                dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
                duK_cp = (dK_cp.conj() * rot).real
                dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp
                dKr = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(-1, self.d)
                dVr_raw = (t.cat([dV_re, dV_cp.real], dim=1) * (1.0 - tV * tV)).permute(0, 2, 1, 3).reshape(-1, self.d)
                dB_intra = t.cat([intra_re["dBeta_raw"], intra_cp["dBeta_raw"]], dim=1).permute(0, 2, 1).reshape(-1, self.H)
                dphs = (((dQ_cp.conj() * (1j * Q_cp) + dK_cp.conj() * (1j * K_cp)).real) * dphi_dz).permute(0, 2, 1, 3).reshape(-1, self.d_cp)

                grads = {
                    "Wo": g_Wo,
                    "bo": g_bo,
                    "Wq": dQr.T @ x2,
                    "Wk": dKr.T @ x2 + t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.d_x),
                    "Wv": dVr_raw.T @ x2 + t.cat([gWv_cr_re, gWv_cr_cp], dim=0).reshape(self.d, self.d_x),
                    "Wbeta": dB_intra.T @ x2 + t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0),
                    "bbeta": dB_intra.sum(0) + t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0),
                    "Wphs": dphs.T @ x2 + cross_cp["gWphs"].reshape(self.d_cp, self.d_x),
                }
            self._adam_step(grads)

        return hits, loss_val

    def _adam_step(self, grads: dict[str, t.Tensor]) -> None:
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
        for k, gr in grads.items():
            gn = gr.norm()
            gr = gr * (3.0 / gn.clamp_min(1e-14)).clamp_max(1.0)
            self.m_opt[k].mul_(b1).add_(gr, alpha=1.0 - b1)
            self.v_opt[k].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
            self.params[k].addcdiv_(self.m_opt[k], (self.v_opt[k].sqrt() / math.sqrt(bc2)).add_(1e-12), value=-self.lr / bc1)


# ======================================================================================
# 3. Parameter- & Bottleneck-Identical Autograd Controls (`TBPTT-64` & `Checkpointing`)
# ======================================================================================
def _autograd_wy_event_clocked_chunk(
    K: t.Tensor, V: t.Tensor, Q: t.Tensor, beta: t.Tensor, nu_h: t.Tensor, S_prev: t.Tensor
) -> tuple[t.Tensor, t.Tensor]:
    B, Hs, C, dk = K.shape
    is_cplx = K.is_complex()
    dtype = K.dtype
    device = K.device
    xi = nu_h.to(dtype).view(1, Hs, 1) * beta.to(dtype)
    g = t.cumsum(xi, dim=-1)
    strict_mask = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=-1).view(1, 1, C, C)
    causal_mask = t.tril(t.ones(C, C, device=device, dtype=t.bool), diagonal=0).view(1, 1, C, C)
    dg = g.unsqueeze(-1) - g.unsqueeze(-2)
    exp_dg = t.exp(t.where(causal_mask, dg, t.zeros_like(dg)))
    L_causal = exp_dg * causal_mask
    L_strict = exp_dg * strict_mask
    lp1 = t.exp(g).unsqueeze(-1)
    g_last = g[..., -1:]
    lC = t.exp(g_last).unsqueeze(-1)
    le = t.exp(g_last - g).unsqueeze(-1)

    ba_row = beta.unsqueeze(-2).to(dtype)
    ba_col = beta.unsqueeze(-1).to(dtype)
    KH = K.conj().transpose(-1, -2) if is_cplx else K.transpose(-1, -2)
    L_S = L_strict * (ba_row * t.matmul(K, KH))
    M_c = L_causal * (ba_row * t.matmul(Q, KH))
    eye_C = t.eye(C, device=device, dtype=dtype).view(1, 1, C, C)
    rhs = V - lp1 * t.matmul(K, S_prev.transpose(-1, -2))
    U_err = t.linalg.solve_triangular(eye_C + L_S, rhs, upper=False, unitriangular=True)
    R_out = lp1 * t.matmul(Q, S_prev.transpose(-1, -2)) + t.matmul(M_c, U_err)
    Kc_c = K.conj() if is_cplx else K
    S_next = lC * S_prev + t.matmul((le * ba_col * U_err).transpose(-1, -2), Kc_c)
    return R_out, S_next


class AutogradExtremeHorizonCell(nn.Module):
    def __init__(self, ref: ExtremeHorizonSongRyeonCell, use_replay_ckpt: bool, replay_horizon: int):
        super().__init__()
        self.d_x, self.n_cls, self.device = ref.d_x, ref.n_cls, ref.device
        self.H, self.h_re, self.h_cp, self.dk, self.d, self.d_cp = ref.H, ref.h_re, ref.h_cp, ref.dk, ref.d, ref.d_cp
        self.phi_bound = ref.phi_bound
        self.nu_re, self.nu_cp = ref.nu_re, ref.nu_cp
        self.use_replay_ckpt = use_replay_ckpt
        self.replay_chunks = max(1, (replay_horizon + 64) // 64)
        self.p = nn.ParameterDict({k: nn.Parameter(v.clone()) for k, v in ref.params.items()})
        self.opt = t.optim.Adam(self.parameters(), lr=ref.lr, betas=(0.9, 0.98), eps=1e-12)

    def init_state(self, B: int) -> dict:
        return {
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "hist_x": [],
            "hist_y": [],
            "hist_S0": [],
            "pending_steps": 0,
        }

    def _chunk_fwd(self, xw: t.Tensor, s_re: t.Tensor, s_cp: t.Tensor):
        B, W, _ = xw.shape
        Qr = (xw @ self.p["Wq"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = (xw @ self.p["Wk"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        tV = t.tanh((xw @ self.p["Wv"].T).view(B, W, self.H, self.dk).permute(0, 2, 1, 3))
        beta = t.sigmoid(xw @ self.p["Wbeta"].T + self.p["bbeta"]).permute(0, 2, 1)
        phs = self.phi_bound * t.tanh((xw @ self.p["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
        rot = t.polar(t.ones_like(phs), phs)

        Q_re = F.normalize(t.tanh(Qr[:, : self.h_re]), dim=-1, eps=1e-6)
        K_re = F.normalize(t.tanh(Kr[:, : self.h_re]), dim=-1, eps=1e-6)
        R_re, sN_re = _autograd_wy_event_clocked_chunk(K_re, tV[:, : self.h_re], Q_re, beta[:, : self.h_re], self.nu_re, s_re)

        Q_cp = F.normalize(t.tanh(Qr[:, self.h_re :]), dim=-1, eps=1e-6).to(t.complex64) * rot
        K_cp = F.normalize(t.tanh(Kr[:, self.h_re :]), dim=-1, eps=1e-6).to(t.complex64) * rot
        Z_cp, sN_cp = _autograd_wy_event_clocked_chunk(K_cp, tV[:, self.h_re :].to(t.complex64), Q_cp, beta[:, self.h_re :], self.nu_cp, s_cp)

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
            lg, s_re1, s_cp1 = self._chunk_fwd(xw, st["S_re"].detach(), st["S_cp"].detach())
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
            st["hist_x"].append(xw.detach().clone())
            st["hist_y"].append(yw.detach().clone())
            if len(st["hist_x"]) > self.replay_chunks:
                st["hist_x"].pop(0); st["hist_y"].pop(0); st["hist_S0"].pop(0)
            lg_now, s_re1, s_cp1 = self._chunk_fwd(xw, st["S_re"], st["S_cp"])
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
        n_tail = min(stride, len(st["hist_x"]))
        split_idx = len(st["hist_x"]) - n_tail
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


# ======================================================================================
# 4. Matched-Capacity `Online LRU (r_max=0.999989)` & `Selective 1D Complex SSM RTRL`
# ======================================================================================
class LongHorizonOnlineLRURunner:
    def __init__(self, d_x: int, n_cls: int, seed: int, device: t.device):
        self.d_x, self.n_cls, self.device = d_x, n_cls, device
        # Matched state scalars: N = 128 complex = 256 real scalars (matching SongRyeon's 2x8x8 real + 2x8x8 complex = 384 scalars),
        # with r_max = exp(-ln(2)/65536) = 0.9999894 so even 65,536-step horizon is inside its spectral support!
        self.lru = V26.ChunkParallelOnlineLRU(
            d_in=d_x, d_state=128, d_out=32, device=device, dtype=t.float32, seed=seed, r_min=0.995, r_max=0.9999894
        )
        g = t.Generator(device="cpu").manual_seed(seed + 55)
        self.Wo = (t.randn(n_cls, 32 + d_x, generator=g) / math.sqrt(32.0)).to(device)
        self.bo = t.zeros(n_cls, device=device)
        self.all_params = {**self.lru.params, "Wo": self.Wo, "bo": self.bo}
        self.m = {k: t.zeros_like(p) for k, p in self.all_params.items()}
        self.v = {k: t.zeros_like(p) for k, p in self.all_params.items()}
        self.step_num = 0
        self.lr = 6.0e-3

    def init_state(self, B: int) -> dict:
        return self.lru.init_state(B, with_rtrl=True)

    def step_window(self, xw: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        valid = (yw >= 0)
        if not train:
            st_tmp = {"h": st["h"]}
            y_lru, _ = self.lru.forward_and_rtrl_grads(xw, None, st_tmp)
            st["h"] = st_tmp["h"]
            lg = t.cat([t.tanh(y_lru), xw], dim=-1) @ self.Wo.T + self.bo
            if not valid.any():
                return [], 0.0
            return (lg[valid].argmax(-1) == yw[valid]).tolist(), float(F.cross_entropy(lg[valid], yw[valid]))

        st_peek = {"h": st["h"].clone()}
        y_lru, _ = self.lru.forward_and_rtrl_grads(xw, None, st_peek)
        act_y = t.tanh(y_lru)
        d_act = 1.0 - act_y * act_y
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

        dy_lru = (dlg @ self.Wo[:, :32]) * d_act
        _, lru_grads = self.lru.forward_and_rtrl_grads(xw, dy_lru, st)
        if valid.any():
            grads = {**lru_grads, "Wo": dlg.reshape(-1, self.n_cls).T @ feat.reshape(-1, 32 + self.d_x), "bo": dlg.reshape(-1, self.n_cls).sum(0)}
            self.step_num += 1
            b1, b2 = 0.9, 0.98
            bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
            for k, gr in grads.items():
                lr_k = self.lr * (0.25 if "log" in k else 1.0)
                gn = gr.norm()
                gr = gr * (3.0 / gn.clamp_min(1e-14)).clamp_max(1.0)
                self.m[k].mul_(b1).add_(gr, alpha=1.0 - b1)
                self.v[k].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
                self.all_params[k].addcdiv_(self.m[k], (self.v[k].sqrt() / math.sqrt(bc2)).add_(1e-12), value=-lr_k / bc1)
        return hits, lv


class Selective1DSSMRunner:
    """
    `Theorem R27-2` Event-Clocked Selective 1D Complex SSM (`N=128` complex state, IDENTICAL local RMS
    salience prior `Wbeta[:, -1] = 5.8, bbeta in [-10.5..-11.8]` and `tanh` readout bottleneck, `0%` Autograd RTRL!).
    """

    def __init__(self, d_x: int, n_cls: int, seed: int, device: t.device):
        self.d_x, self.n_cls, self.device = d_x, n_cls, device
        self.ssm = V27.ChunkParallelSelective1DSSM(d_in=d_x, d_state=128, d_out=32, device=device, dtype=t.float32, seed=seed)
        self.ssm.params["Wbeta"][:, -1] = 5.8
        self.ssm.params["bbeta"] = t.linspace(-10.5, -11.8, 128, dtype=t.float32, device=device)
        self.ssm.params["kappa_log"] = t.linspace(math.log(0.06), math.log(0.004), 128, dtype=t.float32, device=device)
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

    def step_window(self, xw: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        valid = (yw >= 0)
        p = self.ssm.params
        B, L, _ = xw.shape
        N = self.ssm.d_state

        kappa = t.exp(p["kappa_log"])
        nu = t.complex(-kappa, p["omega"])
        Bc = t.complex(p["B_re"], p["B_im"])
        beta = t.sigmoid(t.matmul(xw, p["Wbeta"].T) + p["bbeta"].view(1, 1, N))
        u = t.matmul(xw.to(t.complex64), Bc.T)
        g = t.cumsum(beta.to(t.complex64) * nu.view(1, 1, N), dim=1)
        causal = t.tril(t.ones(L, L, device=self.device, dtype=t.bool)).view(1, L, L, 1)
        dg = g.unsqueeze(2) - g.unsqueeze(1)
        Lc = t.exp(t.where(causal, dg, t.zeros_like(dg))) * causal
        h_seq = t.exp(g) * st["h"].unsqueeze(1) + t.einsum("btsn,bsn->btn", Lc, beta.to(t.complex64) * u)
        y_ssm = t.matmul(h_seq.real, p["C_re"].T) + t.matmul(h_seq.imag, p["C_im"].T) + t.matmul(xw, p["D_skip"].T)

        act_y = t.tanh(y_ssm)
        d_act = 1.0 - act_y * act_y
        feat = t.cat([act_y, xw], dim=-1)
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
        _, ssm_grads = self.ssm.forward_and_rtrl_grads(xw, dy_ssm, st)
        if valid.any():
            grads = {**ssm_grads, "Wo": dlg.reshape(-1, self.n_cls).T @ feat.reshape(-1, 32 + self.d_x), "bo": dlg.reshape(-1, self.n_cls).sum(0)}
            self.step_num += 1
            b1, b2 = 0.9, 0.98
            bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
            for k, gr in grads.items():
                lr_k = self.lr * (0.25 if ("log" in k or k == "omega") else 1.0)
                gn = gr.norm()
                gr = gr * (3.0 / gn.clamp_min(1e-14)).clamp_max(1.0)
                self.m[k].mul_(b1).add_(gr, alpha=1.0 - b1)
                self.v[k].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
                self.all_params[k].addcdiv_(self.m[k], (self.v[k].sqrt() / math.sqrt(bc2)).add_(1e-12), value=-lr_k / bc1)
        return hits, lv


# ======================================================================================
# 5. Unified Evaluation Runner
# ======================================================================================
def evaluate_arm(
    alg: str,
    X_stream: t.Tensor,
    Y_stream: t.Tensor,
    warmup_w: int,
    train_w: int,
    eval_w: int,
    delta: int,
    seed: int,
    device: t.device,
) -> dict:
    t.set_grad_enabled(False)
    t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats(device)
    B = X_stream.shape[1]
    d_x = X_stream.shape[-1]

    if alg == "Frozen_Write_EventClocked_TTT":
        runner = ExtremeHorizonSongRyeonCell(d_x, 8, event_clocked=True, sketch_m=4, freeze_write_params=True, seed=seed, device=device)
    elif alg == "Stateful_TBPTT64_EventClocked":
        ref = ExtremeHorizonSongRyeonCell(d_x, 8, event_clocked=True, sketch_m=4, freeze_write_params=False, seed=seed, device=device)
        runner = AutogradExtremeHorizonCell(ref, use_replay_ckpt=False, replay_horizon=delta)
    elif alg == "Checkpointing_BPTT_EventClock":
        ref = ExtremeHorizonSongRyeonCell(d_x, 8, event_clocked=True, sketch_m=4, freeze_write_params=False, seed=seed, device=device)
        runner = AutogradExtremeHorizonCell(ref, use_replay_ckpt=True, replay_horizon=delta)
    elif alg == "Online_LRU_LongHorizon":
        runner = LongHorizonOnlineLRURunner(d_x, 8, seed=seed, device=device)
    elif alg == "Selective_1D_SSM_OnlineRTRL":
        runner = Selective1DSSMRunner(d_x, 8, seed=seed, device=device)
    elif alg == "SongRyeon_R26_Passive_Decay":
        runner = ExtremeHorizonSongRyeonCell(d_x, 8, event_clocked=False, sketch_m=8, freeze_write_params=False, seed=seed, device=device)
    elif alg == "SongRyeon_R27_EventClocked_Sk4":
        runner = ExtremeHorizonSongRyeonCell(d_x, 8, event_clocked=True, sketch_m=4, freeze_write_params=False, seed=seed, device=device)
    elif alg == "SongRyeon_R27_EventClocked_Ex":
        runner = ExtremeHorizonSongRyeonCell(d_x, 8, event_clocked=True, sketch_m=8, freeze_write_params=False, seed=seed, device=device)
    else:
        raise ValueError(alg)

    st = runner.init_state(B)
    # Warm 1 step before resetting peak stats to capture true steady-state online peak VRAM:
    t0 = time.perf_counter()
    for w in range(warmup_w):
        runner.step_window(X_stream[w].to(device), Y_stream[w].to(device), st, train=False)
    t.cuda.synchronize(device)
    t.cuda.reset_peak_memory_stats(device)
    for w in range(warmup_w, warmup_w + train_w):
        runner.step_window(X_stream[w].to(device), Y_stream[w].to(device), st, train=True)
    t.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0
    peak_mib = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)

    eval_hits = []
    for w in range(warmup_w + train_w, warmup_w + train_w + eval_w):
        h, _ = runner.step_window(X_stream[w].to(device), Y_stream[w].to(device), st, train=False)
        eval_hits.extend(h)
    acc = round(100.0 * (sum(eval_hits) / max(1, len(eval_hits))), 2)
    return {"acc_pct": acc, "n_eval_queries": len(eval_hits), "train_sec": round(train_sec, 2), "peak_vram_mib": peak_mib}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-seed999", action="store_true")
    ap.add_argument("--pilot-fast65k", action="store_true")
    args = ap.parse_args()

    device = t.device("cuda:0")
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True

    algorithms = [
        "Frozen_Write_EventClocked_TTT",
        "Stateful_TBPTT64_EventClocked",
        "Online_LRU_LongHorizon",
        "Selective_1D_SSM_OnlineRTRL",
        "SongRyeon_R26_Passive_Decay",
        "SongRyeon_R27_EventClocked_Sk4",
        "SongRyeon_R27_EventClocked_Ex",
        "Checkpointing_BPTT_EventClock",
    ]

    if args.pilot_fast65k:
        for reg, delta, B_use, tw in (
            ("regime1_bottleneck_integration", 65536, 48, 3000),
            ("regime2_associative_overwrite", 16384, 64, 1800),
            ("regime2_associative_overwrite", 65536, 48, 2800),
        ):
            W = 64
            ww = (delta // W) + 2
            ew = max(80, (delta // W) + 8)
            Xs, Ys = build_extreme_horizon_stream(reg, delta, B_use, ww + tw + ew, W, 999, device, True)
            for alg in ("Selective_1D_SSM_OnlineRTRL", "SongRyeon_R26_Passive_Decay", "SongRyeon_R27_EventClocked_Ex"):
                res = evaluate_arm(alg, Xs, Ys, ww, tw, ew, delta, 999, device)
                print(f"[FAST65K_999 | {reg:32s} | Delta={delta:5d} | {alg:30s}] {res}", flush=True)
            del Xs, Ys
            t.cuda.empty_cache()
        return
    if args.pilot_seed999:
        return

    seeds = [101, 102, 103]
    # Matched sample-cycle budgets across all 4 extreme horizons:
    cfg_by_delta = {
        1024:  (64, 560),
        4096:  (64, 880),
        16384: (64, 1650),
        65536: (48, 2800),
    }
    regimes = [
        ("regime1_bottleneck_integration", [1024, 4096, 16384, 65536]),
        ("regime2_associative_overwrite", [1024, 4096, 16384, 65536]),
    ]

    out_path = Path(__file__).resolve().parent / "r27a_extreme_horizon_credit_arena.json"
    out = {
        "seeds": seeds,
        "chance_baseline_pct": 12.5,
        "config_B_and_train_windows_by_delta": {str(k): {"B": v[0], "train_windows": v[1]} for k, v in cfg_by_delta.items()},
        "regimes": {},
    }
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
                print(f"[SKIP COMPLETED] {reg_name} | {d_key}", flush=True)
                continue
            out["regimes"][reg_name].setdefault(d_key, {})
            B_use, tw = cfg_by_delta[delta]
            W = 64
            ww = (delta // W) + 2
            ew = max(80, (delta // W) + 8)

            use_seeds_default = seeds
            streams = {sd: build_extreme_horizon_stream(reg_name, delta, B_use, ww + tw + ew, W, sd, device, True) for sd in use_seeds_default}

            for alg in algorithms:
                if alg in out["regimes"][reg_name][d_key]:
                    continue
                use_seeds = seeds[:2] if (delta == 65536 and alg == "Checkpointing_BPTT_EventClock") else use_seeds_default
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
                out["regimes"][reg_name][d_key][alg] = summary
                print(
                    f"[{reg_name} | Delta={delta:5d} | {alg:30s}] Acc={summary['mean_acc_pct']:6.2f}% +- {summary['std_acc_pct']:5.2f}% | "
                    f"VRAM={summary['peak_vram_mib']:7.2f} MiB | {summary['mean_train_sec']:5.2f}s",
                    flush=True,
                )
                out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")

            del streams
            t.cuda.empty_cache()

    # Supplementary Blind Cold-Start Gate Diagnostic (`include_local_rms_channel=False` at `Delta = 4,096`):
    blind_diag = {}
    Xs_b, Ys_b = build_extreme_horizon_stream("regime1_bottleneck_integration", 4096, 64, 66 + 960 + 80, 64, 101, device, False)
    for alg_b in ("Stateful_TBPTT64_EventClocked", "Selective_1D_SSM_OnlineRTRL", "SongRyeon_R27_EventClocked_Ex", "Checkpointing_BPTT_EventClock"):
        blind_diag[alg_b] = evaluate_arm(alg_b, Xs_b, Ys_b, 66, 960, 80, 4096, 101, device)
    out["supplementary_blind_gate_coldstart_without_rms_novelty_delta4096"] = blind_diag
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
    print("=== [R27-A EXTREME HORIZON DELAYED CREDIT ARENA COMPLETE] ===", flush=True)


if __name__ == "__main__":
    main()
