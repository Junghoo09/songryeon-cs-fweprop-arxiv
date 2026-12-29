"""
SongRyeon Round 27B (Camp 6) — `93.0M` (`B = 1`) Single-Organism Kernel Fusion, CUDA-Graph Acceleration,
Unconfounded `BF16-SR + Lion` TBPTT Control, & Live `Theorem R27-1` Sketched Key/Gate RTRL Implant
========================================================================================================
Directly addresses Camp 5 (`v3.4.0`) Adversarial Limitations #1 and #2 on `RTX 5080` (`40 Hz` NVML power):

  1. **Closing Camp 5's `B = 1` Digital GPU Speed & Energy Gap (`4.77 ms/tok, 277.9 mJ/tok`)**:
     Diagnoses & eliminates three Camp 5 `B = 1` bottlenecks in `92,984,448`-param (`8L, d=1024, H=16, dk=64`)
     online learning (`0%` Autograd, `<= 2` cached layers, `0.0 MiB` persistent grad dict):
       (a) Eliminates the redundant 3rd FFN + `Wo` + WY-boundary pass per layer (`GS_0` returned directly
           from the single `causal_wy` backward pass — `33%` fewer backward GEMMs, bit-identical math!).
       (b) Pre-packs fused master projection tensors (`W_qkv [3d, d]`, `W_pp [2*d_cp, d]`) in `BF16` so
           `B = 1, W = 64` forward/backward performs **zero** `t.cat` `64 MiB/step` weight-copy allocations
           and **zero** `BF16 <-> FP32` RTRL unpack/repack copies!
       (c) Eliminates per-layer `float(nll)` CPU-GPU stream syncs and captures the entire 8-layer `1-Hop +
           Window-Fused RTRL + Stochastic-Rounding BF16 Lion` step inside a single **`torch.cuda.CUDAGraph`**,
           collapsing ~1,400 small `B = 1` kernel launches to 1 GPU graph replay!

  2. **100% Optimizer- & Precision-Matched Backprop Control (`No AdamW vs Lion Confound!`)**:
     Upgrades `Stateful TBPTT-64` and `Chunk-64 Checkpointing BPTT (L = 8,192)` to use the **EXACT SAME**
     `BF16 Stochastic-Rounding Master + 1-State BF16 Lion` (and `CUDAGraph` for `TBPTT-64`), isolating the
     **pure algorithmic cost of Autograd activation/checkpoint tapes vs Dual-`O(1)` Forward RTRL**!

  3. **Implanting `Theorem R27-1` Event-Clocked Sketched Gate (`EWb`, all 8 layers) + Sketched Key (`Ek`,
     top-2 long-horizon layers `L6..L7`, `m = 2` Hadamard) into the `93.0M` `B = 1` Organism**:
     Replaces Camp 5's dead `Xb` rank-1 gate trace across all 8 layers and implants live `Theorem R27-1`
     into the `93.0M` model while verifying `B = 1` VRAM, `ms/tok`, `mJ/tok`, and real `enwik8` online BPB!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt

ROOT = Path(__file__).resolve().parent.parent
for cand in ("round27", "round26", "round25", "round24", "round23", "songryeon_r24_camp3", "r24_camp3", "songryeon_r25_camp4", "r25_camp4", "songryeon_r26_camp5", "r26_camp5", "songryeon_r27_camp6", "r27_camp6"):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r23_engine_copy as E23
import r24_camp3_ablation as R24
import r25_camp4_11gib_engine as R25
import r26a_b1_organism_cost_gap as A26
import verify_r26_key_rtrl_and_lru_fp64 as V26
import verify_r27_event_clocked_rtrl_fp64 as V27


def fast_bf16_sr_lion_update_(
    p_bf16: t.Tensor,
    m_bf16: t.Tensor,
    g_f32: t.Tensor,
    lr_f: float,
    wd: float,
    max_norm: float,
    rand_buf_i32: t.Tensor,
) -> None:
    """
    CUDA-Graph-safe, zero-sync, pre-allocated-RNG sign-magnitude IEEE-754 Stochastic-Rounding `BF16` Lion update!
    """
    gn = g_f32.norm().clamp_min(1e-12)
    scale = (max_norm / gn).clamp_max(1.0)
    g = g_f32 * scale
    mf = m_bf16.float()
    upd = t.sign(0.9 * mf + 0.1 * g)
    mf.mul_(0.95).add_(g, alpha=0.05)
    m_bf16.copy_(mf.to(t.bfloat16))

    pf = p_bf16.float()
    if wd > 0.0:
        pf.mul_(1.0 - lr_f * wd)
    delta = (-lr_f) * upd
    s = pf + delta
    n_el = s.numel()
    rb = rand_buf_i32[:n_el].random_(0, 65536).view_as(s)
    bits = s.view(t.int32)
    sign_bit = bits & (-2147483648)
    mag_rounded = ((bits & 0x7FFFFFFF) + rb) & 0x7FFF0000
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    out_i32 = t.where(is_nan, bits, sign_bit | mag_rounded)
    p_bf16.copy_((out_i32 >> 16).to(t.int16).view(t.bfloat16))


class SongRyeonR27FusedB1Organism:
    """
    Zero-Copy Fused `BF16-SR` `93.0M` (`8L, d=1024, H=16, dk=64`) Single-Organism Engine (`0%` Autograd):
      - Pre-fused `W_qkv (3d, d)` and `W_pp (2*d_cp, d)` `BF16` master weights (`0` `t.cat` weight copies!)
      - Single-pass WY backward returning `GS_0` directly (`0` duplicate FFN/Wo/WY passes!)
      - Supports:
          * `rtrl_mode = "mk_fast"`: `Zv + Mk` (`~50 MiB` cross-window RTRL state; `Eb/Ephs` omitted at `93M` for max speed)
          * `rtrl_mode = "r27_event_gate_mk"`: Live `Theorem R27-1` Event-Clocked Complex WY + `m_g = 4` (`16x`-sketched) Hadamard Gate RTRL (`EWb/Ebb`) across all 8 layers + `Mk` (`Ephs` omitted at `93M`)
          * `rtrl_mode = "r27_event_sketched"`: **Live `Theorem R27-1` Event-Clocked Complex WY + `m = 4` Hadamard
            Per-Feature Gate RTRL (`EWb`) across all 8 layers + `m = 2` Hadamard Key RTRL (`Ek`) on top layers `L6, L7`**!
      - 100% compatible with `torch.cuda.CUDAGraph()` (`0` CPU-GPU stream syncs inside `step_nograd`!).
    """

    def __init__(self, spec: E23.ScaleSpec, device: t.device, seed: int = 11, rtrl_mode: str = "mk_fast"):
        assert rtrl_mode in ("mk_fast", "r27_event_gate_mk", "r27_event_sketched")
        self.spec = spec
        self.device = device
        self.rtrl_mode = rtrl_mode
        self.vocab_size = 256
        self.D = spec.n_layers
        self.d = spec.d_model
        self.H = spec.n_heads
        self.h_re = self.H // 2
        self.h_cp = self.H - self.h_re
        self.dk = self.d // self.H
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 4.0 * math.pi / 9.0
        self.beta_skip = 0.50
        self.kappa_1hop = 1.25

        # Match exact parameter initialization from SongRyeonR25Engine for enwik8 learning parity:
        ref = R25.SongRyeonR25Engine(spec, 256, device, seed, use_bf16_gemm=True)
        rp = ref.params
        self.params: dict[str, t.Tensor] = {
            "E_in": rp["E_in"].to(t.bfloat16).contiguous(),
            "E_out": rp["E_out"].to(t.bfloat16).contiguous(),
            "ln_out": rp["ln_out"].to(t.bfloat16).contiguous(),
        }
        self.gam_re, self.lam_cp, self.nu_re, self.nu_cp = [], [], [], []
        for l_idx in range(self.D):
            px = f"L{l_idx}."
            self.params[px + "ln1"] = rp[px + "ln1"].to(t.bfloat16).contiguous()
            self.params[px + "conv4"] = rp[px + "conv4"].to(t.bfloat16).contiguous()
            # Pre-fuse [Wq; Wk; Wv] -> (3d, d) and [Wphs; Wphi] -> (2*d_cp, d) ONCE at init (zero runtime t.cat!):
            self.params[px + "W_qkv"] = t.cat([rp[px + "Wq"], rp[px + "Wk"], rp[px + "Wv"]], dim=0).to(t.bfloat16).contiguous()
            self.params[px + "Wo"] = rp[px + "Wo"].to(t.bfloat16).contiguous()
            self.params[px + "Wbeta"] = rp[px + "Wbeta"].to(t.bfloat16).contiguous()
            self.params[px + "bbeta"] = rp[px + "bbeta"].to(t.bfloat16).contiguous()
            self.params[px + "W_pp"] = t.cat([rp[px + "Wphs"], rp[px + "Wphi"]], dim=0).to(t.bfloat16).contiguous()
            self.params[px + "bphi"] = rp[px + "bphi"].to(t.bfloat16).contiguous()
            self.params[px + "ln2"] = rp[px + "ln2"].to(t.bfloat16).contiguous()
            self.params[px + "W1"] = rp[px + "W1"].to(t.bfloat16).contiguous()
            self.params[px + "W2"] = rp[px + "W2"].to(t.bfloat16).contiguous()

            gr, lc = ref.gam_re[l_idx], ref.lam_cp[l_idx]
            self.gam_re.append(gr)
            self.lam_cp.append(lc)
            # Per-event log-eigenvalues calibrated so average beta ~ 0.17 matches multi-scale half-lives:
            self.nu_re.append(t.log(gr) / 0.18)
            self.nu_cp.append(t.log(lc) / 0.18)
        del ref, rp
        gc.collect()
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

        self.num_parameters = sum(p.numel() for p in self.params.values())
        self.m_lion = {k: t.zeros_like(p, dtype=t.bfloat16) for k, p in self.params.items()}
        max_numel = max(p.numel() for p in self.params.values())
        self._rng_i32 = t.empty(max_numel, device=device, dtype=t.int32)
        self._step_t = t.zeros((), device=device, dtype=t.float32)

        base_2d = 2.0e-4 * (512.0 / float(self.d))
        self.lrs_and_meta = {}
        for k, p in self.params.items():
            if k == "E_in" or ("ln" in k) or k.endswith("bbeta") or k.endswith("bphi") or ("conv4" in k):
                lr_v = 2.5e-4
            elif k == "E_out":
                lr_v = 1.8e-4 * (512.0 / float(self.d))
            else:
                lr_v = base_2d
            wd = 0.02 if (p.ndim >= 2 and k != "E_in" and ("conv4" not in k)) else 0.0
            mn = 2.5 * math.sqrt(float(p.numel()) / 192.0)
            self.lrs_and_meta[k] = (lr_v, wd, mn)

    def init_stream_state(self, B: int = 1, with_rtrl: bool = True) -> dict:
        st = {
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device, dtype=t.float32) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device, dtype=t.bfloat16) for _ in range(self.D)],
        }
        if not with_rtrl:
            return st

        st["rtrl_re"], st["rtrl_cp"] = [], []
        for l_idx in range(self.D):
            if self.rtrl_mode == "mk_fast":
                st["rtrl_re"].append({
                    "Z": t.zeros(B, self.h_re, self.d, self.dk, device=self.device, dtype=t.bfloat16),
                    "Eb": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device, dtype=t.bfloat16),
                    "Mk": t.zeros(B, self.h_re, self.dk, self.d, device=self.device, dtype=t.bfloat16),
                })
                st["rtrl_cp"].append({
                    "Z": t.zeros(B, self.h_cp, self.d, self.dk, 2, device=self.device, dtype=t.bfloat16),
                    "Eb": t.zeros(B, self.h_cp, self.dk, self.dk, 2, device=self.device, dtype=t.bfloat16),
                    "Mk": t.zeros(B, self.h_cp, self.dk, self.d, 2, device=self.device, dtype=t.bfloat16),
                    "rho_bar": t.ones(B, self.h_cp, self.dk, device=self.device, dtype=t.complex64),
                })
            else:
                # Theorem R27-1 Event-Clocked RTRL: m_g = 4 Hadamard Gate RTRL across ALL 8 layers,
                # plus m_k = 2 Hadamard Key RTRL (`Ek`) on top associative layers `L6..L7` (and `Mk` on `L0..L5`)!
                m_g = 4
                U_gr = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_g, self.device, t.float32)
                U_gc = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_g, self.device, t.float32)
                dre = {
                    "Z": t.zeros(B, self.h_re, self.d, self.dk, device=self.device, dtype=t.float32),
                    "U_g": U_gr,
                    "EWb": t.zeros(B, self.h_re, m_g, self.d, self.dk, device=self.device, dtype=t.float32),
                    "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device, dtype=t.float32),
                }
                dcp = {
                    "Z": t.zeros(B, self.h_cp, self.d, self.dk, device=self.device, dtype=t.complex64),
                    "U_g": U_gc,
                    "EWb": t.zeros(B, self.h_cp, m_g, self.d, self.dk, device=self.device, dtype=t.complex64),
                    "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
                }
                if self.rtrl_mode == "r27_event_sketched" and l_idx >= self.D - 2:
                    m_k = 2
                    dre["U_k"] = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_k, self.device, t.float32)
                    dre["Ek"] = t.zeros(B, self.h_re, m_k, self.dk, self.d, self.dk, device=self.device, dtype=t.float32)
                    dcp["U_k"] = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_k, self.device, t.float32)
                    dcp["Ek"] = t.zeros(B, self.h_cp, m_k, self.dk, self.d, self.dk, device=self.device, dtype=t.complex64)
                else:
                    dre["Mk"] = t.zeros(B, self.h_re, self.dk, self.d, device=self.device, dtype=t.bfloat16)
                    dcp["Mk"] = t.zeros(B, self.h_cp, self.dk, self.d, 2, device=self.device, dtype=t.bfloat16)
                    dcp["rho_bar"] = t.ones(B, self.h_cp, self.dk, device=self.device, dtype=t.complex64)
                st["rtrl_re"].append(dre)
                st["rtrl_cp"].append(dcp)
        return st

    def _update_dict_inplace(self, grads: dict[str, t.Tensor], lr_scale: float = 1.0) -> None:
        for k, g in grads.items():
            lr_v, wd, mn = self.lrs_and_meta[k]
            fast_bf16_sr_lion_update_(self.params[k], self.m_lion[k], g, float(lr_v * lr_scale), wd, mn, self._rng_i32)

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

        # ZERO weight concatenation! Single BF16 Tensor-Core GEMM on pre-fused W_qkv and W_pp!
        Qr_raw, Kr_raw, Vr = (xn_g @ p[px + "W_qkv"].T).float().chunk(3, dim=-1)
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
        if self.rtrl_mode == "mk_fast":
            R_re, sN_re, cache_re = E23.causal_wy_chunk_fwd(K_re, V_re, Q_re, b_re, self.gam_re[l_idx], st["re"][l_idx], 64, True)
            Zeta_cp, sN_cp, cache_cp = E23.causal_wy_chunk_fwd(K_cp, V_cp, Q_cp, b_cp, self.lam_cp[l_idx], st["cp"][l_idx], 64, True)
        else:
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
            l_idx, H_in, rstd1, x_pad, xn_g, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
            th_phs.to(t.bfloat16), phs_ge, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cache_cp,
            th_phi.to(t.bfloat16), phi_h, Zeta_rot, Y_mix_g, H_mid, zn_g, rstd2, act_g, d_gelu.to(t.bfloat16),
        )
        return H_out, dH_dir, head_grads, nll_t, cache

    def _bwd_layer(self, dH_out: t.Tensor, cache: tuple, st: dict, advance_rtrl: bool, need_weight_grads: bool):
        (
            l_idx, H_in, rstd1, x_pad_g, xn_g, beta,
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

        # Single-pass WY backward (`L = C = 64` at `B = 1` -> `n_c = 1`!), NO duplicate FFN/Wo/WY passes!
        gWk_cr, gWv_cr, gWb_cr, gbb_cr = None, None, None, None
        if self.rtrl_mode == "mk_fast":
            dK_re, dV_re, dQ_re, dB_re, _ = R24.causal_wy_multitile_bwd_and_boundary_rtrl(dR_re, cache_re, 64, True, None, None)
            dK_cp, dV_cp, dQ_cp, dB_cp, _ = R24.causal_wy_multitile_bwd_and_boundary_rtrl(G_zeta, cache_cp, 64, True, None, None)
            dB_raw_re = dB_re * (beta[:, : self.h_re] * (1.0 - beta[:, : self.h_re]))
            dB_raw_cp = dB_cp * (beta[:, self.h_re :] * (1.0 - beta[:, self.h_re :]))
            if advance_rtrl:
                gWv_cr, gWk_cr, gWb_cr, gbb_cr = self._advance_mk_fast_bf16(
                    l_idx, dR_re, dV_re, cache_re, G_zeta, dV_cp, cache_cp, xn_g, tK_re, nK_re, tK_cp, nK_cp, rot_in, st
                )
        else:
            xn_f = xn_g.float()
            dK_re, dV_re, dQ_re, dB_raw_re, cr_re = self._event_clocked_bwd_and_sketched_rtrl(
                l_idx, False, dR_re, cache_re, xn_f, tK_re, nK_re, K_re, None, st["rtrl_re"][l_idx], advance_rtrl
            )
            dK_cp, dV_cp, dQ_cp, dB_raw_cp, cr_cp = self._event_clocked_bwd_and_sketched_rtrl(
                l_idx, True, G_zeta, cache_cp, xn_f, tK_cp, nK_cp, uK_cp, rot_in, st["rtrl_cp"][l_idx], advance_rtrl
            )
            if advance_rtrl:
                gWv_cr = t.cat([cr_re["gWv"], cr_cp["gWv"]], dim=0).reshape(self.d, self.d)
                gWk_cr = t.cat([cr_re["gWk"], cr_cp["gWk"]], dim=0).reshape(self.d, self.d)
                gWb_cr = t.cat([cr_re["gWb"], cr_cp["gWb"]], dim=0)
                gbb_cr = t.cat([cr_re["gbb"], cr_cp["gbb"]], dim=0)

        dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
        dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
        duQ_cp = (dQ_cp * rot_in.conj()).real
        duK_cp = (dK_cp * rot_in.conj()).real
        dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
        dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp

        dQr_g = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dKr_g = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dVr_g = t.cat([dV_re, dV_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
        dQKV_g = t.cat([dQr_g, dKr_g, dVr_g], dim=-1)  # (B, L, 3d)

        phs_mask = phs_ge.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3).float()
        th_phs_f = th_phs_g.float()
        d_phs_raw = (phs_mask * ((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs_f * th_phs_f) * self.phi_bound
        dPP_g = t.cat([d_phs_raw.to(t.bfloat16), d_phi_pre.to(t.bfloat16)], dim=-1)  # (B, L, 2*d_cp)
        dBeta_f = t.cat([dB_raw_re, dB_raw_cp], dim=1).permute(0, 2, 1)              # (B, L, H)
        dBeta_g = dBeta_f.to(t.bfloat16)

        if need_weight_grads:
            xn2 = xn_g.reshape(-1, self.d)
            g_qkv = (dQKV_g.reshape(-1, 3 * self.d).T @ xn2).float()
            if gWk_cr is not None:
                g_qkv[self.d : 2 * self.d].add_(gWk_cr)
            if gWv_cr is not None:
                g_qkv[2 * self.d :].add_(gWv_cr)
            g_blk[px + "W_qkv"] = g_qkv
            g_blk[px + "W_pp"] = (dPP_g.reshape(-1, 2 * self.d_cp).T @ xn2).float()
            g_wb = (dBeta_g.reshape(-1, self.H).T @ xn2).float()
            g_bb = dBeta_f.reshape(-1, self.H).sum(0)
            if gWb_cr is not None:
                g_wb.add_(gWb_cr)
                g_bb.add_(gbb_cr)
            g_blk[px + "Wbeta"] = g_wb
            g_blk[px + "bbeta"] = g_bb

        # Single fused dxn contraction across W_qkv, W_pp, Wbeta!
        dxn = (dQKV_g @ p[px + "W_qkv"] + dPP_g @ p[px + "W_pp"] + dBeta_g @ p[px + "Wbeta"]).float()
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

    def _advance_mk_fast_bf16(self, l_idx, dR_re, dV_re, cb_re, G_zeta, dV_cp, cb_cp, xn_g, tK_re, nK_re, tK_cp, nK_cp, rot_in, st):
        """Native BF16 Tensor-Core RTRL readout & advance (`0` FP32 unpack/repack copies of 50 MiB traces!)."""
        r_re, r_cp = st["rtrl_re"][l_idx], st["rtrl_cp"][l_idx]
        (_, Ka_r, Qa_r, ba_r, T_inv_r, U_err_r, _, KKh_r, _), (Ls_r, _, lp1_r, le_r, lC_r) = cb_re
        (_, Ka_c, Qa_c, ba_c, T_inv_c, U_err_c, _, KKh_c, _), (Ls_c, _, lp1_c, le_c, lC_c) = cb_cp
        B, Hs, _, C, dk = Ka_r.shape

        GS0_re = (t.matmul((lp1_r.unsqueeze(2) * dR_re.unsqueeze(2)).transpose(-1, -2), Qa_r) - t.matmul((lp1_r.unsqueeze(2) * dV_re.unsqueeze(2)).transpose(-1, -2), Ka_r)).squeeze(2)
        GS0_cp = (t.matmul((lp1_c.conj().unsqueeze(2) * G_zeta.unsqueeze(2)).transpose(-1, -2), Qa_c.conj()) - t.matmul((lp1_c.conj().unsqueeze(2) * dV_cp.unsqueeze(2)).transpose(-1, -2), Ka_c.conj())).squeeze(2)

        # Real head BF16 readout & advance:
        GS0_re_bf = GS0_re.to(t.bfloat16)
        gWv_re = t.matmul(GS0_re_bf, r_re["Z"].transpose(-1, -2)).float().sum(0)
        gbb_re = (GS0_re_bf.float() * r_re["Eb"].float()).sum((0, -1, -2))
        W_eff_r = t.matmul(T_inv_r.transpose(-1, -2), (le_r.unsqueeze(2) * ba_r.unsqueeze(-1)) * Ka_r).squeeze(2)  # (B, Hs, C, dk)
        A_r = (lC_r * t.eye(dk, device=self.device).view(1, 1, dk, dk) - t.matmul((lp1_r * Ka_r.squeeze(2)).transpose(-1, -2), W_eff_r))
        Wr_bf = W_eff_r.permute(0, 2, 1, 3).reshape(B, C, Hs * dk).to(t.bfloat16)
        dZ_r = t.bmm(xn_g.transpose(1, 2), Wr_bf).view(B, self.d, Hs, dk).permute(0, 2, 1, 3)
        r_re["Z"].copy_(t.matmul(r_re["Z"], A_r.to(t.bfloat16)) + dZ_r)

        # Complex head BF16-packed (..., 2) readout & advance:
        Z_cp_c = t.view_as_complex(r_cp["Z"].float().contiguous())
        Eb_cp_c = t.view_as_complex(r_cp["Eb"].float().contiguous())
        gWv_cp = t.matmul(GS0_cp, Z_cp_c.conj().transpose(-1, -2)).real.sum(0)
        gbb_cp = (GS0_cp.conj() * Eb_cp_c).real.sum((0, -1, -2))
        Ka_cc = Ka_c.conj()
        W_eff_c = t.matmul(T_inv_c.transpose(-1, -2), (le_c.unsqueeze(2) * ba_c.unsqueeze(-1).to(t.complex64)) * Ka_cc).squeeze(2)
        A_c = (lC_c * t.eye(dk, device=self.device, dtype=t.complex64).view(1, 1, dk, dk) - t.matmul((lp1_c * Ka_c.squeeze(2)).transpose(-1, -2), W_eff_c))
        Wc_bf = t.view_as_real(W_eff_c).permute(0, 2, 1, 3, 4).reshape(B, C, Hs * dk * 2).to(t.bfloat16)
        dZ_c_bf = t.bmm(xn_g.transpose(1, 2), Wc_bf).view(B, self.d, Hs, dk, 2).permute(0, 2, 1, 3, 4)
        Z_cp_next = t.matmul(Z_cp_c, A_c) + t.view_as_complex(dZ_c_bf.float().contiguous())
        r_cp["Z"].copy_(t.view_as_real(Z_cp_next).to(t.bfloat16))

        # Mk isotropic key trace advance:
        work_re = {"Mk": r_re["Mk"].float()}
        work_cp = {"Mk": t.view_as_complex(r_cp["Mk"].float().contiguous()), "rho_bar": r_cp["rho_bar"]}
        xn_f = xn_g.float()
        gWk_re = V26.mk_isotropic_trace_step(GS0_re, cb_re, xn_f, tK_re, nK_re, None, work_re, 64)
        gWk_cp = V26.mk_isotropic_trace_step(GS0_cp, cb_cp, xn_f, tK_cp, nK_cp, rot_in, work_cp, 64)
        r_re["Mk"].copy_(work_re["Mk"].to(t.bfloat16))
        r_cp["Mk"].copy_(t.view_as_real(work_cp["Mk"]).to(t.bfloat16))
        r_cp["rho_bar"].copy_(work_cp["rho_bar"])

        gWv = t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.d)
        gWk = t.cat([gWk_re, gWk_cp], dim=0).reshape(self.d, self.d)
        gbb = t.cat([gbb_re, gbb_cp], dim=0)
        gWb = t.zeros(self.H, self.d, device=self.device)
        return gWv, gWk, gWb, gbb

    def _event_clocked_bwd_and_sketched_rtrl(self, l_idx, is_cplx, G_R, cb, xn_f, tK, nK, uK, rot, r_st, advance_rtrl):
        """
        Theorem R27-1 Event-Clocked intra-chunk manual adjoint + `m = 4` Hadamard Gate RTRL (`EWb`) across all 8 layers
        + `m = 2` Hadamard Key RTRL (`Ek`) on top layers `L6..L7` (and `Mk` on `L0..L5`)!
        """
        (S_prev_all, Ka, Qa, ba, ea, nu_h, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        dtype = G_R.dtype
        B, Hs, n_c, C, dk = Ka.shape
        L = C

        lp1_c = lam_pow1.conj() if is_cplx else lam_pow1
        le_c = lam_end.conj() if is_cplx else lam_end
        lC_c = lam_C.conj() if is_cplx else lam_C
        gRa = G_R.reshape(B, Hs, 1, C, dk)
        ba_row = ba.unsqueeze(-2).to(dtype)
        ba_col = ba.unsqueeze(-1).to(dtype)
        Qa_c = Qa.conj() if is_cplx else Qa
        Ka_c = Ka.conj() if is_cplx else Ka
        Mc_H = M_causal_all.conj().transpose(-1, -2) if is_cplx else M_causal_all.transpose(-1, -2)
        Tinv_H = T_inv_all.conj().transpose(-1, -2) if is_cplx else T_inv_all.transpose(-1, -2)
        Ue_H = U_err_all.conj().transpose(-1, -2) if is_cplx else U_err_all.transpose(-1, -2)
        Sp_c = S_prev_all.conj() if is_cplx else S_prev_all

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

        # Cross-window readout & advance:
        Z_prev = r_st["Z"]
        cross["gWv"] = t.matmul(GS_0, Z_prev.conj().transpose(-1, -2)).real.sum(0) if is_cplx else t.matmul(GS_0, Z_prev.transpose(-1, -2)).sum(0)
        Ug = r_st["U_g"].to(dtype)
        m_g = Ug.shape[2]
        Gg = t.matmul(Ug, GS_0)
        if is_cplx:
            cross["gWb"] = t.einsum("bhmj,bhmpj->hp", Gg.conj(), r_st["EWb"]).real
            cross["gbb"] = (Gg.conj() * r_st["Ebb"]).real.sum((0, -1, -2))
        else:
            cross["gWb"] = t.einsum("bhmj,bhmpj->hp", Gg, r_st["EWb"])
            cross["gbb"] = (Gg * r_st["Ebb"]).sum((0, -1, -2))

        w_all = lam_end * ba_col
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)
        eye_dk = t.eye(dk, device=self.device, dtype=dtype)
        A_suf = (lam_C * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)

        if is_cplx:
            Wr = t.view_as_real(W_eff.squeeze(2).permute(0, 2, 1, 3).contiguous()).reshape(B, L, Hs * dk * 2)
            dZ = t.view_as_complex(t.bmm(xn_f.transpose(1, 2), Wr).view(B, self.d, Hs, dk, 2).permute(0, 2, 1, 3, 4).contiguous())
        else:
            Wr = W_eff.squeeze(2).permute(0, 2, 1, 3).reshape(B, L, Hs * dk)
            dZ = t.bmm(xn_f.transpose(1, 2), Wr).view(B, self.d, Hs, dk).permute(0, 2, 1, 3).contiguous()
        r_st["Z"].copy_(t.matmul(Z_prev, A_suf) + dZ)

        # Theorem R27-1 m_g = 4 Gate RTRL advance across ALL 8 layers:
        S_tg = t.matmul(Ug.unsqueeze(2), S_prev_all)
        U_tg = t.matmul(U_err_all, Ug.transpose(-1, -2).unsqueeze(2))
        P_g = lam_pow1.unsqueeze(-1) * S_tg.unsqueeze(3) + t.matmul(L_strict * ba_row, (U_tg.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, 1, C, m_g * dk)).view(B, Hs, 1, C, m_g, dk)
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

        # Key RTRL (`Ek` with `m_k = 2` on `L6..L7`, lightweight `Mk` on `L0..L5`):
        if "Ek" in r_st:
            Uk = r_st["U_k"].to(dtype)
            m_k = Uk.shape[2]
            Gk = t.matmul(Uk, GS_0)
            cross["gWk"] = t.einsum("bhmj,bhmapj->hap", Gk.conj(), r_st["Ek"]).real if is_cplx else t.einsum("bhmj,bhmapj->hap", Gk, r_st["Ek"])
            S_tk = t.matmul(Uk.unsqueeze(2), S_prev_all)
            U_tk = t.matmul(U_err_all, Uk.transpose(-1, -2).unsqueeze(2))
            P_k = lam_pow1.unsqueeze(-1) * S_tk.unsqueeze(3) + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, 1, C, m_k * dk)).view(B, Hs, 1, C, m_k, dk)
            Phi_p = -P_k.unsqueeze(-1) * W_eff.unsqueeze(4).unsqueeze(4)
            Phi_m = U_tk.unsqueeze(-1).unsqueeze(-1) * (ba_col.unsqueeze(-1) * A_t_end).unsqueeze(4)
            Psi = (rot.unsqueeze(2).unsqueeze(4).unsqueeze(-1) * Phi_p + rot.conj().unsqueeze(2).unsqueeze(4).unsqueeze(-1) * Phi_m) if (is_cplx and rot is not None) else (Phi_p + Phi_m)
            s_a = ((1.0 - tK * tK) / nK).reshape(B, Hs, 1, C, 1, dk, 1).to(dtype)
            uK_c = uK.reshape(B, Hs, 1, C, dk).to(dtype)
            uPsi = (Psi * uK_c.unsqueeze(4).unsqueeze(-1)).sum(-2, keepdim=True)
            Omk = s_a * (Psi - uPsi * uK_c.unsqueeze(4).unsqueeze(-1))
            if is_cplx:
                Omk_r = t.view_as_real(Omk.reshape(B, Hs, L, m_k * dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, L, Hs * m_k * dk * dk * 2)
                dEk = t.view_as_complex(t.bmm(xn_f.transpose(1, 2), Omk_r).view(B, self.d, Hs, m_k, dk, dk, 2).permute(0, 2, 3, 4, 1, 5, 6).contiguous())
            else:
                Omk_f = Omk.reshape(B, Hs, L, m_k * dk * dk).permute(0, 2, 1, 3).reshape(B, L, Hs * m_k * dk * dk)
                dEk = t.bmm(xn_f.transpose(1, 2), Omk_f).view(B, self.d, Hs, m_k, dk, dk).permute(0, 2, 3, 4, 1, 5).contiguous()
            r_st["Ek"].copy_(t.matmul(r_st["Ek"].reshape(B, Hs, m_k * dk * self.d, dk), A_suf).view(B, Hs, m_k, dk, self.d, dk) + dEk)
        else:
            cb_compat = (
                (S_prev_all, Ka, Qa, ba, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all),
                (L_strict, L_causal, lam_pow1.squeeze(2), lam_end.squeeze(2), lam_C.squeeze(2)),
            )
            if is_cplx:
                wcp = {"Mk": t.view_as_complex(r_st["Mk"].float().contiguous()), "rho_bar": r_st["rho_bar"]}
                cross["gWk"] = V26.mk_isotropic_trace_step(GS_0, cb_compat, xn_f, tK, nK, rot, wcp, 64)
                r_st["Mk"].copy_(t.view_as_real(wcp["Mk"]).to(t.bfloat16))
                r_st["rho_bar"].copy_(wcp["rho_bar"])
            else:
                wre = {"Mk": r_st["Mk"].float()}
                cross["gWk"] = V26.mk_isotropic_trace_step(GS_0, cb_compat, xn_f, tK, nK, None, wre, 64)
                r_st["Mk"].copy_(wre["Mk"].to(t.bfloat16))

        return dKa, dVa, dQa, dBeta_raw, cross

    def train_step_nograd(self, x: t.Tensor, y: t.Tensor, st: dict, out_nll_buf: t.Tensor, lr_scale: float = 1.0) -> None:
        """Zero-Sync 8-layer `1-Hop + RTRL + BF16-SR Lion` sweep (100% CUDA-Graph capturable!)."""
        assert not t.is_grad_enabled()
        H_cur = self.params["E_in"][x].float()
        prev_bundle = None

        for l_idx in range(self.D):
            H_out, dH_dir_cur, head_g, nll_t, cur_cache = self._fwd_layer(l_idx, H_cur, y, st)
            if prev_bundle is not None:
                prev_idx, dH_self_prev, prev_cache = prev_bundle
                _, dH_sculpt = self._bwd_layer(dH_dir_cur, cur_cache, st, advance_rtrl=False, need_weight_grads=False)
                dH_tot = (1.0 - self.beta_skip) * dH_self_prev + self.beta_skip * dH_dir_cur + self.kappa_1hop * dH_sculpt
                g_prev, dH_sc_prev = self._bwd_layer(dH_tot, prev_cache, st, advance_rtrl=True, need_weight_grads=True)
                if prev_idx == 0:
                    dE_in = t.zeros((256, self.d), device=self.device, dtype=t.float32)
                    dE_in.index_add_(0, x.reshape(-1), (dH_tot + dH_sc_prev).reshape(-1, self.d))
                    g_prev["E_in"] = dE_in
                self._update_dict_inplace(g_prev, lr_scale)
                prev_bundle = None
                del prev_cache, g_prev

            if l_idx == self.D - 1:
                out_nll_buf.copy_(nll_t)
                g_top, _ = self._bwd_layer(dH_dir_cur, cur_cache, st, advance_rtrl=True, need_weight_grads=True)
                g_top.update(head_g)
                self._update_dict_inplace(g_top, lr_scale)
                del cur_cache, g_top
            else:
                prev_bundle = (l_idx, dH_dir_cur, cur_cache)
            H_cur = H_out


class UnconfoundedBF16SRLionTBPTT(t.nn.Module):
    """
    100%-Autograd `Stateful TBPTT-64` & `Chunk-64 Checkpointing BPTT` upgraded to the EXACT SAME
    `BF16 Stochastic-Rounding Master Weights + 1-State BF16 Lion` as `SongRyeon R26/R27`!
    Eliminates all `FP32 AdamW` vs `BF16 Lion` optimizer/precision confounds!
    """

    def __init__(self, spec: E23.ScaleSpec, device: t.device, seed: int = 11):
        super().__init__()
        ref = E23.ExactBackpropR23Baseline(spec, 256, device, seed=seed, use_conv4=True, unrot_v_cp=True)
        self.spec = spec
        self.device = device
        self.D, self.d, self.H, self.dk = ref.D, ref.d, ref.H, ref.dk
        self.h_re, self.h_cp, self.d_cp = ref.h_re, ref.h_cp, ref.d_cp
        self.phi_bound = ref.phi_bound
        self.gam_re, self.lam_cp = ref.gam_re, ref.lam_cp

        # Convert EVERY parameter to BF16 master!
        self.E_in = t.nn.Parameter(ref.E_in.detach().to(t.bfloat16).clone())
        self.E_out = t.nn.Parameter(ref.E_out.detach().to(t.bfloat16).clone())
        self.ln_out = t.nn.Parameter(ref.ln_out.detach().to(t.bfloat16).clone())
        self.layers = t.nn.ModuleList()
        for blk in ref.layers:
            d_blk = t.nn.ParameterDict({
                "ln1": t.nn.Parameter(blk["ln1"].detach().to(t.bfloat16).clone()),
                "conv4": t.nn.Parameter(blk["conv4"].detach().to(t.bfloat16).clone()),
                "W_qkv": t.nn.Parameter(t.cat([blk["Wq"], blk["Wk"], blk["Wv"]], dim=0).detach().to(t.bfloat16).clone()),
                "Wo": t.nn.Parameter(blk["Wo"].detach().to(t.bfloat16).clone()),
                "Wbeta": t.nn.Parameter(blk["Wbeta"].detach().to(t.bfloat16).clone()),
                "bbeta": t.nn.Parameter(blk["bbeta"].detach().to(t.bfloat16).clone()),
                "W_pp": t.nn.Parameter(t.cat([blk["Wphs"], blk["Wphi"]], dim=0).detach().to(t.bfloat16).clone()),
                "bphi": t.nn.Parameter(blk["bphi"].detach().to(t.bfloat16).clone()),
                "ln2": t.nn.Parameter(blk["ln2"].detach().to(t.bfloat16).clone()),
                "W1": t.nn.Parameter(blk["W1"].detach().to(t.bfloat16).clone()),
                "W2": t.nn.Parameter(blk["W2"].detach().to(t.bfloat16).clone()),
            })
            self.layers.append(d_blk)
        del ref
        gc.collect()
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

        self.m_lion = {n: t.zeros_like(p, dtype=t.bfloat16) for n, p in self.named_parameters()}
        max_el = max(p.numel() for p in self.parameters())
        self._rng_i32 = t.empty(max_el, device=device, dtype=t.int32)
        base_2d = 2.0e-4 * (512.0 / float(self.d))
        self.meta = {}
        for n, p in self.named_parameters():
            lr_v = 2.5e-4 if ("E_in" in n or "ln" in n or "bbeta" in n or "bphi" in n or "conv4" in n) else (1.8e-4 * (512.0 / float(self.d)) if "E_out" in n else base_2d)
            wd = 0.02 if (p.ndim >= 2 and "E_in" not in n and "conv4" not in n) else 0.0
            self.meta[n] = (float(lr_v), wd, 2.5 * math.sqrt(float(p.numel()) / 192.0))

    def init_stream_state(self, B: int = 1) -> dict:
        return {
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device, dtype=t.float32) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device, dtype=t.bfloat16) for _ in range(self.D)],
        }

    def _chunk_fwd(self, xc: t.Tensor, re_list: list, cp_list: list, cv_list: list):
        B, L = xc.shape
        H_cur = self.E_in[xc]
        n_re, n_cp, n_cv = [], [], []
        for l_idx, blk in enumerate(self.layers):
            xf = H_cur.float()
            xn_raw = (xf * t.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * blk["ln1"].float()).to(t.bfloat16)
            x_pad = t.cat([cv_list[l_idx], xn_raw], dim=1)
            n_cv.append(xn_raw[:, -3:])
            cw = blk["conv4"]
            xn_g = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]

            Qr, Kr, Vr = (xn_g @ blk["W_qkv"].T).float().chunk(3, dim=-1)
            Qr = Qr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr = Kr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = Vr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid((xn_g @ blk["Wbeta"].T).float() + blk["bbeta"].float()).permute(0, 2, 1)
            phs_raw, phi_lin = (xn_g @ blk["W_pp"].T).float().chunk(2, dim=-1)

            Q_re = F.normalize(t.tanh(Qr[:, : self.h_re]), dim=-1)
            K_re = F.normalize(t.tanh(Kr[:, : self.h_re]), dim=-1)
            R_re, sN_re, _ = E23.causal_wy_chunk_fwd(K_re, Vr[:, : self.h_re], Q_re, beta[:, : self.h_re], self.gam_re[l_idx], re_list[l_idx], 64, False)
            n_re.append(sN_re)

            phs = self.phi_bound * t.tanh(phs_raw)
            phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            rot_in = t.polar(t.ones(B, self.h_cp, L, self.dk, device=self.device), phs_nz.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3))
            uQ_cp = F.normalize(t.tanh(Qr[:, self.h_re :]), dim=-1).to(t.complex64) * rot_in
            uK_cp = F.normalize(t.tanh(Kr[:, self.h_re :]), dim=-1).to(t.complex64) * rot_in
            Z_cp, sN_cp, _ = E23.causal_wy_chunk_fwd(uK_cp, Vr[:, self.h_re :].to(t.complex64), uQ_cp, beta[:, self.h_re :], self.lam_cp[l_idx], cp_list[l_idx], 64, False)
            n_cp.append(sN_cp)

            phi_h = (self.phi_bound * t.tanh(phi_lin + blk["bphi"].float())).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Z_cp).real
            Y_g = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(t.bfloat16)
            H_mid = H_cur + (Y_g @ blk["Wo"].T)
            mf = H_mid.float()
            zn_g = (mf * t.rsqrt(mf.pow(2).mean(-1, keepdim=True) + 1e-6) * blk["ln2"].float()).to(t.bfloat16)
            act_g = F.gelu((zn_g @ blk["W1"].T).float(), approximate="tanh").to(t.bfloat16)
            H_cur = H_mid + (act_g @ blk["W2"].T)

        hf = H_cur.float()
        hn_g = (hf * t.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.ln_out.float()).to(t.bfloat16)
        logits = (hn_g @ self.E_out.T).float()
        return logits, n_re, n_cp, n_cv

    def step_tbptt64(self, x64: t.Tensor, y64: t.Tensor, st: dict, out_nll_buf: t.Tensor) -> None:
        t.set_grad_enabled(True)
        for p in self.parameters():
            p.grad = None
        logits, n_re, n_cp, n_cv = self._chunk_fwd(x64, st["re"], st["cp"], st["conv"])
        loss = F.cross_entropy(logits.reshape(-1, 256), y64.reshape(-1))
        loss.backward()
        t.set_grad_enabled(False)
        out_nll_buf.copy_(loss.detach())
        for i in range(self.D):
            st["re"][i].copy_(n_re[i].detach())
            st["cp"][i].copy_(n_cp[i].detach())
            st["conv"][i].copy_(n_cv[i].detach())
        for n, p in self.named_parameters():
            if p.grad is not None:
                lr_t, wd, mn = self.meta[n]
                fast_bf16_sr_lion_update_(p.data, self.m_lion[n], p.grad.float(), lr_t, wd, mn, self._rng_i32)
                p.grad = None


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
    print(f"[NVML READY] Idle Power = {idle_w:.2f} W", flush=True)

    sp93 = R25.CANDIDATE_SPECS["S9_92.7M_8L_d1024"]
    x_static = t.randint(0, 256, (1, 64), device=device)
    y_static = t.randint(0, 256, (1, 64), device=device)
    nll_buf = t.zeros((), device=device, dtype=t.float32)

    results = {"gpu_name": t.cuda.get_device_name(0), "idle_watts": round(idle_w, 2), "modes_93m_b1_w64": {}}

    # 0. Pure Inference BF16 Reference (Eager & CUDAGraph) — fair apples-to-apples baseline!
    for use_graph, key_name in ((False, "0a_Infer_BF16_FastWeight_Eager"), (True, "0b_Infer_BF16_FastWeight_CUDAGraph")):
        t.set_grad_enabled(False)
        gc.collect(); t.cuda.empty_cache(); t.cuda.reset_peak_memory_stats(device)
        m_inf = A26.SongRyeonR26SlimOrganism(sp93, 256, device, seed=11, master_mode="bf16_sr", include_mk_key_trace=False)
        del m_inf.lion
        st_inf = m_inf.init_stream_state(1, with_rtrl=False)
        for _ in range(3):
            _ = m_inf.forward_infer_bf16_fast(x_static, st_inf, 64)
        t.cuda.synchronize(device)
        # Measure steady-state peak INCLUDING all live model + state tensors (resetting only transient constructor spike):
        t.cuda.reset_peak_memory_stats(device)
        if not use_graph:
            _ = m_inf.forward_infer_bf16_fast(x_static, st_inf, 64)
            t.cuda.synchronize(device)
            vr_true = round(t.cuda.max_memory_allocated(device) / (1024**2), 2)
            res = A26.benchmark_steady_state(lambda: m_inf.forward_infer_bf16_fast(x_static, st_inf, 64), 5, 2.6, 64, meter, idle_w, device)
            res["peak_vram_mib"] = vr_true
        else:
            g_cuda = t.cuda.CUDAGraph()
            with t.cuda.graph(g_cuda):
                _ = m_inf.forward_infer_bf16_fast(x_static, st_inf, 64)
            g_cuda.replay()
            t.cuda.synchronize(device)
            vr_true = round(t.cuda.max_memory_allocated(device) / (1024**2), 2)
            res = A26.benchmark_steady_state(lambda: g_cuda.replay(), 15, 2.6, 64, meter, idle_w, device)
            res["peak_vram_mib"] = vr_true
            del g_cuda
        results["modes_93m_b1_w64"][key_name] = res
        print(f"[{key_name}]:", res, flush=True)
        del m_inf, st_inf; gc.collect(); t.cuda.empty_cache()

    # 1. Camp 5 Reference: SongRyeon_R26_UltraSlim_Eager
    t.set_grad_enabled(False)
    gc.collect(); t.cuda.empty_cache(); t.cuda.reset_peak_memory_stats(device)
    m_r26 = A26.SongRyeonR26SlimOrganism(sp93, 256, device, seed=11, master_mode="bf16_sr", include_mk_key_trace=True)
    st_r26 = m_r26.init_stream_state(1, with_rtrl=True)
    m_r26.train_step(x_static, y_static, st_r26, 1.0, 64)
    t.cuda.synchronize(device); t.cuda.reset_peak_memory_stats(device)
    res_r26 = A26.benchmark_steady_state(lambda: m_r26.train_step(x_static, y_static, st_r26, 1.0, 64), 3, 2.6, 64, meter, idle_w, device)
    res_r26["peak_vram_mib"] = round(t.cuda.max_memory_allocated(device) / (1024**2), 2)
    results["modes_93m_b1_w64"]["1_R26_UltraSlim_Eager_Baseline"] = res_r26
    print("[1] R26 UltraSlim Eager:", res_r26, flush=True)
    del m_r26, st_r26; gc.collect(); t.cuda.empty_cache()

    # 2. SongRyeon_R27_Fused1Pass_Eager & CUDAGraph (`mk_fast`)
    for use_graph, key_name in ((False, "2_R27_Fused1Pass_Mk_Eager"), (True, "3_R27_Fused1Pass_Mk_CUDAGraph")):
        t.set_grad_enabled(False)
        gc.collect(); t.cuda.empty_cache(); t.cuda.reset_peak_memory_stats(device)
        m_f = SongRyeonR27FusedB1Organism(sp93, device, seed=11, rtrl_mode="mk_fast")
        st_f = m_f.init_stream_state(1, with_rtrl=True)
        base_live_bytes = t.cuda.memory_allocated(device)
        for _ in range(3):
            m_f.train_step_nograd(x_static, y_static, st_f, nll_buf, 1.0)
        t.cuda.synchronize(device)
        if not use_graph:
            t.cuda.reset_peak_memory_stats(device)
            res = A26.benchmark_steady_state(lambda: m_f.train_step_nograd(x_static, y_static, st_f, nll_buf, 1.0), 3, 2.6, 64, meter, idle_w, device)
            res["peak_vram_mib"] = round(t.cuda.max_memory_allocated(device) / (1024**2), 2)
        else:
            # Measure FULL physical footprint: live weights/states/Lion + CUDA Graph private pool!
            g_cuda = t.cuda.CUDAGraph()
            with t.cuda.graph(g_cuda):
                m_f.train_step_nograd(x_static, y_static, st_f, nll_buf, 1.0)
            g_cuda.replay()
            t.cuda.synchronize(device)
            # Note: CUDAGraph private pool memory shows in memory_reserved(), while default pool shows in max_memory_allocated():
            pool_reserved_mib = round(t.cuda.memory_reserved(device) / (1024**2), 2)
            alloc_mib = round(max(base_live_bytes, t.cuda.max_memory_allocated(device)) / (1024**2), 2)
            res = A26.benchmark_steady_state(lambda: g_cuda.replay(), 12, 2.6, 64, meter, idle_w, device)
            res["peak_vram_mib"] = alloc_mib
            res["cudagraph_reserved_pool_mib"] = pool_reserved_mib
            del g_cuda
        results["modes_93m_b1_w64"][key_name] = res
        print(f"[{key_name}]:", res, flush=True)
        del m_f, st_f; gc.collect(); t.cuda.empty_cache()

    # 3. SongRyeon_R27_93M_EventClocked (`Theorem R27-1` across all 8 layers: Gate+Mk slim vs Gate+Top2-KeyEk!)
    for rmode, key_name in (
        ("r27_event_gate_mk", "4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph"),
        ("r27_event_sketched", "5_R27_93M_EventClocked_GateSk4_Top2KeyEk_CUDAGraph"),
    ):
        t.set_grad_enabled(False)
        gc.collect(); t.cuda.empty_cache(); t.cuda.reset_peak_memory_stats(device)
        m_e = SongRyeonR27FusedB1Organism(sp93, device, seed=11, rtrl_mode=rmode)
        st_e = m_e.init_stream_state(1, with_rtrl=True)
        base_live_bytes = t.cuda.memory_allocated(device)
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
        res = A26.benchmark_steady_state(lambda: g_cuda.replay(), 12, 2.6, 64, meter, idle_w, device)
        res["peak_vram_mib"] = alloc_mib
        res["cudagraph_reserved_pool_mib"] = pool_reserved_mib
        del g_cuda
        results["modes_93m_b1_w64"][key_name] = res
        print(f"[{key_name}]:", res, flush=True)
        del m_e, st_e; gc.collect(); t.cuda.empty_cache()

    # 4. Unconfounded Precision- & Optimizer-Matched Backprop Controls (`BF16-SR Master + 1-State BF16 Lion`):
    #    4A) Stateful TBPTT-64 (Eager & CUDAGraph)
    for use_graph, key_name in ((False, "6_Unconfounded_TBPTT64_BF16SRLion_Eager"), (True, "7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph")):
        gc.collect(); t.cuda.empty_cache(); t.cuda.reset_peak_memory_stats(device)
        m_tb = UnconfoundedBF16SRLionTBPTT(sp93, device, seed=11)
        st_tb = m_tb.init_stream_state(1)
        base_live_bytes = t.cuda.memory_allocated(device)
        for _ in range(3):
            m_tb.step_tbptt64(x_static, y_static, st_tb, nll_buf)
        t.cuda.synchronize(device)
        if not use_graph:
            t.cuda.reset_peak_memory_stats(device)
            res = A26.benchmark_steady_state(lambda: m_tb.step_tbptt64(x_static, y_static, st_tb, nll_buf), 3, 2.6, 64, meter, idle_w, device)
            res["peak_vram_mib"] = round(t.cuda.max_memory_allocated(device) / (1024**2), 2)
        else:
            g_cuda = t.cuda.CUDAGraph()
            with t.cuda.graph(g_cuda):
                m_tb.step_tbptt64(x_static, y_static, st_tb, nll_buf)
            g_cuda.replay()
            t.cuda.synchronize(device)
            pool_reserved_mib = round(t.cuda.memory_reserved(device) / (1024**2), 2)
            alloc_mib = round(max(base_live_bytes, t.cuda.max_memory_allocated(device)) / (1024**2), 2)
            res = A26.benchmark_steady_state(lambda: g_cuda.replay(), 12, 2.6, 64, meter, idle_w, device)
            res["peak_vram_mib"] = alloc_mib
            res["cudagraph_reserved_pool_mib"] = pool_reserved_mib
            del g_cuda
        results["modes_93m_b1_w64"][key_name] = res
        print(f"[{key_name}]:", res, flush=True)
        del m_tb, st_tb; gc.collect(); t.cuda.empty_cache()

    #    4B) Unconfounded Chunk-64 Checkpointing BPTT (`BF16-SR + Lion`) across `L = 64 .. 65,536`:
    ckpt_horizons = {}
    gc.collect(); t.cuda.empty_cache()
    m_ck = UnconfoundedBF16SRLionTBPTT(sp93, device, seed=11)
    for L_h in (64, 1024, 8192, 65536):
        gc.collect(); t.cuda.empty_cache(); t.cuda.reset_peak_memory_stats(device)
        st_ck = m_ck.init_stream_state(1)
        xh = t.randint(0, 256, (1, L_h), device=device)
        yh = t.randint(0, 256, (1, L_h), device=device)
        t.set_grad_enabled(True)
        for p in m_ck.parameters():
            p.grad = None
        re_l, cp_l, cv_l = st_ck["re"], st_ck["cp"], st_ck["conv"]
        t0 = time.perf_counter()
        n_c = L_h // 64
        losses = []
        for ic in range(n_c):
            xc = xh[:, ic * 64 : (ic + 1) * 64]
            yc = yh[:, ic * 64 : (ic + 1) * 64]
            lg, re_l, cp_l, cv_l = torch_ckpt(m_ck._chunk_fwd, xc, re_l, cp_l, cv_l, use_reentrant=False)
            losses.append(F.cross_entropy(lg.reshape(-1, 256), yc.reshape(-1)))
        loss_all = t.stack(losses).mean()
        loss_all.backward()
        t.set_grad_enabled(False)
        for n, p in m_ck.named_parameters():
            if p.grad is not None:
                lr_t, wd, mn = m_ck.meta[n]
                fast_bf16_sr_lion_update_(p.data, m_ck.m_lion[n], p.grad.float(), lr_t, wd, mn, m_ck._rng_i32)
                p.grad = None
        t.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        ckpt_horizons[f"L_{L_h}"] = {
            "peak_vram_mib": round(t.cuda.max_memory_allocated(device) / (1024**2), 2),
            "ms_per_tok": round(dt * 1000.0 / float(L_h), 4),
        }
        print(f"[Unconfounded Checkpointing BPTT BF16-SR+Lion | L={L_h:5d}]", ckpt_horizons[f"L_{L_h}"], flush=True)
        del xh, yh, losses, loss_all
    del m_ck; gc.collect(); t.cuda.empty_cache()
    results["unconfounded_bf16sr_lion_checkpointing_bptt_horizon_scaling"] = ckpt_horizons

    # 5. Real `enwik8` 400-step (`25,600` bytes) Online Prequential Learning Verification for `R27_Fused_CUDAGraph` & `R27_EventClocked_SketchedRTRL`:
    here_dir = Path(__file__).resolve().parent
    enwik_candidates = [
        here_dir / "enwik8.txt",
        here_dir.parent / "r22_scaling_law" / "enwik8.txt",
        here_dir.parent / "songryeon_r22_scaling_law" / "enwik8.txt",
    ]
    enwik_path = next((p for p in enwik_candidates if p.exists()), enwik_candidates[0])
    raw = np.fromfile(str(enwik_path), dtype=np.uint8, count=30000)
    enwik_sanity = {}
    for rmode in ("mk_fast", "r27_event_gate_mk", "r27_event_sketched"):
        t.set_grad_enabled(False)
        gc.collect(); t.cuda.empty_cache()
        m_v = SongRyeonR27FusedB1Organism(sp93, device, seed=11, rtrl_mode=rmode)
        st_v = m_v.init_stream_state(1, with_rtrl=True)
        g_v = t.cuda.CUDAGraph()
        with t.cuda.graph(g_v):
            m_v.train_step_nograd(x_static, y_static, st_v, nll_buf, 1.0)
        # Reset after graph capture warmup:
        m_v = SongRyeonR27FusedB1Organism(sp93, device, seed=11, rtrl_mode=rmode)
        st_v = m_v.init_stream_state(1, with_rtrl=True)
        g_v = t.cuda.CUDAGraph()
        # Capture on dummy input, then copy real chunks into x_static/y_static before replay!
        x_static.copy_(t.from_numpy(raw[:64].astype(np.int64)).unsqueeze(0).to(device))
        y_static.copy_(t.from_numpy(raw[1:65].astype(np.int64)).unsqueeze(0).to(device))
        with t.cuda.graph(g_v):
            m_v.train_step_nograd(x_static, y_static, st_v, nll_buf, 1.0)
        bpbs = []
        for s_i in range(400):
            off = s_i * 64
            x_static.copy_(t.from_numpy(raw[off : off + 64].astype(np.int64)).unsqueeze(0).to(device))
            y_static.copy_(t.from_numpy(raw[off + 1 : off + 65].astype(np.int64)).unsqueeze(0).to(device))
            g_v.replay()
            bpbs.append(float(nll_buf.item()) / math.log(2.0))
        f100 = round(float(np.mean(bpbs[:100])), 4)
        l100 = round(float(np.mean(bpbs[-100:])), 4)
        enwik_sanity[rmode] = {"first_100_bpb": f100, "last_100_bpb": l100, "bpb_improvement": round(f100 - l100, 4)}
        print(f"[ENWIK8 CUDAGRAPH SANITY | {rmode}]", enwik_sanity[rmode], flush=True)
        del m_v, st_v, g_v; gc.collect(); t.cuda.empty_cache()
    results["enwik8_b1_cudagraph_learning_verification"] = enwik_sanity

    out_file = here_dir / "r27b_93m_b1_kernel_fusion.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"=== [R27-B 93M B=1 KERNEL FUSION & UNCONFOUNDED AUDIT COMPLETE] Saved to {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
