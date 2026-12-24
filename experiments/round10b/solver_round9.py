"""
SongRyeon Round 9 — Causal Dissection & Analog Trace-Cell Solver (`solver_round9.py`)
=====================================================================================
Implements the strict referee-solver contract in `ROUND9_SOLVER_SPEC.md` for
`round9_why_locked.py` (without modifying `solver_round8.py` or any locked harness).

Key Additions Over Round 8.5:
  1. `Round9RecallSolver` (`build_recall_solver`):
     - Bit-identical parameter & buffer initialization across all 5 `key_mode`s
       (`"frozen_ortho"`, `"1step"`, `"recent_4"`, `"recent_16"`, `"key_trace"`/`"default"`).
     - Exact truncated `K`-write circular ring buffers (`rb_S`, `rb_h1fp`, `rb_tk`, `rb_k`,
       `rb_errw`, `rb_eta`, `rb_gam`) fully disclosed in `init_stream_state(B)` for
       `"recent_4"` and `"recent_16"` with exact rank-1 adjoint `q_adj` propagation.
     - Explicit `spatial_beta`, `spatial_ticks` overrides + `set_spatial_infer_params(beta, t_inf)`.
     - Zero-bypass `trace_injector` hooks on EVERY eligibility trace accumulator
       (`apply_accumulator` on `e1_*`, `e2_*`, `M_k`; `apply_matrix_trace` on `Z`, `E_eta`,
       `E_gam`, and onehot `e_beta_eta`, `e_beta_gam`) at every token step `t`.
  2. `Round9UnifiedLMSolver` (`build_unified_lm_solver` / `build_lm_solver`):
     - Fully orthogonal 4-factor `analog_cfg` (`use_bregman`, `centered_2phase`, `beta`,
       `optimizer` in `{"adam", "lion"}`, plus `t_inf`, `rc_avg_window`, `lr`, `wd`) supporting
       all 16 factorial combinations + equal-tick budgets while preserving legacy presets.
     - `get_hidden_decorrelation_stats(x)` returning per-layer Participation Ratio effective rank
       (`eff_rank_0..2`) and mean off-diagonal absolute neuron cosine (`mean_abs_cos_0..2`).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# 1. Synapse-Local Optimizers (ZERO Global Gradient-Norm Reduction)
# ===========================================================================
class LocalSynapseAdam:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.001,
        elem_clip: float = 0.05,
        wd: float = 0.0,
        lr_map: Optional[dict] = None,
    ):
        self.lr = float(lr)
        self.elem_clip = float(elem_clip)
        self.wd = float(wd)
        self.lr_map = lr_map or {}
        self.step_count = 0
        self.m = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
        self.v = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def step(self, model: nn.Module, grads: dict):
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.step_count += 1
        bc1 = 1.0 - 0.9 ** self.step_count
        bc2 = 1.0 - 0.999 ** self.step_count
        for n, p in params.items():
            g = grads[n]
            if not bool(torch.isfinite(g).all()):
                raise RuntimeError(f"Nonfinite local gradient in {n}")
            if self.elem_clip > 0.0:
                g = g.clamp(-self.elem_clip, self.elem_clip)
            self.m[n].mul_(0.9).add_(g, alpha=0.1)
            self.v[n].mul_(0.999).addcmul_(g, g, value=0.001)
            lr_n = self.lr_map.get(n, self.lr)
            if self.wd > 0.0 and p.ndim >= 2:
                p.mul_(1.0 - lr_n * self.wd)
            p.add_((self.m[n] / bc1) / ((self.v[n] / bc2).sqrt() + 1e-8), alpha=-lr_n)


class LocalAnalogLion:
    """
    Division-free, sqrt-free 1-capacitor-per-synapse Sign-Momentum optimizer (Lion,
    Chen et al. 2023; analog circuit realization in Abbott & Machta 2026).
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 5.5e-4,
        beta1: float = 0.9,
        beta2: float = 0.99,
        wd: float = 0.005,
        lr_map: Optional[dict] = None,
    ):
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.wd = float(wd)
        self.lr_map = lr_map or {}
        self.m = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def step(self, model: nn.Module, grads: dict):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            g = grads[n]
            if not bool(torch.isfinite(g).all()):
                raise RuntimeError(f"Nonfinite local gradient in {n}")
            lr_n = self.lr_map.get(n, self.lr)
            if self.wd > 0.0 and p.ndim >= 2:
                p.mul_(1.0 - lr_n * self.wd)
            upd = self.m[n] * self.beta1 + g * (1.0 - self.beta1)
            p.add_(upd.sign(), alpha=-lr_n)
            self.m[n].mul_(self.beta2).add_(g, alpha=1.0 - self.beta2)


# ===========================================================================
# 2. Spatial PC Engine:
#    - Online per-sample rank-1 anti-Hebbian lateral whitening (ZERO batch cov!)
#    - Supports Standard 1-Phase PC AND Centered 2-Phase Derivative-Free Bregman PC
#    - Routes EVERY settling tick & feedback weight through referee AnalogNoiseInjector!
# ===========================================================================
class OnlineAnalogSpatialPC(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_h: int,
        outputs: int = 256,
        depth: int = 3,
        use_bregman: bool = False,
        centered_2phase: bool = False,
        use_lateral_online: bool = False,
        lateral_lam: float = 0.40,
        beta: float = 0.02,
        t_inf: int = 20,
        rc_avg_window: int = 1,
        rc_explicit: bool = False,
        lr_x: float = 0.30,
        mom_x: float = 0.30,
    ):
        super().__init__()
        self.d_in, self.d_h, self.outputs, self.depth = d_in, d_h, outputs, depth
        self.use_bregman = bool(use_bregman)
        self.centered_2phase = bool(centered_2phase)
        self.use_lateral_online = bool(use_lateral_online)
        self.lateral_lam = float(lateral_lam)
        self.beta = float(beta)
        self.t_inf = int(t_inf)
        self.rc_avg_window = max(1, int(rc_avg_window))
        self.rc_explicit = bool(rc_explicit)
        self.lr_x = float(lr_x)
        self.mom_x = float(mom_x)

        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        for k in range(depth):
            fin = d_in if k == 0 else d_h
            self.W.append(nn.Parameter(torch.randn(d_h, fin) * (1.0 / math.sqrt(fin))))
            self.b.append(nn.Parameter(torch.zeros(d_h)))
        self.W_out = nn.Parameter(torch.randn(outputs, d_h) * (1.0 / math.sqrt(d_h)))
        self.b_out = nn.Parameter(torch.zeros(outputs))

        for k in range(depth):
            self.register_buffer(f"M_lat_{k}", torch.eye(d_h))

    def _mu(self, k: int, x_prev: torch.Tensor) -> torch.Tensor:
        return (x_prev @ self.W[0].T + self.b[0]) if k == 0 else (torch.tanh(x_prev) @ self.W[k].T + self.b[k])

    def forward_exact(self, u: torch.Tensor):
        xs = []
        cur = u
        for k in range(self.depth):
            cur = self._mu(k, cur)
            xs.append(cur)
        return torch.tanh(xs[-1]) @ self.W_out.T + self.b_out, xs

    @torch.no_grad()
    def forward_noisy(self, u: torch.Tensor, noise_injector):
        xs = []
        cur = u
        for k in range(self.depth):
            cur = self._mu(k, cur)
            if noise_injector is not None:
                cur = noise_injector.corrupt_spatial_tick_state(cur)
            xs.append(cur)
        return torch.tanh(xs[-1]) @ self.W_out.T + self.b_out, xs

    @torch.no_grad()
    def _run_settling_phase(
        self,
        u: torch.Tensor,
        xs_init: list[torch.Tensor],
        y_oh: torch.Tensor,
        Q_list: list[torch.Tensor],
        Q_out: torch.Tensor,
        out_sq_Q: list[torch.Tensor],
        out_sq_Qout: torch.Tensor,
        beta_signed: float,
        noise_injector=None,
    ):
        if noise_injector is not None:
            noise_injector.begin_settling_phase()
        K = self.depth
        N = u.shape[0]
        xs = [x.clone() for x in xs_init]
        vs = [torch.zeros_like(x) for x in xs]
        b_abs = abs(beta_signed)

        if self.rc_explicit:
            M = min(self.rc_avg_window, self.t_inf)
        elif noise_injector is not None:
            M = min(self.rc_avg_window if self.rc_avg_window > 1 else 12, self.t_inf)
        else:
            M = 1
        avg_start = self.t_inf - M

        es_acc = [torch.zeros_like(x) for x in xs]
        pre_acc = [torch.zeros_like(xs[k - 1]) for k in range(1, K)]
        actK_acc = torch.zeros_like(xs[K - 1])
        eout_acc = torch.zeros(N, self.outputs, device=u.device, dtype=u.dtype)

        for tick in range(self.t_inf):
            mus = [self._mu(0, u)] + [self._mu(k, xs[k - 1]) for k in range(1, K)]
            act_K = torch.tanh(xs[K - 1])
            e_out = F.softmax(act_K @ self.W_out.T + self.b_out, dim=-1) - y_oh

            g_xs = [None] * K
            p_xs = [None] * K
            if self.use_bregman:
                e_duals = [torch.tanh(mus[k]) - torch.tanh(xs[k]) for k in range(K)]
                for k in range(K):
                    if k == K - 1:
                        g_xs[k] = (xs[k] - mus[k]) + beta_signed * (e_out @ Q_out)
                        p_xs[k] = 1.0 + (0.5 * b_abs) * out_sq_Qout
                    else:
                        g_xs[k] = (xs[k] - mus[k]) + (e_duals[k + 1] @ Q_list[k + 1])
                        p_xs[k] = 1.0 + out_sq_Q[k]
            else:
                es = [xs[k] - mus[k] for k in range(K)]
                for k in range(K):
                    act_k = torch.tanh(xs[k])
                    dact_k = 1.0 - act_k * act_k
                    if k == K - 1:
                        g_xs[k] = es[k] + beta_signed * dact_k * (e_out @ Q_out)
                        p_xs[k] = 1.0 + (0.5 * b_abs) * (dact_k * dact_k) * out_sq_Qout
                    else:
                        g_xs[k] = es[k] - dact_k * (es[k + 1] @ Q_list[k + 1])
                        p_xs[k] = 1.0 + (dact_k * dact_k) * out_sq_Q[k]

            for k in range(K):
                vs[k].mul_(self.mom_x).add_(g_xs[k] / p_xs[k])
                xs[k].add_(vs[k], alpha=-self.lr_x)
                if noise_injector is not None:
                    xs[k] = noise_injector.corrupt_spatial_tick_state(xs[k])

            if tick >= avg_start:
                mus_a = [self._mu(0, u)] + [self._mu(k, xs[k - 1]) for k in range(1, K)]
                for k in range(K):
                    if self.use_bregman:
                        es_acc[k].add_(torch.tanh(xs[k]) - torch.tanh(mus_a[k]))
                    else:
                        es_acc[k].add_(xs[k] - mus_a[k])
                for k in range(1, K):
                    pre_acc[k - 1].add_(torch.tanh(xs[k - 1]))
                ak = torch.tanh(xs[K - 1])
                actK_acc.add_(ak)
                eout_acc.add_(F.softmax(ak @ self.W_out.T + self.b_out, dim=-1) - y_oh)

        inv_M = 1.0 / float(M)
        return (
            [e * inv_M for e in es_acc],
            [p * inv_M for p in pre_acc],
            actK_acc * inv_M,
            eout_acc * inv_M,
        )

    @torch.no_grad()
    def _update_lateral_rank1_stream(self, M_lat: torch.Tensor, act_stream: torch.Tensor, n_samples_step: int = 8):
        N = act_stream.shape[0]
        eta_1 = 0.25 / (self.lateral_lam + 0.6 * float(self.d_h))
        stride = max(1, N // n_samples_step)
        eye = torch.eye(self.d_h, device=M_lat.device, dtype=M_lat.dtype)
        for idx in range(0, N, stride):
            a_t = act_stream[idx]
            m_a = M_lat @ a_t
            M_lat.mul_(1.0 - eta_1 * self.lateral_lam)
            M_lat.add_(eye, alpha=eta_1)
            M_lat.addr_(m_a, a_t, alpha=-eta_1)
        M_lat.copy_(0.5 * (M_lat + M_lat.T)).clamp_(-2.5, 2.5)

    @torch.no_grad()
    def pc_local_grads(
        self,
        u: torch.Tensor,
        targets: torch.Tensor,
        need_delta_u: bool = False,
        noise_injector=None,
        update_lateral: bool = True,
    ):
        N = u.shape[0]
        inv_N = 1.0 / float(N)
        K = self.depth

        if noise_injector is not None:
            Q_list = [noise_injector.effective_feedback_weight(self.W[k], f"spatial.W.{k}") for k in range(K)]
            Q_out = noise_injector.effective_feedback_weight(self.W_out, "spatial.W_out")
            logits0, xs0 = self.forward_noisy(u, noise_injector)
        else:
            Q_list = [self.W[k] for k in range(K)]
            Q_out = self.W_out
            logits0, xs0 = self.forward_exact(u)

        loss_val = float(F.cross_entropy(logits0, targets, reduction="mean"))
        y_oh = torch.zeros(N, self.outputs, device=u.device, dtype=u.dtype)
        y_oh.scatter_(1, targets.unsqueeze(1), 1.0)

        out_sq_Q = [Q_list[k + 1].square().sum(dim=0) for k in range(K - 1)]
        out_sq_Qout = Q_out.square().sum(dim=0)

        if self.centered_2phase:
            es_p, pre_p, actK_p, eout_p = self._run_settling_phase(
                u, xs0, y_oh, Q_list, Q_out, out_sq_Q, out_sq_Qout, +self.beta, noise_injector=noise_injector
            )
            es_m, pre_m, actK_m, eout_m = self._run_settling_phase(
                u, xs0, y_oh, Q_list, Q_out, out_sq_Q, out_sq_Qout, -self.beta, noise_injector=noise_injector
            )
            inv_2bN = 1.0 / (2.0 * self.beta * float(N))
            actK_mid = 0.5 * (actK_p + actK_m)
            eout_mid = 0.5 * (eout_p + eout_m)
            grads = {
                "W_out": (eout_mid.T @ actK_mid) * inv_N,
                "b_out": eout_mid.sum(dim=0) * inv_N,
            }
            for k in range(K):
                pre_pk = u if k == 0 else pre_p[k - 1]
                pre_mk = u if k == 0 else pre_m[k - 1]
                pre_mid = 0.5 * (pre_pk + pre_mk)
                es_diff = es_p[k] - es_m[k]
                if self.use_lateral_online and k > 0:
                    M_lat = getattr(self, f"M_lat_{k-1}")
                    grads[f"W.{k}"] = -(es_diff.T @ (pre_mid @ M_lat)) * inv_2bN
                    if update_lateral:
                        self._update_lateral_rank1_stream(M_lat, pre_mid)
                else:
                    grads[f"W.{k}"] = -(es_diff.T @ pre_mid) * inv_2bN
                grads[f"b.{k}"] = -es_diff.sum(dim=0) * inv_2bN
            if self.use_lateral_online:
                M_top = getattr(self, f"M_lat_{K-1}")
                grads["W_out"] = (eout_mid.T @ (actK_mid @ M_top)) * inv_N
                if update_lateral:
                    self._update_lateral_rank1_stream(M_top, actK_mid)
            delta_u = -((es_p[0] - es_m[0]) @ Q_list[0]) * inv_2bN if need_delta_u else None
            return loss_val, grads, delta_u

        es_avg, pre_avg, actK_avg, eout_avg = self._run_settling_phase(
            u, xs0, y_oh, Q_list, Q_out, out_sq_Q, out_sq_Qout, +self.beta, noise_injector=noise_injector
        )
        inv_bN = 1.0 / (self.beta * float(N))
        grads = {
            "W_out": (eout_avg.T @ actK_avg) * inv_N,
            "b_out": eout_avg.sum(dim=0) * inv_N,
        }
        for k in range(K):
            pre = u if k == 0 else pre_avg[k - 1]
            if self.use_lateral_online and k > 0:
                M_lat = getattr(self, f"M_lat_{k-1}")
                grads[f"W.{k}"] = -(es_avg[k].T @ (pre @ M_lat)) * inv_bN
                if update_lateral:
                    self._update_lateral_rank1_stream(M_lat, pre)
            else:
                grads[f"W.{k}"] = -(es_avg[k].T @ pre) * inv_bN
            grads[f"b.{k}"] = -es_avg[k].sum(dim=0) * inv_bN
        if self.use_lateral_online:
            M_top = getattr(self, f"M_lat_{K-1}")
            grads["W_out"] = (eout_avg.T @ (actK_avg @ M_top)) * inv_N
            if update_lateral:
                self._update_lateral_rank1_stream(M_top, actK_avg)
        delta_u = -(es_avg[0] @ Q_list[0]) * inv_bN if need_delta_u else None
        return loss_val, grads, delta_u


# ===========================================================================
# 3. Round9RecallSolver:
#    - Bit-identical init across all 5 key_modes
#    - Exact K-write ring buffers ("recent_4", "recent_16")
#    - spatial_beta & spatial_ticks overrides + set_spatial_infer_params
#    - Zero-bypass trace_injector hooks on ALL eligibility traces!
# ===========================================================================
class Round9RecallSolver(nn.Module):
    def __init__(
        self,
        vocab: int = 512,
        outputs: int = 16,
        mode: str = "full",  # "full" | "no_gate_trace" | "onehot_gate"
        for_f64_verify: bool = False,
        gate_rank: Optional[int] = None,
        key_mode: str = "key_trace",  # "key_trace"|"default"|"1step"|"frozen_ortho"|"recent_4"|"recent_16"
        spatial_beta: Optional[float] = None,
        spatial_ticks: Optional[int] = None,
    ):
        super().__init__()
        self.vocab = int(vocab)
        self.outputs = int(outputs)
        self.mode = str(mode)
        self.gate_mode = "onehot" if mode == "onehot_gate" else "context"
        self.use_gate_traces = (mode != "no_gate_trace")

        km = "key_trace" if key_mode in ("default", "key_trace") else str(key_mode)
        if km not in ("key_trace", "1step", "frozen_ortho", "recent_4", "recent_16"):
            raise ValueError(f"Unsupported key_mode: {key_mode}")
        self.key_mode = km
        self.use_key_trace = (km == "key_trace")
        self.ring_k = 4 if km == "recent_4" else (16 if km == "recent_16" else 0)

        self.d_emb = 64
        self.d_fast = 64
        if gate_rank is None:
            self.d_ctx = 14
            self.r_eta = self.d_ctx + 1
        else:
            gr = max(2, int(gate_rank))
            self.d_ctx = max(1, gr - 1)
            self.r_eta = self.d_ctx + 1
        self.r_gam = 2
        self.d1 = self.d_fast + self.d_ctx
        self.d2 = 16
        self.fw_heads = 4
        self.fw_dim = 16
        self.d_fw = self.fw_heads * self.fw_dim  # 64 (4 * 16 * 16 = 1,024 fast-weight scalars!)
        self.inv_sqrt_d = 1.0 / math.sqrt(self.fw_dim)

        # NOTE: Exact same RNG consumption sequence regardless of key_mode!
        emb = torch.randn(self.vocab, self.d_emb)
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_keys, _ = torch.linalg.qr(torch.randn(self.d_emb, self.d_emb))
        n_orth = min(self.vocab, self.d_emb)
        emb[:n_orth] = q_keys[:n_orth]
        self.register_buffer("sensory_code", emb * math.sqrt(self.d_emb))

        s_in = 1.0 / math.sqrt(self.d_emb)
        self.t1_Wa = nn.Parameter(torch.randn(self.d_emb, self.d1) * (0.25 * s_in))
        ba_fast = torch.linspace(-3.6, -2.2, self.d_fast)
        ba_ctx = torch.zeros(1) if self.d_ctx == 1 else torch.linspace(-0.6, 0.6, self.d_ctx)
        self.t1_ba = nn.Parameter(torch.cat([ba_fast, ba_ctx], dim=0))

        wu_init = torch.zeros(self.d_emb, self.d1)
        wu_init[:, : self.d_fast] = 1.2 * torch.eye(self.d_emb, self.d_fast) + torch.randn(self.d_emb, self.d_fast) * (0.15 * s_in)
        q_ctx, _ = torch.linalg.qr(torch.randn(self.d_emb, self.d_ctx))
        wu_init[:, self.d_fast :] = 1.2 * q_ctx
        self.t1_Wu = nn.Parameter(wu_init)
        self.t1_bu = nn.Parameter(torch.zeros(self.d1))

        s2 = 1.0 / math.sqrt(self.d1)
        self.t2_Wa = nn.Parameter(torch.randn(self.d1, self.d2) * (0.5 * s2))
        self.t2_ba = nn.Parameter(torch.linspace(0.0, 2.5, self.d2))
        self.t2_Wu = nn.Parameter(torch.randn(self.d1, self.d2) * s2)
        self.t2_bu = nn.Parameter(torch.zeros(self.d2))

        sf = 1.0 / math.sqrt(self.d_fast)
        self.fw_Wq = nn.Parameter(2.2 * torch.eye(self.d_fw, self.d_fast) + torch.randn(self.d_fw, self.d_fast) * (0.25 * sf))
        self.fw_Wk = nn.Parameter(
            2.2 * torch.eye(self.d_fw, self.d_fast) + torch.randn(self.d_fw, self.d_fast) * (0.25 * sf),
            requires_grad=(self.key_mode != "frozen_ortho"),
        )
        self.fw_Wv = nn.Parameter(1.8 * torch.eye(self.d_fw, self.d_fast) + torch.randn(self.d_fw, self.d_fast) * (0.4 * sf))

        if self.gate_mode == "context":
            w_eta = torch.randn(self.fw_heads, self.r_eta) * 0.15
            w_eta[:, -1] = 0.0
            w_gam = torch.randn(self.fw_heads, self.r_gam) * 0.15
            w_gam[:, -1] = torch.linspace(2.8, 4.8, self.fw_heads)
            self.fw_Weta = nn.Parameter(w_eta)
            self.fw_Wgam = nn.Parameter(w_gam)
        else:
            self.fw_Weta = nn.Parameter(torch.randn(self.vocab, self.fw_heads) * 0.20)
            self.fw_Wgam = nn.Parameter(torch.randn(self.vocab, self.fw_heads) * 0.20)
            self.fw_beta_eta = nn.Parameter(torch.full((self.fw_heads,), 0.0))
            self.fw_beta_gam = nn.Parameter(torch.linspace(2.8, 4.8, self.fw_heads))

        beta_val = float(spatial_beta) if spatial_beta is not None else (1e-3 if for_f64_verify else 0.02)
        t_inf_val = int(spatial_ticks) if spatial_ticks is not None else (140 if for_f64_verify else 28)

        self.d_u = self.d1 + self.d2 + self.d_fw
        self.spatial = OnlineAnalogSpatialPC(
            d_in=self.d_u,
            d_h=168,
            outputs=self.outputs,
            depth=2,
            use_bregman=False,
            centered_2phase=False,
            use_lateral_online=False,
            beta=beta_val,
            t_inf=t_inf_val,
            lr_x=0.30,
            mom_x=0.30,
        )
        self._opt: Optional[LocalSynapseAdam] = None

    def set_spatial_infer_params(self, beta: float, t_inf: int):
        self.spatial.beta = float(beta)
        self.spatial.t_inf = int(t_inf)

    def _get_opt(self) -> LocalSynapseAdam:
        if self._opt is None:
            self._opt = LocalSynapseAdam(
                self,
                lr=0.0025,
                elem_clip=0.05,
                lr_map={"fw_Weta": 0.005, "fw_Wgam": 0.004, "fw_Wk": 0.0015},
            )
        return self._opt

    def _ctx_z_eta_gam(self, h1_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_prev = h1_prev[:, self.d_fast :]
        ones = torch.ones(h1_prev.shape[0], 1, device=h1_prev.device, dtype=h1_prev.dtype)
        z_eta = torch.cat([c_prev, ones], dim=-1)
        z_gam = torch.cat([c_prev[:, :1], ones], dim=-1)
        return z_eta, z_gam

    def init_stream_state(self, batch_size: int) -> dict[str, torch.Tensor]:
        device, dtype = self.t1_Wa.device, self.t1_Wa.dtype
        st = {
            "S": torch.zeros(batch_size, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype),
            "h1": torch.zeros(batch_size, self.d1, device=device, dtype=dtype),
            "h2": torch.zeros(batch_size, self.d2, device=device, dtype=dtype),
            "Z": torch.zeros(batch_size, self.fw_heads, self.d_fast, self.fw_dim, device=device, dtype=dtype),
            "e1_Wa": torch.zeros(batch_size, self.d_emb, self.d1, device=device, dtype=dtype),
            "e1_Wu": torch.zeros(batch_size, self.d_emb, self.d1, device=device, dtype=dtype),
            "e1_ba": torch.zeros(batch_size, self.d1, device=device, dtype=dtype),
            "e1_bu": torch.zeros(batch_size, self.d1, device=device, dtype=dtype),
            "e2_Wa": torch.zeros(batch_size, self.d1, self.d2, device=device, dtype=dtype),
            "e2_Wu": torch.zeros(batch_size, self.d1, self.d2, device=device, dtype=dtype),
            "e2_ba": torch.zeros(batch_size, self.d2, device=device, dtype=dtype),
            "e2_bu": torch.zeros(batch_size, self.d2, device=device, dtype=dtype),
        }
        if self.use_key_trace:
            st["M_k"] = torch.zeros(batch_size, self.fw_heads, self.fw_dim, self.d_fast, device=device, dtype=dtype)
        if self.ring_k > 0:
            K = self.ring_k
            st["rb_S"] = torch.zeros(batch_size, K, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
            st["rb_h1fp"] = torch.zeros(batch_size, K, self.d_fast, device=device, dtype=dtype)
            st["rb_tk"] = torch.zeros(batch_size, K, self.fw_heads, self.fw_dim, device=device, dtype=dtype)
            st["rb_k"] = torch.zeros(batch_size, K, self.fw_heads, self.fw_dim, device=device, dtype=dtype)
            st["rb_errw"] = torch.zeros(batch_size, K, self.fw_heads, self.fw_dim, device=device, dtype=dtype)
            st["rb_eta"] = torch.zeros(batch_size, K, self.fw_heads, 1, device=device, dtype=dtype)
            st["rb_gam"] = torch.zeros(batch_size, K, self.fw_heads, 1, device=device, dtype=dtype)
        if self.use_gate_traces:
            if self.gate_mode == "context":
                st["E_eta"] = torch.zeros(batch_size, self.fw_heads, self.r_eta, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
                st["E_gam"] = torch.zeros(batch_size, self.fw_heads, self.r_gam, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
            else:
                st["E_eta"] = torch.zeros(batch_size, self.vocab, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
                st["E_gam"] = torch.zeros(batch_size, self.vocab, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
                st["e_beta_eta"] = torch.zeros(batch_size, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
                st["e_beta_gam"] = torch.zeros(batch_size, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
        return st

    def forward_bptt(self, x: torch.Tensor, mask_last_only: bool = True) -> torch.Tensor:
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        h2 = torch.zeros(B, self.d2, device=device, dtype=dtype)
        S = torch.zeros(B, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
        u_list = []

        for t in range(L):
            tok = x[:, t]
            e_tok = self.sensory_code[tok]
            h1_prev = h1
            a1 = torch.sigmoid(e_tok @ self.t1_Wa + self.t1_ba)
            u1 = torch.tanh(e_tok @ self.t1_Wu + self.t1_bu)
            h1 = a1 * h1_prev + (1.0 - a1) * u1
            a2 = torch.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
            u2 = torch.tanh(h1 @ self.t2_Wu + self.t2_bu)
            h2 = a2 * h2 + (1.0 - a2) * u2

            h1_f = h1[:, : self.d_fast]
            q = torch.tanh((h1_f @ self.fw_Wq.T).view(B, self.fw_heads, self.fw_dim)) * self.inv_sqrt_d
            r = torch.einsum("bhij,bhj->bhi", S, q).reshape(B, self.d_fw)
            u_list.append(torch.cat([h1, h2, r], dim=-1))

            h1_fp = h1_prev[:, : self.d_fast]
            k = torch.tanh((h1_fp @ self.fw_Wk.T).view(B, self.fw_heads, self.fw_dim)) * self.inv_sqrt_d
            v = (h1_f @ self.fw_Wv.T).view(B, self.fw_heads, self.fw_dim)
            if self.gate_mode == "context":
                z_eta, z_gam = self._ctx_z_eta_gam(h1_prev)
                eta = torch.sigmoid(z_eta @ self.fw_Weta.T).view(B, self.fw_heads, 1, 1)
                gam = torch.sigmoid(z_gam @ self.fw_Wgam.T).view(B, self.fw_heads, 1, 1)
            else:
                eta = torch.sigmoid(self.fw_Weta[tok] + self.fw_beta_eta).view(B, self.fw_heads, 1, 1)
                gam = torch.sigmoid(self.fw_Wgam[tok] + self.fw_beta_gam).view(B, self.fw_heads, 1, 1)
            old_v = torch.einsum("bhij,bhj->bhi", S, k)
            S = gam * S + eta * torch.einsum("bhi,bhj->bhij", v - old_v, k)

        if mask_last_only:
            logits, _ = self.spatial.forward_exact(u_list[-1])
            return logits
        logits, _ = self.spatial.forward_exact(torch.stack(u_list, dim=1).reshape(B * L, self.d_u))
        return logits.view(B, L, self.outputs)

    @torch.no_grad()
    def _compute_local_grads(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask_last_only: bool = True,
        trace_injector=None,
    ):
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        b_idx = torch.arange(B, device=device)
        grads = {n: torch.zeros_like(p) for n, p in self.named_parameters() if p.requires_grad}

        st = self.init_stream_state(B)
        S, h1, h2, Z = st["S"], st["h1"], st["h2"], st["Z"]
        M_k = st.get("M_k")
        e1_Wa, e1_Wu, e1_ba, e1_bu = st["e1_Wa"], st["e1_Wu"], st["e1_ba"], st["e1_bu"]
        e2_Wa, e2_Wu, e2_ba, e2_bu = st["e2_Wa"], st["e2_Wu"], st["e2_ba"], st["e2_bu"]
        E_eta = st.get("E_eta")
        E_gam = st.get("E_gam")
        e_beta_eta = st.get("e_beta_eta")
        e_beta_gam = st.get("e_beta_gam")

        rb_S = st.get("rb_S")
        rb_h1fp = st.get("rb_h1fp")
        rb_tk = st.get("rb_tk")
        rb_k = st.get("rb_k")
        rb_errw = st.get("rb_errw")
        rb_eta = st.get("rb_eta")
        rb_gam = st.get("rb_gam")

        scale_t = 1.0 if mask_last_only else (1.0 / float(L))
        prev_fw = None
        prev_e1 = None
        prev2_e1 = None
        M_k_prev_before_last = torch.zeros_like(M_k) if M_k is not None else None
        total_loss = 0.0

        for t in range(L):
            tok = x[:, t]
            e_tok = self.sensory_code[tok]
            h1_prev = h1
            a1 = torch.sigmoid(e_tok @ self.t1_Wa + self.t1_ba)
            u1 = torch.tanh(e_tok @ self.t1_Wu + self.t1_bu)
            h1 = a1 * h1_prev + (1.0 - a1) * u1
            pa1 = a1 * (1.0 - a1) * (h1_prev - u1)
            pu1 = (1.0 - a1) * (1.0 - u1 * u1)

            prev2_e1 = prev_e1
            prev_e1 = (e1_Wa.clone(), e1_Wu.clone(), e1_ba.clone(), e1_bu.clone())

            inj_e1_Wa = e_tok.unsqueeze(2) * pa1.unsqueeze(1)
            inj_e1_Wu = e_tok.unsqueeze(2) * pu1.unsqueeze(1)
            if trace_injector is not None:
                e1_Wa = trace_injector.apply_accumulator("e1_Wa", e1_Wa, a1.unsqueeze(1), inj_e1_Wa)
                e1_Wu = trace_injector.apply_accumulator("e1_Wu", e1_Wu, a1.unsqueeze(1), inj_e1_Wu)
                e1_ba = trace_injector.apply_accumulator("e1_ba", e1_ba, a1, pa1)
                e1_bu = trace_injector.apply_accumulator("e1_bu", e1_bu, a1, pu1)
            else:
                e1_Wa.mul_(a1.unsqueeze(1)).add_(inj_e1_Wa)
                e1_Wu.mul_(a1.unsqueeze(1)).add_(inj_e1_Wu)
                e1_ba.mul_(a1).add_(pa1)
                e1_bu.mul_(a1).add_(pu1)

            h2_prev = h2
            a2 = torch.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
            u2 = torch.tanh(h1 @ self.t2_Wu + self.t2_bu)
            h2 = a2 * h2_prev + (1.0 - a2) * u2
            pa2 = a2 * (1.0 - a2) * (h2_prev - u2)
            pu2 = (1.0 - a2) * (1.0 - u2 * u2)

            inj_e2_Wa = h1.unsqueeze(2) * pa2.unsqueeze(1)
            inj_e2_Wu = h1.unsqueeze(2) * pu2.unsqueeze(1)
            if trace_injector is not None:
                e2_Wa = trace_injector.apply_accumulator("e2_Wa", e2_Wa, a2.unsqueeze(1), inj_e2_Wa)
                e2_Wu = trace_injector.apply_accumulator("e2_Wu", e2_Wu, a2.unsqueeze(1), inj_e2_Wu)
                e2_ba = trace_injector.apply_accumulator("e2_ba", e2_ba, a2, pa2)
                e2_bu = trace_injector.apply_accumulator("e2_bu", e2_bu, a2, pu2)
            else:
                e2_Wa.mul_(a2.unsqueeze(1)).add_(inj_e2_Wa)
                e2_Wu.mul_(a2.unsqueeze(1)).add_(inj_e2_Wu)
                e2_ba.mul_(a2).add_(pa2)
                e2_bu.mul_(a2).add_(pu2)

            h1_f = h1[:, : self.d_fast]
            tq = torch.tanh((h1_f @ self.fw_Wq.T).view(B, self.fw_heads, self.fw_dim))
            q = tq * self.inv_sqrt_d
            r = torch.einsum("bhij,bhj->bhi", S, q).reshape(B, self.d_fw)

            if (not mask_last_only) or (t == L - 1):
                u_t = torch.cat([h1, h2, r], dim=-1)
                y_t = y if mask_last_only else y[:, t]
                loss_t, sp_g, du_t = self.spatial.pc_local_grads(u_t, y_t, need_delta_u=True, update_lateral=False)
                total_loss += loss_t * scale_t
                for k_sp, g_sp in sp_g.items():
                    grads[f"spatial.{k_sp}"].add_(g_sp, alpha=scale_t)
                du_t = du_t * scale_t

                d1_t = du_t[:, : self.d1].clone()
                d2_t = du_t[:, self.d1 : self.d1 + self.d2]
                d_r = du_t[:, self.d1 + self.d2 :].view(B, self.fw_heads, self.fw_dim)

                grads["t2_Wa"] += (e2_Wa * d2_t.unsqueeze(1)).sum(dim=0)
                grads["t2_Wu"] += (e2_Wu * d2_t.unsqueeze(1)).sum(dim=0)
                grads["t2_ba"] += (e2_ba * d2_t).sum(dim=0)
                grads["t2_bu"] += (e2_bu * d2_t).sum(dim=0)
                d1_t.add_((d2_t * pa2) @ self.t2_Wa.T + (d2_t * pu2) @ self.t2_Wu.T)

                d_q = torch.einsum("bhij,bhi->bhj", S, d_r)
                d_q_raw = (d_q * self.inv_sqrt_d * (1.0 - tq * tq)).reshape(B, self.d_fw)
                grads["fw_Wq"] += d_q_raw.T @ h1_f
                d1_t[:, : self.d_fast].add_(d_q_raw @ self.fw_Wq)

                Zq = torch.einsum("bhkd,bhd->bhk", Z, q)
                grads["fw_Wv"] += torch.einsum("bhi,bhk->hik", d_r, Zq).reshape(self.d_fw, self.d_fast)

                if self.use_gate_traces:
                    if self.gate_mode == "context":
                        Eeta_q = torch.einsum("bhrij,bhj->bhri", E_eta, q)
                        grads["fw_Weta"] += torch.einsum("bhi,bhri->hr", d_r, Eeta_q)
                        Egam_q = torch.einsum("bhrij,bhj->bhri", E_gam, q)
                        grads["fw_Wgam"] += torch.einsum("bhi,bhri->hr", d_r, Egam_q)
                    else:
                        Eeta_q = torch.einsum("bvhij,bhj->bvhi", E_eta, q)
                        grads["fw_Weta"] += torch.einsum("bhi,bvhi->vh", d_r, Eeta_q)
                        Egam_q = torch.einsum("bvhij,bhj->bvhi", E_gam, q)
                        grads["fw_Wgam"] += torch.einsum("bhi,bvhi->vh", d_r, Egam_q)
                        eb_q = torch.einsum("bhij,bhj->bhi", e_beta_eta, q)
                        grads["fw_beta_eta"] += (d_r * eb_q).sum(dim=(0, 2))
                        eg_q = torch.einsum("bhij,bhj->bhi", e_beta_gam, q)
                        grads["fw_beta_gam"] += (d_r * eg_q).sum(dim=(0, 2))

                if prev_fw is not None:
                    S_p, h1_fp_p, tok_p, z_eta_p, z_gam_p, tk_p, k_p, err_wp, eta_p, gam_p = prev_fw
                    alpha = (k_p * q).sum(dim=-1, keepdim=True)
                    beta_d = (d_r * err_wp).sum(dim=-1, keepdim=True)
                    St_dr = torch.einsum("bhij,bhi->bhj", S_p, d_r)

                    d_k_last = eta_p * (beta_d * q - alpha * St_dr)
                    d_k_raw_last = (d_k_last * self.inv_sqrt_d * (1.0 - tk_p * tk_p)).reshape(B, self.d_fw)

                    if self.fw_Wk.requires_grad:
                        if self.ring_k > 0:
                            # Exact K-write truncated local key gradient across circular ring buffer!
                            n_back = min(self.ring_k, t)
                            q_adj = q.clone()
                            for back in range(1, n_back + 1):
                                slot = (t - back) % self.ring_k
                                S_tau = rb_S[:, slot]
                                h1fp_tau = rb_h1fp[:, slot]
                                tk_tau = rb_tk[:, slot]
                                k_tau = rb_k[:, slot]
                                errw_tau = rb_errw[:, slot]
                                eta_tau = rb_eta[:, slot]
                                gam_tau = rb_gam[:, slot]

                                alpha_tau = (k_tau * q_adj).sum(dim=-1, keepdim=True)
                                beta_tau = (d_r * errw_tau).sum(dim=-1, keepdim=True)
                                St_dr_tau = torch.einsum("bhij,bhi->bhj", S_tau, d_r)
                                d_k_tau = eta_tau * (beta_tau * q_adj - alpha_tau * St_dr_tau)
                                d_k_raw_tau = (d_k_tau * self.inv_sqrt_d * (1.0 - tk_tau * tk_tau)).reshape(B, self.d_fw)
                                grads["fw_Wk"] += d_k_raw_tau.T @ h1fp_tau
                                q_adj = gam_tau * q_adj - eta_tau * alpha_tau * k_tau
                        else:
                            g_wk_last = d_k_raw_last.T @ h1_fp_p
                            if self.use_key_trace and M_k_prev_before_last is not None:
                                q_past = gam_p * q - eta_p * alpha * k_p
                                dm_past = torch.einsum("bhi,bhim->bhm", d_r, M_k_prev_before_last)
                                g_wk_past = torch.einsum("bhj,bhm->hjm", q_past, dm_past).reshape(self.d_fw, self.d_fast) * self.inv_sqrt_d
                                grads["fw_Wk"] += g_wk_last + g_wk_past
                            else:
                                grads["fw_Wk"] += g_wk_last

                    dz_eta = (beta_d * alpha * eta_p * (1.0 - eta_p)).squeeze(-1)
                    Sp_q = torch.einsum("bhij,bhj->bhi", S_p, q)
                    dz_gam = (d_r * Sp_q).sum(dim=-1) * gam_p.squeeze(-1) * (1.0 - gam_p.squeeze(-1))
                    if not self.use_gate_traces:
                        if self.gate_mode == "context":
                            grads["fw_Weta"] += dz_eta.T @ z_eta_p
                            grads["fw_Wgam"] += dz_gam.T @ z_gam_p
                        else:
                            grads["fw_Weta"].index_add_(0, tok_p, dz_eta)
                            grads["fw_Wgam"].index_add_(0, tok_p, dz_gam)
                            grads["fw_beta_eta"] += dz_eta.sum(dim=0)
                            grads["fw_beta_gam"] += dz_gam.sum(dim=0)

                    if prev_e1 is not None:
                        e1Wa_p, e1Wu_p, e1ba_p, e1bu_p = prev_e1
                        d_v_last = (eta_p * alpha * d_r).reshape(B, self.d_fw)
                        d1_p = torch.zeros(B, self.d1, device=device, dtype=dtype)
                        d1_p[:, : self.d_fast].add_(d_v_last @ self.fw_Wv)
                        grads["t1_Wa"] += (e1Wa_p * d1_p.unsqueeze(1)).sum(dim=0)
                        grads["t1_Wu"] += (e1Wu_p * d1_p.unsqueeze(1)).sum(dim=0)
                        grads["t1_ba"] += (e1ba_p * d1_p).sum(dim=0)
                        grads["t1_bu"] += (e1bu_p * d1_p).sum(dim=0)
                    if prev2_e1 is not None:
                        e1Wa_p2, e1Wu_p2, e1ba_p2, e1bu_p2 = prev2_e1
                        d1_p2 = torch.zeros(B, self.d1, device=device, dtype=dtype)
                        d1_p2[:, : self.d_fast].add_(d_k_raw_last @ self.fw_Wk)
                        if self.gate_mode == "context":
                            d1_p2[:, self.d_fast :].add_(dz_eta @ self.fw_Weta[:, : self.d_ctx])
                            d1_p2[:, self.d_fast : self.d_fast + 1].add_(dz_gam @ self.fw_Wgam[:, :1])
                        grads["t1_Wa"] += (e1Wa_p2 * d1_p2.unsqueeze(1)).sum(dim=0)
                        grads["t1_Wu"] += (e1Wu_p2 * d1_p2.unsqueeze(1)).sum(dim=0)
                        grads["t1_ba"] += (e1ba_p2 * d1_p2).sum(dim=0)
                        grads["t1_bu"] += (e1bu_p2 * d1_p2).sum(dim=0)

                grads["t1_Wa"] += (e1_Wa * d1_t.unsqueeze(1)).sum(dim=0)
                grads["t1_Wu"] += (e1_Wu * d1_t.unsqueeze(1)).sum(dim=0)
                grads["t1_ba"] += (e1_ba * d1_t).sum(dim=0)
                grads["t1_bu"] += (e1_bu * d1_t).sum(dim=0)

            # End-of-step Delta FW write + eligibility trace updates (ALL routed through trace_injector!)
            S_prev = S.clone()
            h1_fp = h1_prev[:, : self.d_fast]
            tk = torch.tanh((h1_fp @ self.fw_Wk.T).view(B, self.fw_heads, self.fw_dim))
            k = tk * self.inv_sqrt_d
            v = (h1_f @ self.fw_Wv.T).view(B, self.fw_heads, self.fw_dim)
            if self.gate_mode == "context":
                z_eta, z_gam = self._ctx_z_eta_gam(h1_prev)
                eta = torch.sigmoid(z_eta @ self.fw_Weta.T).view(B, self.fw_heads, 1)
                gam = torch.sigmoid(z_gam @ self.fw_Wgam.T).view(B, self.fw_heads, 1)
            else:
                z_eta = z_gam = None
                eta = torch.sigmoid(self.fw_Weta[tok] + self.fw_beta_eta).view(B, self.fw_heads, 1)
                gam = torch.sigmoid(self.fw_Wgam[tok] + self.fw_beta_gam).view(B, self.fw_heads, 1)

            old_v = torch.einsum("bhij,bhj->bhi", S, k)
            err_w = v - old_v
            prev_fw = (S_prev, h1_fp.clone(), tok, z_eta, z_gam, tk, k, err_w, eta, gam)

            if self.ring_k > 0:
                slot = t % self.ring_k
                rb_S[:, slot] = S_prev
                rb_h1fp[:, slot] = h1_fp
                rb_tk[:, slot] = tk
                rb_k[:, slot] = k
                rb_errw[:, slot] = err_w
                rb_eta[:, slot] = eta
                rb_gam[:, slot] = gam

            if self.use_key_trace and M_k is not None:
                M_k_prev_before_last = M_k.clone()
                gk_mean = (1.0 - tk * tk).mean(dim=-1, keepdim=True)
                k_sq = (k * k).sum(dim=-1, keepdim=True)
                bar_lam = (gam - eta * k_sq / float(self.fw_dim)).unsqueeze(-1)
                inj_Mk = (eta * gk_mean).unsqueeze(-1) * torch.einsum("bhi,bm->bhim", err_w, h1_fp)
                if trace_injector is not None:
                    M_k = trace_injector.apply_accumulator("M_k", M_k, bar_lam, inj_Mk)
                else:
                    M_k = bar_lam * M_k + inj_Mk

            eta_4, gam_4 = eta.unsqueeze(-1), gam.unsqueeze(-1)
            S = gam_4 * S + eta_4 * torch.einsum("bhi,bhj->bhij", err_w, k)

            Zk = torch.einsum("bhkd,bhd->bhk", Z, k)
            inj_Z = eta_4 * torch.einsum("bk,bhd->bhkd", h1_f, k)
            Z_ideal = gam_4 * Z - eta_4 * torch.einsum("bhk,bhd->bhkd", Zk, k) + inj_Z
            if trace_injector is not None:
                Z = trace_injector.apply_matrix_trace("Z", Z, Z_ideal, gam_4, inj_Z)
            else:
                Z = Z_ideal

            if self.use_gate_traces:
                inj_eta = (eta * (1.0 - eta)).unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", err_w, k)
                inj_gam = (gam * (1.0 - gam)).unsqueeze(-1) * S_prev
                if self.gate_mode == "context":
                    Eeta_k = torch.einsum("bhrij,bhj->bhri", E_eta, k)
                    inj_E_eta = inj_eta.unsqueeze(2) * z_eta.view(B, 1, self.r_eta, 1, 1)
                    if trace_injector is not None:
                        E_eta_ideal = gam_4.unsqueeze(2) * E_eta - eta_4.unsqueeze(2) * torch.einsum("bhri,bhj->bhrij", Eeta_k, k) + inj_E_eta
                        E_eta = trace_injector.apply_matrix_trace("E_eta", E_eta, E_eta_ideal, gam_4.unsqueeze(2), inj_E_eta)
                    else:
                        E_eta.mul_(gam_4.unsqueeze(2)).sub_(eta_4.unsqueeze(2) * torch.einsum("bhri,bhj->bhrij", Eeta_k, k)).add_(inj_E_eta)

                    Egam_k = torch.einsum("bhrij,bhj->bhri", E_gam, k)
                    inj_E_gam = inj_gam.unsqueeze(2) * z_gam.view(B, 1, self.r_gam, 1, 1)
                    if trace_injector is not None:
                        E_gam_ideal = gam_4.unsqueeze(2) * E_gam - eta_4.unsqueeze(2) * torch.einsum("bhri,bhj->bhrij", Egam_k, k) + inj_E_gam
                        E_gam = trace_injector.apply_matrix_trace("E_gam", E_gam, E_gam_ideal, gam_4.unsqueeze(2), inj_E_gam)
                    else:
                        E_gam.mul_(gam_4.unsqueeze(2)).sub_(eta_4.unsqueeze(2) * torch.einsum("bhri,bhj->bhrij", Egam_k, k)).add_(inj_E_gam)
                else:
                    Eeta_k = torch.einsum("bvhij,bhj->bvhi", E_eta, k)
                    if trace_injector is not None:
                        inj_E_eta_full = torch.zeros_like(E_eta)
                        inj_E_eta_full[b_idx, tok] = inj_eta
                        E_eta_ideal = gam_4.unsqueeze(1) * E_eta - eta_4.unsqueeze(1) * torch.einsum("bvhi,bhj->bvhij", Eeta_k, k) + inj_E_eta_full
                        E_eta = trace_injector.apply_matrix_trace("E_eta", E_eta, E_eta_ideal, gam_4.unsqueeze(1), inj_E_eta_full)
                    else:
                        E_eta.mul_(gam_4.unsqueeze(1)).sub_(eta_4.unsqueeze(1) * torch.einsum("bvhi,bhj->bvhij", Eeta_k, k))
                        E_eta[b_idx, tok] += inj_eta

                    Egam_k = torch.einsum("bvhij,bhj->bvhi", E_gam, k)
                    if trace_injector is not None:
                        inj_E_gam_full = torch.zeros_like(E_gam)
                        inj_E_gam_full[b_idx, tok] = inj_gam
                        E_gam_ideal = gam_4.unsqueeze(1) * E_gam - eta_4.unsqueeze(1) * torch.einsum("bvhi,bhj->bvhij", Egam_k, k) + inj_E_gam_full
                        E_gam = trace_injector.apply_matrix_trace("E_gam", E_gam, E_gam_ideal, gam_4.unsqueeze(1), inj_E_gam_full)
                    else:
                        E_gam.mul_(gam_4.unsqueeze(1)).sub_(eta_4.unsqueeze(1) * torch.einsum("bvhi,bhj->bvhij", Egam_k, k))
                        E_gam[b_idx, tok] += inj_gam

                    eb_k = torch.einsum("bhij,bhj->bhi", e_beta_eta, k)
                    if trace_injector is not None:
                        eb_ideal = gam_4 * e_beta_eta - eta_4 * torch.einsum("bhi,bhj->bhij", eb_k, k) + inj_eta
                        e_beta_eta = trace_injector.apply_matrix_trace("e_beta_eta", e_beta_eta, eb_ideal, gam_4, inj_eta)
                    else:
                        e_beta_eta.mul_(gam_4).sub_(eta_4 * torch.einsum("bhi,bhj->bhij", eb_k, k)).add_(inj_eta)

                    eg_k = torch.einsum("bhij,bhj->bhi", e_beta_gam, k)
                    if trace_injector is not None:
                        eg_ideal = gam_4 * e_beta_gam - eta_4 * torch.einsum("bhi,bhj->bhij", eg_k, k) + inj_gam
                        e_beta_gam = trace_injector.apply_matrix_trace("e_beta_gam", e_beta_gam, eg_ideal, gam_4, inj_gam)
                    else:
                        e_beta_gam.mul_(gam_4).sub_(eta_4 * torch.einsum("bhi,bhj->bhij", eg_k, k)).add_(inj_gam)

        return total_loss, grads

    @torch.no_grad()
    def local_grads_for_verify(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask_last_only: bool = True,
        trace_injector=None,
    ) -> dict[str, torch.Tensor]:
        _, grads = self._compute_local_grads(x, y, mask_last_only=mask_last_only, trace_injector=trace_injector)
        return grads

    @torch.no_grad()
    def local_train_step(self, x: torch.Tensor, y: torch.Tensor, trace_injector=None) -> float:
        loss, grads = self._compute_local_grads(x, y, mask_last_only=True, trace_injector=trace_injector)
        self._get_opt().step(self, grads)
        return float(loss)

    @torch.no_grad()
    def measure_gate_selectivity(self, x: torch.Tensor, store_val_mask: np.ndarray, noise_val_mask: np.ndarray) -> dict:
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        etas, gams = [], []
        for t in range(L):
            tok = x[:, t]
            e_tok = self.sensory_code[tok]
            h1_prev = h1
            a1 = torch.sigmoid(e_tok @ self.t1_Wa + self.t1_ba)
            u1 = torch.tanh(e_tok @ self.t1_Wu + self.t1_bu)
            h1 = a1 * h1_prev + (1.0 - a1) * u1
            if self.gate_mode == "context":
                z_eta, z_gam = self._ctx_z_eta_gam(h1_prev)
                et = torch.sigmoid(z_eta @ self.fw_Weta.T).mean(-1)
                gm = torch.sigmoid(z_gam @ self.fw_Wgam.T).mean(-1)
            else:
                et = torch.sigmoid(self.fw_Weta[tok] + self.fw_beta_eta).mean(-1)
                gm = torch.sigmoid(self.fw_Wgam[tok] + self.fw_beta_gam).mean(-1)
            etas.append(et.cpu().numpy())
            gams.append(gm.cpu().numpy())
        et_arr = np.stack(etas, axis=1)
        gm_arr = np.stack(gams, axis=1)
        return {
            "eta_on_STORE_val": round(float(et_arr[store_val_mask].mean()), 4),
            "eta_on_NOISE_val": round(float(et_arr[noise_val_mask].mean()), 4),
            "gam_on_NOISE_val": round(float(gm_arr[noise_val_mask].mean()), 4),
        }


# ===========================================================================
# 4. Round9UnifiedLMSolver:
#    - Full 4-factor orthogonal analog_cfg (use_bregman, centered_2phase, beta, optimizer)
#      + t_inf, rc_avg_window, lr, wd overrides
#    - get_hidden_decorrelation_stats(x) for batch=1 representation collapse tracking
# ===========================================================================
class Round9UnifiedLMSolver(nn.Module):
    def __init__(
        self,
        vocab: int = 256,
        outputs: int = 256,
        scale: str = "1.91M",
        variant: str = "full_online",
        analog_cfg: Optional[dict] = None,
    ):
        super().__init__()
        self.vocab = int(vocab)
        self.outputs = int(outputs)
        self.scale = str(scale)
        self.variant = str(variant)
        self.analog_cfg = dict(analog_cfg or {})
        self.gate_traces_enabled = True

        if scale == "1.91M":
            d1, d2, fw_heads, fw_dim, sp_w = 320, 320, 4, 48, 552
        elif scale == "6.65M":
            d1, d2, fw_heads, fw_dim, sp_w = 576, 576, 8, 48, 1152
        else:
            raise ValueError(f"Unsupported scale: {scale}")

        self.d1, self.d2 = d1, d2
        self.fw_heads, self.fw_dim = fw_heads, fw_dim
        self.d_fw = fw_heads * fw_dim
        self.inv_sqrt_d = 1.0 / math.sqrt(fw_dim)
        self.gate_rank = 2

        self.t1_Wa = nn.Parameter(torch.randn(self.vocab, d1) * 0.35)
        self.t1_ba = nn.Parameter(torch.linspace(-1.5, 2.5, d1))
        self.t1_Wu = nn.Parameter(torch.randn(self.vocab, d1) * 0.65)
        self.t1_bu = nn.Parameter(torch.zeros(d1))

        s2 = 1.0 / math.sqrt(d1)
        self.t2_Wa = nn.Parameter(torch.randn(d1, d2) * (0.5 * s2))
        self.t2_ba = nn.Parameter(torch.linspace(-0.5, 3.5, d2))
        self.t2_Wu = nn.Parameter(torch.randn(d1, d2) * s2)
        self.t2_bu = nn.Parameter(torch.zeros(d2))

        sf = 1.0 / math.sqrt(d1)
        self.fw_Wq = nn.Parameter(torch.randn(self.d_fw, d1) * sf)
        self.fw_Wk = nn.Parameter(torch.randn(self.d_fw, d1) * sf)
        self.fw_Wv = nn.Parameter(torch.randn(self.d_fw, d1) * sf)

        Q_z, _ = torch.linalg.qr(torch.randn(2 * d1, self.gate_rank - 1))
        self.register_buffer("W_z_ctx", Q_z.T.contiguous() * math.sqrt(2.0 * d1 / (self.gate_rank - 1)))

        w_eta = torch.randn(fw_heads, self.gate_rank) * 0.15
        w_eta[:, -1] = -0.5
        w_gam = torch.randn(fw_heads, self.gate_rank) * 0.15
        w_gam[:, -1] = torch.linspace(2.0, 2.5, fw_heads)
        self.fw_Weta = nn.Parameter(w_eta)
        self.fw_Wgam = nn.Parameter(w_gam)

        # Resolve presets + explicit orthogonal overrides (explicit keys ALWAYS win!)
        acfg = self.analog_cfg
        analog_mode = acfg.get("analog_mode", "")
        has_explicit_analog = any(
            k in acfg and acfg[k] is not None
            for k in ("use_bregman", "centered_2phase", "beta", "optimizer", "t_inf", "rc_avg_window", "lr", "wd")
        )
        if analog_mode == "frontier":
            defaults = dict(
                use_bregman=True, centered_2phase=True, beta=0.20, optimizer="lion",
                t_inf=24, rc_avg_window=12, lr_x=0.28, mom_x=0.25,
            )
        elif analog_mode == "baseline_1phase":
            defaults = dict(
                use_bregman=False, centered_2phase=False, beta=0.02, optimizer="adam",
                t_inf=24, rc_avg_window=12, lr_x=0.28, mom_x=0.25,
            )
        elif has_explicit_analog:
            defaults = dict(
                use_bregman=False, centered_2phase=False, beta=0.02, optimizer="adam",
                t_inf=24, rc_avg_window=12, lr_x=0.28, mom_x=0.25,
            )
        else:
            defaults = dict(
                use_bregman=False, centered_2phase=False, beta=0.02, optimizer="adam",
                t_inf=20, rc_avg_window=1, lr_x=0.30, mom_x=0.30,
            )

        use_bregman = bool(acfg["use_bregman"]) if ("use_bregman" in acfg and acfg["use_bregman"] is not None) else defaults["use_bregman"]
        centered_2phase = bool(acfg["centered_2phase"]) if ("centered_2phase" in acfg and acfg["centered_2phase"] is not None) else defaults["centered_2phase"]
        beta = float(acfg["beta"]) if ("beta" in acfg and acfg["beta"] is not None) else defaults["beta"]
        self.optimizer_kind = str(acfg["optimizer"]).lower() if ("optimizer" in acfg and acfg["optimizer"] is not None) else defaults["optimizer"]
        if self.optimizer_kind not in ("adam", "lion"):
            raise ValueError(f"Unsupported optimizer in analog_cfg: {self.optimizer_kind}")
        t_inf = int(acfg["t_inf"]) if ("t_inf" in acfg and acfg["t_inf"] is not None) else defaults["t_inf"]
        rc_explicit = ("rc_avg_window" in acfg and acfg["rc_avg_window"] is not None)
        rc_win = int(acfg["rc_avg_window"]) if rc_explicit else defaults["rc_avg_window"]
        lr_x = float(acfg["lr_x"]) if ("lr_x" in acfg and acfg["lr_x"] is not None) else defaults["lr_x"]
        mom_x = float(acfg["mom_x"]) if ("mom_x" in acfg and acfg["mom_x"] is not None) else defaults["mom_x"]

        self._opt_lr_override = float(acfg["lr"]) if ("lr" in acfg and acfg["lr"] is not None) else None
        self._opt_wd_override = float(acfg["wd"]) if ("wd" in acfg and acfg["wd"] is not None) else None

        self.use_fw_readout = (variant != "no_fw_online")
        use_lat = (variant != "no_lateral_online")

        self.d_u = self.vocab + d1 + d2 + self.d_fw
        self.spatial = OnlineAnalogSpatialPC(
            d_in=self.d_u,
            d_h=sp_w,
            outputs=self.outputs,
            depth=3,
            use_bregman=use_bregman,
            centered_2phase=centered_2phase,
            use_lateral_online=use_lat,
            lateral_lam=0.40,
            beta=beta,
            t_inf=t_inf,
            rc_avg_window=rc_win,
            rc_explicit=rc_explicit,
            lr_x=lr_x,
            mom_x=mom_x,
        )
        self._sp_w = sp_w
        self._opt_lm: Optional[object] = None
        self._opt_b1: Optional[LocalSynapseAdam] = None

    def _get_opt_lm(self):
        if self._opt_lm is None:
            mup_scale = min(1.0, 320.0 / float(self._sp_w))
            if self.optimizer_kind == "lion":
                base_lr = self._opt_lr_override if self._opt_lr_override is not None else 5.5e-4
                wd = self._opt_wd_override if self._opt_wd_override is not None else 0.005
                lr_map = {f"spatial.W.{k}": base_lr * mup_scale for k in range(3)}
                lr_map["spatial.W_out"] = base_lr * mup_scale
                self._opt_lm = LocalAnalogLion(self, lr=base_lr, beta1=0.9, beta2=0.99, wd=wd, lr_map=lr_map)
            else:
                base_lr = self._opt_lr_override if self._opt_lr_override is not None else 0.001
                wd = self._opt_wd_override if self._opt_wd_override is not None else 0.0
                lr_map = {f"spatial.W.{k}": base_lr * mup_scale for k in range(3)}
                lr_map["spatial.W_out"] = base_lr * mup_scale
                self._opt_lm = LocalSynapseAdam(self, lr=base_lr, elem_clip=0.05, wd=wd, lr_map=lr_map)
        return self._opt_lm

    def _get_opt_b1(self) -> LocalSynapseAdam:
        if self._opt_b1 is None:
            mup_scale = min(1.0, 320.0 / float(self._sp_w))
            base_lr = self._opt_lr_override if self._opt_lr_override is not None else 0.0008
            wd = self._opt_wd_override if self._opt_wd_override is not None else 0.0
            lr_map = {f"spatial.W.{k}": base_lr * mup_scale for k in range(3)}
            lr_map["spatial.W_out"] = base_lr * mup_scale
            self._opt_b1 = LocalSynapseAdam(self, lr=base_lr, elem_clip=0.05, wd=wd, lr_map=lr_map)
        return self._opt_b1

    def _ctx_z_aug(self, h1_prev: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        z_core = torch.tanh(torch.cat([h1_prev, h1], dim=-1) @ self.W_z_ctx.T)
        ones = torch.ones(h1.shape[0], 1, device=h1.device, dtype=h1.dtype)
        return torch.cat([z_core, ones], dim=-1)

    def init_stream_state(self, batch_size: int) -> dict[str, torch.Tensor]:
        device, dtype = self.t1_Wa.device, self.t1_Wa.dtype
        return {
            "S": torch.zeros(batch_size, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype),
            "h1": torch.zeros(batch_size, self.d1, device=device, dtype=dtype),
            "h2": torch.zeros(batch_size, self.d2, device=device, dtype=dtype),
            "Z": torch.zeros(batch_size, self.fw_heads, self.d1, self.fw_dim, device=device, dtype=dtype),
            "E_eta": torch.zeros(batch_size, self.fw_heads, self.gate_rank, self.fw_dim, self.fw_dim, device=device, dtype=dtype),
            "E_gam": torch.zeros(batch_size, self.fw_heads, self.gate_rank, self.fw_dim, self.fw_dim, device=device, dtype=dtype),
            "e1_Wa": torch.zeros(batch_size, self.vocab, self.d1, device=device, dtype=dtype),
            "e1_Wu": torch.zeros(batch_size, self.vocab, self.d1, device=device, dtype=dtype),
            "e1_ba": torch.zeros(batch_size, self.d1, device=device, dtype=dtype),
            "e1_bu": torch.zeros(batch_size, self.d1, device=device, dtype=dtype),
            "e2_Wa": torch.zeros(batch_size, self.d1, self.d2, device=device, dtype=dtype),
            "e2_Wu": torch.zeros(batch_size, self.d1, self.d2, device=device, dtype=dtype),
            "e2_ba": torch.zeros(batch_size, self.d2, device=device, dtype=dtype),
            "e2_bu": torch.zeros(batch_size, self.d2, device=device, dtype=dtype),
        }

    def _compute_u_seq(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        h2 = torch.zeros(B, self.d2, device=device, dtype=dtype)
        S = torch.zeros(B, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
        u_list = []

        for t in range(L):
            tok = x[:, t]
            x_oh = F.one_hot(tok, num_classes=self.vocab).to(dtype)
            h1_prev = h1
            a1 = torch.sigmoid(self.t1_Wa[tok] + self.t1_ba)
            u1 = torch.tanh(self.t1_Wu[tok] + self.t1_bu)
            h1 = a1 * h1_prev + (1.0 - a1) * u1
            a2 = torch.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
            u2 = torch.tanh(h1 @ self.t2_Wu + self.t2_bu)
            h2 = a2 * h2 + (1.0 - a2) * u2

            q = torch.tanh((h1 @ self.fw_Wq.T).view(B, self.fw_heads, self.fw_dim)) * self.inv_sqrt_d
            r = (
                torch.einsum("bhij,bhj->bhi", S, q).reshape(B, self.d_fw)
                if self.use_fw_readout
                else torch.zeros(B, self.d_fw, device=device, dtype=dtype)
            )
            u_list.append(torch.cat([x_oh, h1, h2, r], dim=-1))

            k = torch.tanh((h1 @ self.fw_Wk.T).view(B, self.fw_heads, self.fw_dim)) * self.inv_sqrt_d
            v = (h1 @ self.fw_Wv.T).view(B, self.fw_heads, self.fw_dim)
            z_t = self._ctx_z_aug(h1_prev, h1)
            eta = torch.sigmoid(z_t @ self.fw_Weta.T).view(B, self.fw_heads, 1, 1)
            gam = torch.sigmoid(z_t @ self.fw_Wgam.T).view(B, self.fw_heads, 1, 1)
            old_v = torch.einsum("bhij,bhj->bhi", S, k)
            S = gam * S + eta * torch.einsum("bhi,bhj->bhij", v - old_v, k)

        return torch.stack(u_list, dim=1)

    def forward_bptt(self, x: torch.Tensor, mask_last_only: bool = False) -> torch.Tensor:
        B, L = x.shape
        u_seq = self._compute_u_seq(x)
        if mask_last_only:
            logits, _ = self.spatial.forward_exact(u_seq[:, -1, :])
            return logits
        logits, _ = self.spatial.forward_exact(u_seq.reshape(B * L, self.d_u))
        return logits.view(B, L, self.outputs)

    @torch.no_grad()
    def get_hidden_decorrelation_stats(self, x: torch.Tensor) -> dict:
        """
        Runs clean forward_exact on x (B, L) and computes per-spatial-layer:
          - eff_rank_k: Participation Ratio = (sum lambda_i)^2 / sum(lambda_i^2) of centered Cov(tanh(x_k))
          - mean_abs_cos_k: Mean off-diagonal |cos(a_i, a_j)| across neurons in layer k
        """
        B, L = x.shape
        u_flat = self._compute_u_seq(x).reshape(B * L, self.d_u)
        _, xs = self.spatial.forward_exact(u_flat)
        stats = {}
        ranks, cosines = [], []
        for k, xk in enumerate(xs):
            a = torch.tanh(xk).to(torch.float64)
            N, d_h = a.shape
            a_c = a - a.mean(dim=0, keepdim=True)
            cov = (a_c.T @ a_c) / float(max(1, N - 1))
            eigs = torch.linalg.eigvalsh(cov).clamp_min(0.0)
            pr = float((eigs.sum() ** 2) / eigs.square().sum().clamp_min(1e-30))

            norms = a_c.norm(dim=0, keepdim=True).clamp_min(1e-12)
            a_u = a_c / norms
            cos_mat = (a_u.T @ a_u).abs()
            off_sum = float(cos_mat.sum() - cos_mat.diagonal().sum())
            mean_cos = off_sum / float(max(1, d_h * (d_h - 1)))

            stats[f"eff_rank_{k}"] = round(pr, 4)
            stats[f"mean_abs_cos_{k}"] = round(mean_cos, 6)
            ranks.append(pr)
            cosines.append(mean_cos)
        stats["mean_eff_rank"] = round(float(np.mean(ranks)), 4)
        stats["mean_abs_cos"] = round(float(np.mean(cosines)), 6)
        return stats

    @torch.no_grad()
    def forward_noisy(self, x: torch.Tensor, noise_injector) -> torch.Tensor:
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        h2 = torch.zeros(B, self.d2, device=device, dtype=dtype)
        S = torch.zeros(B, self.fw_heads, self.fw_dim, self.fw_dim, device=device, dtype=dtype)
        u_list = []

        for t in range(L):
            tok = x[:, t]
            x_oh = F.one_hot(tok, num_classes=self.vocab).to(dtype)
            h1_prev = h1
            a1 = torch.sigmoid(self.t1_Wa[tok] + self.t1_ba)
            u1 = torch.tanh(self.t1_Wu[tok] + self.t1_bu)
            h1 = noise_injector.corrupt_temporal_state(a1 * h1_prev + (1.0 - a1) * u1)
            a2 = torch.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
            u2 = torch.tanh(h1 @ self.t2_Wu + self.t2_bu)
            h2 = noise_injector.corrupt_temporal_state(a2 * h2 + (1.0 - a2) * u2)

            q = torch.tanh((h1 @ self.fw_Wq.T).view(B, self.fw_heads, self.fw_dim)) * self.inv_sqrt_d
            r = (
                torch.einsum("bhij,bhj->bhi", S, q).reshape(B, self.d_fw)
                if self.use_fw_readout
                else torch.zeros(B, self.d_fw, device=device, dtype=dtype)
            )
            u_list.append(torch.cat([x_oh, h1, h2, r], dim=-1))

            k = torch.tanh((h1 @ self.fw_Wk.T).view(B, self.fw_heads, self.fw_dim)) * self.inv_sqrt_d
            v = (h1 @ self.fw_Wv.T).view(B, self.fw_heads, self.fw_dim)
            z_t = self._ctx_z_aug(h1_prev, h1)
            eta = torch.sigmoid(z_t @ self.fw_Weta.T).view(B, self.fw_heads, 1, 1)
            gam = torch.sigmoid(z_t @ self.fw_Wgam.T).view(B, self.fw_heads, 1, 1)
            old_v = torch.einsum("bhij,bhj->bhi", S, k)
            S = noise_injector.corrupt_temporal_state(gam * S + eta * torch.einsum("bhi,bhj->bhij", v - old_v, k))

        logits, _ = self.spatial.forward_noisy(torch.stack(u_list, dim=1).reshape(B * L, self.d_u), noise_injector)
        return logits.view(B, L, self.outputs)

    @torch.no_grad()
    def _unified_local_chunk(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        stream_state: dict[str, torch.Tensor],
        noise_injector=None,
    ):
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        b_idx = torch.arange(B, device=device)
        grads = {n: torch.zeros_like(p) for n, p in self.named_parameters() if p.requires_grad}

        S = stream_state["S"]
        h1 = stream_state["h1"]
        h2 = stream_state["h2"]
        Z = stream_state["Z"]
        E_eta = stream_state["E_eta"]
        E_gam = stream_state["E_gam"]
        e1_Wa, e1_Wu, e1_ba, e1_bu = stream_state["e1_Wa"], stream_state["e1_Wu"], stream_state["e1_ba"], stream_state["e1_bu"]
        e2_Wa, e2_Wu, e2_ba, e2_bu = stream_state["e2_Wa"], stream_state["e2_Wu"], stream_state["e2_ba"], stream_state["e2_bu"]

        if noise_injector is not None:
            t2_Wa_fb = noise_injector.effective_feedback_weight(self.t2_Wa, "t2_Wa")
            t2_Wu_fb = noise_injector.effective_feedback_weight(self.t2_Wu, "t2_Wu")
            fw_Wq_fb = noise_injector.effective_feedback_weight(self.fw_Wq, "fw_Wq")
        else:
            t2_Wa_fb, t2_Wu_fb, fw_Wq_fb = self.t2_Wa, self.t2_Wu, self.fw_Wq

        h1_list, pa1_list, pu1_list, pa2_list, pu2_list = [], [], [], [], []
        tq_list, q_list, S_prev_list, Zq_list, Eeta_q_list, Egam_q_list = [], [], [], [], [], []
        tk_list, k_list, errw_list, eta_list = [], [], [], []
        u_list = []

        for t in range(L):
            tok = x[:, t]
            x_oh = F.one_hot(tok, num_classes=self.vocab).to(dtype)
            h1_prev = h1
            a1 = torch.sigmoid(self.t1_Wa[tok] + self.t1_ba)
            u1 = torch.tanh(self.t1_Wu[tok] + self.t1_bu)
            h1 = a1 * h1_prev + (1.0 - a1) * u1
            if noise_injector is not None:
                h1 = noise_injector.corrupt_temporal_state(h1)
            h1_list.append(h1)
            pa1_list.append((a1, a1 * (1.0 - a1) * (h1_prev - u1)))
            pu1_list.append((1.0 - a1) * (1.0 - u1 * u1))

            h2_prev = h2
            a2 = torch.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
            u2 = torch.tanh(h1 @ self.t2_Wu + self.t2_bu)
            h2 = a2 * h2_prev + (1.0 - a2) * u2
            if noise_injector is not None:
                h2 = noise_injector.corrupt_temporal_state(h2)
            pa2_list.append((a2, a2 * (1.0 - a2) * (h2_prev - u2)))
            pu2_list.append((1.0 - a2) * (1.0 - u2 * u2))

            S_prev_list.append(S.clone())
            tq = torch.tanh((h1 @ self.fw_Wq.T).view(B, self.fw_heads, self.fw_dim))
            q = tq * self.inv_sqrt_d
            r = (
                torch.einsum("bhij,bhj->bhi", S, q).reshape(B, self.d_fw)
                if self.use_fw_readout
                else torch.zeros(B, self.d_fw, device=device, dtype=dtype)
            )
            tq_list.append(tq)
            q_list.append(q)
            Zq_list.append(torch.einsum("bhkd,bhd->bhk", Z, q))
            Eeta_q_list.append(torch.einsum("bhrij,bhj->bhri", E_eta, q))
            Egam_q_list.append(torch.einsum("bhrij,bhj->bhri", E_gam, q))
            u_list.append(torch.cat([x_oh, h1, h2, r], dim=-1))

            S_prev = S
            tk = torch.tanh((h1 @ self.fw_Wk.T).view(B, self.fw_heads, self.fw_dim))
            k = tk * self.inv_sqrt_d
            v = (h1 @ self.fw_Wv.T).view(B, self.fw_heads, self.fw_dim)
            z_t = self._ctx_z_aug(h1_prev, h1)
            eta = torch.sigmoid(z_t @ self.fw_Weta.T).view(B, self.fw_heads, 1)
            gam = torch.sigmoid(z_t @ self.fw_Wgam.T).view(B, self.fw_heads, 1)
            old_v = torch.einsum("bhij,bhj->bhi", S, k)
            err_w = v - old_v
            tk_list.append(tk); k_list.append(k); errw_list.append(err_w); eta_list.append(eta)

            eta_4, gam_4 = eta.unsqueeze(-1), gam.unsqueeze(-1)
            S = gam_4 * S + eta_4 * torch.einsum("bhi,bhj->bhij", err_w, k)
            if noise_injector is not None:
                S = noise_injector.corrupt_temporal_state(S)
            Zk = torch.einsum("bhkd,bhd->bhk", Z, k)
            Z = gam_4 * Z + eta_4 * torch.einsum("bhk,bhd->bhkd", h1.unsqueeze(1) - Zk, k)

            inj_eta = (eta * (1.0 - eta)).unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", err_w, k)
            inj_gam = (gam * (1.0 - gam)).unsqueeze(-1) * S_prev
            Eeta_k = torch.einsum("bhrij,bhj->bhri", E_eta, k)
            E_eta = gam_4.unsqueeze(2) * E_eta - eta_4.unsqueeze(2) * torch.einsum("bhri,bhj->bhrij", Eeta_k, k) + inj_eta.unsqueeze(2) * z_t.view(B, 1, self.gate_rank, 1, 1)
            Egam_k = torch.einsum("bhrij,bhj->bhri", E_gam, k)
            E_gam = gam_4.unsqueeze(2) * E_gam - eta_4.unsqueeze(2) * torch.einsum("bhri,bhj->bhrij", Egam_k, k) + inj_gam.unsqueeze(2) * z_t.view(B, 1, self.gate_rank, 1, 1)

        u_flat = torch.stack(u_list, dim=1).reshape(B * L, self.d_u)
        y_flat = y.reshape(B * L)
        loss, sp_grads, delta_u = self.spatial.pc_local_grads(
            u_flat, y_flat, need_delta_u=True, noise_injector=noise_injector, update_lateral=True
        )
        for k_sp, g_sp in sp_grads.items():
            grads[f"spatial.{k_sp}"] = g_sp

        du_seq = delta_u.view(B, L, self.d_u)
        off = self.vocab
        d1_seq = du_seq[:, :, off : off + self.d1].clone(); off += self.d1
        d2_seq = du_seq[:, :, off : off + self.d2]; off += self.d2
        dfw_seq = du_seq[:, :, off : off + self.d_fw]

        for t in range(L):
            tok = x[:, t]
            a1, pa1 = pa1_list[t]; pu1 = pu1_list[t]
            e1_Wa.mul_(a1.unsqueeze(1)); e1_Wa[b_idx, tok, :] += pa1
            e1_Wu.mul_(a1.unsqueeze(1)); e1_Wu[b_idx, tok, :] += pu1
            e1_ba.mul_(a1).add_(pa1); e1_bu.mul_(a1).add_(pu1)
            h1_t = h1_list[t]

            a2, pa2 = pa2_list[t]; pu2 = pu2_list[t]
            e2_Wa.mul_(a2.unsqueeze(1)).add_(h1_t.unsqueeze(2) * pa2.unsqueeze(1))
            e2_Wu.mul_(a2.unsqueeze(1)).add_(h1_t.unsqueeze(2) * pu2.unsqueeze(1))
            e2_ba.mul_(a2).add_(pa2); e2_bu.mul_(a2).add_(pu2)

            d1_t, d2_t = d1_seq[:, t, :], d2_seq[:, t, :]
            grads["t2_Wa"] += (e2_Wa * d2_t.unsqueeze(1)).sum(dim=0)
            grads["t2_Wu"] += (e2_Wu * d2_t.unsqueeze(1)).sum(dim=0)
            grads["t2_ba"] += (e2_ba * d2_t).sum(dim=0)
            grads["t2_bu"] += (e2_bu * d2_t).sum(dim=0)
            d1_t = d1_t + (d2_t * pa2) @ t2_Wa_fb.T + (d2_t * pu2) @ t2_Wu_fb.T

            d_r = (
                dfw_seq[:, t, :] if self.use_fw_readout else torch.zeros_like(dfw_seq[:, t, :])
            ).view(B, self.fw_heads, self.fw_dim)
            tq, q, S_t = tq_list[t], q_list[t], S_prev_list[t]
            d_q = torch.einsum("bhij,bhi->bhj", S_t, d_r)
            d_q_raw = (d_q * self.inv_sqrt_d * (1.0 - tq * tq)).reshape(B, self.d_fw)
            grads["fw_Wq"] += d_q_raw.T @ h1_t
            d1_t = d1_t + d_q_raw @ fw_Wq_fb

            grads["fw_Wv"] += torch.einsum("bhi,bhk->hik", d_r, Zq_list[t]).reshape(self.d_fw, self.d1)
            grads["fw_Weta"] += torch.einsum("bhi,bhri->hr", d_r, Eeta_q_list[t])
            grads["fw_Wgam"] += torch.einsum("bhi,bhri->hr", d_r, Egam_q_list[t])

            if t > 0:
                S_p, h1_p = S_prev_list[t - 1], h1_list[t - 1]
                tk_p, k_p, err_wp, eta_p = tk_list[t - 1], k_list[t - 1], errw_list[t - 1], eta_list[t - 1]
                alpha = (k_p * q).sum(dim=-1, keepdim=True)
                beta_d = (d_r * err_wp).sum(dim=-1, keepdim=True)
                St_dr = torch.einsum("bhij,bhi->bhj", S_p, d_r)
                d_k = eta_p * (beta_d * q - alpha * St_dr)
                d_k_raw = (d_k * self.inv_sqrt_d * (1.0 - tk_p * tk_p)).reshape(B, self.d_fw)
                grads["fw_Wk"] += d_k_raw.T @ h1_p

            grads["t1_Wa"] += (e1_Wa * d1_t.unsqueeze(1)).sum(dim=0)
            grads["t1_Wu"] += (e1_Wu * d1_t.unsqueeze(1)).sum(dim=0)
            grads["t1_ba"] += (e1_ba * d1_t).sum(dim=0)
            grads["t1_bu"] += (e1_bu * d1_t).sum(dim=0)

        new_state = {
            "S": S, "h1": h1, "h2": h2, "Z": Z, "E_eta": E_eta, "E_gam": E_gam,
            "e1_Wa": e1_Wa, "e1_Wu": e1_Wu, "e1_ba": e1_ba, "e1_bu": e1_bu,
            "e2_Wa": e2_Wa, "e2_Wu": e2_Wu, "e2_ba": e2_ba, "e2_bu": e2_bu,
        }
        return loss, grads, new_state

    @torch.no_grad()
    def local_stream_step_b1(self, x1: torch.Tensor, y1: torch.Tensor, stream_state: dict) -> tuple[float, dict]:
        assert x1.shape[0] == 1, "local_stream_step_b1 requires batch_size == 1!"
        loss, grads, new_state = self._unified_local_chunk(x1, y1, stream_state, noise_injector=None)
        self._get_opt_b1().step(self, grads)
        return float(loss), new_state

    @torch.no_grad()
    def local_lm_step(self, x: torch.Tensor, y: torch.Tensor, noise_injector=None) -> float:
        st = self.init_stream_state(x.shape[0])
        loss, grads, _ = self._unified_local_chunk(x, y, st, noise_injector=noise_injector)
        self._get_opt_lm().step(self, grads)
        return float(loss)


# ===========================================================================
# 5. Required Locked Factory Functions (`ROUND9_SOLVER_SPEC.md`)
# ===========================================================================
def build_recall_solver(
    vocab: int = 512,
    outputs: int = 16,
    fast_weight_budget: int = 1024,
    mode: str = "full",
    for_f64_verify: bool = False,
    gate_rank: Optional[int] = None,
    key_mode: str = "key_trace",
    spatial_beta: Optional[float] = None,
    spatial_ticks: Optional[int] = None,
    seed: int = 7,
    device=None,
) -> nn.Module:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    assert fast_weight_budget >= 1024, f"Expected fast_weight_budget >= 1024, got {fast_weight_budget}"
    m = Round9RecallSolver(
        vocab=vocab,
        outputs=outputs,
        mode=mode,
        for_f64_verify=for_f64_verify,
        gate_rank=gate_rank,
        key_mode=key_mode,
        spatial_beta=spatial_beta,
        spatial_ticks=spatial_ticks,
    )
    return m.to(device) if device is not None else m


def build_unified_lm_solver(
    vocab: int = 256,
    outputs: int = 256,
    scale: str = "1.91M",
    variant: str = "full_online",
    analog_cfg: Optional[dict] = None,
    seed: int = 7,
    device=None,
) -> nn.Module:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    m = Round9UnifiedLMSolver(
        vocab=vocab,
        outputs=outputs,
        scale=scale,
        variant=variant,
        analog_cfg=analog_cfg,
    )
    return m.to(device) if device is not None else m


# Backward-compatible alias
build_lm_solver = build_unified_lm_solver
