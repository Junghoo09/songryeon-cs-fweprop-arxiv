"""
SongRyeon Round 28B (Camp 7) — `93.0M` (`B = 1`) All-8-Layer Dual-Sketched Key RTRL `CUDAGraph` Benchmark
=========================================================================================================
Implants **Theorem R28-1 (Unbiased Dual-Sketched / Factored Non-Commutative Complex WY Key Forward RTRL)**
across **ALL 8 LAYERS (`L0..L7`)** of the `92,984,448`-parameter (`8L, d=1024, H=16, dk=64, B=1, W=64`)
Single-Organism Engine inside a single `torch.cuda.CUDAGraph` (`0%` Autograd, `40 Hz` hardware NVML power):

  - Solves Camp 6 (`R27-B`) Limitation #1 (`Top2-Ek` at `m_L=2` unsketched-`A` consumed `4,011.5 MiB` alloc /
    `4,802 MiB` graph pool for ONLY 2 layers `L6..L7` and dropped throughput from `2,480 -> 1,201 tok/s`).
  - By applying independent scaled Hadamard sketches `U_L in R^{m_L x dk}` (left state row axis) and
    `U_A in R^{m_A x dk}` (output key coordinate axis) with our **Rank-Factored `O(m_L m_A dk)` Jacobian
    Contraction** (never materializing `dk x dk` `Omega_k`!) and **Zero-Transpose `BF16` Tensor-Core Layout
    `(B, Hs, m_A, d_in, m_L, dk)`** (`100%` cuBLAS `bmm` for readout, homogeneous `A_suf` propagation, and
    window injection):
      * Enables **ALL 8 LAYERS (`L0..L7`)** of non-commutative 2D Key RTRL simultaneously!
      * Fair head-to-head `40 Hz` NVML comparison on `RTX 5080`:
          1. `R27 EventGate-Sk4 + Mk` (`all 8 layers Gate-Sk4 + isotropic Mk`)
          2. `R27 EventGate-Sk4 + Top2-Ek (m_L=2, unsketched-A, L6..L7 only)`
          3. `R28 EventGate-Sk4 + All8Layer-DualSketch-Ek (m_L=2, m_A=4, ALL 8 LAYERS L0..L7)`
          4. `R28 EventGate-Sk4 + All8Layer-DualSketch-Ek (m_L=4, m_A=4, ALL 8 LAYERS L0..L7)`
          5. `Unconfounded TBPTT-64 (BF16-SR + Lion CUDAGraph)`
      * Plus real `enwik8` 400-step (`25,600` bytes) online prequential learning BPB gain verification!
"""
from __future__ import annotations

import gc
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

import numpy as np
import torch as t
import torch.nn.functional as F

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

try:
    import r23_engine_copy as E23
except ModuleNotFoundError:
    import r23_enwik8_camp2_marathon as E23
    sys.modules["r23_engine_copy"] = E23
import r25_camp4_11gib_engine as R25
import r26a_b1_organism_cost_gap as A26
import r27b_93m_b1_kernel_fusion_and_sketched_key as B27
import verify_r27_event_clocked_rtrl_fp64 as V27


def sample_independent_dual_hadamard_sketches(
    B: int, Hs: int, dk: int, m_L: int, m_A: int, device: t.device, dtype: t.dtype, seed_offset: int = 0
) -> tuple[t.Tensor, t.Tensor]:
    """
    Draws independent scaled Hadamard projections `U_L (B, Hs, m_L, dk)` and `U_A (B, Hs, m_A, dk)`
    satisfying `E[U_L^T U_L] = I_dk`, `E[U_A^T U_A] = I_dk`, and `U_L _|_ U_A`.
    """
    H_full = V27.hadamard_pow2(dk, device, dtype)
    g = t.Generator(device="cpu").manual_seed(202807 + seed_offset)

    def _draw(m: int) -> t.Tensor:
        if m == dk:
            signs_f = ((t.randint(0, 2, (B, Hs, 1, dk), generator=g, dtype=t.float32) * 2.0 - 1.0)).to(device=device, dtype=dtype)
            return ((H_full.view(1, 1, dk, dk) * signs_f) / math.sqrt(float(dk))).contiguous()
        signs = (t.randint(0, 2, (B, Hs, 1, dk), generator=g, dtype=t.float32) * 2.0 - 1.0).to(device=device, dtype=dtype)
        idx = t.rand(B, Hs, dk, generator=g).argsort(dim=-1)[..., :m].to(device)
        return ((H_full[idx] * signs) / math.sqrt(float(m))).contiguous()

    return _draw(m_L), _draw(m_A)


class SongRyeonR28All8LayerDualSketchOrganism(B27.SongRyeonR27FusedB1Organism):
    """
    Upgrades `SongRyeonR27FusedB1Organism` (`92,984,448` params, `8L, d=1024, H=16, dk=64`) with
    **Theorem R28-1 All-8-Layer Dual-Sketched Key RTRL**:
      - `rtrl_mode = "r28_all8_dualsketch_2x4"`: `Gate-Sk4` + `DualSketch-Ek (m_L=2, m_A=4)` on **ALL 8 LAYERS (`L0..L7`)**
      - `rtrl_mode = "r28_all8_dualsketch_4x4"`: `Gate-Sk4` + `DualSketch-Ek (m_L=4, m_A=4)` on **ALL 8 LAYERS (`L0..L7`)**
      - Also preserves all R27 modes (`mk_fast`, `r27_event_gate_mk`, `r27_event_sketched`) for bit-exact apples-to-apples benchmark.
    """

    DUAL_MODES = {
        "r28_all8_dualsketch_2x4": (2, 4),
        "r28_all8_dualsketch_4x4": (4, 4),
    }

    def __init__(self, spec: E23.ScaleSpec, device: t.device, seed: int = 11, rtrl_mode: str = "r28_all8_dualsketch_4x4"):
        if rtrl_mode in self.DUAL_MODES:
            super().__init__(spec, device, seed=seed, rtrl_mode="r27_event_gate_mk")
            self.rtrl_mode = rtrl_mode
            self.dual_mL, self.dual_mA = self.DUAL_MODES[rtrl_mode]
        else:
            super().__init__(spec, device, seed=seed, rtrl_mode=rtrl_mode)
            self.dual_mL, self.dual_mA = 0, 0

    def init_stream_state(self, B: int = 1, with_rtrl: bool = True) -> dict:
        if self.rtrl_mode not in self.DUAL_MODES or not with_rtrl:
            return super().init_stream_state(B=B, with_rtrl=with_rtrl)

        m_g = 4
        m_L, m_A = self.dual_mL, self.dual_mA
        st = {
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device, dtype=t.float32) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device, dtype=t.bfloat16) for _ in range(self.D)],
            "rtrl_re": [],
            "rtrl_cp": [],
        }
        for l_idx in range(self.D):
            U_gr = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_g, self.device, t.float32)
            U_gc = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_g, self.device, t.float32)
            UkL_re, UkA_re = sample_independent_dual_hadamard_sketches(
                B, self.h_re, self.dk, m_L, m_A, self.device, t.float32, seed_offset=l_idx * 17 + 1
            )
            UkL_cp, UkA_cp = sample_independent_dual_hadamard_sketches(
                B, self.h_cp, self.dk, m_L, m_A, self.device, t.float32, seed_offset=l_idx * 17 + 9
            )
            # Zero-Transpose BF16 Tensor-Core Layout: `(B, Hs, m_A, d, m_L, dk)`!
            # Across all 8 layers: (2,4) = 192.0 MiB total; (4,4) = 384.0 MiB total!
            st["rtrl_re"].append({
                "Z": t.zeros(B, self.h_re, self.d, self.dk, device=self.device, dtype=t.float32),
                "U_g": U_gr,
                "EWb": t.zeros(B, self.h_re, m_g, self.d, self.dk, device=self.device, dtype=t.float32),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device, dtype=t.float32),
                "Uk_L": UkL_re,
                "Uk_A": UkA_re,
                "Ek_dual_re": t.zeros(B, self.h_re, m_A, self.d, m_L, self.dk, device=self.device, dtype=t.bfloat16),
            })
            st["rtrl_cp"].append({
                "Z": t.zeros(B, self.h_cp, self.d, self.dk, device=self.device, dtype=t.complex64),
                "U_g": U_gc,
                "EWb": t.zeros(B, self.h_cp, m_g, self.d, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
                "Uk_L": UkL_cp,
                "Uk_A": UkA_cp,
                "Ek_dual_re": t.zeros(B, self.h_cp, m_A, self.d, m_L, self.dk, device=self.device, dtype=t.bfloat16),
                "Ek_dual_im": t.zeros(B, self.h_cp, m_A, self.d, m_L, self.dk, device=self.device, dtype=t.bfloat16),
            })
        return st

    def _event_clocked_bwd_and_sketched_rtrl(self, l_idx, is_cplx, G_R, cb, xn_f, tK, nK, uK, rot, r_st, advance_rtrl):
        if "Ek_dual_re" not in r_st:
            return super()._event_clocked_bwd_and_sketched_rtrl(
                l_idx, is_cplx, G_R, cb, xn_f, tK, nK, uK, rot, r_st, advance_rtrl
            )

        (S_prev_all, Ka, Qa, ba, ea, nu_h, T_inv_all, U_err_all, M_causal_all, KKh_all, QKh_all), (
            L_strict, L_causal, lam_pow1, lam_end, lam_C
        ) = cb
        dtype = G_R.dtype
        B, Hs, _, C, dk = Ka.shape
        L = C

        lp1_c = lam_pow1.conj() if is_cplx else lam_pow1
        Qa_c = Qa.conj() if is_cplx else Qa
        Ka_c = Ka.conj() if is_cplx else Ka
        ba_row = ba.unsqueeze(-2).to(dtype)
        ba_col = ba.unsqueeze(-1).to(dtype)
        Mc_H = M_causal_all.conj().transpose(-1, -2) if is_cplx else M_causal_all.transpose(-1, -2)
        Tinv_H = T_inv_all.conj().transpose(-1, -2) if is_cplx else T_inv_all.transpose(-1, -2)
        Ue_H = U_err_all.conj().transpose(-1, -2) if is_cplx else U_err_all.transpose(-1, -2)
        Sp_c = S_prev_all.conj() if is_cplx else S_prev_all
        gRa = G_R.reshape(B, Hs, 1, C, dk)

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

        # 1. Value & Gate Cross-Window Readout + Propagators (identical to R27):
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
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), w_all * Ka_c)             # (B, Hs, 1, C, dk)
        eye_dk = t.eye(dk, device=self.device, dtype=dtype)
        A_suf = (lam_C * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lam_pow1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)

        if is_cplx:
            Wr = t.view_as_real(W_eff.squeeze(2).permute(0, 2, 1, 3).contiguous()).reshape(B, L, Hs * dk * 2)
            dZ = t.view_as_complex(t.bmm(xn_f.transpose(1, 2), Wr).view(B, self.d, Hs, dk, 2).permute(0, 2, 1, 3, 4).contiguous())
        else:
            Wr = W_eff.squeeze(2).permute(0, 2, 1, 3).reshape(B, L, Hs * dk)
            dZ = t.bmm(xn_f.transpose(1, 2), Wr).view(B, self.d, Hs, dk).permute(0, 2, 1, 3).contiguous()
        r_st["Z"].copy_(t.matmul(Z_prev, A_suf) + dZ)

        # Gate RTRL (`m_g = 4`) advance across all 8 layers:
        S_tg = t.matmul(Ug.unsqueeze(2), S_prev_all)
        U_tg = t.matmul(U_err_all, Ug.transpose(-1, -2).unsqueeze(2))
        P_g = lam_pow1.unsqueeze(-1) * S_tg.unsqueeze(3) + t.matmul(
            L_strict * ba_row, (U_tg.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, 1, C, m_g * dk)
        ).view(B, Hs, 1, C, m_g, dk)
        R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs, 1, C, dk * dk)).view(B, Hs, 1, C, dk, dk)
        A_t_end = lam_end.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut  # (B, Hs, 1, C, dk_a, dk_j)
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

        # ======================================================================================
        # 2. Theorem R28-1: All-8-Layer Rank-Factored Dual-Sketched Key RTRL (`cuBLAS BF16 bmm`!)
        # ======================================================================================
        UkL_f = r_st["Uk_L"]                   # (B, Hs, m_L, dk) real FP32
        UkA_f = r_st["Uk_A"]                   # (B, Hs, m_A, dk) real FP32
        UkL = UkL_f.to(dtype)
        m_L = UkL_f.shape[2]
        m_A = UkA_f.shape[2]
        BH = B * Hs

        # 2a) Zero-copy cuBLAS GEMV Readout from Ek_dual (`shape (B, Hs, m_A, d, m_L, dk)`):
        #     Re(conj(Gk) * Ek) = Gk_re * Ek_re + Gk_im * Ek_im!
        Gk = t.matmul(UkL, GS_0)               # (B, Hs, m_L, dk)
        Ek_re = r_st["Ek_dual_re"]             # (B, Hs, m_A, d, m_L, dk) BF16
        if is_cplx:
            Ek_im = r_st["Ek_dual_im"]
            Gk_re_bf = Gk.real.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            Gk_im_bf = Gk.imag.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            Mk_r = (
                t.bmm(Ek_re.view(BH, m_A * self.d, m_L * dk), Gk_re_bf)
                + t.bmm(Ek_im.view(BH, m_A * self.d, m_L * dk), Gk_im_bf)
            ).float().view(B, Hs, m_A, self.d)
        else:
            Gk_bf = Gk.reshape(BH, m_L * dk, 1).to(t.bfloat16)
            Mk_r = t.bmm(Ek_re.view(BH, m_A * self.d, m_L * dk), Gk_bf).float().view(B, Hs, m_A, self.d)
        # Un-sketch output key coordinate axis `a` via U_A^T:
        cross["gWk"] = t.matmul(UkA_f.transpose(-1, -2), Mk_r).sum(0)  # (Hs, dk, d)

        # 2b) Rank-Factored Dual-Sketched Jacobian Contraction (`O(m_L m_A dk)` — ZERO `dk x dk` Psi tensor!):
        #     w_A[b, h, t, r, a] = v_A[r, a] - (sum_{a'} v_A[r, a'] uK[a']) * uK[a],  v_A[r, a] = U_A[r, a] * s_a[a]
        s_a_f = ((1.0 - tK * tK) / nK)                                 # (B, Hs, L, dk) real FP32
        v_A = UkA_f.unsqueeze(2) * s_a_f.unsqueeze(3)                  # (B, Hs, L, m_A, dk)
        gamma_A = (v_A * uK.unsqueeze(3)).sum(dim=-1, keepdim=True)    # (B, Hs, L, m_A, 1)
        w_A = (v_A - gamma_A * uK.unsqueeze(3)).to(dtype)              # (B, Hs, L, m_A, dk)

        # Sketched pre-write state `P_k` (`shape (B, Hs, L, m_L, dk)`):
        S_tk = t.matmul(UkL.unsqueeze(2), S_prev_all)                  # (B, Hs, 1, m_L, dk)
        U_tk = t.matmul(U_err_all, UkL.transpose(-1, -2).unsqueeze(2)) # (B, Hs, 1, C, m_L)
        P_k = (
            lam_pow1.unsqueeze(-1) * S_tk.unsqueeze(3)
            + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs, 1, C, m_L * dk)).view(B, Hs, 1, C, m_L, dk)
        ).squeeze(2)                                                   # (B, Hs, L, m_L, dk)
        U_tk_s = U_tk.squeeze(2)                                       # (B, Hs, L, m_L)
        W_eff_s = W_eff.squeeze(2)                                     # (B, Hs, L, dk)
        R_prop_s = (ba_col.unsqueeze(-1) * A_t_end).squeeze(2)         # (B, Hs, L, dk_a, dk_j)

        if is_cplx and rot is not None:
            wA_plus = w_A * rot.unsqueeze(3)                           # (B, Hs, L, m_A, dk)
            wA_minus = w_A * rot.conj().unsqueeze(3)                   # (B, Hs, L, m_A, dk)
        else:
            wA_plus = w_A
            wA_minus = w_A

        # C_plus[b, h, t, r, m] = sum_a wA_plus[r, a] * P_k[m, a]  -> shape (B, Hs, L, m_A, m_L)
        C_plus = t.matmul(wA_plus, P_k.transpose(-1, -2))
        # C_minus[b, h, t, r, j] = sum_a wA_minus[r, a] * R_prop_s[a, j] -> shape (B, Hs, L, m_A, dk)
        C_minus = t.matmul(wA_minus, R_prop_s)
        # Omega_dual[b, h, t, r, m, j] = - C_plus[r, m] * W_eff_s[j] + C_minus[r, j] * U_tk_s[m] -> (B, Hs, L, m_A, m_L, dk)
        Omega_dual = (-C_plus.unsqueeze(-1) * W_eff_s.unsqueeze(3).unsqueeze(4)) + (
            C_minus.unsqueeze(4) * U_tk_s.unsqueeze(3).unsqueeze(-1)
        )

        # 2c) Single BF16 Tensor-Core `bmm` for window injection + Zero-Transpose `bmm` for `A_suf` advance:
        xn_bf = xn_f.to(t.bfloat16).transpose(1, 2).contiguous()       # (B, d, L)
        M_rows = m_A * self.d * m_L
        if is_cplx:
            Omd_re_bf = Omega_dual.real.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            Omd_im_bf = Omega_dual.imag.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEk_re = t.bmm(xn_bf, Omd_re_bf).view(B, self.d, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            dEk_im = t.bmm(xn_bf, Omd_im_bf).view(B, self.d, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)

            Ar_bf = A_suf.real.reshape(BH, dk, dk).to(t.bfloat16)
            Ai_bf = A_suf.imag.reshape(BH, dk, dk).to(t.bfloat16)
            Ere_v = Ek_re.view(BH, M_rows, dk)
            Eim_v = Ek_im.view(BH, M_rows, dk)
            hom_re = (t.bmm(Ere_v, Ar_bf) - t.bmm(Eim_v, Ai_bf)).view(B, Hs, m_A, self.d, m_L, dk)
            hom_im = (t.bmm(Ere_v, Ai_bf) + t.bmm(Eim_v, Ar_bf)).view(B, Hs, m_A, self.d, m_L, dk)
            Ek_re.copy_(hom_re + dEk_re)
            Ek_im.copy_(hom_im + dEk_im)
        else:
            Omd_bf = Omega_dual.permute(0, 2, 1, 3, 4, 5).reshape(B, L, Hs * m_A * m_L * dk).to(t.bfloat16)
            dEk_re = t.bmm(xn_bf, Omd_bf).view(B, self.d, Hs, m_A, m_L, dk).permute(0, 2, 3, 1, 4, 5)
            Ar_bf = A_suf.reshape(BH, dk, dk).to(t.bfloat16)
            hom_re = t.bmm(Ek_re.view(BH, M_rows, dk), Ar_bf).view(B, Hs, m_A, self.d, m_L, dk)
            Ek_re.copy_(hom_re + dEk_re)

        return dKa, dVa, dQa, dBeta_raw, cross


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
    print(f"[NVML READY] GPU = {t.cuda.get_device_name(0)} | Idle Power = {idle_w:.2f} W", flush=True)

    sp93 = R25.CANDIDATE_SPECS["S9_92.7M_8L_d1024"]
    x_static = t.randint(0, 256, (1, 64), device=device)
    y_static = t.randint(0, 256, (1, 64), device=device)
    nll_buf = t.zeros((), device=device, dtype=t.float32)

    results = {
        "gpu_name": t.cuda.get_device_name(0),
        "num_parameters": 92984448,
        "spec": "8L, d=1024, H=16 (8 real + 8 complex), dk=64, B=1, W=64",
        "idle_watts": round(idle_w, 2),
        "modes_93m_b1_w64": {},
    }

    # 1..4. Head-to-head CUDAGraph modes on SongRyeon 93.0M (`0%` Autograd):
    sr_arms = [
        ("r27_event_gate_mk", "1_R27_EventGate_Sk4_Mk_CUDAGraph"),
        ("r27_event_sketched", "2_R27_EventGate_Sk4_Top2_Ek_mL2_UnsketchedA_CUDAGraph"),
        ("r28_all8_dualsketch_2x4", "3a_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL2_mA4_CUDAGraph"),
        ("r28_all8_dualsketch_4x4", "3b_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL4_mA4_CUDAGraph"),
    ]
    for rmode, key_name in sr_arms:
        t.set_grad_enabled(False)
        gc.collect()
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

        m_e = SongRyeonR28All8LayerDualSketchOrganism(sp93, device, seed=11, rtrl_mode=rmode)
        assert m_e.num_parameters == 92984448, f"Expected 92,984,448 params, got {m_e.num_parameters}"
        st_e = m_e.init_stream_state(1, with_rtrl=True)
        base_live_bytes = t.cuda.memory_allocated(device)

        # Calculate exact persistent Ek/Mk key-trace byte footprint across all 8 layers:
        key_trace_bytes = 0
        for l_i in range(m_e.D):
            for d_side in (st_e["rtrl_re"][l_i], st_e["rtrl_cp"][l_i]):
                for k_name in ("Mk", "Ek", "Ek_dual_re", "Ek_dual_im"):
                    if k_name in d_side and d_side[k_name] is not None:
                        key_trace_bytes += d_side[k_name].numel() * d_side[k_name].element_size()
        d_side = None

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
        res = A26.benchmark_steady_state(lambda: g_cuda.replay(), 15, 2.8, 64, meter, idle_w, device)
        res["peak_vram_mib"] = alloc_mib
        res["cudagraph_reserved_pool_mib"] = pool_reserved_mib
        res["persistent_live_mib"] = round(base_live_bytes / (1024**2), 2)
        res["key_rtrl_trace_mib"] = round(key_trace_bytes / (1024**2), 2)
        res["active_key_rtrl_layers"] = (
            8 if rmode.startswith("r28_all8") else (2 if rmode == "r27_event_sketched" else 0)
        )
        t.cuda.synchronize(device)
        del g_cuda
        results["modes_93m_b1_w64"][key_name] = res
        print(f"[{key_name}]:", res, flush=True)
        del m_e, st_e, res
        gc.collect()
        t.cuda.synchronize(device)
        t.cuda.empty_cache()

    # 5. Unconfounded TBPTT-64 (`BF16-SR + Lion CUDAGraph`):
    gc.collect()
    t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats(device)
    m_tb = B27.UnconfoundedBF16SRLionTBPTT(sp93, device, seed=11)
    st_tb = m_tb.init_stream_state(1)
    base_live_bytes = t.cuda.memory_allocated(device)
    for _ in range(3):
        m_tb.step_tbptt64(x_static, y_static, st_tb, nll_buf)
    t.cuda.synchronize(device)
    t.cuda.reset_peak_memory_stats(device)
    g_cuda = t.cuda.CUDAGraph()
    with t.cuda.graph(g_cuda):
        m_tb.step_tbptt64(x_static, y_static, st_tb, nll_buf)
    g_cuda.replay()
    t.cuda.synchronize(device)
    pool_reserved_mib = round(t.cuda.memory_reserved(device) / (1024**2), 2)
    alloc_mib = round(max(base_live_bytes, t.cuda.max_memory_allocated(device)) / (1024**2), 2)
    res_tb = A26.benchmark_steady_state(lambda: g_cuda.replay(), 15, 2.8, 64, meter, idle_w, device)
    res_tb["peak_vram_mib"] = alloc_mib
    res_tb["cudagraph_reserved_pool_mib"] = pool_reserved_mib
    res_tb["persistent_live_mib"] = round(base_live_bytes / (1024**2), 2)
    del g_cuda
    results["modes_93m_b1_w64"]["4_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph"] = res_tb
    print("[4_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph]:", res_tb, flush=True)
    del m_tb, st_tb
    gc.collect()
    t.cuda.empty_cache()

    # 6. Real `enwik8` 400-step (`25,600` bytes) Online Prequential Learning BPB Verification:
    here_dir = Path(__file__).resolve().parent
    enwik_candidates = [
        here_dir / "enwik8.txt",
        here_dir.parent / "r27_camp6" / "enwik8.txt",
        here_dir.parent / "r22_scaling_law" / "enwik8.txt",
        Path(__file__).resolve().parent.parent / "data_arxiv" / "enwik8.txt",
    ]
    enwik_path = next((p for p in enwik_candidates if p.exists()), enwik_candidates[0])
    raw = np.fromfile(str(enwik_path), dtype=np.uint8, count=30000)
    enwik_results = {}
    for rmode in ("r27_event_gate_mk", "r27_event_sketched", "r28_all8_dualsketch_2x4", "r28_all8_dualsketch_4x4"):
        t.set_grad_enabled(False)
        gc.collect()
        t.cuda.empty_cache()
        # Warmup pass for CUDA allocator before fresh model reset (matching R27-B protocol):
        m_warm = SongRyeonR28All8LayerDualSketchOrganism(sp93, device, seed=11, rtrl_mode=rmode)
        st_warm = m_warm.init_stream_state(1, with_rtrl=True)
        m_warm.train_step_nograd(x_static, y_static, st_warm, nll_buf, 1.0)
        del m_warm, st_warm
        gc.collect()
        t.cuda.empty_cache()

        m_v = SongRyeonR28All8LayerDualSketchOrganism(sp93, device, seed=11, rtrl_mode=rmode)
        st_v = m_v.init_stream_state(1, with_rtrl=True)
        g_v = t.cuda.CUDAGraph()
        x_static.copy_(t.from_numpy(raw[:64].astype(np.int64)).unsqueeze(0).to(device))
        y_static.copy_(t.from_numpy(raw[1:65].astype(np.int64)).unsqueeze(0).to(device))
        with t.cuda.graph(g_v):
            m_v.train_step_nograd(x_static, y_static, st_v, nll_buf, 1.0)

        # Fresh re-init of weights/states into the captured buffers so step 0 starts cleanly from seed=11 init:
        m_ref = SongRyeonR28All8LayerDualSketchOrganism(sp93, device, seed=11, rtrl_mode=rmode)
        for k_p, v_p in m_ref.params.items():
            m_v.params[k_p].copy_(v_p)
            m_v.m_lion[k_p].zero_()
        del m_ref
        for l_i in range(m_v.D):
            st_v["re"][l_i].zero_()
            st_v["cp"][l_i].zero_()
            st_v["conv"][l_i].zero_()
            for d_side in (st_v["rtrl_re"][l_i], st_v["rtrl_cp"][l_i]):
                for k_t, v_t in d_side.items():
                    if k_t == "rho_bar":
                        v_t.fill_(1.0 + 0.0j)
                    elif not k_t.startswith("U"):
                        v_t.zero_()
        d_side = None
        v_t = None

        bpbs = []
        t0 = time.perf_counter()
        for s_i in range(400):
            off = s_i * 64
            x_static.copy_(t.from_numpy(raw[off : off + 64].astype(np.int64)).unsqueeze(0).to(device))
            y_static.copy_(t.from_numpy(raw[off + 1 : off + 65].astype(np.int64)).unsqueeze(0).to(device))
            g_v.replay()
            bpbs.append(float(nll_buf.item()) / math.log(2.0))
        t.cuda.synchronize(device)
        wall_s = round(time.perf_counter() - t0, 3)

        f100 = round(float(np.mean(bpbs[:100])), 4)
        l100 = round(float(np.mean(bpbs[-100:])), 4)
        enwik_results[rmode] = {
            "step0_bpb": round(float(bpbs[0]), 4),
            "first_100_bpb": f100,
            "last_100_bpb": l100,
            "bpb_improvement": round(f100 - l100, 4),
            "step0_to_last100_bpb_gain": round(float(bpbs[0]) - l100, 4),
            "wall_sec_400steps": wall_s,
        }
        print(f"[ENWIK8 400-STEP CUDAGRAPH | {rmode}]", enwik_results[rmode], flush=True)
        del m_v, st_v, g_v
        gc.collect()
        t.cuda.empty_cache()

    results["enwik8_b1_cudagraph_400step_learning"] = enwik_results

    # Derived speedup & VRAM compression ratios vs R27 Top2-Ek:
    r_top2 = results["modes_93m_b1_w64"]["2_R27_EventGate_Sk4_Top2_Ek_mL2_UnsketchedA_CUDAGraph"]
    r_2x4 = results["modes_93m_b1_w64"]["3a_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL2_mA4_CUDAGraph"]
    r_4x4 = results["modes_93m_b1_w64"]["3b_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL4_mA4_CUDAGraph"]
    results["summary_vs_r27_top2_ek"] = {
        "r28_all8_2x4_vram_reduction_x": round(r_top2["peak_vram_mib"] / r_2x4["peak_vram_mib"], 3),
        "r28_all8_2x4_pool_reduction_x": round(r_top2["cudagraph_reserved_pool_mib"] / r_2x4["cudagraph_reserved_pool_mib"], 3),
        "r28_all8_2x4_speedup_x": round(r_2x4["tok_per_sec"] / r_top2["tok_per_sec"], 3),
        "r28_all8_4x4_vram_reduction_x": round(r_top2["peak_vram_mib"] / r_4x4["peak_vram_mib"], 3),
        "r28_all8_4x4_pool_reduction_x": round(r_top2["cudagraph_reserved_pool_mib"] / r_4x4["cudagraph_reserved_pool_mib"], 3),
        "r28_all8_4x4_speedup_x": round(r_4x4["tok_per_sec"] / r_top2["tok_per_sec"], 3),
    }

    out_file = here_dir / "r28b_93m_b1_all8layer_dualsketch_cudagraph.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"=== [R28-B 93M ALL-8-LAYER DUAL-SKETCHED KEY RTRL COMPLETE] Saved to {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
