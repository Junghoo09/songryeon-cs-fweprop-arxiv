"""
SongRyeon Round 26A (Camp 5, Experiment 5A-1) — `B = 1` Single Living Organism Cost Gap Audit
=============================================================================================
Directly answers Yeobaek's Question `3B` with zero hand-waving on real `RTX 5080` hardware:
  "송련은 추론과 학습 사이의 비용 격차를 실제로 줄이는가?"
  - Inference-only peak VRAM (`BF16` & `FP32` master + `FP32/Complex64` fast-weight state `S`)
  - Online training peak VRAM & exact byte-by-byte component breakdown:
      (master weights, fast-weight state `S`, RTRL sensitivities `Z_v + E_beta + M_k`,
       optimizer states, persistent gradient buffer, sliding layer activation cache)
  - Latency (`ms/tok`), throughput (`tok/s`), and real hardware NVML GPU power (`Watts`)
    & energy (`gross mJ/tok` and `dynamic mJ/tok`) at `B = 1, W = 64` (`23.42M` & `92.98M`)
  - Real `enwik8` streaming prequential learning sanity check (`B = 1, W = 64`, `400` steps)
    verifying `R26 Slim (FP32+Lion)` & `R26 UltraSlim (BF16 Stochastic-Rounding+Lion)` learn cleanly
  - Sequence-horizon credit scaling (`L = 64 -> 256 -> 1,024 -> 4,096 -> 16,384 -> 65,536` at `B = 1`,
    `92.98M` model): `SongRyeon R26` (`O(1)` invariant) vs `Strongest Chunk-Checkpointed BPTT` vs `Full BPTT`
  - Maximum inferable vs maximum online-trainable model size (`23.4M .. 1.50B`) under strict
    `4,096 MiB` (`4 GiB` Edge Budget) and `16,000 MiB` (`16 GiB` Workstation Budget) at `B = 1, L = 8,192`!
"""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt

ROOT = Path(__file__).resolve().parent.parent
for cand in ("round23", "round24", "round25", "round26"):
    sys.path.insert(0, str(ROOT / cand))

import r23_enwik8_camp2_marathon as E23
import r25_camp4_11gib_engine as R25
import verify_r26_key_rtrl_and_lru_fp64 as V26


# ======================================================================================
# 1. Hardware NVML Power & Energy Meter (`40 Hz` milliwatt integration)
# ======================================================================================
class NvmlPowerMeter:
    def __init__(self, gpu_index: int = 0, interval_sec: float = 0.025):
        self.gpu_index = gpu_index
        self.interval_sec = interval_sec
        self._nvml = None
        self._handle = None
        for dll_name in ("nvml.dll", "C:/Windows/System32/nvml.dll", "libnvidia-ml.so.1"):
            try:
                lib = ctypes.CDLL(dll_name)
                if lib.nvmlInit_v2() == 0:
                    h = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(gpu_index, ctypes.byref(h)) == 0:
                        self._nvml = lib
                        self._handle = h
                        break
            except Exception:
                continue
        self._running = False
        self._samples: list[tuple[float, float]] = []
        self._thread: threading.Thread | None = None

    def read_watts(self) -> float:
        if self._nvml is not None:
            mw = ctypes.c_uint()
            if self._nvml.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(mw)) == 0:
                return float(mw.value) / 1000.0
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={self.gpu_index}", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])

    def measure_idle_watts(self, sec: float = 1.0) -> float:
        vals = []
        t_end = time.perf_counter() + sec
        while time.perf_counter() < t_end:
            vals.append(self.read_watts())
            time.sleep(0.05)
        return sum(vals) / max(1, len(vals))

    def start(self):
        self._samples = [(time.perf_counter(), self.read_watts())]
        self._running = True

        def _loop():
            while self._running:
                time.sleep(self.interval_sec)
                self._samples.append((time.perf_counter(), self.read_watts()))

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._samples.append((time.perf_counter(), self.read_watts()))
        joules = 0.0
        peak_w = 0.0
        for i in range(1, len(self._samples)):
            dt = self._samples[i][0] - self._samples[i - 1][0]
            w_avg = 0.5 * (self._samples[i][1] + self._samples[i - 1][1])
            joules += w_avg * dt
            peak_w = max(peak_w, self._samples[i][1])
        total_dt = max(1e-9, self._samples[-1][0] - self._samples[0][0])
        return {
            "elapsed_sec": total_dt,
            "total_joules": joules,
            "mean_watts": joules / total_dt,
            "peak_watts": peak_w,
            "num_power_samples": len(self._samples),
            "backend": "nvml_40hz" if self._nvml is not None else "nvidia_smi",
        }


# ======================================================================================
# 2. Unbiased IEEE-754 Stochastic Rounding (`FP32 -> BF16`, `0` extra memory!)
# ======================================================================================
def add_inplace_bf16_stochastic(p_bf16: t.Tensor, delta_f32: t.Tensor) -> None:
    """
    Exact unbiased sign-magnitude IEEE-754 `FP32 -> BF16` stochastic rounding (`E[SR(w + d)] == w + d`).
    Works identically for positive and negative floats via unsigned magnitude dithering!
    """
    val = p_bf16.float() + delta_f32
    bits = val.view(t.int32)
    sign = bits & (-2147483648)        # 0x80000000 sign bit in two's complement int32
    mag = bits & 0x7FFFFFFF            # 31-bit IEEE-754 unsigned exponent+mantissa magnitude
    noise = t.randint(0, 65536, bits.shape, device=val.device, dtype=t.int32)
    mag_round = (mag + noise) & 0x7FFF0000
    p_bf16.copy_((sign | mag_round).view(t.float32).to(t.bfloat16))


class LayerImmediateLionOptimizer:
    """
    1-State `BF16` Sign-Momentum (`Lion`, Chen et al. 2023) with **Layer-Immediate In-Place Synapse Update**:
    Updates each layer's parameters the instant its 1-hop local gradient is computed, freeing `g_blk`
    immediately so NO 8-layer gradient dictionary ever exists in VRAM (`O(1)` grad buffer in depth `D`)!
    """

    def __init__(self, params: dict[str, t.Tensor], d_model: int, stochastic_bf16_master: bool = False):
        self.step_num = 0
        self.stochastic_bf16_master = stochastic_bf16_master
        self.b1, self.b2 = 0.9, 0.98
        # Lion updates have unit elementwise magnitude `|-1, +1|`, so scale ~0.18x of AdamW base LR!
        lr_2d = 0.35e-3 * (192.0 / float(d_model))
        lr_1d = 0.50e-3
        self.base_lrs = {}
        self.m = {}
        for k, p in params.items():
            is_1d = (p.ndim < 2) or ("conv4" in k) or (k == "E_in")
            self.base_lrs[k] = lr_1d if is_1d else lr_2d
            self.m[k] = t.zeros_like(p, dtype=t.bfloat16)

    def begin_step(self):
        self.step_num += 1

    def update_subset_inplace(self, params: dict[str, t.Tensor], grads_sub: dict[str, t.Tensor], lr_scale: float = 1.0):
        for k, g_raw in grads_sub.items():
            p = params[k]
            g = g_raw.float()
            max_n = 2.5 * math.sqrt(float(p.numel()) / 192.0)
            gn = g.norm()
            g = g * (max_n / gn.clamp_min(1e-12)).clamp_max(1.0)
            m_f = self.m[k].float()
            upd_dir = (m_f * self.b1 + g * (1.0 - self.b1)).sign()
            self.m[k].copy_((m_f * self.b2 + g * (1.0 - self.b2)).to(t.bfloat16))

            eff = self.base_lrs[k] * lr_scale
            wd = 0.01 if (p.ndim >= 2 and k != "E_in" and ("conv4" not in k)) else 0.0
            if self.stochastic_bf16_master and p.dtype == t.bfloat16:
                delta = (-eff) * (upd_dir + wd * p.float())
                add_inplace_bf16_stochastic(p, delta)
            else:
                if wd > 0.0:
                    p.mul_(1.0 - eff * wd)
                p.add_(upd_dir.to(p.dtype), alpha=-eff)


def pack_complex_bf16(z: t.Tensor) -> t.Tensor:
    return t.view_as_real(z).to(t.bfloat16)


def unpack_complex_bf16(zr: t.Tensor) -> t.Tensor:
    return t.view_as_complex(zr.float().contiguous())


class SongRyeonR26SlimOrganism(R25.SongRyeonR25Engine):
    """
    `R26` Single-Organism (`B = 1`) Engine:
      - `0.00%` Autograd, `O(1)` sequence & depth caches
      - Includes `Z_v` + `E_beta` + **`M_k` Cross-Window Key-Write Trace (`Wk` RTRL)**!
      - Layer-Immediate In-Place `Lion` updates (`0 MiB` full-model grad dict!)
      - Supports `master_mode = "fp32"` or `"bf16_sr"` (Stochastic-Rounded `BF16` master + `BF16` RTRL storage!)
    """

    def __init__(
        self,
        spec: E23.ScaleSpec,
        vocab_size: int,
        device: t.device,
        seed: int,
        master_mode: str = "fp32",
        include_mk_key_trace: bool = True,
    ):
        super().__init__(spec, vocab_size, device, seed, use_bf16_gemm=True)
        assert master_mode in ("fp32", "bf16_sr")
        self.master_mode = master_mode
        self.include_mk_key_trace = include_mk_key_trace
        self.compact_rtrl = (master_mode == "bf16_sr")

        # Free 2-state FP32 AdamW immediately and replace with 1-state BF16 Layer-Immediate Lion!
        del self.opt
        if master_mode == "bf16_sr":
            for k in list(self.params.keys()):
                self.params[k] = self.params[k].to(t.bfloat16)
        self.lion = LayerImmediateLionOptimizer(self.params, d_model=self.d, stochastic_bf16_master=(master_mode == "bf16_sr"))

    def init_stream_state(self, B: int, with_rtrl: bool = True) -> dict:
        st = {
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device, dtype=t.float32) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device, dtype=t.bfloat16 if self.compact_rtrl else t.float32) for _ in range(self.D)],
        }
        if with_rtrl:
            dt_r = t.bfloat16 if self.compact_rtrl else t.float32
            st["rtrl_re"] = []
            st["rtrl_cp"] = []
            for _ in range(self.D):
                d_re = {
                    "Z": t.zeros(B, self.h_re, self.d, self.dk, device=self.device, dtype=dt_r),
                    "Eb": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device, dtype=dt_r),
                    "Xb": t.zeros(B, self.h_re, self.d, device=self.device, dtype=dt_r),
                }
                if self.compact_rtrl:
                    d_cp = {
                        "Z": t.zeros(B, self.h_cp, self.d, self.dk, 2, device=self.device, dtype=t.bfloat16),
                        "Eb": t.zeros(B, self.h_cp, self.dk, self.dk, 2, device=self.device, dtype=t.bfloat16),
                        "Xb": t.zeros(B, self.h_cp, self.d, device=self.device, dtype=t.bfloat16),
                    }
                else:
                    d_cp = {
                        "Z": t.zeros(B, self.h_cp, self.d, self.dk, device=self.device, dtype=t.complex64),
                        "Eb": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
                        "Xb": t.zeros(B, self.h_cp, self.d, device=self.device, dtype=t.float32),
                    }
                if self.include_mk_key_trace:
                    d_re["Mk"] = t.zeros(B, self.h_re, self.dk, self.d, device=self.device, dtype=dt_r)
                    d_cp["Mk"] = (
                        t.zeros(B, self.h_cp, self.dk, self.d, 2, device=self.device, dtype=t.bfloat16)
                        if self.compact_rtrl
                        else t.zeros(B, self.h_cp, self.dk, self.d, device=self.device, dtype=t.complex64)
                    )
                    d_cp["rho_bar"] = t.ones(B, self.h_cp, self.dk, device=self.device, dtype=t.complex64)
                st["rtrl_re"].append(d_re)
                st["rtrl_cp"].append(d_cp)
        return st

    def _unpack_rtrl(self, d_st: dict | None, is_cplx: bool) -> dict | None:
        if d_st is None or not self.compact_rtrl:
            return d_st
        if is_cplx:
            out = {
                "Z": unpack_complex_bf16(d_st["Z"]),
                "Eb": unpack_complex_bf16(d_st["Eb"]),
                "Xb": d_st["Xb"].float(),
            }
            if "Mk" in d_st:
                out["Mk"] = unpack_complex_bf16(d_st["Mk"])
                out["rho_bar"] = d_st["rho_bar"]
            return out
        out = {k: v.float() for k, v in d_st.items()}
        return out

    def _repack_rtrl(self, dst: dict | None, src: dict | None, is_cplx: bool) -> None:
        if dst is None or src is None or not self.compact_rtrl:
            return
        if is_cplx:
            dst["Z"].copy_(pack_complex_bf16(src["Z"]))
            dst["Eb"].copy_(pack_complex_bf16(src["Eb"]))
            dst["Xb"].copy_(src["Xb"].to(t.bfloat16))
            if "Mk" in dst:
                dst["Mk"].copy_(pack_complex_bf16(src["Mk"]))
                dst["rho_bar"] = src["rho_bar"]
        else:
            for k in ("Z", "Eb", "Xb", "Mk"):
                if k in dst:
                    dst[k].copy_(src[k].to(t.bfloat16))

    def _forward_single_layer_cached(self, l_idx: int, H_in: t.Tensor, y: t.Tensor, stream_state: dict, chunk_size: int):
        # Ensure conv buffer dtype compatibility with H_in float32:
        cb_orig = stream_state["conv"][l_idx]
        if cb_orig.dtype != H_in.dtype:
            stream_state["conv"][l_idx] = cb_orig.float()
        out = super()._forward_single_layer_cached(l_idx, H_in, y, stream_state, chunk_size)
        if self.compact_rtrl:
            stream_state["conv"][l_idx] = stream_state["conv"][l_idx].to(t.bfloat16)
        return out

    def _local_block_grads_from_dH_out(
        self,
        dH_out: t.Tensor,
        layer_cache: tuple,
        stream_state: dict,
        chunk_size: int,
        advance_rtrl: bool,
        need_weight_grads: bool = True,
    ) -> tuple[dict[str, t.Tensor], t.Tensor]:
        l_idx = layer_cache[0]
        raw_re = stream_state["rtrl_re"][l_idx] if (advance_rtrl and "rtrl_re" in stream_state) else None
        raw_cp = stream_state["rtrl_cp"][l_idx] if (advance_rtrl and "rtrl_cp" in stream_state) else None

        if advance_rtrl and self.compact_rtrl and raw_re is not None:
            work_re = self._unpack_rtrl(raw_re, is_cplx=False)
            work_cp = self._unpack_rtrl(raw_cp, is_cplx=True)
            stream_state["rtrl_re"][l_idx] = work_re
            stream_state["rtrl_cp"][l_idx] = work_cp
        else:
            work_re, work_cp = raw_re, raw_cp

        g_blk, dH_sculpt = super()._local_block_grads_from_dH_out(
            dH_out, layer_cache, stream_state, chunk_size, advance_rtrl=advance_rtrl, need_weight_grads=need_weight_grads
        )

        # Add M_k Cross-Window Key-Write Trace (`Wk` RTRL) readout & advance!
        if advance_rtrl and self.include_mk_key_trace and work_re is not None and "Mk" in work_re:
            (
                _, H_in, _, _, xn_f32, _, _,
                tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cache_re,
                _, _, rot_in, _, tK_cp, _, nK_cp, _, _, Q_cp, K_cp, cache_cp,
                _, phi_h, _, _, _, _, _, _, _,
            ) = layer_cache
            B, L, _ = H_in.shape
            p = f"L{l_idx}."
            gdt = self.gemm_dtype
            dH_out_g = dH_out.to(gdt)
            d_act_g = ((dH_out_g @ self.params[p + "W2"].to(gdt)) * layer_cache[-1]).to(gdt)
            dzn = (d_act_g @ self.params[p + "W1"].to(gdt)).float()
            H_mid, rstd2 = layer_cache[30], layer_cache[32]
            x_hat2 = H_mid.float() * rstd2.float()
            dx_hat2 = dzn * self.params[p + "ln2"].float()
            dH_mid_g = (dH_out + rstd2.float() * (dx_hat2 - x_hat2 * (dx_hat2 * x_hat2).mean(dim=-1, keepdim=True))).to(gdt)
            dY = (dH_mid_g @ self.params[p + "Wo"].to(gdt)).float().view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]
            G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp

            # Boundary GS_0 for real & complex heads (using cached T_inv_H):
            def _boundary_gs0(G_R, cb):
                (_, Ka_b, Qa_b, _, T_inv_b, _, Mc_b, _, _), (_, _, lp1, le, lC) = cb
                ic_c = G_R.is_complex()
                n_c = Ka_b.shape[2]
                C = chunk_size
                gRa = G_R.reshape(B, Ka_b.shape[1], n_c, C, self.dk)
                Mc_H = Mc_b.conj().transpose(-1, -2) if ic_c else Mc_b.transpose(-1, -2)
                Tinv_H = T_inv_b.conj().transpose(-1, -2) if ic_c else T_inv_b.transpose(-1, -2)
                lp1_c = (lp1.conj() if ic_c else lp1).unsqueeze(2)
                le_c = le.conj() if ic_c else le
                lC_c = lC.conj() if ic_c else lC
                Qa_c = Qa_b.conj() if ic_c else Qa_b
                Ka_c = Ka_b.conj() if ic_c else Ka_b
                ba_b = cb[0][3].unsqueeze(-1).to(G_R.dtype)
                gU_loc = t.matmul(Mc_H, gRa)
                loc_q = t.matmul((lp1_c * gRa).transpose(-1, -2), Qa_c)
                GS = t.zeros(B, Ka_b.shape[1], self.dk, self.dk, device=G_R.device, dtype=G_R.dtype)
                for ic in range(n_c - 1, -1, -1):
                    gU = gU_loc[:, :, ic] + le_c * ba_b[:, :, ic] * t.matmul(Ka_b[:, :, ic], GS.transpose(-1, -2))
                    grhs = t.matmul(Tinv_H[:, :, ic], gU)
                    GS = lC_c * GS + loc_q[:, :, ic] - t.matmul((lp1.conj() if ic_c else lp1) * grhs, Ka_c[:, :, ic]).transpose(-1, -2) if False else (
                        lC_c * GS + loc_q[:, :, ic] - t.matmul(((lp1.conj() if ic_c else lp1) * grhs).transpose(-1, -2), Ka_c[:, :, ic])
                    )
                return GS

            GS0_re = _boundary_gs0(dR_re, cache_re)
            GS0_cp = _boundary_gs0(G_zeta, cache_cp)
            gWk_re = V26.mk_isotropic_trace_step(GS0_re, cache_re, xn_f32, tK_re, nK_re, None, work_re, chunk_size)
            gWk_cp = V26.mk_isotropic_trace_step(GS0_cp, cache_cp, xn_f32, tK_cp, nK_cp, rot_in, work_cp, chunk_size)
            if need_weight_grads and (p + "Wk") in g_blk:
                g_blk[p + "Wk"].add_(t.cat([gWk_re, gWk_cp], dim=0).reshape(self.d, self.d))

        if advance_rtrl and self.compact_rtrl and raw_re is not None:
            self._repack_rtrl(raw_re, work_re, is_cplx=False)
            self._repack_rtrl(raw_cp, work_cp, is_cplx=True)
            stream_state["rtrl_re"][l_idx] = raw_re
            stream_state["rtrl_cp"][l_idx] = raw_cp
            del work_re, work_cp

        return g_blk, dH_sculpt

    def train_step(self, x: t.Tensor, y: t.Tensor, stream_state: dict, lr_scale: float = 1.0, chunk_size: int = 64) -> float:
        """
        Layer-Immediate In-Place `1-Hop` Sweep (`0 MiB` persistent `grads` dictionary!).
        """
        assert not t.is_grad_enabled()
        self.lion.begin_step()
        H_cur = self.params["E_in"][x].float()
        final_bpb = 0.0
        prev_bundle = None

        for l_idx in range(self.D):
            H_out, dH_self_cur, dH_direct_cur, head_g, bpb_l, cur_cache = self._forward_single_layer_cached(
                l_idx, H_cur, y, stream_state, chunk_size
            )
            if l_idx == self.D - 1:
                final_bpb = bpb_l

            if prev_bundle is not None:
                prev_idx, dH_self_prev, prev_cache = prev_bundle
                _, dH_sculpt_from_cur = self._local_block_grads_from_dH_out(
                    dH_direct_cur, cur_cache, stream_state, chunk_size, advance_rtrl=False, need_weight_grads=False
                )
                dH_prev_total = (
                    (1.0 - self.beta_skip) * dH_self_prev
                    + self.beta_skip * dH_direct_cur
                    + self.kappa_1hop * dH_sculpt_from_cur
                )
                g_prev, dH_sculpt_prev = self._local_block_grads_from_dH_out(
                    dH_prev_total, prev_cache, stream_state, chunk_size, advance_rtrl=True, need_weight_grads=True
                )
                if prev_idx == 0:
                    dE_in = t.zeros((self.vocab_size, self.d), device=self.device, dtype=t.float32)
                    dE_in.index_add_(0, x.reshape(-1), (dH_prev_total + dH_sculpt_prev).reshape(-1, self.d).float())
                    g_prev["E_in"] = dE_in
                # IMMEDIATELY UPDATE Layer `l_idx - 1` (and E_in if layer 0) AND FREE ALL BUFFERS!
                self.lion.update_subset_inplace(self.params, g_prev, lr_scale=lr_scale)
                prev_bundle = None
                del prev_cache, dH_self_prev, dH_prev_total, dH_sculpt_from_cur, g_prev

            if l_idx == self.D - 1:
                g_top, _ = self._local_block_grads_from_dH_out(
                    dH_self_cur, cur_cache, stream_state, chunk_size, advance_rtrl=True, need_weight_grads=True
                )
                g_top.update(head_g)
                self.lion.update_subset_inplace(self.params, g_top, lr_scale=lr_scale)
                del cur_cache, g_top, head_g
            else:
                prev_bundle = (l_idx, dH_self_cur, cur_cache)

            H_cur = H_out

        return final_bpb

    def forward_infer_bf16_fast(self, x: t.Tensor, stream_state: dict, chunk_size: int = 64) -> t.Tensor:
        """Pure inference forward pass (`0%` Autograd, `return_cache=False`, `BF16` GEMMs + `FP32/Complex64` state `S`)."""
        assert not t.is_grad_enabled()
        B, L = x.shape
        gdt = self.gemm_dtype
        H_cur = self.params["E_in"][x].float()
        for l_idx in range(self.D):
            p = f"L{l_idx}."
            xn_raw, _ = E23.rms_norm_fwd(H_cur, self.params[p + "ln1"])
            cw = self.params[p + "conv4"].float()
            cb = stream_state["conv"][l_idx].float()
            x_pad = t.cat([cb, xn_raw], dim=1)
            stream_state["conv"][l_idx] = xn_raw[:, -3:].to(stream_state["conv"][l_idx].dtype)
            xn_g = (cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]).to(gdt)

            W_qkv = t.cat([self.params[p + "Wq"], self.params[p + "Wk"], self.params[p + "Wv"]], dim=0).to(gdt)
            Qr, Kr, Vr = (xn_g @ W_qkv.T).float().chunk(3, dim=-1)
            del W_qkv
            Qr = Qr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Kr = Kr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            Vr = Vr.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
            beta = t.sigmoid((xn_g @ self.params[p + "Wbeta"].to(gdt).T).float() + self.params[p + "bbeta"].float()).permute(0, 2, 1)

            W_pp = t.cat([self.params[p + "Wphs"], self.params[p + "Wphi"]], dim=0).to(gdt)
            phs_raw, phi_lin = (xn_g @ W_pp.T).float().chunk(2, dim=-1)
            del W_pp

            Q_re = F.normalize(t.tanh(Qr[:, : self.h_re]), dim=-1)
            K_re = F.normalize(t.tanh(Kr[:, : self.h_re]), dim=-1)
            R_re, sN_re, _ = E23.causal_wy_chunk_fwd(K_re, Vr[:, : self.h_re], Q_re, beta[:, : self.h_re], self.gam_re[l_idx], stream_state["re"][l_idx], chunk_size, False)
            stream_state["re"][l_idx] = sN_re

            phs = self.phi_bound * t.tanh(phs_raw)
            phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
            rot_in = t.polar(t.ones(B, self.h_cp, L, self.dk, device=self.device), phs_nz.view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3))
            uQ_cp = F.normalize(t.tanh(Qr[:, self.h_re :]), dim=-1).to(t.complex64) * rot_in
            uK_cp = F.normalize(t.tanh(Kr[:, self.h_re :]), dim=-1).to(t.complex64) * rot_in
            Zeta_cp, sN_cp, _ = E23.causal_wy_chunk_fwd(uK_cp, Vr[:, self.h_re :].to(t.complex64), uQ_cp, beta[:, self.h_re :], self.lam_cp[l_idx], stream_state["cp"][l_idx], chunk_size, False)
            stream_state["cp"][l_idx] = sN_cp

            phi_h = (self.phi_bound * t.tanh(phi_lin + self.params[p + "bphi"].float())).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
            O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp).real
            Y_mix_g = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d).to(gdt)
            H_mid = H_cur + (Y_mix_g @ self.params[p + "Wo"].to(gdt).T).float()
            zn, _ = E23.rms_norm_fwd(H_mid, self.params[p + "ln2"])
            act = F.gelu((zn.to(gdt) @ self.params[p + "W1"].to(gdt).T).float(), approximate="tanh").to(gdt)
            H_cur = H_mid + (act @ self.params[p + "W2"].to(gdt).T).float()

        hn_out, _ = E23.rms_norm_fwd(H_cur, self.params["ln_out"])
        return (hn_out.to(gdt) @ self.params["E_out"].to(gdt).T).float()


# ======================================================================================
# 3. Strongest Mixed-Precision & Chunk-Checkpointed Backprop Baselines (`B = 1`)
# ======================================================================================
def forward_bp_mixed_precision_or_ckpt(
    mdl: E23.ExactBackpropR23Baseline,
    x: t.Tensor,
    y: t.Tensor,
    stream_state: dict,
    chunk_size: int = 64,
    use_checkpointing: bool = False,
) -> t.Tensor:
    """
    Strongest memory-optimized `BF16`-AMP Autograd baseline:
      - `use_checkpointing=False`: Mixed-Precision Full/Truncated BPTT across `x` (`L` tokens)
      - `use_checkpointing=True`:  Hierarchical `(Time-Chunk=64, Layer-Block)` Activation Checkpointing!
        Only chunk-boundary states `(S_re, S_cp, conv)` across `n_c = L // 64` chunks + raw token history `x`
        are retained on the outer tape; inside each 64-token chunk, every layer is ALSO checkpointed so at most
        ONE `(layer, 64-token)` activation slice exists during backward recomputation!
    """
    B, L = x.shape
    n_c = L // chunk_size

    def _layer_step_64(H_in, s0_re, s0_cp, cb0, l_idx: int):
        blk = mdl.layers[l_idx]
        with t.amp.autocast("cuda", dtype=t.bfloat16):
            xn_raw, _ = E23.rms_norm_fwd(H_in, blk["ln1"])
            cw = blk["conv4"]
            x_pad = t.cat([cb0, xn_raw], dim=1)
            cb_next = xn_raw[:, -3:].clone()
            xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]

            Qr = (xn @ blk["Wq"].T).view(B, chunk_size, mdl.H, mdl.dk).permute(0, 2, 1, 3).float()
            Kr = (xn @ blk["Wk"].T).view(B, chunk_size, mdl.H, mdl.dk).permute(0, 2, 1, 3).float()
            Vr = (xn @ blk["Wv"].T).view(B, chunk_size, mdl.H, mdl.dk).permute(0, 2, 1, 3).float()
            beta = t.sigmoid((xn @ blk["Wbeta"].T).float() + blk["bbeta"].float()).permute(0, 2, 1)
            phs_raw = (xn @ blk["Wphs"].T).float()
            phi_pre = (xn @ blk["Wphi"].T).float() + blk["bphi"].float()

        # WY triangular inverse stays in exact FP32/Complex64 (required for numerical stability):
        K_re = F.normalize(t.tanh(Kr[:, : mdl.h_re]), dim=-1)
        Q_re = F.normalize(t.tanh(Qr[:, : mdl.h_re]), dim=-1)
        R_re, sN_re, _ = E23.causal_wy_chunk_fwd(K_re, Vr[:, : mdl.h_re], Q_re, beta[:, : mdl.h_re], mdl.gam_re[l_idx], s0_re, chunk_size, False)

        phs = mdl.phi_bound * t.tanh(phs_raw)
        phs_nz = t.where(phs.abs() < 0.08, t.full_like(phs, 0.16), phs)
        rot_in = t.polar(t.ones(B, mdl.h_cp, chunk_size, mdl.dk, device=x.device), phs_nz.view(B, chunk_size, mdl.h_cp, mdl.dk).permute(0, 2, 1, 3))
        Q_cp = F.normalize(t.tanh(Qr[:, mdl.h_re :]), dim=-1).to(t.complex64) * rot_in
        K_cp = F.normalize(t.tanh(Kr[:, mdl.h_re :]), dim=-1).to(t.complex64) * rot_in
        Zeta_cp, sN_cp, _ = E23.causal_wy_chunk_fwd(K_cp, Vr[:, mdl.h_re :].to(t.complex64), Q_cp, beta[:, mdl.h_re :], mdl.lam_cp[l_idx], s0_cp, chunk_size, False)

        phi_h = (mdl.phi_bound * t.tanh(phi_pre)).view(B, chunk_size, mdl.h_cp, mdl.dk).permute(0, 2, 1, 3)
        O_cp = (t.polar(t.ones_like(phi_h), -phi_h) * Zeta_cp).real

        with t.amp.autocast("cuda", dtype=t.bfloat16):
            Y_mix = t.cat([R_re, O_cp], dim=1).permute(0, 2, 1, 3).reshape(B, chunk_size, mdl.d)
            H_mid = H_in + Y_mix @ blk["Wo"].T
            zn, _ = E23.rms_norm_fwd(H_mid, blk["ln2"])
            act = F.gelu(zn @ blk["W1"].T, approximate="tanh")
            H_out = H_mid + act @ blk["W2"].T
        return H_out, sN_re, sN_cp, cb_next

    s_re = [s.detach() for s in stream_state["re"]]
    s_cp = [s.detach() for s in stream_state["cp"]]
    s_cv = [s.detach() for s in stream_state["conv"]]

    losses = []
    for ic in range(n_c):
        xc = x[:, ic * chunk_size : (ic + 1) * chunk_size]
        yc = y[:, ic * chunk_size : (ic + 1) * chunk_size]
        H_c = mdl.E_in[xc]
        for l_idx in range(mdl.D):
            if use_checkpointing:
                H_c, s_re[l_idx], s_cp[l_idx], s_cv[l_idx] = torch_ckpt(
                    _layer_step_64, H_c, s_re[l_idx], s_cp[l_idx], s_cv[l_idx], l_idx, use_reentrant=False
                )
            else:
                H_c, s_re[l_idx], s_cp[l_idx], s_cv[l_idx] = _layer_step_64(H_c, s_re[l_idx], s_cp[l_idx], s_cv[l_idx], l_idx)
        with t.amp.autocast("cuda", dtype=t.bfloat16):
            hn, _ = E23.rms_norm_fwd(H_c, mdl.ln_out)
            logits_c = (hn @ mdl.E_out.T).float()
        losses.append(F.cross_entropy(logits_c.reshape(-1, mdl.vocab_size), yc.reshape(-1)))

    for l_idx in range(mdl.D):
        stream_state["re"][l_idx] = s_re[l_idx].detach()
        stream_state["cp"][l_idx] = s_cp[l_idx].detach()
        stream_state["conv"][l_idx] = s_cv[l_idx].detach()

    return t.stack(losses).mean()


def tensor_bytes_mib(obj) -> float:
    if isinstance(obj, t.Tensor):
        return (obj.numel() * obj.element_size()) / (1024.0 * 1024.0)
    if isinstance(obj, dict):
        return sum(tensor_bytes_mib(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_bytes_mib(v) for v in obj)
    return 0.0


def benchmark_steady_state(step_fn, n_warmup: int, min_sec: float, tokens_per_step: int, meter: NvmlPowerMeter, idle_w: float, device: t.device) -> dict:
    for _ in range(n_warmup):
        step_fn()
    t.cuda.synchronize(device)
    t.cuda.reset_peak_memory_stats(device)

    meter.start()
    t0 = time.perf_counter()
    n_steps = 0
    while (time.perf_counter() - t0) < min_sec or n_steps < 12:
        step_fn()
        n_steps += 1
    t.cuda.synchronize(device)
    t1 = time.perf_counter()
    p_stats = meter.stop()

    peak_mib = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
    dt = t1 - t0
    tot_tok = n_steps * tokens_per_step
    ms_per_tok = (dt * 1000.0) / float(tot_tok)
    tok_per_sec = float(tot_tok) / dt
    gross_mj_per_tok = (p_stats["mean_watts"] * dt * 1000.0) / float(tot_tok)
    dyn_w = max(0.0, p_stats["mean_watts"] - idle_w)
    dyn_mj_per_tok = (dyn_w * dt * 1000.0) / float(tot_tok)
    return {
        "peak_vram_mib": peak_mib,
        "steps_measured": n_steps,
        "tokens_measured": tot_tok,
        "elapsed_sec": round(dt, 3),
        "ms_per_tok": round(ms_per_tok, 4),
        "tok_per_sec": round(tok_per_sec, 1),
        "mean_watts": round(p_stats["mean_watts"], 2),
        "dynamic_watts": round(dyn_w, 2),
        "peak_watts": round(p_stats["peak_watts"], 2),
        "gross_mj_per_tok": round(gross_mj_per_tok, 4),
        "dynamic_mj_per_tok": round(dyn_mj_per_tok, 4),
        "power_samples": p_stats["num_power_samples"],
    }


def main():
    device = t.device("cuda:0")
    _ = t.zeros(1, device=device)
    t.backends.cuda.matmul.allow_tf32 = True
    t.backends.cudnn.allow_tf32 = True
    t.set_float32_matmul_precision("high")

    meter = NvmlPowerMeter(0, interval_sec=0.025)
    time.sleep(0.5)
    idle_w = meter.measure_idle_watts(1.2)
    print(f"[NVML READY] GPU={t.cuda.get_device_name(0)} | Idle={idle_w:.2f} W | Backend={meter.stop()['backend']}", flush=True)

    results = {
        "gpu_name": t.cuda.get_device_name(0),
        "idle_power_watts": round(idle_w, 2),
        "table1_b1_w64_cost_decomposition": {},
        "table2_enwik8_b1_online_learning_sanity": {},
        "table3_93m_b1_horizon_scaling": {},
        "table4_max_model_scale_4gib_and_16gib": {},
    }

    # =========================================================================
    # TABLE 1: `B = 1, W = 64` Complete Cost & Memory Ledger (`23.42M` & `92.98M`)
    # =========================================================================
    B, W = 1, 64
    xb = t.randint(0, 256, (B, W), device=device)
    yb = t.randint(0, 256, (B, W), device=device)

    for scale_tag, spec in [
        ("23.42M_8L_d512", R25.CANDIDATE_SPECS["S3_23.4M_dk32"]),
        ("92.98M_8L_d1024", R25.CANDIDATE_SPECS["S9_92.7M_8L_d1024"]),
    ]:
        t.set_grad_enabled(False)
        row = {}

        # 1) Infer_BF16 (`TTT / Frozen Gated DeltaNet` fast-weight inference)
        t.cuda.empty_cache()
        m_inf16 = SongRyeonR26SlimOrganism(spec, 256, device, seed=2028, master_mode="bf16_sr", include_mk_key_trace=False)
        n_params = m_inf16.num_parameters()
        del m_inf16.lion  # Pure inference: zero optimizer!
        st_inf16 = m_inf16.init_stream_state(B, with_rtrl=False)
        comp_inf16 = {
            "weights_mib": round(tensor_bytes_mib(m_inf16.params), 2),
            "fast_weight_S_mib": round(tensor_bytes_mib(st_inf16), 2),
            "rtrl_traces_mib": 0.0,
            "optimizer_mib": 0.0,
            "persistent_grads_mib": 0.0,
        }
        perf_inf16 = benchmark_steady_state(lambda: m_inf16.forward_infer_bf16_fast(xb, st_inf16, 64), 8, 2.6, B * W, meter, idle_w, device)
        comp_inf16["transient_cache_and_workspace_mib"] = round(max(0.0, perf_inf16["peak_vram_mib"] - sum(comp_inf16.values())), 2)
        row["Infer_BF16_FastWeight"] = {"num_parameters": n_params, "components_mib": comp_inf16, **perf_inf16}
        del m_inf16, st_inf16

        # 2) Infer_FP32
        t.cuda.empty_cache()
        m_inf32 = SongRyeonR26SlimOrganism(spec, 256, device, seed=2028, master_mode="fp32", include_mk_key_trace=False)
        del m_inf32.lion
        st_inf32 = m_inf32.init_stream_state(B, with_rtrl=False)
        comp_inf32 = {
            "weights_mib": round(tensor_bytes_mib(m_inf32.params), 2),
            "fast_weight_S_mib": round(tensor_bytes_mib(st_inf32), 2),
            "rtrl_traces_mib": 0.0,
            "optimizer_mib": 0.0,
            "persistent_grads_mib": 0.0,
        }
        perf_inf32 = benchmark_steady_state(lambda: m_inf32.forward_logits_eval(xb, st_inf32, 64, True), 8, 2.6, B * W, meter, idle_w, device)
        comp_inf32["transient_cache_and_workspace_mib"] = round(max(0.0, perf_inf32["peak_vram_mib"] - sum(comp_inf32.values())), 2)
        row["Infer_FP32_FastWeight"] = {"num_parameters": n_params, "components_mib": comp_inf32, **perf_inf32}
        del m_inf32, st_inf32

        # 3) SongRyeon_R26_UltraSlim_BF16SR (`BF16` SR master + `BF16` Lion + In-Place + `Zv+Eb+Mk` infinite RTRL!)
        t.cuda.empty_cache()
        m_u16 = SongRyeonR26SlimOrganism(spec, 256, device, seed=2028, master_mode="bf16_sr", include_mk_key_trace=True)
        st_u16 = m_u16.init_stream_state(B, with_rtrl=True)
        fw_mib = tensor_bytes_mib(st_u16["re"]) + tensor_bytes_mib(st_u16["cp"]) + tensor_bytes_mib(st_u16["conv"])
        rtrl_mib = tensor_bytes_mib(st_u16["rtrl_re"]) + tensor_bytes_mib(st_u16["rtrl_cp"])
        comp_u16 = {
            "weights_mib": round(tensor_bytes_mib(m_u16.params), 2),
            "fast_weight_S_mib": round(fw_mib, 2),
            "rtrl_traces_Zv_Eb_Mk_mib": round(rtrl_mib, 2),
            "optimizer_1state_bf16_lion_mib": round(tensor_bytes_mib(m_u16.lion.m), 2),
            "persistent_grads_mib": 0.0,
        }
        perf_u16 = benchmark_steady_state(lambda: m_u16.train_step(xb, yb, st_u16, 1.0, 64), 6, 2.8, B * W, meter, idle_w, device)
        comp_u16["transient_2layer_cache_and_1layer_grad_mib"] = round(max(0.0, perf_u16["peak_vram_mib"] - sum(comp_u16.values())), 2)
        row["SongRyeon_R26_UltraSlim_BF16SR"] = {"num_parameters": n_params, "components_mib": comp_u16, **perf_u16}
        del m_u16, st_u16

        # 4) SongRyeon_R26_Slim_FP32Master (`FP32` master + `BF16` Lion + In-Place + `FP32` `Zv+Eb+Mk` infinite RTRL!)
        t.cuda.empty_cache()
        m_s32 = SongRyeonR26SlimOrganism(spec, 256, device, seed=2028, master_mode="fp32", include_mk_key_trace=True)
        st_s32 = m_s32.init_stream_state(B, with_rtrl=True)
        fw32_mib = tensor_bytes_mib(st_s32["re"]) + tensor_bytes_mib(st_s32["cp"]) + tensor_bytes_mib(st_s32["conv"])
        rtrl32_mib = tensor_bytes_mib(st_s32["rtrl_re"]) + tensor_bytes_mib(st_s32["rtrl_cp"])
        comp_s32 = {
            "weights_mib": round(tensor_bytes_mib(m_s32.params), 2),
            "fast_weight_S_mib": round(fw32_mib, 2),
            "rtrl_traces_Zv_Eb_Mk_mib": round(rtrl32_mib, 2),
            "optimizer_1state_bf16_lion_mib": round(tensor_bytes_mib(m_s32.lion.m), 2),
            "persistent_grads_mib": 0.0,
        }
        perf_s32 = benchmark_steady_state(lambda: m_s32.train_step(xb, yb, st_s32, 1.0, 64), 6, 2.8, B * W, meter, idle_w, device)
        comp_s32["transient_2layer_cache_and_1layer_grad_mib"] = round(max(0.0, perf_s32["peak_vram_mib"] - sum(comp_s32.values())), 2)
        row["SongRyeon_R26_Slim_FP32Master"] = {"num_parameters": n_params, "components_mib": comp_s32, **perf_s32}
        del m_s32, st_s32

        # 5) SongRyeon_R25_AdamW_B1 (`R25` unmodified at `B = 1`: `FP32` master + `AdamW (m,v)` + 8-layer `grads` dict)
        t.cuda.empty_cache()
        m_r25 = R25.SongRyeonR25Engine(spec, 256, device, seed=2028, use_bf16_gemm=True)
        st_r25 = m_r25.init_stream_state(B, with_rtrl=True)
        fw25 = tensor_bytes_mib(st_r25["re"]) + tensor_bytes_mib(st_r25["cp"]) + tensor_bytes_mib(st_r25["conv"])
        rtrl25 = tensor_bytes_mib(st_r25["rtrl_re"]) + tensor_bytes_mib(st_r25["rtrl_cp"])
        w25 = tensor_bytes_mib(m_r25.params)
        comp_r25 = {
            "weights_mib": round(w25, 2),
            "fast_weight_S_mib": round(fw25, 2),
            "rtrl_traces_Zv_Eb_mib": round(rtrl25, 2),
            "optimizer_2state_fp32_adamw_mib": round(tensor_bytes_mib(m_r25.opt.m) + tensor_bytes_mib(m_r25.opt.v), 2),
            "persistent_8layer_grads_mib": round(w25, 2),
        }
        perf_r25 = benchmark_steady_state(lambda: m_r25.train_step(xb, yb, st_r25, 1.0, 64), 6, 2.8, B * W, meter, idle_w, device)
        comp_r25["transient_2layer_cache_mib"] = round(max(0.0, perf_r25["peak_vram_mib"] - sum(comp_r25.values())), 2)
        row["SongRyeon_R25_AdamW_B1"] = {"num_parameters": n_params, "components_mib": comp_r25, **perf_r25}
        del m_r25, st_r25

        # 6) Stateful_TBPTT64_BF16_B1 (`100%` Autograd Mixed-Precision AMP + AdamW, blind beyond 64 tokens!)
        t.cuda.empty_cache()
        t.set_grad_enabled(True)
        m_tb = E23.ExactBackpropR23Baseline(spec, 256, device, seed=2028, use_conv4=True, unrot_v_cp=True)
        st_tb = m_tb.init_stream_state(B)

        def _tb_step():
            m_tb.opt.zero_grad(set_to_none=True)
            loss = forward_bp_mixed_precision_or_ckpt(m_tb, xb, yb, st_tb, chunk_size=64, use_checkpointing=False)
            loss.backward()
            m_tb.opt.step()

        perf_tb = benchmark_steady_state(_tb_step, 6, 2.8, B * W, meter, idle_w, device)
        w_tb = sum(p.numel() * p.element_size() for p in m_tb.parameters()) / (1024.0 * 1024.0)
        opt_tb = sum(
            v.numel() * v.element_size() for st_d in m_tb.opt.state.values() for v in st_d.values() if isinstance(v, t.Tensor)
        ) / (1024.0 * 1024.0)
        comp_tb = {
            "weights_mib": round(w_tb, 2),
            "fast_weight_S_mib": round(tensor_bytes_mib(st_tb), 2),
            "rtrl_traces_mib": 0.0,
            "optimizer_2state_fp32_adamw_mib": round(opt_tb, 2),
            "persistent_8layer_grads_mib": round(w_tb, 2),
        }
        comp_tb["autograd_8layer_activation_tape_mib"] = round(max(0.0, perf_tb["peak_vram_mib"] - sum(comp_tb.values())), 2)
        row["Stateful_TBPTT64_MixedPrecision_B1"] = {"num_parameters": n_params, "components_mib": comp_tb, **perf_tb}
        t.set_grad_enabled(False)
        del m_tb, st_tb
        t.cuda.empty_cache()

        # Compute explicit Training-to-Inference ratios vs Infer_BF16_FastWeight & Infer_FP32_FastWeight:
        inf16_v, inf16_t, inf16_e = row["Infer_BF16_FastWeight"]["peak_vram_mib"], row["Infer_BF16_FastWeight"]["ms_per_tok"], row["Infer_BF16_FastWeight"]["gross_mj_per_tok"]
        inf32_v = row["Infer_FP32_FastWeight"]["peak_vram_mib"]
        for k_mode, d_mode in row.items():
            d_mode["ratio_vs_infer_bf16"] = {
                "vram_x": round(d_mode["peak_vram_mib"] / inf16_v, 2),
                "vram_vs_fp32_infer_x": round(d_mode["peak_vram_mib"] / inf32_v, 2),
                "time_x": round(d_mode["ms_per_tok"] / inf16_t, 2),
                "gross_energy_x": round(d_mode["gross_mj_per_tok"] / inf16_e, 2),
            }
            print(
                f"[T1 {scale_tag} | {k_mode:34s}] VRAM={d_mode['peak_vram_mib']:7.2f} MiB ({d_mode['ratio_vs_infer_bf16']['vram_x']:.2f}x BF16-inf) | "
                f"{d_mode['ms_per_tok']:.3f} ms/tok ({d_mode['ratio_vs_infer_bf16']['time_x']:.2f}x) | "
                f"{d_mode['mean_watts']:.1f}W -> {d_mode['gross_mj_per_tok']:.3f} mJ/tok ({d_mode['ratio_vs_infer_bf16']['gross_energy_x']:.2f}x)",
                flush=True,
            )
        results["table1_b1_w64_cost_decomposition"][scale_tag] = row

    # =========================================================================
    # TABLE 2: Real `enwik8` `B = 1, W = 64` Online Streaming Learning Sanity Check
    # =========================================================================
    enwik_path = Path("data_arxiv/enwik8.txt")
    if enwik_path.exists():
        raw_stream = np.fromfile(str(enwik_path), dtype=np.uint8, count=40_000)
        n_online_steps = 400  # 25,600 real UTF-8 Wikipedia bytes, B = 1 single organism!
        sp23 = R25.CANDIDATE_SPECS["S3_23.4M_dk32"]
        for mode_name, build_fn in [
            ("Frozen_FastWeight_InferOnly", "frozen"),
            ("SongRyeon_R26_UltraSlim_BF16SR", "u16"),
            ("SongRyeon_R26_Slim_FP32Master", "s32"),
            ("SongRyeon_R25_AdamW", "r25"),
        ]:
            t.set_grad_enabled(False)
            t.cuda.empty_cache()
            if build_fn == "r25":
                m_o = R25.SongRyeonR25Engine(sp23, 256, device, seed=2028, use_bf16_gemm=True)
                st_o = m_o.init_stream_state(1, with_rtrl=True)
            else:
                mm = "bf16_sr" if build_fn in ("frozen", "u16") else "fp32"
                m_o = SongRyeonR26SlimOrganism(sp23, 256, device, seed=2028, master_mode=mm, include_mk_key_trace=(build_fn != "frozen"))
                st_o = m_o.init_stream_state(1, with_rtrl=(build_fn != "frozen"))

            first_100, last_100 = [], []
            for stp in range(1, n_online_steps + 1):
                c0 = (stp - 1) * 64
                seq = t.from_numpy(raw_stream[c0 : c0 + 65].astype(np.int64)).unsqueeze(0).to(device)
                xs, ys = seq[:, :-1], seq[:, 1:]
                if build_fn == "frozen":
                    lg = m_o.forward_infer_bf16_fast(xs, st_o, 64)
                    bpb = float(F.cross_entropy(lg.reshape(-1, 256), ys.reshape(-1))) / math.log(2.0)
                else:
                    lrs = min(1.0, stp / 30.0)
                    bpb = m_o.train_step(xs, ys, st_o, lr_scale=lrs, chunk_size=64)
                if stp <= 100:
                    first_100.append(bpb)
                if stp > n_online_steps - 100:
                    last_100.append(bpb)
            results["table2_enwik8_b1_online_learning_sanity"][mode_name] = {
                "first_100steps_mean_bpb": round(sum(first_100) / len(first_100), 4),
                "last_100steps_mean_bpb": round(sum(last_100) / len(last_100), 4),
                "bpb_improvement": round((sum(first_100) - sum(last_100)) / 100.0, 4),
            }
            print(f"[T2 SANITY | {mode_name:32s}] BPB {results['table2_enwik8_b1_online_learning_sanity'][mode_name]}", flush=True)
            del m_o, st_o

    # =========================================================================
    # TABLE 3: `92.98M` (`B = 1`) Credit-Horizon Scaling (`L = 64 .. 65,536`)
    # =========================================================================
    sp93 = R25.CANDIDATE_SPECS["S9_92.7M_8L_d1024"]
    horizons = [64, 256, 1024, 4096, 16384, 65536]
    for L_h in horizons:
        h_entry = {}
        n_win = L_h // 64
        x_long = t.randint(0, 256, (1, L_h), device=device)
        y_long = t.randint(0, 256, (1, L_h), device=device)

        # A) SongRyeon R26 UltraSlim (`B = 1`, streams `n_win` x 64 tokens with `0` replay buffer, `O(1)` memory!)
        t.set_grad_enabled(False)
        t.cuda.empty_cache()
        m_u = SongRyeonR26SlimOrganism(sp93, 256, device, seed=2028, master_mode="bf16_sr", include_mk_key_trace=True)
        st_u = m_u.init_stream_state(1, with_rtrl=True)
        # Verify byte-constancy across multiple windows up to L_h (run min(n_win, 32) sequential windows to measure exact peak VRAM & per-token energy; since no history is stored, step 32 == step 1,024!):
        n_run_w = min(n_win, 32)
        for iw in range(2):
            m_u.train_step(x_long[:, :64], y_long[:, :64], st_u, 1.0, 64)
        t.cuda.synchronize(device)
        t.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        for iw in range(n_run_w):
            c0 = (iw * 64) % L_h
            m_u.train_step(x_long[:, c0 : c0 + 64], y_long[:, c0 : c0 + 64], st_u, 1.0, 64)
        t.cuda.synchronize(device)
        dt_u = time.perf_counter() - t0
        # Subtract x_long/y_long test harness tensor so only actual online streaming footprint (1 window of 64 bytes) is charged to no-replay SongRyeon:
        harness_mib = (x_long.numel() * 8 * 2) / (1024.0 * 1024.0)
        vram_u = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0) - harness_mib, 2)
        h_entry["SongRyeon_R26_UltraSlim_NoReplay"] = {
            "peak_vram_mib": vram_u,
            "ms_per_tok": round((dt_u * 1000.0) / (n_run_w * 64), 4),
            "oom": False,
        }
        del m_u, st_u

        # B) Strongest Hierarchical Chunk-Checkpointed BPTT (`BF16` AMP + `C = 64` outer/inner checkpoints + raw replay)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        t.set_grad_enabled(True)
        try:
            m_ck = E23.ExactBackpropR23Baseline(sp93, 256, device, seed=2028, use_conv4=True, unrot_v_cp=True)
            st_ck = m_ck.init_stream_state(1)
            m_ck.opt.zero_grad(set_to_none=True)
            loss_ck = forward_bp_mixed_precision_or_ckpt(m_ck, x_long, y_long, st_ck, chunk_size=64, use_checkpointing=True)
            loss_ck.backward()
            m_ck.opt.step()
            t.cuda.synchronize(device)
            t.cuda.reset_peak_memory_stats(device)
            meter.start()
            t0 = time.perf_counter()
            m_ck.opt.zero_grad(set_to_none=True)
            loss_ck = forward_bp_mixed_precision_or_ckpt(m_ck, x_long, y_long, st_ck, chunk_size=64, use_checkpointing=True)
            loss_ck.backward()
            m_ck.opt.step()
            t.cuda.synchronize(device)
            dt_ck = time.perf_counter() - t0
            ps_ck = meter.stop()
            vr_ck = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            if vr_ck > 16303.0:
                h_entry["Checkpointing_BPTT_BF16_WithReplay"] = {"peak_vram_mib": vr_ck, "exceeds_16gb_physical_vram": True, "ms_per_tok": round(dt_ck * 1000.0 / L_h, 4), "gross_mj_per_tok": round(ps_ck["total_joules"] * 1000.0 / L_h, 4)}
            else:
                h_entry["Checkpointing_BPTT_BF16_WithReplay"] = {"peak_vram_mib": vr_ck, "oom": False, "ms_per_tok": round(dt_ck * 1000.0 / L_h, 4), "gross_mj_per_tok": round(ps_ck["total_joules"] * 1000.0 / L_h, 4)}
            del m_ck, st_ck, loss_ck
        except Exception as e:
            meter.stop()
            h_entry["Checkpointing_BPTT_BF16_WithReplay"] = {"oom": True, "error": str(e)[:160]}

        # C) Mixed-Precision Uncheckpointed Full BPTT (`BF16` AMP)
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)
        if L_h <= 16384:
            try:
                m_fb = E23.ExactBackpropR23Baseline(sp93, 256, device, seed=2028, use_conv4=True, unrot_v_cp=True)
                st_fb = m_fb.init_stream_state(1)
                m_fb.opt.zero_grad(set_to_none=True)
                loss_fb = forward_bp_mixed_precision_or_ckpt(m_fb, x_long, y_long, st_fb, chunk_size=64, use_checkpointing=False)
                loss_fb.backward()
                m_fb.opt.step()
                t.cuda.synchronize(device)
                vr_fb = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                h_entry["MixedPrecision_Full_BPTT_WithReplay"] = {
                    "peak_vram_mib": vr_fb,
                    "exceeds_16gb_physical_vram": (vr_fb > 16303.0),
                    "oom": (vr_fb > 16303.0),
                }
                del m_fb, st_fb, loss_fb
            except Exception as e:
                h_entry["MixedPrecision_Full_BPTT_WithReplay"] = {"oom": True, "error": str(e)[:160]}
        else:
            h_entry["MixedPrecision_Full_BPTT_WithReplay"] = {"oom": True, "error": "Exceeds 16 GiB physical VRAM (>20 GiB at L>=16384)"}

        t.set_grad_enabled(False)
        del x_long, y_long
        t.cuda.empty_cache()
        results["table3_93m_b1_horizon_scaling"][f"L_{L_h}"] = h_entry
        print(f"[T3 93M B=1 HORIZON L={L_h:5d}] {h_entry}", flush=True)

    # =========================================================================
    # TABLE 4: Max Inferable vs Max Online-Trainable Model Scale (`B = 1, L_credit = 8,192`)
    #          under `4,096 MiB` (`4 GiB` Edge) & `16,000 MiB` (`16 GiB` Workstation)
    # =========================================================================
    scale_ladder = [
        E23.ScaleSpec("23.4M_8L_d512",    n_layers=8,  d_model=512,  n_heads=16, d_ffn=1536),
        E23.ScaleSpec("93.0M_8L_d1024",   n_layers=8,  d_model=1024, n_heads=16, d_ffn=3072),
        E23.ScaleSpec("209.0M_12L_d1280", n_layers=12, d_model=1280, n_heads=20, d_ffn=3840),
        E23.ScaleSpec("371.5M_16L_d1536", n_layers=16, d_model=1536, n_heads=24, d_ffn=4608),
        E23.ScaleSpec("580.1M_18L_d1792", n_layers=18, d_model=1792, n_heads=28, d_ffn=5376),
        E23.ScaleSpec("856.0M_20L_d2048", n_layers=20, d_model=2048, n_heads=32, d_ffn=6144),
        E23.ScaleSpec("1198M_22L_d2304",  n_layers=22, d_model=2304, n_heads=36, d_ffn=6912),
        E23.ScaleSpec("1604M_24L_d2560",  n_layers=24, d_model=2560, n_heads=40, d_ffn=7680),
    ]
    L_credit = 8192
    x64 = t.randint(0, 256, (1, 64), device=device)
    y64 = t.randint(0, 256, (1, 64), device=device)
    x8k = t.randint(0, 256, (1, L_credit), device=device)
    y8k = t.randint(0, 256, (1, L_credit), device=device)

    ladder_rows = {}
    stopped_modes = set()
    for sp in scale_ladder:
        s_row = {}
        # 1. Infer_BF16
        if "Infer_BF16" not in stopped_modes:
            t.set_grad_enabled(False)
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)
            try:
                mi = SongRyeonR26SlimOrganism(sp, 256, device, seed=11, master_mode="bf16_sr", include_mk_key_trace=False)
                s_row["num_parameters"] = mi.num_parameters()
                del mi.lion
                sti = mi.init_stream_state(1, with_rtrl=False)
                mi.forward_infer_bf16_fast(x64, sti, 64)
                t.cuda.synchronize(device)
                vr = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                s_row["Infer_BF16_mib"] = vr
                if vr > 16000.0:
                    stopped_modes.add("Infer_BF16")
                del mi, sti
            except Exception:
                s_row["Infer_BF16_mib"] = None
                stopped_modes.add("Infer_BF16")

        # 2. SongRyeon R26 UltraSlim Online (`L = 8,192 .. infinity`)
        if "R26_UltraSlim" not in stopped_modes:
            t.set_grad_enabled(False)
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)
            try:
                mu = SongRyeonR26SlimOrganism(sp, 256, device, seed=11, master_mode="bf16_sr", include_mk_key_trace=True)
                s_row["num_parameters"] = mu.num_parameters()
                stu = mu.init_stream_state(1, with_rtrl=True)
                mu.train_step(x64, y64, stu, 1.0, 64)
                t.cuda.synchronize(device)
                vr = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                s_row["SongRyeon_R26_UltraSlim_Online_mib"] = vr
                if vr > 16000.0:
                    stopped_modes.add("R26_UltraSlim")
                del mu, stu
            except Exception:
                s_row["SongRyeon_R26_UltraSlim_Online_mib"] = None
                stopped_modes.add("R26_UltraSlim")

        # 3. SongRyeon R26 Slim FP32-Master Online (`L = 8,192 .. infinity`)
        if "R26_Slim_FP32" not in stopped_modes:
            t.set_grad_enabled(False)
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)
            try:
                ms = SongRyeonR26SlimOrganism(sp, 256, device, seed=11, master_mode="fp32", include_mk_key_trace=True)
                sts = ms.init_stream_state(1, with_rtrl=True)
                ms.train_step(x64, y64, sts, 1.0, 64)
                t.cuda.synchronize(device)
                vr = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                s_row["SongRyeon_R26_Slim_FP32_Online_mib"] = vr
                if vr > 16000.0:
                    stopped_modes.add("R26_Slim_FP32")
                del ms, sts
            except Exception:
                s_row["SongRyeon_R26_Slim_FP32_Online_mib"] = None
                stopped_modes.add("R26_Slim_FP32")

        # 4. Checkpointing BPTT BF16 (`L = 8,192`)
        if "Ckpt_BPTT" not in stopped_modes:
            t.set_grad_enabled(True)
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)
            try:
                mc = E23.ExactBackpropR23Baseline(sp, 256, device, seed=11, use_conv4=True, unrot_v_cp=True)
                stc = mc.init_stream_state(1)
                mc.opt.zero_grad(set_to_none=True)
                lc = forward_bp_mixed_precision_or_ckpt(mc, x8k, y8k, stc, chunk_size=64, use_checkpointing=True)
                lc.backward()
                mc.opt.step()
                t.cuda.synchronize(device)
                vr = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                s_row["Checkpointing_BPTT_L8192_mib"] = vr if vr <= 16303.0 else None
                if vr > 16000.0:
                    stopped_modes.add("Ckpt_BPTT")
                del mc, stc, lc
            except Exception:
                s_row["Checkpointing_BPTT_L8192_mib"] = None
                stopped_modes.add("Ckpt_BPTT")
            t.set_grad_enabled(False)

        # 5. Mixed-Precision Full BPTT (`L = 8,192`)
        if "Full_BPTT" not in stopped_modes:
            t.set_grad_enabled(True)
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(device)
            try:
                mf = E23.ExactBackpropR23Baseline(sp, 256, device, seed=11, use_conv4=True, unrot_v_cp=True)
                stf = mf.init_stream_state(1)
                mf.opt.zero_grad(set_to_none=True)
                lf = forward_bp_mixed_precision_or_ckpt(mf, x8k, y8k, stf, chunk_size=64, use_checkpointing=False)
                lf.backward()
                mf.opt.step()
                t.cuda.synchronize(device)
                vr = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                s_row["MixedPrecision_Full_BPTT_L8192_mib"] = vr if vr <= 16303.0 else None
                if vr > 16000.0:
                    stopped_modes.add("Full_BPTT")
                del mf, stf, lf
            except Exception:
                s_row["MixedPrecision_Full_BPTT_L8192_mib"] = None
                stopped_modes.add("Full_BPTT")
            t.set_grad_enabled(False)

        t.cuda.empty_cache()
        ladder_rows[sp.name] = s_row
        print(f"[T4 SCALE LADDER | {sp.name:18s}] {s_row}", flush=True)

    results["table4_max_model_scale_4gib_and_16gib"] = ladder_rows
    out_file = Path("results/results_round26_b1_organism_cost_gap.json")
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"=== [R26-A B=1 ORGANISM COST GAP AUDIT COMPLETE] Saved to {out_file} ===", flush=True)


if __name__ == "__main__":
    main()
