"""
SongRyeon Round 9 — Causal Dissection & Analog Trace-Cell Referee Suite (`round9_why_locked.py`)
================================================================================================
Author / Referee : Meokbit (먹빛, Independent Audit & Referee Session)
Governance       : READ-ONLY SHA-256 LOCKED HARNESS (`round9_why_locked.sha256`).
                   Solver agent (Yeonseo) MUST NOT edit, wrap, or monkey-patch this file.
                   Solver provides ONLY `solver_round9.py` implementing `ROUND9_SOLVER_SPEC.md`.

Implements 100% of the causal, algorithmic, and mixed-signal circuit tests prescribed in the
two engineering review reports (6-page Findings Summary & 14-page Full Research Review):
  [R9-01] Long-Horizon Associative Recall Without Intermediate Hints:
          - R9-01A: Trained-weight intermediate-answer masking intervention on `MQAR_V2048`
            (masking final-key intermediate answers vs matched count of other-key answers).
          - R9-01B: Clean `NoHint_MQAR_V2048` (`qk_final` 0% in intermediate queries, 7 arms x 5 seeds).
          - R9-01C: `Overloaded_Shared64` (`L=26..818`, 0 hints, 7 arms: `frozen_ortho`, `1step`,
            `recent_4`, `recent_16`, `key_trace` (`M_k`), `no_gate_trace`, `bptt_oracle` x 5 seeds)
            with identical init & inputs, distance-binned recall/overwrite accuracy, exact state
            ledger, and initial/mid/final FP64 gradient direction (`cos`) + relative L2 error
            under BOTH inspection (`beta=0.001, 140 ticks`) and training (`beta=0.02, 28 ticks`)
            settings + distant (`>64` steps) vs recent (`<=64` steps) BPTT key-gradient decomposition.
          - R9-01D: Post-init & peak training memory scaling (`L=64..4096` Recall vs LM chunk lengths).
  [R9-02] Orthogonal Causal Decomposition of State-Noise Robustness (`TinyShakespeare 1.91M`):
          - Strict separation of `train_seed`, `device_seed` (chip mismatch), and dynamic noise RNG.
          - R9-02A: Fine transition sweep `sigma in {1.0%, 1.25%, 1.5%, 1.75%, 2.0%}` (5 seeds).
          - R9-02B: Full `2 x 2 x 2 x 2 = 16` factorial (`{Standard, Bregman} x {1-Phase, 2-Phase}
            x {beta=0.02, 0.20} x {Adam, Lion}`) at EQUAL total settling budget (`48` ticks) across
            `noise in {0%, 2%}` x 5 seeds (+ `1-Phase 24-tick` per-phase control), logging paired
            `delta_BPC`, failure rate, wall time, and predicted character / space (`14.90%`) collapse.
          - R9-02C: Chip-to-chip mismatch resampling (`5` distinct `device_seed`s at equal 48 ticks).
  [R9-03] Mixed-Signal Eligibility-Trace Accumulator Error Model & SPICE Waveform Export:
          - R9-03A: Trained (`step 0, 450, 900`) retention `a(t)` percentiles, required R values
            (`100 fF, 15 ns`), `50 ns` cycle waveforms, and dynamic `0.5 * C * dV^2` energy export.
          - R9-03B: Perturbing ONLY eligibility trace cells (`1 state unit = 100 mV`, keeping `h1,h2,S`
            clean digital): progressive mixed-signal scope (`e1_Wa` -> `e1` -> `+Z` -> `+gates` ->
            `all 38,268 trace cells`) at `100 fF (0.204 mV)` & `414 fF (0.100 mV)`, plus single-source
            isolation (`C in {1, 10, 100, 414, 1000} fF` kT/C noise, `a_min` R_min floor, DC offset,
            and `1 pA` hold leakage).
  [R9-04] Independent Held-Out Test Split (`ptb_test`) with Equal Val-Only LR Grid Budget,
          Multi-Epoch & Full 5.1MB PTB Evaluation, plus `batch=1` Effective-Rank & `INT4` SR Probes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
THIS_FILE = Path(__file__).resolve()
SHA_LOCK_FILE = THIS_FILE.with_suffix(".sha256")
FIVE_SEEDS = (7, 8, 9, 10, 11)
THREE_SEEDS = (7, 8, 9)

# Physical constants for 300 K mixed-signal trace-cell modeling (Review Page 8/14: 1 unit = 100 mV)
KB_J_PER_K = 1.380649e-23
TEMP_K = 300.0
V_UNIT_MV = 100.0  # 1.0 dimensionless trace unit <-> 100 mV


def kt_over_c_rms_mv(cap_ff: float, temp_k: float = TEMP_K) -> float:
    cap_f = float(cap_ff) * 1e-15
    return 1e3 * math.sqrt(KB_J_PER_K * temp_k / cap_f)


# ===========================================================================
# 0. Anti-Cheat, SHA-256 Lock, and Physical GPU Thermal Guard
# ===========================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_benchmark_lock() -> str:
    cur = sha256_file(THIS_FILE)
    if SHA_LOCK_FILE.exists():
        expected = SHA_LOCK_FILE.read_text(encoding="utf-8").strip().split()[0]
        if cur.lower() != expected.lower():
            raise RuntimeError(
                f"DISQUALIFIED: {THIS_FILE.name} SHA-256 mismatch! expected={expected}, got={cur}"
            )
    return cur


def query_gpu_temp(physical_gpu_idx: int = 0) -> int:
    if physical_gpu_idx < 0:
        return -1
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={physical_gpu_idx}",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        return int(float(out.splitlines()[0].strip()))
    except Exception:
        return -1


def thermal_guard(physical_gpu_idx: int = 0, cool_c: int = 78, abort_c: int = 83) -> int:
    t = query_gpu_temp(physical_gpu_idx)
    if t >= abort_c:
        raise RuntimeError(f"THERMAL ABORT: Physical GPU {physical_gpu_idx} reached {t}C >= {abort_c}C")
    if t >= cool_c:
        print(f"[THERMAL] Physical GPU {physical_gpu_idx} at {t}C >= {cool_c}C, cooling 20s...", flush=True)
        time.sleep(20)
        t2 = query_gpu_temp(physical_gpu_idx)
        if t2 >= abort_c:
            raise RuntimeError(f"THERMAL ABORT after cooldown on GPU {physical_gpu_idx}: {t2}C")
        return t2
    return t


@contextmanager
def forbid_autograd():
    def _forbidden(*args, **kwargs):
        raise RuntimeError("DISQUALIFIED: Autograd backward/grad called inside local neuromorphic step!")

    with (
        torch.no_grad(),
        patch.object(torch.Tensor, "backward", _forbidden),
        patch.object(torch.autograd, "backward", _forbidden),
        patch.object(torch.autograd, "grad", _forbidden),
    ):
        yield


def assert_no_populated_grads(model: nn.Module):
    for n, p in model.named_parameters():
        if p.grad is not None:
            raise RuntimeError(f"DISQUALIFIED: Parameter {n} had non-None .grad after local step!")


def compare_grad_pair(a_t: torch.Tensor, b_t: torch.Tensor, eps: float = 1e-12) -> dict:
    a = a_t.detach().to(torch.float64).reshape(-1)
    b = b_t.detach().to(torch.float64).reshape(-1)
    na, nb = float(a.norm()), float(b.norm())
    diff = float((a - b).norm())
    cos = float(torch.dot(a, b) / max(na * nb, 1e-30)) if (na > 0.0 and nb > 0.0) else 0.0
    return {
        "cosine": round(cos, 8),
        "rel_l2_err": round(diff / (nb + eps), 8),
        "abs_l2_err": round(diff, 10),
        "local_norm": round(na, 10),
        "ref_norm": round(nb, 10),
    }


# ===========================================================================
# 1. Referee Hardware Perturbation Hooks:
#    (A) AnalogNoiseInjector with INDEPENDENT `device_seed` & `noise_seed`
#    (B) AnalogTraceCellInjector for Mixed-Signal Eligibility-Trace Cells ONLY
#    (C) Stochastic/Deterministic INT4 Quantizer with Underflow Counter
# ===========================================================================
class AnalogNoiseInjector:
    """
    Decouples:
      - `device_seed`: fixed per-chip static feedback mismatch realization
      - `noise_seed`: dynamic thermal noise stream (independent of model init & data order,
        and independent across +beta / -beta phases!)
    """

    def __init__(
        self,
        state_noise_sigma: float = 0.02,
        asym_sigma: float = 0.10,
        device_seed: int = 1007,
        noise_seed: int = 9007,
        dfa_random_feedback: bool = False,
        active: bool = True,
    ):
        self.state_noise_sigma = float(state_noise_sigma)
        self.asym_sigma = float(asym_sigma)
        self.device_seed = int(device_seed)
        self.noise_seed = int(noise_seed)
        self.dfa_random_feedback = bool(dfa_random_feedback)
        self.active = bool(active)
        self._mismatch_cache: dict[tuple, torch.Tensor] = {}
        self._noise_gens: dict[str, torch.Generator] = {}
        self.reset_counters()

    def _get_gen(self, dev: torch.device) -> torch.Generator:
        key = str(dev)
        if key not in self._noise_gens:
            g = torch.Generator(device=dev if dev.type == "cuda" else "cpu")
            g.manual_seed(self.noise_seed)
            self._noise_gens[key] = g
        return self._noise_gens[key]

    def reset_counters(self):
        self.temporal_calls = 0
        self.spatial_tick_calls = 0
        self.feedback_calls = 0
        self.phases_this_step = 0
        self.max_phases_observed = 0
        self.measured_rel_stds: list[float] = []

    def begin_step(self):
        self.phases_this_step = 0

    def begin_settling_phase(self):
        self.phases_this_step += 1
        if self.phases_this_step > self.max_phases_observed:
            self.max_phases_observed = self.phases_this_step

    def _draw_noise(self, x: torch.Tensor) -> torch.Tensor:
        g = self._get_gen(x.device)
        return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=g)

    def corrupt_temporal_state(self, x: torch.Tensor) -> torch.Tensor:
        self.temporal_calls += 1
        if (not self.active) or self.state_noise_sigma <= 0.0:
            return x
        rms = x.detach().float().pow(2).mean().sqrt().clamp_min(0.25).to(x.dtype)
        noise = self._draw_noise(x) * (self.state_noise_sigma * rms)
        if len(self.measured_rel_stds) < 64:
            self.measured_rel_stds.append(float(noise.float().std() / rms.float()))
        return x + noise

    def corrupt_spatial_tick_state(self, x: torch.Tensor) -> torch.Tensor:
        self.spatial_tick_calls += 1
        if (not self.active) or self.state_noise_sigma <= 0.0:
            return x
        rms = x.detach().float().pow(2).mean().sqrt().clamp_min(0.25).to(x.dtype)
        noise = self._draw_noise(x) * (self.state_noise_sigma * rms)
        if len(self.measured_rel_stds) < 128:
            self.measured_rel_stds.append(float(noise.float().std() / rms.float()))
        return x + noise

    def effective_feedback_weight(self, W: torch.Tensor, site_key: str) -> torch.Tensor:
        self.feedback_calls += 1
        key = (site_key, self.device_seed, tuple(W.shape), str(W.device), str(W.dtype), self.dfa_random_feedback)
        if self.dfa_random_feedback:
            if key not in self._mismatch_cache:
                g = torch.Generator(device="cpu")
                h_in = f"{site_key}::dfa::dev={self.device_seed}".encode("utf-8")
                seed = int(hashlib.sha256(h_in).hexdigest()[:12], 16) % (2**31 - 1)
                g.manual_seed(seed)
                r = torch.randn(W.shape, generator=g, dtype=torch.float32)
                r = r / r.norm().clamp_min(1e-8)
                self._mismatch_cache[key] = r.to(device=W.device, dtype=W.dtype)
            w_norm = W.detach().float().norm().clamp_min(1e-6).to(W.dtype)
            return self._mismatch_cache[key] * w_norm
        if self.asym_sigma <= 0.0:
            return W
        if key not in self._mismatch_cache:
            g = torch.Generator(device="cpu")
            h_in = f"{site_key}::asym::dev={self.device_seed}".encode("utf-8")
            seed = int(hashlib.sha256(h_in).hexdigest()[:12], 16) % (2**31 - 1)
            g.manual_seed(seed)
            m = torch.randn(W.shape, generator=g, dtype=torch.float32).to(device=W.device, dtype=W.dtype)
            self._mismatch_cache[key] = m
        return W * (1.0 + self.asym_sigma * self._mismatch_cache[key])


TRACE_SCOPE_SETS = {
    "none": frozenset(),
    "e1_Wa_only": frozenset({"e1_Wa"}),
    "e1_all": frozenset({"e1_Wa", "e1_Wu", "e1_ba", "e1_bu"}),
    "e1_plus_Z": frozenset({"e1_Wa", "e1_Wu", "e1_ba", "e1_bu", "Z"}),
    "e1_Z_gates": frozenset({"e1_Wa", "e1_Wu", "e1_ba", "e1_bu", "Z", "E_eta", "E_gam", "e_beta_eta", "e_beta_gam"}),
    "all_traces": frozenset(
        {
            "e1_Wa",
            "e1_Wu",
            "e1_ba",
            "e1_bu",
            "e2_Wa",
            "e2_Wu",
            "e2_ba",
            "e2_bu",
            "Z",
            "E_eta",
            "E_gam",
            "e_beta_eta",
            "e_beta_gam",
            "M_k",
        }
    ),
}


class AnalogTraceCellInjector:
    """
    Referee-owned Mixed-Signal Eligibility-Trace Cell Error & Energy Model (Review Pages 7-11/14):
      - Keeps `h1, h2, S` 100% digital; perturbs ONLY the selected trace accumulator scope!
      - Voltage mapping: `1.0` state unit <-> `V_UNIT_MV = 100 mV`.
      - Models 5 distinct circuit non-idealities per 50 ns clock cycle:
          1. `a_min_floor`: finite discharge resistance floor `a_eff = clamp(a, min=a_min_floor)`
             (e.g. R_min = 65.1 kOhm @ 100 fF, 15 ns -> a_min = 0.10; 50.8 kOhm -> 0.052; 38.4 kOhm -> 0.020).
          2. `gain_mismatch_sigma`: fixed per-cell current-DAC / capacitor gain variation `1 + N(0, sigma_g^2)`.
          3. `offset_mv_sigma`: fixed per-cell static DC step offset / charge-injection residual `N(0, sigma_off^2)`.
          4. `leak_mv_per_step`: signed per-cell hold-phase leakage drift `+- I_leak * dt / C`.
          5. `cap_ff` (`enable_thermal`): dynamic kT/C sampling/reset thermal noise `sqrt(kT/C)` per cycle.
          6. `v_sat_mv`: rail/common-mode voltage saturation clamp `+- v_sat_mv` (records saturation ratio!).
      - Accumulates dynamic capacitor charging energy `0.5 * C * (dV_decay^2 + dV_write^2)` in fJ!
    """

    def __init__(
        self,
        scope: str = "all_traces",
        cap_ff: float = 100.0,
        enable_thermal: bool = True,
        a_min_floor: float = 0.0,
        gain_mismatch_sigma: float = 0.0,
        offset_mv_sigma: float = 0.0,
        leak_mv_per_step: float = 0.0,
        v_sat_mv: float = 500.0,
        device_seed: int = 2007,
        noise_seed: int = 8007,
    ):
        assert scope in TRACE_SCOPE_SETS, f"Unknown trace scope: {scope}"
        self.scope = scope
        self.target_names = TRACE_SCOPE_SETS[scope]
        self.cap_ff = float(cap_ff)
        self.enable_thermal = bool(enable_thermal)
        self.a_min_floor = float(a_min_floor)
        self.gain_mismatch_sigma = float(gain_mismatch_sigma)
        self.offset_mv_sigma = float(offset_mv_sigma)
        self.leak_mv_per_step = float(leak_mv_per_step)
        self.v_sat_mv = float(v_sat_mv)
        self.device_seed = int(device_seed)
        self.noise_seed = int(noise_seed)

        self.thermal_sigma_unit = (kt_over_c_rms_mv(self.cap_ff) / V_UNIT_MV) if self.enable_thermal else 0.0
        self.offset_sigma_unit = self.offset_mv_sigma / V_UNIT_MV
        self.leak_unit = self.leak_mv_per_step / V_UNIT_MV
        self.sat_unit = self.v_sat_mv / V_UNIT_MV

        self._static_maps: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._noise_gens: dict[str, torch.Generator] = {}
        self.call_counts: dict[str, int] = {}
        self.total_energy_fj: float = 0.0
        self.total_cell_updates: int = 0
        self.saturated_cell_updates: int = 0

    def _get_gen(self, dev: torch.device) -> torch.Generator:
        k = str(dev)
        if k not in self._noise_gens:
            g = torch.Generator(device=dev if dev.type == "cuda" else "cpu")
            g.manual_seed(self.noise_seed)
            self._noise_gens[k] = g
        return self._noise_gens[k]

    def _get_cell_maps(self, name: str, x: torch.Tensor):
        # Cell maps live on per-cell dimensions (excluding batch dim 0 so all batch items share the same physical chip!)
        cell_shape = (1,) + tuple(x.shape[1:])
        key = (name, cell_shape, str(x.device), str(x.dtype))
        if key not in self._static_maps:
            g = torch.Generator(device="cpu")
            h_in = f"trace::{name}::dev={self.device_seed}".encode("utf-8")
            g.manual_seed(int(hashlib.sha256(h_in).hexdigest()[:12], 16) % (2**31 - 1))
            gain = 1.0 + self.gain_mismatch_sigma * torch.randn(cell_shape, generator=g, dtype=torch.float32)
            off = self.offset_sigma_unit * torch.randn(cell_shape, generator=g, dtype=torch.float32)
            # Random bipolar sign for net cell parasitic leakage direction (+I_leak or -I_leak)
            leak_sign = torch.where(
                torch.rand(cell_shape, generator=g, dtype=torch.float32) >= 0.5,
                torch.ones(cell_shape, dtype=torch.float32),
                -torch.ones(cell_shape, dtype=torch.float32),
            )
            self._static_maps[key] = (
                gain.to(device=x.device, dtype=x.dtype),
                off.to(device=x.device, dtype=x.dtype),
                (leak_sign * self.leak_unit).to(device=x.device, dtype=x.dtype),
            )
        return self._static_maps[key]

    def _accumulate_energy_and_perturb(
        self, name: str, e_prev: torch.Tensor, e_after_decay: torch.Tensor, inj_eff: torch.Tensor
    ) -> torch.Tensor:
        gain, off, leak = self._get_cell_maps(name, e_prev)
        e_out = e_after_decay + gain * inj_eff + off + leak
        if self.thermal_sigma_unit > 0.0:
            g = self._get_gen(e_prev.device)
            e_out = e_out + torch.randn(e_out.shape, dtype=e_out.dtype, device=e_out.device, generator=g) * self.thermal_sigma_unit

        # Dynamic capacitor energy: 0.5 * C * (dV_decay^2 + dV_write^2)
        # In units where C is in fF (1e-15 F) and V = unit * 0.1 V (V_UNIT_MV = 100 mV):
        # 0.5 * (C_fF * 1e-15) * (0.1 * d_unit)^2 J = 0.5 * C_fF * 0.01 * d_unit^2 * 1e-15 J = 0.005 * C_fF * d_unit^2 fJ!
        dv_sq_sum = float(
            ((e_after_decay - e_prev).detach().float().square().sum() + (e_out - e_after_decay).detach().float().square().sum())
            / max(1, e_prev.shape[0])
        )
        self.total_energy_fj += 0.5 * self.cap_ff * ((V_UNIT_MV * 1e-3) ** 2) * dv_sq_sum

        if self.sat_unit > 0.0:
            sat_mask = e_out.abs() > self.sat_unit
            self.saturated_cell_updates += int(sat_mask.sum())
            self.total_cell_updates += int(e_out.numel())
            e_out = e_out.clamp(-self.sat_unit, self.sat_unit)
        else:
            self.total_cell_updates += int(e_out.numel())
        return e_out

    def apply_accumulator(
        self, name: str, e_prev: torch.Tensor, decay_a: torch.Tensor, inj: torch.Tensor
    ) -> torch.Tensor:
        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        if name not in self.target_names:
            return decay_a * e_prev + inj
        a_eff = decay_a.clamp(min=self.a_min_floor) if self.a_min_floor > 0.0 else decay_a
        e_dec = a_eff * e_prev
        return self._accumulate_energy_and_perturb(name, e_prev, e_dec, inj)

    def apply_matrix_trace(
        self, name: str, e_prev: torch.Tensor, e_ideal: torch.Tensor, gam: torch.Tensor, inj: torch.Tensor
    ) -> torch.Tensor:
        self.call_counts[name] = self.call_counts.get(name, 0) + 1
        if name not in self.target_names:
            return e_ideal
        # Decompose ideal update into homogeneous decay/projection part `e_hom = e_ideal - inj` and new write `inj`
        e_hom = e_ideal - inj
        if self.a_min_floor > 0.0:
            # If minimum discharge resistance limits contraction below a_min_floor:
            e_hom = e_hom + (gam.clamp(min=self.a_min_floor) - gam) * e_prev
        return self._accumulate_energy_and_perturb(name, e_prev, e_hom, inj)

    def summary(self, n_steps_trained: int = 1) -> dict:
        return {
            "scope": self.scope,
            "cap_ff": self.cap_ff,
            "thermal_rms_mv": round(self.thermal_sigma_unit * V_UNIT_MV, 4),
            "a_min_floor": self.a_min_floor,
            "gain_mismatch_sigma": self.gain_mismatch_sigma,
            "offset_mv_sigma": self.offset_mv_sigma,
            "leak_mv_per_step": self.leak_mv_per_step,
            "v_sat_mv": self.v_sat_mv,
            "hook_call_counts": dict(self.call_counts),
            "saturation_ratio": round(self.saturated_cell_updates / max(1, self.total_cell_updates), 6),
            "mean_cap_energy_fj_per_train_sample": round(self.total_energy_fj / max(1, n_steps_trained), 3),
        }


class StochasticRefereeQuantizer:
    """Supports deterministic vs stochastic INT4/INT8 rounding and measures update underflow %."""

    def __init__(self, precision: str = "FP32", stochastic: bool = False, seed: int = 777):
        assert precision in ("FP32", "BF16", "INT8", "INT4")
        self.precision = precision
        self.stochastic = bool(stochastic)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(seed)
        self.total_attempted_updates = 0
        self.zeroed_updates = 0

    @torch.no_grad()
    def quantize_tensor(self, x: torch.Tensor) -> torch.Tensor:
        if self.precision == "FP32" or (not torch.is_floating_point(x)):
            return x
        if self.precision == "BF16":
            return x.to(torch.bfloat16).to(x.dtype)
        qmax = 127.0 if self.precision == "INT8" else 7.0
        amax = x.detach().abs().amax().clamp_min(1e-8)
        scale = amax / qmax
        scaled = x / scale
        if self.stochastic:
            fl = torch.floor(scaled)
            prob = scaled - fl
            u = torch.rand(scaled.shape, generator=self.gen, dtype=torch.float32).to(device=x.device, dtype=x.dtype)
            q = torch.where(u < prob, fl + 1.0, fl)
        else:
            q = scaled.round()
        return q.clamp(-qmax, qmax) * scale

    @torch.no_grad()
    def snap_and_measure_underflow_(self, model: nn.Module, prev_params: dict[str, torch.Tensor]):
        if self.precision == "FP32":
            return
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            pre_q = prev_params[n]
            attempted = (p - pre_q).abs() > 1e-12
            p.copy_(self.quantize_tensor(p))
            unchanged = (p - pre_q).abs() <= 1e-12
            n_att = int(attempted.sum())
            self.total_attempted_updates += n_att
            self.zeroed_updates += int((attempted & unchanged).sum())


# ===========================================================================
# 2. Unhinted / Mask-Intervention Benchmarks, Distance Binner & FP64 Dissector
# ===========================================================================
STORE_TAG = 508
NOISE_TAG = 509
QUERY_TAG = 510


def generate_overloaded_with_distance(
    batch_size: int,
    n_distractors: int,
    n_pairs: int = 8,
    n_keys: int = 64,
    n_vals: int = 16,
    rng=None,
    device=None,
):
    """
    Preserves exact RNG call sequence of `arxiv_suite_locked.generate_overloaded_stream`
    while additionally returning `query_dist` = (L - 2) - last_valid_store_pos(qk) in tokens!
    Contains ZERO intermediate queries (0% intermediate answer hints).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_events = n_pairs + n_distractors
    L = 3 * n_events + 2
    x = np.zeros((batch_size, L), dtype=np.int64)
    y = np.zeros((batch_size,), dtype=np.int64)
    is_ow = np.zeros((batch_size,), dtype=np.bool_)
    query_dist = np.zeros((batch_size,), dtype=np.int64)
    is_store_val_mask = np.zeros((batch_size, L), dtype=np.bool_)
    is_noise_val_mask = np.zeros((batch_size, L), dtype=np.bool_)

    val_offset = n_keys
    for b in range(batch_size):
        uniq_keys = rng.choice(n_keys, size=n_pairs - 1, replace=False)
        ow_idx = int(rng.integers(0, n_pairs - 1))
        kv = {}
        store_events = []
        for idx in range(n_pairs - 1):
            k = int(uniq_keys[idx])
            v = int(rng.integers(0, n_vals))
            store_events.append((STORE_TAG, k, val_offset + v))
            kv[k] = v
        ow_pos = int(rng.integers(ow_idx + 1, n_pairs))
        ow_k = int(uniq_keys[ow_idx])
        new_v = (kv[ow_k] + int(rng.integers(1, n_vals))) % n_vals
        store_events.insert(ow_pos, (STORE_TAG, ow_k, val_offset + new_v))
        kv[ow_k] = new_v

        store_slots = sorted(rng.choice(n_events, size=n_pairs, replace=False).tolist())
        if n_distractors >= 8:
            max_span = max(n_pairs, n_events - n_distractors // 2)
            store_slots = sorted(rng.choice(max_span, size=n_pairs, replace=False).tolist())
        store_map = {slot: ev for slot, ev in zip(store_slots, store_events)}

        last_store_val_pos = {}
        pos = 0
        for slot in range(n_events):
            if slot in store_map:
                tag, kt, vt = store_map[slot]
                is_store_val_mask[b, pos + 2] = True
                last_store_val_pos[kt] = pos + 2
            else:
                tag = NOISE_TAG
                kt = int(rng.integers(0, n_keys))
                vt = val_offset + int(rng.integers(0, n_vals))
                is_noise_val_mask[b, pos + 2] = True
            x[b, pos] = tag
            x[b, pos + 1] = kt
            x[b, pos + 2] = vt
            pos += 3

        qk = int(rng.choice(uniq_keys))
        x[b, pos] = QUERY_TAG
        x[b, pos + 1] = qk
        y[b] = kv[qk]
        is_ow[b] = qk == ow_k
        # Distance in steps from the final valid stored value token (pos_val) to QUERY_TAG (pos = L - 2)
        query_dist[b] = pos - last_store_val_pos[qk]

    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
        is_ow,
        query_dist,
        is_store_val_mask,
        is_noise_val_mask,
    )


def generate_mqar_orig_with_mask_meta(
    batch_size: int,
    seq_len: int,
    n_kv: int = 8,
    n_keys: int = 128,
    n_vals: int = 16,
    vocab: int = 2048,
    rng=None,
    device=None,
):
    """
    Exact RNG replica of Round 8.5 `generate_mqar_v2048_stream`, returning intervention masks
    for Review Page 3/06 diagnostic:
      - `x_mask_target`: intermediate answer tokens where `qk_i == qk_final` replaced by neutral filler `250`
      - `x_mask_other`: exact same number of intermediate answer tokens (per sample when available)
        where `qk_i != qk_final` replaced by neutral filler `250`.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    DEF_TAG = vocab - 4
    FILL_TAG = vocab - 3
    INTER_Q = vocab - 2
    FINAL_Q = vocab - 1
    val_offset = n_keys

    n_triplets = (seq_len - 2) // 3
    pad_front = (seq_len - 2) - 3 * n_triplets

    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.zeros((batch_size,), dtype=np.int64)
    inter_events_per_b: list[list[tuple[int, int]]] = [[] for _ in range(batch_size)]

    for b in range(batch_size):
        if pad_front > 0:
            x[b, :pad_front] = rng.integers(200, vocab - 10, size=pad_front)
        uniq_keys = rng.choice(n_keys, size=n_kv - 1, replace=False)
        ow_idx = int(rng.integers(0, n_kv - 1))
        kv_defs = []
        cur_kv = {}
        for idx in range(n_kv - 1):
            k = int(uniq_keys[idx])
            v = int(rng.integers(0, n_vals))
            kv_defs.append((k, v))
            cur_kv[k] = v
        ow_k = int(uniq_keys[ow_idx])
        new_v = (cur_kv[ow_k] + int(rng.integers(1, n_vals))) % n_vals
        ow_pos = int(rng.integers(ow_idx + 1, n_kv))
        kv_defs.insert(ow_pos, (ow_k, new_v))

        max_def_span = max(n_kv, int(0.65 * n_triplets))
        def_slots = sorted(rng.choice(max_def_span, size=n_kv, replace=False).tolist())
        def_map = {s: kv_defs[i] for i, s in enumerate(def_slots)}

        rem_slots = [s for s in range(def_slots[0] + 1, n_triplets) if s not in def_map]
        n_inter = min(len(rem_slots) // 3, max(2, n_triplets // 6))
        inter_slots = set(rng.choice(rem_slots, size=n_inter, replace=False).tolist()) if n_inter > 0 else set()

        live_kv = {}
        pos = pad_front
        for slot in range(n_triplets):
            if slot in def_map:
                k, v = def_map[slot]
                live_kv[k] = v
                x[b, pos] = DEF_TAG
                x[b, pos + 1] = k
                x[b, pos + 2] = val_offset + v
            elif slot in inter_slots and len(live_kv) > 0:
                qk_i = int(rng.choice(list(live_kv.keys())))
                x[b, pos] = INTER_Q
                x[b, pos + 1] = qk_i
                x[b, pos + 2] = val_offset + live_kv[qk_i]
                inter_events_per_b[b].append((pos + 2, qk_i))
            else:
                if rng.random() < 0.65:
                    x[b, pos] = FILL_TAG
                    x[b, pos + 1] = int(rng.integers(0, n_keys))
                    x[b, pos + 2] = val_offset + int(rng.integers(0, n_vals))
                else:
                    x[b, pos : pos + 3] = rng.integers(200, vocab - 10, size=3)
            pos += 3

        qk_final = int(rng.choice(list(live_kv.keys())))
        x[b, pos] = FINAL_Q
        x[b, pos + 1] = qk_final
        y[b] = live_kv[qk_final]

    # Build matched target-masked vs other-masked copies without consuming `rng`!
    mask_rng = np.random.default_rng(1234567 + seq_len)
    x_mask_target = x.copy()
    x_mask_other = x.copy()
    n_target_masked = 0
    n_other_masked = 0
    n_samples_with_target_hint = 0

    for b in range(batch_size):
        q_fin = int(x[b, -1])
        t_pos = [p for (p, k_i) in inter_events_per_b[b] if k_i == q_fin]
        o_pos = [p for (p, k_i) in inter_events_per_b[b] if k_i != q_fin]
        if len(t_pos) > 0:
            n_samples_with_target_hint += 1
        k_match = min(len(t_pos), len(o_pos))
        # Mask ALL target hints in x_mask_target, and also record matched-count subset if len(t_pos) > len(o_pos)
        for p in t_pos:
            x_mask_target[b, p] = 250
            n_target_masked += 1
        if k_match > 0:
            chosen_o = mask_rng.choice(o_pos, size=k_match, replace=False)
            for p in chosen_o:
                x_mask_other[b, p] = 250
                n_other_masked += 1

    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(x_mask_target, dtype=torch.long, device=device),
        torch.tensor(x_mask_other, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
        {
            "samples_with_target_hint": n_samples_with_target_hint,
            "target_tokens_masked": n_target_masked,
            "other_tokens_masked": n_other_masked,
        },
    )


def generate_mqar_nohint_v2048_stream(
    batch_size: int,
    seq_len: int,
    n_kv: int = 8,
    n_keys: int = 128,
    n_vals: int = 16,
    vocab: int = 2048,
    rng=None,
    device=None,
):
    """
    Clean Unhinted Multi-Query Associative Recall (`NoHint_MQAR_V2048`, Review Page 3/06):
      - Selects `qk_final` upfront and STRICTLY EXCLUDES `qk_final` from 100% of intermediate
        `(INTER_Q, q_i, ans_i)` events!
      - Intermediate queries still occur on the other `n_kv - 2` stored keys (keeping stream interference
        and multi-query dynamics intact while guaranteeing ZERO intermediate answer leakage for `qk_final`!).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    DEF_TAG = vocab - 4
    FILL_TAG = vocab - 3
    INTER_Q = vocab - 2
    FINAL_Q = vocab - 1
    val_offset = n_keys

    n_triplets = (seq_len - 2) // 3
    pad_front = (seq_len - 2) - 3 * n_triplets

    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.zeros((batch_size,), dtype=np.int64)
    is_ow = np.zeros((batch_size,), dtype=np.bool_)
    query_dist = np.zeros((batch_size,), dtype=np.int64)
    st_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    ns_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)

    for b in range(batch_size):
        if pad_front > 0:
            x[b, :pad_front] = rng.integers(200, vocab - 10, size=pad_front)
        uniq_keys = rng.choice(n_keys, size=n_kv - 1, replace=False)
        ow_idx = int(rng.integers(0, n_kv - 1))
        kv_defs = []
        cur_kv = {}
        for idx in range(n_kv - 1):
            k = int(uniq_keys[idx])
            v = int(rng.integers(0, n_vals))
            kv_defs.append((k, v))
            cur_kv[k] = v
        ow_k = int(uniq_keys[ow_idx])
        new_v = (cur_kv[ow_k] + int(rng.integers(1, n_vals))) % n_vals
        ow_pos = int(rng.integers(ow_idx + 1, n_kv))
        kv_defs.insert(ow_pos, (ow_k, new_v))
        cur_kv[ow_k] = new_v

        # Choose final queried key BEFORE generating stream so it is NEVER leaked in INTER_Q!
        qk_final = int(rng.choice(uniq_keys))

        max_def_span = max(n_kv, int(0.65 * n_triplets))
        def_slots = sorted(rng.choice(max_def_span, size=n_kv, replace=False).tolist())
        def_map = {s: kv_defs[i] for i, s in enumerate(def_slots)}

        rem_slots = [s for s in range(def_slots[0] + 1, n_triplets) if s not in def_map]
        n_inter = min(len(rem_slots) // 3, max(2, n_triplets // 6))
        inter_slots = set(rng.choice(rem_slots, size=n_inter, replace=False).tolist()) if n_inter > 0 else set()

        live_kv = {}
        last_def_val_pos = {}
        pos = pad_front
        for slot in range(n_triplets):
            if slot in def_map:
                k, v = def_map[slot]
                live_kv[k] = v
                x[b, pos] = DEF_TAG
                x[b, pos + 1] = k
                x[b, pos + 2] = val_offset + v
                st_mask[b, pos + 2] = True
                last_def_val_pos[k] = pos + 2
            else:
                non_target_live = [k for k in live_kv.keys() if k != qk_final]
                if (slot in inter_slots) and len(non_target_live) > 0:
                    qk_i = int(rng.choice(non_target_live))
                    assert qk_i != qk_final
                    x[b, pos] = INTER_Q
                    x[b, pos + 1] = qk_i
                    x[b, pos + 2] = val_offset + live_kv[qk_i]
                else:
                    if rng.random() < 0.65:
                        x[b, pos] = FILL_TAG
                        x[b, pos + 1] = int(rng.integers(0, n_keys))
                        x[b, pos + 2] = val_offset + int(rng.integers(0, n_vals))
                        ns_mask[b, pos + 2] = True
                    else:
                        x[b, pos : pos + 3] = rng.integers(200, vocab - 10, size=3)
            pos += 3

        x[b, pos] = FINAL_Q
        x[b, pos + 1] = qk_final
        y[b] = cur_kv[qk_final]
        is_ow[b] = qk_final == ow_k
        query_dist[b] = pos - last_def_val_pos[qk_final]

    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
        is_ow,
        query_dist,
        st_mask,
        ns_mask,
    )


DISTANCE_BINS = (
    ("d_001_064", 1, 64),
    ("d_065_180", 65, 180),
    ("d_181_360", 181, 360),
    ("d_361_820", 361, 820),
)


def summarize_distance_bins(correct_arr: np.ndarray, ow_arr: np.ndarray, dist_arr: np.ndarray) -> dict:
    out = {}
    for bname, lo, hi in DISTANCE_BINS:
        m = (dist_arr >= lo) & (dist_arr <= hi)
        n = int(m.sum())
        if n == 0:
            out[bname] = {"n": 0, "acc": None, "n_ow": 0, "ow_acc": None}
        else:
            m_ow = m & ow_arr
            n_ow = int(m_ow.sum())
            out[bname] = {
                "n": n,
                "acc": round(float(correct_arr[m].mean()), 4),
                "n_ow": n_ow,
                "ow_acc": round(float(correct_arr[m_ow].mean()), 4) if n_ow > 0 else None,
            }
    return out


def compute_fp64_key_and_gate_dissection(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
    """
    Review Page 2/06, Page 6/06 (green box), and Page 12/14 (`1 키의 기여도를 직접 측정한다`):
      - Clones `model` in FP64 without mutating training state.
      - Computes exact BPTT reference gradients on `fw_Wk, fw_Wv, fw_Weta, fw_Wgam`.
      - Decomposes exact BPTT key gradient by write timestep `t in [0..L-2]` using per-step FP64
        autograd leaf proxies `Wk_t`, measuring:
          * `recent64_sq_norm_share` (Page 2/06 metric: fraction of sum_t ||g_t||^2 in last 64 steps)
          * `g_bp_recent64` and `g_bp_distant_gt64` (exact distant-only BPTT key gradient!)
      - Evaluates `model.local_grads_for_verify` under BOTH:
          * `inspect_setting`: `beta = 0.001, t_inf = 140`
          * `train_setting`  : `beta = 0.020, t_inf = 28`
        reporting BOTH `cosine` AND `rel_l2_err` (plus alignment with `g_bp_distant_gt64`).
    """
    import copy

    m64 = copy.deepcopy(model).double()
    device = x.device
    m64.to(device)
    m64.zero_grad(set_to_none=True)

    # 1. Standard full BPTT reference gradients
    lg_bp = m64.forward_bptt(x, mask_last_only=True)
    F.cross_entropy(lg_bp, y).backward()
    g_bp = {n: p.grad.detach().clone() for n, p in m64.named_parameters() if p.requires_grad and p.grad is not None}
    m64.zero_grad(set_to_none=True)

    # 2. Per-timestep exact autograd key-write decomposition (Wk_step[t] for t = 0 .. L-2)
    B, L = x.shape
    wk_base = m64.fw_Wk.detach()
    wk_steps = [wk_base.clone().requires_grad_(True) for _ in range(max(1, L - 1))]
    h1 = torch.zeros(B, m64.d1, device=device, dtype=torch.float64)
    h2 = torch.zeros(B, m64.d2, device=device, dtype=torch.float64)
    S = torch.zeros(B, m64.fw_heads, m64.fw_dim, m64.fw_dim, device=device, dtype=torch.float64)
    u_last = None
    for t in range(L):
        tok = x[:, t]
        e_tok = m64.sensory_code[tok]
        h1_prev = h1
        a1 = torch.sigmoid(e_tok @ m64.t1_Wa + m64.t1_ba)
        u1 = torch.tanh(e_tok @ m64.t1_Wu + m64.t1_bu)
        h1 = a1 * h1_prev + (1.0 - a1) * u1
        a2 = torch.sigmoid(h1 @ m64.t2_Wa + m64.t2_ba)
        u2 = torch.tanh(h1 @ m64.t2_Wu + m64.t2_bu)
        h2 = a2 * h2 + (1.0 - a2) * u2
        h1_f = h1[:, : m64.d_fast]
        q = torch.tanh((h1_f @ m64.fw_Wq.T).view(B, m64.fw_heads, m64.fw_dim)) * m64.inv_sqrt_d
        r = torch.einsum("bhij,bhj->bhi", S, q).reshape(B, m64.d_fw)
        if t == L - 1:
            u_last = torch.cat([h1, h2, r], dim=-1)
        else:
            h1_fp = h1_prev[:, : m64.d_fast]
            k = torch.tanh((h1_fp @ wk_steps[t].T).view(B, m64.fw_heads, m64.fw_dim)) * m64.inv_sqrt_d
            v = (h1_f @ m64.fw_Wv.T).view(B, m64.fw_heads, m64.fw_dim)
            if m64.gate_mode == "context":
                z_eta, z_gam = m64._ctx_z_eta_gam(h1_prev)
                eta = torch.sigmoid(z_eta @ m64.fw_Weta.T).view(B, m64.fw_heads, 1, 1)
                gam = torch.sigmoid(z_gam @ m64.fw_Wgam.T).view(B, m64.fw_heads, 1, 1)
            else:
                eta = torch.sigmoid(m64.fw_Weta[tok] + m64.fw_beta_eta).view(B, m64.fw_heads, 1, 1)
                gam = torch.sigmoid(m64.fw_Wgam[tok] + m64.fw_beta_gam).view(B, m64.fw_heads, 1, 1)
            old_v = torch.einsum("bhij,bhj->bhi", S, k)
            S = gam * S + eta * torch.einsum("bhi,bhj->bhij", v - old_v, k)
    lg_step, _ = m64.spatial.forward_exact(u_last)
    loss_step = F.cross_entropy(lg_step, y)
    step_grads = torch.autograd.grad(loss_step, wk_steps, retain_graph=False, allow_unused=True)
    m64.zero_grad(set_to_none=True)

    n_writes = L - 1
    cut_recent = max(0, n_writes - 64)
    sq_recent, sq_dist = 0.0, 0.0
    g_wk_recent64 = torch.zeros_like(wk_base)
    g_wk_distant = torch.zeros_like(wk_base)
    for t_idx, gt in enumerate(step_grads):
        if gt is None:
            continue
        gn2 = float(gt.pow(2).sum())
        if t_idx >= cut_recent:
            sq_recent += gn2
            g_wk_recent64.add_(gt.detach())
        else:
            sq_dist += gn2
            g_wk_distant.add_(gt.detach())
    tot_sq = max(sq_recent + sq_dist, 1e-30)
    # Recombination sanity check (Review Page 2/06 footnote: relative diff < 1e-12)
    g_wk_sum = g_wk_recent64 + g_wk_distant
    if "fw_Wk" in g_bp:
        recomb_rel_diff = float((g_wk_sum - g_bp["fw_Wk"]).norm() / g_bp["fw_Wk"].norm().clamp_min(1e-30))
    else:
        recomb_rel_diff = 0.0

    # 3. Evaluate local gradients under BOTH `inspect` (beta=0.001, 140) and `train` (beta=0.02, 28)
    settings_out = {}
    for s_name, b_val, t_val in (("inspect_b0001_t140", 0.001, 140), ("train_b0020_t28", 0.02, 28)):
        m64.spatial.beta = b_val
        m64.spatial.t_inf = t_val
        with forbid_autograd():
            g_loc = m64.local_grads_for_verify(x, y, mask_last_only=True)
        assert_no_populated_grads(m64)
        tracked = {}
        for pname in ("fw_Wk", "fw_Wv", "fw_Weta", "fw_Wgam", "t1_Wu", "t2_Wu", "spatial.W.0"):
            if pname in g_bp and pname in g_loc:
                tracked[pname] = compare_grad_pair(g_loc[pname], g_bp[pname])
        if "fw_Wk" in g_loc and n_writes > 64 and float(g_wk_distant.norm()) > 1e-15:
            tracked["fw_Wk_vs_distant_gt64"] = compare_grad_pair(g_loc["fw_Wk"], g_wk_distant)
            tracked["fw_Wk_vs_recent_le64"] = compare_grad_pair(g_loc["fw_Wk"], g_wk_recent64)
        settings_out[s_name] = tracked

    return {
        "seq_len": L,
        "recent64_sq_norm_share": round(sq_recent / tot_sq, 6),
        "distant_gt64_sq_norm_share": round(sq_dist / tot_sq, 6),
        "bptt_step_recomb_rel_diff": recomb_rel_diff,
        "settings": settings_out,
    }


# ===========================================================================
# 3. Fair Baselines, Solver Adapter, State Ledger & Corpus Evaluation Helpers
# ===========================================================================
class FairH1DeltaNetPCRLS(nn.Module):
    """Isolated RLS memory-write baseline (Review Page 6/06: query readout trained via autograd)."""

    def __init__(self, vocab: int = 512, outputs: int = 16, d1: int = 78, d_fw: int = 32, width: int = 168, eps: float = 0.05):
        super().__init__()
        self.vocab, self.outputs, self.d1, self.d, self.eps = vocab, outputs, d1, d_fw, eps
        d_emb = 64
        emb = torch.randn(vocab, d_emb)
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_k, _ = torch.linalg.qr(torch.randn(d_emb, d_emb))
        emb[: min(vocab, d_emb)] = q_k[: min(vocab, d_emb)]
        self.register_buffer("sensory", emb * math.sqrt(d_emb))
        self.W_enc = nn.Parameter(torch.randn(d_emb, d_fw) / math.sqrt(d_emb))
        self.t1_Wa = nn.Parameter(torch.randn(d_emb, d1) * (0.35 / math.sqrt(d_emb)))
        self.t1_ba = nn.Parameter(torch.linspace(-2.5, 2.0, d1))
        self.t1_Wu = nn.Parameter(torch.randn(d_emb, d1) * (0.8 / math.sqrt(d_emb)))
        self.t1_bu = nn.Parameter(torch.zeros(d1))
        self.W_ctx = nn.Parameter(torch.randn(d_fw, d1) * (0.20 / math.sqrt(d1)))
        self.W_k = nn.Parameter(torch.eye(d_fw) + torch.randn(d_fw, d_fw) * (0.1 / math.sqrt(d_fw)))
        self.ln = nn.LayerNorm(d_fw)
        self.readout = nn.Sequential(
            nn.Linear(d_fw + d1, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, outputs)
        )

    def forward_query_alg1(self, x: torch.Tensor):
        B, L = x.shape
        device, dtype = x.device, self.W_enc.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        h1_hist = []
        e_seq = self.sensory[x]
        for t in range(L):
            et = e_seq[:, t]
            a1 = torch.sigmoid(et @ self.t1_Wa + self.t1_ba)
            u1 = torch.tanh(et @ self.t1_Wu + self.t1_bu)
            h1 = a1 * h1 + (1.0 - a1) * u1
            h1_hist.append(h1)
        with torch.no_grad():
            S = torch.zeros(B, self.d, self.d, device=device, dtype=dtype)
            eye = torch.eye(self.d, device=device, dtype=dtype).unsqueeze(0)
            C = eye.expand(B, -1, -1).clone() * self.eps
            for t in range(1, L - 2):
                ctx_prev = h1_hist[t - 2].detach() if t >= 2 else torch.zeros_like(h1)
                k_emb = (e_seq[:, t - 1].detach() @ self.W_enc.detach()) + ctx_prev @ self.W_ctx.detach().T
                k_t = k_emb @ self.W_k.detach().T
                k_t = k_t / k_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                v_t = e_seq[:, t].detach() @ self.W_enc.detach()
                C = C + torch.einsum("bi,bj->bij", k_t, k_t)
                pk = torch.linalg.solve(C, k_t.unsqueeze(-1)).squeeze(-1)
                r_t = v_t - torch.bmm(S, k_t.unsqueeze(-1)).squeeze(-1)
                S = S + torch.einsum("bi,bj->bij", r_t, pk)
        q_ctx = h1_hist[L - 2]
        q_emb = (e_seq[:, L - 1] @ self.W_enc) + q_ctx @ self.W_ctx.T
        q = q_emb @ self.W_k.T
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v_pred = self.ln(torch.bmm(S, q.unsqueeze(-1)).squeeze(-1))
        return self.readout(torch.cat([v_pred, q_ctx], dim=-1))


def load_solver_module(solver_path: Path):
    if not solver_path.exists():
        raise FileNotFoundError(f"Solver file not found: {solver_path}")
    spec = importlib.util.spec_from_file_location("solver_r9", str(solver_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["solver_r9"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_recall_solver"):
        raise RuntimeError(f"{solver_path.name} missing `build_recall_solver`")
    if not (hasattr(mod, "build_unified_lm_solver") or hasattr(mod, "build_lm_solver")):
        raise RuntimeError(f"{solver_path.name} missing `build_unified_lm_solver` / `build_lm_solver`")
    return mod


def call_build_lm(solver_mod, **kwargs) -> nn.Module:
    fn = getattr(solver_mod, "build_unified_lm_solver", None) or getattr(solver_mod, "build_lm_solver")
    sig = inspect.signature(fn)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def call_build_recall(solver_mod, **kwargs) -> nn.Module:
    fn = solver_mod.build_recall_solver
    sig = inspect.signature(fn)
    for req in ("key_mode",):
        if req in kwargs and req not in sig.parameters:
            raise RuntimeError(f"Solver `build_recall_solver` MUST accept `{req}` per ROUND9_SOLVER_SPEC.md!")
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def inspect_state_ledger(solver: nn.Module, fast_weight_budget: int = 1024) -> dict:
    st = solver.init_stream_state(1)
    if not isinstance(st, dict) or "S" not in st:
        raise RuntimeError("`init_stream_state(1)` must return a dict containing `'S'`")
    fw_scalars = int(st["S"].numel())
    if fw_scalars > fast_weight_budget:
        raise RuntimeError(f"DISQUALIFIED: Fast-weight 'S' has {fw_scalars} scalars > budget {fast_weight_budget}!")
    aux_scalars, rec_scalars = 0, 0
    breakdown = {}
    for k, v in st.items():
        if not torch.is_tensor(v):
            continue
        n = int(v.numel())
        breakdown[k] = n
        if k == "S":
            continue
        elif k in ("h1", "h2"):
            rec_scalars += n
        else:
            aux_scalars += n
    tot = fw_scalars + rec_scalars + aux_scalars
    return {
        "fast_weight_scalars_per_sample": fw_scalars,
        "recurrent_hidden_scalars_per_sample": rec_scalars,
        "aux_trace_and_buffer_scalars_per_sample": aux_scalars,
        "total_state_scalars_per_sample": tot,
        "trace_to_fastweight_area_ratio": round(aux_scalars / max(1, fw_scalars), 4),
        "total_onchip_state_bytes_fp32": int(tot * 4),
        "cap_area_mm2_single_ended_100fF_1fF_per_um2": round(tot * 100.0 * 1e-6, 4),
        "cap_area_mm2_differential_100fF_1fF_per_um2": round(2.0 * tot * 100.0 * 1e-6, 4),
        "state_tensor_breakdown": breakdown,
    }


def resolve_corpus_split_path(data_dir: Path, corpus: str, split: str) -> Path:
    if corpus == "tinyshakespeare":
        if split == "train":
            return data_dir / "lm_train.npy"
        elif split in ("val", "test"):
            return data_dir / "lm_val.npy"
    elif corpus == "ptb":
        if split == "train":
            return data_dir / "ptb_train.npy"
        elif split == "val":
            return data_dir / "ptb_val.npy"
        elif split == "test":
            return data_dir / "ptb_test.npy"
    elif corpus == "ptb_full":
        if split == "train":
            return data_dir / "ptb_train_full.npy"
        elif split == "val":
            return data_dir / "ptb_val_full.npy"
        elif split == "test":
            return data_dir / "ptb_test_full.npy"
    raise ValueError(f"Unknown corpus/split: {corpus}/{split}")


def load_corpus_split(data_dir: Path, corpus: str, split: str, length: int = 64):
    p = resolve_corpus_split_path(data_dir, corpus, split)
    a = np.load(p, mmap_mode="r")
    return a, (len(a) - 1) // length


def get_lm_batch(a, indices, length: int, device: torch.device):
    starts = np.asarray(indices)[:, None] * length
    offsets = np.arange(length)[None, :]
    return (
        torch.tensor(np.asarray(a[starts + offsets], dtype=np.int64), device=device),
        torch.tensor(np.asarray(a[starts + offsets + 1], dtype=np.int64), device=device),
    )


@torch.no_grad()
def eval_lm_with_char_histogram(
    model: nn.Module,
    data_dir: Path,
    corpus: str,
    split: str,
    device: torch.device,
    noise_injector: AnalogNoiseInjector | None = None,
    chunk_len: int = 64,
    smoke: bool = False,
) -> dict:
    """
    Evaluates CE, BPC, Accuracy AND full 256-byte predicted character distribution
    (catching the `14.90%` space-collapse mode noted on Review Page 4/06 & Page 6/14!).
    """
    a, count = load_corpus_split(data_dir, corpus, split, chunk_len)
    if smoke:
        count = min(count, 16)
    ls, c, t = 0.0, 0, 0
    hist = np.zeros(256, dtype=np.int64)
    gt_space = 0
    for st in range(0, count, 16):
        x, y = get_lm_batch(a, np.arange(st, min(st + 16, count)), chunk_len, device)
        if noise_injector is not None and hasattr(model, "forward_noisy"):
            lg = model.forward_noisy(x, noise_injector=noise_injector)
        else:
            lg = model.forward_bptt(x, mask_last_only=False)
        ls += float(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="sum"))
        preds = lg.argmax(-1)
        c += int((preds == y).sum())
        t += int(y.numel())
        p_np = preds.reshape(-1).cpu().numpy()
        hist += np.bincount(p_np, minlength=256)
        gt_space += int((y == 32).sum())

    ce = ls / max(1, t)
    bpc = ce / math.log(2.0)
    top_char = int(hist.argmax())
    probs = hist[hist > 0] / max(1, t)
    pred_ent_bits = float(-(probs * np.log2(probs)).sum())
    return {
        "ce": round(ce, 6),
        "bpc": round(bpc, 6),
        "acc": round(c / max(1, t), 6),
        "total_eval_chars": t,
        "gt_space_ratio": round(gt_space / max(1, t), 6),
        "pred_space_ratio": round(int(hist[32]) / max(1, t), 6),
        "top1_pred_byte": top_char,
        "top1_pred_char": repr(chr(top_char)) if 32 <= top_char < 127 else f"0x{top_char:02x}",
        "top1_pred_ratio": round(int(hist[top_char]) / max(1, t), 6),
        "unique_pred_chars": int((hist > 0).sum()),
        "pred_char_entropy_bits": round(pred_ent_bits, 4),
    }


# ===========================================================================
# 4. Atomic Job Manifest Builder (Suites R9-01, R9-02, R9-03, R9-04)
# ===========================================================================
def build_job_manifest(smoke: bool = False) -> list[dict]:
    seeds_5 = (7,) if smoke else FIVE_SEEDS
    jobs: list[dict] = []

    def add(job_id: str, suite: str, kind: str, cost: float, cfg: dict):
        jobs.append({"job_id": job_id, "suite": suite, "kind": kind, "cost": cost, "cfg": cfg})

    # -----------------------------------------------------------------------
    # [R9-01] Unhinted Long-Horizon Recall, Key-Window vs M_k, & Multi-Stage FP64 Gradients
    # -----------------------------------------------------------------------
    for mode in ("full", "no_gate_trace") if not smoke else ("full",):
        for s in seeds_5:
            add(f"R9_01A_mqar_mask__{mode}__s{s}", "R9_01", "r9_01a_mqar_mask", 45.0, {"mode": mode, "seed": s})

    r9_01_arms = [
        ("Frozen_Key", "solver_local", {"mode": "full", "key_mode": "frozen_ortho"}),
        ("Key_1Step", "solver_local", {"mode": "full", "key_mode": "1step"}),
        ("Key_Recent4", "solver_local", {"mode": "full", "key_mode": "recent_4"}),
        ("Key_Recent16", "solver_local", {"mode": "full", "key_mode": "recent_16"}),
        ("SongRyeon_Mk", "solver_local", {"mode": "full", "key_mode": "key_trace"}),
        ("NoGateTrace_Mk", "solver_local", {"mode": "no_gate_trace", "key_mode": "key_trace"}),
        ("Fair_RLS_Isolated", "fair_rls", {"mode": "full", "key_mode": "frozen_ortho"}),
        ("Full_BPTT_Oracle", "solver_bptt", {"mode": "full", "key_mode": "key_trace"}),
    ]
    if smoke:
        r9_01_arms = [
            ("Frozen_Key", "solver_local", {"mode": "full", "key_mode": "frozen_ortho"}),
            ("Key_Recent4", "solver_local", {"mode": "full", "key_mode": "recent_4"}),
            ("Key_Recent16", "solver_local", {"mode": "full", "key_mode": "recent_16"}),
            ("SongRyeon_Mk", "solver_local", {"mode": "full", "key_mode": "key_trace"}),
            ("Full_BPTT_Oracle", "solver_bptt", {"mode": "full", "key_mode": "key_trace"}),
        ]

    for arm_name, m_kind, extra in r9_01_arms:
        for s in seeds_5:
            add(
                f"R9_01B_mqar_nohint__{arm_name}__s{s}",
                "R9_01",
                "r9_01_long_recall",
                42.0,
                {
                    "task": "mqar_nohint_v2048",
                    "arm": arm_name,
                    "model_kind": m_kind,
                    "record_grad_stages": False,
                    "seed": s,
                    **extra,
                },
            )
            do_grads = (m_kind == "solver_local")
            add(
                f"R9_01C_overloaded_long__{arm_name}__s{s}",
                "R9_01",
                "r9_01_long_recall",
                75.0 if do_grads else 40.0,
                {
                    "task": "overloaded_shared64",
                    "arm": arm_name,
                    "model_kind": m_kind,
                    "record_grad_stages": do_grads,
                    "seed": s,
                    **extra,
                },
            )

    add("R9_01D_memory_scaling_recall_vs_lm", "R9_01", "r9_01d_memory_scaling", 30.0, {})

    # -----------------------------------------------------------------------
    # [R9-02] Causal Dissection of State-Noise Robustness (TinyShakespeare 1.91M)
    #   - 02A: 1.0% -> 2.0% transition cliff fine sweep (5 seeds, baseline_24 vs frontier_2x24)
    #   - 02B: Full 2x2x2x2 = 16 factorial at EQUAL 48 total ticks x {0%, 2%} x 5 seeds
    #   - 02C: Chip mismatch device_seed resampling (5 distinct device seeds at 2% noise)
    # -----------------------------------------------------------------------
    cliff_sigmas = (0.015,) if smoke else (0.0, 0.01, 0.0125, 0.015, 0.0175, 0.02)
    for sig in cliff_sigmas:
        stag = f"n{int(round(sig * 10000)):04d}bp"
        for preset_lbl, acfg in (
            (
                "OrigBaseline_Std_1P24_b002_Adam",
                {"use_bregman": False, "centered_2phase": False, "beta": 0.02, "optimizer": "adam", "t_inf": 24, "rc_avg_window": 12},
            ),
            (
                "OrigFrontier_Breg_2P24_b020_Lion",
                {"use_bregman": True, "centered_2phase": True, "beta": 0.20, "optimizer": "lion", "t_inf": 24, "rc_avg_window": 12},
            ),
        ):
            # Avoid duplicating {0.0, 0.02} of OrigFrontier_Breg_2P24_b020_Lion which is also cell (True,True,0.20,lion) in 02B!
            if (not smoke) and preset_lbl.startswith("OrigFrontier") and sig in (0.0, 0.02):
                continue
            for s in seeds_5:
                add(
                    f"R9_02A_cliff__{preset_lbl}__{stag}__s{s}",
                    "R9_02",
                    "r9_02_lm_noise_causal",
                    130.0,
                    {
                        "sub": "02A_cliff",
                        "cell_id": preset_lbl,
                        "analog_cfg": acfg,
                        "noise_sigma": sig,
                        "asym_sigma": 0.10,
                        "train_seed": s,
                        "device_seed": 1000 + s,
                        "noise_seed": 9000 + s * 37 + int(round(sig * 10000)),
                    },
                )

    fact_losses = (False, True)
    fact_phases = (False, True) if not smoke else (False, True)
    fact_betas = (0.02, 0.20) if not smoke else (0.20,)
    fact_opts = ("adam", "lion") if not smoke else ("lion",)
    fact_noises = (0.0, 0.02) if not smoke else (0.02,)

    for use_breg in fact_losses:
        for is_2p in fact_phases:
            t_inf_eq48 = 24 if is_2p else 48  # STRICTLY EQUAL 48 TOTAL SETTLING TICKS!
            for beta_v in fact_betas:
                for opt_v in fact_opts:
                    l_tag = "Breg" if use_breg else "Std"
                    p_tag = "2Px24" if is_2p else "1Px48"
                    b_tag = "b020" if beta_v > 0.05 else "b002"
                    o_tag = "Lion" if opt_v == "lion" else "Adam"
                    cell_id = f"{l_tag}_{p_tag}_{b_tag}_{o_tag}"
                    for sig in fact_noises:
                        stag = f"n{int(round(sig * 10000)):04d}bp"
                        for s in seeds_5:
                            add(
                                f"R9_02B_fact16__{cell_id}__{stag}__s{s}",
                                "R9_02",
                                "r9_02_lm_noise_causal",
                                138.0,
                                {
                                    "sub": "02B_factorial16_eq48",
                                    "cell_id": cell_id,
                                    "factors": {
                                        "loss": l_tag,
                                        "phase": p_tag,
                                        "beta": beta_v,
                                        "optimizer": opt_v,
                                        "total_ticks": 48,
                                    },
                                    "analog_cfg": {
                                        "use_bregman": use_breg,
                                        "centered_2phase": is_2p,
                                        "beta": beta_v,
                                        "optimizer": opt_v,
                                        "t_inf": t_inf_eq48,
                                        "rc_avg_window": 12,
                                    },
                                    "noise_sigma": sig,
                                    "asym_sigma": 0.10,
                                    "train_seed": s,
                                    "device_seed": 1000 + s,
                                    "noise_seed": 7000 + s * 53 + (200 if sig > 0 else 0),
                                },
                            )

    dev_seeds = (101,) if smoke else (101, 202, 303, 404, 505)
    for c_lbl, is_2p, use_breg, opt_v, b_v in (
        ("Std_1Px48_b002_Adam", False, False, "adam", 0.02),
        ("Breg_1Px48_b020_Lion", False, True, "lion", 0.20),
        ("Breg_2Px24_b020_Lion", True, True, "lion", 0.20),
    ):
        for dseed in dev_seeds:
            add(
                f"R9_02C_chipdev__{c_lbl}__dev{dseed}",
                "R9_02",
                "r9_02_lm_noise_causal",
                138.0,
                {
                    "sub": "02C_chip_resample",
                    "cell_id": c_lbl,
                    "analog_cfg": {
                        "use_bregman": use_breg,
                        "centered_2phase": is_2p,
                        "beta": b_v,
                        "optimizer": opt_v,
                        "t_inf": 24 if is_2p else 48,
                        "rc_avg_window": 12,
                    },
                    "noise_sigma": 0.02,
                    "asym_sigma": 0.10,
                    "train_seed": 7,
                    "device_seed": dseed,
                    "noise_seed": 5000 + dseed,
                },
            )

    # -----------------------------------------------------------------------
    # [R9-03] Analog Trace-Cell Waveform Export & Mixed-Signal Trace Error Injection
    # -----------------------------------------------------------------------
    add("R9_03A_spice_waveform_and_retention_export", "R9_03", "r9_03a_waveform_export", 90.0, {})

    # 03B-1: Progressive mixed-signal trace replacement at realistic 100 fF & 414 fF cell specs
    scopes_prog = ("e1_Wa_only", "all_traces") if smoke else (
        "none",
        "e1_Wa_only",
        "e1_all",
        "e1_plus_Z",
        "e1_Z_gates",
        "all_traces",
    )
    for cap_v in (100.0, 414.0) if not smoke else (100.0,):
        for sc in scopes_prog:
            if sc == "none" and cap_v != 100.0:
                continue
            for s in seeds_5:
                add(
                    f"R9_03B1_prog__C{int(cap_v)}fF__{sc}__s{s}",
                    "R9_03",
                    "r9_03b_trace_cell_error",
                    36.0,
                    {
                        "sub": "03B1_progressive_mixed_signal",
                        "label": f"Prog_C{int(cap_v)}fF_{sc}",
                        "scope": sc,
                        "cap_ff": cap_v,
                        "enable_thermal": (sc != "none"),
                        "a_min_floor": 0.02 if sc != "none" else 0.0,  # 38.4 kOhm @ 100fF, 15ns
                        "gain_mismatch_sigma": 0.02 if sc != "none" else 0.0,
                        "offset_mv_sigma": 0.10 if sc != "none" else 0.0,  # 0.1 mV single-cycle budget (Page 5/06 & 10/14)
                        "leak_mv_per_step": 0.01 if sc != "none" else 0.0,
                        "v_sat_mv": 500.0,
                        "seed": s,
                        "device_seed": 2000 + s,
                    },
                )

    # 03B-2: Single non-ideality isolation across e1_Wa_only and all_traces
    iso_specs = [
        ("ThermalOnly_1fF", "all_traces", 1.0, True, 0.0, 0.0, 0.0, 0.0),
        ("ThermalOnly_10fF", "all_traces", 10.0, True, 0.0, 0.0, 0.0, 0.0),
        ("ThermalOnly_100fF", "all_traces", 100.0, True, 0.0, 0.0, 0.0, 0.0),
        ("ThermalOnly_414fF", "all_traces", 414.0, True, 0.0, 0.0, 0.0, 0.0),
        ("ThermalOnly_1000fF", "all_traces", 1000.0, True, 0.0, 0.0, 0.0, 0.0),
        ("RminFloor_a002_38kOhm", "e1_Wa_only", 100.0, False, 0.02, 0.0, 0.0, 0.0),
        ("RminFloor_a005_51kOhm", "e1_Wa_only", 100.0, False, 0.052, 0.0, 0.0, 0.0),
        ("RminFloor_a010_65kOhm", "e1_Wa_only", 100.0, False, 0.10, 0.0, 0.0, 0.0),
        ("RminFloor_a025_108kOhm", "e1_Wa_only", 100.0, False, 0.25, 0.0, 0.0, 0.0),
        ("OffsetOnly_0p1mV", "all_traces", 100.0, False, 0.0, 0.0, 0.10, 0.0),
        ("OffsetOnly_0p5mV", "all_traces", 100.0, False, 0.0, 0.0, 0.50, 0.0),
        ("OffsetOnly_2p0mV", "all_traces", 100.0, False, 0.0, 0.0, 2.00, 0.0),
        ("LeakOnly_0p1mV_10us", "all_traces", 100.0, False, 0.0, 0.0, 0.0, 0.10),
        ("LeakOnly_0p5mV_50us", "all_traces", 100.0, False, 0.0, 0.0, 0.0, 0.50),
    ]
    if smoke:
        iso_specs = iso_specs[:2] + iso_specs[7:8]
    for lbl, sc, cap_v, th, amin, gsig, off_mv, lk_mv in iso_specs:
        for s in seeds_5:
            add(
                f"R9_03B2_iso__{lbl}__s{s}",
                "R9_03",
                "r9_03b_trace_cell_error",
                36.0,
                {
                    "sub": "03B2_single_error_isolation",
                    "label": lbl,
                    "scope": sc,
                    "cap_ff": cap_v,
                    "enable_thermal": th,
                    "a_min_floor": amin,
                    "gain_mismatch_sigma": gsig,
                    "offset_mv_sigma": off_mv,
                    "leak_mv_per_step": lk_mv,
                    "v_sat_mv": 500.0,
                    "seed": s,
                    "device_seed": 2000 + s,
                },
            )

    # -----------------------------------------------------------------------
    # [R9-04] Held-Out Test Split Equal-Budget Val Tuning + Multi-Epoch + B1 Rank & INT4 SR
    # -----------------------------------------------------------------------
    for corp, n_ep in (("ptb", 3), ("ptb_full", 1)) if not smoke else (("ptb", 1),):
        for tr_kind in ("local", "bptt_matched_clip"):
            for s in seeds_5:
                add(
                    f"R9_04A_heldout__{corp}_{n_ep}ep__{tr_kind}__s{s}",
                    "R9_04",
                    "r9_04a_heldout_lm",
                    310.0 if (corp == "ptb_full" or n_ep > 1) else 120.0,
                    {"corpus": corp, "epochs": n_ep, "train_kind": tr_kind, "seed": s},
                )

    for b1_arm in ("full_online", "no_lateral_online", "bptt_online_chunk") if not smoke else ("full_online", "no_lateral_online"):
        for s in (7, 8, 9) if not smoke else (7,):
            add(
                f"R9_04B1_b1_effrank__{b1_arm}__s{s}",
                "R9_04",
                "r9_04b1_b1_effrank",
                45.0,
                {"corpus": "ptb", "variant": b1_arm, "seed": s},
            )

    for q_lbl, prec, is_sr in (
        ("INT4_Deterministic", "INT4", False),
        ("INT4_StochasticRounding", "INT4", True),
        ("INT8_Deterministic", "INT8", False),
    ) if not smoke else (("INT4_Deterministic", "INT4", False), ("INT4_StochasticRounding", "INT4", True)):
        for s in seeds_5:
            add(
                f"R9_04B2_quant_sr__{q_lbl}__s{s}",
                "R9_04",
                "r9_04b2_quant_sr",
                36.0,
                {"label": q_lbl, "precision": prec, "stochastic": is_sr, "seed": s},
            )

    return jobs


# ===========================================================================
# 5. Atomic Job Executors (R9-01 .. R9-04)
# ===========================================================================
def verify_identical_recall_init(solver_mod, vocab: int, outputs: int, seed: int, key_mode: str, device: torch.device):
    if key_mode == "key_trace":
        return
    m_ref = call_build_recall(
        solver_mod, vocab=vocab, outputs=outputs, fast_weight_budget=1024, mode="full", key_mode="key_trace", seed=seed, device=device
    )
    m_cur = call_build_recall(
        solver_mod, vocab=vocab, outputs=outputs, fast_weight_budget=1024, mode="full", key_mode=key_mode, seed=seed, device=device
    )
    sd_ref = dict(m_ref.named_parameters())
    for n, p in m_cur.named_parameters():
        if n in sd_ref:
            diff = float((p.detach() - sd_ref[n].detach()).abs().max())
            if diff > 1e-7:
                raise RuntimeError(
                    f"DISQUALIFIED: Initial tensor `{n}` differs by {diff:.3e} between key_trace and {key_mode}!"
                )


def exec_r9_01a_mqar_mask(solver_mod, cfg: dict, device: torch.device, physical_gpu: int, smoke: bool) -> dict:
    seed = int(cfg["seed"])
    mode = cfg["mode"]
    n_steps = 20 if smoke else 900
    n_eval_batches = 2 if smoke else 12
    tr_levels = (64, 128) if smoke else (64, 128, 256)
    ev_levels = (64, 256) if smoke else (64, 128, 256, 512)

    m = call_build_recall(
        solver_mod, vocab=2048, outputs=16, fast_weight_budget=1024, mode=mode, key_mode="key_trace", seed=seed, device=device
    ).to(device)
    rng_tr = np.random.default_rng(seed)
    t0 = time.monotonic()
    for step in range(n_steps):
        if step % 300 == 0:
            thermal_guard(physical_gpu)
        lv = int(rng_tr.choice(tr_levels))
        xb, _, _, yb, _ = generate_mqar_orig_with_mask_meta(32, lv, rng=rng_tr, device=device)
        with forbid_autograd():
            m.local_train_step(xb, yb)
        assert_no_populated_grads(m)

    out_levels = {}
    with torch.no_grad():
        for lv in ev_levels:
            rng_ev = np.random.default_rng(7000 + lv + seed * 131)
            c_un, c_mt, c_mo, tot = 0, 0, 0, 0
            hint_samples, t_masked, o_masked = 0, 0, 0
            for _ in range(n_eval_batches):
                x_un, x_mt, x_mo, yb, meta = generate_mqar_orig_with_mask_meta(32, lv, rng=rng_ev, device=device)
                yn = yb.cpu().numpy()
                c_un += int((m.forward_bptt(x_un, mask_last_only=True).argmax(-1).cpu().numpy() == yn).sum())
                c_mt += int((m.forward_bptt(x_mt, mask_last_only=True).argmax(-1).cpu().numpy() == yn).sum())
                c_mo += int((m.forward_bptt(x_mo, mask_last_only=True).argmax(-1).cpu().numpy() == yn).sum())
                tot += len(yn)
                hint_samples += meta["samples_with_target_hint"]
                t_masked += meta["target_tokens_masked"]
                o_masked += meta["other_tokens_masked"]
            out_levels[f"L{lv}"] = {
                "acc_unmasked": round(c_un / max(1, tot), 4),
                "acc_mask_final_key_inter_ans": round(c_mt / max(1, tot), 4),
                "acc_mask_other_key_inter_ans_matched": round(c_mo / max(1, tot), 4),
                "drop_from_target_mask": round((c_un - c_mt) / max(1, tot), 4),
                "drop_from_other_mask": round((c_un - c_mo) / max(1, tot), 4),
                "target_hint_sample_rate": round(hint_samples / max(1, tot), 4),
                "target_tokens_masked": t_masked,
                "other_tokens_masked": o_masked,
            }
    return {"mode": mode, "seed": seed, "wall_s": round(time.monotonic() - t0, 2), "levels": out_levels}


def exec_r9_01_long_recall(solver_mod, cfg: dict, device: torch.device, physical_gpu: int, smoke: bool) -> dict:
    task = cfg["task"]
    arm = cfg["arm"]
    m_kind = cfg["model_kind"]
    mode = cfg["mode"]
    km = cfg["key_mode"]
    seed = int(cfg["seed"])
    rec_grads = bool(cfg.get("record_grad_stages", False))

    if task == "overloaded_shared64":
        vocab, outputs = 512, 16
        tr_levels = (6, 22) if smoke else (6, 22, 70)
        ev_levels = (6, 70, 270) if smoke else (6, 22, 70, 134, 270)
        lvl_lbl = lambda d: f"L{3 * (8 + d) + 2}"
        probe_levels = (70, 270) if smoke else (70, 134, 270)  # L=218, L=410, L=818!
    elif task == "mqar_nohint_v2048":
        vocab, outputs = 2048, 16
        tr_levels = (64, 128) if smoke else (64, 128, 256)
        ev_levels = (64, 256) if smoke else (64, 128, 256, 512)
        lvl_lbl = lambda l: f"L{l}"
        probe_levels = ()
    else:
        raise ValueError(f"Unknown task: {task}")

    def sample_batch(bs: int, lv: int, rng):
        if task == "overloaded_shared64":
            return generate_overloaded_with_distance(bs, lv, rng=rng, device=device)
        return generate_mqar_nohint_v2048_stream(bs, lv, rng=rng, device=device)

    n_steps = 20 if smoke else 900
    mid_step = n_steps // 2
    n_eval_batches = 2 if smoke else 12

    if m_kind == "solver_local" and mode == "full":
        verify_identical_recall_init(solver_mod, vocab, outputs, seed, km, device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_tr = np.random.default_rng(seed)
    t0 = time.monotonic()
    ledger = None
    grad_stages = {}

    if m_kind == "fair_rls":
        m = FairH1DeltaNetPCRLS(vocab=vocab, outputs=outputs).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=0.0025)
    elif m_kind == "solver_bptt":
        m = call_build_recall(
            solver_mod, vocab=vocab, outputs=outputs, fast_weight_budget=1024, mode="full", key_mode="key_trace", seed=seed, device=device
        ).to(device)
        ledger = inspect_state_ledger(m, fast_weight_budget=1024)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.0025)
    elif m_kind == "solver_local":
        m = call_build_recall(
            solver_mod, vocab=vocab, outputs=outputs, fast_weight_budget=1024, mode=mode, key_mode=km, seed=seed, device=device
        ).to(device)
        ledger = inspect_state_ledger(m, fast_weight_budget=1024)
        opt = None
    else:
        raise ValueError(m_kind)

    # Pre-build deterministic probe batches for step 0 / mid / final FP64 gradient dissection
    probe_batches = {}
    if rec_grads:
        for plv in probe_levels:
            prng = np.random.default_rng(seed * 1000 + (3 * (8 + plv) + 2))
            px, py, *_ = sample_batch(4, plv, prng)
            probe_batches[lvl_lbl(plv)] = (px, py)
        grad_stages["step_0_init"] = {
            k_l: compute_fp64_key_and_gate_dissection(m, px, py) for k_l, (px, py) in probe_batches.items()
        }

    for step in range(1, n_steps + 1):
        if step % 300 == 1:
            thermal_guard(physical_gpu)
        lv = int(rng_tr.choice(tr_levels))
        xb, yb, *_ = sample_batch(32, lv, rng_tr)
        if m_kind == "fair_rls":
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m.forward_query_alg1(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        elif m_kind == "solver_bptt":
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(m.forward_bptt(xb, mask_last_only=True), yb).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        else:
            with forbid_autograd():
                m.local_train_step(xb, yb)
            assert_no_populated_grads(m)

        if rec_grads and step == mid_step:
            grad_stages[f"step_{mid_step}_mid"] = {
                k_l: compute_fp64_key_and_gate_dissection(m, px, py) for k_l, (px, py) in probe_batches.items()
            }

    if rec_grads:
        grad_stages[f"step_{n_steps}_final"] = {
            k_l: compute_fp64_key_and_gate_dissection(m, px, py) for k_l, (px, py) in probe_batches.items()
        }

    curve = {}
    all_corr, all_ow, all_dist = [], [], []
    gate_sel = None
    with torch.no_grad():
        for lv in ev_levels:
            rng_ev = np.random.default_rng(7000 + lv + seed * 131)
            l_corr, l_ow, l_dist = [], [], []
            for bi in range(n_eval_batches):
                xb, yb, is_ow, q_dist, st_m, ns_m = sample_batch(32, lv, rng_ev)
                if m_kind == "fair_rls":
                    pred = m.forward_query_alg1(xb).argmax(-1).cpu().numpy()
                else:
                    pred = m.forward_bptt(xb, mask_last_only=True).argmax(-1).cpu().numpy()
                    if bi == 0 and lv == ev_levels[-1] and hasattr(m, "measure_gate_selectivity"):
                        gate_sel = m.measure_gate_selectivity(xb, st_m, ns_m)
                corr = (pred == yb.cpu().numpy())
                l_corr.append(corr)
                l_ow.append(is_ow)
                l_dist.append(q_dist)
            c_arr = np.concatenate(l_corr)
            o_arr = np.concatenate(l_ow)
            d_arr = np.concatenate(l_dist)
            all_corr.append(c_arr)
            all_ow.append(o_arr)
            all_dist.append(d_arr)
            curve[lvl_lbl(lv)] = {
                "acc": round(float(c_arr.mean()), 4),
                "overwrite_acc": round(float(c_arr[o_arr].mean()), 4) if o_arr.any() else None,
                "median_query_dist": round(float(np.median(d_arr)), 1),
                "by_distance": summarize_distance_bins(c_arr, o_arr, d_arr),
            }

    pooled_bins = summarize_distance_bins(
        np.concatenate(all_corr), np.concatenate(all_ow), np.concatenate(all_dist)
    )
    return {
        "task": task,
        "arm": arm,
        "model_kind": m_kind,
        "mode": mode,
        "key_mode": km,
        "seed": seed,
        "wall_s": round(time.monotonic() - t0, 2),
        "memory_ledger": ledger,
        "gate_selectivity": gate_sel,
        "curve": curve,
        "pooled_distance_bins": pooled_bins,
        "fp64_grad_stages": grad_stages if rec_grads else None,
    }


def exec_r9_01d_memory_scaling(solver_mod, device: torch.device, smoke: bool) -> dict:
    """Review Page 12/14 `03 실제 메모리 증가량을 측정한다`: Recall vs LM (including LM chunk length!)."""
    is_cuda = device.type == "cuda"
    lengths = (64, 256) if smoke else (64, 256, 1024, 4096)
    recall_rows = []
    for km in ("frozen_ortho", "1step", "recent_4", "recent_16", "key_trace"):
        m = call_build_recall(
            solver_mod, vocab=512, outputs=16, fast_weight_budget=1024, mode="full", key_mode=km, seed=7, device=device
        ).to(device)
        led = inspect_state_ledger(m, 1024)
        per_L = {}
        for L in lengths:
            x = torch.randint(0, 512, (4, L), device=device)
            y = torch.randint(0, 16, (4,), device=device)
            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                post_init_bytes = int(torch.cuda.memory_allocated(device))
            else:
                post_init_bytes = 0
            with forbid_autograd():
                m.local_train_step(x, y)
            peak_delta = int(torch.cuda.max_memory_allocated(device) - post_init_bytes) if is_cuda else 0
            per_L[f"L{L}"] = {"post_init_cuda_bytes": post_init_bytes, "train_peak_delta_bytes_B4": peak_delta}
        recall_rows.append({"key_mode": km, "state_ledger_B1": led, "cuda_by_length": per_L})

    # BPTT Recall reference
    m_bp = call_build_recall(
        solver_mod, vocab=512, outputs=16, fast_weight_budget=1024, mode="full", key_mode="key_trace", seed=7, device=device
    ).to(device)
    bp_L = {}
    for L in lengths:
        x = torch.randint(0, 512, (4, L), device=device)
        y = torch.randint(0, 16, (4,), device=device)
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_b = int(torch.cuda.memory_allocated(device))
        else:
            base_b = 0
        m_bp.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m_bp.forward_bptt(x, mask_last_only=True), y)
        loss.backward()
        peak_b = int(torch.cuda.max_memory_allocated(device) - base_b) if is_cuda else 0
        m_bp.zero_grad(set_to_none=True)
        bp_L[f"L{L}"] = {"post_init_cuda_bytes": base_b, "bptt_peak_delta_bytes_B4": peak_b}

    # Language Model 1.91M chunk-length scaling (`S_prev_list` chunk storage check, B=32)
    m_lm = call_build_lm(
        solver_mod, vocab=256, outputs=256, scale="1.91M", variant="full_online", analog_cfg={}, seed=7, device=device
    ).to(device)
    lm_led = inspect_state_ledger(m_lm, fast_weight_budget=100000)
    lm_chunks = {}
    for lc in (16, 64) if smoke else (16, 32, 64, 128):
        x = torch.randint(0, 256, (32, lc), device=device)
        y = torch.randint(0, 256, (32, lc), device=device)
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_l = int(torch.cuda.memory_allocated(device))
        else:
            base_l = 0
        with forbid_autograd():
            m_lm.local_lm_step(x, y)
        loc_peak = int(torch.cuda.max_memory_allocated(device) - base_l) if is_cuda else 0
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_lb = int(torch.cuda.memory_allocated(device))
        else:
            base_lb = 0
        m_lm.zero_grad(set_to_none=True)
        loss_l = F.cross_entropy(m_lm.forward_bptt(x, mask_last_only=False).reshape(-1, 256), y.reshape(-1))
        loss_l.backward()
        bp_peak = int(torch.cuda.max_memory_allocated(device) - base_lb) if is_cuda else 0
        m_lm.zero_grad(set_to_none=True)
        lm_chunks[f"chunk_{lc}_B32"] = {
            "local_train_peak_delta_bytes": loc_peak,
            "bptt_train_peak_delta_bytes": bp_peak,
        }

    return {"recall_by_key_mode": recall_rows, "recall_bptt_reference": bp_L, "lm_1p91M_ledger": lm_led, "lm_1p91M_by_chunk": lm_chunks}


def exec_r9_02_lm_noise_causal(
    solver_mod, cfg: dict, data_dir: Path, device: torch.device, physical_gpu: int, smoke: bool
) -> dict:
    train_seed = int(cfg["train_seed"])
    device_seed = int(cfg["device_seed"])
    noise_seed = int(cfg["noise_seed"])
    noise_sigma = float(cfg["noise_sigma"])
    asym_sigma = float(cfg["asym_sigma"])
    acfg = dict(cfg["analog_cfg"])

    m = call_build_lm(
        solver_mod,
        vocab=256,
        outputs=256,
        scale="1.91M",
        variant="full_online",
        analog_cfg=acfg,
        seed=train_seed,
        device=device,
    ).to(device)

    injector = AnalogNoiseInjector(
        state_noise_sigma=noise_sigma,
        asym_sigma=asym_sigma,
        device_seed=device_seed,
        noise_seed=noise_seed,
        active=True,
    )
    a_tr, count = load_corpus_split(data_dir, "tinyshakespeare", "train", 64)
    bs = 32
    planned = 4 if smoke else math.ceil(count / bs)
    order = np.random.default_rng(train_seed).permutation(count)

    t0, max_t = time.monotonic(), -1
    diverged = False
    loss_curve = []
    curve_stride = max(1, planned // 16)
    expected_phases = 2 if acfg.get("centered_2phase", False) else 1
    expected_ticks_per_step = expected_phases * int(acfg.get("t_inf", 24)) * 3  # depth=3 layers

    for step in range(planned):
        if step % 256 == 0:
            max_t = max(max_t, thermal_guard(physical_gpu))
        xb, yb = get_lm_batch(a_tr, order[step * bs : min((step + 1) * bs, count)], 64, device)
        injector.begin_step()
        with forbid_autograd():
            lv = float(m.local_lm_step(xb, yb, noise_injector=injector))
        assert_no_populated_grads(m)

        if step == 0:
            if injector.max_phases_observed != expected_phases:
                raise RuntimeError(
                    f"DISQUALIFIED: {cfg['cell_id']} expected {expected_phases} phases, got {injector.max_phases_observed}!"
                )
            if injector.temporal_calls < 64 or injector.spatial_tick_calls < expected_ticks_per_step:
                raise RuntimeError(
                    f"DISQUALIFIED: {cfg['cell_id']} tick mismatch! spatial_calls={injector.spatial_tick_calls} < {expected_ticks_per_step}"
                )
            if noise_sigma > 0.0:
                emp = float(np.mean(injector.measured_rel_stds))
                if emp < 0.92 * noise_sigma:
                    raise RuntimeError(f"DISQUALIFIED: Noise discount! expected>={0.92*noise_sigma:.5f}, got={emp:.5f}")

        if not math.isfinite(lv):
            diverged = True
            loss_curve.append({"step": step, "loss": None})
            break
        if (step % curve_stride == 0) or (step == planned - 1):
            loss_curve.append({"step": step, "loss": round(lv, 5)})

    if diverged:
        ev_clean = {"ce": None, "bpc": None, "acc": 0.0, "pred_space_ratio": None, "top1_pred_char": None, "top1_pred_ratio": None}
        ev_noisy = dict(ev_clean)
    else:
        ev_clean = eval_lm_with_char_histogram(m, data_dir, "tinyshakespeare", "val", device, noise_injector=None, smoke=smoke)
        ev_inj = AnalogNoiseInjector(
            state_noise_sigma=noise_sigma,
            asym_sigma=asym_sigma,
            device_seed=device_seed,
            noise_seed=noise_seed + 500000,
            active=True,
        )
        ev_noisy = eval_lm_with_char_histogram(m, data_dir, "tinyshakespeare", "val", device, noise_injector=ev_inj, smoke=smoke)

    return {
        "sub": cfg["sub"],
        "cell_id": cfg["cell_id"],
        "factors": cfg.get("factors"),
        "analog_cfg": acfg,
        "noise_sigma": noise_sigma,
        "asym_sigma": asym_sigma,
        "train_seed": train_seed,
        "device_seed": device_seed,
        "diverged": diverged,
        "settling_phases_per_step": injector.max_phases_observed,
        "total_settling_ticks_per_step": expected_phases * int(acfg.get("t_inf", 24)),
        "eval_clean": ev_clean,
        "eval_live_noisy": ev_noisy,
        "loss_curve": loss_curve,
        "wall_s": round(time.monotonic() - t0, 2),
        "max_temp_c": max_t,
    }


class WaveformRecorderInjector:
    """Pass-through recorder capturing true retention a(t), injection x(t)p(t), and dynamic energy across stages."""

    def __init__(self, record_single_cell: bool = False):
        self.record_single_cell = record_single_cell
        self.a_samples: dict[str, list[np.ndarray]] = {}
        self.inj_samples: dict[str, list[np.ndarray]] = {}
        self.single_cell_trace: list[dict] = []
        self._step_t = 0

    def apply_accumulator(self, name: str, e_prev: torch.Tensor, decay_a: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        e_after_dec = decay_a * e_prev
        e_new = e_after_dec + inj
        if name in ("e1_Wa", "e2_Wa", "M_k"):
            if name == "e1_Wa":
                # Separate fast 64 ch vs context 14 ch!
                a_np = decay_a.detach().float().cpu().numpy()
                if a_np.ndim == 3:
                    a_np = a_np[:, 0, :]
                self.a_samples.setdefault("e1_Wa_fast64", []).append(a_np[:, :64].reshape(-1))
                self.a_samples.setdefault("e1_Wa_ctx14", []).append(a_np[:, 64:].reshape(-1))
                if self.record_single_cell and len(self.single_cell_trace) < 128:
                    # Record cell (b=0, emb=0, ch_fast=0) and (b=0, emb=0, ch_ctx=64) in 100 mV units!
                    for tag, ch in (("fast_ch0", 0), ("ctx_ch64", 64)):
                        a_val = float(a_np[0, ch])
                        v_init_mv = float(e_prev[0, 0, ch].item()) * V_UNIT_MV
                        v_dec_mv = float(e_after_dec[0, 0, ch].item()) * V_UNIT_MV
                        dv_inj_mv = float(inj[0, 0, ch].item()) * V_UNIT_MV
                        v_read_mv = float(e_new[0, 0, ch].item()) * V_UNIT_MV
                        self.single_cell_trace.append(
                            {
                                "t": self._step_t,
                                "cell": tag,
                                "a_t": round(a_val, 6),
                                "req_R_kohm_at_100fF_15ns": round(15e-9 / (100e-15 * max(-math.log(max(a_val, 1e-6)), 1e-9)) / 1e3, 3),
                                "v_0ns_init_mV": round(v_init_mv, 4),
                                "v_15ns_after_decay_mV": round(v_dec_mv, 4),
                                "dv_20_30ns_write_mV": round(dv_inj_mv, 4),
                                "v_35_45ns_read_mV": round(v_read_mv, 4),
                            }
                        )
                    self._step_t += 1
            else:
                self.a_samples.setdefault(name, []).append(decay_a.detach().float().cpu().numpy().reshape(-1))
            self.inj_samples.setdefault(name, []).append((inj.detach().float().cpu().numpy().reshape(-1)) * V_UNIT_MV)
        return e_new

    def apply_matrix_trace(self, name: str, e_prev: torch.Tensor, e_ideal: torch.Tensor, gam: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        if name == "Z":
            self.a_samples.setdefault("fw_gam", []).append(gam.detach().float().cpu().numpy().reshape(-1))
        return e_ideal


def summarize_retention_array(arr: np.ndarray) -> dict:
    qs = np.percentile(arr, [1, 5, 50, 95, 99])
    # Required R (kOhm) at C=100 fF, td=15 ns: R = -td / (C * ln(a))
    req_r_100ff = [round(15e-9 / (100e-15 * max(-math.log(max(float(q), 1e-6)), 1e-9)) / 1e3, 3) for q in (qs[0], qs[2], qs[4])]
    req_r_414ff = [round(15e-9 / (414e-15 * max(-math.log(max(float(q), 1e-6)), 1e-9)) / 1e3, 3) for q in (qs[0], qs[2], qs[4])]
    return {
        "p01": round(float(qs[0]), 5),
        "p05": round(float(qs[1]), 5),
        "p50_median": round(float(qs[2]), 5),
        "p95": round(float(qs[3]), 5),
        "p99": round(float(qs[4]), 5),
        "ratio_lt_0p10": round(float((arr < 0.10).mean()), 5),
        "req_R_kohm_p01_p50_p99_at_100fF_15ns": req_r_100ff,
        "req_R_kohm_p01_p50_p99_at_414fF_15ns": req_r_414ff,
    }


def exec_r9_03a_waveform_export(solver_mod, out_dir: Path, device: torch.device, physical_gpu: int, smoke: bool) -> dict:
    seeds = (7,) if smoke else FIVE_SEEDS
    n_steps = 20 if smoke else 900
    mid_step = n_steps // 2
    stage_aggs: dict[str, dict[str, list[np.ndarray]]] = {
        "step_0_init": {},
        f"step_{mid_step}_mid": {},
        f"step_{n_steps}_final": {},
    }
    sample_waveforms = {}

    for s in seeds:
        m = call_build_recall(
            solver_mod, vocab=512, outputs=16, fast_weight_budget=1024, mode="full", key_mode="key_trace", seed=s, device=device
        ).to(device)
        rng_p = np.random.default_rng(s * 1000 + 818)
        xp, yp, *_ = generate_overloaded_with_distance(4, 270 if not smoke else 70, rng=rng_p, device=device)

        def capture_stage(st_key: str, rec_wave: bool = False):
            rec = WaveformRecorderInjector(record_single_cell=rec_wave)
            with forbid_autograd():
                m.local_grads_for_verify(xp, yp, mask_last_only=True, trace_injector=rec)
            for k_a, v_a in rec.a_samples.items():
                stage_aggs[st_key].setdefault(f"a::{k_a}", []).append(np.concatenate(v_a))
            for k_i, v_i in rec.inj_samples.items():
                stage_aggs[st_key].setdefault(f"inj_mV::{k_i}", []).append(np.concatenate(v_i))
            if rec_wave:
                sample_waveforms[st_key] = rec.single_cell_trace

        capture_stage("step_0_init", rec_wave=(s == 7))
        rng_tr = np.random.default_rng(s)
        for step in range(1, n_steps + 1):
            if step % 300 == 1:
                thermal_guard(physical_gpu)
            lv = int(rng_tr.choice((6, 22) if smoke else (6, 22, 70)))
            xb, yb, *_ = generate_overloaded_with_distance(32, lv, rng=rng_tr, device=device)
            with forbid_autograd():
                m.local_train_step(xb, yb)
            if step == mid_step:
                capture_stage(f"step_{mid_step}_mid", rec_wave=(s == 7))
        capture_stage(f"step_{n_steps}_final", rec_wave=(s == 7))

    summary_stages = {}
    for st_key, dmap in stage_aggs.items():
        st_out = {}
        for k_item, arrs in dmap.items():
            cat = np.concatenate(arrs)
            if k_item.startswith("a::"):
                st_out[k_item[3:]] = summarize_retention_array(cat)
            else:
                qs = np.percentile(np.abs(cat), [50, 95, 99])
                st_out[k_item] = {
                    "abs_p50_mV": round(float(qs[0]), 4),
                    "abs_p95_mV": round(float(qs[1]), 4),
                    "abs_p99_mV": round(float(qs[2]), 4),
                    "rms_mV": round(float(np.sqrt(np.mean(cat**2))), 4),
                }
        summary_stages[st_key] = st_out

    spice_file = out_dir / "spice_cell_waveforms_r9.json"
    spice_payload = {
        "clock_protocol_ns": {"period_ns": 50, "decay_window_ns": [0, 15], "write_window_ns": [20, 30], "read_window_ns": [35, 45]},
        "voltage_gain_convention": "1.0 trace state unit = 100.0 mV",
        "retention_and_injection_by_training_stage": summary_stages,
        "seed7_single_cell_50ns_cycle_waveforms": sample_waveforms,
    }
    spice_file.write_text(json.dumps(spice_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"spice_waveform_json": spice_file.name, "stages": summary_stages}


def exec_r9_03b_trace_cell_error(solver_mod, cfg: dict, device: torch.device, physical_gpu: int, smoke: bool) -> dict:
    seed = int(cfg["seed"])
    n_steps = 20 if smoke else 900
    n_eval_batches = 2 if smoke else 12
    tr_levels = (6, 22) if smoke else (6, 22, 70)
    ev_levels = (6, 70, 134) if smoke else (6, 22, 70, 134, 270)
    lvl_lbl = lambda d: f"L{3 * (8 + d) + 2}"

    m = call_build_recall(
        solver_mod, vocab=512, outputs=16, fast_weight_budget=1024, mode="full", key_mode="key_trace", seed=seed, device=device
    ).to(device)
    inj = AnalogTraceCellInjector(
        scope=cfg["scope"],
        cap_ff=cfg["cap_ff"],
        enable_thermal=cfg["enable_thermal"],
        a_min_floor=cfg["a_min_floor"],
        gain_mismatch_sigma=cfg["gain_mismatch_sigma"],
        offset_mv_sigma=cfg["offset_mv_sigma"],
        leak_mv_per_step=cfg["leak_mv_per_step"],
        v_sat_mv=cfg["v_sat_mv"],
        device_seed=cfg["device_seed"],
        noise_seed=8000 + seed * 41,
    )

    rng_tr = np.random.default_rng(seed)
    t0 = time.monotonic()
    for step in range(n_steps):
        if step % 300 == 0:
            thermal_guard(physical_gpu)
        lv = int(rng_tr.choice(tr_levels))
        xb, yb, *_ = generate_overloaded_with_distance(32, lv, rng=rng_tr, device=device)
        with forbid_autograd():
            m.local_train_step(xb, yb, trace_injector=inj)
        assert_no_populated_grads(m)
        if step == 0 and cfg["scope"] != "none":
            req_hooks = {"e1_Wa"} if cfg["scope"] == "e1_Wa_only" else {"e1_Wa", "Z", "E_eta", "M_k"}
            missing_h = [h for h in req_hooks if inj.call_counts.get(h, 0) < 20]
            if missing_h:
                raise RuntimeError(f"DISQUALIFIED: Solver bypassed AnalogTraceCellInjector on {missing_h}!")

    curve = {}
    with torch.no_grad():
        for lv in ev_levels:
            rng_ev = np.random.default_rng(7000 + lv + seed * 131)
            c, tot, oc, ot = 0, 0, 0, 0
            for _ in range(n_eval_batches):
                xb, yb, is_ow, *_ = generate_overloaded_with_distance(32, lv, rng=rng_ev, device=device)
                pred = m.forward_bptt(xb, mask_last_only=True).argmax(-1).cpu().numpy()
                yn = yb.cpu().numpy()
                c += int((pred == yn).sum())
                tot += len(yn)
                oc += int(((pred == yn) & is_ow).sum())
                ot += int(is_ow.sum())
            curve[lvl_lbl(lv)] = {"acc": round(c / max(1, tot), 4), "overwrite_acc": round(oc / max(1, ot), 4)}

    return {
        "sub": cfg["sub"],
        "label": cfg["label"],
        "seed": seed,
        "wall_s": round(time.monotonic() - t0, 2),
        "injector_summary": inj.summary(n_steps_trained=n_steps),
        "curve": curve,
    }


def exec_r9_04a_heldout_lm(
    solver_mod, cfg: dict, data_dir: Path, device: torch.device, physical_gpu: int, smoke: bool
) -> dict:
    """
    Review Page 4/14 & Page 12/14 `04 독립된 평가 데이터에서 재현한다`:
      - Equal 4-point LR grid search (`{4e-4, 7e-4, 1.0e-3, 1.5e-3}`) evaluated STRICTLY on `val` split!
      - Matched optimizer elementwise clipping (`0.05`) on BPTT control so clipping rule difference is removed!
      - Multi-epoch (`3` epochs on `ptb`) and large-corpus (`5.1 MB ptb_full`) evaluated on held-out `test` split!
    """
    corpus = cfg["corpus"]
    epochs = int(cfg["epochs"])
    tr_kind = cfg["train_kind"]
    seed = int(cfg["seed"])
    lr_grid = (0.0007, 0.001) if smoke else (0.0004, 0.0007, 0.0010, 0.0015)

    a_tr, count_tr = load_corpus_split(data_dir, corpus, "train", 64)
    bs = 32
    tune_steps = 4 if smoke else min(220, math.ceil(count_tr / bs))

    def run_bptt_step_matched_clip(model: nn.Module, opt_m: dict, lr_val: float, step_i: int, xb: torch.Tensor, yb: torch.Tensor):
        model.zero_grad(set_to_none=True)
        lg = model.forward_bptt(xb, mask_last_only=False)
        loss = F.cross_entropy(lg.reshape(-1, 256), yb.reshape(-1))
        loss.backward()
        lv = float(loss.detach())
        if not math.isfinite(lv):
            return lv
        # EXACT SAME elementwise clip (0.05) + muP spatial scaling + Adam moments as LocalSynapseAdam!
        with torch.no_grad():
            bc1 = 1.0 - 0.9**step_i
            bc2 = 1.0 - 0.999**step_i
            mup = min(1.0, 320.0 / 552.0)
            for n, p in model.named_parameters():
                if not p.requires_grad or p.grad is None:
                    continue
                g = p.grad.detach().clamp(-0.05, 0.05)
                opt_m["m"][n].mul_(0.9).add_(g, alpha=0.1)
                opt_m["v"][n].mul_(0.999).addcmul_(g, g, value=0.001)
                lr_n = lr_val * mup if n.startswith("spatial.W") else lr_val
                p.add_((opt_m["m"][n] / bc1) / ((opt_m["v"][n] / bc2).sqrt() + 1e-8), alpha=-lr_n)
        model.zero_grad(set_to_none=True)
        return lv

    # 1. Val-only equal-budget LR selection
    val_scores = {}
    best_lr, best_val_bpc = lr_grid[0], float("inf")
    for cand_lr in lr_grid:
        mt = call_build_lm(
            solver_mod, vocab=256, outputs=256, scale="1.91M", variant="full_online", analog_cfg={"lr": cand_lr}, seed=100 + seed, device=device
        ).to(device)
        ord_t = np.random.default_rng(100 + seed).permutation(count_tr)
        bp_state = {
            "m": {n: torch.zeros_like(p) for n, p in mt.named_parameters() if p.requires_grad},
            "v": {n: torch.zeros_like(p) for n, p in mt.named_parameters() if p.requires_grad},
        }
        div_t = False
        for st in range(1, tune_steps + 1):
            xb, yb = get_lm_batch(a_tr, ord_t[(st - 1) * bs : min(st * bs, count_tr)], 64, device)
            if tr_kind == "local":
                with forbid_autograd():
                    lv = float(mt.local_lm_step(xb, yb))
            else:
                lv = run_bptt_step_matched_clip(mt, bp_state, cand_lr, st, xb, yb)
            if not math.isfinite(lv):
                div_t = True
                break
        if div_t:
            val_scores[str(cand_lr)] = None
        else:
            ev_v = eval_lm_with_char_histogram(mt, data_dir, corpus, "val", device, smoke=smoke)
            val_scores[str(cand_lr)] = ev_v["bpc"]
            if ev_v["bpc"] < best_val_bpc:
                best_val_bpc, best_lr = ev_v["bpc"], cand_lr

    # 2. Full training with selected_lr -> evaluate on BOTH `val` and strictly held-out `test`!
    m = call_build_lm(
        solver_mod, vocab=256, outputs=256, scale="1.91M", variant="full_online", analog_cfg={"lr": best_lr}, seed=seed, device=device
    ).to(device)
    bp_state = {
        "m": {n: torch.zeros_like(p) for n, p in m.named_parameters() if p.requires_grad},
        "v": {n: torch.zeros_like(p) for n, p in m.named_parameters() if p.requires_grad},
    }
    steps_per_ep = 5 if smoke else math.ceil(count_tr / bs)
    t0 = time.monotonic()
    diverged = False
    ep_history = []
    global_step = 0

    for ep in range(1, epochs + 1):
        ord_e = np.random.default_rng(seed * 100 + ep).permutation(count_tr)
        for st in range(steps_per_ep):
            global_step += 1
            if global_step % 256 == 1:
                thermal_guard(physical_gpu)
            xb, yb = get_lm_batch(a_tr, ord_e[st * bs : min((st + 1) * bs, count_tr)], 64, device)
            if tr_kind == "local":
                with forbid_autograd():
                    lv = float(m.local_lm_step(xb, yb))
                assert_no_populated_grads(m)
            else:
                lv = run_bptt_step_matched_clip(m, bp_state, best_lr, global_step, xb, yb)
            if not math.isfinite(lv):
                diverged = True
                break
        if diverged:
            break
        ev_ep_val = eval_lm_with_char_histogram(m, data_dir, corpus, "val", device, smoke=smoke)
        ev_ep_tst = eval_lm_with_char_histogram(m, data_dir, corpus, "test", device, smoke=smoke)
        ep_history.append({"epoch": ep, "val_bpc": ev_ep_val["bpc"], "test_bpc": ev_ep_tst["bpc"], "test_acc": ev_ep_tst["acc"]})

    final_val = eval_lm_with_char_histogram(m, data_dir, corpus, "val", device, smoke=smoke) if not diverged else None
    final_test = eval_lm_with_char_histogram(m, data_dir, corpus, "test", device, smoke=smoke) if not diverged else None
    return {
        "corpus": corpus,
        "epochs": epochs,
        "train_kind": tr_kind,
        "seed": seed,
        "diverged": diverged,
        "selected_lr_from_val": best_lr,
        "val_grid_bpc": val_scores,
        "epoch_history": ep_history,
        "final_val": final_val,
        "final_heldout_test": final_test,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def compute_representation_rank_stats(model: nn.Module, x_probe: torch.Tensor) -> dict:
    if hasattr(model, "get_hidden_decorrelation_stats"):
        return model.get_hidden_decorrelation_stats(x_probe)
    with torch.no_grad():
        _, xs = model.spatial.forward_exact(
            torch.randn(x_probe.shape[0] * x_probe.shape[1], model.d_u, device=x_probe.device)
        )
        out = {}
        for k, xk in enumerate(xs):
            a = torch.tanh(xk).float()
            ac = a - a.mean(dim=0, keepdim=True)
            svals = torch.linalg.svdvals(ac)
            lam = svals.pow(2)
            pr = float((lam.sum() ** 2) / lam.pow(2).sum().clamp_min(1e-12))
            an = a / a.norm(dim=0, keepdim=True).clamp_min(1e-8)
            cmat = (an.T @ an).abs()
            d = cmat.shape[0]
            mcos = float((cmat.sum() - cmat.diag().sum()) / max(1, d * (d - 1)))
            out[f"eff_rank_{k}"] = round(pr, 3)
            out[f"mean_abs_cos_{k}"] = round(mcos, 5)
        return out


def exec_r9_04b1_b1_effrank(
    solver_mod, cfg: dict, data_dir: Path, device: torch.device, physical_gpu: int, smoke: bool
) -> dict:
    corpus = cfg["corpus"]
    variant = cfg["variant"]
    seed = int(cfg["seed"])
    a_tr = np.load(resolve_corpus_split_path(data_dir, corpus, "train"), mmap_mode="r")
    chunk_len = 32
    n_chunks = 12 if smoke else 800  # 25,600 consecutive tokens at batch=1
    offset = ((seed - 7) * 32000) % max(1, len(a_tr) - (n_chunks + 4) * chunk_len)
    x_probe = torch.tensor(np.asarray(a_tr[:512], dtype=np.int64).reshape(8, 64), device=device)

    m = call_build_lm(
        solver_mod,
        vocab=256,
        outputs=256,
        scale="1.91M",
        variant=("full_online" if variant == "bptt_online_chunk" else variant),
        analog_cfg={},
        seed=seed,
        device=device,
    ).to(device)
    losses = []
    rank_traj = [{"chunk": 0, **compute_representation_rank_stats(m, x_probe)}]

    if variant == "bptt_online_chunk":
        opt = torch.optim.Adam(m.parameters(), lr=0.0008)
        for ci in range(1, n_chunks + 1):
            if ci % 250 == 1:
                thermal_guard(physical_gpu)
            s = offset + (ci - 1) * chunk_len
            x1 = torch.tensor(np.asarray(a_tr[s : s + chunk_len], dtype=np.int64)[None, :], device=device)
            y1 = torch.tensor(np.asarray(a_tr[s + 1 : s + chunk_len + 1], dtype=np.int64)[None, :], device=device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m.forward_bptt(x1, mask_last_only=False).reshape(-1, 256), y1.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            if ci in (n_chunks // 4, n_chunks // 2, n_chunks):
                rank_traj.append({"chunk": ci, **compute_representation_rank_stats(m, x_probe)})
    else:
        st_b1 = m.init_stream_state(1)
        for ci in range(1, n_chunks + 1):
            if ci % 250 == 1:
                thermal_guard(physical_gpu)
            s = offset + (ci - 1) * chunk_len
            x1 = torch.tensor(np.asarray(a_tr[s : s + chunk_len], dtype=np.int64)[None, :], device=device)
            y1 = torch.tensor(np.asarray(a_tr[s + 1 : s + chunk_len + 1], dtype=np.int64)[None, :], device=device)
            with forbid_autograd():
                if hasattr(m, "local_stream_step_b1"):
                    lv, st_b1 = m.local_stream_step_b1(x1, y1, st_b1)
                else:
                    lv, grads, _ = m._unified_local_chunk(x1, y1, st_b1)
                    m._get_opt_b1().step(m, grads)
            assert_no_populated_grads(m)
            losses.append(float(lv))
            if ci in (n_chunks // 4, n_chunks // 2, n_chunks):
                rank_traj.append({"chunk": ci, **compute_representation_rank_stats(m, x_probe)})

    tail = losses[-min(len(losses), 200) :]
    return {
        "corpus": corpus,
        "variant": variant,
        "seed": seed,
        "tail_mean_ce": round(float(np.mean(tail)), 5),
        "rank_trajectory": rank_traj,
    }


def exec_r9_04b2_quant_sr(solver_mod, cfg: dict, device: torch.device, physical_gpu: int, smoke: bool) -> dict:
    seed = int(cfg["seed"])
    q = StochasticRefereeQuantizer(precision=cfg["precision"], stochastic=cfg["stochastic"], seed=4000 + seed)
    m = call_build_recall(
        solver_mod, vocab=512, outputs=16, fast_weight_budget=1024, mode="full", key_mode="key_trace", seed=seed, device=device
    ).to(device)
    for p in m.parameters():
        if p.requires_grad:
            p.data.copy_(q.quantize_tensor(p.data))

    n_steps = 20 if smoke else 900
    n_eval_batches = 2 if smoke else 12
    tr_levels = (6, 22) if smoke else (6, 22, 70)
    ev_levels = (6, 70, 134) if smoke else (6, 22, 70, 134, 270)
    rng_tr = np.random.default_rng(seed)

    for step in range(n_steps):
        if step % 300 == 0:
            thermal_guard(physical_gpu)
        lv = int(rng_tr.choice(tr_levels))
        xb, yb, *_ = generate_overloaded_with_distance(32, lv, rng=rng_tr, device=device)
        prev_p = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
        with forbid_autograd():
            m.local_train_step(xb, yb)
        assert_no_populated_grads(m)
        q.snap_and_measure_underflow_(m, prev_p)

    curve = {}
    with torch.no_grad():
        for lv in ev_levels:
            rng_ev = np.random.default_rng(7000 + lv + seed * 131)
            c, tot = 0, 0
            for _ in range(n_eval_batches):
                xb, yb, *_ = generate_overloaded_with_distance(32, lv, rng=rng_ev, device=device)
                pred = m.forward_bptt(xb, mask_last_only=True).argmax(-1).cpu().numpy()
                c += int((pred == yb.cpu().numpy()).sum())
                tot += len(yb)
            curve[f"L{3 * (8 + lv) + 2}"] = round(c / max(1, tot), 4)

    return {
        "label": cfg["label"],
        "precision": cfg["precision"],
        "stochastic_rounding": cfg["stochastic"],
        "seed": seed,
        "update_underflow_zero_ratio": round(q.zeroed_updates / max(1, q.total_attempted_updates), 6),
        "curve": curve,
    }


# ===========================================================================
# 6. Statistical 5-Seed Aggregator & 4-Way Factorial Interaction Calculator
# ===========================================================================
def mean_std_dict(vals: list) -> dict:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": round(float(np.mean(clean)), 6),
        "std": round(float(np.std(clean, ddof=1 if len(clean) > 1 else 0)), 6),
        "min": round(float(min(clean)), 6),
        "max": round(float(max(clean)), 6),
    }


def aggregate_all_jobs(jobs_dir: Path, manifest: list[dict], meta: dict) -> dict:
    loaded = {}
    missing = []
    for j in manifest:
        jf = jobs_dir / f"{j['job_id']}.json"
        if jf.exists():
            loaded[j["job_id"]] = json.loads(jf.read_text(encoding="utf-8"))
        else:
            missing.append(j["job_id"])

    r01a, r01b, r01c = {}, {}, {}
    r01d = None
    r02_cliff, r02_fact_raw, r02_chip = {}, {}, {}
    r03a = None
    r03b1, r03b2 = {}, {}
    r04a, r04b1, r04b2 = {}, {}, {}

    for j in manifest:
        jid = j["job_id"]
        if jid not in loaded:
            continue
        res = loaded[jid]["result"]
        kind = j["kind"]
        if kind == "r9_01a_mqar_mask":
            r01a.setdefault(res["mode"], []).append(res)
        elif kind == "r9_01_long_recall":
            tgt = r01b if res["task"] == "mqar_nohint_v2048" else r01c
            tgt.setdefault(res["arm"], []).append(res)
        elif kind == "r9_01d_memory_scaling":
            r01d = res
        elif kind == "r9_02_lm_noise_causal":
            sub = res["sub"]
            if sub == "02A_cliff":
                r02_cliff.setdefault((res["cell_id"], res["noise_sigma"]), []).append(res)
            elif sub == "02B_factorial16_eq48":
                r02_fact_raw.setdefault((res["cell_id"], res["noise_sigma"]), []).append(res)
                # Share (Breg_2Px24_b020_Lion, 0.0 / 0.02) into 02A cliff table too!
                if res["cell_id"] == "Breg_2Px24_b020_Lion" and res["noise_sigma"] in (0.0, 0.02):
                    r02_cliff.setdefault(("OrigFrontier_Breg_2P24_b020_Lion", res["noise_sigma"]), []).append(res)
            elif sub == "02C_chip_resample":
                r02_chip.setdefault(res["cell_id"], []).append(res)
        elif kind == "r9_03a_waveform_export":
            r03a = res
        elif kind == "r9_03b_trace_cell_error":
            tgt = r03b1 if res["sub"] == "03B1_progressive_mixed_signal" else r03b2
            tgt.setdefault(res["label"], []).append(res)
        elif kind == "r9_04a_heldout_lm":
            r04a.setdefault(f"{res['corpus']}_{res['epochs']}ep__{res['train_kind']}", []).append(res)
        elif kind == "r9_04b1_b1_effrank":
            r04b1.setdefault(res["variant"], []).append(res)
        elif kind == "r9_04b2_quant_sr":
            r04b2.setdefault(res["label"], []).append(res)

    def summarize_long_recall(arm_map: dict) -> dict:
        out = {}
        for arm, rs in arm_map.items():
            lvs = list(rs[0]["curve"].keys())
            curve_s = {}
            for lv in lvs:
                curve_s[lv] = {
                    "acc": mean_std_dict([r["curve"][lv]["acc"] for r in rs]),
                    "overwrite_acc": mean_std_dict([r["curve"][lv]["overwrite_acc"] for r in rs]),
                    "by_distance": {
                        bn: {
                            "acc": mean_std_dict([r["curve"][lv]["by_distance"][bn]["acc"] for r in rs]),
                            "ow_acc": mean_std_dict([r["curve"][lv]["by_distance"][bn]["ow_acc"] for r in rs]),
                        }
                        for bn, _, _ in DISTANCE_BINS
                    },
                }
            pooled_s = {
                bn: {
                    "acc": mean_std_dict([r["pooled_distance_bins"][bn]["acc"] for r in rs]),
                    "ow_acc": mean_std_dict([r["pooled_distance_bins"][bn]["ow_acc"] for r in rs]),
                }
                for bn, _, _ in DISTANCE_BINS
            }
            # Summarize FP64 gradient stages if recorded
            grad_s = None
            if rs[0].get("fp64_grad_stages"):
                grad_s = {}
                for stg in rs[0]["fp64_grad_stages"]:
                    grad_s[stg] = {}
                    for plv in rs[0]["fp64_grad_stages"][stg]:
                        grad_s[stg][plv] = {
                            "recent64_sq_norm_share": mean_std_dict(
                                [r["fp64_grad_stages"][stg][plv]["recent64_sq_norm_share"] for r in rs]
                            ),
                            "distant_gt64_sq_norm_share": mean_std_dict(
                                [r["fp64_grad_stages"][stg][plv]["distant_gt64_sq_norm_share"] for r in rs]
                            ),
                            "settings": {},
                        }
                        for set_k in ("inspect_b0001_t140", "train_b0020_t28"):
                            pkeys = list(rs[0]["fp64_grad_stages"][stg][plv]["settings"][set_k].keys())
                            grad_s[stg][plv]["settings"][set_k] = {
                                pk: {
                                    "cosine": mean_std_dict(
                                        [r["fp64_grad_stages"][stg][plv]["settings"][set_k][pk]["cosine"] for r in rs if pk in r["fp64_grad_stages"][stg][plv]["settings"][set_k]]
                                    ),
                                    "rel_l2_err": mean_std_dict(
                                        [r["fp64_grad_stages"][stg][plv]["settings"][set_k][pk]["rel_l2_err"] for r in rs if pk in r["fp64_grad_stages"][stg][plv]["settings"][set_k]]
                                    ),
                                }
                                for pk in pkeys
                            }
            out[arm] = {
                "n_seeds": len(rs),
                "memory_ledger": rs[0]["memory_ledger"],
                "wall_s": mean_std_dict([r["wall_s"] for r in rs]),
                "curve_5seed": curve_s,
                "pooled_distance_bins_5seed": pooled_s,
                "fp64_grad_stages_5seed": grad_s,
                "per_seed": rs,
            }
        return out

    # Summarize R9-02B 16-cell factorial with paired delta_BPC = BPC(2%) - BPC(0%) per seed!
    fact_cells = sorted({cid for (cid, _) in r02_fact_raw.keys()})
    r02_fact_summary = {}
    for cid in fact_cells:
        rs0 = {r["train_seed"]: r for r in r02_fact_raw.get((cid, 0.0), [])}
        rs2 = {r["train_seed"]: r for r in r02_fact_raw.get((cid, 0.02), [])}
        paired_dbpc, paired_dacc = [], []
        for s_k, r2 in sorted(rs2.items()):
            r0 = rs0.get(s_k)
            if r0 and (not r0["diverged"]) and (not r2["diverged"]):
                paired_dbpc.append(r2["eval_live_noisy"]["bpc"] - r0["eval_live_noisy"]["bpc"])
                paired_dacc.append(r2["eval_live_noisy"]["acc"] - r0["eval_live_noisy"]["acc"])
        sample_r = next(iter(rs2.values())) if rs2 else next(iter(rs0.values()))
        r02_fact_summary[cid] = {
            "factors": sample_r.get("factors"),
            "total_runs_2pct": len(rs2),
            "diverged_runs_2pct": sum(1 for r in rs2.values() if r["diverged"]),
            "failure_rate_2pct": round(
                sum(1 for r in rs2.values() if r["diverged"] or (r["eval_live_noisy"]["acc"] or 0.0) <= 0.16)
                / max(1, len(rs2)),
                4,
            ),
            "bpc_0pct": mean_std_dict([r["eval_live_noisy"]["bpc"] for r in rs0.values() if not r["diverged"]]),
            "bpc_2pct_noisy": mean_std_dict([r["eval_live_noisy"]["bpc"] for r in rs2.values() if not r["diverged"]]),
            "acc_0pct": mean_std_dict([r["eval_live_noisy"]["acc"] for r in rs0.values() if not r["diverged"]]),
            "acc_2pct_noisy": mean_std_dict([r["eval_live_noisy"]["acc"] for r in rs2.values() if not r["diverged"]]),
            "acc_2pct_clean_weights": mean_std_dict([r["eval_clean"]["acc"] for r in rs2.values() if not r["diverged"]]),
            "paired_delta_bpc_2pct_minus_0pct": mean_std_dict(paired_dbpc),
            "paired_delta_acc_2pct_minus_0pct": mean_std_dict(paired_dacc),
            "pred_space_ratio_2pct": mean_std_dict([r["eval_live_noisy"]["pred_space_ratio"] for r in rs2.values() if not r["diverged"]]),
            "top1_pred_ratio_2pct": mean_std_dict([r["eval_live_noisy"]["top1_pred_ratio"] for r in rs2.values() if not r["diverged"]]),
            "wall_s_2pct": mean_std_dict([r["wall_s"] for r in rs2.values()]),
        }

    # Summarize R9-02A transition cliff
    r02_cliff_summary = {}
    for (cid, sig), rs in sorted(r02_cliff.items()):
        r02_cliff_summary[f"{cid}__sigma_{sig:.4f}"] = {
            "cell_id": cid,
            "noise_sigma": sig,
            "n_runs": len(rs),
            "n_diverged": sum(1 for r in rs if r["diverged"]),
            "noisy_bpc": mean_std_dict([r["eval_live_noisy"]["bpc"] for r in rs if not r["diverged"]]),
            "noisy_acc": mean_std_dict([r["eval_live_noisy"]["acc"] for r in rs if not r["diverged"]]),
            "clean_acc": mean_std_dict([r["eval_clean"]["acc"] for r in rs if not r["diverged"]]),
            "pred_space_ratio": mean_std_dict([r["eval_live_noisy"]["pred_space_ratio"] for r in rs if not r["diverged"]]),
            "top1_pred_ratio": mean_std_dict([r["eval_live_noisy"]["top1_pred_ratio"] for r in rs if not r["diverged"]]),
            "wall_s": mean_std_dict([r["wall_s"] for r in rs]),
        }

    r02_chip_summary = {
        cid: {
            "n_device_seeds": len(rs),
            "noisy_bpc": mean_std_dict([r["eval_live_noisy"]["bpc"] for r in rs if not r["diverged"]]),
            "noisy_acc": mean_std_dict([r["eval_live_noisy"]["acc"] for r in rs if not r["diverged"]]),
            "per_device_seed": rs,
        }
        for cid, rs in r02_chip.items()
    }

    def summarize_trace_err(tmap: dict) -> dict:
        out = {}
        for lbl, rs in tmap.items():
            lvs = list(rs[0]["curve"].keys())
            out[lbl] = {
                "n_seeds": len(rs),
                "injector_config": rs[0]["injector_summary"],
                "mean_cap_energy_fj": mean_std_dict(
                    [r["injector_summary"]["mean_cap_energy_fj_per_train_sample"] for r in rs]
                ),
                "saturation_ratio": mean_std_dict([r["injector_summary"]["saturation_ratio"] for r in rs]),
                "curve_5seed": {
                    lv: {
                        "acc": mean_std_dict([r["curve"][lv]["acc"] for r in rs]),
                        "overwrite_acc": mean_std_dict([r["curve"][lv]["overwrite_acc"] for r in rs]),
                    }
                    for lv in lvs
                },
            }
        return out

    r01a_summary = {}
    for md, rs in r01a.items():
        lvs = list(rs[0]["levels"].keys())
        r01a_summary[md] = {
            lv: {
                k: mean_std_dict([r["levels"][lv][k] for r in rs])
                for k in (
                    "acc_unmasked",
                    "acc_mask_final_key_inter_ans",
                    "acc_mask_other_key_inter_ans_matched",
                    "drop_from_target_mask",
                    "drop_from_other_mask",
                    "target_hint_sample_rate",
                )
            }
            for lv in lvs
        }

    r04a_summary = {
        k: {
            "n_seeds": len(rs),
            "n_diverged": sum(1 for r in rs if r["diverged"]),
            "selected_lrs": [r["selected_lr_from_val"] for r in rs],
            "val_bpc": mean_std_dict([r["final_val"]["bpc"] for r in rs if r["final_val"]]),
            "heldout_test_bpc": mean_std_dict([r["final_heldout_test"]["bpc"] for r in rs if r["final_heldout_test"]]),
            "heldout_test_acc": mean_std_dict([r["final_heldout_test"]["acc"] for r in rs if r["final_heldout_test"]]),
            "wall_s": mean_std_dict([r["wall_s"] for r in rs]),
            "per_seed": rs,
        }
        for k, rs in r04a.items()
    }

    r04b2_summary = {
        k: {
            "n_seeds": len(rs),
            "underflow_zero_ratio": mean_std_dict([r["update_underflow_zero_ratio"] for r in rs]),
            "curve_5seed": {lv: mean_std_dict([r["curve"][lv] for r in rs]) for lv in rs[0]["curve"].keys()},
        }
        for k, rs in r04b2.items()
    }

    return {
        "meta": {
            **meta,
            "total_manifest_jobs": len(manifest),
            "completed_jobs": len(loaded),
            "missing_jobs": missing,
            "aggregated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "R9_01_unhinted_long_recall_and_key_gradients": {
            "R9_01A_mqar_intermediate_mask_intervention": r01a_summary,
            "R9_01B_mqar_nohint_v2048_5seed": summarize_long_recall(r01b),
            "R9_01C_overloaded_shared64_long_horizon_5seed": summarize_long_recall(r01c),
            "R9_01D_memory_scaling_recall_vs_lm": r01d,
        },
        "R9_02_noise_robustness_causal_dissection": {
            "R9_02A_cliff_1pct_to_2pct_5seed": r02_cliff_summary,
            "R9_02B_factorial16_equal48ticks_5seed": r02_fact_summary,
            "R9_02C_chip_mismatch_device_seed_resample": r02_chip_summary,
        },
        "R9_03_analog_trace_cell_feasibility": {
            "R9_03A_spice_waveforms_and_trained_retention": r03a,
            "R9_03B1_progressive_mixed_signal_replacement_5seed": summarize_trace_err(r03b1),
            "R9_03B2_single_nonideality_isolation_5seed": summarize_trace_err(r03b2),
        },
        "R9_04_heldout_test_and_mechanistic_probes": {
            "R9_04A_equal_val_tuned_heldout_ptb_test_5seed": r04a_summary,
            "R9_04B1_batch1_effective_rank_trajectory": r04b1,
            "R9_04B2_int4_underflow_and_stochastic_rounding_5seed": r04b2_summary,
        },
    }


# ===========================================================================
# 7. Multi-GPU LPT Scheduler & Worker Entrypoint
# ===========================================================================
def assign_lpt_shards(manifest: list[dict], num_shards: int) -> list[list[dict]]:
    shards: list[list[dict]] = [[] for _ in range(num_shards)]
    loads = [0.0] * num_shards
    for _, job in sorted(enumerate(manifest), key=lambda t: (-t[1]["cost"], t[0])):
        s_idx = int(np.argmin(loads))
        shards[s_idx].append(job)
        loads[s_idx] += job["cost"]
    return shards


def run_worker_shard(args, bench_sha: str, manifest: list[dict]):
    solver_path = Path(args.solver).resolve()
    solver_sha = sha256_file(solver_path)
    solver_mod = load_solver_module(solver_path)
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    jobs_dir = out_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if (args.physical_gpu >= 0 and torch.cuda.is_available()) else "cpu")
    is_smoke = args.mode == "smoke"

    shards = assign_lpt_shards(manifest, args.num_shards)
    my_jobs = shards[args.shard_idx]
    print(
        f"[WORKER shard={args.shard_idx}/{args.num_shards} phys_gpu={args.physical_gpu} dev={device}] "
        f"assigned {len(my_jobs)} jobs (est_cost={sum(j['cost'] for j in my_jobs):.0f}s)",
        flush=True,
    )

    for idx, job in enumerate(my_jobs, 1):
        jid = job["job_id"]
        jfile = jobs_dir / f"{jid}.json"
        if args.resume and jfile.exists():
            try:
                prev = json.loads(jfile.read_text(encoding="utf-8"))
                if prev.get("benchmark_sha256") == bench_sha and prev.get("solver_sha256") == solver_sha:
                    print(f"  [SKIP-RESUME {idx}/{len(my_jobs)}] {jid}", flush=True)
                    continue
            except Exception:
                pass

        t0 = time.monotonic()
        kind, cfg = job["kind"], job["cfg"]
        print(f"  [START {idx}/{len(my_jobs)}] {jid} ({kind})", flush=True)
        if kind == "r9_01a_mqar_mask":
            res = exec_r9_01a_mqar_mask(solver_mod, cfg, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "r9_01_long_recall":
            res = exec_r9_01_long_recall(solver_mod, cfg, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "r9_01d_memory_scaling":
            res = exec_r9_01d_memory_scaling(solver_mod, device, smoke=is_smoke)
        elif kind == "r9_02_lm_noise_causal":
            res = exec_r9_02_lm_noise_causal(solver_mod, cfg, data_dir, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "r9_03a_waveform_export":
            res = exec_r9_03a_waveform_export(solver_mod, out_dir, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "r9_03b_trace_cell_error":
            res = exec_r9_03b_trace_cell_error(solver_mod, cfg, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "r9_04a_heldout_lm":
            res = exec_r9_04a_heldout_lm(solver_mod, cfg, data_dir, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "r9_04b1_b1_effrank":
            res = exec_r9_04b1_b1_effrank(solver_mod, cfg, data_dir, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "r9_04b2_quant_sr":
            res = exec_r9_04b2_quant_sr(solver_mod, cfg, device, args.physical_gpu, smoke=is_smoke)
        else:
            raise ValueError(f"Unknown job kind: {kind}")

        payload = {
            "job_id": jid,
            "suite": job["suite"],
            "kind": kind,
            "physical_gpu": args.physical_gpu,
            "benchmark_sha256": bench_sha,
            "solver_sha256": solver_sha,
            "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "wall_s": round(time.monotonic() - t0, 2),
            "result": res,
        }
        tmp = jfile.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(jfile)
        print(f"  [DONE  {idx}/{len(my_jobs)}] {jid} in {payload['wall_s']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="SongRyeon Round 9 Causal & Analog Trace-Cell Locked Referee Suite")
    parser.add_argument("--solver", type=str, default=str(THIS_FILE.parent / "solver_round9.py"))
    parser.add_argument("--data-dir", type=str, default=str(THIS_FILE.parent / "data_arxiv"))
    parser.add_argument("--out-dir", type=str, default=str(THIS_FILE.parent / "r9_why_out"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--gpus", type=str, default="0,1,2")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--aggregate-only", action="store_true", default=False)
    parser.add_argument("--worker", action="store_true", default=False)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--physical-gpu", type=int, default=-1)
    args = parser.parse_args()

    bench_sha = verify_benchmark_lock()
    solver_path = Path(args.solver).resolve()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_job_manifest(smoke=(args.mode == "smoke"))

    if args.worker:
        run_worker_shard(args, bench_sha, manifest)
        return

    data_hashes = {}
    for fn in (
        "lm_train.npy",
        "lm_val.npy",
        "ptb_train.npy",
        "ptb_val.npy",
        "ptb_test.npy",
        "ptb_train_full.npy",
        "ptb_val_full.npy",
        "ptb_test_full.npy",
    ):
        fp = data_dir / fn
        if fp.exists():
            data_hashes[fn] = sha256_file(fp)

    meta = {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": args.mode,
        "gpus_requested": args.gpus,
        "benchmark_sha256": bench_sha,
        "solver_sha256": sha256_file(solver_path),
        "data_sha256": data_hashes,
    }

    if not args.aggregate_only:
        if args.gpus.strip().lower() == "cpu":
            args.shard_idx = 0
            args.num_shards = 1
            args.physical_gpu = -1
            run_worker_shard(args, bench_sha, manifest)
        else:
            gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip() != ""]
            if len(gpu_ids) == 1:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
                args.shard_idx = 0
                args.num_shards = 1
                args.physical_gpu = gpu_ids[0]
                run_worker_shard(args, bench_sha, manifest)
            else:
                procs, log_handles = [], []
                print(
                    f"[COORDINATOR] Launching {len(gpu_ids)} parallel GPU workers {gpu_ids} for {len(manifest)} total jobs...",
                    flush=True,
                )
                for s_idx, g_id in enumerate(gpu_ids):
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(g_id)
                    lp = out_dir / f"worker_gpu{g_id}.log"
                    lh = lp.open("a", encoding="utf-8")
                    log_handles.append(lh)
                    cmd = [
                        sys.executable,
                        str(THIS_FILE),
                        "--worker",
                        "--solver",
                        str(solver_path),
                        "--data-dir",
                        str(data_dir),
                        "--out-dir",
                        str(out_dir),
                        "--mode",
                        args.mode,
                        "--shard-idx",
                        str(s_idx),
                        "--num-shards",
                        str(len(gpu_ids)),
                        "--physical-gpu",
                        str(g_id),
                    ]
                    if not args.resume:
                        cmd.append("--no-resume")
                    p = subprocess.Popen(cmd, env=env, stdout=lh, stderr=subprocess.STDOUT)
                    procs.append((g_id, p, lp))

                failed = []
                for g_id, p, lp in procs:
                    rc = p.wait()
                    print(f"[COORDINATOR] Worker GPU {g_id} exited with code {rc} (log: {lp})", flush=True)
                    if rc != 0:
                        failed.append((g_id, rc))
                for lh in log_handles:
                    lh.close()
                if failed:
                    raise RuntimeError(f"One or more GPU workers failed: {failed}")

    agg = aggregate_all_jobs(out_dir / "jobs", manifest, meta)
    final_json = out_dir / "results_round9_why_locked.json"
    final_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n=== [ROUND 9 LOCKED SUITE COMPLETE] {agg['meta']['completed_jobs']}/{agg['meta']['total_manifest_jobs']} jobs -> {final_json} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
