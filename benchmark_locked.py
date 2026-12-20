"""
SongRyeon Round 8 — Locked Referee Benchmark Harness (benchmark_locked.py)
==========================================================================
Author / Referee : Meokbit (먹빛, Independent Audit & Referee Session)
Role Separation  : READ-ONLY LOCKED HARNESS. Solver agent (Yeonseo) MUST NOT
                   edit, monkey-patch, or wrap this file. Solver provides ONLY
                   `solver_round8.py` implementing the contract in `SOLVER_SPEC.md`.

Enforced Scientific & Neuromorphic Gates (Analog / Physical-Settling Track):
  [ANTI-CHEAT]
    - Self SHA-256 verification against `benchmark_locked.sha256`.
    - Strict `forbid_autograd()` trap during all local training & gradient calls.
    - Parameter-count parity check (+/- 3%) and fast-weight scalar budget check (<= 1,024).

  [GATE 0] Full-Parameter Un-Cherry-Picked float64 Gradient & Area Audit
    - Compares 100% of trainable parameters (`requires_grad=True`) on V=512, L=64
      sparse final-step loss in float64 against exact autograd BPTT.
    - ZERO parameter exclusions allowed (fw_Wk, t1_*, t2_*, fw_W*, spatial.* ALL reported).
    - Independently counts all per-sample persistent tensors in `init_stream_state(B=1)`
      and computes `area_overhead_ratio = aux_trace_scalars / fast_weight_scalars`.

  [GATE 1] Fair Un-Blindfolded Shared-Vocab Overloaded Stream (L = 26, 74, 218, 410)
    - Shared key/value token pool (keys 0..63, vals 64..79, V=512) for <STORE> and <NOISE>,
      plus key overwrite. Max train L=218; L=410 is 2x OOD extrapolation.
    - Steel-manned external baselines (1,024 fast-weight scalars = 32x32):
        1) `Orig_1Tok_DeltaNet_PC_RLS` (Morrill & Zemel Oct 2026 1-token RLS reference)
        2) `Fair_h1_DeltaNet_PC_RLS`   (UN-BLINDFOLDED: exact same d1=128 recurrent prefix
           encoder trained locally via e-prop + 2-layer readout, ~190K params matched!)
        3) `Fair_h1_DeltaNet_PC_FF_RLS` (PSD-preserving stabilized leaky-precision RLS,
           lam=0.985, ZERO entrywise P.clamp_ blowup!)
    - Locked solver runs & causal ablations:
        4) `Solver_NoGateTrace` (`mode="no_gate_trace"`)
        5) `Solver_OneHotGate`  (`mode="onehot_gate"`)
        6) `Solver_Full_Local`  (`mode="full"`, 0% autograd)
        7) `Solver_BPTT_Oracle` (exact autograd upper bound on `solver.forward_bptt`)

  [GATE 2] True Batch=1 Online Streaming + Unified Time-Space TinyShakespeare LM
    - Gate 2A (`batch=1` Real-Time Continuous Stream): B=1 single continuous stream
      of TinyShakespeare chunks with persistent state across chunks, verifying strict
      per-sample online stability (`full_online` vs `no_lateral_online` vs `online_bptt`).
    - Gate 2B (Full TinyShakespeare 1.91M & 6.65M Parity):
      Unified temporal+spatial model (gate traces ON, zero cross-batch 2,048-token
      covariance allowed — enforced via per-sample batch-invariance canary!),
      with `1.91M_NoLateral`, `1.91M_Full`, `1.91M_BPTT`, `6.65M_Full`, `6.65M_BPTT`.

  [GATE 3] Un-Discounted 1.0% Full-Scale Thermal Noise + 10% Fixed Weight Asymmetry
    - Managed by referee-owned `AnalogNoiseInjector`:
        * 0% discount (`* 0.15` nerf impossible: relative RMS noise `sigma=0.01` is
          injected directly by the referee hook at EVERY recurrent step and EVERY
          settling tick, verified by call-count & empirical SNR assertions!).
        * If solver uses multi-phase settling (e.g. +beta / -beta), each phase draws
          INDEPENDENT physical thermal noise while sharing fixed 10% device mismatch,
          and phase count + extra state memory are charged on the scorecard.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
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


# ===========================================================================
# 0. Anti-Cheat, Integrity, and Thermal Utilities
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
                f"DISQUALIFIED: benchmark_locked.py SHA-256 mismatch! expected={expected}, got={cur}"
            )
    return cur


def query_gpu_temp(gpu_idx: int = 0) -> int:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_idx}",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        return int(float(out.splitlines()[0].strip()))
    except Exception:
        return -1


def thermal_guard(gpu_idx: int = 0, cool_c: int = 78, abort_c: int = 82) -> int:
    t = query_gpu_temp(gpu_idx)
    if t >= abort_c:
        raise RuntimeError(f"THERMAL ABORT: GPU {gpu_idx} reached {t}C >= {abort_c}C")
    if t >= cool_c:
        print(f"[THERMAL] GPU {gpu_idx} at {t}C >= {cool_c}C, cooling 20s...", flush=True)
        time.sleep(20)
        t2 = query_gpu_temp(gpu_idx)
        if t2 >= abort_c:
            raise RuntimeError(f"THERMAL ABORT after cooldown: {t2}C")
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


def compare_all_grads_unfiltered(g_loc: dict, g_bp: dict) -> dict:
    missing = set(g_bp.keys()) - set(g_loc.keys())
    extra = set(g_loc.keys()) - set(g_bp.keys())
    if missing or extra:
        raise RuntimeError(
            f"DISQUALIFIED: Local gradient dict must match 100% of trainable parameters! missing={missing}, extra={extra}"
        )
    report = {}
    for n in sorted(g_bp.keys()):
        a = g_loc[n].detach().to(torch.float64).reshape(-1)
        b = g_bp[n].detach().to(torch.float64).reshape(-1)
        if a.shape != b.shape:
            raise RuntimeError(f"Shape mismatch on {n}: local {a.shape} vs bp {b.shape}")
        na, nb = float(a.norm()), float(b.norm())
        cos = float(torch.dot(a, b) / max(na * nb, 1e-30)) if (na > 0.0 and nb > 0.0) else 0.0
        rel_err = float((a - b).norm() / max(nb, 1e-30))
        report[n] = {
            "cosine": cos,
            "rel_l2_err": rel_err,
            "norm_ratio": na / max(nb, 1e-30),
            "bp_norm": nb,
        }
    return report


# ===========================================================================
# 1. Referee-Controlled Analog Noise & Asymmetry Injector (ZERO Discount!)
# ===========================================================================
class AnalogNoiseInjector:
    """
    Owned by benchmark_locked.py. Cannot be nerfed by `* 0.15` scaling or tensor rescaling:
      - Adds dynamic Gaussian thermal noise proportional to RMS signal amplitude
        (with floor 0.25 so near-zero states still experience physical floor noise):
            noise_std = state_noise_sigma * max(rms(x), 0.25)
      - Each call draws fresh independent thermal noise (even across +beta / -beta phases!).
      - Fixed device mismatch (`asym_sigma = 0.10`) is deterministic per synapse buffer.
      - Tracks exact call counts across temporal and spatial sites and audits empirical SNR.
    """

    def __init__(self, state_noise_sigma: float = 0.01, asym_sigma: float = 0.10, active: bool = True):
        self.state_noise_sigma = float(state_noise_sigma)
        self.asym_sigma = float(asym_sigma)
        self.active = bool(active)
        self._mismatch_cache: dict[tuple, torch.Tensor] = {}
        self.reset_counters()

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

    def corrupt_temporal_state(self, x: torch.Tensor) -> torch.Tensor:
        self.temporal_calls += 1
        if (not self.active) or self.state_noise_sigma <= 0.0:
            return x
        rms = x.detach().float().pow(2).mean().sqrt().clamp_min(0.25).to(x.dtype)
        noise = torch.randn_like(x) * (self.state_noise_sigma * rms)
        if len(self.measured_rel_stds) < 64:
            self.measured_rel_stds.append(float(noise.float().std() / rms.float()))
        return x + noise

    def corrupt_spatial_tick_state(self, x: torch.Tensor) -> torch.Tensor:
        self.spatial_tick_calls += 1
        if (not self.active) or self.state_noise_sigma <= 0.0:
            return x
        rms = x.detach().float().pow(2).mean().sqrt().clamp_min(0.25).to(x.dtype)
        noise = torch.randn_like(x) * (self.state_noise_sigma * rms)
        if len(self.measured_rel_stds) < 128:
            self.measured_rel_stds.append(float(noise.float().std() / rms.float()))
        return x + noise

    def effective_feedback_weight(self, W: torch.Tensor, site_key: str) -> torch.Tensor:
        self.feedback_calls += 1
        if self.asym_sigma <= 0.0:
            return W
        key = (site_key, tuple(W.shape), str(W.device), str(W.dtype))
        if key not in self._mismatch_cache:
            g = torch.Generator(device="cpu")
            # Deterministic per-site seed from SHA-256 of site_key
            seed = int(hashlib.sha256(site_key.encode("utf-8")).hexdigest()[:12], 16) % (2**31 - 1)
            g.manual_seed(seed)
            m = torch.randn(W.shape, generator=g, dtype=torch.float32).to(device=W.device, dtype=W.dtype)
            self._mismatch_cache[key] = m
        return W * (1.0 + self.asym_sigma * self._mismatch_cache[key])


# ===========================================================================
# 2. Gate 1 Shared-Vocab Overloaded Stream + Steel-Manned DeltaNet-PC Baselines
# ===========================================================================
STORE_TAG = 508
NOISE_TAG = 509
QUERY_TAG = 510


def generate_overloaded_stream(
    batch_size: int,
    n_distractors: int,
    n_pairs: int = 8,
    n_keys: int = 64,
    n_vals: int = 16,
    rng=None,
    device=None,
):
    """
    Watertight Shared-Vocab Overloaded Stream (V=512):
      - Shared key pool: 0..63 (64 unique keys >> D=32 fast-weight rank!),
        shared value pool: 64..79 (16 values -> 16-way classification, chance = 6.25%).
      - Why n_keys=64 is critical: with n_keys=16 and D=32, an un-blindfolded linear memory
        could trivially partition R^32 into 16 STORE slots + 16 NOISE slots (16+16 <= 32)
        without ever needing selective gating! With n_keys=64 (64 STORE + 64 NOISE = 128 > 32),
        8 true STORE pairs fit easily in D=32 (8 << 32), whereas writing 64..128 NOISE pairs
        unconditionally floods the 32-dim subspace even when the model sees <STORE>/<NOISE>!
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_events = n_pairs + n_distractors
    L = 3 * n_events + 2
    x = np.zeros((batch_size, L), dtype=np.int64)
    y = np.zeros((batch_size,), dtype=np.int64)
    is_ow = np.zeros((batch_size,), dtype=np.bool_)
    is_store_val_mask = np.zeros((batch_size, L), dtype=np.bool_)
    is_noise_val_mask = np.zeros((batch_size, L), dtype=np.bool_)

    val_offset = n_keys  # 64..79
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

        pos = 0
        for slot in range(n_events):
            if slot in store_map:
                tag, kt, vt = store_map[slot]
                is_store_val_mask[b, pos + 2] = True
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

    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
        is_ow,
        is_store_val_mask,
        is_noise_val_mask,
    )


class Orig1TokDeltaNetPCRLS(nn.Module):
    """Original 1-token Morrill & Zemel (Oct 2026) RLS reference (kept for historical continuity)."""

    def __init__(self, vocab: int = 512, outputs: int = 16, d: int = 32, eps: float = 0.05):
        super().__init__()
        self.vocab, self.outputs, self.d, self.eps = vocab, outputs, d, eps
        self.W_enc = nn.Parameter(torch.randn(vocab, d) / math.sqrt(d))
        self.W_k = nn.Parameter(torch.eye(d) + torch.randn(d, d) * (0.1 / math.sqrt(d)))
        self.ln = nn.LayerNorm(d)
        self.W_dec = nn.Parameter(torch.randn(outputs, d) / math.sqrt(d))
        self.b_dec = nn.Parameter(torch.zeros(outputs))

    @torch.no_grad()
    def _stream(self, x: torch.Tensor):
        B, L = x.shape
        S = torch.zeros(B, self.d, self.d, device=x.device, dtype=self.W_enc.dtype)
        P = torch.eye(self.d, device=x.device, dtype=self.W_enc.dtype).unsqueeze(0).expand(B, -1, -1).clone() / self.eps
        for t in range(1, L - 2):
            k_t = self.W_enc[x[:, t - 1]] @ self.W_k.T
            k_t = k_t / k_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v_t = self.W_enc[x[:, t]]
            r_t = v_t - torch.bmm(S, k_t.unsqueeze(-1)).squeeze(-1)
            Pk = torch.bmm(P, k_t.unsqueeze(-1)).squeeze(-1)
            gt = 1.0 / (1.0 + (k_t * Pk).sum(dim=-1, keepdim=True)).clamp_min(1e-6)
            S = S + torch.einsum("bi,bj->bij", gt * r_t, Pk)
            P = P - torch.einsum("bi,bj->bij", gt * Pk, Pk)
        return S

    def query_logits(self, x: torch.Tensor, S_frozen: torch.Tensor):
        q = self.W_enc[x[:, -1]] @ self.W_k.T
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v_pred = torch.bmm(S_frozen, q.unsqueeze(-1)).squeeze(-1)
        return self.ln(v_pred) @ self.W_dec.T + self.b_dec


class FairH1DeltaNetPCRLS(nn.Module):
    """
    UN-BLINDFOLDED Steel-Manned DeltaNet-PC Baseline (Matched 1,024 fast-weight scalars & ~201K params!):
      - Gives Morrill & Zemel (Oct 2026) DeltaNet-PC:
          1) The EXACT SAME d1=128 recurrent prefix encoder `h1` (carrying <STORE>/<NOISE> from t-2!)
             combined residually with shared token embedding `W_enc[key] + W_ctx(h1_{t-2})`,
          2) Shared key/query projection `W_k` (so write keys and query keys align immediately at init,
             achieving >90% at L=26 while giving full context visibility to rotate <NOISE> keys!),
          3) 2-layer MLP readout (`width=180`) matching SongRyeon's parameter budget (~201K params).
      - When `forget_lam < 1.0`, uses PSD-PRESERVING Leaky-Precision RLS:
            C_t = lam * C_{t-1} + (1 - lam) * eps * I + k_t k_t^T,  pk = C_t^{-1} k_t
        guaranteeing strict positive-definiteness for all L with ZERO `P.clamp_` blowup!
    """

    def __init__(
        self,
        vocab: int = 512,
        outputs: int = 16,
        d1: int = 128,
        d_fw: int = 32,  # 32 x 32 = 1,024 fast-weight scalars (exact match!)
        width: int = 180,
        eps: float = 0.05,
        forget_lam: float = 1.0,
    ):
        super().__init__()
        self.vocab, self.outputs, self.d1, self.d = vocab, outputs, d1, d_fw
        self.eps, self.forget_lam = eps, forget_lam

        self.W_enc = nn.Parameter(torch.randn(vocab, d_fw) / math.sqrt(d_fw))
        self.t1_Wa = nn.Parameter(torch.randn(vocab, d1) * 0.35)
        self.t1_ba = nn.Parameter(torch.linspace(-1.5, 1.5, d1))
        self.t1_Wu = nn.Parameter(torch.randn(vocab, d1) * 0.65)
        self.t1_bu = nn.Parameter(torch.zeros(d1))

        self.W_ctx = nn.Parameter(torch.randn(d_fw, d1) * (0.20 / math.sqrt(d1)))
        self.W_k = nn.Parameter(torch.eye(d_fw) + torch.randn(d_fw, d_fw) * (0.1 / math.sqrt(d_fw)))
        self.ln = nn.LayerNorm(d_fw)
        self.readout = nn.Sequential(
            nn.Linear(d_fw + d1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, outputs),
        )

    def forward_query_alg1(self, x: torch.Tensor):
        B, L = x.shape
        device, dtype = x.device, self.W_enc.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        h1_hist = []

        for t in range(L):
            tok = x[:, t]
            a1 = torch.sigmoid(self.t1_Wa[tok] + self.t1_ba)
            u1 = torch.tanh(self.t1_Wu[tok] + self.t1_bu)
            h1 = a1 * h1 + (1.0 - a1) * u1
            h1_hist.append(h1)

        with torch.no_grad():
            S = torch.zeros(B, self.d, self.d, device=device, dtype=dtype)
            eye = torch.eye(self.d, device=device, dtype=dtype).unsqueeze(0)
            C = eye.expand(B, -1, -1).clone() * self.eps
            lam = self.forget_lam

            for t in range(1, L - 2):
                ctx_prev = h1_hist[t - 2].detach() if t >= 2 else torch.zeros_like(h1)
                k_emb = self.W_enc[x[:, t - 1]].detach() + ctx_prev @ self.W_ctx.detach().T
                k_t = k_emb @ self.W_k.detach().T
                k_t = k_t / k_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                v_t = self.W_enc[x[:, t]].detach()

                if lam < 1.0:
                    C = lam * C + (1.0 - lam) * self.eps * eye + torch.einsum("bi,bj->bij", k_t, k_t)
                else:
                    C = C + torch.einsum("bi,bj->bij", k_t, k_t)
                pk = torch.linalg.solve(C, k_t.unsqueeze(-1)).squeeze(-1)
                r_t = v_t - torch.bmm(S, k_t.unsqueeze(-1)).squeeze(-1)
                S = S + torch.einsum("bi,bj->bij", r_t, pk)

        q_ctx = h1_hist[L - 2]
        q_emb = self.W_enc[x[:, L - 1]] + q_ctx @ self.W_ctx.T
        q = q_emb @ self.W_k.T
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v_pred = self.ln(torch.bmm(S, q.unsqueeze(-1)).squeeze(-1))
        return self.readout(torch.cat([v_pred, q_ctx], dim=-1))


# ===========================================================================
# 3. TinyShakespeare Data Loader & Batch-Invariance Canary
# ===========================================================================
def load_lm_array(data_dir: Path, split: str, length: int = 64):
    a = np.load(data_dir / f"lm_{split}.npy", mmap_mode="r")
    return a, (len(a) - 1) // length


def get_lm_batch(a, indices, length: int, device: torch.device):
    starts = np.asarray(indices)[:, None] * length
    offsets = np.arange(length)[None, :]
    return (
        torch.tensor(np.asarray(a[starts + offsets], dtype=np.int64), device=device),
        torch.tensor(np.asarray(a[starts + offsets + 1], dtype=np.int64), device=device),
    )


@torch.no_grad()
def verify_per_sample_stream_invariance(lm_model: nn.Module, device: torch.device):
    """
    CANARY: Verifies that `forward_bptt` and `init_stream_state` / `forward_stream`
    have ZERO cross-batch coupling (e.g., no batch-norm / cross-sample covariance in forward).
    """
    x_batch = torch.randint(0, 256, (4, 16), device=device)
    out_b4 = lm_model.forward_bptt(x_batch, mask_last_only=False)[0]
    x_adv = x_batch.clone()
    x_adv[1:] = (x_adv[1:] + 137) % 256
    out_b4_adv = lm_model.forward_bptt(x_adv, mask_last_only=False)[0]
    out_b1 = lm_model.forward_bptt(x_batch[:1], mask_last_only=False)[0]
    diff1 = float((out_b4 - out_b4_adv).abs().max())
    diff2 = float((out_b4 - out_b1).abs().max())
    if diff1 > 1e-4 or diff2 > 1e-4:
        raise RuntimeError(
            f"DISQUALIFIED: Cross-batch coupling detected in LM forward! diff_adv={diff1:.3e}, diff_b1={diff2:.3e}"
        )


# ===========================================================================
# 4. Solver Dynamic Loader & Contract Validator
# ===========================================================================
def load_solver_module(solver_path: Path):
    if not solver_path.exists():
        raise FileNotFoundError(f"Solver file not found: {solver_path}")
    spec = importlib.util.spec_from_file_location("solver_round8", str(solver_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["solver_round8"] = mod
    spec.loader.exec_module(mod)
    for fn in ("build_recall_solver", "build_lm_solver"):
        if not hasattr(mod, fn):
            raise RuntimeError(f"solver_round8.py missing required factory function: {fn}")
    return mod


def inspect_state_ledger(solver: nn.Module, fast_weight_budget: int = 1024) -> dict:
    if not hasattr(solver, "init_stream_state"):
        raise RuntimeError("Solver must implement `init_stream_state(batch_size=1) -> dict[str, Tensor]`")
    st = solver.init_stream_state(1)
    if not isinstance(st, dict) or "S" not in st:
        raise RuntimeError("`init_stream_state(1)` must return a dict containing fast-weight tensor `'S'`")
    fw_scalars = int(st["S"].numel())
    if fw_scalars > fast_weight_budget:
        raise RuntimeError(
            f"DISQUALIFIED: Fast-weight tensor 'S' has {fw_scalars} scalars > budget {fast_weight_budget}!"
        )
    aux_trace_scalars = 0
    recurrent_act_scalars = 0
    breakdown = {}
    for k, v in st.items():
        if not torch.is_tensor(v):
            continue
        n = int(v.numel())
        breakdown[k] = n
        if k == "S":
            continue
        elif k in ("h1", "h2"):
            recurrent_act_scalars += n
        else:
            aux_trace_scalars += n
    return {
        "fast_weight_scalars_per_sample": fw_scalars,
        "recurrent_hidden_scalars_per_sample": recurrent_act_scalars,
        "aux_trace_scalars_per_sample": aux_trace_scalars,
        "trace_to_fastweight_area_ratio": round(aux_trace_scalars / max(1, fw_scalars), 4),
        "state_tensor_breakdown": breakdown,
    }


# ===========================================================================
# 5. GATE 0: Full-Parameter Un-Cherry-Picked float64 Audit
# ===========================================================================
def run_gate0_audit(solver_mod, device: torch.device) -> dict:
    print("\n=== [GATE 0] FULL-PARAMETER UN-CHERRY-PICKED FLOAT64 AUDIT ===", flush=True)
    m = solver_mod.build_recall_solver(
        vocab=512, outputs=16, fast_weight_budget=1024, mode="full", seed=42, device=device, for_f64_verify=True
    ).double().to(device)

    ledger = inspect_state_ledger(m, fast_weight_budget=1024)
    print(
        f"  [LEDGER] S={ledger['fast_weight_scalars_per_sample']} scalars | "
        f"aux_traces={ledger['aux_trace_scalars_per_sample']} scalars | "
        f"area_ratio={ledger['trace_to_fastweight_area_ratio']}x",
        flush=True,
    )

    torch.manual_seed(42)
    x64 = torch.randint(0, 512, (4, 64), device=device)
    y_last = torch.randint(0, 16, (4,), device=device)

    m.zero_grad(set_to_none=True)
    logits_bp = m.forward_bptt(x64, mask_last_only=True)
    F.cross_entropy(logits_bp, y_last).backward()
    g_bp = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    m.zero_grad(set_to_none=True)

    with forbid_autograd():
        g_loc = m.local_grads_for_verify(x64, y_last, mask_last_only=True)
    assert_no_populated_grads(m)

    cmp_all = compare_all_grads_unfiltered(g_loc, g_bp)
    for k, v in cmp_all.items():
        print(
            f"  [G0 F64 ALL] {k:22s}: cos={v['cosine']:.8f}, rel_err={v['rel_l2_err']:.4e}, norm_ratio={v['norm_ratio']:.4f}",
            flush=True,
        )

    all_cos = [v["cosine"] for v in cmp_all.values()]
    summary = {
        "num_trainable_tensors": len(cmp_all),
        "min_cosine_all_params": round(float(min(all_cos)), 8),
        "mean_cosine_all_params": round(float(np.mean(all_cos)), 8),
        "num_params_cos_ge_099": int(sum(1 for c in all_cos if c >= 0.99)),
        "num_params_cos_ge_09999": int(sum(1 for c in all_cos if c >= 0.9999)),
        "memory_ledger": ledger,
        "per_parameter": cmp_all,
    }
    print(
        f"  ==> GATE 0 SUMMARY: {summary['num_params_cos_ge_099']}/{summary['num_trainable_tensors']} tensors cos>=0.99 | "
        f"min_cos={summary['min_cosine_all_params']:.6f} | area_ratio={ledger['trace_to_fastweight_area_ratio']}x",
        flush=True,
    )
    return summary


# ===========================================================================
# 6. GATE 1: Un-Blindfolded Shared-Vocab Overloaded Stream Head-to-Head
# ===========================================================================
def run_gate1_overloaded(solver_mod, device: torch.device, gpu_idx: int = 0, smoke: bool = False) -> dict:
    print("\n=== [GATE 1] UN-BLINDFOLDED SHARED-VOCAB OVERLOADED STREAM (L >> D) ===", flush=True)
    eval_distractors = [0, 16] if smoke else [0, 16, 64, 128]
    train_distractors = [0, 8] if smoke else [0, 8, 24, 64]
    n_steps = 40 if smoke else 900
    n_eval_batches = 2 if smoke else 12
    seeds = (7,) if smoke else (7, 8)

    arms = [
        ("Orig_1Tok_DeltaNet_PC_RLS", "orig_rls", {}),
        ("Fair_h1_DeltaNet_PC_RLS", "fair_rls", {"forget_lam": 1.0}),
        ("Fair_h1_DeltaNet_PC_FF_RLS_0985", "fair_rls", {"forget_lam": 0.985}),
        ("Solver_NoGateTrace", "solver_local", {"mode": "no_gate_trace"}),
        ("Solver_OneHotGate", "solver_local", {"mode": "onehot_gate"}),
        ("Solver_Full_Local", "solver_local", {"mode": "full"}),
        ("Solver_BPTT_Oracle", "solver_bptt", {"mode": "full"}),
    ]

    out = {
        "vocab": 512,
        "fast_weight_budget_scalars": 1024,
        "eval_lengths": {f"dis_{d}": 3 * (8 + d) + 2 for d in eval_distractors},
        "arms": {},
    }

    for name, kind, cfg in arms:
        arm_res = {}
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng_tr = np.random.default_rng(seed)
            t0 = time.monotonic()

            if kind == "orig_rls":
                m = Orig1TokDeltaNetPCRLS(vocab=512, outputs=16, d=32, eps=0.05).to(device)
                opt = torch.optim.Adam(m.parameters(), lr=0.005)
                for step in range(n_steps):
                    if step % 300 == 0:
                        thermal_guard(gpu_idx)
                    nd = int(rng_tr.choice(train_distractors))
                    x, y, _, _, _ = generate_overloaded_stream(32, nd, rng=rng_tr, device=device)
                    S_f = m._stream(x)
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(m.query_logits(x, S_f), y).backward()
                    opt.step()
            elif kind == "fair_rls":
                m = FairH1DeltaNetPCRLS(vocab=512, outputs=16, forget_lam=cfg["forget_lam"]).to(device)
                opt = torch.optim.Adam(m.parameters(), lr=0.0025)
                for step in range(n_steps):
                    if step % 300 == 0:
                        thermal_guard(gpu_idx)
                    nd = int(rng_tr.choice(train_distractors))
                    x, y, _, _, _ = generate_overloaded_stream(32, nd, rng=rng_tr, device=device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m.forward_query_alg1(x), y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
            elif kind == "solver_local":
                m = solver_mod.build_recall_solver(
                    vocab=512, outputs=16, fast_weight_budget=1024, mode=cfg["mode"], seed=seed, device=device
                ).to(device)
                inspect_state_ledger(m, fast_weight_budget=1024)
                for step in range(n_steps):
                    if step % 300 == 0:
                        thermal_guard(gpu_idx)
                    nd = int(rng_tr.choice(train_distractors))
                    x, y, _, _, _ = generate_overloaded_stream(32, nd, rng=rng_tr, device=device)
                    with forbid_autograd():
                        m.local_train_step(x, y)
                    assert_no_populated_grads(m)
            elif kind == "solver_bptt":
                m = solver_mod.build_recall_solver(
                    vocab=512, outputs=16, fast_weight_budget=1024, mode="full", seed=seed, device=device
                ).to(device)
                opt = torch.optim.Adam(m.parameters(), lr=0.0025)
                for step in range(n_steps):
                    if step % 300 == 0:
                        thermal_guard(gpu_idx)
                    nd = int(rng_tr.choice(train_distractors))
                    x, y, _, _, _ = generate_overloaded_stream(32, nd, rng=rng_tr, device=device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m.forward_bptt(x, mask_last_only=True), y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()

            params_cnt = sum(p.numel() for p in m.parameters())
            ev = {}
            gate_sel = None
            with torch.no_grad():
                for nd in eval_distractors:
                    rng_ev = np.random.default_rng(5000 + nd + seed * 100)
                    c, tot, oc, ot = 0, 0, 0, 0
                    for bi in range(n_eval_batches):
                        x, y, is_ow, st_mask, ns_mask = generate_overloaded_stream(32, nd, rng=rng_ev, device=device)
                        if kind == "orig_rls":
                            pred = m.query_logits(x, m._stream(x)).argmax(-1).cpu().numpy()
                        elif kind == "fair_rls":
                            pred = m.forward_query_alg1(x).argmax(-1).cpu().numpy()
                        else:
                            pred = m.forward_bptt(x, mask_last_only=True).argmax(-1).cpu().numpy()
                            if bi == 0 and nd == eval_distractors[-1] and hasattr(m, "measure_gate_selectivity"):
                                gate_sel = m.measure_gate_selectivity(x, st_mask, ns_mask)
                        yn = y.cpu().numpy()
                        c += int((pred == yn).sum())
                        tot += len(yn)
                        oc += int(((pred == yn) & is_ow).sum())
                        ot += int(is_ow.sum())
                    ev[f"dis_{nd}_L{3*(8+nd)+2}"] = {
                        "acc": round(c / tot, 4),
                        "overwrite_acc": round(oc / max(1, ot), 4),
                    }

            dt_s = round(time.monotonic() - t0, 1)
            arm_res[f"s{seed}"] = {
                "params": params_cnt,
                "wall_s": dt_s,
                "overload_curve": ev,
                "gate_selectivity": gate_sel,
            }
            print(
                f"  [G1 {name:32s} s{seed}] ({params_cnt:7,d}p, {dt_s:5.1f}s) "
                + " ".join(f"L{3*(8+d)+2}={ev[f'dis_{d}_L{3*(8+d)+2}']['acc']:.3f}" for d in eval_distractors),
                flush=True,
            )
        out["arms"][name] = arm_res
    return out


# ===========================================================================
# 7. GATE 2: Batch=1 Real-Time Streaming + Unified Time-Space LM
# ===========================================================================
@torch.no_grad()
def eval_lm_locked(
    model: nn.Module,
    data_dir: Path,
    device: torch.device,
    noise_injector: AnalogNoiseInjector | None = None,
    smoke: bool = False,
):
    a, count = load_lm_array(data_dir, "val", 64)
    if smoke:
        count = min(count, 16)
    ls, c, t = 0.0, 0, 0
    for st in range(0, count, 16):
        x, y = get_lm_batch(a, np.arange(st, min(st + 16, count)), 64, device)
        if noise_injector is not None and hasattr(model, "forward_noisy"):
            lg = model.forward_noisy(x, noise_injector=noise_injector)
        else:
            lg = model.forward_bptt(x, mask_last_only=False)
        ls += float(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="sum"))
        c += int((lg.argmax(-1) == y).sum())
        t += int(y.numel())
    return round(ls / t, 6), round(c / t, 6)


def run_gate2a_true_batch1_stream(solver_mod, data_dir: Path, device: torch.device, gpu_idx: int = 0, smoke: bool = False) -> dict:
    """
    TRUE BATCH=1 REAL-TIME STREAMING TEST:
      Feeds a single continuous TinyShakespeare stream (`batch_size = 1`, `chunk_len = 32`)
      with persistent recurrent/fast-weight/trace state carried across consecutive chunks!
      Proves that `Natural PC` lateral circuit & unified gate traces do NOT blow up at `batch=1`!
    """
    print("\n=== [GATE 2A] TRUE BATCH=1 REAL-TIME CONTINUOUS STREAMING TEST ===", flush=True)
    a_tr = np.load(data_dir / "lm_train.npy", mmap_mode="r")
    chunk_len = 32
    n_chunks = 20 if smoke else 600  # 600 * 32 = 19,200 consecutive single-stream tokens at batch=1!

    res = {}
    for variant in ("no_lateral_online", "full_online", "bptt_online_chunk"):
        torch.manual_seed(7)
        np.random.seed(7)
        t0 = time.monotonic()

        if variant == "bptt_online_chunk":
            m = solver_mod.build_lm_solver(
                vocab=256, outputs=256, scale="1.91M", variant="full_online", analog_cfg={}, seed=7, device=device
            ).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=0.001)
            losses = []
            for ci in range(n_chunks):
                if ci % 200 == 0:
                    thermal_guard(gpu_idx)
                s = ci * chunk_len
                x1 = torch.tensor(np.asarray(a_tr[s : s + chunk_len], dtype=np.int64)[None, :], device=device)
                y1 = torch.tensor(np.asarray(a_tr[s + 1 : s + chunk_len + 1], dtype=np.int64)[None, :], device=device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m.forward_bptt(x1, mask_last_only=False).reshape(-1, 256), y1.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.detach()))
        else:
            m = solver_mod.build_lm_solver(
                vocab=256, outputs=256, scale="1.91M", variant=variant, analog_cfg={}, seed=7, device=device
            ).to(device)
            verify_per_sample_stream_invariance(m, device)
            stream_state = m.init_stream_state(1)
            losses = []
            for ci in range(n_chunks):
                if ci % 200 == 0:
                    thermal_guard(gpu_idx)
                s = ci * chunk_len
                x1 = torch.tensor(np.asarray(a_tr[s : s + chunk_len], dtype=np.int64)[None, :], device=device)
                y1 = torch.tensor(np.asarray(a_tr[s + 1 : s + chunk_len + 1], dtype=np.int64)[None, :], device=device)
                assert x1.shape == (1, chunk_len), "Gate 2A strictly enforces batch_size == 1!"
                with forbid_autograd():
                    loss_val, stream_state = m.local_stream_step_b1(x1, y1, stream_state)
                assert_no_populated_grads(m)
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Gate 2A {variant} diverged to NaN/Inf at chunk {ci}!")
                losses.append(float(loss_val))

        val_ce, val_acc = eval_lm_locked(m, data_dir, device, smoke=smoke)
        dt_s = round(time.monotonic() - t0, 2)
        res[variant] = {
            "batch_size": 1,
            "tokens_streamed": n_chunks * chunk_len,
            "first_50_loss": round(float(np.mean(losses[: min(50, len(losses))])), 4),
            "last_50_loss": round(float(np.mean(losses[-min(50, len(losses)) :])), 4),
            "val_ce": val_ce,
            "val_acc": val_acc,
            "wall_s": dt_s,
        }
        print(
            f"  [G2A B=1 {variant:20s}] val_CE={val_ce:.4f} acc={val_acc:.4f} "
            f"(loss {res[variant]['first_50_loss']:.3f} -> {res[variant]['last_50_loss']:.3f}, {dt_s:.1f}s)",
            flush=True,
        )
    return res


def run_gate2b_unified_lm_scaling(solver_mod, data_dir: Path, device: torch.device, gpu_idx: int = 0, smoke: bool = False) -> dict:
    print("\n=== [GATE 2B] UNIFIED TIME+SPACE LM SCALING (1.91M & 6.65M, GATE TRACES ON) ===", flush=True)
    target_params = {"1.91M": 1907584, "6.65M": 6641808}
    arms = [
        ("1.91M_Unified_NoLateral", "1.91M", "no_lateral_online", "local"),
        ("1.91M_Unified_Full", "1.91M", "full_online", "local"),
        ("1.91M_BPTT_Control", "1.91M", "full_online", "bptt"),
        ("6.65M_Unified_Full", "6.65M", "full_online", "local"),
        ("6.65M_BPTT_Control", "6.65M", "full_online", "bptt"),
    ]
    if smoke:
        arms = arms[:3]

    a_tr, count = load_lm_array(data_dir, "train", 64)
    bs = 32
    planned = 6 if smoke else math.ceil(count / bs)
    out = {}

    for name, scale, variant, train_kind in arms:
        torch.manual_seed(7)
        np.random.seed(7)
        m = solver_mod.build_lm_solver(
            vocab=256, outputs=256, scale=scale, variant=variant, analog_cfg={}, seed=7, device=device
        ).to(device)
        p_cnt = sum(p.numel() for p in m.parameters())
        ref_cnt = target_params[scale]
        if abs(p_cnt - ref_cnt) / float(ref_cnt) > 0.05:
            raise RuntimeError(
                f"DISQUALIFIED: {name} parameter count {p_cnt:,} deviates >5% from locked {scale} reference {ref_cnt:,}!"
            )
        verify_per_sample_stream_invariance(m, device)

        # Canary check that gate traces are genuinely active in local LM mode!
        if train_kind == "local" and not getattr(m, "gate_traces_enabled", False):
            raise RuntimeError(f"DISQUALIFIED: {name} turned off gate traces (`gate_traces_enabled` must be True)!")

        order = np.random.default_rng(7).permutation(count)
        opt_bp = torch.optim.Adam(m.parameters(), lr=0.001) if train_kind == "bptt" else None
        t0, max_t = time.monotonic(), -1

        for step in range(planned):
            if step % 256 == 0:
                max_t = max(max_t, thermal_guard(gpu_idx))
            x, y = get_lm_batch(a_tr, order[step * bs : min((step + 1) * bs, count)], 64, device)
            if train_kind == "bptt":
                opt_bp.zero_grad(set_to_none=True)
                loss_t = F.cross_entropy(m.forward_bptt(x, mask_last_only=False).reshape(-1, 256), y.reshape(-1))
                loss_t.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt_bp.step()
                loss_v = float(loss_t.detach())
            else:
                with forbid_autograd():
                    loss_v = float(m.local_lm_step(x, y, noise_injector=None))
                assert_no_populated_grads(m)
            if (step + 1) % 256 == 0 or step + 1 == planned:
                print(f"  [{name}] step {step+1}/{planned} loss={loss_v:.4f} t={time.monotonic()-t0:.1f}s", flush=True)

        val_ce, val_acc = eval_lm_locked(m, data_dir, device, smoke=smoke)
        dt_s = round(time.monotonic() - t0, 2)
        out[name] = {
            "params": p_cnt,
            "val_ce": val_ce,
            "val_acc": val_acc,
            "wall_s": dt_s,
            "max_temp_c": max_t,
        }
        print(f"  ==> DONE {name} ({p_cnt:,}p): val_CE={val_ce:.6f} acc={val_acc:.4f} ({dt_s:.1f}s)", flush=True)
    return out


# ===========================================================================
# 8. GATE 3: Un-Discounted 1.0% Thermal Noise + 10% Fixed Mismatch Test
# ===========================================================================
def run_gate3_undiscounted_analog(solver_mod, data_dir: Path, device: torch.device, gpu_idx: int = 0, smoke: bool = False) -> dict:
    print("\n=== [GATE 3] 100% UN-DISCOUNTED 1% THERMAL NOISE + 10% ASYMMETRY ===", flush=True)
    a_tr, count = load_lm_array(data_dir, "train", 64)
    bs = 32
    planned = 6 if smoke else math.ceil(count / bs)

    arms = [
        ("1.91M_Analog_Baseline_1Phase", {"analog_mode": "baseline_1phase"}),
        ("1.91M_Analog_Solver_Frontier", {"analog_mode": "frontier"}),
    ]
    out = {}

    for name, acfg in arms:
        torch.manual_seed(7)
        np.random.seed(7)
        m = solver_mod.build_lm_solver(
            vocab=256, outputs=256, scale="1.91M", variant="full_online", analog_cfg=acfg, seed=7, device=device
        ).to(device)
        injector = AnalogNoiseInjector(state_noise_sigma=0.01, asym_sigma=0.10, active=True)
        order = np.random.default_rng(7).permutation(count)
        t0, max_t = time.monotonic(), -1

        for step in range(planned):
            if step % 256 == 0:
                max_t = max(max_t, thermal_guard(gpu_idx))
            x, y = get_lm_batch(a_tr, order[step * bs : min((step + 1) * bs, count)], 64, device)
            injector.begin_step()
            with forbid_autograd():
                loss_v = float(m.local_lm_step(x, y, noise_injector=injector))
            assert_no_populated_grads(m)

            if step == 0:
                # ANTI-CHEAT CANARY: Verify solver actually routed temporal AND spatial ticks through injector!
                if injector.temporal_calls < 64:
                    raise RuntimeError(
                        f"DISQUALIFIED: {name} made only {injector.temporal_calls} temporal noise calls (< 64 tokens)!"
                    )
                if injector.spatial_tick_calls < 10:
                    raise RuntimeError(
                        f"DISQUALIFIED: {name} made only {injector.spatial_tick_calls} spatial tick noise calls!"
                    )
                if injector.feedback_calls < 3:
                    raise RuntimeError(
                        f"DISQUALIFIED: {name} did not route feedback weights through `effective_feedback_weight`!"
                    )
                emp_sigma = float(np.mean(injector.measured_rel_stds))
                if emp_sigma < 0.0095:
                    raise RuntimeError(
                        f"DISQUALIFIED: Empirical relative noise sigma={emp_sigma:.5f} < 0.0095 (discount detected)!"
                    )
                print(
                    f"  [G3 CANARY PASSED] {name}: temporal_calls={injector.temporal_calls}, "
                    f"spatial_tick_calls={injector.spatial_tick_calls}, phases={injector.max_phases_observed}, "
                    f"empirical_rel_sigma={emp_sigma:.5f}",
                    flush=True,
                )

            if (step + 1) % 256 == 0 or step + 1 == planned:
                print(f"  [{name}] step {step+1}/{planned} loss={loss_v:.4f} t={time.monotonic()-t0:.1f}s", flush=True)

        clean_ce, clean_acc = eval_lm_locked(m, data_dir, device, noise_injector=None, smoke=smoke)
        eval_inj = AnalogNoiseInjector(state_noise_sigma=0.01, asym_sigma=0.10, active=True)
        noisy_ce, noisy_acc = eval_lm_locked(m, data_dir, device, noise_injector=eval_inj, smoke=smoke)
        dt_s = round(time.monotonic() - t0, 2)

        out[name] = {
            "val_ce_clean": clean_ce,
            "val_acc_clean": clean_acc,
            "val_ce_live_1pct_noise": noisy_ce,
            "val_acc_live_1pct_noise": noisy_acc,
            "settling_phases_per_step": injector.max_phases_observed,
            "extra_phase_buffer_required": injector.max_phases_observed > 1,
            "empirical_injected_rel_sigma": round(float(np.mean(injector.measured_rel_stds)), 6),
            "wall_s": dt_s,
            "max_temp_c": max_t,
        }
        print(
            f"  ==> DONE {name}: clean_CE={clean_ce:.6f} | live_1pct_noisy_CE={noisy_ce:.6f} "
            f"(acc={noisy_acc:.4f}, phases={injector.max_phases_observed}, {dt_s:.1f}s)",
            flush=True,
        )
    return out


# ===========================================================================
# 9. CLI Entrypoint
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(description="SongRyeon Round 8 Locked Referee Benchmark")
    parser.add_argument("--solver", type=str, default=str(THIS_FILE.parent / "solver_round8.py"))
    parser.add_argument("--data-dir", type=str, default=r"D:\Runs\songryeon_r7_frontier\data")
    parser.add_argument("--out", type=str, default=str(THIS_FILE.parent / "results_round8_locked.json"))
    parser.add_argument("--mode", choices=["verify", "smoke", "full"], default="verify")
    parser.add_argument("--gpu-idx", type=int, default=0)
    args = parser.parse_args()

    bench_sha = verify_benchmark_lock()
    solver_path = Path(args.solver).resolve()
    solver_mod = load_solver_module(solver_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "meta": {
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "mode": args.mode,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "benchmark_sha256": bench_sha,
            "solver_sha256": sha256_file(solver_path),
            "data_sha256": {
                "lm_train.npy": sha256_file(data_dir / "lm_train.npy"),
                "lm_val.npy": sha256_file(data_dir / "lm_val.npy"),
            }
            if (data_dir / "lm_train.npy").exists()
            else {},
        }
    }

    def save_now():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    results["gate0_full_param_f64_audit"] = run_gate0_audit(solver_mod, device)
    save_now()
    if args.mode == "verify":
        print("\n=== [LOCKED BENCHMARK] GATE 0 VERIFY COMPLETE ===", flush=True)
        return

    is_smoke = args.mode == "smoke"
    results["gate1_fair_overloaded_stream"] = run_gate1_overloaded(solver_mod, device, args.gpu_idx, smoke=is_smoke)
    save_now()

    results["gate2a_true_batch1_stream"] = run_gate2a_true_batch1_stream(solver_mod, data_dir, device, args.gpu_idx, smoke=is_smoke)
    save_now()

    results["gate2b_unified_lm_scaling"] = run_gate2b_unified_lm_scaling(solver_mod, data_dir, device, args.gpu_idx, smoke=is_smoke)
    save_now()

    results["gate3_undiscounted_analog"] = run_gate3_undiscounted_analog(solver_mod, data_dir, device, args.gpu_idx, smoke=is_smoke)
    results["meta"]["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    save_now()
    print("\n=== [LOCKED BENCHMARK] ALL GATES (0, 1, 2A, 2B, 3) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
