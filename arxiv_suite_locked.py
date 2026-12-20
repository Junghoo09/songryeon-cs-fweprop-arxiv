"""
SongRyeon arXiv 5-Seed Pre-Registered Referee Suite (arxiv_suite_locked.py)
===========================================================================
Author / Referee : Meokbit (먹빛, Independent Audit & Referee Session)
Governance       : READ-ONLY SHA-256 LOCKED HARNESS (`arxiv_suite_locked.sha256`).
                   Solver agent (Yeonseo) MUST NOT edit, wrap, or monkey-patch
                   this file. Solver provides ONLY `solver_round8.py` implementing
                   `ARXIV_SOLVER_SPEC.md`.

Pre-Registered 5-Suite Experimental Design (`arxiv_experiment_plan.md`):
  [E1] Full-Parameter float64 Gradient Audit, 3-Way Key-Trace Dissection,
       and On-Chip Trace-Area vs Accuracy Pareto Sweep (`R in {2, 4, 6, 12, 24}`, 5 seeds)
  [E2] 3 Associative-Memory Benchmarks (`Overloaded_Shared64` up to L=818,
       `MQAR_V2048` Arora et al. ICLR 2024 multi-query vocab-2048,
       `Selective_Copying` Gu & Dao Mamba 2024 irregular spacing)
       x 8 Steel-Manned Equal-Tuned Models x 5 Seeds (`7, 8, 9, 10, 11`)
  [E3] True `batch=1` Continuous Streaming & Unified Time+Space Char-LM Ablations
       across TWO Corpora (`TinyShakespeare` + `Penn Treebank Char-PTB`) x 5 Seeds
  [E4] Neuromorphic Hardware Failure-Boundary Sweeps (Undiscounted Thermal Noise
       `0%..5%`, Synaptic Asymmetry `0%..30% + DFA`, Low-Bit Quantization
       `FP32 / BF16 / INT8 / INT4`, and Empirical `O(1)` vs `O(L)` Memory Scaling
       at `L in {64, 256, 1024, 4096}`)
  [E5] Automated Honest Failure-Boundary & Limitations Ledger (auto-extracted
       short-horizon RLS parity, local-vs-BPTT approximation gap, and analog/INT4
       collapse thresholds with zero cherry-picking)

Multi-GPU Sharded Execution (Atlas `3 x RTX 3090` Full Load):
  - Coordinator (`--gpus 0,1,2`) verifies self SHA-256 lock, builds a deterministic
    manifest of atomic jobs, balances load across GPUs via Longest-Processing-Time
    (LPT) scheduling, spawns isolated per-GPU worker subprocesses (`CUDA_VISIBLE_DEVICES`),
    checkpoints every completed job atomically to `<out_dir>/jobs/<job_id>.json`
    (crash-resumable via `--resume`), and aggregates 5-seed `mean +/- std` tables into
    `<out_dir>/results_arxiv_5seed_locked.json`.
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
# 1. Referee-Controlled Hardware Perturbation Hooks (Noise, Asymmetry, Quantizer)
# ===========================================================================
class AnalogNoiseInjector:
    """
    Referee-owned physical perturbation hook:
      - Un-discounted dynamic thermal noise (`state_noise_sigma` * max(rms(x), 0.25))
        injected independently at every temporal step and every spatial settling tick
        (and independently across +beta / -beta phases).
      - Deterministic fixed device mismatch (`asym_sigma`), OR 100% independent frozen
        random feedback matrix (`dfa_random_feedback=True`, Frobenius-norm matched).
    """

    def __init__(
        self,
        state_noise_sigma: float = 0.01,
        asym_sigma: float = 0.10,
        dfa_random_feedback: bool = False,
        active: bool = True,
    ):
        self.state_noise_sigma = float(state_noise_sigma)
        self.asym_sigma = float(asym_sigma)
        self.dfa_random_feedback = bool(dfa_random_feedback)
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
        key = (site_key, tuple(W.shape), str(W.device), str(W.dtype), self.dfa_random_feedback)
        if self.dfa_random_feedback:
            if key not in self._mismatch_cache:
                g = torch.Generator(device="cpu")
                seed = int(hashlib.sha256((site_key + "_dfa").encode("utf-8")).hexdigest()[:12], 16) % (2**31 - 1)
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
            seed = int(hashlib.sha256(site_key.encode("utf-8")).hexdigest()[:12], 16) % (2**31 - 1)
            g.manual_seed(seed)
            m = torch.randn(W.shape, generator=g, dtype=torch.float32).to(device=W.device, dtype=W.dtype)
            self._mismatch_cache[key] = m
        return W * (1.0 + self.asym_sigma * self._mismatch_cache[key])


class RefereeQuantizer:
    """
    Referee-enforced uniform conductance / state quantizer (`FP32`, `BF16`, `INT8`, `INT4`).
    Snaps all trainable weights and persistent state buffers onto discrete hardware levels
    after every update step and prior to evaluation.
    """

    def __init__(self, precision: str = "FP32"):
        assert precision in ("FP32", "BF16", "INT8", "INT4"), f"Unknown precision: {precision}"
        self.precision = precision

    def quantize_tensor(self, x: torch.Tensor) -> torch.Tensor:
        if self.precision == "FP32" or (not torch.is_floating_point(x)):
            return x
        if self.precision == "BF16":
            return x.to(torch.bfloat16).to(x.dtype)
        qmax = 127.0 if self.precision == "INT8" else 7.0
        amax = x.detach().abs().amax().clamp_min(1e-8)
        scale = amax / qmax
        return (x / scale).round().clamp(-qmax, qmax) * scale

    @torch.no_grad()
    def quantize_model_(self, model: nn.Module):
        if self.precision == "FP32":
            return
        for p in model.parameters():
            p.copy_(self.quantize_tensor(p))
        for b_name, buf in model.named_buffers():
            if torch.is_floating_point(buf) and ("M_lat" in b_name):
                buf.copy_(self.quantize_tensor(buf))

    @torch.no_grad()
    def quantize_state_dict(self, st: dict) -> dict:
        if self.precision == "FP32":
            return st
        return {k: (self.quantize_tensor(v) if torch.is_tensor(v) else v) for k, v in st.items()}


# ===========================================================================
# 2. Three Associative Memory Benchmarks (E1 & E2)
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
    """Benchmark 1: Shared-Vocab Context-Tagged Overloaded Recall (64 shared keys > D=32, V=512)."""
    if rng is None:
        rng = np.random.default_rng(0)
    n_events = n_pairs + n_distractors
    L = 3 * n_events + 2
    x = np.zeros((batch_size, L), dtype=np.int64)
    y = np.zeros((batch_size,), dtype=np.int64)
    is_ow = np.zeros((batch_size,), dtype=np.bool_)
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


def generate_mqar_v2048_stream(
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
    Benchmark 2: Multi-Query Associative Recall (`MQAR_V2048`, Arora et al. ICLR 2024 Zoology).
      - Tests large vocabulary `V = 2,048` (exposing O(V) trace blowup in token-ID gates vs O(1) in SongRyeon!),
      - Multiple intermediate query-response events `(INTER_Q, q_j, ans_j)` occur throughout the stream
        alongside background filler pairs `(FILL_TAG, k_noise, v_noise)` drawn from the SAME 128-key pool
        and wide-vocab filler tokens `200..2040`, followed by terminal query `(FINAL_Q, q_star)` at `L-2, L-1`.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    DEF_TAG = vocab - 4    # 2044
    FILL_TAG = vocab - 3   # 2045
    INTER_Q = vocab - 2    # 2046
    FINAL_Q = vocab - 1    # 2047
    val_offset = n_keys    # 128..143

    assert (seq_len - 2) % 3 == 0 or seq_len >= 64
    n_triplets = (seq_len - 2) // 3
    pad_front = (seq_len - 2) - 3 * n_triplets

    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.zeros((batch_size,), dtype=np.int64)
    is_ow = np.zeros((batch_size,), dtype=np.bool_)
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

        max_def_span = max(n_kv, int(0.65 * n_triplets))
        def_slots = sorted(rng.choice(max_def_span, size=n_kv, replace=False).tolist())
        def_map = {s: kv_defs[i] for i, s in enumerate(def_slots)}

        # Schedule intermediate queries after first definition!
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
                st_mask[b, pos + 2] = True
            elif slot in inter_slots and len(live_kv) > 0:
                qk_i = int(rng.choice(list(live_kv.keys())))
                x[b, pos] = INTER_Q
                x[b, pos + 1] = qk_i
                x[b, pos + 2] = val_offset + live_kv[qk_i]
            else:
                if rng.random() < 0.65:
                    # Same-pool distractor pair
                    x[b, pos] = FILL_TAG
                    x[b, pos + 1] = int(rng.integers(0, n_keys))
                    x[b, pos + 2] = val_offset + int(rng.integers(0, n_vals))
                    ns_mask[b, pos + 2] = True
                else:
                    # Wide-vocab filler triplet (200..2040)
                    x[b, pos : pos + 3] = rng.integers(200, vocab - 10, size=3)
            pos += 3

        qk_final = int(rng.choice(list(live_kv.keys())))
        x[b, pos] = FINAL_Q
        x[b, pos + 1] = qk_final
        y[b] = live_kv[qk_final]
        is_ow[b] = qk_final == ow_k

    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
        is_ow,
        st_mask,
        ns_mask,
    )


def generate_selective_copying_stream(
    batch_size: int,
    seq_len: int,
    n_memorize: int = 8,
    n_vals: int = 16,
    vocab: int = 512,
    rng=None,
    device=None,
):
    """
    Benchmark 3: Irregular-Spacing Selective Copying (Gu & Dao, Mamba 2024).
      - `n_memorize = 8` signal tokens from `64..79` appear at irregular random positions
        as `(<SIG_TAG>, item_j)` with NO explicit key token!
      - All non-signal intervals are filled with variable-length runs of `(<BLANK_TAG>, noise_item)`
        drawn from the EXACT SAME `64..79` token pool!
      - At `L-2, L-1`, `(<COPY_QUERY_TAG>, order_slot_j)` (`order_slot_j in 0..7`) asks for the
        `j`-th arrived signal token in exact arrival order (requiring both selective write-gating
        and internal order tracking without explicit keys!).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    SIG_TAG = 508
    BLANK_TAG = 509
    COPY_Q_TAG = 510
    val_offset = 64

    n_pairs_total = (seq_len - 2) // 2
    pad_front = (seq_len - 2) - 2 * n_pairs_total
    assert n_pairs_total >= n_memorize

    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.zeros((batch_size,), dtype=np.int64)
    is_ow = np.zeros((batch_size,), dtype=np.bool_)
    st_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    ns_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)

    for b in range(batch_size):
        if pad_front > 0:
            x[b, :pad_front] = BLANK_TAG
        max_sig_span = max(n_memorize, int(0.80 * n_pairs_total))
        sig_slots = sorted(rng.choice(max_sig_span, size=n_memorize, replace=False).tolist())
        sig_vals = rng.integers(0, n_vals, size=n_memorize)
        sig_map = {s: int(sig_vals[i]) for i, s in enumerate(sig_slots)}

        pos = pad_front
        for slot in range(n_pairs_total):
            if slot in sig_map:
                x[b, pos] = SIG_TAG
                x[b, pos + 1] = val_offset + sig_map[slot]
                st_mask[b, pos + 1] = True
            else:
                x[b, pos] = BLANK_TAG
                x[b, pos + 1] = val_offset + int(rng.integers(0, n_vals))
                ns_mask[b, pos + 1] = True
            pos += 2

        ask_order = int(rng.integers(0, n_memorize))
        x[b, pos] = COPY_Q_TAG
        x[b, pos + 1] = ask_order  # slot 0..7
        y[b] = int(sig_vals[ask_order])
        is_ow[b] = ask_order >= (n_memorize // 2)

    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(y, dtype=torch.long, device=device),
        is_ow,
        st_mask,
        ns_mask,
    )


def sample_task_batch(task_name: str, batch_size: int, level_param: int, rng, device):
    if task_name == "overloaded_shared64":
        return generate_overloaded_stream(batch_size, n_distractors=level_param, rng=rng, device=device)
    elif task_name == "mqar_v2048":
        return generate_mqar_v2048_stream(batch_size, seq_len=level_param, rng=rng, device=device)
    elif task_name == "selective_copying":
        return generate_selective_copying_stream(batch_size, seq_len=level_param, rng=rng, device=device)
    else:
        raise ValueError(f"Unknown recall task: {task_name}")


TASK_SPECS = {
    "overloaded_shared64": {
        "vocab": 512,
        "outputs": 16,
        "train_levels": [0, 8, 24, 64],
        "eval_levels": [0, 16, 64, 128, 264],  # L = 26, 74, 218, 410, 818 (4x OOD!)
        "smoke_train_levels": [0, 8],
        "smoke_eval_levels": [0, 16],
        "level_label": lambda d: f"L{3*(8+d)+2}",
    },
    "mqar_v2048": {
        "vocab": 2048,
        "outputs": 16,
        "train_levels": [64, 128, 256],
        "eval_levels": [64, 128, 256, 512],
        "smoke_train_levels": [64],
        "smoke_eval_levels": [64, 128],
        "level_label": lambda L: f"L{L}",
    },
    "selective_copying": {
        "vocab": 512,
        "outputs": 16,
        "train_levels": [64, 128, 256],
        "eval_levels": [64, 128, 256, 512],
        "smoke_train_levels": [64],
        "smoke_eval_levels": [64, 128],
        "level_label": lambda L: f"L{L}",
    },
}


# ===========================================================================
# 3. Steel-Manned External & Internal Baselines (E2)
# ===========================================================================
class FairH1DeltaNetPCRLS(nn.Module):
    """Un-blindfolded Morrill & Zemel (Oct 2026) DeltaNet-PC RLS / PSD-Stabilized FF-RLS."""

    def __init__(
        self,
        vocab: int = 512,
        outputs: int = 16,
        d1: int = 128,
        d_fw: int = 32,
        width: int = 168,
        eps: float = 0.05,
        forget_lam: float = 1.0,
    ):
        super().__init__()
        self.vocab, self.outputs, self.d1, self.d = vocab, outputs, d1, d_fw
        self.eps, self.forget_lam = eps, forget_lam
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
            lam = self.forget_lam
            for t in range(1, L - 2):
                ctx_prev = h1_hist[t - 2].detach() if t >= 2 else torch.zeros_like(h1)
                k_emb = (e_seq[:, t - 1].detach() @ self.W_enc.detach()) + ctx_prev @ self.W_ctx.detach().T
                k_t = k_emb @ self.W_k.detach().T
                k_t = k_t / k_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                v_t = e_seq[:, t].detach() @ self.W_enc.detach()
                if lam < 1.0:
                    C = lam * C + (1.0 - lam) * self.eps * eye + torch.einsum("bi,bj->bij", k_t, k_t)
                else:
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


class VectorOnlyLocalRecurrentBaseline(nn.Module):
    """
    Parameter-Matched (~98K params) Vector-State Local Recurrent Baseline (ZERO matrix fast weights S!):
      - `mode="tpc_rtrl"`: 2-layer multi-timescale gated leaky integrator (`d1=160, d2=64`)
        trained with exact forward diagonal RTRL/e-prop traces + exact top-down readout feedback (`0% autograd`).
      - `mode="eprop_rflo"`: Bellec et al. (2020) / Murray (2019) RFLO baseline using frozen random
        broadcast feedback weights (`B_rand`) + local presynaptic eligibility traces (`0% autograd`).
    """

    def __init__(self, vocab: int = 512, outputs: int = 16, mode: str = "tpc_rtrl", lr: float = 0.0025):
        super().__init__()
        assert mode in ("tpc_rtrl", "eprop_rflo")
        self.vocab, self.outputs, self.mode = vocab, outputs, mode
        self.d_emb, self.d1, self.d2, self.width = 64, 160, 64, 168
        emb = torch.randn(vocab, self.d_emb)
        emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_k, _ = torch.linalg.qr(torch.randn(self.d_emb, self.d_emb))
        emb[: min(vocab, self.d_emb)] = q_k[: min(vocab, self.d_emb)]
        self.register_buffer("sensory", emb * math.sqrt(self.d_emb))

        s1, s2 = 1.0 / math.sqrt(self.d_emb), 1.0 / math.sqrt(self.d1)
        self.t1_Wa = nn.Parameter(torch.randn(self.d_emb, self.d1) * (0.3 * s1))
        self.t1_ba = nn.Parameter(torch.linspace(-3.0, 3.0, self.d1))
        self.t1_Wu = nn.Parameter(torch.randn(self.d_emb, self.d1) * (0.9 * s1))
        self.t1_bu = nn.Parameter(torch.zeros(self.d1))

        self.t2_Wa = nn.Parameter(torch.randn(self.d1, self.d2) * (0.4 * s2))
        self.t2_ba = nn.Parameter(torch.linspace(-0.5, 3.2, self.d2))
        self.t2_Wu = nn.Parameter(torch.randn(self.d1, self.d2) * (0.9 * s2))
        self.t2_bu = nn.Parameter(torch.zeros(self.d2))

        d_u = self.d1 + self.d2
        self.W1 = nn.Parameter(torch.randn(self.width, d_u) / math.sqrt(d_u))
        self.b1 = nn.Parameter(torch.zeros(self.width))
        self.W_out = nn.Parameter(torch.randn(outputs, self.width) / math.sqrt(self.width))
        self.b_out = nn.Parameter(torch.zeros(outputs))

        # Fixed random broadcast matrix for RFLO / broadcast e-prop
        self.register_buffer("B_rflo", torch.randn(outputs, d_u) / math.sqrt(d_u))
        self.lr = lr
        self._m = {}
        self._v = {}
        self._step = 0

    def forward_eval(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        h2 = torch.zeros(B, self.d2, device=device, dtype=dtype)
        e_seq = self.sensory[x]
        for t in range(L):
            et = e_seq[:, t]
            a1 = torch.sigmoid(et @ self.t1_Wa + self.t1_ba)
            u1 = torch.tanh(et @ self.t1_Wu + self.t1_bu)
            h1 = a1 * h1 + (1.0 - a1) * u1
            a2 = torch.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
            u2 = torch.tanh(h1 @ self.t2_Wu + self.t2_bu)
            h2 = a2 * h2 + (1.0 - a2) * u2
        u = torch.cat([h1, h2], dim=-1)
        act1 = torch.tanh(u @ self.W1.T + self.b1)
        return act1 @ self.W_out.T + self.b_out

    @torch.no_grad()
    def local_train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        B, L = x.shape
        device, dtype = x.device, self.t1_Wa.dtype
        h1 = torch.zeros(B, self.d1, device=device, dtype=dtype)
        h2 = torch.zeros(B, self.d2, device=device, dtype=dtype)
        e1_Wa = torch.zeros(B, self.d_emb, self.d1, device=device, dtype=dtype)
        e1_Wu = torch.zeros(B, self.d_emb, self.d1, device=device, dtype=dtype)
        e1_ba = torch.zeros(B, self.d1, device=device, dtype=dtype)
        e1_bu = torch.zeros(B, self.d1, device=device, dtype=dtype)
        e2_Wa = torch.zeros(B, self.d1, self.d2, device=device, dtype=dtype)
        e2_Wu = torch.zeros(B, self.d1, self.d2, device=device, dtype=dtype)
        e2_ba = torch.zeros(B, self.d2, device=device, dtype=dtype)
        e2_bu = torch.zeros(B, self.d2, device=device, dtype=dtype)

        e_seq = self.sensory[x]
        pa2 = pu2 = None
        for t in range(L):
            et = e_seq[:, t]
            h1_p = h1
            a1 = torch.sigmoid(et @ self.t1_Wa + self.t1_ba)
            u1 = torch.tanh(et @ self.t1_Wu + self.t1_bu)
            h1 = a1 * h1_p + (1.0 - a1) * u1
            pa1 = a1 * (1.0 - a1) * (h1_p - u1)
            pu1 = (1.0 - a1) * (1.0 - u1 * u1)
            e1_Wa.mul_(a1.unsqueeze(1)).add_(et.unsqueeze(2) * pa1.unsqueeze(1))
            e1_Wu.mul_(a1.unsqueeze(1)).add_(et.unsqueeze(2) * pu1.unsqueeze(1))
            e1_ba.mul_(a1).add_(pa1)
            e1_bu.mul_(a1).add_(pu1)

            h2_p = h2
            a2 = torch.sigmoid(h1 @ self.t2_Wa + self.t2_ba)
            u2 = torch.tanh(h1 @ self.t2_Wu + self.t2_bu)
            h2 = a2 * h2_p + (1.0 - a2) * u2
            pa2 = a2 * (1.0 - a2) * (h2_p - u2)
            pu2 = (1.0 - a2) * (1.0 - u2 * u2)
            e2_Wa.mul_(a2.unsqueeze(1)).add_(h1.unsqueeze(2) * pa2.unsqueeze(1))
            e2_Wu.mul_(a2.unsqueeze(1)).add_(h1.unsqueeze(2) * pu2.unsqueeze(1))
            e2_ba.mul_(a2).add_(pa2)
            e2_bu.mul_(a2).add_(pu2)

        u = torch.cat([h1, h2], dim=-1)
        pre1 = u @ self.W1.T + self.b1
        act1 = torch.tanh(pre1)
        logits = act1 @ self.W_out.T + self.b_out
        loss = float(F.cross_entropy(logits, y))
        y_oh = torch.zeros_like(logits)
        y_oh.scatter_(1, y.unsqueeze(1), 1.0)
        e_out = (F.softmax(logits, dim=-1) - y_oh) / float(B)

        g_W_out = e_out.T @ act1
        g_b_out = e_out.sum(dim=0)
        d_act1 = (e_out @ self.W_out) * (1.0 - act1 * act1)
        g_W1 = d_act1.T @ u
        g_b1 = d_act1.sum(dim=0)

        if self.mode == "eprop_rflo":
            du = e_out @ self.B_rflo
        else:
            du = d_act1 @ self.W1

        d1 = du[:, : self.d1].clone()
        d2 = du[:, self.d1 :]
        if self.mode == "tpc_rtrl":
            d1.add_((d2 * pa2) @ self.t2_Wa.T + (d2 * pu2) @ self.t2_Wu.T)

        grads = {
            "W_out": g_W_out,
            "b_out": g_b_out,
            "W1": g_W1,
            "b1": g_b1,
            "t2_Wa": (e2_Wa * d2.unsqueeze(1)).sum(dim=0),
            "t2_Wu": (e2_Wu * d2.unsqueeze(1)).sum(dim=0),
            "t2_ba": (e2_ba * d2).sum(dim=0),
            "t2_bu": (e2_bu * d2).sum(dim=0),
            "t1_Wa": (e1_Wa * d1.unsqueeze(1)).sum(dim=0),
            "t1_Wu": (e1_Wu * d1.unsqueeze(1)).sum(dim=0),
            "t1_ba": (e1_ba * d1).sum(dim=0),
            "t1_bu": (e1_bu * d1).sum(dim=0),
        }
        self._step += 1
        bc1, bc2 = 1.0 - 0.9**self._step, 1.0 - 0.999**self._step
        for n, p in self.named_parameters():
            g = grads[n].clamp(-0.05, 0.05)
            if n not in self._m:
                self._m[n] = torch.zeros_like(p)
                self._v[n] = torch.zeros_like(p)
            self._m[n].mul_(0.9).add_(g, alpha=0.1)
            self._v[n].mul_(0.999).addcmul_(g, g, value=0.001)
            p.addcdiv_(self._m[n] / bc1, (self._v[n] / bc2).sqrt().add_(1e-8), value=-self.lr)
        return loss


# ===========================================================================
# 4. Solver Loader, Signature Adapter, State Ledger & LM Invariance Canary
# ===========================================================================
def load_solver_module(solver_path: Path):
    if not solver_path.exists():
        raise FileNotFoundError(f"Solver file not found: {solver_path}")
    spec = importlib.util.spec_from_file_location("solver_arxiv", str(solver_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["solver_arxiv"] = mod
    spec.loader.exec_module(mod)
    for fn in ("build_recall_solver", "build_lm_solver"):
        if not hasattr(mod, fn):
            raise RuntimeError(f"{solver_path.name} missing required factory function: {fn}")
    return mod


def build_recall_flexible(
    solver_mod,
    vocab: int,
    outputs: int,
    fast_weight_budget: int,
    mode: str,
    seed: int,
    device: torch.device,
    for_f64_verify: bool = False,
    gate_rank: int | None = None,
    key_mode: str = "default",
    strict_e1_kwargs: bool = False,
) -> nn.Module:
    sig = inspect.signature(solver_mod.build_recall_solver)
    kwargs = dict(
        vocab=vocab,
        outputs=outputs,
        fast_weight_budget=fast_weight_budget,
        mode=mode,
        seed=seed,
        device=device,
        for_f64_verify=for_f64_verify,
    )
    if gate_rank is not None:
        if "gate_rank" in sig.parameters:
            kwargs["gate_rank"] = gate_rank
        elif strict_e1_kwargs:
            raise RuntimeError(
                "Solver `build_recall_solver` must accept optional `gate_rank` kwarg for full E1 Pareto sweep (see ARXIV_SOLVER_SPEC.md)!"
            )
    if key_mode != "default":
        if "key_mode" in sig.parameters:
            kwargs["key_mode"] = key_mode
        elif strict_e1_kwargs and key_mode != "frozen_ortho":
            raise RuntimeError(
                "Solver `build_recall_solver` must accept optional `key_mode` kwarg for full E1 key dissection (see ARXIV_SOLVER_SPEC.md)!"
            )

    m = solver_mod.build_recall_solver(**kwargs).to(device)
    if key_mode == "frozen_ortho" and ("key_mode" not in sig.parameters) and hasattr(m, "fw_Wk"):
        wk_init = m.fw_Wk.detach().clone()
        orig_step = m.local_train_step

        def _frozen_wk_step(x_in, y_in):
            loss_out = orig_step(x_in, y_in)
            m.fw_Wk.data.copy_(wk_init.to(device=m.fw_Wk.device, dtype=m.fw_Wk.dtype))
            return loss_out

        m.local_train_step = _frozen_wk_step
        m._referee_frozen_params = ("fw_Wk",)
    return m


def inspect_state_ledger(solver: nn.Module, fast_weight_budget: int = 1024) -> dict:
    if not hasattr(solver, "init_stream_state"):
        raise RuntimeError("Solver must implement `init_stream_state(batch_size=1)`")
    st = solver.init_stream_state(1)
    if not isinstance(st, dict) or "S" not in st:
        raise RuntimeError("`init_stream_state(1)` must return a dict containing `'S'`")
    fw_scalars = int(st["S"].numel())
    if fw_scalars > fast_weight_budget:
        raise RuntimeError(f"DISQUALIFIED: Fast-weight 'S' has {fw_scalars} scalars > budget {fast_weight_budget}!")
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
        "total_onchip_state_bytes_fp32": int((fw_scalars + recurrent_act_scalars + aux_trace_scalars) * 4),
        "state_tensor_breakdown": breakdown,
    }


def resolve_corpus_files(data_dir: Path, corpus: str) -> tuple[Path, Path]:
    if corpus == "tinyshakespeare":
        return data_dir / "lm_train.npy", data_dir / "lm_val.npy"
    elif corpus == "ptb":
        return data_dir / "ptb_train.npy", data_dir / "ptb_val.npy"
    else:
        raise ValueError(f"Unknown corpus: {corpus}")


def load_corpus_split(data_dir: Path, corpus: str, split: str, length: int = 64):
    tr_p, va_p = resolve_corpus_files(data_dir, corpus)
    p = tr_p if split == "train" else va_p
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
def verify_per_sample_stream_invariance(lm_model: nn.Module, device: torch.device):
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


@torch.no_grad()
def eval_lm_corpus(
    model: nn.Module,
    data_dir: Path,
    corpus: str,
    device: torch.device,
    noise_injector: AnalogNoiseInjector | None = None,
    smoke: bool = False,
) -> tuple[float, float, float]:
    a, count = load_corpus_split(data_dir, corpus, "val", 64)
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
    ce = ls / max(1, t)
    bpc = ce / math.log(2.0)
    return round(ce, 6), round(bpc, 6), round(c / max(1, t), 6)


# ===========================================================================
# 5. Atomic Job Manifest Builder (Suites E1, E2, E3, E4)
# ===========================================================================
def build_job_manifest(smoke: bool = False) -> list[dict]:
    seeds_5 = (7,) if smoke else FIVE_SEEDS
    seeds_3 = (7,) if smoke else THREE_SEEDS
    jobs: list[dict] = []

    def add(job_id: str, suite: str, kind: str, cost: float, cfg: dict):
        jobs.append({"job_id": job_id, "suite": suite, "kind": kind, "cost": cost, "cfg": cfg})

    # --- [E1] float64 gradient audit + 3-way key dissection + Rank Pareto sweep ---
    for km in ("default", "1step", "frozen_ortho") if not smoke else ("default", "frozen_ortho"):
        add(f"E1a_f64_grad__{km}", "E1", "e1_f64_audit", 10.0, {"key_mode": km})

    ranks = (2, 6) if smoke else (2, 4, 6, 12, 24)
    for r in ranks:
        for s in seeds_5:
            add(
                f"E1b_pareto_R{r}__s{s}",
                "E1",
                "recall_run",
                165.0,
                {
                    "task": "overloaded_shared64",
                    "arm": f"SongRyeon_Rank_R{r}",
                    "model_kind": "solver_local",
                    "mode": "full",
                    "gate_rank": r,
                    "key_mode": "default",
                    "precision": "FP32",
                    "seed": s,
                },
            )
    if not smoke:
        for km in ("1step", "frozen_ortho"):
            for s in seeds_5:
                add(
                    f"E1c_keymode_{km}__s{s}",
                    "E1",
                    "recall_run",
                    165.0,
                    {
                        "task": "overloaded_shared64",
                        "arm": f"SongRyeon_Key_{km}",
                        "model_kind": "solver_local",
                        "mode": "full",
                        "gate_rank": None,
                        "key_mode": km,
                        "precision": "FP32",
                        "seed": s,
                    },
                )

    # --- [E2] Equal-Budget Hyperparameter Tuning + 3 Tasks x 8 Arms x 5 Seeds ---
    tasks_e2 = ("overloaded_shared64", "mqar_v2048", "selective_copying")
    # Pre-registered equal-budget tuning job per task (selects optimal FF-RLS lambda* and vector baseline lr* on seed=100, then E2 arms read deterministic grid or we run all tuned arms!)
    # To make parallel workers 100% independent (zero barrier wait!), each FF-RLS / vector job runs a quick 200-step inner validation selection across {0.92, 0.96, 0.985, 0.995} / {1e-3, 2.5e-3, 5e-3} on seed=100+seed before training!
    e2_arms = [
        ("Fair_h1_DeltaNet_PC_RLS", "fair_rls", {"forget_lam": 1.0}),
        ("Fair_h1_Stabilized_FF_RLS_Tuned", "fair_ff_rls_tuned", {}),
        ("tPC_RTRL_VectorOnly_Tuned", "vector_local_tuned", {"vec_mode": "tpc_rtrl"}),
        ("Standard_eprop_RFLO_Tuned", "vector_local_tuned", {"vec_mode": "eprop_rflo"}),
        ("Ablation_NoGateTrace", "solver_local", {"mode": "no_gate_trace"}),
        ("Ablation_OneHotGate", "solver_local", {"mode": "onehot_gate"}),
        ("SongRyeon_FW_eprop_Local", "solver_local", {"mode": "full"}),
        ("Full_BPTT_Oracle", "solver_bptt", {"mode": "full"}),
    ]
    if smoke:
        e2_arms = e2_arms[:2] + e2_arms[-2:]

    for t_name in tasks_e2:
        for arm_name, m_kind, extra in e2_arms:
            for s in seeds_5:
                cost = 210.0 if ("tuned" in m_kind or t_name == "mqar_v2048") else 170.0
                cfg = {
                    "task": t_name,
                    "arm": arm_name,
                    "model_kind": m_kind,
                    "mode": extra.get("mode", "full"),
                    "gate_rank": None,
                    "key_mode": "default",
                    "precision": "FP32",
                    "seed": s,
                }
                cfg.update(extra)
                add(f"E2__{t_name}__{arm_name}__s{s}", "E2", "recall_run", cost, cfg)

    # --- [E3] True batch=1 Streaming & Full-Epoch Char-LM on TinyShakespeare + Char-PTB ---
    corpora = ("tinyshakespeare", "ptb")
    b1_variants = ("no_lateral_online", "full_online", "bptt_online_chunk")
    for corp in corpora:
        for var in b1_variants:
            for s in seeds_5:
                add(
                    f"E3a_b1__{corp}__{var}__s{s}",
                    "E3",
                    "lm_b1_stream",
                    115.0,
                    {"corpus": corp, "variant": var, "seed": s},
                )

    e3b_arms = [
        ("ptb", "1.91M", "no_lateral_online", "local", "PTB_1.91M_NoLateral_Local"),
        ("ptb", "1.91M", "full_online", "local", "PTB_1.91M_SongRyeon_Full_Local"),
        ("ptb", "1.91M", "full_online", "bptt", "PTB_1.91M_BPTT_Control"),
        ("tinyshakespeare", "1.91M", "no_lateral_online", "local", "TS_1.91M_NoLateral_Local"),
        ("tinyshakespeare", "1.91M", "full_online", "local", "TS_1.91M_SongRyeon_Full_Local"),
        ("tinyshakespeare", "1.91M", "full_online", "bptt", "TS_1.91M_BPTT_Control"),
        ("tinyshakespeare", "6.65M", "full_online", "local", "TS_6.65M_SongRyeon_Full_Local"),
        ("tinyshakespeare", "6.65M", "full_online", "bptt", "TS_6.65M_BPTT_Control"),
    ]
    if smoke:
        e3b_arms = e3b_arms[:3]
    for corp, scale, var, tr_kind, label in e3b_arms:
        for s in seeds_5:
            add(
                f"E3b_lm__{label}__s{s}",
                "E3",
                "lm_epoch_run",
                260.0 if scale == "6.65M" else 225.0,
                {
                    "corpus": corp,
                    "scale": scale,
                    "variant": var,
                    "train_kind": tr_kind,
                    "label": label,
                    "precision": "FP32",
                    "seed": s,
                },
            )

    # --- [E4] Neuromorphic Hardware Failure-Boundary Sweeps + O(1) Memory Scaling ---
    noise_levels = (0.01, 0.05) if smoke else (0.0, 0.005, 0.01, 0.02, 0.05)
    for sig_n in noise_levels:
        tag_n = f"n{int(round(sig_n * 1000)):03d}permil"
        for amode, alabel in (("baseline_1phase", "1Phase_PC"), ("frontier", "2Phase_Bregman_Frontier")):
            for s in seeds_3:
                add(
                    f"E4a_thermal__{tag_n}__{alabel}__s{s}",
                    "E4",
                    "lm_analog_run",
                    310.0,
                    {
                        "corpus": "tinyshakespeare",
                        "analog_mode": amode,
                        "label": f"{alabel}_{tag_n}",
                        "noise_sigma": sig_n,
                        "asym_sigma": 0.10,
                        "dfa": False,
                        "seed": s,
                    },
                )

    asym_specs = [(0.10, False, "asym10"), (0.0, True, "DFA_random")] if smoke else [
        (0.00, False, "asym00"),
        (0.05, False, "asym05"),
        (0.10, False, "asym10"),
        (0.20, False, "asym20"),
        (0.30, False, "asym30"),
        (0.00, True, "DFA_random"),
    ]
    for asym_v, is_dfa, atag in asym_specs:
        for s in seeds_3:
            add(
                f"E4b_asym__{atag}__s{s}",
                "E4",
                "lm_analog_run",
                310.0,
                {
                    "corpus": "tinyshakespeare",
                    "analog_mode": "frontier",
                    "label": f"Frontier_{atag}",
                    "noise_sigma": 0.01,
                    "asym_sigma": asym_v,
                    "dfa": is_dfa,
                    "seed": s,
                },
            )

    precs = ("BF16", "INT8", "INT4") if not smoke else ("INT8", "INT4")
    for pr in precs:
        for s in seeds_5:
            add(
                f"E4c_quant_recall__{pr}__s{s}",
                "E4",
                "recall_run",
                170.0,
                {
                    "task": "overloaded_shared64",
                    "arm": f"SongRyeon_Quant_{pr}",
                    "model_kind": "solver_local",
                    "mode": "full",
                    "gate_rank": None,
                    "key_mode": "default",
                    "precision": pr,
                    "seed": s,
                },
            )
        for s in seeds_3:
            add(
                f"E4c_quant_lm__{pr}__s{s}",
                "E4",
                "lm_epoch_run",
                230.0,
                {
                    "corpus": "tinyshakespeare",
                    "scale": "1.91M",
                    "variant": "full_online",
                    "train_kind": "local",
                    "label": f"TS_1.91M_Quant_{pr}",
                    "precision": pr,
                    "seed": s,
                },
            )

    add("E4d_memory_scaling_L64_to_L4096", "E4", "memory_scaling_audit", 25.0, {})
    return jobs


# ===========================================================================
# 6. Atomic Job Executors
# ===========================================================================
def exec_e1_f64_audit(solver_mod, cfg: dict, device: torch.device, strict_e1: bool) -> dict:
    km = cfg["key_mode"]
    m = build_recall_flexible(
        solver_mod,
        vocab=512,
        outputs=16,
        fast_weight_budget=1024,
        mode="full",
        seed=42,
        device=device,
        for_f64_verify=True,
        key_mode=km,
        strict_e1_kwargs=strict_e1,
    ).double().to(device)
    ledger = inspect_state_ledger(m, fast_weight_budget=1024)
    torch.manual_seed(42)
    x64 = torch.randint(0, 512, (4, 64), device=device)
    y_last = torch.randint(0, 16, (4,), device=device)

    m.zero_grad(set_to_none=True)
    logits_bp = m.forward_bptt(x64, mask_last_only=True)
    F.cross_entropy(logits_bp, y_last).backward()
    frozen_set = set(getattr(m, "_referee_frozen_params", ()))
    g_bp = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad and n not in frozen_set}
    m.zero_grad(set_to_none=True)

    with forbid_autograd():
        g_loc = m.local_grads_for_verify(x64, y_last, mask_last_only=True)
        g_loc = {k: v for k, v in g_loc.items() if k in g_bp}
    assert_no_populated_grads(m)
    cmp_all = compare_all_grads_unfiltered(g_loc, g_bp)
    all_cos = [v["cosine"] for v in cmp_all.values()]
    return {
        "key_mode": km,
        "num_trainable_tensors": len(cmp_all),
        "min_cosine_all_params": round(float(min(all_cos)), 8),
        "mean_cosine_all_params": round(float(np.mean(all_cos)), 8),
        "num_params_cos_ge_099": int(sum(1 for c in all_cos if c >= 0.99)),
        "fw_Wk_cosine": round(float(cmp_all["fw_Wk"]["cosine"]), 8) if "fw_Wk" in cmp_all else None,
        "memory_ledger": ledger,
        "per_parameter": cmp_all,
    }


def exec_recall_run(
    solver_mod,
    cfg: dict,
    device: torch.device,
    physical_gpu: int,
    smoke: bool,
    strict_e1: bool,
) -> dict:
    task_name = cfg["task"]
    spec = TASK_SPECS[task_name]
    vocab, outputs = spec["vocab"], spec["outputs"]
    tr_levels = spec["smoke_train_levels"] if smoke else spec["train_levels"]
    ev_levels = spec["smoke_eval_levels"] if smoke else spec["eval_levels"]
    n_steps = 24 if smoke else 900
    n_tune_steps = 8 if smoke else 180
    n_eval_batches = 2 if smoke else 12
    seed = int(cfg["seed"])
    m_kind = cfg["model_kind"]
    quant = RefereeQuantizer(cfg.get("precision", "FP32"))

    t0 = time.monotonic()
    tuning_log = None

    # Equal-budget pre-tuning on validation seed (1000 + seed) so parallel jobs have zero barrier!
    if m_kind == "fair_ff_rls_tuned":
        cands = (0.95, 0.985) if smoke else (0.92, 0.96, 0.985, 0.995)
        best_lam, best_acc, scores = cands[0], -1.0, {}
        for lam in cands:
            torch.manual_seed(1000 + seed)
            rng_t = np.random.default_rng(1000 + seed)
            mt = FairH1DeltaNetPCRLS(vocab=vocab, outputs=outputs, forget_lam=lam).to(device)
            opt_t = torch.optim.Adam(mt.parameters(), lr=0.0025)
            for _ in range(n_tune_steps):
                lv = int(rng_t.choice(tr_levels))
                xb, yb, _, _, _ = sample_task_batch(task_name, 32, lv, rng_t, device)
                opt_t.zero_grad(set_to_none=True)
                F.cross_entropy(mt.forward_query_alg1(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(mt.parameters(), 1.0)
                opt_t.step()
            with torch.no_grad():
                xb, yb, _, _, _ = sample_task_batch(task_name, 64, tr_levels[-1], rng_t, device)
                acc_t = float((mt.forward_query_alg1(xb).argmax(-1) == yb).float().mean())
            scores[str(lam)] = round(acc_t, 4)
            if acc_t > best_acc:
                best_acc, best_lam = acc_t, lam
        tuning_log = {"selected_forget_lam": best_lam, "grid_val_acc": scores}
        cfg_lam = best_lam
    else:
        cfg_lam = float(cfg.get("forget_lam", 1.0))

    if m_kind == "vector_local_tuned":
        cands_lr = (0.001, 0.0025) if smoke else (0.001, 0.0025, 0.005)
        best_lr, best_acc, scores = cands_lr[0], -1.0, {}
        for cand_lr in cands_lr:
            torch.manual_seed(1000 + seed)
            rng_t = np.random.default_rng(1000 + seed)
            mt = VectorOnlyLocalRecurrentBaseline(vocab=vocab, outputs=outputs, mode=cfg["vec_mode"], lr=cand_lr).to(device)
            for _ in range(n_tune_steps):
                lv = int(rng_t.choice(tr_levels))
                xb, yb, _, _, _ = sample_task_batch(task_name, 32, lv, rng_t, device)
                with forbid_autograd():
                    mt.local_train_step(xb, yb)
            with torch.no_grad():
                xb, yb, _, _, _ = sample_task_batch(task_name, 64, tr_levels[-1], rng_t, device)
                acc_t = float((mt.forward_eval(xb).argmax(-1) == yb).float().mean())
            scores[str(cand_lr)] = round(acc_t, 4)
            if acc_t > best_acc:
                best_acc, best_lr = acc_t, cand_lr
        tuning_log = {"selected_lr": best_lr, "grid_val_acc": scores}
        sel_vec_lr = best_lr
    else:
        sel_vec_lr = 0.0025

    # Main seeded training run
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_tr = np.random.default_rng(seed)
    ledger = None

    if m_kind in ("fair_rls", "fair_ff_rls_tuned"):
        m = FairH1DeltaNetPCRLS(vocab=vocab, outputs=outputs, forget_lam=cfg_lam).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=0.0025)
        for step in range(n_steps):
            if step % 300 == 0:
                thermal_guard(physical_gpu)
            lv = int(rng_tr.choice(tr_levels))
            xb, yb, _, _, _ = sample_task_batch(task_name, 32, lv, rng_tr, device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m.forward_query_alg1(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            quant.quantize_model_(m)
    elif m_kind == "vector_local_tuned":
        m = VectorOnlyLocalRecurrentBaseline(vocab=vocab, outputs=outputs, mode=cfg["vec_mode"], lr=sel_vec_lr).to(device)
        for step in range(n_steps):
            if step % 300 == 0:
                thermal_guard(physical_gpu)
            lv = int(rng_tr.choice(tr_levels))
            xb, yb, _, _, _ = sample_task_batch(task_name, 32, lv, rng_tr, device)
            with forbid_autograd():
                m.local_train_step(xb, yb)
            assert_no_populated_grads(m)
            quant.quantize_model_(m)
    elif m_kind == "solver_local":
        m = build_recall_flexible(
            solver_mod,
            vocab=vocab,
            outputs=outputs,
            fast_weight_budget=1024,
            mode=cfg["mode"],
            seed=seed,
            device=device,
            gate_rank=cfg.get("gate_rank"),
            key_mode=cfg.get("key_mode", "default"),
            strict_e1_kwargs=strict_e1,
        )
        ledger = inspect_state_ledger(m, fast_weight_budget=1024)
        if quant.precision != "FP32":
            orig_init = m.init_stream_state
            m.init_stream_state = lambda bs: quant.quantize_state_dict(orig_init(bs))
        for step in range(n_steps):
            if step % 300 == 0:
                thermal_guard(physical_gpu)
            lv = int(rng_tr.choice(tr_levels))
            xb, yb, _, _, _ = sample_task_batch(task_name, 32, lv, rng_tr, device)
            with forbid_autograd():
                m.local_train_step(xb, yb)
            assert_no_populated_grads(m)
            quant.quantize_model_(m)
    elif m_kind == "solver_bptt":
        m = build_recall_flexible(
            solver_mod,
            vocab=vocab,
            outputs=outputs,
            fast_weight_budget=1024,
            mode="full",
            seed=seed,
            device=device,
        )
        ledger = inspect_state_ledger(m, fast_weight_budget=1024)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.0025)
        for step in range(n_steps):
            if step % 300 == 0:
                thermal_guard(physical_gpu)
            lv = int(rng_tr.choice(tr_levels))
            xb, yb, _, _, _ = sample_task_batch(task_name, 32, lv, rng_tr, device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m.forward_bptt(xb, mask_last_only=True), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            quant.quantize_model_(m)
    else:
        raise ValueError(f"Unknown model_kind: {m_kind}")

    params_cnt = sum(p.numel() for p in m.parameters())
    ev = {}
    gate_sel = None
    label_fn = spec["level_label"]
    with torch.no_grad():
        for lv in ev_levels:
            rng_ev = np.random.default_rng(7000 + lv + seed * 131)
            c, tot, oc, ot = 0, 0, 0, 0
            for bi in range(n_eval_batches):
                xb, yb, is_ow, st_m, ns_m = sample_task_batch(task_name, 32, lv, rng_ev, device)
                if m_kind in ("fair_rls", "fair_ff_rls_tuned"):
                    pred = m.forward_query_alg1(xb).argmax(-1).cpu().numpy()
                elif m_kind == "vector_local_tuned":
                    pred = m.forward_eval(xb).argmax(-1).cpu().numpy()
                else:
                    pred = m.forward_bptt(xb, mask_last_only=True).argmax(-1).cpu().numpy()
                    if bi == 0 and lv == ev_levels[-1] and hasattr(m, "measure_gate_selectivity"):
                        gate_sel = m.measure_gate_selectivity(xb, st_m, ns_m)
                yn = yb.cpu().numpy()
                c += int((pred == yn).sum())
                tot += len(yn)
                oc += int(((pred == yn) & is_ow).sum())
                ot += int(is_ow.sum())
            ev[label_fn(lv)] = {
                "acc": round(c / max(1, tot), 4),
                "secondary_acc": round(oc / max(1, ot), 4),
            }

    return {
        "task": task_name,
        "arm": cfg["arm"],
        "seed": seed,
        "precision": quant.precision,
        "params": params_cnt,
        "wall_s": round(time.monotonic() - t0, 2),
        "memory_ledger": ledger,
        "tuning": tuning_log,
        "curve": ev,
        "gate_selectivity": gate_sel,
    }


def exec_lm_b1_stream(
    solver_mod,
    cfg: dict,
    data_dir: Path,
    device: torch.device,
    physical_gpu: int,
    smoke: bool,
) -> dict:
    corpus = cfg["corpus"]
    variant = cfg["variant"]
    seed = int(cfg["seed"])
    tr_p, _ = resolve_corpus_files(data_dir, corpus)
    a_tr = np.load(tr_p, mmap_mode="r")
    chunk_len = 32
    n_chunks = 16 if smoke else 800  # 25,600 consecutive single-stream tokens at batch_size == 1!

    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.monotonic()
    offset_base = ((seed - 7) * 32000) % max(1, len(a_tr) - (n_chunks + 2) * chunk_len)

    if variant == "bptt_online_chunk":
        m = solver_mod.build_lm_solver(
            vocab=256, outputs=256, scale="1.91M", variant="full_online", analog_cfg={}, seed=seed, device=device
        ).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        losses = []
        for ci in range(n_chunks):
            if ci % 200 == 0:
                thermal_guard(physical_gpu)
            s = offset_base + ci * chunk_len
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
            vocab=256, outputs=256, scale="1.91M", variant=variant, analog_cfg={}, seed=seed, device=device
        ).to(device)
        verify_per_sample_stream_invariance(m, device)
        st = m.init_stream_state(1)
        losses = []
        for ci in range(n_chunks):
            if ci % 200 == 0:
                thermal_guard(physical_gpu)
            s = offset_base + ci * chunk_len
            x1 = torch.tensor(np.asarray(a_tr[s : s + chunk_len], dtype=np.int64)[None, :], device=device)
            y1 = torch.tensor(np.asarray(a_tr[s + 1 : s + chunk_len + 1], dtype=np.int64)[None, :], device=device)
            assert x1.shape == (1, chunk_len)
            with forbid_autograd():
                lv, st = m.local_stream_step_b1(x1, y1, st)
            assert_no_populated_grads(m)
            if not math.isfinite(lv):
                raise RuntimeError(f"E3a {corpus} {variant} s{seed} diverged to NaN/Inf at chunk {ci}!")
            losses.append(float(lv))

    val_ce, val_bpc, val_acc = eval_lm_corpus(m, data_dir, corpus, device, smoke=smoke)
    return {
        "corpus": corpus,
        "variant": variant,
        "seed": seed,
        "batch_size": 1,
        "tokens_streamed": n_chunks * chunk_len,
        "first_50_loss": round(float(np.mean(losses[: min(50, len(losses))])), 4),
        "last_50_loss": round(float(np.mean(losses[-min(50, len(losses)) :])), 4),
        "val_ce": val_ce,
        "val_bpc": val_bpc,
        "val_acc": val_acc,
        "wall_s": round(time.monotonic() - t0, 2),
    }


def exec_lm_epoch_run(
    solver_mod,
    cfg: dict,
    data_dir: Path,
    device: torch.device,
    physical_gpu: int,
    smoke: bool,
) -> dict:
    target_params = {"1.91M": 1907584, "6.65M": 6641808}
    corpus = cfg["corpus"]
    scale = cfg["scale"]
    variant = cfg["variant"]
    train_kind = cfg["train_kind"]
    seed = int(cfg["seed"])
    quant = RefereeQuantizer(cfg.get("precision", "FP32"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    m = solver_mod.build_lm_solver(
        vocab=256, outputs=256, scale=scale, variant=variant, analog_cfg={}, seed=seed, device=device
    ).to(device)
    p_cnt = sum(p.numel() for p in m.parameters())
    ref_cnt = target_params[scale]
    if abs(p_cnt - ref_cnt) / float(ref_cnt) > 0.05:
        raise RuntimeError(f"DISQUALIFIED: {cfg['label']} param count {p_cnt:,} deviates >5% from {ref_cnt:,}!")
    verify_per_sample_stream_invariance(m, device)
    if train_kind == "local" and not getattr(m, "gate_traces_enabled", False):
        raise RuntimeError(f"DISQUALIFIED: {cfg['label']} disabled gate traces in local LM!")
    if quant.precision != "FP32":
        orig_init = m.init_stream_state
        m.init_stream_state = lambda bs: quant.quantize_state_dict(orig_init(bs))

    a_tr, count = load_corpus_split(data_dir, corpus, "train", 64)
    bs = 32
    planned = 5 if smoke else math.ceil(count / bs)
    order = np.random.default_rng(seed).permutation(count)
    opt_bp = torch.optim.Adam(m.parameters(), lr=0.001) if train_kind == "bptt" else None
    t0, max_t = time.monotonic(), -1

    for step in range(planned):
        if step % 256 == 0:
            max_t = max(max_t, thermal_guard(physical_gpu))
        xb, yb = get_lm_batch(a_tr, order[step * bs : min((step + 1) * bs, count)], 64, device)
        if train_kind == "bptt":
            opt_bp.zero_grad(set_to_none=True)
            lt = F.cross_entropy(m.forward_bptt(xb, mask_last_only=False).reshape(-1, 256), yb.reshape(-1))
            lt.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt_bp.step()
        else:
            with forbid_autograd():
                m.local_lm_step(xb, yb, noise_injector=None)
            assert_no_populated_grads(m)
        quant.quantize_model_(m)

    val_ce, val_bpc, val_acc = eval_lm_corpus(m, data_dir, corpus, device, smoke=smoke)
    return {
        "label": cfg["label"],
        "corpus": corpus,
        "scale": scale,
        "variant": variant,
        "train_kind": train_kind,
        "precision": quant.precision,
        "seed": seed,
        "params": p_cnt,
        "val_ce": val_ce,
        "val_bpc": val_bpc,
        "val_acc": val_acc,
        "wall_s": round(time.monotonic() - t0, 2),
        "max_temp_c": max_t,
    }


def exec_lm_analog_run(
    solver_mod,
    cfg: dict,
    data_dir: Path,
    device: torch.device,
    physical_gpu: int,
    smoke: bool,
) -> dict:
    corpus = cfg["corpus"]
    seed = int(cfg["seed"])
    noise_sigma = float(cfg["noise_sigma"])
    asym_sigma = float(cfg["asym_sigma"])
    is_dfa = bool(cfg["dfa"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    m = solver_mod.build_lm_solver(
        vocab=256,
        outputs=256,
        scale="1.91M",
        variant="full_online",
        analog_cfg={"analog_mode": cfg["analog_mode"]},
        seed=seed,
        device=device,
    ).to(device)

    injector = AnalogNoiseInjector(
        state_noise_sigma=noise_sigma, asym_sigma=asym_sigma, dfa_random_feedback=is_dfa, active=True
    )
    a_tr, count = load_corpus_split(data_dir, corpus, "train", 64)
    bs = 32
    planned = 5 if smoke else math.ceil(count / bs)
    order = np.random.default_rng(seed).permutation(count)
    t0, max_t = time.monotonic(), -1
    diverged = False

    for step in range(planned):
        if step % 256 == 0:
            max_t = max(max_t, thermal_guard(physical_gpu))
        xb, yb = get_lm_batch(a_tr, order[step * bs : min((step + 1) * bs, count)], 64, device)
        injector.begin_step()
        with forbid_autograd():
            lv = float(m.local_lm_step(xb, yb, noise_injector=injector))
        assert_no_populated_grads(m)

        if step == 0:
            if injector.temporal_calls < 64 or injector.spatial_tick_calls < 10 or injector.feedback_calls < 3:
                raise RuntimeError(f"DISQUALIFIED: {cfg['label']} bypassed AnalogNoiseInjector hooks!")
            if noise_sigma > 0.0:
                emp = float(np.mean(injector.measured_rel_stds))
                if emp < 0.92 * noise_sigma:
                    raise RuntimeError(
                        f"DISQUALIFIED: Noise discount detected! expected>={0.92*noise_sigma:.5f}, got={emp:.5f}"
                    )
        if not math.isfinite(lv):
            diverged = True
            break

    if diverged:
        clean_ce = clean_bpc = noisy_ce = noisy_bpc = float("nan")
        clean_acc = noisy_acc = 0.0
    else:
        clean_ce, clean_bpc, clean_acc = eval_lm_corpus(m, data_dir, corpus, device, noise_injector=None, smoke=smoke)
        ev_inj = AnalogNoiseInjector(
            state_noise_sigma=noise_sigma, asym_sigma=asym_sigma, dfa_random_feedback=is_dfa, active=True
        )
        noisy_ce, noisy_bpc, noisy_acc = eval_lm_corpus(m, data_dir, corpus, device, noise_injector=ev_inj, smoke=smoke)

    return {
        "label": cfg["label"],
        "analog_mode": cfg["analog_mode"],
        "noise_sigma": noise_sigma,
        "asym_sigma": asym_sigma,
        "dfa_random_feedback": is_dfa,
        "seed": seed,
        "diverged": diverged,
        "val_ce_clean": clean_ce,
        "val_bpc_clean": clean_bpc,
        "val_acc_clean": clean_acc,
        "val_ce_live_noisy": noisy_ce,
        "val_bpc_live_noisy": noisy_bpc,
        "val_acc_live_noisy": noisy_acc,
        "settling_phases_per_step": injector.max_phases_observed,
        "extra_phase_buffer_required": injector.max_phases_observed > 1,
        "empirical_injected_rel_sigma": round(float(np.mean(injector.measured_rel_stds)), 6)
        if injector.measured_rel_stds
        else 0.0,
        "wall_s": round(time.monotonic() - t0, 2),
        "max_temp_c": max_t,
    }


def exec_memory_scaling_audit(solver_mod, device: torch.device, smoke: bool) -> dict:
    """
    [E4d] Empirical O(1) On-Chip State Bytes vs O(L) BPTT Autograd Activation Memory
    across sequence lengths L in {64, 256, 1024, 4096}.
    """
    lengths = (64, 256) if smoke else (64, 256, 1024, 4096)
    m = build_recall_flexible(
        solver_mod, vocab=512, outputs=16, fast_weight_budget=1024, mode="full", seed=7, device=device
    )
    ledger = inspect_state_ledger(m, fast_weight_budget=1024)
    rows = []
    is_cuda = device.type == "cuda"

    for L in lengths:
        x = torch.randint(0, 512, (4, L), device=device)
        y = torch.randint(0, 16, (4,), device=device)

        # 1. Local streaming O(1) state measurement
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_mem = torch.cuda.memory_allocated(device)
        with forbid_autograd():
            m.local_train_step(x, y)
        local_peak_delta_bytes = int(torch.cuda.max_memory_allocated(device) - base_mem) if is_cuda else 0

        # 2. BPTT O(L) graph retention measurement
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_bp = torch.cuda.memory_allocated(device)
        m.zero_grad(set_to_none=True)
        lg = m.forward_bptt(x, mask_last_only=True)
        loss = F.cross_entropy(lg, y)
        bptt_graph_delta_bytes = int(torch.cuda.max_memory_allocated(device) - base_bp) if is_cuda else int(L * 4 * 1024 * 4)
        loss.backward()
        m.zero_grad(set_to_none=True)

        rows.append(
            {
                "seq_len_L": L,
                "onchip_persistent_state_bytes_per_sample": ledger["total_onchip_state_bytes_fp32"],
                "local_cuda_peak_delta_bytes_B4": local_peak_delta_bytes,
                "bptt_cuda_graph_delta_bytes_B4": bptt_graph_delta_bytes,
            }
        )
    return {"state_ledger_B1": ledger, "length_scaling": rows}


# ===========================================================================
# 7. Statistical 5-Seed Aggregator & E5 Honest Failure-Boundary Extractor
# ===========================================================================
def mean_std_dict(vals: list[float]) -> dict:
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
        p = jobs_dir / f"{j['job_id']}.json"
        if p.exists():
            loaded[j["job_id"]] = json.loads(p.read_text(encoding="utf-8"))["result"]
        else:
            missing.append(j["job_id"])

    # Group E1
    e1_f64 = {}
    e1_pareto_raw: dict[str, list] = {}
    e2_raw: dict[str, dict[str, list]] = {}
    e3_b1_raw: dict[str, dict[str, list]] = {}
    e3_lm_raw: dict[str, list] = {}
    e4_thermal_raw: dict[str, list] = {}
    e4_asym_raw: dict[str, list] = {}
    e4_q_rec_raw: dict[str, list] = {}
    e4_q_lm_raw: dict[str, list] = {}
    e4_mem = None

    for j in manifest:
        jid = j["job_id"]
        if jid not in loaded:
            continue
        res = loaded[jid]
        suite, kind = j["suite"], j["kind"]
        if suite == "E1" and kind == "e1_f64_audit":
            e1_f64[res["key_mode"]] = res
        elif suite == "E1" and kind == "recall_run":
            e1_pareto_raw.setdefault(res["arm"], []).append(res)
        elif suite == "E2" and kind == "recall_run":
            e2_raw.setdefault(res["task"], {}).setdefault(res["arm"], []).append(res)
        elif suite == "E3" and kind == "lm_b1_stream":
            e3_b1_raw.setdefault(res["corpus"], {}).setdefault(res["variant"], []).append(res)
        elif suite == "E3" and kind == "lm_epoch_run":
            e3_lm_raw.setdefault(res["label"], []).append(res)
        elif suite == "E4" and jid.startswith("E4a_"):
            e4_thermal_raw.setdefault(res["label"], []).append(res)
        elif suite == "E4" and jid.startswith("E4b_"):
            e4_asym_raw.setdefault(res["label"], []).append(res)
        elif suite == "E4" and jid.startswith("E4c_quant_recall"):
            e4_q_rec_raw.setdefault(res["arm"], []).append(res)
        elif suite == "E4" and jid.startswith("E4c_quant_lm"):
            e4_q_lm_raw.setdefault(res["label"], []).append(res)
        elif suite == "E4" and kind == "memory_scaling_audit":
            e4_mem = res

    def summarize_recall_group(runs: list[dict]) -> dict:
        levels = list(runs[0]["curve"].keys())
        curve_agg = {}
        for lv in levels:
            curve_agg[lv] = {
                "acc": mean_std_dict([r["curve"][lv]["acc"] for r in runs]),
                "secondary_acc": mean_std_dict([r["curve"][lv]["secondary_acc"] for r in runs]),
            }
        area = runs[0]["memory_ledger"]["trace_to_fastweight_area_ratio"] if runs[0].get("memory_ledger") else None
        aux = runs[0]["memory_ledger"]["aux_trace_scalars_per_sample"] if runs[0].get("memory_ledger") else None
        return {
            "params": runs[0]["params"],
            "aux_trace_scalars": aux,
            "trace_to_fastweight_area_ratio": area,
            "n_seeds": len(runs),
            "curve_5seed": curve_agg,
            "per_seed": runs,
        }

    e1_pareto = {arm: summarize_recall_group(rs) for arm, rs in e1_pareto_raw.items()}
    e2_tables = {
        t_name: {arm: summarize_recall_group(rs) for arm, rs in arms.items()} for t_name, arms in e2_raw.items()
    }
    e3_b1 = {
        corp: {
            var: {
                "val_ce": mean_std_dict([r["val_ce"] for r in rs]),
                "val_bpc": mean_std_dict([r["val_bpc"] for r in rs]),
                "val_acc": mean_std_dict([r["val_acc"] for r in rs]),
                "per_seed": rs,
            }
            for var, rs in vars_d.items()
        }
        for corp, vars_d in e3_b1_raw.items()
    }
    e3_lm = {
        lbl: {
            "params": rs[0]["params"],
            "val_ce": mean_std_dict([r["val_ce"] for r in rs]),
            "val_bpc": mean_std_dict([r["val_bpc"] for r in rs]),
            "val_acc": mean_std_dict([r["val_acc"] for r in rs]),
            "per_seed": rs,
        }
        for lbl, rs in e3_lm_raw.items()
    }
    e4_thermal = {
        lbl: {
            "noise_sigma": rs[0]["noise_sigma"],
            "analog_mode": rs[0]["analog_mode"],
            "settling_phases": rs[0]["settling_phases_per_step"],
            "extra_phase_buffer": rs[0]["extra_phase_buffer_required"],
            "num_diverged": sum(1 for r in rs if r["diverged"]),
            "val_ce_live_noisy": mean_std_dict([r["val_ce_live_noisy"] for r in rs]),
            "val_acc_live_noisy": mean_std_dict([r["val_acc_live_noisy"] for r in rs]),
            "per_seed": rs,
        }
        for lbl, rs in e4_thermal_raw.items()
    }
    e4_asym = {
        lbl: {
            "asym_sigma": rs[0]["asym_sigma"],
            "dfa_random_feedback": rs[0]["dfa_random_feedback"],
            "num_diverged": sum(1 for r in rs if r["diverged"]),
            "val_ce_live_noisy": mean_std_dict([r["val_ce_live_noisy"] for r in rs]),
            "val_acc_live_noisy": mean_std_dict([r["val_acc_live_noisy"] for r in rs]),
            "per_seed": rs,
        }
        for lbl, rs in e4_asym_raw.items()
    }
    e4_quant = {
        "recall_overloaded": {arm: summarize_recall_group(rs) for arm, rs in e4_q_rec_raw.items()},
        "lm_1.91M": {
            lbl: {
                "precision": rs[0]["precision"],
                "val_ce": mean_std_dict([r["val_ce"] for r in rs]),
                "val_acc": mean_std_dict([r["val_acc"] for r in rs]),
                "per_seed": rs,
            }
            for lbl, rs in e4_q_lm_raw.items()
        },
    }

    # --- [E5] Auto-Extracted Un-Edited Honest Limitations & Failure Boundaries ---
    e5_limitations = {}
    ov_tbl = e2_tables.get("overloaded_shared64", {})
    if "SongRyeon_FW_eprop_Local" in ov_tbl and "Full_BPTT_Oracle" in ov_tbl:
        sr_c = ov_tbl["SongRyeon_FW_eprop_Local"]["curve_5seed"]
        bp_c = ov_tbl["Full_BPTT_Oracle"]["curve_5seed"]
        rls_c = ov_tbl.get("Fair_h1_DeltaNet_PC_RLS", {}).get("curve_5seed", {})
        e5_limitations["short_horizon_L26_rls_vs_local"] = {
            "Fair_RLS_L26_mean": rls_c.get("L26", {}).get("acc", {}).get("mean"),
            "SongRyeon_Local_L26_mean": sr_c.get("L26", {}).get("acc", {}).get("mean"),
        }
        e5_limitations["local_vs_bptt_oracle_gap"] = {
            lv: {
                "SongRyeon_Local_mean": sr_c[lv]["acc"]["mean"],
                "BPTT_Oracle_mean": bp_c[lv]["acc"]["mean"],
                "gap_to_oracle": round((bp_c[lv]["acc"]["mean"] or 0.0) - (sr_c[lv]["acc"]["mean"] or 0.0), 4),
            }
            for lv in sr_c
            if lv in bp_c
        }
    e5_limitations["hardware_collapse_points"] = {
        "thermal_noise_5pct_2phase_noisy_ce": e4_thermal.get("2Phase_Bregman_Frontier_n050permil", {})
        .get("val_ce_live_noisy", {})
        .get("mean"),
        "int4_lm_ce": e4_quant["lm_1.91M"].get("TS_1.91M_Quant_INT4", {}).get("val_ce", {}).get("mean"),
        "int4_recall_curve": e4_quant["recall_overloaded"].get("SongRyeon_Quant_INT4", {}).get("curve_5seed"),
    }

    return {
        "meta": {
            **meta,
            "total_manifest_jobs": len(manifest),
            "completed_jobs": len(loaded),
            "missing_jobs": missing,
            "aggregated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "E1_gradient_audit_and_area_pareto": {"f64_full_param_audit": e1_f64, "rank_and_key_pareto_5seed": e1_pareto},
        "E2_standard_benchmarks_5seed": e2_tables,
        "E3_streaming_and_char_lm_5seed": {"batch1_continuous_stream": e3_b1, "full_epoch_ablation_matrix": e3_lm},
        "E4_neuromorphic_hardware_boundaries": {
            "thermal_noise_sweep": e4_thermal,
            "feedback_asymmetry_and_dfa_sweep": e4_asym,
            "low_bit_quantization_sweep": e4_quant,
            "onchip_O1_vs_bptt_OL_memory": e4_mem,
        },
        "E5_honest_limitations_and_failure_boundaries": e5_limitations,
    }


# ===========================================================================
# 8. Multi-GPU LPT Scheduler & Worker Entrypoint
# ===========================================================================
def assign_lpt_shards(manifest: list[dict], num_shards: int) -> list[list[dict]]:
    shards: list[list[dict]] = [[] for _ in range(num_shards)]
    loads = [0.0] * num_shards
    # Sort descending by estimated cost (stable tie-break by index) for balanced 3-GPU makespan
    indexed = sorted(enumerate(manifest), key=lambda t: (-t[1]["cost"], t[0]))
    for _, job in indexed:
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
    strict_e1 = args.mode == "full"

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
        if kind == "e1_f64_audit":
            res = exec_e1_f64_audit(solver_mod, cfg, device, strict_e1=strict_e1)
        elif kind == "recall_run":
            res = exec_recall_run(solver_mod, cfg, device, args.physical_gpu, smoke=is_smoke, strict_e1=strict_e1)
        elif kind == "lm_b1_stream":
            res = exec_lm_b1_stream(solver_mod, cfg, data_dir, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "lm_epoch_run":
            res = exec_lm_epoch_run(solver_mod, cfg, data_dir, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "lm_analog_run":
            res = exec_lm_analog_run(solver_mod, cfg, data_dir, device, args.physical_gpu, smoke=is_smoke)
        elif kind == "memory_scaling_audit":
            res = exec_memory_scaling_audit(solver_mod, device, smoke=is_smoke)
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
    parser = argparse.ArgumentParser(description="SongRyeon arXiv 5-Seed Multi-GPU Locked Referee Suite")
    parser.add_argument("--solver", type=str, default=str(THIS_FILE.parent / "solver_round8.py"))
    parser.add_argument("--data-dir", type=str, default=str(THIS_FILE.parent / "data_arxiv"))
    parser.add_argument("--out-dir", type=str, default=str(THIS_FILE.parent / "arxiv_run_out"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--gpus", type=str, default="0,1,2", help="Comma-separated physical GPU IDs, or 'cpu'")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--aggregate-only", action="store_true", default=False)
    # Internal worker flags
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
    for fn in ("lm_train.npy", "lm_val.npy", "ptb_train.npy", "ptb_val.npy"):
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
                procs = []
                log_handles = []
                print(
                    f"[COORDINATOR] Launching {len(gpu_ids)} parallel GPU workers {gpu_ids} for {len(manifest)} total jobs...",
                    flush=True,
                )
                for s_idx, g_id in enumerate(gpu_ids):
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(g_id)
                    log_path = out_dir / f"worker_gpu{g_id}.log"
                    lh = log_path.open("a", encoding="utf-8")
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
                    procs.append((g_id, p, log_path))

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
    final_json = out_dir / "results_arxiv_5seed_locked.json"
    final_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n=== [ARXIV LOCKED SUITE COMPLETE] {agg['meta']['completed_jobs']}/{agg['meta']['total_manifest_jobs']} jobs -> {final_json} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
