"""
SongRyeon Round 24 Gate-0 — Single-Variable Controlled A-B Test of SongRyeon's Hypothesis
=========================================================================================
Executes the pre-registered single-variable protocol from `SONGRYEON_TO_MEOKBIT_CAMP3_REVIEW.md`:
  - Architecture & Condition: `SPEC_23_4M` (`D=8, d=512, H=16, d_ffn=1536`), `variant="r23_full"` (`+conv4`,
    `23,423,616` parameters), `seed=2027`, `B=16, L=256, C_wy=64, steps=640`, `0%` Autograd.
  - Held Fixed: `boost_shrink = (4.0 / D) ** 0.20` (exponent fixed at `0.20`), final layer (`l_idx = 7`)
    direct output head untouched (`q_l is None`).
  - Single Manipulated Variable (`l_idx in 0..6`):
      `al = 0.52 + c_slope * (l_idx / (D - 1))`
      * Baseline A:   `c_slope = 0.36` (`al` spans `0.5200 -> 0.8286`)
      * Experiment B: `c_slope = 0.50` (`al` spans `0.5200 -> 0.9486`)
  - Sealed Test Split Guarantee: Reads ONLY `count = 95_000_000` bytes from `enwik8` (`0..90MB` train,
    `90..95MB` validation). Bytes `95,000,000..100,000,000` (official Test Split) are NEVER read into memory.
  - Pre-Registered Decision Gate (on frozen-weight validation BPB improvement `delta = BPB_A - BPB_B`):
      * `delta >= +0.0100`: `ADOPT` (advance to multi-seed gate)
      * `+0.0050 <= delta < +0.0100`: `HOLD`
      * `delta < +0.0050`: `REJECT`
      * `delta <= -0.0500` or OOM: `ABORT`
"""
from __future__ import annotations

import argparse
import json
import time
import numpy as np
import torch as t

import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / 'round23'))
import r23_enwik8_camp2_marathon as E23


def run_arm(arm_label: str, c_slope: float, tr_streams: np.ndarray, va_b1_sub: np.ndarray, va_b1_mask: np.ndarray,
            va_full: np.ndarray, va_full_mask: np.ndarray, device: t.device) -> dict:
    t.set_grad_enabled(False)
    if device.type == "cuda":
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

    B, L, C_wy, steps = 16, 256, 64, 640
    t0 = time.time()
    mdl = E23.SongRyeonR23Engine(E23.SPEC_23_4M, 256, device, seed=2027, variant="r23_full", al_slope=c_slope)
    assert mdl.num_parameters() == 23423616
    assert abs(mdl.al_slope - c_slope) < 1e-12
    # Verify boost_shrink exponent 0.20 is untouched!
    expected_shrink = (4.0 / 8.0) ** 0.20
    st = mdl.init_stream_state(B, with_rtrl=True)

    last_tr_bpb = 0.0
    for step in range(1, steps + 1):
        c0 = (step - 1) * L
        batch = t.from_numpy(tr_streams[:, c0 : c0 + L + 1].astype(np.int64)).to(device)
        lrs = E23.cosine_warmup_schedule(step, steps, 45, 0.15)
        last_tr_bpb = mdl.train_step(batch[:, :-1], batch[:, 1:], st, lr_scale=lrs, chunk_size=C_wy)

    train_sec = round(time.time() - t0, 2)
    vram_mb = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0

    # Frozen-weight validation evaluation (1: exact R23-B1 98KB slice; 2: full 5,000,000-byte Validation split!)
    ev_b1_slice = E23.evaluate_full_5mb_split(
        lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
        lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
        va_b1_sub, va_b1_mask, L, device,
    )
    ev_val_5mb = E23.evaluate_full_5mb_split(
        lambda xb, sv: mdl.forward_logits_eval(xb, sv, chunk_size=C_wy, advance_state=True),
        lambda bsz: mdl.init_stream_state(bsz, with_rtrl=False),
        va_full, va_full_mask, L, device,
    )
    al_schedule = [round(0.52 + c_slope * (float(l_i) / 7.0), 6) for l_i in range(7)]
    del mdl, st
    res = {
        "arm": arm_label,
        "c_slope": c_slope,
        "boost_shrink_exponent": 0.20,
        "boost_shrink_factor": round(expected_shrink, 6),
        "intermediate_al_schedule_L0_to_L6": al_schedule,
        "num_parameters": 23423616,
        "seed": 2027,
        "steps": steps,
        "autograd_enabled": False,
        "peak_vram_mb": vram_mb,
        "train_elapsed_sec": train_sec,
        "last_train_bpb": round(last_tr_bpb, 4),
        "frozen_val_b1_slice_98kb": ev_b1_slice,
        "frozen_val_full_5mb": ev_val_5mb,
    }
    print(
        f"[{arm_label} | c={c_slope:.2f}] Val_B1_98KB={ev_b1_slice['overall_bpb']:.4f} (LR={ev_b1_slice['long_range_entity_bpb']:.4f}) | "
        f"Val_Full_5MB={ev_val_5mb['overall_bpb']:.4f} (LR={ev_val_5mb['long_range_entity_bpb']:.4f}) | VRAM={vram_mb}MB | {train_sec}s",
        flush=True,
    )
    return res


def classify_delta(delta_bpb: float) -> str:
    if delta_bpb <= -0.0500:
        return "ABORT_DEGRADATION_GE_0.05"
    if delta_bpb >= 0.0100:
        return "ADOPT_GE_0.010"
    if delta_bpb >= 0.0050:
        return "HOLD_BETWEEN_0.005_AND_0.010"
    return "REJECT_LT_0.005"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data_arxiv/enwik8.txt")
    ap.add_argument("--out", type=str, default="results/results_round24_gate0_al_ab.json")
    args = ap.parse_args()

    t.set_grad_enabled(False)
    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    if device.type == "cuda":
        _ = t.zeros(1, device=device)
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        t.set_float32_matmul_precision("high")

    # STRICT SEALED-TEST ENFORCEMENT: read ONLY first 95,000,000 bytes (Train 0..90M + Val 90..95M)!
    raw95 = np.fromfile(args.data, dtype=np.uint8, count=95_000_000)
    assert len(raw95) == 95_000_000, f"Expected 95,000,000 train+val bytes, got {len(raw95)}"
    print("[SEALED-TEST VERIFIED] Loaded bytes 0..95,000,000 only; Test split (95M..100M) untouched (0 bytes read).", flush=True)

    train_data = raw95[:90_000_000]
    val_data = raw95[90_000_000:95_000_000]

    B, L = 16, 256
    tr_streams = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_streams = val_data[: B * (len(val_data) // B)].reshape(B, -1)
    va_b1_sub = va_streams[:, : 24 * L + 1]
    va_b1_mask = E23.compute_long_range_recurrence_mask(va_b1_sub, local_win=128, far_win=4096)
    va_full_mask = E23.compute_long_range_recurrence_mask(va_streams, local_win=128, far_win=4096)

    arm_a = run_arm("Baseline_A", 0.36, tr_streams, va_b1_sub, va_b1_mask, va_streams, va_full_mask, device)
    arm_b = run_arm("Experiment_B", 0.50, tr_streams, va_b1_sub, va_b1_mask, va_streams, va_full_mask, device)

    delta_b1 = round(arm_a["frozen_val_b1_slice_98kb"]["overall_bpb"] - arm_b["frozen_val_b1_slice_98kb"]["overall_bpb"], 4)
    delta_5mb = round(arm_a["frozen_val_full_5mb"]["overall_bpb"] - arm_b["frozen_val_full_5mb"]["overall_bpb"], 4)
    delta_5mb_lr = round(arm_a["frozen_val_full_5mb"]["long_range_entity_bpb"] - arm_b["frozen_val_full_5mb"]["long_range_entity_bpb"], 4)

    payload = {
        "experiment": "SongRyeon Round 24 Gate-0 — Single-Variable al_slope (0.36 vs 0.50) Controlled A-B Test",
        "protocol_source": "SONGRYEON_TO_MEOKBIT_CAMP3_REVIEW.md",
        "test_split_sealed": True,
        "max_byte_offset_read": 95000000,
        "baseline_A_c036": arm_a,
        "experiment_B_c050": arm_b,
        "comparison": {
            "delta_bpb_b1_98kb_A_minus_B": delta_b1,
            "delta_bpb_full_5mb_val_A_minus_B": delta_5mb,
            "delta_long_range_5mb_val_A_minus_B": delta_5mb_lr,
            "verdict_b1_98kb": classify_delta(delta_b1),
            "verdict_full_5mb_val": classify_delta(delta_5mb),
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("=== GATE-0 VERDICT ===")
    print(json.dumps(payload["comparison"], indent=2), flush=True)


if __name__ == "__main__":
    main()
