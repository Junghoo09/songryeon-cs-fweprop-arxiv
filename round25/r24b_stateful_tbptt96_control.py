"""
SongRyeon Round 24-Control-B — Father's Codex Reviewer Control (`Stateful TBPTT W=96, carry_state=True`)
========================================================================================================
Isolates state-carry (`carry_state: False -> True`) from learning-rule & window differences at exact
Iso-VRAM (`~4.28 GiB`) and exact `23,423,616` parameter parity (`seed = 2028, B = 48, LCM_W = 768`,
`89,985,024` train bytes, `4,976,640` held-out Official Test bytes):

  - Control A (`R23/R24`): `isovram_windowed_bp_w96`      (`W=96, C_wy=48, carry_state=False, 100% Autograd`)
  - Control B (`THIS`):    `isovram_stateful_tbptt_w96`   (`W=96, C_wy=48, carry_state=True,  100% Autograd`)
  - Method  C (`R24`):     `songryeon_r24_camp3_0pct`     (`W=256, C_wy=64, carry_state=True, 0% Autograd, Dual-O(1)`)
  - Oracle  D (`R23/R24`): `unconstrained_tbptt_w256`     (`W=256, C_wy=64, carry_state=True, 100% Autograd, 11.26 GiB`)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round23"))
import r23_enwik8_camp2_marathon as E23


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data_arxiv/enwik8.txt")
    ap.add_argument("--out", type=str, default="results/results_round24_control_b_stateful_tbptt96.json")
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()

    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    if device.type == "cuda":
        _ = t.zeros(1, device=device)
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        t.set_float32_matmul_precision("high")
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats(device)

    raw = np.fromfile(args.data, dtype=np.uint8)
    assert len(raw) == 100_000_000
    train_data = raw[:90_000_000]
    val_data = raw[90_000_000:95_000_000]
    test_data = raw[95_000_000:100_000_000]

    B, W, C_wy, LCM_W, carry = 48, 96, 48, 768, True
    batch_lr_mult = 1.25
    tr_raw = train_data[: B * (len(train_data) // B)].reshape(B, -1)
    va_raw = val_data[: B * (len(val_data) // B)].reshape(B, -1)
    te_raw = test_data[: B * (len(test_data) // B)].reshape(B, -1)

    tr_T = ((tr_raw.shape[1] - 1) // LCM_W) * LCM_W
    te_T = ((te_raw.shape[1] - 1) // LCM_W) * LCM_W
    tr_streams = tr_raw[:, : tr_T + 1]
    va_Quick = va_raw[:, : 6 * LCM_W + 1]
    te_streams = te_raw[:, : te_T + 1]

    va_Quick_mask = E23.compute_long_range_recurrence_mask(va_Quick, local_win=128, far_win=4096)
    te_full_mask = E23.compute_long_range_recurrence_mask(te_streams, local_win=128, far_win=4096)

    t.set_grad_enabled(True)
    t0 = time.time()
    mdl_bp = E23.ExactBackpropR23Baseline(E23.SPEC_23_4M, 256, device, seed=args.seed, use_conv4=True, unrot_v_cp=True)
    n_p = sum(p.numel() for p in mdl_bp.parameters())
    assert n_p == 23423616
    st = mdl_bp.init_stream_state(B)
    w_lr_scale = math.sqrt(float(W) / 256.0) * batch_lr_mult

    total_steps = (tr_streams.shape[1] - 1) // W
    ckpt_every = max(1, total_steps // 10)
    warm_steps = max(100, total_steps // 40)
    curve = []

    for step in range(1, total_steps + 1):
        c0 = (step - 1) * W
        batch = t.from_numpy(tr_streams[:, c0 : c0 + W + 1].astype(np.int64)).to(device)
        lrs = E23.cosine_warmup_schedule(step, total_steps, warmup_steps=warm_steps, min_ratio=0.08) * w_lr_scale
        mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * lrs
        mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * lrs
        mdl_bp.opt.zero_grad(set_to_none=True)
        logits = mdl_bp.forward_logits(batch[:, :-1], st, chunk_size=C_wy, carry_state=carry)
        loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
        loss.backward()
        t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
        mdl_bp.opt.step()
        tr_bpb = float(loss.detach()) / math.log(2.0)

        if step % ckpt_every == 0 or step == total_steps:
            with t.no_grad():
                q_ev = E23.evaluate_full_5mb_split(
                    lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=carry),
                    mdl_bp.init_stream_state,
                    va_Quick, va_Quick_mask, W, device,
                )
            vram_now = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
            curve.append({
                "step": step,
                "trained_bytes": step * B * W,
                "train_bpb": round(tr_bpb, 4),
                "val_bpb": q_ev["overall_bpb"],
                "val_long_range_bpb": q_ev["long_range_entity_bpb"],
                "elapsed_sec": round(time.time() - t0, 1),
            })
            print(
                f"  [isovram_stateful_tbptt_w96 | {step}/{total_steps} ({step*B*W/1e6:.1f}MB)] "
                f"val_BPB={q_ev['overall_bpb']:.4f} | LR_BPB={q_ev['long_range_entity_bpb']:.4f} | VRAM={vram_now}MiB | {round(time.time()-t0,1)}s",
                flush=True,
            )

    vram_train = round(t.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    train_sec = round(time.time() - t0, 2)

    with t.no_grad():
        frozen_test = E23.evaluate_full_5mb_split(
            lambda xb, sv: mdl_bp.forward_logits(xb, sv, chunk_size=C_wy, carry_state=carry),
            mdl_bp.init_stream_state,
            te_streams, te_full_mask, W, device,
        )

    st_on = mdl_bp.init_stream_state(B)
    n_win_te = (te_streams.shape[1] - 1) // W
    tot_nll_on, tot_tok_on, lr_nll_on, lr_tok_on = 0.0, 0, 0.0, 0
    mdl_bp.opt.param_groups[0]["lr"] = mdl_bp.lr_1d * 0.14 * w_lr_scale
    mdl_bp.opt.param_groups[1]["lr"] = mdl_bp.lr_2d * 0.14 * w_lr_scale
    for w_idx in range(n_win_te):
        c0 = w_idx * W
        chunk = t.from_numpy(te_streams[:, c0 : c0 + W + 1].astype(np.int64)).to(device)
        xb, yb = chunk[:, :-1], chunk[:, 1:]
        mdl_bp.opt.zero_grad(set_to_none=True)
        logits_on = mdl_bp.forward_logits(xb, st_on, chunk_size=C_wy, carry_state=carry)
        ce_mat = F.cross_entropy(logits_on.reshape(-1, 256), yb.reshape(-1), reduction="none").view(B, W)
        tot_nll_on += float(ce_mat.detach().sum().item())
        tot_tok_on += B * W
        m_sub = t.from_numpy(te_full_mask[:, c0 : c0 + W]).to(device)
        ns = int(m_sub.sum().item())
        if ns > 0:
            lr_nll_on += float(ce_mat.detach()[m_sub].sum().item())
            lr_tok_on += ns
        ce_mat.mean().backward()
        t.nn.utils.clip_grad_norm_(mdl_bp.parameters(), 1.5)
        mdl_bp.opt.step()

    preq_test = {
        "prequential_online_overall_bpb": round((tot_nll_on / float(tot_tok_on)) / math.log(2.0), 4),
        "prequential_online_long_range_bpb": round((lr_nll_on / float(max(1, lr_tok_on))) / math.log(2.0), 4),
        "evaluated_bytes": tot_tok_on,
        "long_range_entity_bytes": lr_tok_on,
    }

    payload = {
        "experiment": "Round 24 Control B — Iso-VRAM Stateful TBPTT (W=96, carry_state=True, 100% Autograd, 23,423,616 Params)",
        "method": "isovram_stateful_tbptt_w96",
        "num_parameters": n_p,
        "seed": args.seed,
        "window_bytes": W,
        "wy_chunk_bytes": C_wy,
        "carry_state": True,
        "autograd_used": True,
        "train_corpus_bytes": int(B * tr_T),
        "test_corpus_bytes": int(B * te_T),
        "peak_train_vram_mib": vram_train,
        "train_90mb_elapsed_sec": train_sec,
        "frozen_5mb_test": frozen_test,
        "prequential_online_5mb_test": preq_test,
        "learning_curve_90mb": curve,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"=== [CONTROL-B DONE | isovram_stateful_tbptt_w96] Frozen_Test_BPB={frozen_test['overall_bpb']:.4f} (LR={frozen_test['long_range_entity_bpb']:.4f}) | "
        f"Prequential_Online_BPB={preq_test['prequential_online_overall_bpb']:.4f} (LR={preq_test['prequential_online_long_range_bpb']:.4f}) | "
        f"VRAM={vram_train}MiB | {train_sec}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
