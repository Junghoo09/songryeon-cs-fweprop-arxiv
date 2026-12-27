"""
SongRyeon Round 23 — Camp 2 Overnight Publication Chart Suite (`plot_r23_camp2.py`)
===================================================================================
Generates two multi-panel publication figures in SongRyeon's cream/basil/coral palette:
  1. `r23_fig1_long_horizon_and_intercept.png` —
       (Left)  5-Seed Locked `L = 836` Unhinted Long-Horizon Credit Assignment (`0%` Autograd R23 vs `100%` Autograd TBPTT)
       (Right) `R23-B1` Controlled Intercept-Gap Compression on `enwik8` (`S2_6.9M` & `S3_23.4M`)
  2. `r23_fig2_enwik8_90mb_marathon.png` —
       (Left)  Full `90,000,000`-Byte Hutter Prize `enwik8` Learning Trajectory (`23.4M` 8-Layer)
       (Right) `5,000,000`-Byte Held-Out Test Split Breakdown: Frozen Overall BPB, Long-Range (`>128..4096B`)
               Entity BPB, and Official Hutter-Prize Causal Prequential Online Compression BPB.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_r23_charts(r23a_path: str, r23b_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#2c352d",
        "axes.linewidth": 1.1,
    })

    # ---------------- Figure 1: 5-Seed Locked L=836 Credit Showdown + Intercept Compression ----------------
    if os.path.exists(r23a_path) and os.path.exists(r23b_path):
        with open(r23a_path, "r", encoding="utf-8") as f:
            d_a = json.load(f)
        with open(r23b_path, "r", encoding="utf-8") as f:
            d_b = json.load(f)

        fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.7), dpi=220)
        fig1.patch.set_facecolor("#FAF7F0")
        for ax in (ax1, ax2):
            ax.set_facecolor("#FFFDF9")
            ax.grid(True, axis="y", linestyle=":", linewidth=0.75, color="#D5CFC2")

        s5 = d_a["summary_5seed"]
        m_keys = [
            "windowed_bp_64",
            "stateful_tbptt_16",
            "stateful_tbptt_32",
            "stateful_tbptt_64",
            "songryeon_r19a_locked39k",
            "songryeon_r23_exact_o1",
            "full_bptt_oracle",
        ]
        m_labels = [
            "Win-BP\n(W=64)",
            "TBPTT\n(W=16)",
            "TBPTT\n(W=32)",
            "TBPTT\n(W=64)",
            "R19A (0%)\n39K Sketch",
            "R23 (0%)\nExact O(1)",
            "Full BPTT\nO(L) Oracle",
        ]
        m_colors = ["#9E8F80", "#D98A6C", "#C8734B", "#B85D3B", "#3E7B4F", "#1E5631", "#5C3D2E"]
        means = [s5[k]["mean_acc_pct"] for k in m_keys]
        stds = [s5[k]["std_acc_pct"] for k in m_keys]

        xs = np.arange(len(m_keys))
        bars = ax1.bar(xs, means, yerr=stds, capsize=4, width=0.62, color=m_colors, edgecolor="#1F2620", linewidth=0.9)
        for b_rect, mv, sv in zip(bars, means, stds):
            ax1.annotate(
                f"{mv:.1f}%",
                (b_rect.get_x() + b_rect.get_width() / 2.0, mv + sv + 1.4),
                ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1F2620",
            )
        ax1.set_xticks(xs)
        ax1.set_xticklabels(m_labels, fontsize=7.6, fontweight="bold")
        ax1.set_ylim(0, max(106.0, max(m + s for m, s in zip(means, stds)) + 13.0))
        ax1.set_ylabel("Unhinted L=836 Recall Accuracy (%, 5 Seeds)", fontsize=10.1, fontweight="bold")
        ax1.set_title("R23-A: Locked L=836 Recall (0% Autograd R23 vs Stateful TBPTT)", fontsize=11.1, fontweight="bold", pad=10)

        # Panel B: R23-B1 Intercept Gap Compression
        b1 = d_b.get("r23_b1_intercept_ablation", {})
        if b1:
            sc_names = list(b1.keys())
            v_order = ["r22", "r23_noconv", "r23_full", "exact_backprop_conv4"]
            v_titles = [
                "R22 (0% Autograd)",
                "R23 Dual+RTRL (0% Autograd, +0p)",
                "R23 Full +conv4 (0% Autograd)",
                "Exact Backprop +conv4 (100% Ref)",
            ]
            v_cols = ["#6C8E72", "#2F7A47", "#1E5631", "#C85A32"]
            x_g = np.arange(len(sc_names))
            w_bar = 0.19
            all_vals = []
            for idx_v, (vk, vt, vc) in enumerate(zip(v_order, v_titles, v_cols)):
                vals = [b1[sn][vk]["val_bpb"] for sn in sc_names if vk in b1[sn]]
                all_vals.extend(vals)
                offs = x_g + (idx_v - 1.5) * w_bar
                rects = ax2.bar(offs, vals, width=w_bar * 0.92, label=vt, color=vc, edgecolor="#1F2620", linewidth=0.8)
                for r_b, yv in zip(rects, vals):
                    ax2.annotate(f"{yv:.3f}", (r_b.get_x() + r_b.get_width() / 2.0, yv + 0.008),
                                 ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=vc)
            ax2.set_xticks(x_g)
            ax2.set_xticklabels(["6.95M (6L, d=320)", "23.41M (8L, d=512)"], fontsize=9.2, fontweight="bold")
            if all_vals:
                ax2.set_ylim(min(all_vals) - 0.14, max(all_vals) + 0.12)
            ax2.set_ylabel("Validation Bits-Per-Byte (BPB, lower is better)", fontsize=10.3, fontweight="bold")
            ax2.set_title("R23-B1: Short-Context Intercept Gap Compression (2.62M Bytes)", fontsize=11.4, fontweight="bold", pad=10)
            ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FAF7F0", edgecolor="#C9C2B2")

        fig1.suptitle("SongRyeon Round 23 — Breaking TBPTT Myopia & Compressing the Zero-Autograd Intercept Gap",
                      fontsize=13.0, fontweight="bold", color="#162118", y=0.98)
        fig1.tight_layout(rect=[0, 0, 1, 0.94])
        fig1.savefig(os.path.join(out_dir, "r23_fig1_long_horizon_and_intercept.png"), dpi=220)
        plt.close(fig1)

    # ---------------- Figure 2: Full 90MB enwik8 Marathon & 5MB Test Split Showdown ----------------
    if os.path.exists(r23b_path):
        with open(r23b_path, "r", encoding="utf-8") as f:
            d_b = json.load(f)
        b2 = d_b.get("r23_b2_full_90mb_marathon", {})
        methods = b2.get("methods", {})
        if methods:
            fig2, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=220)
            fig2.patch.set_facecolor("#FAF7F0")
            for ax in (ax_c, ax_t):
                ax.set_facecolor("#FFFDF9")
                ax.grid(True, linestyle=":", linewidth=0.75, color="#D5CFC2")

            m_meta = {
                "isovram_windowed_bp_w96": ("Iso-VRAM Windowed BP (W=96, 100% Autograd)", "#8C7A6B", "--", "s"),
                "songryeon_r23_0pct": ("SongRyeon R23 (0% Autograd, O(1) Infinite Stream)", "#1E5631", "-", "o"),
                "unconstrained_tbptt_w256": ("Unconstrained-VRAM TBPTT-256 (100% Autograd, 2.9× VRAM)", "#C85A32", "-", "^"),
            }

            for mk, (mlab, col, ls, mrk) in m_meta.items():
                if mk not in methods:
                    continue
                crv = methods[mk]["learning_curve_90mb"]
                xs_mb = [pt["trained_bytes"] / 1e6 for pt in crv]
                ys_bpb = [pt["val_bpb"] for pt in crv]
                vram_gb = methods[mk]["peak_train_vram_mb"] / 1024.0
                ax_c.plot(xs_mb, ys_bpb, label=f"{mlab} [{vram_gb:.2f} GB]", color=col, linestyle=ls, marker=mrk, linewidth=2.6, markersize=6.5)

            ax_c.set_xlabel("Unique Wikipedia Bytes Trained (MB, 0 → 90 MB Full enwik8)", fontsize=10.3, fontweight="bold")
            ax_c.set_ylabel("Validation Bits-Per-Byte (BPB, lower is better)", fontsize=10.3, fontweight="bold")
            ax_c.set_title("R23-B2: Full 90MB enwik8 Single-Pass Trajectory (23.4M, 8L)", fontsize=11.4, fontweight="bold", pad=10)
            ax_c.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#FAF7F0", edgecolor="#C9C2B2")

            # Right panel: 5MB Official Test Split 4-Metric Bar Comparison
            cats = [
                "Frozen Overall\n(5MB Test)",
                "Frozen Long-Range\n(>128..4096B Entity)",
                "Prequential Online\nOverall (5MB Test)",
                "Prequential Online\nLong-Range Entity",
            ]
            x_cat = np.arange(len(cats))
            w_b = 0.25
            all_tvals = []
            ordered_m = [k for k in ("isovram_windowed_bp_w96", "songryeon_r23_0pct", "unconstrained_tbptt_w256") if k in methods]
            for idx_m, mk in enumerate(ordered_m):
                mlab, col, _, _ = m_meta[mk]
                ft = methods[mk]["frozen_5mb_test"]
                pt = methods[mk]["prequential_online_5mb_test"]
                vals = [
                    ft["overall_bpb"],
                    ft["long_range_entity_bpb"],
                    pt["prequential_online_overall_bpb"],
                    pt["prequential_online_long_range_bpb"],
                ]
                all_tvals.extend(vals)
                offs = x_cat + (idx_m - 1.0) * w_b
                rects = ax_t.bar(offs, vals, width=w_b * 0.92, label=mlab.split(" (")[0], color=col, edgecolor="#1F2620", linewidth=0.8)
                for r_b, yv in zip(rects, vals):
                    ax_t.annotate(f"{yv:.3f}", (r_b.get_x() + r_b.get_width() / 2.0, yv + 0.008),
                                  ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

            ax_t.set_xticks(x_cat)
            ax_t.set_xticklabels(cats, fontsize=8.6, fontweight="bold")
            if all_tvals:
                ax_t.set_ylim(min(all_tvals) - 0.14, max(all_tvals) + 0.18)
            ax_t.set_ylabel("Held-Out 5MB Test Bits-Per-Byte (BPB, lower is better)", fontsize=10.3, fontweight="bold")
            ax_t.set_title("5,000,000-Byte Official enwik8 Test Split Evaluation", fontsize=11.4, fontweight="bold", pad=10)
            ax_t.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#FAF7F0", edgecolor="#C9C2B2")

            fig2.suptitle("SongRyeon Round 23 — Camp 2 Full 90MB Hutter Prize enwik8 Marathon & Prequential Online Compression",
                          fontsize=12.8, fontweight="bold", color="#162118", y=0.98)
            fig2.tight_layout(rect=[0, 0, 1, 0.94])
            fig2.savefig(os.path.join(out_dir, "r23_fig2_enwik8_90mb_marathon.png"), dpi=220)
            plt.close(fig2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r23a", required=True)
    ap.add_argument("--r23b", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    render_r23_charts(a.r23a, a.r23b, a.out_dir)
    print("R23 charts rendered successfully.")
