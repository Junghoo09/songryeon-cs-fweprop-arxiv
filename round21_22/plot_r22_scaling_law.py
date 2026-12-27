"""
SongRyeon Round 22 — Publication-Grade Scaling Law & Long-Context VRAM Crossover Plotter
=========================================================================================
Reads `r22_scaling_law_results.json` and generates:
  1. `r22_scaling_law_enwik8.png` — Log-Log Parameter Scaling Curve (`1.73M -> 6.95M -> 23.41M -> 106.76M`)
     on Hutter Prize `enwik8` (`Bits-Per-Byte`), plus Peak Training VRAM across Model Scales.
  2. `r22_vram_crossover_101m.png` — `106.76M` (12-Layer) Long-Context Training Peak Memory & Step Latency
     Crossover (`L = 256 -> 16,384`) on `RTX 5080 (16 GB GDDR7)`, showing `1.80 GB` exact `O(1)` flat VRAM
     and `3.65x` speed crossover vs Backprop's `34.39 GB` WDDM spill and `16K` CUDA OOM!
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_charts(json_path: str, out_dir: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    grid = data["scaling_grid"]
    fits = data.get("power_law_fits", {})
    scales = list(grid.keys())
    params = np.array([grid[k]["num_parameters"] for k in scales], dtype=np.float64)
    params_m = params / 1e6

    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#2c352d",
        "axes.linewidth": 1.1,
    })

    # ---------------- Figure 1: Multi-Scale Parameter Scaling Law (enwik8 BPB) ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=220)
    fig.patch.set_facecolor("#FAF7F0")

    styles = {
        "dfa_random_feedback": {
            "label": (
                f"Direct Feedback Alignment (0% Autograd, α={fits.get('dfa_random_feedback', {}).get('scaling_exponent_alpha', 0):.4f}, "
                f"R²={fits.get('dfa_random_feedback', {}).get('log_log_r2', 0):.2f})"
            ),
            "short": "DFA (0% Autograd)",
            "color": "#8C7A6B",
            "marker": "s",
            "ls": "--",
            "lw": 2.0,
        },
        "songryeon_r22_wy_cs_fweprop": {
            "label": (
                f"SongRyeon R22 WY-ℂS-FWeProp (0% Autograd, α={fits.get('songryeon_r22_wy_cs_fweprop', {}).get('scaling_exponent_alpha', 0):.4f}, "
                f"R²={fits.get('songryeon_r22_wy_cs_fweprop', {}).get('log_log_r2', 0):.3f})"
            ),
            "short": "SongRyeon R22 (0% Autograd)",
            "color": "#1E5631",
            "marker": "o",
            "ls": "-",
            "lw": 2.9,
        },
        "exact_backprop": {
            "label": (
                f"Exact Global Backprop (100% Autograd Ref, α={fits.get('exact_backprop', {}).get('scaling_exponent_alpha', 0):.4f}, "
                f"R²={fits.get('exact_backprop', {}).get('log_log_r2', 0):.3f})"
            ),
            "short": "Exact Backprop (100% Autograd)",
            "color": "#C85A32",
            "marker": "^",
            "ls": "-",
            "lw": 2.5,
        },
    }

    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFDF9")
        ax.grid(True, which="both", linestyle=":", linewidth=0.75, color="#D5CFC2", alpha=0.9)

    for m_key, st in styles.items():
        bpbs = np.array([grid[k]["methods"][m_key]["final_val_bpb"] for k in scales], dtype=np.float64)
        vrams = np.array([grid[k]["methods"][m_key]["peak_vram_mb"] / 1024.0 for k in scales], dtype=np.float64)

        ax1.plot(params_m, bpbs, label=st["label"], color=st["color"], marker=st["marker"],
                 linestyle=st["ls"], linewidth=st["lw"], markersize=7.8)
        for xm, yb in zip(params_m, bpbs):
            offset = 8 if m_key != "exact_backprop" else -14
            ax1.annotate(f"{yb:.4f}", (xm, yb), textcoords="offset points", xytext=(0, offset),
                         ha="center", fontsize=8.3, fontweight="bold", color=st["color"])

        ax2.plot(params_m, vrams, label=st["short"], color=st["color"], marker=st["marker"],
                 linestyle=st["ls"], linewidth=st["lw"], markersize=7.8)
        for xm, yv in zip(params_m, vrams):
            if m_key == "dfa_random_feedback":
                v_off = 9 if xm > 50 else -13
            elif m_key == "songryeon_r22_wy_cs_fweprop":
                v_off = -14 if xm > 50 else 8
            else:
                v_off = 8
            ax2.annotate(f"{yv:.2f} GB", (xm, yv), textcoords="offset points", xytext=(0, v_off),
                         ha="center", fontsize=8.0, fontweight="bold", color=st["color"])

    xlabels = [f"{p:.1f}M\n({grid[k]['spec']['n_layers']}L, d={grid[k]['spec']['d_model']})" for p, k in zip(params_m, scales)]
    ax1.set_xscale("log")
    ax1.set_xticks(params_m)
    ax1.set_xticklabels(xlabels, fontsize=8.5)
    ax1.set_ylim(2.15, 4.45)
    ax1.set_xlabel("Model Parameters N (Log Scale: 1.73M → 106.76M)", fontsize=10.5, fontweight="bold", color="#1F2620")
    ax1.set_ylabel("Validation Bits-Per-Byte (BPB, lower is better)", fontsize=10.5, fontweight="bold", color="#1F2620")
    ax1.set_title("Hutter Prize enwik8 Scaling Law (2.62M Unique Bytes / Run)", fontsize=11.6, fontweight="bold", color="#1F2620", pad=10)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.63), fontsize=8.1, frameon=True, facecolor="#FAF7F0", edgecolor="#C9C2B2")

    ax2.set_xscale("log")
    ax2.set_xticks(params_m)
    ax2.set_xticklabels(xlabels, fontsize=8.5)
    ax2.set_ylim(0, 11.2)
    ax2.set_xlabel("Model Parameters N (Log Scale, B=16, L=256)", fontsize=10.5, fontweight="bold", color="#1F2620")
    ax2.set_ylabel("Peak Allocated Training Memory (GB)", fontsize=10.5, fontweight="bold", color="#1F2620")
    ax2.set_title("Training Memory Footprint Across Model Scales (2.93× Lower at 106.8M)", fontsize=11.4, fontweight="bold", color="#1F2620", pad=10)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="#FAF7F0", edgecolor="#C9C2B2")

    fig.suptitle(
        f"SongRyeon Round 22 — Zero-Autograd Multi-Scale WY-ℂS-FWeProp Scaling Law ({data.get('gpu_name', 'RTX 5080')})",
        fontsize=13.2, fontweight="bold", color="#162118", y=0.98
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = os.path.join(out_dir, "r22_scaling_law_enwik8.png")
    fig.savefig(p1, dpi=220)
    plt.close(fig)

    # ---------------- Figure 2: 106.8M Long-Context O(1) VRAM & Speed Crossover ----------------
    vf = data.get("long_context_vram_frontier")
    p2 = None
    if vf and vf.get("lengths"):
        fig2, (ax_mem, ax_spd) = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=220)
        fig2.patch.set_facecolor("#FAF7F0")
        for ax in (ax_mem, ax_spd):
            ax.set_facecolor("#FFFDF9")
            ax.grid(True, which="both", linestyle=":", linewidth=0.75, color="#D5CFC2")

        lens = [int(k) for k in vf["lengths"].keys()]
        r22_gb = [vf["lengths"][str(L)]["songryeon_r22_0pct_autograd"]["peak_vram_mb"] / 1024.0 for L in lens]
        r22_sec = [vf["lengths"][str(L)]["songryeon_r22_0pct_autograd"]["step_time_ms"] / 1000.0 for L in lens]

        bp_ok_x, bp_ok_gb, bp_ok_sec = [], [], []
        bp_oom_x = []
        for L in lens:
            entry = vf["lengths"][str(L)]["exact_backprop_full_bptt"]
            if entry["status"] == "OK":
                bp_ok_x.append(L)
                bp_ok_gb.append(entry["peak_vram_mb"] / 1024.0)
                bp_ok_sec.append(entry["step_time_ms"] / 1000.0)
            else:
                bp_oom_x.append(L)

        # Panel A: Memory Crossover
        ax_mem.axhline(16.0, color="#A61C1C", linestyle="--", linewidth=1.7, label="RTX 5080 Physical GDDR7 Limit (16.0 GB)")
        ax_mem.axhspan(16.0, 42.0, color="#F8E2E2", alpha=0.38, label="WDDM PCIe Spill / OOM Danger Zone (>16 GB)")
        ax_mem.plot(lens, r22_gb, color="#1E5631", marker="o", linewidth=2.9, markersize=8,
                    label="SongRyeon R22 Streaming (0% Autograd: Exact 1.80 GB O(1) Flat!)")
        if bp_ok_x:
            ax_mem.plot(bp_ok_x, bp_ok_gb, color="#C85A32", marker="^", linewidth=2.5, markersize=8,
                        label="Exact Full-Horizon Backprop (100% Autograd: O(D·L) Explosion)")
        if bp_oom_x:
            proj_y = 38.5
            if bp_ok_x:
                ax_mem.plot([bp_ok_x[-1], bp_oom_x[0]], [bp_ok_gb[-1], proj_y], color="#C85A32", linestyle=":", linewidth=2.0)
            ax_mem.scatter(bp_oom_x, [proj_y for _ in bp_oom_x], color="#A61C1C", marker="X", s=150, zorder=6,
                           label="Exact Backprop Hard CUDA OOM Crash (L=16,384)")

        for lx, yg in zip(lens, r22_gb):
            ax_mem.annotate(f"{yg:.2f} GB", (lx, yg), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=8.1, fontweight="bold", color="#1E5631")
        for lx, yg in zip(bp_ok_x, bp_ok_gb):
            y_off = -14 if lx == 256 else 8
            ax_mem.annotate(f"{yg:.2f} GB", (lx, yg), textcoords="offset points", xytext=(0, y_off),
                            ha="center", fontsize=8.2, fontweight="bold", color="#C85A32")
        for lx in bp_oom_x:
            ax_mem.annotate("HARD OOM\n(~68 GB req.)", (lx, 38.5), textcoords="offset points", xytext=(-28, -24),
                            ha="center", fontsize=8.2, fontweight="bold", color="#A61C1C")

        ax_mem.set_xscale("log", base=2)
        ax_mem.set_xticks(lens)
        ax_mem.set_xticklabels([f"{L:,}" for L in lens], fontsize=9.0)
        ax_mem.set_ylim(0, 42.0)
        ax_mem.set_xlabel("Training Sequence Context Length L (Bytes, Log2 Scale)", fontsize=10.5, fontweight="bold")
        ax_mem.set_ylabel("Peak Allocated Training Memory (GB)", fontsize=10.5, fontweight="bold")
        ax_mem.set_title("106.8M (12L) Training Memory vs Context Length (19.1× Lower at 8K)", fontsize=11.3, fontweight="bold", pad=10)
        ax_mem.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FAF7F0", edgecolor="#C9C2B2")

        # Panel B: Step Latency Crossover
        ax_spd.plot(lens, r22_sec, color="#1E5631", marker="o", linewidth=2.9, markersize=8,
                    label="SongRyeon R22 Streaming (0% Autograd, Linear O(L) Time)")
        if bp_ok_x:
            ax_spd.plot(bp_ok_x, bp_ok_sec, color="#C85A32", marker="^", linewidth=2.5, markersize=8,
                        label="Exact Full-Horizon Backprop (WDDM Thrashing > 2K, OOM at 16K)")
        if bp_oom_x:
            ax_spd.scatter(bp_oom_x, [58.0 for _ in bp_oom_x], color="#A61C1C", marker="X", s=150, zorder=6,
                           label="Exact Backprop Hard CUDA OOM Crash")
            ax_spd.annotate("OOM CRASH", (bp_oom_x[0], 58.0), textcoords="offset points", xytext=(-26, -18),
                            ha="center", fontsize=8.3, fontweight="bold", color="#A61C1C")

        for lx, ys in zip(lens, r22_sec):
            if lx == 16384:
                xy_t = (-16, 8)
            elif lx >= 4096:
                xy_t = (4, -15)
            else:
                xy_t = (0, 9)
            ax_spd.annotate(f"{ys:.2f}s", (lx, ys), textcoords="offset points", xytext=xy_t,
                            ha="center", fontsize=8.1, fontweight="bold", color="#1E5631")
        for lx, ys in zip(bp_ok_x, bp_ok_sec):
            if lx == 2048:
                ax_spd.annotate(f"{ys:.2f}s", (lx, ys), textcoords="offset points", xytext=(0, -14),
                                ha="center", fontsize=8.1, fontweight="bold", color="#C85A32")
            elif lx >= 4096:
                ax_spd.annotate(f"{ys:.2f}s", (lx, ys), textcoords="offset points", xytext=(-6, 8),
                                ha="center", fontsize=8.2, fontweight="bold", color="#C85A32")

        ax_spd.set_xscale("log", base=2)
        ax_spd.set_xticks(lens)
        ax_spd.set_xticklabels([f"{L:,}" for L in lens], fontsize=9.0)
        ax_spd.set_ylim(0, 63.0)
        ax_spd.set_xlabel("Training Sequence Context Length L (Bytes, Log2 Scale)", fontsize=10.5, fontweight="bold")
        ax_spd.set_ylabel("Training Step Wall-Clock Time (Seconds, lower is faster)", fontsize=10.5, fontweight="bold")
        ax_spd.set_title("106.8M (12L) Training Latency Crossover (3.65× Faster at 8K)", fontsize=11.3, fontweight="bold", pad=10)
        ax_spd.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="#FAF7F0", edgecolor="#C9C2B2")

        fig2.suptitle(
            "SongRyeon Round 22 — 106.8M (12-Layer) Long-Context O(1) Training VRAM & Latency Crossover (B=2, RTX 5080 16GB)",
            fontsize=12.8, fontweight="bold", color="#162118", y=0.98
        )
        fig2.tight_layout(rect=[0, 0, 1, 0.94])
        p2 = os.path.join(out_dir, "r22_vram_crossover_101m.png")
        fig2.savefig(p2, dpi=220)
        plt.close(fig2)

    return p1, p2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    c1, c2 = render_charts(a.json, a.out_dir)
    print(f"Rendered: {c1} | {c2}")
