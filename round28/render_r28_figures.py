"""
SongRyeon Round 28 (Camp 7) — Publication Figure Renderer (`render_r28_figures.py`)
===================================================================================
Renders two 300-DPI publication figures (pure English `DejaVu Sans` typography, zero GPU needed):

  1. `r28_fig1_all8_dualsketch_93m_b1.png`:
       - Panel (a): Theorem R28-1 FP64 Unbiased Monte-Carlo Cosine Convergence (`N = 1..1024`, `16x / 64x / 128x`
         compression) + Full-Rank `< 1e-14` (`7.55e-15`) & Rank-Factored vs 7D (`1.01e-16`) callout.
       - Panel (b): `93.0M B = 1 CUDAGraph` Allocated VRAM (`MiB`) & Throughput (`tok/s`) across
         `R27 Top2-Ek (2/8L)` vs `R28 All8-DualSketch 4x4 & 2x4 (All 8/8L)` vs `R27 Mk` vs `TBPTT-64`.
       - Panel (c): `40 Hz NVML` Hardware Energy (`Gross & Dynamic mJ/tok`) + `enwik8` 400-Step Final BPB (`3.4372`).

  2. `r28_fig2_regime2_16k_phase_transition_and_ojatrap.png`:
       - Panel (a): Theorem R28-2 Oja Spectral Trap (`lambda_nuis = 0.810 ~ lambda_ent = 0.882 >> lambda_cls = 0.451`,
         `63.4%` nuisance capture, `97.3%` class loss) & 6-Write Key Survival (`26.6% -> 40.7%`, `42.7% -> 59.0%`).
       - Panel (b): Pre-Registered Fixed-Window Arena (`tw = 880 / 1,650 / 2,800`, 3 Locked Seeds `101..103`),
         transparently displaying `<Gachi-Teullim>` Locked Prediction `71.0%` vs Actual `19.19%` at `Delta = 16,384`.
       - Panel (c): Post-Hoc Query-Cycle-Matched (`6.45xDelta -> 13.75xDelta`, `tw = 1,650 -> 3,520`, `0%` Replay)
         Phase Transition at `Delta = 16,384` (`97.81%` R28-Exact vs `62.12%` R27 vs `22.05%` 1D SSM vs `11.79%` Oja)
         + `2 x 2` `(Subtractive Adapter x Content WD)` Factorial Decomposition (auto-updates after audit patch!).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

DEFAULT_COMMANDER_ARTIFACT_DIR = Path(
    str(Path(__file__).resolve().parent.parent / "assets")
)


def _save_dual_targets(fig: plt.Figure, filename: str, out_dirs: list[Path], dpi: int = 300) -> list[Path]:
    saved = []
    for d in out_dirs:
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
            p = d / filename
            fig.savefig(p, dpi=dpi, bbox_inches="tight")
            saved.append(p)
    return saved


def render_fig1_all8_dualsketch_93m_b1(here_dir: Path, out_dirs: list[Path], dpi: int = 300) -> list[Path]:
    d_fp = json.loads((here_dir / "verify_r28_dual_sketched_key_and_whitening_fp64.json").read_text(encoding="utf-8"))
    d_b = json.loads((here_dir / "r28b_93m_b1_all8layer_dualsketch_cudagraph.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.5), dpi=dpi)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel (a): Theorem R28-1 FP64 Unbiased Monte-Carlo Cosine Convergence
    # =========================================================================
    mc = d_fp["theorem_r28_1_dualsketch_unbiasedness_and_variance_fp64"]
    ns = [1, 4, 16, 64, 256, 512, 1024]
    mc_series = [
        ("dk16_mL4_mA4_16x_compression", "dk=16, 4x4 (16x Comp.)", "o-", "#0f766e", 2.6),
        ("dk32_mL4_mA4_64x_compression", "dk=32, 4x4 (64x Comp.)", "s-", "#0284c7", 2.3),
        ("dk32_mL2_mA4_128x_compression", "dk=32, 2x4 (128x Comp.)", "^-", "#4f46e5", 2.1),
    ]
    for key, lbl, fmt, col, lw in mc_series:
        ckpts = mc[key]["mc_convergence_by_draws"]
        ys_wk = [ckpts[f"N_{n}"]["gWk_cosine"] for n in ns]
        ys_wp = [ckpts[f"N_{n}"]["gWphs_cosine"] for n in ns]
        ax1.plot(ns, ys_wk, fmt, color=col, lw=lw, markersize=6.0, label=f"{lbl} [gWk]")
        ax1.plot(ns, ys_wp, "--", color=col, lw=1.2, alpha=0.55)

    ax1.axhline(1.0, color="#334155", linestyle="-", lw=1.0, alpha=0.5)
    ax1.axhline(0.90, color="#ea580c", linestyle=":", lw=1.6, label="Gate-0 Threshold (cos = 0.90)")
    ax1.scatter([256], [0.94], marker="*", s=135, color="#d97706", zorder=6, label="Locked Pred. (N=256: 0.94)")

    fr = d_fp["theorem_r28_1_full_rank_exactness_fp64"]["coupled_complex_linear_v"]
    badge_txt = (
        f"Full-Rank (mL=mA=dk) FP64:\n"
        f"  max |grad err| = {fr['max_grad_abs_err_fp64']:.2e} (< 1e-14)\n"
        f"  Factored vs 7D = {fr['rank_factored_vs_naive_7d_max_abs_err_fp64']:.2e}\n"
        f"  (Dashed = gWphs cosine)"
    )
    ax1.text(
        0.03,
        0.74,
        badge_txt,
        transform=ax1.transAxes,
        fontsize=7.4,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.9),
    )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns], fontsize=8.4)
    ax1.set_ylim(0.0, 1.07)
    ax1.set_xlabel("Independent Dual-Sketch Draws N (log2)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Cosine Similarity vs Exact FP64 BPTT", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Thm R28-1: FP64 Unbiased Dual-Sketch Convergence", fontsize=10.3, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.32)
    ax1.legend(fontsize=7.4, loc="lower right", framealpha=0.93)

    # =========================================================================
    # Panel (b): 93.0M (B=1) CUDAGraph Allocated VRAM & Throughput
    # =========================================================================
    m93 = d_b["modes_93m_b1_w64"]
    arms_b = [
        ("2_R27_EventGate_Sk4_Top2_Ek_mL2_UnsketchedA_CUDAGraph", "R27 Top2-Ek\n(2/8L, mL=2)", "#dc2626"),
        ("3b_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL4_mA4_CUDAGraph", "R28 All8-Ek\n(8/8L, 4x4)", "#0284c7"),
        ("3a_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL2_mA4_CUDAGraph", "R28 All8-Ek\n(8/8L, 2x4)", "#0f766e"),
        ("1_R27_EventGate_Sk4_Mk_CUDAGraph", "R27 Gate+Mk\n(0/8L Ek)", "#64748b"),
        ("4_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph", "TBPTT-64\n(Blind >64)", "#ea580c"),
    ]
    xb = np.arange(len(arms_b))
    vrams = [m93[k]["peak_vram_mib"] for k, _, _ in arms_b]
    tps = [m93[k]["tok_per_sec"] for k, _, _ in arms_b]
    cols_b = [c for _, _, c in arms_b]

    w_bar = 0.38
    bars_v = ax2.bar(xb - w_bar / 2, vrams, width=w_bar, color=cols_b, alpha=0.88, edgecolor="#0f172a", lw=0.9, label="Alloc VRAM (MiB)")
    ax2.axhline(4096.0, color="#b91c1c", linestyle=":", lw=1.3, label="4 GiB Edge Ceiling")
    ax2.axhline(1350.0, color="#0f766e", linestyle="--", lw=1.2, alpha=0.8, label="R28 VRAM Gate (1,350 MiB)")
    ax2.set_ylim(0, 4750)
    ax2.set_ylabel("Allocated Peak VRAM (MiB)", fontsize=9.8, fontweight="bold", color="#0f172a")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl, _ in arms_b], fontsize=8.0, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.30)

    for b, vr in zip(bars_v, vrams):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            vr + 65,
            f"{vr:,.0f}\nMiB",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#0f172a",
        )

    ax2_r = ax2.twinx()
    bars_t = ax2_r.bar(
        xb + w_bar / 2,
        tps,
        width=w_bar,
        color="#f1f5f9",
        edgecolor=cols_b,
         hatch="//",
        lw=1.5,
        label="Throughput (tok/s)",
    )
    ax2_r.axhline(1750.0, color="#1d4ed8", linestyle="-.", lw=1.2, alpha=0.75, label="R28 Speed Gate (1,750 tok/s)")
    ax2_r.set_ylim(0, 4250)
    ax2_r.set_ylabel("CUDAGraph Throughput (tok/s)", fontsize=9.8, fontweight="bold", color="#1e3a8a")

    for b, tp in zip(bars_t, tps):
        ax2_r.text(
            b.get_x() + b.get_width() / 2,
            tp + 65,
            f"{tp:,.0f}\ntok/s",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold",
            color="#1e3a8a",
        )

    ax2.annotate(
        "All 8 Layers Active:\n3.79x Lower VRAM\n1.88x Faster vs Top2-Ek!",
        xy=(2 - w_bar / 2, 1330.0),
        xytext=(0.72, 3050.0),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.6, connectionstyle="arc3,rad=-0.12"),
        fontsize=7.8,
        fontweight="bold",
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ecfdf5", edgecolor="#0f766e", lw=1.0),
    )

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1[:3] + [h2[1]], l1[:3] + [l2[1]], fontsize=6.9, loc="upper right", framealpha=0.92)
    ax2.set_title("(b) 93.0M (B=1) All-8-Layer Dual-Sketch VRAM & Speed", fontsize=10.3, fontweight="bold")

    # =========================================================================
    # Panel (c): 40 Hz NVML Energy (Gross/Dynamic mJ/tok) & enwik8 Final BPB
    # =========================================================================
    ew = d_b["enwik8_b1_cudagraph_400step_learning"]
    arms_c = [
        ("2_R27_EventGate_Sk4_Top2_Ek_mL2_UnsketchedA_CUDAGraph", "r27_event_sketched", "R27 Top2-Ek\n(2/8L, mL=2)", "#dc2626"),
        ("3b_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL4_mA4_CUDAGraph", "r28_all8_dualsketch_4x4", "R28 All8-Ek\n(8/8L, 4x4)", "#0284c7"),
        ("3a_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL2_mA4_CUDAGraph", "r28_all8_dualsketch_2x4", "R28 All8-Ek\n(8/8L, 2x4)", "#0f766e"),
        ("1_R27_EventGate_Sk4_Mk_CUDAGraph", "r27_event_gate_mk", "R27 Gate+Mk\n(0/8L Ek)", "#64748b"),
    ]
    xc = np.arange(len(arms_c))
    dyn_mj = [m93[k]["dynamic_mj_per_tok"] for k, _, _, _ in arms_c]
    gross_mj = [m93[k]["gross_mj_per_tok"] for k, _, _, _ in arms_c]
    idle_mj = [g - d for g, d in zip(gross_mj, dyn_mj)]
    last_bpb = [ew[ek]["last_100_bpb"] for _, ek, _, _ in arms_c]
    cols_c = [c for _, _, _, c in arms_c]

    ax3.bar(xc, dyn_mj, width=0.46, color=cols_c, edgecolor="#0f172a", lw=0.9, label="Dynamic GPU Energy (mJ/tok)")
    ax3.bar(xc, idle_mj, width=0.46, bottom=dyn_mj, color="#cbd5e1", edgecolor="#0f172a", lw=0.9, label="Idle Power Share (Gross Total)")
    for i_c, (g_v, d_v) in enumerate(zip(gross_mj, dyn_mj)):
        ax3.text(
            i_c,
            g_v + 3.5,
            f"{g_v:.1f} gross\n({d_v:.1f} dyn)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#0f172a",
        )

    ax3.set_ylim(0, 215)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for _, _, lbl, _ in arms_c], fontsize=8.1, fontweight="bold")
    ax3.set_ylabel("40 Hz NVML GPU Energy (mJ / token)", fontsize=9.8, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.30)

    ax3_r = ax3.twinx()
    ax3_r.plot(xc, last_bpb, "D-", color="#7c3aed", lw=2.4, markersize=7.5, label="enwik8 Final 100-Step BPB (lower=better)")
    for i_c, b_v in enumerate(last_bpb):
        off_y = -0.0085 if i_c in (1, 2) else 0.0055
        va_m = "top" if off_y < 0 else "bottom"
        ax3_r.text(
            i_c,
            b_v + off_y,
            f"{b_v:.4f} BPB",
            ha="center",
            va=va_m,
            fontsize=7.6,
            fontweight="bold",
            color="#5b21b6",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#f5f3ff", edgecolor="#c4b5fd", lw=0.7),
        )
    ax3_r.set_ylim(3.410, 3.505)
    ax3_r.set_ylabel("enwik8 Online Last-100 BPB (from step0=8.6235)", fontsize=9.5, fontweight="bold", color="#5b21b6")

    h3a, l3a = ax3.get_legend_handles_labels()
    h3b, l3b = ax3_r.get_legend_handles_labels()
    ax3.legend(h3a + h3b, l3a + l3b, fontsize=7.2, loc="upper right", framealpha=0.92)
    ax3.set_title("(c) NVML Energy & enwik8 B=1 Online BPB ( RTX 5080 )", fontsize=10.3, fontweight="bold")

    fig.tight_layout()
    saved = _save_dual_targets(fig, "r28_fig1_all8_dualsketch_93m_b1.png", out_dirs, dpi=dpi)
    plt.close(fig)
    return saved


def render_fig2_regime2_16k_phase_transition_and_ojatrap(here_dir: Path, out_dirs: list[Path], dpi: int = 300) -> list[Path]:
    d_fp = json.loads((here_dir / "verify_r28_dual_sketched_key_and_whitening_fp64.json").read_text(encoding="utf-8"))
    d_a = json.loads((here_dir / "r28a_regime2_16k_65k_overwrite_arena.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.4, 5.6), dpi=dpi)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel (a): Theorem R28-2 Oja Spectral Trap & Cold-Start Key Survival
    # =========================================================================
    r28_2 = d_fp["theorem_r28_2_oja_trap_and_subtractive_key_decorrelation_fp64"]
    spec = r28_2["analytical_salient_centered_spectrum"]
    oja_cap = r28_2["oja_trap_rank8_empirical_subspace_capture_fp64"]
    col_aud = r28_2["cold_start_householder_key_collision_audit_fp64"]

    cats_a = [
        "16-D Nuisance\n(lam=0.810)",
        "6-D Entity\n(lam=0.882)",
        "8-D Class\n(lam=0.451)",
        "6-Write Surv.\n(dk=8)",
        "6-Write Surv.\n(dk=16)",
    ]
    xa = np.arange(len(cats_a))

    # Left 3 bars: Oja Rank-8 Subspace Capture (%); Right 2 grouped pairs: R27 Raw vs R28 Subtractive Survival (%)
    oja_vals = [
        100.0 * oja_cap["nuisance_16d_fraction_captured"],
        100.0 * oja_cap["entity_6d_fraction_captured"],
        100.0 * oja_cap["class_8d_fraction_captured"],
    ]
    ax1.bar(xa[:3], oja_vals, width=0.52, color=["#dc2626", "#0284c7", "#94a3b8"], edgecolor="#0f172a", lw=0.9)
    for i_o, v_o in enumerate(oja_vals):
        ax1.text(i_o, v_o + 1.8, f"{v_o:.1f}%\nOja Cap.", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    surv_raw = [
        100.0 * col_aud["dk8_raw_unadapted_r27"]["six_intervening_writes_memory_survival"],
        100.0 * col_aud["dk16_raw_unadapted_r27"]["six_intervening_writes_memory_survival"],
    ]
    surv_r28 = [
        100.0 * col_aud["dk8_subtractive_adapted_r28"]["six_intervening_writes_memory_survival"],
        100.0 * col_aud["dk16_subtractive_adapted_r28"]["six_intervening_writes_memory_survival"],
    ]
    w_s = 0.28
    b_sr = ax1.bar(xa[3:] - w_s / 2, surv_raw, width=w_s, color="#f97316", edgecolor="#0f172a", lw=0.9, label="R27 Raw Input (Common-Mode Collision)")
    b_sa = ax1.bar(xa[3:] + w_s / 2, surv_r28, width=w_s, color="#0f766e", edgecolor="#0f172a", lw=0.9, label="R28 Gate-Separated Subtractive")
    for b, v in zip(b_sr, surv_raw):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#c2410c")
    for b, v in zip(b_sa, surv_r28):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f766e")

    ax1.axvline(2.5, color="#475569", linestyle="--", lw=1.1)
    ax1.text(
        1.0,
        82.0,
        f"Oja Spectral Trap (FP64):\n16-D Nuisance (lam=0.81) > Class (0.45)\n-> 63.4% Nuisance, 97.3% Class Lost!",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fef2f2", edgecolor="#dc2626", lw=0.9),
    )
    ax1.text(
        3.52,
        83.5,
        f"Burst Mean ||mu||^2 = {spec['common_mode_uncentered_norm_sq_33d']:.2f}\nAnnihilated Without\nDistorting Entity Geometry",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#0f766e", lw=0.9),
    )
    ax1.set_xticks(xa)
    ax1.set_xticklabels(cats_a, fontsize=7.9, fontweight="bold")
    ax1.set_ylim(0, 98)
    ax1.set_ylabel("Subspace Capture / Memory Survival (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("(a) Thm R28-2: Oja Trap vs Subtractive Key Survival", fontsize=10.3, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.30)
    ax1.legend(fontsize=7.2, loc="upper right", bbox_to_anchor=(1.0, 0.72), framealpha=0.92)

    # =========================================================================
    # Panel (b): Pre-Registered Fixed Budget (`tw = 880 / 1,650 / 2,800`, 3 Seeds)
    # =========================================================================
    res_d = d_a["results_by_delta"]
    deltas = [4096, 16384, 65536]
    series_b = [
        ("SongRyeon_R28_Exact", "SongRyeon R28-Exact (Thm R28-2, 384 st)", "o-", "#0f766e", 2.7),
        ("SongRyeon_R27_Baseline_Ex", "SongRyeon R27-Exact (Raw Input, 384 st)", "s--", "#0284c7", 2.1),
        ("Checkpointing_BPTT_R28", "Checkpointing BPTT (O(Delta) Replay)", "*:", "#7c3aed", 2.0),
        ("Selective_1D_SSM_RTRL_R28_Iso384", "Selective 1D SSM RTRL (Iso-384 st)", "D-", "#4f46e5", 2.0),
        ("Frozen_Write_TTT_R28", "Frozen-Write TTT (Retrieval Only)", "x:", "#64748b", 1.6),
        ("SongRyeon_R28_OjaTrap_Control", "SongRyeon + Linear Oja (Oja Trap!)", "v-", "#dc2626", 2.2),
    ]
    for key, lbl, fmt, col, lw in series_b:
        ys = np.array([res_d[f"Delta_{d}"][key]["mean_acc_pct"] for d in deltas])
        es = np.array([res_d[f"Delta_{d}"][key]["std_acc_pct"] for d in deltas])
        ax2.errorbar(
            deltas,
            ys,
            yerr=[np.minimum(es, ys), np.minimum(es, 100.0 - ys)],
            fmt=fmt,
            color=col,
            lw=lw,
            markersize=6.2,
            capsize=2.8,
            label=lbl,
        )

    ax2.axhline(12.5, color="#64748b", linestyle=":", lw=1.2)
    # Honest `<Gachi-Teullim>` Locked Prediction markers at 16K (71.0%) and 65K (28.0%):
    ax2.scatter([16384, 65536], [71.0, 28.0], marker="*", s=165, color="#d97706", edgecolor="#78350f", zorder=7, label="Locked Predictions (71% @16K, 28% @65K)")
    ax2.annotate(
        "<Gachi-Teullim> Honest Miss @ tw=1,650:\nLocked Pred: 71.0% vs Actual: 19.19%\n(6.45xDelta = 1,236 q -> Pre-Transition;\nEven Full Replay BPTT = 15.32%!)",
        xy=(16384, 19.19),
        xytext=(5300, 42.5),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.5),
        fontsize=7.2,
        fontweight="bold",
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fffbeb", edgecolor="#d97706", lw=1.0),
    )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(deltas)
    ax2.set_xticklabels(["4,096\n(13.8xDelta)", "16,384\n(6.45xDelta)", "65,536\n(2.73xDelta)"], fontsize=8.2, fontweight="bold")
    ax2.set_ylim(2, 104)
    ax2.set_xlabel("Delay Horizon Delta & Locked Cycle Budget", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("6-Entity Overwrite Accuracy (%, 3-Seed Mean+-SD)", fontsize=9.6, fontweight="bold")
    ax2.set_title("(b) Pre-Registered Arena & Honest Prediction Audit", fontsize=10.3, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(fontsize=6.7, loc="upper right", framealpha=0.93)

    # =========================================================================
    # Panel (c): Post-Hoc Cycle-Matched (`tw=1,650 -> 3,520`) Phase Transition & 2x2
    # =========================================================================
    d16_locked = res_d["Delta_16384"]
    d16_cm = d_a.get("supplementary_query_matched_13_75_cycles_tw3520_delta16384", {})

    cm_arms = [
        ("Frozen_Write_TTT_R28", "Frozen\nTTT"),
        ("SongRyeon_R28_OjaTrap_Control", "Oja Trap\nControl"),
        ("Selective_1D_SSM_RTRL_R28_Iso384", "1D SSM\n(Iso-384)"),
        ("SongRyeon_R27_Baseline_Ex", "R27 Exact\n(Adapt OFF,\nWD 0.00)"),
    ]
    # Dynamically include the two off-diagonal 2x2 cells as soon as available in `d16_cm` (or show locked + placeholder):
    has_full_2x2_cm = ("SongRyeon_R28_NoAdapt_WD004" in d16_cm) and ("SongRyeon_R28_Adapt_WD000" in d16_cm)
    if has_full_2x2_cm:
        cm_arms.extend([
            ("SongRyeon_R28_NoAdapt_WD004", "2x2 Cell\n(Adapt OFF,\nWD 0.04)"),
            ("SongRyeon_R28_Adapt_WD000", "2x2 Cell\n(Adapt ON,\nWD 0.00)"),
        ])
    cm_arms.append(("SongRyeon_R28_Exact", "R28 Exact\n(Adapt ON,\nWD 0.04)"))

    xp = np.arange(len(cm_arms))
    y_1650 = [d16_locked[k]["mean_acc_pct"] for k, _ in cm_arms]
    e_1650 = [d16_locked[k]["std_acc_pct"] for k, _ in cm_arms]
    y_3520 = [d16_cm[k]["mean_acc_pct"] for k, _ in cm_arms]
    e_3520 = [d16_cm[k]["std_acc_pct"] for k, _ in cm_arms]

    wp = 0.36
    b_pre = ax3.bar(
        xp - wp / 2,
        y_1650,
        yerr=e_1650,
        capsize=2.5,
        width=wp,
        color="#cbd5e1",
        edgecolor="#334155",
        lw=0.9,
        label="tw=1,650 (6.45xDelta, 1,236 q)",
    )
    cols_cm = ["#94a3b8", "#dc2626", "#4f46e5", "#0284c7"] + (["#60a5fa", "#14b8a6"] if has_full_2x2_cm else []) + ["#0f766e"]
    b_post = ax3.bar(
        xp + wp / 2,
        y_3520,
        yerr=[np.minimum(e_3520, y_3520), np.minimum(e_3520, 100.0 - np.array(y_3520))],
        capsize=2.8,
        width=wp,
        color=cols_cm,
        edgecolor="#0f172a",
        lw=1.0,
        label="tw=3,520 (13.75xDelta, 2,630 q, 0% Replay)",
    )
    ax3.axhline(12.5, color="#64748b", linestyle=":", lw=1.2)

    for b, v, sd_v in zip(b_post, y_3520, e_3520):
        top_err = min(100.0, v + sd_v)
        ax3.text(
            b.get_x() + b.get_width() / 2,
            top_err + 1.8,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#0f172a",
        )

    r28_seeds = d16_cm["SongRyeon_R28_Exact"]["seed_accs"]
    r27_seeds = d16_cm["SongRyeon_R27_Baseline_Ex"]["seed_accs"]
    if has_full_2x2_cm and "two_by_two_factorial_anova_tw3520_delta16384" in d_a:
        anova = d_a["two_by_two_factorial_anova_tw3520_delta16384"]
        note_c = (
            f"Delta = 16,384 Solved (0% Replay, 433 MiB):\n"
            f"  R28-Exact: 97.81% {r28_seeds}\n"
            f"  2x2 Adapter Main Effect: {anova['main_effect_subtractive_adapter_pct_pt']:+.2f}%p\n"
            f"  2x2 Content-WD Main Effect: {anova['main_effect_content_wd004_pct_pt']:+.2f}%p\n"
            f"  (1D SSM Iso-384 stays at 22.05%!)"
        )
    else:
        note_c = (
            f"Delta = 16,384 Solved (0% Replay, 433 MiB):\n"
            f"  R28-Exact: 97.81% {r28_seeds}\n"
            f"  R27-Exact: 62.12% {r27_seeds}\n"
            f"  (Seed 101 Cold-Start Saddle: 25.3% -> 93.4%!)\n"
            f"  1D SSM Iso-384 stays at 22.05% (2,418 MiB)"
        )
    ax3.text(
        0.03,
        0.77,
        note_c,
        transform=ax3.transAxes,
        fontsize=7.3,
        va="center",
        ha="left",
        fontweight="bold",
        color="#064e3b",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#ecfdf5", edgecolor="#0f766e", lw=1.0),
    )

    ax3.set_xticks(xp)
    ax3.set_xticklabels([lbl for _, lbl in cm_arms], fontsize=7.6, fontweight="bold")
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Delta = 16,384 Overwrite Accuracy (%, 3 Seeds)", fontsize=9.6, fontweight="bold")
    ax3.set_title("(c) Post-Hoc Cycle-Matched Phase Transition (Delta=16K)", fontsize=10.3, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.30)
    ax3.legend(fontsize=7.3, loc="upper left", framealpha=0.93)

    fig.tight_layout()
    saved = _save_dual_targets(fig, "r28_fig2_regime2_16k_phase_transition_and_ojatrap.png", out_dirs, dpi=dpi)
    plt.close(fig)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=str, default=os.environ.get("SONGRYEON_ARTIFACT_DIR", ""))
    ap.add_argument("--fig1-only", action="store_true")
    ap.add_argument("--fig2-only", action="store_true")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    here_dir = Path(__file__).resolve().parent
    out_dirs = [here_dir]
    art_dir = Path(args.artifact_dir) if args.artifact_dir else DEFAULT_COMMANDER_ARTIFACT_DIR
    if art_dir not in out_dirs:
        out_dirs.append(art_dir)

    if not args.fig2_only:
        s1 = render_fig1_all8_dualsketch_93m_b1(here_dir, out_dirs, dpi=args.dpi)
        print("[RENDERED FIG 1]:", [str(p) for p in s1], flush=True)
    if not args.fig1_only:
        s2 = render_fig2_regime2_16k_phase_transition_and_ojatrap(here_dir, out_dirs, dpi=args.dpi)
        print("[RENDERED FIG 2]:", [str(p) for p in s2], flush=True)


if __name__ == "__main__":
    main()
