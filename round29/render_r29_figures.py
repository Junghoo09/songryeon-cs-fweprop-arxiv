import json
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
})

HERE = Path(__file__).resolve().parent
ART = Path(__file__).resolve().parent.parent / "assets"


def main():
    v29 = json.loads((HERE / "verify_r29_3d_tension_rtrl_fp64.json").read_text(encoding="utf-8"))
    a29 = json.loads((HERE / "r29a_equal_param_rank_bottleneck_and_enwik8_arena.json").read_text(encoding="utf-8"))
    b29 = json.loads((HERE / "r29b_93m_b1_anchor_space_rtrl_cudagraph_and_physics.json").read_text(encoding="utf-8"))

    # =========================================================================
    # FIGURE 1: Gate-0 Gravity Collapse + Equal-Budget Rank/Arena + 4L enwik8
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)

    # Panel (a): Gate-0 Free 3D Pairwise Gravity Collapse + Equal-Budget erank
    ax = axes[0]
    traj = v29["gate0_naive_pairwise_3d_gravity_falsification"]["gravitational_collapse_50steps"]["trajectory"]
    steps = [x["step"] for x in traj]
    eranks = [x["erank"] for x in traj]
    ax.plot(steps, eranks, "o-", color="#dc2626", lw=2.3, ms=5.5, label="Gate-0: Free 3D Gravity (335x slower, O(d^4))")
    ax.axhline(51.73, color="#1e293b", ls="--", lw=1.3, label="Full Dense 64x64 (erank = 51.7)")
    ax.axhline(48.09, color="#0d9488", ls="-.", lw=1.8, label="Thm R29-1B Elastic Green+Ridge (8x, erank = 48.1)")
    ax.axhline(23.61, color="#d97706", ls=":", lw=1.7, label="Thm R29-1A Screened Gravity (8x, erank = 23.6)")
    ax.axhline(3.90, color="#6366f1", ls="--", lw=1.6, label="Flat LoRA r=4 (8x, rank=4, erank = 3.9)")
    ax.set_title("(a) Gate-0 Collapse vs 8x-Compressed Effective Rank")
    ax.set_xlabel("Unanchored 3D Pairwise Gravity Step")
    ax.set_ylabel("Shannon Effective Rank erank(W) [d=64]")
    ax.set_ylim(0, 60)
    ax.grid(True, alpha=0.28, ls="--")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=7.4)
    ax.text(
        18, 12.5,
        "FP64 Exactness (0% Autograd vs BPTT):\n"
        "R29-1A (3D Gravity): max |err| = 9.10e-15\n"
        "R29-1B (Green+Ridge): max |err| = 5.33e-15\n"
        "Gate-0 Collapse: erank 50.8 -> 1.000",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef2f2", edgecolor="#dc2626", alpha=0.95),
    )

    # Panel (b): Experiment A-1 Regime II RankStress (Delta = 1024, 8x compression)
    ax = axes[1]
    d1k = a29["experiment_a1_regime2_rankstress"]["by_delta"]["Delta_1024"]
    order = [
        ("1_Full_Dense_RTRL", "Full Dense\n(1.0x, 12.3K)", "#334155"),
        ("5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL", "R29-1B Green\n+Ridge (8.1x)", "#0d9488"),
        ("2_Flat_LoRA_RTRL", "Flat LoRA\nr=4 (8.0x)", "#6366f1"),
        ("4_Pure_GreenMesh_NoRidge_RTRL", "Pure Green\nNoRidge (8.1x)", "#38bdf8"),
        ("3_Frozen_RandomBasis_RTRL", "Random\nBasis (8.1x)", "#94a3b8"),
        ("5a_SongRyeon_R29_3D_ScreenedGravity_RTRL", "R29-1A 3D\nGravity (8.0x)", "#ea580c"),
    ]
    xs = np.arange(len(order))
    means = [d1k[k]["acc_mean_pct"] for k, _, _ in order]
    stds = [d1k[k]["acc_std_pct"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    bars = ax.bar(xs, means, yerr=stds, capsize=4, color=cols, edgecolor="#0f172a", lw=0.9, width=0.62, alpha=0.92)
    ax.axhline(12.5, color="#dc2626", ls=":", lw=1.2, label="Chance (12.5%)")
    ax.scatter([1, 5], [89.0, 84.0], marker="*", s=140, color="#f59e0b", edgecolor="#78350f", zorder=6,
               label="Locked Preds (89% / 84% -> Honest Miss!)")
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, min(103, m + s + 2.2), f"{m:.1f}%\n(±{s:.1f})",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("8-Entity Overwrite Accuracy (%, 3 Seeds)")
    ax.set_title("(b) R29-A1: 8x-Compressed Associative Overwrite (Delta=1024)")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=7.5)

    # Panel (c): Experiment A-2 4-Layer Real enwik8 Continual Stream (3 Seeds)
    ax = axes[2]
    enw = a29["experiment_a2_4layer_enwik8_online_stream"]["results_by_arm"]
    e_order = [
        ("1_Full_Dense_RTRL", "Full Dense\n(1.0x, 1.05M)", "#334155"),
        ("5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL", "R29-1B Green\n+Ridge (8.02x)", "#0d9488"),
        ("4_Pure_GreenMesh_NoRidge_RTRL", "Pure Green\nNoRidge (8.0x)", "#38bdf8"),
        ("3_Frozen_RandomBasis_RTRL", "Random\nBasis (8.0x)", "#94a3b8"),
        ("5a_SongRyeon_R29_3D_ScreenedGravity_RTRL", "R29-1A 3D\nGravity (8.0x)", "#ea580c"),
        ("2_Flat_LoRA_RTRL", "Flat LoRA\nr=16 (8.0x)", "#6366f1"),
    ]
    xe = np.arange(len(e_order))
    b_means = [enw[k]["last_200_bpb_mean"] for k, _, _ in e_order]
    b_stds = [enw[k]["last_200_bpb_std"] for k, _, _ in e_order]
    b_eranks = [enw[k]["L3_erank_Wk_mean"] for k, _, _ in e_order]
    b_cols = [c for _, _, c in e_order]
    ebars = ax.bar(xe, b_means, yerr=b_stds, capsize=4, color=b_cols, edgecolor="#0f172a", lw=0.9, width=0.60, alpha=0.92)
    for b, m, erk in zip(ebars, b_means, b_eranks):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.055, f"{m:.4f}\n(er={erk:.0f})",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, lbl, _ in e_order], fontsize=7.8)
    ax.set_ylim(2.38, 2.90)
    ax.set_ylabel("4-Layer enwik8 Final 200-Step BPB (Lower = Better)")
    ax.set_title("(c) R29-A2: 4L Real enwik8 Online BPB (3 Seeds)")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.text(
        0.97, 0.96,
        "Prediction #3 HIT:\n"
        "R29-1B (2.5973 BPB, erank=132)\n"
        "beats Flat LoRA (2.7398, erank=4.6)\n"
        "by -0.1425 BPB & trails 1.0x Dense\n"
        "by only +0.0350 BPB (pred: 0.03-0.08)!",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor="#0d9488", alpha=0.95),
    )

    for dst in [HERE / "r29_fig1_3d_tension_rank_and_enwik8.png", ART / "r29_fig1_3d_tension_rank_and_enwik8.png"]:
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 93M B=1 Anchor-Space RTRL CUDAGraph VRAM/Speed/Energy/BPB
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)
    m93 = b29["modes_93m_b1_w64"]
    e93 = b29["enwik8_b1_cudagraph_400step_learning"]
    m_keys = [
        ("1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph", "R28 Dense\nAll8-Dual2x4", "#334155"),
        ("2_R29_1A_3D_ScreenedGravity_All8Layer_CUDAGraph", "R29-1A 3D\nGravity (M=2)", "#ea580c"),
        ("3a_R29_1B_3D_ElasticGreenRidge_k128_AnchorRTRL_CUDAGraph", "R29-1B Green\nAnchor k=128", "#0d9488"),
        ("3b_R29_1B_3D_ElasticGreenRidge_k64_AnchorRTRL_CUDAGraph", "R29-1B Green\nAnchor k=64", "#0284c7"),
    ]
    xm = np.arange(len(m_keys))

    # Panel (a): Peak VRAM & RTRL Trace Memory Breakdown
    ax = axes[0]
    vrams = [m93[k]["peak_vram_mib"] for k, _, _ in m_keys]
    traces = [m93[k]["rtrl_trace_mib"] for k, _, _ in m_keys]
    w = 0.35
    b1 = ax.bar(xm - w/2, vrams, width=w, color=[c for _, _, c in m_keys], edgecolor="#0f172a", label="Allocated Peak VRAM (MiB)")
    b2 = ax.bar(xm + w/2, traces, width=w, color="#cbd5e1", edgecolor="#0f172a", hatch="//", label="All-8-Layer RTRL Trace (MiB)")
    ax.axhline(740.0, color="#f59e0b", ls="--", lw=1.4, label="Locked Pred. VRAM (740 MiB)")
    for b, val in zip(b1, vrams):
        ax.text(b.get_x() + b.get_width()/2, val + 18, f"{val:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b, val in zip(b2, traces):
        ax.text(b.get_x() + b.get_width()/2, val + 18, f"{val:.0f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in m_keys])
    ax.set_ylim(0, 1250)
    ax.set_ylabel("Memory Footprint (MiB)")
    ax.set_title("(a) 93M-Arch B=1 Online Training VRAM & RTRL Traces")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel (b): CUDAGraph Throughput & 40 Hz NVML Energy
    ax = axes[1]
    ax2 = ax.twinx()
    toks = [m93[k]["tok_per_sec"] for k, _, _ in m_keys]
    emj = [m93[k]["gross_mj_per_tok"] for k, _, _ in m_keys]
    bt = ax.bar(xm - w/2, toks, width=w, color=[c for _, _, c in m_keys], edgecolor="#0f172a", alpha=0.90, label="Throughput (tok/s)")
    be = ax2.bar(xm + w/2, emj, width=w, color="#fca5a5", edgecolor="#991b1b", hatch="..", label="40Hz NVML Gross Energy (mJ/tok)")
    for b, val in zip(bt, toks):
        ax.text(b.get_x() + b.get_width()/2, val + 45, f"{val:.0f}\n/s", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b, val in zip(be, emj):
        ax2.text(b.get_x() + b.get_width()/2, val + 2.2, f"{val:.1f}\nmJ", ha="center", va="bottom", fontsize=7.5, color="#991b1b", fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in m_keys])
    ax.set_ylim(0, 2950)
    ax2.set_ylim(0, 130)
    ax.set_ylabel("CUDAGraph Throughput (tok/s)")
    ax2.set_ylabel("Gross GPU Energy (mJ / token)", color="#991b1b")
    ax.set_title("(b) Digital GPU Speedup (R29-1B) vs Distance Tax (R29-1A)")
    ax.grid(True, axis="y", alpha=0.28, ls="--")

    # Panel (c): B=1 enwik8 400-step learning + Track-2 Analog KCL Ledger
    ax = axes[2]
    bpbs = [e93[k]["last_100_bpb"] for k, _, _ in m_keys]
    gains = [e93[k]["bpb_improvement_first_to_last100"] for k, _, _ in m_keys]
    bb = ax.bar(xm, bpbs, width=0.52, color=[c for _, _, c in m_keys], edgecolor="#0f172a", alpha=0.92)
    for b, val, g in zip(bb, bpbs, gains):
        ax.text(b.get_x() + b.get_width()/2, val + 0.008, f"{val:.4f} BPB\n(-{g:.3f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in m_keys])
    ax.set_ylim(3.35, 3.62)
    ax.set_ylabel("enwik8 B=1 Last-100 BPB (400 Steps, Lower=Better)")
    ax.set_title("(c) 93M B=1 Real-Time Adaptation & Track-2 KCL")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.text(
        0.03, 0.96,
        "R29-1B (k=128) Best on B=1 enwik8:\n"
        "3.4328 BPB (vs R28 Dense 3.4525) at\n"
        "752 MiB (-29%), 64.3 mJ/tok (-19%)!\n"
        "Track-2 Passive RRAM-CMOS Mesh (28nm):\n"
        "KCL O(1) settling = 0.93 ns (7.1 ns w/ DAC),\n"
        "0.613 uJ/tok incl. 97.1% ADC/DAC boundary.",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor="#0d9488", alpha=0.95),
    )

    for dst in [HERE / "r29_fig2_93m_anchor_rtrl_and_physics.png", ART / "r29_fig2_93m_anchor_rtrl_and_physics.png"]:
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("RENDERED R29 FIGURES OK")


if __name__ == "__main__":
    main()
