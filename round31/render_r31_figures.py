import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.6,
    "figure.dpi": 300,
})

HERE = Path(__file__).resolve().parent
ART = Path(__file__).resolve().parent.parent / "assets"


def main():
    RES = HERE.parent / "results"
    v31 = json.loads((RES / "results_round31_zeno_homeo_and_pindominant_fp64.json").read_text(encoding="utf-8"))
    a31 = json.loads((RES / "results_round31_three_wounds_arena.json").read_text(encoding="utf-8"))
    b31 = json.loads((RES / "results_round31_93m_b1_michaelis_fold_and_zeno_cudagraph.json").read_text(encoding="utf-8"))

    # =========================================================================
    # FIGURE 1: Thm R31-1 Quantum-Zeno Sketch + Thm R31-2 Iso-Norm Homeostasis
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), constrained_layout=True)

    # Panel (a): FP64 256-Window (16,384-Step) Coverage vs Survival Tradeoff
    ax = axes[0]
    cov_data = v31["theorem_r31_1_adiabatic_zeno_stiefel_dualsketch"]["subspace_coverage_and_256win_survival_fp64"]
    modes_z = [
        ("Frozen\n(eps=0)", 100.0 * cov_data["1_Frozen_eps0"]["coverage_min_eig_8d_fp64"],
         100.0 * cov_data["1_Frozen_eps0"]["trace_survival_norm_256win_fp64"], "#64748b"),
        ("Naive I.I.D.\nResampled", 100.0 * cov_data["2_Naive_PerWindow_IID_Resampling_CovariantProj"]["coverage_min_eig_8d_fp64"],
         100.0 * cov_data["2_Naive_PerWindow_IID_Resampling_CovariantProj"]["trace_survival_norm_256win_fp64"], "#dc2626"),
        ("Zeno Stiefel\n(eps=0.020)", 100.0 * cov_data["3_Adiabatic_Zeno_Stiefel_Transport"]["eps_0.020"]["coverage_min_eig_8d_fp64"],
         100.0 * cov_data["3_Adiabatic_Zeno_Stiefel_Transport"]["eps_0.020"]["trace_survival_norm_256win_fp64"], "#0284c7"),
        ("Zeno Stiefel\n(eps=0.022)", 100.0 * cov_data["3_Adiabatic_Zeno_Stiefel_Transport"]["eps_0.022"]["coverage_min_eig_8d_fp64"],
         100.0 * cov_data["3_Adiabatic_Zeno_Stiefel_Transport"]["eps_0.022"]["trace_survival_norm_256win_fp64"], "#0d9488"),
    ]
    xz = np.arange(len(modes_z))
    w = 0.35
    b_surv = ax.bar(xz - w/2, [m[2] for m in modes_z], width=w, color=[m[3] for m in modes_z], edgecolor="#0f172a", label="16K Trace Survival (%)")
    b_cov = ax.bar(xz + w/2, [m[1] for m in modes_z], width=w, color="#fde68a", edgecolor="#78350f", hatch="//", label="8D Min Eigenvalue Coverage (x100)")
    for b, val in zip(b_surv, [m[2] for m in modes_z]):
        lbl = "1.8e-44%" if val < 1e-6 else f"{val:.1f}%"
        ax.text(b.get_x() + b.get_width()/2, val + 1.8, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for b, val in zip(b_cov, [m[1] for m in modes_z]):
        ax.text(b.get_x() + b.get_width()/2, val + 1.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.3, color="#78350f", fontweight="bold")
    ax.set_xticks(xz)
    ax.set_xticklabels([m[0] for m in modes_z], fontsize=7.9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Survival (%) / 8D Min Coverage (x100)")
    ax.set_title("(a) Thm R31-1: FP64 16K Quantum-Zeno Tradeoff")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper right", fontsize=7.3)
    ax.text(
        0.22, 0.82,
        "FP64 Rotating RTRL vs BPTT:\nmax |err| = 5.55e-15 (<1e-13)\nIso-Uniform Coverage = 50.0",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdfa", edgecolor="#0d9488", alpha=0.95),
    )

    # Panel (b): Experiment A-1 Regime II Delta=16,384 (tw=3,520, 4x4 Sketch 271.5 MiB)
    ax = axes[1]
    a1 = a31["experiment_a1_regime2_16384_tw3520_zeno_stiefel_dualsketch"]["results_by_arm"]
    a1_order = [
        ("2_Naive_IID_Resampled_DualSketch_4x4", "Naive I.I.D.\n4x4 (272M)", "#dc2626"),
        ("1_R28_Frozen_DualSketch_4x4", "R28 Incoh.\n4x4 (274M)", "#64748b"),
        ("3_R31_1_Adiabatic_Zeno_Stiefel_DualSketch_4x4", "R31-1 Zeno\n4x4 (272M)", "#0284c7"),
        ("1b_Coherent_Frozen_DualSketch_4x4_ZeroConfound", "1b Coherent+\nStdAdamW (272M)", "#0d9488"),
        ("4_R28_Exact_FullRank_Reference", "R28 Exact\n8x8 (465M)", "#334155"),
    ]
    xa1 = np.arange(len(a1_order))
    m_a1 = [a1[k]["mean_acc_pct"] for k, _, _ in a1_order]
    s_a1 = [a1[k]["std_acc_pct"] for k, _, _ in a1_order]
    bars1 = ax.bar(xa1, m_a1, yerr=s_a1, capsize=3.5, color=[c for _, _, c in a1_order], edgecolor="#0f172a", width=0.60, alpha=0.92)
    ax.axhline(12.5, color="#dc2626", ls=":", lw=1.1, label="Chance (12.5%)")
    ax.scatter([2], [81.0], marker="*", s=140, color="#f59e0b", edgecolor="#78350f", zorder=6,
               label="Locked Pred. Zeno (81% -> 47.3%)")
    for b, m, s in zip(bars1, m_a1, s_a1):
        ax.text(b.get_x() + b.get_width()/2, min(104, m + s + 2.0), f"{m:.1f}%\n(±{s:.1f})",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(xa1)
    ax.set_xticklabels([lbl for _, lbl, _ in a1_order], fontsize=7.6)
    ax.set_ylim(0, 116)
    ax.set_ylabel("6-Entity Overwrite Acc @ 16K (%, 3 Seeds)")
    ax.set_title("(b) R31-A1: 16K 4x4 Sketch Rescue & Coherent Frame")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper left", fontsize=7.3)

    # Panel (c): Experiment A-2 Iso-Norm ||x_t||_2 === 3.0 Zero-Threshold Bio-Homeostatic Gate
    ax = axes[2]
    a2_1k = a31["experiment_a2_isonorm_zero_threshold_homeo_arena"]["by_delta"]["Delta_1024"]["results_by_arm"]
    a2_4k = a31["experiment_a2_isonorm_zero_threshold_homeo_arena"]["by_delta"]["Delta_4096"]["results_by_arm"]
    a2_order = [
        ("1_SongRyeon_R28_Hardcoded_RMS2p6_Gate", "R28 Hardcoded\nRMS-2.6 (Blind)"),
        ("2_Stateful_TBPTT64_with_R31_2_BioHomeo_Gate", "TBPTT-64 +\nR31-2 Gate"),
        ("3_Selective_1D_SSM_Iso384_with_R31_2_BioHomeo_Gate", "1D SSM-384 +\nR31-2 Gate"),
        ("4_Frozen_Write_TTT_with_R31_2_BioHomeo_Gate", "Frozen TTT +\nR31-2 Gate"),
        ("5_SongRyeon_R31_2_BioHomeo_Exact", "SongRyeon +\nR31-2 BioHomeo"),
    ]
    xa2 = np.arange(len(a2_order))
    m1k = [a2_1k[k]["mean_acc_pct"] for k, _ in a2_order]
    s1k = [a2_1k[k]["std_acc_pct"] for k, _ in a2_order]
    m4k = [a2_4k[k]["mean_acc_pct"] for k, _ in a2_order]
    s4k = [a2_4k[k]["std_acc_pct"] for k, _ in a2_order]
    b_1k = ax.bar(xa2 - w/2, m1k, yerr=s1k, capsize=2.8, width=w, color="#93c5fd", edgecolor="#1e3a8a", label="Delta = 1,024 (220w)")
    b_4k = ax.bar(xa2 + w/2, m4k, yerr=s4k, capsize=2.8, width=w, color="#0f766e", edgecolor="#042f2e", label="Delta = 4,096 (880w)")
    ax.axhline(12.5, color="#dc2626", ls=":", lw=1.1)
    ax.scatter([4 + w/2], [66.0], marker="*", s=140, color="#facc15", edgecolor="#713f12", zorder=6,
               label="Locked Pred. 4K (66% -> 99.4%!)")
    for b, m in zip(b_4k, m4k):
        ax.text(b.get_x() + b.get_width()/2, min(104, m + 3.2), f"{m:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0f766e")
    for b, m in zip(b_1k, m1k):
        ax.text(b.get_x() + b.get_width()/2, min(104, m + 3.2), f"{m:.1f}%", ha="center", va="bottom", fontsize=6.9, color="#1e3a8a")
    ax.set_xticks(xa2)
    ax.set_xticklabels([lbl for _, lbl in a2_order], fontsize=7.3)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Iso-Norm (||x||=3.0) Overwrite Acc (%)")
    ax.set_title("(c) R31-A2: Zero-Threshold Iso-Norm Surprise Arena")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper left", fontsize=7.2)

    for dst in [ART / "fig22_r31_zeno_and_isonorm_homeostasis.png"]:
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Thm R31-3 Pin-Dominant 1UBQ d=64 Reversal & 93M B=1 4AKE+MM
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), constrained_layout=True)

    # Panel (a): Experiment A-3 d=64 Equal 8x Compression (<= 1,536 QKV Params)
    ax = axes[0]
    a3_1k = a31["experiment_a3_d64_equal_8x_pindominant_1UBQ_arena"]["by_delta"]["Delta_1024"]
    a3_2k = a31["experiment_a3_d64_equal_8x_pindominant_1UBQ_arena"]["by_delta"]["Delta_2048"]
    a3_order = [
        ("2_R30_6c_PinStarved_1UBQ_Allosteric_MWC", "R30-6c 1UBQ\n(64 Pins)"),
        ("3a_R31_3_PinDominant_1UBQ_Helix04_Static", "R31-3a 1UBQ\nStatic (380p)"),
        ("3c_ShuffledPDB_PinDominant_Control", "3c Shuffled\n1UBQ (324p)"),
        ("1_Physics_R29_1B_Flat1D_GreenRidge", "R29-1B 1D\nPhysics (380p)"),
        ("3b_R31_3_PinDominant_1UBQ_Helix04_MichaelisMenten", "R31-3b 1UBQ\n+MM (324p)"),
    ]
    xa3 = np.arange(len(a3_order))
    p1k = [a3_1k[k]["acc_mean_pct"] for k, _ in a3_order]
    s1k_a3 = [a3_1k[k]["acc_std_pct"] for k, _ in a3_order]
    p2k = [a3_2k[k]["acc_mean_pct"] for k, _ in a3_order]
    s2k = [a3_2k[k]["acc_std_pct"] for k, _ in a3_order]
    b1 = ax.bar(xa3 - w/2, p1k, yerr=s1k_a3, capsize=2.8, width=w, color="#cbd5e1", edgecolor="#334155", label="Delta = 1,024 (1UBQ d=64)")
    b2 = ax.bar(xa3 + w/2, p2k, yerr=s2k, capsize=2.8, width=w, color="#0d9488", edgecolor="#042f2e", label="Delta = 2,048 (3/3 Seed Win!)")
    for b, m, s in zip(b1, p1k, s1k_a3):
        ax.text(b.get_x() + b.get_width()/2, min(95, m + s + 1.5), f"{m:.1f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
    for b, m, s in zip(b2, p2k, s2k):
        ax.text(b.get_x() + b.get_width()/2, min(95, m + s + 1.8), f"{m:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f766e")
    ax.set_xticks(xa3)
    ax.set_xticklabels([lbl for _, lbl in a3_order], fontsize=7.6)
    ax.set_ylim(0, 96)
    ax.set_ylabel("8-Entity Overwrite Acc (%, <=1,536p)")
    ax.set_title("(a) R31-A3: d=64 Pin-Dominant 1UBQ Overtakes 1D @ 2K")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel (b): 93M B=1 CUDAGraph VRAM & Throughput
    ax = axes[1]
    ax2 = ax.twinx()
    m93 = b31["modes_93m_b1_w64"]
    m_order = [
        ("1_R28_Dense_All8_FrozenDual2x4_CUDAGraph", "R28 Dense\nFrozen 2x4", "#334155"),
        ("2_R31_1_Dense_All8_ZenoStiefel_Dual2x4_CUDAGraph", "R31-1 Dense\nZeno 2x4", "#0284c7"),
        ("3_R30_6a_RealPDB_4AKE_Fold014_Static_k128_CUDAGraph", "R30-6a 4AKE\nStatic (0,1,4)", "#14b8a6"),
        ("4_R31_3_RealPDB_4AKE_Helix04_MichaelisMenten_k128_CUDAGraph", "R31-3 4AKE\n(0,4)+Mich.M.", "#7c3aed"),
    ]
    xm = np.arange(len(m_order))
    vrams = [m93[k]["peak_vram_mib"] for k, _, _ in m_order]
    toks = [m93[k]["tok_per_sec"] for k, _, _ in m_order]
    bv = ax.bar(xm - w/2, vrams, width=w, color=[c for _, _, c in m_order], edgecolor="#0f172a", label="Peak VRAM (MiB)")
    bt = ax2.bar(xm + w/2, toks, width=w, color="#e2e8f0", edgecolor="#0f172a", hatch="//", label="Throughput (tok/s)")
    ax.axhline(761.0, color="#7c3aed", ls="--", lw=1.3, label="Locked Pred. R31-3 (761 MiB!)")
    for b, v in zip(bv, vrams):
        ax.text(b.get_x() + b.get_width()/2, v + 18, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for b, tk in zip(bt, toks):
        ax2.text(b.get_x() + b.get_width()/2, tk + 40, f"{tk:.0f}/s", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.8)
    ax.set_ylim(0, 1320)
    ax2.set_ylim(0, 2900)
    ax.set_ylabel("Allocated Peak VRAM (MiB)")
    ax2.set_ylabel("CUDAGraph Throughput (tok/s)")
    ax.set_title("(b) 93M B=1 VRAM & Speed (Zeno +0.38M, MM 761.25M)")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper right", fontsize=7.3)

    # Panel (c): 93M B=1 Seed-Matched (seed=11) enwik8 400-Step Online BPB
    ax = axes[2]
    e93 = b31["enwik8_b1_cudagraph_400step_learning"]
    bpbs = [e93[k]["last_100_bpb"] for k, _, _ in m_order]
    dyns = [m93[k]["dynamic_mj_per_tok"] for k, _, _ in m_order]
    bb = ax.bar(xm, bpbs, width=0.54, color=[c for _, _, c in m_order], edgecolor="#0f172a", alpha=0.92)
    for b, val, dmj in zip(bb, bpbs, dyns):
        ax.text(b.get_x() + b.get_width()/2, val + 0.0025, f"{val:.4f}\n({dmj:.1f} dyn mJ)",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.8)
    ax.set_ylim(3.40, 3.49)
    ax.set_ylabel("Seed-Matched (seed=11) enwik8 Last-100 BPB")
    ax.set_title("(c) 93M B=1 Seed-Controlled enwik8 Online Adaptation")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.text(
        0.97, 0.96,
        "Strict Paired Seed-11 Ranking:\n"
        "#1 R31-3 4AKE+(0,4)+MM: 3.4232 BPB\n"
        "   (761.25 MiB, 2,254.5 tok/s, +20.4% vs MWC)\n"
        "#2 R30-6a 4AKE Static: 3.4247 BPB\n"
        "   (R30-B unfixed CUDA RNG: 3.4055 BPB)\n"
        "#3 R28 Dense: 3.4529 BPB",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#f5f3ff", edgecolor="#7c3aed", alpha=0.95),
    )

    for dst in [ART / "fig23_r31_pindominant_1ubq_and_93m_michaelis.png"]:
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("RENDERED R31 FIGURES OK")


if __name__ == "__main__":
    main()
