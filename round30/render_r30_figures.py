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
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
})

HERE = Path(__file__).resolve().parent
ART = Path(__file__).resolve().parent.parent / "assets"


def render_fig2(v30: dict, b30: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.6, 4.9), constrained_layout=True)

    # Panel (a): Real PDB (1UBQ / 4AKE) 3D Fold Kirchhoff Spectral & Tertiary Contact Audit
    ax = axes[0]
    sa = v30["real_pdb_3d_fold_vs_flat1d_structural_audit_fp64"]
    scaffolds = [
        ("flat_1d_chain_d64_k16", "Flat 1D Sheet\n(R29-1B, d=64)", "#64748b"),
        ("real_1UBQ_d64_k16", "Real 1UBQ Fold\n(Ubiquitin, d=64)", "#0d9488"),
        ("real_4AKE_native214_k54", "Real 4AKE Fold\n(AdK Enzyme, 214)", "#0284c7"),
        ("real_4AKE_d256_k73", "Real 4AKE Fold\n(4L d=256 Map)", "#7c3aed"),
    ]
    xs = np.arange(len(scaffolds))
    nonloc_pct = [100.0 * sa[k]["nonlocal_offdiag_green_energy_frac_sep_ge_4"] for k, _, _ in scaffolds]
    contacts = [sa[k]["long_range_tertiary_contacts_sep_ge_4"] for k, _, _ in scaffolds]
    bars = ax.bar(xs, nonloc_pct, width=0.56, color=[c for _, _, c in scaffolds], edgecolor="#0f172a", alpha=0.92)
    for b, nl, ct in zip(bars, nonloc_pct, contacts):
        ax.text(b.get_x() + b.get_width()/2, nl + 1.4, f"{nl:.1f}%\n({ct} contacts)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in scaffolds], fontsize=7.9)
    ax.set_ylim(0, 66)
    ax.set_ylabel("Non-Local Green's Energy (|i-j| >= 4, %)")
    ax.set_title("(a) Real PDB 3D Fold vs Flat 1D Sheet Topology")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.text(
        0.03, 0.96,
        "FP64 0% Autograd Exactness:\n"
        "Thm R30-1A (Morse-Pauli): 1.33e-14\n"
        "Thm R30-1B (PDB+MWC): 5.33e-15\n"
        "1UBQ C-alpha bond = 3.81 A (195x gap)\n"
        "4AKE d=256 spectral gap = 990x vs 1D!",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor="#0d9488", alpha=0.95),
    )

    # Panel (b): 93M B=1 CUDAGraph VRAM & Speed across Physics / Chemistry / Structural Biology
    ax = axes[1]
    ax2 = ax.twinx()
    m93 = b30["modes_93m_b1_w64"]
    m_order = [
        ("1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph", "R28 Dense\n(25.2M QKV)", "#334155"),
        ("2_R29_1B_Flat1D_GreenRidge_k128_Static_CUDAGraph", "R29-1B 1D\nPhysics", "#0284c7"),
        ("3_R30_1A_Chem_MorsePauli_Homeo_M2_CUDAGraph", "R30-1A Chem\nMorse-Pauli", "#d97706"),
        ("4a_R30_6a_RealPDB_4AKE_Fold_HBond014_k128_Static_CUDAGraph", "R30-6a PDB\n4AKE Fold", "#0d9488"),
        ("4b_R30_1B_ChemBio_4AKE_Fold_HBond014_Allosteric_MWC_k128_ra4_CUDAGraph", "R30-1B 4AKE\n+Allostery", "#7c3aed"),
    ]
    xm = np.arange(len(m_order))
    w = 0.36
    vrams = [m93[k]["peak_vram_mib"] for k, _, _ in m_order]
    toks = [m93[k]["tok_per_sec"] for k, _, _ in m_order]
    b1 = ax.bar(xm - w/2, vrams, width=w, color=[c for _, _, c in m_order], edgecolor="#0f172a", label="Peak VRAM (MiB)")
    b2 = ax2.bar(xm + w/2, toks, width=w, color="#e2e8f0", edgecolor="#0f172a", hatch="//", label="Throughput (tok/s)")
    ax.axhline(790.0, color="#7c3aed", ls="--", lw=1.3, label="Locked Pred. R30-1B (790 MiB)")
    for b, v in zip(b1, vrams):
        ax.text(b.get_x() + b.get_width()/2, v + 22, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for b, tk in zip(b2, toks):
        ax2.text(b.get_x() + b.get_width()/2, tk + 45, f"{tk:.0f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.7)
    ax.set_ylim(0, 1560)
    ax2.set_ylim(0, 2950)
    ax.set_ylabel("Allocated Peak VRAM (MiB)")
    ax2.set_ylabel("CUDAGraph Throughput (tok/s)")
    ax.set_title("(b) 93M B=1 Online Training VRAM & Throughput")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper left", fontsize=7.4)

    # Panel (c): 93M B=1 Real-Time enwik8 400-Step Online Adaptation BPB
    ax = axes[2]
    e93 = b30["enwik8_b1_cudagraph_400step_learning"]
    bpbs = [e93[k]["last_100_bpb"] for k, _, _ in m_order]
    mj = [m93[k]["gross_mj_per_tok"] for k, _, _ in m_order]
    bb = ax.bar(xm, bpbs, width=0.55, color=[c for _, _, c in m_order], edgecolor="#0f172a", alpha=0.92)
    for b, val, e_mj in zip(bb, bpbs, mj):
        ax.text(b.get_x() + b.get_width()/2, val + 0.004, f"{val:.4f}\n({e_mj:.1f} mJ)",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=7.7)
    ax.set_ylim(3.36, 3.49)
    ax.set_ylabel("93M B=1 enwik8 Last-100 BPB (Lower = Better)")
    ax.set_title("(c) 93M B=1 enwik8: Real 4AKE Fold & Morse-Pauli Win!")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.text(
        0.97, 0.96,
        "All-Time Best 93M B=1 Online BPB:\n"
        "Real 4AKE Fold (3.4055 BPB @ 757 MiB,\n"
        "2,382 tok/s, 62.9 mJ/tok) & Morse-Pauli\n"
        "(3.4083 BPB) beat BOTH Flat 1D Physics\n"
        "(3.4351) and 93M Full Dense (3.4492)!",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor="#0d9488", alpha=0.95),
    )

    for dst in [HERE / "r30_fig2_93m_4ake_allosteric_cudagraph.png", ART / "r30_fig2_93m_4ake_allosteric_cudagraph.png"]:
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("RENDERED R30 FIG 2 OK")


def render_fig1(a30: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1), constrained_layout=True)

    short_labels = {
        "1_Full_Dense": ("Full Dense\n(1.0x)", "#334155"),
        "2_Flat_LoRA": ("Flat LoRA\n(8.0x)", "#6366f1"),
        "3_Physics_R29_1A_ScreenedGravity": ("Phys R29-1A\nGravity", "#ea580c"),
        "4_Physics_R29_1B_Flat1D_GreenRidge": ("Phys R29-1B\n1D Green", "#0284c7"),
        "5_Chem_R30_1A_MorsePauli_Homeo": ("Chem R30-1A\nMorse-Pauli", "#d97706"),
        "6a_BioTopo_Only_RealPDB_1UBQ_FoldRidge_Static": ("Bio 6a: 1UBQ\nFold Static", "#14b8a6"),
        "6b_Allosteric_Only_FlatLoRA_MWC": ("Bio 6b: LoRA\n+Allostery", "#a855f7"),
        "6c_ChemBio_R30_1B_RealPDB_Fold_HBond_Allosteric_MWC": ("ChemBio 6c:\nFold+MWC", "#0f766e"),
        "6d_ShuffledPDB_Contact_Control": ("Control 6d:\nShuffled PDB", "#94a3b8"),
    }

    arms = list(short_labels.keys())
    xs = np.arange(len(arms))

    # Panel (a): Delta = 1024 (1UBQ 64-residue core, 8x compression)
    ax = axes[0]
    d1 = a30["experiment_a1_regime2_rankstress_1UBQ"]["by_delta"]["Delta_1024"]
    m1 = [d1[k]["acc_mean_pct"] for k in arms]
    s1 = [d1[k]["acc_std_pct"] for k in arms]
    c1 = [short_labels[k][1] for k in arms]
    bars = ax.bar(xs, m1, yerr=s1, capsize=3, color=c1, edgecolor="#0f172a", width=0.68, alpha=0.92)
    ax.axhline(12.5, color="#dc2626", ls=":", lw=1.1, label="Chance (12.5%)")
    ax.scatter([4, 7], [48.0, 83.0], marker="*", s=130, color="#facc15", edgecolor="#713f12", zorder=6,
               label="Locked Preds (Chem 48%, ChemBio 83%)")
    for b, m in zip(bars, m1):
        ax.text(b.get_x() + b.get_width()/2, min(104, m + 3.0), f"{m:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([short_labels[k][0] for k in arms], fontsize=6.9, rotation=22, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("8-Entity Overwrite Acc (%, 3 Seeds)")
    ax.set_title("(a) R30-A1 (Delta=1024, 1UBQ Core, 8x Compression)")
    ax.grid(True, axis="y", alpha=0.28, ls="--")
    ax.legend(loc="upper right", fontsize=7.3)

    # Panel (b): Delta = 2048 (1UBQ 64-residue core, 8x compression)
    ax = axes[1]
    d2 = a30["experiment_a1_regime2_rankstress_1UBQ"]["by_delta"]["Delta_2048"]
    m2 = [d2[k]["acc_mean_pct"] for k in arms]
    s2 = [d2[k]["acc_std_pct"] for k in arms]
    bars2 = ax.bar(xs, m2, yerr=s2, capsize=3, color=c1, edgecolor="#0f172a", width=0.68, alpha=0.92)
    ax.axhline(12.5, color="#dc2626", ls=":", lw=1.1)
    for b, m in zip(bars2, m2):
        ax.text(b.get_x() + b.get_width()/2, min(104, m + 3.0), f"{m:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([short_labels[k][0] for k in arms], fontsize=6.9, rotation=22, ha="right")
    ax.set_ylim(0, 114)
    ax.set_ylabel("8-Entity Overwrite Acc (%, 3 Seeds)")
    ax.set_title("(b) R30-A1 (Delta=2048, 1UBQ Core, 8x Compression)")
    ax.grid(True, axis="y", alpha=0.28, ls="--")

    # Panel (c): 4-Layer Real enwik8 Continual Stream (4AKE Allosteric Scaffold, 3 Seeds)
    ax = axes[2]
    enw = a30["experiment_a2_4layer_enwik8_online_stream_4AKE"]["results_by_arm"]
    me = [enw[k]["last_200_bpb_mean"] for k in arms]
    se = [enw[k]["last_200_bpb_std"] for k in arms]
    barse = ax.bar(xs, me, yerr=se, capsize=3, color=c1, edgecolor="#0f172a", width=0.68, alpha=0.92)
    ymin = max(2.0, min(me) - 0.14)
    ymax = max(me) + 0.14
    for b, m in zip(barse, me):
        ax.text(b.get_x() + b.get_width()/2, m + 0.035, f"{m:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([short_labels[k][0] for k in arms], fontsize=6.9, rotation=22, ha="right")
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("4-Layer enwik8 Last-200 BPB (Lower = Better)")
    ax.set_title("(c) R30-A2: 4L Real enwik8 (4AKE Fold Scaffold, 3 Seeds)")
    ax.grid(True, axis="y", alpha=0.28, ls="--")

    for dst in [HERE / "r30_fig1_physics_vs_chem_vs_bio_arena.png", ART / "r30_fig1_physics_vs_chem_vs_bio_arena.png"]:
        fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("RENDERED R30 FIG 1 OK")


def main():
    v30 = json.loads((HERE / "verify_r30_chembio_allosteric_rtrl_fp64.json").read_text(encoding="utf-8"))
    b30 = json.loads((HERE / "r30b_93m_b1_allosteric_fold_cudagraph.json").read_text(encoding="utf-8"))
    render_fig2(v30, b30)
    a30_path = HERE / "r30a_physics_vs_chemistry_vs_biology_arena.json"
    if a30_path.exists():
        render_fig1(json.loads(a30_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
