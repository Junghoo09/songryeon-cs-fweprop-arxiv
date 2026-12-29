import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    import os
    b27 = Path(__file__).resolve().parent
    art_env = os.environ.get("SONGRYEON_ARTIFACT_DIR", "")
    art = Path(art_env) if art_env else None

    d_fp = json.loads((b27 / "verify_r27_event_clocked_rtrl_fp64.json").read_text(encoding="utf-8"))
    d_a = json.loads((b27 / "r27a_extreme_horizon_credit_arena.json").read_text(encoding="utf-8"))
    d_b = json.loads((b27 / "r27b_93m_b1_kernel_fusion.json").read_text(encoding="utf-8"))

    # =========================================================================
    # FIGURE 1: Extreme-Horizon Credit Assignment (Delta = 1,024 .. 65,536)
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=210)

    # Panel A: FP64 True t=0 Causal Impulse Survival Across 16,384 Steps
    surv = d_fp["gradient_survival_16384_steps_fp64"]
    steps_s = [64, 256, 1024, 4096, 16384]
    for key, lbl, st, col, lw in (
        ("R26_PassiveDecay_bb_neg2", "R26 Passive (bb=-2.0, noise overwrite)", "v:", "#dc2626", 1.9),
        ("R26_PassiveDecay_Chrono_bb_neg8", "R26 Passive + Chrono (bb=-8.0)", "s--", "#ea580c", 2.1),
        ("R27_EventClocked_Chrono_bb_neg8", "R27 Event-Clocked (Thm R27-1, +0 params)", "o-", "#0f766e", 2.7),
    ):
        s0 = max(surv[key]["step_64"]["Z_t0_causal_signal_norm"], 1e-30)
        ys = [100.0 * surv[key][f"step_{st_i}"]["Z_t0_causal_signal_norm"] / s0 for st_i in steps_s]
        ax1.plot(steps_s, ys, st, color=col, lw=lw, markersize=6.2, label=lbl)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(steps_s)
    ax1.set_xticklabels([str(s) for s in steps_s], fontsize=8.3)
    ax1.set_ylim(-3, 106)
    ax1.set_xlabel("Elapsed Continuous Steps After t=0 Event (log2)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("t=0 Causal RTRL Impulse Survival (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. FP64 Causal RTRL Impulse Survival (16,384 Steps)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.6, loc="center left")

    alg_styles = [
        ("Frozen_Write_EventClocked_TTT", "Frozen-Write TTT (Retrieval Only)", "x:", "#94a3b8", 1.5),
        ("Stateful_TBPTT64_EventClocked", "Stateful TBPTT-64 (Event-Clocked)", "v--", "#ea580c", 1.9),
        ("Online_LRU_LongHorizon", "Online LRU (Zucchet'23, r_max=0.99999)", "s--", "#2563eb", 1.9),
        ("Selective_1D_SSM_OnlineRTRL", "Selective 1D SSM RTRL (Thm R27-2)", "D-", "#4f46e5", 2.2),
        ("SongRyeon_R26_Passive_Decay", "SongRyeon R26 (Passive Decay)", "^--", "#d97706", 2.0),
        ("SongRyeon_R27_EventClocked_Sk4", "SongRyeon R27-Sk4 (Event-Clocked m=4)", "p-", "#0891b2", 2.1),
        ("SongRyeon_R27_EventClocked_Ex", "SongRyeon R27-Exact (Event-Clocked)", "o-", "#0f766e", 2.7),
        ("Checkpointing_BPTT_EventClock", "Checkpointing BPTT (O(Delta) Replay)", "*:", "#7c3aed", 2.1),
    ]

    # Panel B: Regime I (Bottlenecked On-Event Nuisance Integration, Delta = 1,024 .. 65,536)
    reg1 = d_a["regimes"]["regime1_bottleneck_integration"]
    ds = [1024, 4096, 16384, 65536]
    for key, lbl, st, col, lw in alg_styles:
        ys = np.array([reg1[f"Delta_{d}"][key]["mean_acc_pct"] for d in ds])
        es = np.array([reg1[f"Delta_{d}"][key]["std_acc_pct"] for d in ds])
        ax2.errorbar(ds, ys, yerr=[np.minimum(es, ys), np.minimum(es, 100.0 - ys)], fmt=st, color=col, lw=lw, markersize=5.8, capsize=2.5, label=lbl)
    ax2.axhline(12.5, color="#64748b", linestyle=":", lw=1.2)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ds)
    ax2.set_xticklabels(["1,024", "4,096", "16,384", "65,536"], fontsize=8.3)
    ax2.set_ylim(5, 105)
    ax2.set_xlabel("Feedback Delay Delta (Steps, W=64 Stream)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Test Accuracy (%, Mean +- SD)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Regime I: Bottlenecked Nuisance Credit (1K..65K)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=6.7, loc="upper right")

    # Panel C: Regime II (6-Entity Unknown-Subspace Associative Overwrite, Delta = 1,024 .. 65,536)
    reg2 = d_a["regimes"]["regime2_associative_overwrite"]
    for key, lbl, st, col, lw in alg_styles:
        ys = np.array([reg2[f"Delta_{d}"][key]["mean_acc_pct"] for d in ds])
        es = np.array([reg2[f"Delta_{d}"][key]["std_acc_pct"] for d in ds])
        ax3.errorbar(ds, ys, yerr=[np.minimum(es, ys), np.minimum(es, 100.0 - ys)], fmt=st, color=col, lw=lw, markersize=5.8, capsize=2.5, label=lbl)
    ax3.axhline(12.5, color="#64748b", linestyle=":", lw=1.2)
    ax3.set_xscale("log", base=2)
    ax3.set_xticks(ds)
    ax3.set_xticklabels(["1,024", "4,096", "16,384", "65,536"], fontsize=8.3)
    ax3.set_ylim(5, 105)
    ax3.set_xlabel("Feedback Delay Delta (Steps, Multi-Entity Overwrite)", fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("Latest-Value Accuracy (%, Mean +- SD)", fontsize=9.8, fontweight="bold")
    ax3.set_title("C. Regime II: 6-Entity Overwrite Credit (1K..65K)", fontsize=10.2, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(b27 / "r27_fig1_extreme_horizon_1k_to_65k.png", dpi=210)
    if art is not None and art.exists():
        fig.savefig(art / "r27_fig1_extreme_horizon_1k_to_65k.png", dpi=210)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 93.0M (B=1) Kernel Fusion, CUDA-Graph Speed/Energy & Unconfounded TBPTT
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=210)
    m93 = d_b["modes_93m_b1_w64"]
    bar_items = [
        ("0b_Infer_BF16_FastWeight_CUDAGraph", "Infer BF16\n(CUDAGraph)", "#334155"),
        ("1_R26_UltraSlim_Eager_Baseline", "R26 UltraSlim\n(Camp 5 Eager)", "#94a3b8"),
        ("3_R27_Fused1Pass_Mk_CUDAGraph", "R27 Fused Mk\n(CUDAGraph)", "#0d9488"),
        ("4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph", "R27 EventGate\n(Sk4+Mk Graph)", "#0284c7"),
        ("7_Unconfounded_TBPTT64_BF16SRLion_CUDAGraph", "TBPTT-64\n(BF16-Lion Graph)", "#ea580c"),
    ]
    xb = np.arange(len(bar_items))
    tps = [m93[k]["tok_per_sec"] for k, _, _ in bar_items]
    mjs = [m93[k]["gross_mj_per_tok"] for k, _, _ in bar_items]
    cols = [c for _, _, c in bar_items]

    b1 = ax1.bar(xb, tps, width=0.58, color=cols, edgecolor="#0f172a")
    ax1.set_yscale("log")
    for b, v in zip(b1, tps):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:,.0f}\ntok/s", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([l for _, l, _ in bar_items], fontsize=7.8)
    ax1.set_ylim(100, 50000)
    ax1.set_ylabel("Throughput at 93.0M, B=1 (tok/s, log)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. 93.0M (B=1) Throughput: 13.8x Speedup", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    b2 = ax2.bar(xb, mjs, width=0.58, color=cols, edgecolor="#0f172a")
    for b, v, (k, _, _) in zip(b2, mjs, bar_items):
        vr = m93[k]["peak_vram_mib"]
        ax2.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f} mJ/t\n({vr:.0f} MiB)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([l for _, l, _ in bar_items], fontsize=7.8)
    ax2.set_ylim(0, max(mjs) * 1.24)
    ax2.set_ylabel("NVML Hardware GPU Energy (mJ / token)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. 93.0M (B=1) NVML Energy & True VRAM", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Unconfounded BF16-SR + 1-State Lion Horizon Scaling (L = 64 .. 65,536)
    ck = d_b["unconfounded_bf16sr_lion_checkpointing_bptt_horizon_scaling"]
    hs = [64, 1024, 8192, 65536]
    r27_v = [m93["3_R27_Fused1Pass_Mk_CUDAGraph"]["peak_vram_mib"]] * len(hs)
    r27_ev = [m93["4_R27_93M_EventClocked_GateSk4_Mk_CUDAGraph"]["peak_vram_mib"]] * len(hs)
    ck_v = [ck[f"L_{h}"]["peak_vram_mib"] for h in hs]

    ax3.plot(hs, r27_v, "o-", color="#0d9488", lw=2.6, markersize=6.5, label="R27 Fused Mk (0.36 ms/t, O(1), 0 Replay)")
    ax3.plot(hs, r27_ev, "D-", color="#0284c7", lw=2.3, markersize=6.0, label="R27 EventGate Sk4 (0.40 ms/t, O(1), 0 Replay)")
    ax3.plot(hs, ck_v, "s-", color="#7c3aed", lw=2.3, markersize=6.2, label="Unconfounded Checkpointing BPTT (3.59 ms/t, BF16-Lion)")
    ax3.axhline(4096.0, color="#ea580c", linestyle=":", lw=1.5, label="4 GiB Edge Budget")
    ax3.set_xscale("log", base=2)
    ax3.set_xticks(hs)
    ax3.set_xticklabels(["64", "1,024", "8,192", "65,536"], fontsize=8.5)
    ax3.set_ylim(0, 5400)
    ax3.set_xlabel("Credit Horizon L (Tokens, Identical BF16-SR+Lion)", fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("Peak Allocated VRAM at 93.0M, B=1 (MiB)", fontsize=9.8, fontweight="bold")
    ax3.set_title("C. Optimizer-Matched O(1) vs Checkpointing BPTT", fontsize=10.2, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.3, loc="upper left")

    fig.tight_layout()
    fig.savefig(b27 / "r27_fig2_93m_b1_cudagraph_and_unconfounded_tbptt.png", dpi=210)
    if art is not None and art.exists():
        fig.savefig(art / "r27_fig2_93m_b1_cudagraph_and_unconfounded_tbptt.png", dpi=210)
    plt.close(fig)
    print("[R27 CAMP 6 FIGURES RENDERED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
