import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

def main():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    b23 = b24 = b25 = str(root / "results")
    art = str(root / "assets")

    r23_all = json.load(open(f"{b23}/results_round23_enwik8_90mb.json", encoding="utf-8"))["r23_b2_full_90mb_marathon"]["methods"]
    r24 = json.load(open(f"{b24}/results_round24_enwik8_90mb.json", encoding="utf-8"))
    r25 = json.load(open(f"{b25}/results_round25_enwik8_90mb_93m.json", encoding="utf-8"))
    ctrl_b = json.load(open(f"{b25}/results_round24_control_b_stateful_tbptt96.json", encoding="utf-8"))

    # Figure 1: Complete 6-Arm 90MB Trajectory & Official 5MB Test Split (with Control B + R25!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), dpi=200)
    curves = [
        ("R23 (23.4M, 0-Hop, carry=T, 3.87k MiB)", r23_all["songryeon_r23_0pct"]["learning_curve_90mb"], "o--", "#64748b", 1.6),
        ("Ctrl-A: BP-96 (23.4M, 8-Hop, carry=F, 4.28k)", r23_all["isovram_windowed_bp_w96"]["learning_curve_90mb"], "s--", "#ea580c", 1.8),
        ("R24 (23.4M, 1-Hop, carry=T, 4.29k)", r24["learning_curve_90mb"], "D-", "#14b8a6", 2.2),
        ("R25 (93.0M, 1-Hop, carry=T, 8.44k) [NEW]", r25["learning_curve_90mb"], "P-", "#0f766e", 2.7),
        ("Ctrl-B: TBPTT-96 (23.4M, 8-Hop, carry=T, 4.17k) [NEW]", ctrl_b["learning_curve_90mb"], "v-", "#7c3aed", 2.2),
        ("Ctrl-D: TBPTT-256 (23.4M, 8-Hop, carry=T, 11.26k)", r23_all["unconstrained_tbptt_w256"]["learning_curve_90mb"], "^:", "#dc2626", 1.8),
    ]
    for lbl, c, st, col, lw in curves:
        ax1.plot([p["trained_bytes"] / 1e6 for p in c], [p["val_bpb"] for p in c], st, color=col, lw=lw, markersize=5.5, label=lbl)
    ax1.set_xlabel("Trained enwik8 Wikipedia Corpus (Million Bytes)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Validation BPB (lower is better)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Complete 6-Arm 90MB enwik8 Trajectory (R23..R25 & Controls A, B, D)", fontsize=11.0, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.6, loc="upper right")

    lbls = [
        "R23 0-Hop\n(23.4M, c=T)\n3.87k MiB",
        "Ctrl-A BP96\n(23.4M, c=F)\n4.28k MiB",
        "R24 1-Hop\n(23.4M, c=T)\n4.29k MiB",
        "R25 1-Hop\n(93.0M, c=T)\n8.44k MiB",
        "Ctrl-B TBPTT96\n(23.4M, c=T)\n4.17k MiB",
        "Ctrl-D TBPTT256\n(23.4M, c=T)\n11.26k MiB",
    ]
    f_vals = [
        r23_all["songryeon_r23_0pct"]["frozen_5mb_test"]["overall_bpb"],
        r23_all["isovram_windowed_bp_w96"]["frozen_5mb_test"]["overall_bpb"],
        r24["frozen_5mb_test"]["overall_bpb"],
        r25["frozen_5mb_test"]["overall_bpb"],
        ctrl_b["frozen_5mb_test"]["overall_bpb"],
        r23_all["unconstrained_tbptt_w256"]["frozen_5mb_test"]["overall_bpb"],
    ]
    o_vals = [
        r23_all["songryeon_r23_0pct"]["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        r23_all["isovram_windowed_bp_w96"]["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        r24["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        r25["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        ctrl_b["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        r23_all["unconstrained_tbptt_w256"]["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
    ]
    x = np.arange(len(lbls))
    w = 0.36
    b1 = ax2.bar(x - w / 2, f_vals, width=w, color=["#94a3b8", "#fb923c", "#2dd4bf", "#14b8a6", "#a78bfa", "#f87171"], edgecolor="#0f172a", label="Frozen 5MB Test BPB")
    b2 = ax2.bar(x + w / 2, o_vals, width=w, color=["#475569", "#c2410c", "#0d9488", "#115e59", "#6d28d9", "#b91c1c"], edgecolor="#0f172a", label="Prequential Online 5MB Test BPB")
    ax2.set_ylim(1.25, 1.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls, fontsize=7.7)
    ax2.set_ylabel("Official 5MB Held-Out Test BPB (lower is better)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Official 5MB Test Split: Full Causal Matrix (4,976,640 Bytes)", fontsize=11.0, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="upper right")
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.007, f"{v:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    fig.tight_layout()
    fig.savefig(f"{art}/fig10_r25_6arm_causal_matrix.png", dpi=200)
    plt.close(fig)

    # Figure 2: Pure Depth-Credit Closure (carry=True held constant!) & 93M VRAM Scaling Advantage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)
    d_lbls = [
        "0-Hop Depth\n(R23 23.4M)\ncarry=True",
        "1-Hop Stencil\n(R24 23.4M)\ncarry=True",
        "1-Hop + 4x Width\n(R25 93.0M)\ncarry=True",
        "8-Hop Global BP\n(Ctrl-B 23.4M)\ncarry=True",
    ]
    d_onl = [1.7311, 1.5352, 1.4507, 1.3642]
    pct_closed = [0.0, 100 * (1.7311 - 1.5352) / (1.7311 - 1.3642), 100 * (1.7311 - 1.4507) / (1.7311 - 1.3642), 100.0]
    cols = ["#64748b", "#14b8a6", "#0f766e", "#7c3aed"]
    bars = ax1.bar(np.arange(4), d_onl, color=cols, width=0.56, edgecolor="#0f172a")
    ax1.set_ylim(1.28, 1.82)
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(d_lbls, fontsize=8.8)
    ax1.set_ylabel("Prequential Online 5MB Test BPB", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Unconfounded Depth-Credit Closure (All carry_state=True!)", fontsize=11.0, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v, pc in zip(bars, d_onl, pct_closed):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}\n({pc:.1f}% closed)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    v_lbls = [
        "23.4M R25\n(Dual-O(1))",
        "23.4M TBPTT-256\n(8-Hop Tape)",
        "93.0M R25\n(Dual-O(1))",
        "93.0M TBPTT-256\n(8-Hop Tape)",
        "106.7M R25\n(Dual-O(1))",
        "106.7M TBPTT-256\n(8-Hop Tape)",
    ]
    v_mib = [3581.23, 11258.08, 8441.31, 19577.90, 8551.65, 25444.37]
    v_cols = ["#14b8a6", "#ef4444", "#0f766e", "#dc2626", "#115e59", "#991b1b"]
    b_v = ax2.bar(np.arange(6), v_mib, color=v_cols, width=0.58, edgecolor="#0f172a")
    ax2.axhline(16384.0, color="#dc2626", linestyle="--", lw=1.6, label="RTX 5080 Physical 16 GiB VRAM Limit")
    ax2.set_ylim(0, 28200)
    ax2.set_xticks(np.arange(6))
    ax2.set_xticklabels(v_lbls, fontsize=8.1)
    ax2.set_ylabel("Peak Training VRAM at B=48, W=256 (MiB)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. High-Scale Streaming VRAM (B=48, W=256): Dual-O(1) vs TBPTT", fontsize=10.4, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.5, loc="upper left")
    for b, vm in zip(b_v, v_mib):
        ax2.text(b.get_x() + b.get_width() / 2, vm + 380, f"{vm:.0f}\nMiB", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(f"{art}/fig11_r25_depth_closure_and_vram.png", dpi=200)
    plt.close(fig)
    print("[R25 + CONTROL-B FIGURES RENDERED OK]")

if __name__ == "__main__":
    main()
