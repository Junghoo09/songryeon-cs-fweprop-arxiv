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
    base24 = str(root / "results")
    base23 = str(root / "results")
    art = str(root / "assets")
    with open(f"{base24}/results_round24_camp3_ablation.json", "r", encoding="utf-8") as f:
        abl = json.load(f)["ablation_23_4m_640steps"]
    with open(f"{base24}/results_round24_enwik8_90mb.json", "r", encoding="utf-8") as f:
        r24 = json.load(f)
    with open(f"{base23}/results_round23_enwik8_90mb.json", "r", encoding="utf-8") as f:
        r23_all = json.load(f)["r23_b2_full_90mb_marathon"]["methods"]

    # Figure 1: 23.42M (8-Layer) Full 5MB Sealed-Val Factorial Ablation & VRAM Efficiency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)
    names = [
        "R23 Baseline\n(0-Hop + Q_l)",
        "R24-A Only\n(4-Tile WY)",
        "R24-B Only\n(1-Hop Stencil)",
        "R24 Full\n(0.65 / 1.00)",
        "R24 Full Best\n(0.50 / 1.25)",
        "Exact 8L BP\n(100% Autograd)",
    ]
    keys = [
        "r23_baseline_0hop",
        "r24a_multitile_wy_only",
        "r24b_1hop_stencil_only",
        "r24_full_camp3_b065_k100",
        "r24_full_camp3_b050_k125",
        "exact_8layer_backprop_ref",
    ]
    vals = [abl[k]["val_full_5mb_bpb"] for k in keys]
    vrams = [abl[k]["peak_vram_mb"] for k in keys]
    colors = ["#64748b", "#94a3b8", "#2563eb", "#1d4ed8", "#0f766e", "#dc2626"]

    bars = ax1.bar(np.arange(len(names)), vals, color=colors, width=0.62, edgecolor="#0f172a", linewidth=0.8)
    ax1.set_ylim(2.20, 2.63)
    ax1.set_ylabel("Full 5MB Sealed Validation BPB (lower is better)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. 23.42M (8-Layer) Sealed-Val Factorial Ablation (+0 Params)", fontsize=11.5, fontweight="bold")
    ax1.set_xticks(np.arange(len(names)))
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    bars2 = ax2.bar(np.arange(len(names)), vrams, color=colors, width=0.62, edgecolor="#0f172a", linewidth=0.8)
    ax2.set_ylabel("Peak Training VRAM at B=16, W=256 (MB)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Depth-O(1) 2-Layer Stencil Cache vs Global Backprop Tape", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(names)))
    ax2.set_xticklabels(names, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_ylim(0, 4500)
    for b, vr in zip(bars2, vrams):
        ax2.text(b.get_x() + b.get_width() / 2, vr + 75, f"{vr:.0f} MB", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(f"{art}/fig8_r24_cortical_stencil_ablation.png", dpi=200)
    plt.close(fig)

    # Figure 2: 90MB enwik8 Marathon Overtake Trajectory & Official 5MB Held-Out Test Split
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    c_r23 = r23_all["songryeon_r23_0pct"]["learning_curve_90mb"]
    c_wbp = r23_all["isovram_windowed_bp_w96"]["learning_curve_90mb"]
    c_tbp = r23_all["unconstrained_tbptt_w256"]["learning_curve_90mb"]
    c_r24 = r24["learning_curve_90mb"]

    ax1.plot([p["trained_bytes"] / 1e6 for p in c_r23], [p["val_bpb"] for p in c_r23], "o--", color="#64748b", lw=1.8, label="SongRyeon R23 (0% Autograd, 3.87 GB)")
    ax1.plot([p["trained_bytes"] / 1e6 for p in c_wbp], [p["val_bpb"] for p in c_wbp], "s-", color="#ea580c", lw=2.1, label="Iso-VRAM Windowed BP W=96 (100% AG, 4.28 GB)")
    ax1.plot([p["trained_bytes"] / 1e6 for p in c_r24], [p["val_bpb"] for p in c_r24], "D-", color="#0f766e", lw=2.6, markersize=6.5, label="SongRyeon R24 Camp 3 (0% AG, 4.29 GB) [NEW]")
    ax1.plot([p["trained_bytes"] / 1e6 for p in c_tbp], [p["val_bpb"] for p in c_tbp], "^:", color="#dc2626", lw=1.7, label="Unconstrained TBPTT W=256 (100% AG, 11.26 GB)")
    ax1.axvline(36.0, color="#0f766e", linestyle=":", alpha=0.7)
    ax1.annotate("36MB Overtake!\nR24 1.8352 < WinBP 1.8456", xy=(36.0, 1.835), xytext=(41.0, 2.04),
                 arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.3), fontsize=8.8, fontweight="bold", color="#0f766e")
    ax1.set_xlabel("Trained enwik8 Wikipedia Corpus (Million Bytes)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Validation BPB (lower is better)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. 90MB enwik8 Single-Pass Trajectory (23.42M, 8 Layers)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, loc="upper right")

    methods_lbl = [
        "SongRyeon R23\n(0% AG, 3.87GB)",
        "Iso-VRAM Win-BP\n(100% AG, 4.28GB)",
        "SongRyeon R24\n(0% AG, 4.29GB)",
        "Unconstr. TBPTT\n(100% AG, 11.26GB)",
    ]
    frozen_vals = [
        r23_all["songryeon_r23_0pct"]["frozen_5mb_test"]["overall_bpb"],
        r23_all["isovram_windowed_bp_w96"]["frozen_5mb_test"]["overall_bpb"],
        r24["frozen_5mb_test"]["overall_bpb"],
        r23_all["unconstrained_tbptt_w256"]["frozen_5mb_test"]["overall_bpb"],
    ]
    online_vals = [
        r23_all["songryeon_r23_0pct"]["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        r23_all["isovram_windowed_bp_w96"]["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        r24["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
        r23_all["unconstrained_tbptt_w256"]["prequential_online_5mb_test"]["prequential_online_overall_bpb"],
    ]
    x = np.arange(len(methods_lbl))
    w = 0.35
    b1 = ax2.bar(x - w / 2, frozen_vals, width=w, color=["#94a3b8", "#fb923c", "#14b8a6", "#f87171"], edgecolor="#0f172a", label="Frozen 5MB Test BPB")
    b2 = ax2.bar(x + w / 2, online_vals, width=w, color=["#475569", "#c2410c", "#0f766e", "#b91c1c"], edgecolor="#0f172a", label="Prequential Online 5MB Test BPB")
    ax2.set_ylim(1.25, 1.92)
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods_lbl, fontsize=8.6)
    ax2.set_ylabel("Official 5MB Held-Out Test BPB (lower is better)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Official 5MB Hutter Prize Test Split (4,976,640 Bytes)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.8, loc="upper right")
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    fig.tight_layout()
    fig.savefig(f"{art}/fig9_r24_enwik8_90mb_overtake.png", dpi=200)
    plt.close(fig)
    print("[FIGURES RENDERED OK]")

if __name__ == "__main__":
    main()
