import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    root = Path(__file__).resolve().parent.parent
    b26 = root / "results"
    art = root / "assets"

    d_a = json.loads((b26 / "results_round26_b1_organism_cost_gap.json").read_text(encoding="utf-8"))
    d_b = json.loads((b26 / "results_round26_delayed_credit_arena.json").read_text(encoding="utf-8"))
    d_c = json.loads((b26 / "results_round26_orchestra_and_3c_ledger.json").read_text(encoding="utf-8"))

    # =========================================================================
    # FIGURE 1: B = 1 Single Living Organism Cost Gap, Horizon Scaling, & Scale Ladder
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=210)

    t1_93 = d_a["table1_b1_w64_cost_decomposition"]["92.98M_8L_d1024"]
    modes = [
        ("Infer_BF16_FastWeight", "Infer BF16\n(Frozen FW)"),
        ("Infer_FP32_FastWeight", "Infer FP32\n(Frozen FW)"),
        ("SongRyeon_R26_UltraSlim_BF16SR", "R26 UltraSlim\n(BF16-SR+Lion)"),
        ("SongRyeon_R26_Slim_FP32Master", "R26 Slim\n(FP32+Lion)"),
        ("SongRyeon_R25_AdamW_B1", "R25 Online\n(FP32+AdamW)"),
        ("Stateful_TBPTT64_MixedPrecision_B1", "TBPTT-64 MP\n(Blind >64)"),
    ]
    x = np.arange(len(modes))
    weights_v, fw_v, rtrl_v, opt_v, grad_v, cache_v = [], [], [], [], [], []
    energies = []
    totals = []
    for k, _ in modes:
        m = t1_93[k]
        c = m["components_mib"]
        weights_v.append(c.get("weights_mib", 0.0))
        fw_v.append(c.get("fast_weight_S_mib", 0.0))
        rtrl_v.append(c.get("rtrl_traces_Zv_Eb_Mk_mib", c.get("rtrl_traces_Zv_Eb_mib", c.get("rtrl_traces_mib", 0.0))))
        opt_v.append(c.get("optimizer_1state_bf16_lion_mib", c.get("optimizer_2state_fp32_adamw_mib", c.get("optimizer_mib", 0.0))))
        grad_v.append(c.get("persistent_8layer_grads_mib", c.get("persistent_grads_mib", 0.0)))
        rem = max(0.0, m["peak_vram_mib"] - (weights_v[-1] + fw_v[-1] + rtrl_v[-1] + opt_v[-1] + grad_v[-1]))
        cache_v.append(rem)
        totals.append(m["peak_vram_mib"])
        energies.append(m["gross_mj_per_tok"])

    stacks = [
        (weights_v, "Master Weights", "#334155"),
        (fw_v, "Fast-Weight S", "#0ea5e9"),
        (rtrl_v, "Forward RTRL (Zv+Eb+Mk)", "#14b8a6"),
        (opt_v, "Optimizer State", "#f59e0b"),
        (grad_v, "Persistent Grad Dict", "#ef4444"),
        (cache_v, "Active Cache / Tape", "#a855f7"),
    ]
    bottom = np.zeros(len(modes))
    for vals, lbl, col in stacks:
        arr = np.array(vals)
        ax1.bar(x, arr, bottom=bottom, width=0.58, color=col, edgecolor="#0f172a", linewidth=0.6, label=lbl)
        bottom += arr
    for xi, tot, en in zip(x, totals, energies):
        ax1.text(xi, tot + 35, f"{tot:.0f} MiB\n({en:.0f} mJ/t)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in modes], fontsize=7.8)
    ax1.set_ylim(0, max(totals) * 1.22)
    ax1.set_ylabel("Peak Allocated VRAM at B=1 (MiB)", fontsize=10.0, fontweight="bold")
    ax1.set_title("A. 93.0M (B=1) Inference vs Online Training Ledger", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.3, loc="upper left")

    # Panel B: 93M B=1 Horizon Scaling (L = 64 .. 65,536)
    t3 = d_a["table3_93m_b1_horizon_scaling"]
    hs = [64, 256, 1024, 4096, 16384, 65536]
    r26_h = [t3[f"L_{h}"]["SongRyeon_R26_UltraSlim_NoReplay"]["peak_vram_mib"] for h in hs]
    ck_h = [t3[f"L_{h}"]["Checkpointing_BPTT_BF16_WithReplay"].get("peak_vram_mib", np.nan) for h in hs]
    fb_h = []
    for h in hs:
        d_fb = t3[f"L_{h}"]["MixedPrecision_Full_BPTT_WithReplay"]
        fb_h.append(d_fb["peak_vram_mib"] if ("peak_vram_mib" in d_fb and not d_fb.get("oom", False)) else np.nan)

    ax2.plot(hs, r26_h, "o-", color="#0d9488", lw=2.6, markersize=6.5, label="SongRyeon R26 UltraSlim (No Replay, O(1))")
    ax2.plot(hs, ck_h, "s-", color="#7c3aed", lw=2.2, markersize=6.0, label="Chunk-64 Checkpointing BPTT (With Replay)")
    ax2.plot(hs, fb_h, "^--", color="#dc2626", lw=2.0, markersize=6.0, label="Mixed-Precision Full BPTT (OOM >=4,096)")
    ax2.axhline(4096.0, color="#ea580c", linestyle=":", lw=1.5, label="4 GiB Edge Device Ceiling")
    ax2.axhline(16303.0, color="#991b1b", linestyle="--", lw=1.4, label="16 GiB RTX 5080 Ceiling")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(hs)
    ax2.set_xticklabels([str(h) for h in hs], fontsize=8.3)
    ax2.set_ylim(0, 17800)
    ax2.set_xlabel("Credit Assignment Horizon L (Tokens, log2)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Peak Training VRAM at 93.0M, B=1 (MiB)", fontsize=10.0, fontweight="bold")
    ax2.set_title("B. 93.0M (B=1) Credit-Horizon Memory Scaling", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.5, loc="upper left")

    # Panel C: Max Model Scale Ladder at B=1, L=8,192
    t4 = d_a["table4_max_model_scale_4gib_and_16gib"]
    p_m, v_inf, v_u16, v_s32, v_ck = [], [], [], [], []
    for _, row in t4.items():
        if "num_parameters" not in row:
            continue
        pm = row["num_parameters"] / 1e6
        p_m.append(pm)
        v_inf.append(row.get("Infer_BF16_mib") or np.nan)
        v_u16.append(row.get("SongRyeon_R26_UltraSlim_Online_mib") or np.nan)
        v_s32.append(row.get("SongRyeon_R26_Slim_FP32_Online_mib") or np.nan)
        v_ck.append(row.get("Checkpointing_BPTT_L8192_mib") or np.nan)

    ax3.plot(p_m, v_inf, "o--", color="#334155", lw=1.9, label="Infer BF16 Only")
    ax3.plot(p_m, v_u16, "D-", color="#0d9488", lw=2.6, label="R26 UltraSlim Online (L=8k..inf)")
    ax3.plot(p_m, v_s32, "P-", color="#0284c7", lw=2.1, label="R26 Slim FP32 Online (L=8k..inf)")
    ax3.plot(p_m, v_ck, "s-", color="#7c3aed", lw=2.1, label="Checkpointing BPTT (L=8,192)")
    ax3.axhline(4096.0, color="#ea580c", linestyle=":", lw=1.5, label="4 GiB Edge Budget")
    ax3.axhline(16000.0, color="#991b1b", linestyle="--", lw=1.4, label="16 GiB Workstation Budget")
    ax3.set_xlabel("Model Size (Million Parameters)", fontsize=10.0, fontweight="bold")
    ax3.set_ylabel("Steady-State Peak VRAM at B=1 (MiB)", fontsize=10.0, fontweight="bold")
    ax3.set_title("C. Max Inferable vs Online-Trainable Scale (B=1)", fontsize=10.5, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(art / "fig12_r26_b1_cost_and_scale_ladder.png", dpi=210)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Delayed Credit Showdown (Regimes I & II) + 5B Orchestra Paradox
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.3), dpi=210)

    alg_styles = [
        ("Frozen_FastWeight_TTT", "Frozen Fast-Weight (TTT)", "x:", "#94a3b8", 1.5),
        ("Stateful_TBPTT_W64", "Stateful TBPTT-64 (No Replay)", "v--", "#ea580c", 1.9),
        ("Reversible_Coupling_RNN", "Reversible RNN (MacKay 2018)", "d--", "#d97706", 1.7),
        ("Online_LRU_Zucchet2023", "Online LRU (Zucchet NeurIPS'23)", "s-", "#2563eb", 2.3),
        ("SongRyeon_R25_ValGateRTRL", "SongRyeon R25 (Wv + old Xb gate)", "^--", "#14b8a6", 2.0),
        ("SongRyeon_R26_MkKeyTrace", "SongRyeon R26-Mk (Mk + R26-2 Gate)", "p-", "#0891b2", 2.1),
        ("SongRyeon_R26_ExactKeyRTRL", "SongRyeon R26-Exact (Thm R26-1+2)", "o-", "#0f766e", 2.7),
        ("Checkpointing_BPTT_Oracle", "Checkpointing BPTT (Replay Oracle)", "*:", "#7c3aed", 2.1),
    ]

    reg1 = d_b["regimes"]["regime1_selective_integration"]
    d1s = [64, 256, 1024, 4096, 16384]
    for key, lbl, st, col, lw in alg_styles:
        ys = np.array([reg1[f"Delta_{d}"][key]["mean_acc_pct"] for d in d1s])
        es = np.array([reg1[f"Delta_{d}"][key]["std_acc_pct"] for d in d1s])
        err_lo = np.minimum(es, ys - 0.0)
        err_hi = np.minimum(es, 100.0 - ys)
        ax1.errorbar(d1s, ys, yerr=[err_lo, err_hi], fmt=st, color=col, lw=lw, markersize=5.8, capsize=2.5, label=lbl)
    if "deep_chrono_delta1024_800win_probe" in d_b:
        p1024 = d_b["deep_chrono_delta1024_800win_probe"]["SongRyeon_R26_ExactKeyRTRL"]["mean_acc_pct"]
        ax1.plot([1024], [p1024], "*", color="#0f766e", markersize=11.5, zorder=8)
        ax1.annotate(f"Deep-Chrono\n800w: {p1024:.1f}%\n(max 64.2%)", xy=(1024, p1024), xytext=(1550, p1024 + 8),
                     fontsize=7.3, fontweight="bold", color="#0f766e",
                     arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1))
    ax1.axhline(12.5, color="#64748b", linestyle=":", lw=1.2)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(d1s)
    ax1.set_xticklabels([str(d) for d in d1s], fontsize=8.3)
    ax1.set_ylim(5, 105)
    ax1.set_xlabel("Feedback Delay Delta (Steps, Unsegmented Stream)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Test Accuracy (%, Mean +- SD)", fontsize=10.0, fontweight="bold")
    ax1.set_title("A. Regime I: Latent-Gate Delayed Credit (No Overwrite)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=6.9, loc="upper right")

    reg2 = d_b["regimes"]["regime2_associative_overwrite"]
    d2s = [64, 256, 1024, 4096]
    for key, lbl, st, col, lw in alg_styles:
        ys = np.array([reg2[f"Delta_{d}"][key]["mean_acc_pct"] for d in d2s])
        es = np.array([reg2[f"Delta_{d}"][key]["std_acc_pct"] for d in d2s])
        err_lo = np.minimum(es, ys - 0.0)
        err_hi = np.minimum(es, 100.0 - ys)
        ax2.errorbar(d2s, ys, yerr=[err_lo, err_hi], fmt=st, color=col, lw=lw, markersize=5.8, capsize=2.5, label=lbl)
    ax2.axhline(12.5, color="#64748b", linestyle=":", lw=1.2)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(d2s)
    ax2.set_xticklabels([str(d) for d in d2s], fontsize=8.5)
    ax2.set_ylim(5, 105)
    ax2.set_xlabel("Feedback Delay Delta (Steps, Multi-Entity Overwrite)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Latest-Value Accuracy (%, Mean +- SD)", fontsize=10.0, fontweight="bold")
    ax2.set_title("B. Regime II: Latent-Key Overwrite + Delayed Credit", fontsize=10.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel C: 5B Orchestra (Mimicry Cosine x100 vs True Delayed Project Success %)
    orch = d_c["experiment_5b_mimicry_vs_functional_will_1152turns_5seed"]
    o_keys = [
        ("Frozen_Prior", "Frozen\nPrior"),
        ("Mimicry_Online_Reset16", "Mimicry\nReset-16\n(Yeobaek-03)"),
        ("Mimicry_Online_Carry16", "Mimicry\nCarry-16\n(Yeobaek-03)"),
        ("Outcome_TBPTT16_Carry", "Outcome\nTBPTT-16\n(Carry)"),
        ("SongRyeon_R26_FunctionalWill", "SongRyeon R26\nFunctional Will\n(Carry+RTRL)"),
    ]
    xo = np.arange(len(o_keys))
    w = 0.25
    mim_v = [orch[k]["mean_reaction_mimicry_cosine"] * 100.0 for k, _ in o_keys]
    cold_v = [orch[k]["mean_coldstart_1152_success_pct"] for k, _ in o_keys]
    suc_v = [orch[k]["mean_project_success_pct"] for k, _ in o_keys]
    b_m = ax3.bar(xo - w, mim_v, width=w, color="#94a3b8", edgecolor="#0f172a", label="Mimicry Cosine (x100)")
    b_c = ax3.bar(xo, cold_v, width=w, color="#cbd5e1", edgecolor="#0f172a", label="Cold-Start Success (1,152t)")
    b_s = ax3.bar(xo + w, suc_v, width=w, color=["#64748b", "#fb923c", "#f97316", "#8b5cf6", "#0f766e"], edgecolor="#0f172a", label="Continual Success (6,400t)")
    for b in list(b_m) + list(b_c) + list(b_s):
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax3.set_xticks(xo)
    ax3.set_xticklabels([lbl for _, lbl in o_keys], fontsize=7.6)
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("Score (Mimicry Cosine x100 / Success %)", fontsize=9.8, fontweight="bold")
    ax3.set_title("C. Orchestra (16-Turn Update): Mimicry vs Will", fontsize=10.2, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(art / "fig13_r26_delayed_credit_and_orchestra.png", dpi=210)
    plt.close(fig)
    print("[R26 CAMP 5 FIGURES RENDERED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
