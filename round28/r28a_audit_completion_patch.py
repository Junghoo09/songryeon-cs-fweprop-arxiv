"""
SongRyeon Round 28A (Camp 7) — Referee Audit Completion Patch (`r28a_audit_completion_patch.py`)
================================================================================================
Completes the two missing experimental cells flagged by `Referee-R28` and merges them cleanly into
`r28a_regime2_16k_65k_overwrite_arena.json` without modifying any existing completed seed measurements:

  1. **Completing the `2 x 2` Factorial Matrix at `Delta = 16,384, tw = 3,520` (`13.75 x Delta` cycles)**:
     Runs the two remaining off-diagonal cells across all 3 locked seeds (`101, 102, 103`):
       - `SongRyeon_R28_NoAdapt_WD004` (`Adapt = OFF, WD = 0.04`)
       - `SongRyeon_R28_Adapt_WD000`   (`Adapt = ON,  WD = 0.00`)
     Combining with the already-recorded `(Adapt = OFF, WD = 0.00)` (`SongRyeon_R27_Baseline_Ex`: `62.12%`)
     and `(Adapt = ON, WD = 0.04)` (`SongRyeon_R28_Exact`: `97.81%`) yields a 100% orthogonal `2 x 2` ANOVA
     separating **Gate-Separated Subtractive Adaptation (`Theorem R28-2`)** vs **Decoupled Content `WD = 0.04`**!

  2. **Completing the 3rd Locked Seed (`seed = 103`) for `Checkpointing_BPTT_R28` at `Delta = 65,536`**:
     Appends `seed = 103` to `results_by_delta["Delta_65536"]["Checkpointing_BPTT_R28"]` (previously 2 seeds
     `[15.17, 8.97]`) and recomputes the exact 3-seed `mean_acc_pct`, `std_acc_pct`, `mean_train_sec`, and
     `peak_vram_mib` so EVERY single arm in `r28a_regime2_16k_65k_overwrite_arena.json` has `3/3` locked seeds!
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))

import torch as t

ROOT = Path(__file__).resolve().parent.parent
for cand in (
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
    "songryeon_r26_camp5",
    "songryeon_r25_camp4",
    "songryeon_r24_camp3",
    "songryeon_r23_camp2_overnight",
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
    "r25_camp4",
    "r24_camp3",
    "r23_camp2_overnight",
    "round27",
    "round26",
    "round25",
    "round24",
    "round23",
    "songryeon_arxiv_private_repo/round27",
    "songryeon_arxiv_private_repo/round26",
    "songryeon_arxiv_private_repo/round25",
    "songryeon_arxiv_private_repo/round24",
    "songryeon_arxiv_private_repo/round23",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r27a_extreme_horizon_credit_arena as A27
import r28a_regime2_16k_65k_overwrite_arena as A28


def run_audit_completion_patch() -> dict:
    here_dir = Path(__file__).resolve().parent
    json_path = here_dir / "r28a_regime2_16k_65k_overwrite_arena.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Expected existing arena JSON at {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    device = t.device("cuda:0" if t.cuda.is_available() else "cpu")
    if device.type == "cuda":
        _ = t.zeros(1, device=device)
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True

    seeds = [101, 102, 103]

    # ==================================================================================
    # 1. Complete 2x2 Factorial Cells at `Delta = 16,384, tw = 3,520` (`13.75 x Delta`)
    # ==================================================================================
    supp = data.setdefault("supplementary_query_matched_13_75_cycles_tw3520_delta16384", {})
    missing_2x2 = [
        alg for alg in ("SongRyeon_R28_NoAdapt_WD004", "SongRyeon_R28_Adapt_WD000") if alg not in supp
    ]
    if missing_2x2:
        delta_cm, B_cm, tw_cm, W_cm = 16384, 64, 3520, 64
        ww_cm = (delta_cm // W_cm) + 2
        ew_cm = (delta_cm // W_cm) + 8
        streams_cm = {
            sd: A27.build_extreme_horizon_stream(
                "regime2_associative_overwrite", delta_cm, B_cm, ww_cm + tw_cm + ew_cm, W_cm, sd, device, True
            )
            for sd in seeds
        }
        for cm_alg in missing_2x2:
            runs = [
                A28.evaluate_arm(cm_alg, streams_cm[sd][0], streams_cm[sd][1], ww_cm, tw_cm, ew_cm, delta_cm, sd, device)
                for sd in seeds
            ]
            accs = [r["acc_pct"] for r in runs]
            summary = {
                "mean_acc_pct": round(statistics.mean(accs), 2),
                "std_acc_pct": round(statistics.stdev(accs), 2),
                "seed_accs": accs,
                "mean_train_sec": round(statistics.mean(r["train_sec"] for r in runs), 2),
                "peak_vram_mib": max(r["peak_vram_mib"] for r in runs),
                "n_eval_queries_per_seed": runs[0]["n_eval_queries"],
            }
            supp[cm_alg] = summary
            print(
                f"[AuditPatch 2x2 | Delta=16384 (tw=3520) | {cm_alg:32s}] "
                f"Acc={summary['mean_acc_pct']:6.2f}% +- {summary['std_acc_pct']:5.2f}% {accs} | "
                f"VRAM={summary['peak_vram_mib']:7.2f} MiB | {summary['mean_train_sec']:5.2f}s",
                flush=True,
            )
            json_path.write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")
        del streams_cm
        if device.type == "cuda":
            t.cuda.empty_cache()

    # Compute explicit 2x2 factorial main effects & interaction at `tw = 3,520`:
    if all(
        k in supp
        for k in (
            "SongRyeon_R27_Baseline_Ex",
            "SongRyeon_R28_NoAdapt_WD004",
            "SongRyeon_R28_Adapt_WD000",
            "SongRyeon_R28_Exact",
        )
    ):
        c00 = supp["SongRyeon_R27_Baseline_Ex"]["mean_acc_pct"]     # Adapt=OFF, WD=0.00
        c01 = supp["SongRyeon_R28_NoAdapt_WD004"]["mean_acc_pct"]   # Adapt=OFF, WD=0.04
        c10 = supp["SongRyeon_R28_Adapt_WD000"]["mean_acc_pct"]     # Adapt=ON,  WD=0.00
        c11 = supp["SongRyeon_R28_Exact"]["mean_acc_pct"]           # Adapt=ON,  WD=0.04
        data["two_by_two_factorial_anova_tw3520_delta16384"] = {
            "cell_AdaptOFF_WD000_R27_pct": c00,
            "cell_AdaptOFF_WD004_pct": c01,
            "cell_AdaptON_WD000_pct": c10,
            "cell_AdaptON_WD004_R28_pct": c11,
            "main_effect_subtractive_adapter_pct_pt": round(0.5 * ((c10 - c00) + (c11 - c01)), 2),
            "main_effect_content_wd004_pct_pt": round(0.5 * ((c01 - c00) + (c11 - c10)), 2),
            "interaction_synergy_pct_pt": round(0.5 * ((c11 - c10) - (c01 - c00)), 2),
        }
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")
        print("[AuditPatch 2x2 ANOVA Summary]:", data["two_by_two_factorial_anova_tw3520_delta16384"], flush=True)

    # ==================================================================================
    # 2. Complete 3rd Locked Seed (`seed = 103`) for `Checkpointing_BPTT_R28` at `65,536`
    # ==================================================================================
    ckpt_65k = data["results_by_delta"]["Delta_65536"]["Checkpointing_BPTT_R28"]
    if len(ckpt_65k["seed_accs"]) < 3:
        delta_65, B_65, tw_65, W_65 = 65536, 48, 2800, 64
        ww_65 = (delta_65 // W_65) + 2
        ew_65 = max(80, (delta_65 // W_65) + 8)
        X103, Y103 = A27.build_extreme_horizon_stream(
            "regime2_associative_overwrite", delta_65, B_65, ww_65 + tw_65 + ew_65, W_65, 103, device, True
        )
        r103 = A28.evaluate_arm("Checkpointing_BPTT_R28", X103, Y103, ww_65, tw_65, ew_65, delta_65, 103, device)
        prev_accs = list(ckpt_65k["seed_accs"])
        prev_n = len(prev_accs)
        new_accs = prev_accs + [r103["acc_pct"]]
        new_mean_sec = round((prev_n * ckpt_65k["mean_train_sec"] + r103["train_sec"]) / float(len(new_accs)), 2)
        ckpt_65k.update({
            "mean_acc_pct": round(statistics.mean(new_accs), 2),
            "std_acc_pct": round(statistics.stdev(new_accs), 2),
            "seed_accs": new_accs,
            "mean_train_sec": new_mean_sec,
            "peak_vram_mib": max(ckpt_65k["peak_vram_mib"], r103["peak_vram_mib"]),
        })
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")
        print(
            f"[AuditPatch Seed-103 | Delta=65536 | Checkpointing_BPTT_R28] "
            f"Acc={ckpt_65k['mean_acc_pct']:6.2f}% +- {ckpt_65k['std_acc_pct']:5.2f}% {new_accs} | "
            f"VRAM={ckpt_65k['peak_vram_mib']:7.2f} MiB | {ckpt_65k['mean_train_sec']:5.2f}s",
            flush=True,
        )
        del X103, Y103
        if device.type == "cuda":
            t.cuda.empty_cache()
    else:
        print("[AuditPatch Seed-103 | Delta=65536 | Checkpointing_BPTT_R28] Already has 3/3 seeds.", flush=True)

    print(f"=== [R28-A REFEREE AUDIT COMPLETION PATCH DONE] Updated {json_path} ===", flush=True)
    return data


if __name__ == "__main__":
    run_audit_completion_patch()
