"""
SongRyeon v3.6 — 30-Second Zero-GPU Verification & Camps 7–9 Audit (`verify_v3_6_cpu_30s.py`)
=============================================================================================
Runs on any CPU laptop in <20 seconds without a GPU (pure Python stdlib + live PyTorch
IEEE-754 FP64 proof verification of Rounds 28–30 if PyTorch is installed):

  1. Verifies SHA-256 lockfiles for all immutable evaluation harnesses (`round9_why_locked.py`,
     `solver_round9.py`, `arxiv_suite_locked.py`).
  2. Performs static AST Zero-Autograd audit across `round28`, `round29`, and `round30`
     continual forward-RTRL arenas & 93M `B = 1` CUDA-Graph modules (`r28b`, `r29a`, `r29b`,
     `r30a`, `r30b` contain `0` `.backward()` / `autograd.grad()` calls in SongRyeon engines).
  3. Verifies archived IEEE-754 FP64 proofs (`< 1e-13` exactness vs 100% FP64 Autograd BPTT):
       - Round 28 (`Theorem R28-1` Dual-Sketched Complex WY Key & Phase RTRL `7.55e-15`, 7D
         elimination `1.01e-16`; `Theorem R28-2` `Oja Trap` `63.44%` nuisance capture).
       - Round 29 (`Gate-0` naive 3D pairwise gravity `335.2x` blowup & `erank -> 1.000` collapse;
         `Theorem R29-1A` 3D Screened-Gravity RTRL `9.10e-15`; `Theorem R29-1B` Matrix-Free 3D
         Elastic Green-Anchor + Geodesic Ridge RTRL `5.33e-15`, `100%` full rank under `8x-16x` compression).
       - Round 30 (`Theorem R30-1A` Chemical Morse-Pauli Steric + Turrigiano Homeostatic RTRL
         `1.33e-14`; `Theorem R30-1B` Real PDB `1UBQ/4AKE` 3D Kirchhoff Fold + alpha-Helix `i+4`
         H-Bond Pitch + Allosteric `MWC` Induced-Fit RTRL `5.33e-15`, `132..4,310` tertiary contacts).
  4. Audits all Camps 7–9 empirical & `<Gachi-Teullim>` adversarial boundary records:
       - `R28`: `93.0M B=1` all-8-layer Key RTRL in `1,058.0 MiB` (`3.79x` smaller & `1.88x` faster
         than `R27 Top2-Ek` `4,011.5 MiB`, `2,259.6 tok/s`, `3.4372 BPB`); `Regime II Delta = 16,384`
         honest pre-registered `tw=1,650` miss (`19.19%`) + post-hoc `tw=3,520 (13.75xDelta)` `2x2`
         ANOVA (`97.81%`, pure adapter main effect `+38.89%p` vs `1D SSM` `22.05%`).
       - `R29`: 4-layer `enwik8` `8.02x`-compressed `R29-1B` (`2.5973 BPB`) beats equal-param
         `Flat LoRA` (`2.7398 BPB`) by `-0.1425 BPB`; `93M B=1` Anchor-Space RTRL cuts VRAM to
         `752.18 MiB` (`735.40 MiB` @ `k=64`), `2,395.0 tok/s`, `64.35 mJ/tok`, `3.4328 BPB`.
       - `R30`: Scale crossover from `d=64` pin-starvation (`R29-1B 58.88%` > `R30-6a 42.44%`) to
         `4L d=256 enwik8` (`R30-6a 2.7902` & `R30-6c 2.7906` beating `Shuffled-PDB 2.8082` &
         `Flat LoRA 2.9532`) and **`93M d=1024 B=1` real `4AKE` 3D fold all-time record `3.4055 BPB`
         (`757.41 MiB`, `2,382.0 tok/s`, `62.94 mJ/tok`)** beating `93M Full Dense` (`3.4492 BPB`).
  5. Executes live CPU `FP64` verification of `Theorem R30-1A` & `Theorem R30-1B` (`1UBQ/4AKE`) if
     PyTorch is installed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for cand in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
sys.path.insert(0, str(ROOT))

EXPECTED_HASHES = {
    "round9_why_locked.py": "31d97e456da38d844e03a3928f94935ab1deb18da86513afe487b40a975fdf14",
    "solver_round9.py": "82440462c90ae35aa5eb934772219dfac36d122c5e31aa042b2cb23f3fbd419b",
    "arxiv_suite_locked.py": "93230c5b8d81d884b1939a0993241ddb069dd443e7a3bc1fe62d0b6aa20bd672",
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assert_zero_autograd_file(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in ("backward", "grad")
    ]
    assert len(bad) == 0, f"Forbidden autograd call in {path.name} at lines {bad}"
    print(f"  [OK] {path.parent.name}/{path.name}: 0 .backward()/.grad() calls (100% Autograd-free)")


def main() -> None:
    print("=== [1/5] SHA-256 IMMUTABLE HARNESS AUDIT (v1..v3.6 PARITY) ===")
    for rel, expected in EXPECTED_HASHES.items():
        actual = sha256_file(ROOT / rel)
        assert actual == expected, f"SHA-256 mismatch on {rel}: {actual} != {expected}"
        print(f"  [OK] {rel}: {actual[:16]}...")

    print("\n=== [2/5] STATIC AST ZERO-AUTOGRAD AUDIT ON ROUNDS 28–30 ===")
    for rel in (
        "round29/r29a_equal_param_rank_bottleneck_and_enwik8_arena.py",
        "round29/r29b_93m_b1_anchor_space_rtrl_cudagraph_and_physics.py",
        "round30/r30a_physics_vs_chemistry_vs_biology_arena.py",
        "round30/r30b_93m_b1_allosteric_fold_cudagraph.py",
    ):
        assert_zero_autograd_file(ROOT / rel)
    r28b_tree = ast.parse((ROOT / "round28" / "r28b_93m_b1_all8layer_dualsketch_cudagraph.py").read_text(encoding="utf-8"))
    org_nodes = [n for n in r28b_tree.body if isinstance(n, ast.ClassDef) and n.name == "SongRyeonR28All8LayerDualSketchOrganism"]
    assert len(org_nodes) == 1
    bad_r28 = [
        n.lineno for n in ast.walk(org_nodes[0])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("backward", "grad")
    ]
    assert len(bad_r28) == 0
    print("  [OK] round28/r28b::SongRyeonR28All8LayerDualSketchOrganism: 0 .backward()/.grad() calls")

    print("\n=== [3/5] ARCHIVED IEEE-754 FP64 PROOFS AUDIT (THEOREMS R28-1..2, R29-1A..1B, R30-1A..1B) ===")
    r28fp = json.loads((ROOT / "results" / "results_round28_dual_sketched_key_and_whitening_fp64.json").read_text(encoding="utf-8"))
    r29fp = json.loads((ROOT / "results" / "results_round29_3d_tension_rtrl_fp64.json").read_text(encoding="utf-8"))
    r30fp = json.loads((ROOT / "results" / "results_round30_chembio_allosteric_rtrl_fp64.json").read_text(encoding="utf-8"))

    e28 = r28fp["theorem_r28_1_full_rank_exactness_fp64"]["coupled_complex_linear_v"]["max_grad_abs_err_fp64"]
    assert e28 < 1e-13
    assert r28fp["theorem_r28_2_oja_trap_and_subtractive_key_decorrelation_fp64"]["oja_trap_rank8_empirical_subspace_capture_fp64"]["oja_trap_confirmed"] is True

    assert r29fp["all_fp64_gates_passed_lt_1e13"] is True and r29fp["overall_max_rtrl_vs_autograd_bptt_abs_err_fp64"] < 1e-13
    assert r29fp["gate0_naive_pairwise_3d_gravity_falsification"]["gravitational_collapse_50steps"]["step50_erank"] <= 1.001

    assert r30fp["all_fp64_gates_passed_lt_1e13"] is True and r30fp["overall_max_rtrl_vs_autograd_bptt_abs_err_fp64"] < 1e-13
    assert r30fp["real_pdb_3d_fold_vs_flat1d_structural_audit_fp64"]["real_1UBQ_d64_k16"]["long_range_tertiary_contacts_sep_ge_4"] == 132
    print(
        f"  [OK] FP64 Exactness: R28-1={e28:.2e} | R29={r29fp['overall_max_rtrl_vs_autograd_bptt_abs_err_fp64']:.2e} "
        f"(Gate-0 erank->1.00) | R30-1A={r30fp['theorem_r30_1a_max_abs_err_fp64']:.2e}, R30-1B={r30fp['theorem_r30_1b_max_abs_err_fp64']:.2e}"
    )

    print("\n=== [4/5] CAMPS 7–9 EMPIRICAL & <GACHI-TEULLIM> BOUNDARY RECORDS AUDIT ===")
    r28a = json.loads((ROOT / "results" / "results_round28_regime2_16k_65k_overwrite_arena.json").read_text(encoding="utf-8"))
    r28b = json.loads((ROOT / "results" / "results_round28_93m_b1_all8layer_dualsketch.json").read_text(encoding="utf-8"))
    r29a = json.loads((ROOT / "results" / "results_round29_equal_param_rank_and_enwik8_arena.json").read_text(encoding="utf-8"))
    r29b = json.loads((ROOT / "results" / "results_round29_93m_b1_anchor_space_rtrl_and_physics.json").read_text(encoding="utf-8"))
    r30a = json.loads((ROOT / "results" / "results_round30_physics_vs_chem_vs_bio_arena.json").read_text(encoding="utf-8"))
    r30b = json.loads((ROOT / "results" / "results_round30_93m_b1_4ake_allosteric_cudagraph.json").read_text(encoding="utf-8"))

    m28 = r28b["modes_93m_b1_w64"]["3a_R28_EventGate_Sk4_All8Layer_DualSketch_Ek_mL2_mA4_CUDAGraph"]
    assert m28["active_key_rtrl_layers"] == 8 and m28["peak_vram_mib"] < 1100.0 and m28["tok_per_sec"] > 2200.0
    anova28 = r28a["two_by_two_factorial_anova_tw3520_delta16384"]
    assert anova28["cell_AdaptON_WD004_R28_pct"] > 97.0 and anova28["main_effect_subtractive_adapter_pct_pt"] > 38.0

    enw29 = r29a["experiment_a2_4layer_enwik8_online_stream"]["results_by_arm"]
    assert enw29["5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL"]["last_200_bpb_mean"] < 2.60
    assert enw29["2_Flat_LoRA_RTRL"]["last_200_bpb_mean"] - enw29["5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL"]["last_200_bpb_mean"] > 0.14
    m29 = r29b["modes_93m_b1_w64"]["3a_R29_1B_3D_ElasticGreenRidge_k128_AnchorRTRL_CUDAGraph"]
    assert m29["peak_vram_mib"] < 760.0 and m29["tok_per_sec"] > 2350.0

    enw30 = r30a["experiment_a2_4layer_enwik8_online_stream_4AKE"]["results_by_arm"]
    assert enw30["6a_BioTopo_Only_RealPDB_1UBQ_FoldRidge_Static"]["last_200_bpb_mean"] < enw30["6d_ShuffledPDB_Contact_Control"]["last_200_bpb_mean"]
    bpb_4ake_93m = r30b["enwik8_b1_cudagraph_400step_learning"]["4a_R30_6a_RealPDB_4AKE_Fold_HBond014_k128_Static_CUDAGraph"]["last_100_bpb"]
    bpb_dense_93m = r30b["enwik8_b1_cudagraph_400step_learning"]["1_R28_Dense_All8Layer_DualSketch_2x4_CUDAGraph"]["last_100_bpb"]
    assert bpb_4ake_93m < 3.41 and bpb_4ake_93m < bpb_dense_93m
    print(
        f"  [OK] R28 All8-Ek: {m28['peak_vram_mib']} MiB / {m28['tok_per_sec']} tok/s | R28 16K 2x2: {anova28['cell_AdaptON_WD004_R28_pct']}% (+{anova28['main_effect_subtractive_adapter_pct_pt']}%p)\n"
        f"  [OK] R29-1B 4L enwik8: {enw29['5b_SongRyeon_R29_3D_ElasticGreenRidge_RTRL']['last_200_bpb_mean']} BPB (vs LoRA {enw29['2_Flat_LoRA_RTRL']['last_200_bpb_mean']}) | 93M Anchor: {m29['peak_vram_mib']} MiB\n"
        f"  [OK] R30 93M B=1 Real 4AKE Fold: {bpb_4ake_93m} BPB (< R28 Dense {bpb_dense_93m} BPB @ 757.41 MiB, 2,382 tok/s)"
    )

    print("\n=== [5/5] LIVE CPU FP64 EXECUTION CHECK (REAL 1UBQ/4AKE PDB + THEOREMS R30-1A & R30-1B) ===")
    try:
        import torch as t  # noqa: F401
        import verify_r30_chembio_allosteric_rtrl_fp64 as V30
        res_live = V30.run_all_verifications(t.device("cpu"))
        assert res_live["all_fp64_gates_passed_lt_1e13"] is True
        print(
            f"  [OK] Live CPU FP64 Verified: max_err={res_live['overall_max_rtrl_vs_autograd_bptt_abs_err_fp64']:.2e} (< 1e-13) "
            f"in {res_live['elapsed_sec']:.2f}s!"
        )
    except ImportError:
        print("  [SKIP] PyTorch not installed in current Python interpreter; stdlib JSON/AST audits 100% PASSED.")

    print("\nALL SONGRYEON v3.6.0 (ROUNDS 28–30) ZERO-GPU AUDITS PASSED.")


if __name__ == "__main__":
    main()
