"""
SongRyeon Round 30A (Camp 9) — Physics vs Chemistry vs Structural-Biology Allosteric RTRL Arena
================================================================================================
3 Locked Seeds `[101, 102, 103]` | `Strict Equal-Parameter ~8.0x Compression` | `100% Zero-Autograd (0% Autograd) Forward RTRL`

Compares the full 9-arm causal phylogenetic ablation tree locked in Charter Section 2:
  1. `1_Full_Dense`                                         — `1.00x` uncompressed dense upper-bound (`12,288` QKV at `d=64`)
  2. `2_Flat_LoRA`                                          — `8.00x` flat low-rank `A B^T` (`1,536` QKV, `r=4` at `d=64`; `r=16` at `d=256`)
  3. `3_Physics_R29_1A_ScreenedGravity`                     — `7.98x` monotonic 3D gravity `1/sqrt(r^2+ell^2)` (`1,539` QKV)
  4. `4_Physics_R29_1B_Flat1D_GreenRidge`                   — `8.06x` 1D planar elastic Green sheet + `0, 1` ridge (`1,524` QKV)
  5. `5_Chem_R30_1A_MorsePauli_Homeo`                       — `7.95x` `Theorem R30-1A` Chemical Morse-Pauli steric repulsion + equilibrium bond `r_0` + Turrigiano Row-RMS Homeostasis (`1,545` QKV)
  6a. `6a_BioTopo_Only_RealPDB_1UBQ_FoldRidge_Static`       — `8.00x` static real PDB (`1UBQ` at `d=64`; `4AKE` at `d=256`) 3D Kirchhoff Green sheet + `0, 1, 4` alpha-helix H-bond pitch (`1,536` QKV, allostery OFF)
  6b. `6b_Allosteric_Only_FlatLoRA_MWC`                     — `8.00x` flat `LoRA` + MWC Allosteric Induced-Fit gating (`1,536` QKV: `LoRA r=2` `256p` + `MWC r_a=1` `256p` = `512p`/matrix, 3D PDB fold/ridge OFF)
  6c. `6c_ChemBio_R30_1B_RealPDB_Fold_HBond_Allosteric_MWC` — `8.00x` FULL `Theorem R30-1B`: real PDB (`1UBQ`/`4AKE`) 3D Kirchhoff Green sheet + `0, 1, 4` alpha-helix H-bond pitch + MWC Allosteric Induced-Fit Forward RTRL (`512 <= 512` params/matrix = `1,536` QKV strictly asserted!)
  6d. `6d_ShuffledPDB_Contact_Control`                      — `8.00x` degree- & edge-count-preserved sequence-shuffled PDB 3D contact graph + `0, 1, 4` ridge + MWC Allostery (`1,536` QKV, zero parameter/gating confound vs `6c`!)

Two Zero-Confound Experimental Regimes (100% identical protocol to `R29-A`):
  - **Experiment A-1 (`Regime II-RankStress` Multi-Entity Orthogonal Associative Overwrite, `1UBQ` 3D Scaffold)**:
      `d = 64` (`H = 4, dk = 16`), `8` concurrent orthogonal entities (`4` active lanes) + `45-D` loud nuisance
      across `Delta = 1,024` (`20 x Delta` train) and `Delta = 2,048` (`17 x Delta` train), 3 seeds `[101, 102, 103]`.
  - **Experiment A-2 (Real `enwik8` 4-Layer Continuous Online Byte-Stream Learning, `4AKE` 214-aa Enzyme Scaffold)**:
      `4L, d = 256, H = 8 (4 real + 4 complex), dk = 32, B = 8, W = 64`, `1,600` consecutive online steps
      (`819,200` real Wikipedia bytes/seed, `0` replay, `0%` Autograd, 1-Hop + All-4-Layer Dual-Sketched Forward RTRL)
      with ALL FOUR `256 x 256` matrices `(Wq, Wk, Wv, Wo)` per layer compressed `~8.0x` (`<= 8,192` params/matrix for `6a..6d`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
import sys
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _rc in ("round30", "round29", "round28", "round27", "round26", "round25", "round24", "round23"):
    if (_REPO_ROOT / _rc).exists() and str(_REPO_ROOT / _rc) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / _rc))

import numpy as np
import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for cand in (
    "songryeon_r29_camp8",
    "songryeon_r28_camp7",
    "songryeon_r27_camp6",
    "songryeon_r26_camp5",
    "songryeon_r25_camp4",
    "songryeon_r24_camp3",
    "songryeon_r23_camp2_overnight",
    "r29_camp8",
    "r28_camp7",
    "r27_camp6",
    "r26_camp5",
    "r25_camp4",
    "r24_camp3",
    "r23_camp2_overnight",
):
    if (ROOT / cand).exists():
        sys.path.insert(0, str(ROOT / cand))
    p_home = Path(__file__).resolve().parent.parent / "assets" / cand
    if p_home.exists():
        sys.path.insert(0, str(p_home))
sys.path.insert(0, str(HERE))

import verify_r27_event_clocked_rtrl_fp64 as V27
import verify_r28_dual_sketched_key_and_whitening_fp64 as V28
import verify_r29_3d_tension_rtrl_fp64 as V29
import r29a_equal_param_rank_bottleneck_and_enwik8_arena as A29
import verify_r30_chembio_allosteric_rtrl_fp64 as V30


ARMS_R30A = [
    "1_Full_Dense",
    "2_Flat_LoRA",
    "3_Physics_R29_1A_ScreenedGravity",
    "4_Physics_R29_1B_Flat1D_GreenRidge",
    "5_Chem_R30_1A_MorsePauli_Homeo",
    "6a_BioTopo_Only_RealPDB_1UBQ_FoldRidge_Static",
    "6b_Allosteric_Only_FlatLoRA_MWC",
    "6c_ChemBio_R30_1B_RealPDB_Fold_HBond_Allosteric_MWC",
    "6d_ShuffledPDB_Contact_Control",
]


# ======================================================================================
# 1. Unified `0%`-Autograd Parameterized Matrix Operator Across All 9 `R30` Arms
# ======================================================================================
class ParameterizedMatrixR30:
    """
    Encapsulates a `d x d` operator under any of the 9 `R30` arms (`0%` Autograd):
      - Strictly matched `~8.0x` parameter budget (`<= 512` at `d=64` for `2, 4, 6a, 6b, 6c, 6d`;
        `<= 8,192` at `d=256` for `2, 4, 6a, 6b, 6c, 6d`; `513`/`515` for `3`/`5` at `d=64`).
      - Uses real `1UBQ` experimental 3D structure at `d = 64` and real `4AKE` allosteric enzyme 3D
        structure at `d = 256`!
      - Variance-matched initialization (`Std(y_t) == target_std * RMS(x_t)` at step 0 across all 9 arms).
    """

    def __init__(
        self,
        arm: str,
        d_out: int,
        d_in: int,
        seed: int,
        device: t.device,
        dtype: t.dtype = t.float32,
        target_std: float | None = None,
        pdb_code: str | None = None,
    ):
        assert d_out == d_in, "R30-A compressed core operators are square d x d"
        d = d_out
        self.arm = arm
        self.d_out = d_out
        self.d_in = d_in
        self.device = device
        self.dtype = dtype
        if target_std is None:
            target_std = 1.0 / math.sqrt(float(d_in))
        self.target_std = target_std
        self.pdb_code = pdb_code if pdb_code is not None else ("1UBQ" if d <= 64 else "4AKE")
        self.c_a = V30.ALLO_CA_DEFAULT

        if d == 64:
            r_lora_flat = 4                 # 2*64*4 = 512 (8.000x)
            M_3d = 1                        # R29-1A: 513 (7.984x) | R30-1A: 515 (7.953x)
            kL_1d, kR_1d = 19, 20           # 380 + 128 = 508 (8.063x)
            kL_6a, kR_6a = 16, 20           # 320 + 192 = 512 (8.000x)
            r_lora_6b, ra_6b = 2, 1         # 256 + 256 = 512 (8.000x)
            kL_6c, kR_6c, ra_6c = 8, 8, 1   # 64 + 192 + 256 = 512 <= 512 (8.000x)
        elif d == 256:
            r_lora_flat = 16                # 2*256*16 = 8,192 (8.000x)
            M_3d = 4                        # R29-1A: 8,196 (7.996x) | R30-1A: 8,204 (7.988x)
            kL_1d, kR_1d = 87, 88           # 7,656 + 512 = 8,168 (8.024x)
            kL_6a, kR_6a = 86, 86           # 7,396 + 768 = 8,164 (8.027x)
            r_lora_6b, ra_6b = 12, 2        # 6,144 + 2,048 = 8,192 (8.000x)
            kL_6c, kR_6c, ra_6c = 73, 73, 2 # 5,329 + 768 + 2,048 = 8,145 <= 8,192 (8.046x)
        else:
            raise ValueError(f"Unsupported dimension d={d} in R30-A budget table")

        g = t.Generator(device="cpu").manual_seed(seed)
        self.params: dict[str, t.Tensor] = {}
        self.apply_wd: dict[str, bool] = {}
        self.G_L: t.Tensor | None = None
        self.G_R: t.Tensor | None = None

        if arm == "1_Full_Dense":
            self.mode = "dense"
            self.params["W"] = (t.randn(d_out, d_in, generator=g) * target_std).to(device=device, dtype=dtype)
            self.apply_wd["W"] = True

        elif arm == "2_Flat_LoRA":
            self.mode = "lora"
            self.r_lora = r_lora_flat
            sig = math.sqrt(target_std / math.sqrt(float(r_lora_flat)))
            self.params["A"] = (t.randn(d_out, r_lora_flat, generator=g) * sig).to(device=device, dtype=dtype)
            self.params["B"] = (t.randn(d_in, r_lora_flat, generator=g) * sig).to(device=device, dtype=dtype)
            self.apply_wd = {"A": True, "B": True}
            assert self.num_params() <= (d * d) // 8

        elif arm == "3_Physics_R29_1A_ScreenedGravity":
            self.mode = "gravity3d"
            self.M_3d = M_3d
            self.params = A29.init_3d_screened_gravity_const_density(
                d_out, d_in, M_3d, seed + 13, device, dtype, target_std=target_std, ell_init=0.42
            )
            self.apply_wd = {"X": False, "Y": False, "q": True, "s": True, "raw_ell": False}

        elif arm == "4_Physics_R29_1B_Flat1D_GreenRidge":
            self.mode = "green_ridge_1d"
            self.k_L, self.k_R = kL_1d, kR_1d
            self.G_L, _ = V29.build_discrete_green_propagator(d_out, kL_1d, device=device, dtype=dtype)
            self.G_R, _ = V29.build_discrete_green_propagator(d_in, kR_1d, device=device, dtype=dtype)
            self.params = V29.init_elastic_green_ridge_params(
                d_out, d_in, kL_1d, kR_1d, seed + 19, device, dtype, target_std, include_ridge=True
            )
            self.apply_wd = {"P": True, "g1": True, "g2": True}
            assert self.num_params() <= (d * d) // 8

        elif arm == "5_Chem_R30_1A_MorsePauli_Homeo":
            self.mode = "chem3d_homeo"
            self.M_3d = M_3d
            self.params = V30.init_chem_morse_pauli_homeo_params(
                d_out, d_in, M_3d, seed + 23, device, dtype, target_std=target_std, include_q=False
            )
            self.apply_wd = {
                "X": False,
                "Y": False,
                "s": True,
                "raw_r0": False,
                "raw_sig_b": False,
                "raw_gam_p": False,
                "g_homeo": False,
            }
            if "q_free" in self.params:
                self.apply_wd["q_free"] = True

        elif arm == "6a_BioTopo_Only_RealPDB_1UBQ_FoldRidge_Static":
            self.mode = "pdb_fold_static"
            self.k_L, self.k_R = kL_6a, kR_6a
            self.G_L, _ = V30.build_pdb_kirchhoff_green_propagator(d_out, kL_6a, self.pdb_code, device=device, dtype=dtype)
            self.G_R, _ = V30.build_pdb_kirchhoff_green_propagator(d_in, kR_6a, self.pdb_code, device=device, dtype=dtype)
            self.params = V30.init_chembio_pdb_allosteric_params(
                d_out, d_in, kL_6a, kR_6a, r_a=1, seed=seed + 29, device=device, dtype=dtype,
                target_std=target_std, include_allostery=False,
            )
            self.apply_wd = {"P": True, "g0": True, "g1": True, "g4": True}
            assert self.num_params() <= (d * d) // 8

        elif arm == "6b_Allosteric_Only_FlatLoRA_MWC":
            self.mode = "lora_allosteric"
            self.r_lora = r_lora_6b
            self.r_a = ra_6b
            sig = math.sqrt(target_std / math.sqrt(float(r_lora_6b)))
            sig_v = 1.0 / math.sqrt(float(d_in))
            sig_u = 0.12 / math.sqrt(float(ra_6b))
            self.params = {
                "A": (t.randn(d_out, r_lora_6b, generator=g) * sig).to(device=device, dtype=dtype).contiguous(),
                "B": (t.randn(d_in, r_lora_6b, generator=g) * sig).to(device=device, dtype=dtype).contiguous(),
                "V_in": (t.randn(d_in, ra_6b, generator=g) * sig_v).to(device=device, dtype=dtype).contiguous(),
                "U_in": (t.randn(d_in, ra_6b, generator=g) * sig_u).to(device=device, dtype=dtype).contiguous(),
                "V_out": (t.randn(d_in, ra_6b, generator=g) * sig_v).to(device=device, dtype=dtype).contiguous(),
                "U_out": (t.randn(d_out, ra_6b, generator=g) * sig_u).to(device=device, dtype=dtype).contiguous(),
            }
            self.apply_wd = {k: True for k in self.params}
            assert self.num_params() <= (d * d) // 8

        elif arm in ("6c_ChemBio_R30_1B_RealPDB_Fold_HBond_Allosteric_MWC", "6d_ShuffledPDB_Contact_Control"):
            self.mode = "pdb_fold_allosteric"
            self.k_L, self.k_R, self.r_a = kL_6c, kR_6c, ra_6c
            is_shuf = (arm == "6d_ShuffledPDB_Contact_Control")
            self.G_L, _ = V30.build_pdb_kirchhoff_green_propagator(
                d_out, kL_6c, self.pdb_code, device=device, dtype=dtype, shuffle_sequence=is_shuf, shuffle_seed=3064
            )
            self.G_R, _ = V30.build_pdb_kirchhoff_green_propagator(
                d_in, kR_6c, self.pdb_code, device=device, dtype=dtype, shuffle_sequence=is_shuf, shuffle_seed=3064
            )
            self.params = V30.init_chembio_pdb_allosteric_params(
                d_out, d_in, kL_6c, kR_6c, r_a=ra_6c, seed=seed + 37, device=device, dtype=dtype,
                target_std=target_std, include_allostery=True,
            )
            self.apply_wd = {k: True for k in self.params}
            assert self.num_params() <= (d * d) // 8, f"{arm} exceeded 8x budget: {self.num_params()} > {(d*d)//8}"

        else:
            raise ValueError(f"Unknown R30 arm: {arm}")

        self.init_rms = {
            k: max(float(v.float().pow(2).mean().sqrt().item()), target_std)
            for k, v in self.params.items()
        }

    def num_params(self) -> int:
        return sum(p.numel() for p in self.params.values())

    def lr_multiplier(self, k_p: str) -> float:
        if k_p in ("raw_ell", "raw_r0", "raw_sig_b", "raw_gam_p"):
            return 0.22
        if k_p in ("X", "Y"):
            return 1.40
        if k_p == "g_homeo":
            return 1.05
        if k_p in ("U_in", "U_out", "V_in", "V_out"):
            return 1.15
        return min(2.2, max(1.0, self.init_rms[k_p] / self.target_std))

    def materialize_W(self, as_fp64: bool = False) -> t.Tensor:
        """Used ONLY for post-training `matrix_rank(W)` / `erank(W)` telemetry in exact FP64."""
        dt = t.float64 if as_fp64 else self.dtype
        p = {k: v.to(dt) for k, v in self.params.items()}
        if self.mode == "dense":
            return p["W"]
        if self.mode == "lora":
            return p["A"] @ p["B"].T
        if self.mode == "gravity3d":
            return V29.materialize_3d_screened_gravity_W(**p)
        if self.mode == "green_ridge_1d":
            return V29.materialize_elastic_green_ridge_W_for_rank_audit_only(
                self.G_L.to(dt), self.G_R.to(dt), p["P"], p["g1"], p["g2"], include_ridge=True
            )
        if self.mode == "chem3d_homeo":
            return V30.materialize_chem_morse_pauli_homeo_W(p)
        if self.mode == "pdb_fold_static":
            return V30.materialize_pdb_fold_W_for_rank_audit_only(
                self.G_L.to(dt), self.G_R.to(dt), p["P"], p["g0"], p["g1"], p["g4"]
            )
        if self.mode == "lora_allosteric":
            W_base = p["A"] @ p["B"].T
            g_pr = t.Generator(device="cpu").manual_seed(3091)
            xp = t.randn(1, self.d_in, generator=g_pr, dtype=t.float64).to(device=self.device, dtype=dt)
            ain = 1.0 + self.c_a * t.tanh((xp @ p["V_in"]) @ p["U_in"].T)
            aout = 1.0 + self.c_a * t.tanh((xp @ p["V_out"]) @ p["U_out"].T)
            return aout.squeeze(0).unsqueeze(1) * W_base * ain.squeeze(0).unsqueeze(0)
        if self.mode == "pdb_fold_allosteric":
            W_base = V30.materialize_pdb_fold_W_for_rank_audit_only(
                self.G_L.to(dt), self.G_R.to(dt), p["P"], p["g0"], p["g1"], p["g4"]
            )
            g_pr = t.Generator(device="cpu").manual_seed(3091)
            xp = t.randn(1, self.d_in, generator=g_pr, dtype=t.float64).to(device=self.device, dtype=dt)
            ain = 1.0 + self.c_a * t.tanh((xp @ p["V_in"]) @ p["U_in"].T)
            aout = 1.0 + self.c_a * t.tanh((xp @ p["V_out"]) @ p["U_out"].T)
            return aout.squeeze(0).unsqueeze(1) * W_base * ain.squeeze(0).unsqueeze(0)
        raise RuntimeError(self.mode)

    def fwd(self, x: t.Tensor) -> tuple[t.Tensor, dict]:
        if self.mode == "dense":
            W = self.params["W"]
            return x @ W.T, {"W": W}
        if self.mode == "lora":
            h = x @ self.params["B"]
            return h @ self.params["A"].T, {"h": h}
        if self.mode == "gravity3d":
            W = V29.materialize_3d_screened_gravity_W(**self.params)
            return x @ W.T, {"W": W}
        if self.mode == "green_ridge_1d":
            y, x_anc = V29.elastic_green_ridge_linear_fwd(
                x, self.G_L, self.G_R, self.params["P"], self.params["g1"], self.params["g2"], include_ridge=True
            )
            return y, {"x_anc": x_anc}
        if self.mode == "chem3d_homeo":
            W, aux = V30.materialize_chem_morse_pauli_homeo_W(self.params, return_aux=True)
            return x @ W.T, {"W": W, "chem_aux": aux}
        if self.mode == "pdb_fold_static":
            return V30.chembio_pdb_allosteric_fwd(x, self.G_L, self.G_R, self.params, c_a=self.c_a)
        if self.mode == "lora_allosteric":
            p = self.params
            h_in = x @ p["V_in"]
            th_in = t.tanh(h_in @ p["U_in"].T)
            alpha_in = 1.0 + self.c_a * th_in
            sig_in = self.c_a * (1.0 - th_in * th_in)
            x_mod = alpha_in * x
            h_lora = x_mod @ p["B"]
            u_fold = h_lora @ p["A"].T
            h_out = x @ p["V_out"]
            th_out = t.tanh(h_out @ p["U_out"].T)
            alpha_out = 1.0 + self.c_a * th_out
            sig_out = self.c_a * (1.0 - th_out * th_out)
            return alpha_out * u_fold, {
                "x_mod": x_mod,
                "h_lora": h_lora,
                "u_fold": u_fold,
                "h_in": h_in,
                "alpha_in": alpha_in,
                "sig_in": sig_in,
                "h_out": h_out,
                "alpha_out": alpha_out,
                "sig_out": sig_out,
            }
        if self.mode == "pdb_fold_allosteric":
            return V30.chembio_pdb_allosteric_fwd(x, self.G_L, self.G_R, self.params, c_a=self.c_a)
        raise RuntimeError(self.mode)

    def bwd_x_and_intra_grads(
        self, dy: t.Tensor, x: t.Tensor, cache: dict, need_dx: bool = True, need_grads: bool = True
    ) -> tuple[t.Tensor | None, dict[str, t.Tensor]]:
        grads: dict[str, t.Tensor] = {}
        dy2 = dy.reshape(-1, self.d_out)
        x2 = x.reshape(-1, self.d_in)

        if self.mode == "dense":
            if need_grads:
                grads["W"] = dy2.T @ x2
            return (dy @ self.params["W"]) if need_dx else None, grads

        if self.mode == "lora":
            A, B = self.params["A"], self.params["B"]
            dy_A = dy @ A
            if need_grads:
                grads["A"] = dy2.T @ cache["h"].reshape(-1, self.r_lora)
                grads["B"] = x2.T @ dy_A.reshape(-1, self.r_lora)
            return (dy_A @ B.T) if need_dx else None, grads

        if self.mode == "gravity3d":
            if need_grads:
                grads = V29.grad_3d_screened_gravity_from_dW(dy2.T @ x2, **self.params)
            return (dy @ cache["W"]) if need_dx else None, grads

        if self.mode == "chem3d_homeo":
            if need_grads:
                grads = V30.grad_chem_morse_pauli_homeo_from_dW(dy2.T @ x2, self.params, aux=cache["chem_aux"])
            return (dy @ cache["W"]) if need_dx else None, grads

        if self.mode == "green_ridge_1d":
            dy_anc = dy @ self.G_L
            dx_rg, gg1, gg2 = V29.geodesic_ridge_bwd(
                dy, x, self.params["g1"], self.params["g2"], self.d_out, self.d_in, need_dx=need_dx
            )
            if need_grads:
                grads["P"] = dy_anc.reshape(-1, self.k_L).T @ cache["x_anc"].reshape(-1, self.k_R)
                grads["g1"] = gg1
                grads["g2"] = gg2
            dx = (((dy_anc @ self.params["P"]) @ self.G_R.T) + dx_rg) if need_dx else None
            return dx, grads

        if self.mode in ("pdb_fold_static", "pdb_fold_allosteric"):
            return V30.chembio_pdb_allosteric_bwd_intra(
                dy, x, self.G_L, self.G_R, self.params, cache, need_dx=need_dx, need_grads=need_grads
            )

        if self.mode == "lora_allosteric":
            p = self.params
            du = dy * cache["alpha_out"]
            ds_out = (dy * cache["u_fold"]) * cache["sig_out"]
            dh_out = ds_out @ p["U_out"]
            du_A = du @ p["A"]
            dx_mod = du_A @ p["B"].T
            ds_in = (dx_mod * x) * cache["sig_in"]
            dh_in = ds_in @ p["U_in"]
            if need_grads:
                grads["U_out"] = ds_out.reshape(-1, self.d_out).T @ cache["h_out"].reshape(-1, self.r_a)
                grads["V_out"] = x2.T @ dh_out.reshape(-1, self.r_a)
                grads["A"] = du.reshape(-1, self.d_out).T @ cache["h_lora"].reshape(-1, self.r_lora)
                grads["B"] = cache["x_mod"].reshape(-1, self.d_in).T @ du_A.reshape(-1, self.r_lora)
                grads["U_in"] = ds_in.reshape(-1, self.d_in).T @ cache["h_in"].reshape(-1, self.r_a)
                grads["V_in"] = x2.T @ dh_in.reshape(-1, self.r_a)
            dx = (dx_mod * cache["alpha_in"] + (dh_in @ p["V_in"].T) + (dh_out @ p["V_out"].T)) if need_dx else None
            return dx, grads

        raise RuntimeError(self.mode)

    def cross_grads_from_dW(self, dW_cross: t.Tensor) -> dict[str, t.Tensor]:
        """Projects cross-window `dW_cross` into parameter space for static full-input operators (`1, 2, 3, 5`)."""
        if self.mode == "dense":
            return {"W": dW_cross}
        if self.mode == "lora":
            A, B = self.params["A"], self.params["B"]
            return {"A": dW_cross @ B, "B": dW_cross.T @ A}
        if self.mode == "gravity3d":
            return V29.grad_3d_screened_gravity_from_dW(dW_cross, **self.params)
        if self.mode == "chem3d_homeo":
            return V30.grad_chem_morse_pauli_homeo_from_dW(dW_cross, self.params)
        raise RuntimeError(f"Mode {self.mode} uses matrix-free anchor/allosteric RTRL!")


# ======================================================================================
# 2. Shared Matrix-Free `0, 1, 4` H-Bond Ridge & Allosteric MWC Forward RTRL Kernels
# ======================================================================================
def advance_ek_ridge014_1d(
    GS_0: t.Tensor,
    cb: tuple,
    x_mod_full: t.Tensor,          # (B, W, d)
    alpha_out_full: t.Tensor | None,
    h_off: int,
    tK: t.Tensor,
    nK: t.Tensor,
    uK: t.Tensor,
    rot: t.Tensor | None,
    r_st: dict,
    device: t.device,
) -> tuple[t.Tensor, t.Tensor, t.Tensor]:
    """Exact `1D` `0, +1, +4` H-Bond Pitch Ridge Key RTRL (`0` `U_A` sketch variance, `0` `d x d` matrix!)."""
    (S_prev_all, Ka, _, ba, _, _, T_inv_all, U_err_all, _, _, _), (L_strict, _, lp1, le, lC) = cb
    ic = GS_0.is_complex()
    dt = GS_0.dtype
    B, Hs_c, _, W, dk = Ka.shape
    U_L = r_st["U_L"].to(dt)
    m_L = U_L.shape[2]
    GL = t.matmul(U_L, GS_0)
    GL_c = GL.conj() if ic else GL

    def _ro1(E: t.Tensor) -> t.Tensor:
        v = t.einsum("bhmj,bhamj->ha", GL_c, E)
        return (v.real if ic else v).reshape(Hs_c * dk)

    gg0 = _ro1(r_st["Ek_g0"])
    gg1 = _ro1(r_st["Ek_g1"])
    gg4 = _ro1(r_st["Ek_g4"])

    Ka_c = Ka.conj() if ic else Ka
    ba_row, ba_col = ba.unsqueeze(-2).to(dt), ba.unsqueeze(-1).to(dt)
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba_col) * Ka_c)
    eye_dk = t.eye(dk, device=device, dtype=dt)
    A_s = (lC * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)

    S_tk = t.matmul(U_L.unsqueeze(2), S_prev_all)
    U_tk = t.matmul(U_err_all, U_L.transpose(-1, -2).unsqueeze(2))
    P_k = (
        lp1.unsqueeze(-1) * S_tk.unsqueeze(3)
        + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs_c, 1, W, m_L * dk)).view(B, Hs_c, 1, W, m_L, dk)
    ).squeeze(2)
    R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs_c, 1, W, dk * dk)).view(B, Hs_c, 1, W, dk, dk)
    R_prop = (ba_col.unsqueeze(-1) * (le.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut)).squeeze(2)

    # Vectorized without `dk x dk` Psi: compute diagonal contraction `Om_diag[b, h, l, a, m_L, j] = sum_{a'} J_{a', a} Psi_{m_L, a', j}`!
    sa = (1.0 - tK * tK) / nK                                               # (B, Hs_c, W, dk_a)
    sl = slice(h_off * dk, (h_off + Hs_c) * dk)
    if alpha_out_full is not None:
        sa = sa * alpha_out_full[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3)

    uK_c = uK.to(dt)
    if ic and rot is not None:
        uK_p = uK_c * rot
        uK_m = uK_c * rot.conj()
        Psi_u = -(P_k * uK_p.unsqueeze(3)).sum(-1).unsqueeze(-1) * W_eff.squeeze(2).unsqueeze(3) + U_tk.squeeze(2).unsqueeze(-1) * t.matmul(uK_m.unsqueeze(3), R_prop)
        # Psi[b, h, l, m_L, a, j]:
        # Wait: at dk <= 32 (16 in A-1, 32 in A-2), `m_L * dk * dk` is tiny (`4*32*32 = 4096`), or even cleaner:
        Phi_p = -P_k.unsqueeze(-1) * W_eff.squeeze(2).unsqueeze(3).unsqueeze(3)
        Phi_m = U_tk.squeeze(2).unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(3)
        Psi = rot.unsqueeze(3).unsqueeze(-1) * Phi_p + rot.conj().unsqueeze(3).unsqueeze(-1) * Phi_m
        Om_mod = sa.unsqueeze(3).unsqueeze(-1).to(dt) * (Psi - Psi_u.unsqueeze(-2) * uK_c.unsqueeze(3).unsqueeze(-1))
    else:
        Phi_p = -P_k.unsqueeze(-1) * W_eff.squeeze(2).unsqueeze(3).unsqueeze(3)
        Phi_m = U_tk.squeeze(2).unsqueeze(-1).unsqueeze(-1) * R_prop.unsqueeze(3)
        Psi = Phi_p + Phi_m
        Om_mod = sa.unsqueeze(3).unsqueeze(-1).to(dt) * (Psi - (Psi * uK_c.unsqueeze(3).unsqueeze(-1)).sum(-2, keepdim=True) * uK_c.unsqueeze(3).unsqueeze(-1))

    xm1 = t.roll(x_mod_full, shifts=1, dims=-1)
    xm4 = t.roll(x_mod_full, shifts=4, dims=-1)
    x0_h = x_mod_full[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
    x1_h = xm1[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
    x4_h = xm4[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)

    r_st["Ek_g0"] = t.matmul(r_st["Ek_g0"].reshape(B, Hs_c, dk * m_L, dk), A_s).view(B, Hs_c, dk, m_L, dk) + t.einsum("bhla,bhlmaj->bhamj", x0_h, Om_mod)
    r_st["Ek_g1"] = t.matmul(r_st["Ek_g1"].reshape(B, Hs_c, dk * m_L, dk), A_s).view(B, Hs_c, dk, m_L, dk) + t.einsum("bhla,bhlmaj->bhamj", x1_h, Om_mod)
    r_st["Ek_g4"] = t.matmul(r_st["Ek_g4"].reshape(B, Hs_c, dk * m_L, dk), A_s).view(B, Hs_c, dk, m_L, dk) + t.einsum("bhla,bhlmaj->bhamj", x4_h, Om_mod)
    return gg0, gg1, gg4


def init_allosteric_side_traces(
    B: int, Hs_s: int, dk: int, d_in: int, m_L: int, m_A: int, op_k: ParameterizedMatrixR30, op_v: ParameterizedMatrixR30, dt: t.dtype, device: t.device
) -> dict[str, t.Tensor]:
    """Allocates Rank-Factored Dual-Sketched Allosteric RTRL traces for `6b`, `6c`, or `6d`."""
    ra = op_k.r_a
    d_tr: dict[str, t.Tensor] = {
        "Ek_Uout": t.zeros(B, Hs_s, m_L, m_A, ra, dk, device=device, dtype=dt),
        "Ek_Vout": t.zeros(B, Hs_s, m_L, d_in, ra, dk, device=device, dtype=dt),
        "Ek_Uin": t.zeros(B, Hs_s, m_L, d_in, ra, dk, device=device, dtype=dt),
        "Ek_Vin": t.zeros(B, Hs_s, m_L, d_in, ra, dk, device=device, dtype=dt),
        "Ev_Uout": t.zeros(B, Hs_s, dk, ra, dk, device=device, dtype=dt),
        "Ev_Vout": t.zeros(B, Hs_s, m_L, d_in, ra, dk, device=device, dtype=dt),
        "Ev_Uin": t.zeros(B, Hs_s, m_L, d_in, ra, dk, device=device, dtype=dt),
        "Ev_Vin": t.zeros(B, Hs_s, m_L, d_in, ra, dk, device=device, dtype=dt),
    }
    if op_k.mode == "lora_allosteric":
        rl = op_k.r_lora
        d_tr["Ek_A"] = t.zeros(B, Hs_s, m_L, m_A, rl, dk, device=device, dtype=dt)
        d_tr["Ek_B"] = t.zeros(B, Hs_s, m_L, d_in, rl, dk, device=device, dtype=dt)
        d_tr["Ev_A"] = t.zeros(B, Hs_s, dk, rl, dk, device=device, dtype=dt)
        d_tr["Ev_B"] = t.zeros(B, Hs_s, m_L, d_in, rl, dk, device=device, dtype=dt)
    else:
        # pdb_fold_allosteric (`6c`, `6d`)
        d_tr["Ek_P"] = t.zeros(B, Hs_s, m_L, m_A, op_k.k_R, dk, device=device, dtype=dt)
        d_tr["Ek_g0"] = t.zeros(B, Hs_s, dk, m_L, dk, device=device, dtype=dt)
        d_tr["Ek_g1"] = t.zeros(B, Hs_s, dk, m_L, dk, device=device, dtype=dt)
        d_tr["Ek_g4"] = t.zeros(B, Hs_s, dk, m_L, dk, device=device, dtype=dt)
        d_tr["Ev_P"] = t.zeros(B, Hs_s, dk, op_v.k_R, dk, device=device, dtype=dt)
        d_tr["Ev_g0"] = t.zeros(B, Hs_s, dk, dk, device=device, dtype=dt)
        d_tr["Ev_g1"] = t.zeros(B, Hs_s, dk, dk, device=device, dtype=dt)
        d_tr["Ev_g4"] = t.zeros(B, Hs_s, dk, dk, device=device, dtype=dt)
    return d_tr


def readout_and_advance_allosteric_key_val_rtrl_side(
    GS_0: t.Tensor,
    cb: tuple,
    x_raw: t.Tensor,               # (B, L, d_in) content input (xc or xn)
    c_k: dict,
    c_v: dict,
    op_k: ParameterizedMatrixR30,
    op_v: ParameterizedMatrixR30,
    h_off: int,
    tK: t.Tensor,
    nK: t.Tensor,
    uK: t.Tensor,
    rot: t.Tensor | None,
    dtV: t.Tensor | None,          # (B, Hs_s, L, dk) or None if V is linear
    r_st: dict,
    device: t.device,
) -> tuple[dict[str, t.Tensor], dict[str, t.Tensor]]:
    """
    FP64-verified Rank-Factored Dual-Sketched Cross-Window Readout & Advance for Allosteric MWC arms
    (`6b_Allosteric_Only_FlatLoRA_MWC`, `6c_ChemBio_R30_1B`, `6d_ShuffledPDB_Contact_Control`).
    Returns `(gWk_part_dict, gWv_part_dict)` for head slice `[h_off : h_off + Hs_s]`.
    """
    (S_prev_all, Ka, _, ba, _, _, T_inv_all, U_err_all, _, _, _), (L_strict, _, lp1, le, lC) = cb
    ic = GS_0.is_complex()
    dt = GS_0.dtype
    B, Hs_s, _, L, dk = Ka.shape
    d_in = x_raw.shape[-1]
    sl_out = slice(h_off * dk, (h_off + Hs_s) * dk)

    U_L_r = r_st["U_L"]            # (B, Hs_s, m_L, dk)
    U_A_r = r_st["U_A"]            # (B, Hs_s, m_A, dk)
    U_L = U_L_r.to(dt)
    m_L, m_A = U_L_r.shape[2], U_A_r.shape[2]
    GL_st = t.matmul(U_L, GS_0)    # (B, Hs_s, m_L, dk_j)
    GL_c = GL_st.conj() if ic else GL_st
    GS_c = GS_0.conj() if ic else GS_0

    def _ro_m(fmt: str, E: t.Tensor) -> t.Tensor:
        v = t.einsum(fmt, GL_c, E)
        return v.real if ic else v

    # --- A) CROSS-WINDOW READOUT FOR Wk & Wv ---
    gk_part: dict[str, t.Tensor] = {}
    gv_part: dict[str, t.Tensor] = {}
    ra = op_k.r_a

    Mk_Uo = _ro_m("bhmj,bhmrcj->bhrc", r_st["Ek_Uout"])
    gk_part["U_out_slice"] = t.einsum("bhra,bhrc->hac", U_A_r, Mk_Uo).reshape(Hs_s * dk, ra)
    gk_part["V_out"] = _ro_m("bhmj,bhmicj->ic", r_st["Ek_Vout"])
    gk_part["U_in"] = _ro_m("bhmj,bhmpcj->pc", r_st["Ek_Uin"])
    gk_part["V_in"] = _ro_m("bhmj,bhmicj->ic", r_st["Ek_Vin"])

    if ic:
        gv_part["U_out_slice"] = (GS_c.unsqueeze(-2) * r_st["Ev_Uout"]).real.sum((0, 4)).reshape(Hs_s * dk, ra)
    else:
        gv_part["U_out_slice"] = (GS_c.unsqueeze(-2) * r_st["Ev_Uout"]).sum((0, 4)).reshape(Hs_s * dk, ra)
    gv_part["V_out"] = _ro_m("bhmj,bhmicj->ic", r_st["Ev_Vout"])
    gv_part["U_in"] = _ro_m("bhmj,bhmpcj->pc", r_st["Ev_Uin"])
    gv_part["V_in"] = _ro_m("bhmj,bhmicj->ic", r_st["Ev_Vin"])

    if op_k.mode == "lora_allosteric":
        rl = op_k.r_lora
        Mk_A = _ro_m("bhmj,bhmrvj->bhrv", r_st["Ek_A"])
        gk_part["A_slice"] = t.einsum("bhra,bhrv->hav", U_A_r, Mk_A).reshape(Hs_s * dk, rl)
        gk_part["B"] = _ro_m("bhmj,bhmivj->iv", r_st["Ek_B"])
        if ic:
            gv_part["A_slice"] = (GS_c.unsqueeze(-2) * r_st["Ev_A"]).real.sum((0, 4)).reshape(Hs_s * dk, rl)
        else:
            gv_part["A_slice"] = (GS_c.unsqueeze(-2) * r_st["Ev_A"]).sum((0, 4)).reshape(Hs_s * dk, rl)
        gv_part["B"] = _ro_m("bhmj,bhmivj->iv", r_st["Ev_B"])
    else:
        GL_k_slice = op_k.G_L[sl_out].view(Hs_s, dk, op_k.k_L)
        UG_Lk = t.einsum("bhra,hau->bhru", U_A_r, GL_k_slice)                # (B, Hs_s, m_A, k_L)
        Mk_P = _ro_m("bhmj,bhmrvj->bhrv", r_st["Ek_P"])
        gk_part["P"] = t.einsum("bhru,bhrv->uv", UG_Lk, Mk_P)

        GL_v_slice = op_v.G_L[sl_out]                                        # (Hs_s * dk, k_L)
        if ic:
            Mv_P = t.einsum("bhaj,bhavj->hav", GS_c, r_st["Ev_P"]).real.reshape(Hs_s * dk, op_v.k_R)
            gv_part["g0_slice"] = (GS_c * r_st["Ev_g0"]).real.sum((0, -1)).reshape(Hs_s * dk)
            gv_part["g1_slice"] = (GS_c * r_st["Ev_g1"]).real.sum((0, -1)).reshape(Hs_s * dk)
            gv_part["g4_slice"] = (GS_c * r_st["Ev_g4"]).real.sum((0, -1)).reshape(Hs_s * dk)
        else:
            Mv_P = t.einsum("bhaj,bhavj->hav", GS_c, r_st["Ev_P"]).reshape(Hs_s * dk, op_v.k_R)
            gv_part["g0_slice"] = (GS_c * r_st["Ev_g0"]).sum((0, -1)).reshape(Hs_s * dk)
            gv_part["g1_slice"] = (GS_c * r_st["Ev_g1"]).sum((0, -1)).reshape(Hs_s * dk)
            gv_part["g4_slice"] = (GS_c * r_st["Ev_g4"]).sum((0, -1)).reshape(Hs_s * dk)
        gv_part["P"] = GL_v_slice.T @ Mv_P

        # Advance & readout 1D 0,1,4 Key ridge traces:
        gg0_k, gg1_k, gg4_k = advance_ek_ridge014_1d(
            GS_0, cb, c_k["x_mod"], c_k["alpha_out"], h_off, tK, nK, uK, rot, r_st, device
        )
        gk_part["g0_slice"] = gg0_k
        gk_part["g1_slice"] = gg1_k
        gk_part["g4_slice"] = gg4_k

    # --- B) WINDOW PROPAGATORS ---
    Ka_c = Ka.conj() if ic else Ka
    ba_row, ba_col = ba.unsqueeze(-2).to(dt), ba.unsqueeze(-1).to(dt)
    W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba_col) * Ka_c)      # (B, Hs_s, 1, L, dk_j)
    eye_dk = t.eye(dk, device=device, dtype=dt)
    A_suf = (lC * eye_dk.view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)
    W_eff_s = W_eff.squeeze(2)                                               # (B, Hs_s, L, dk_j)

    S_tk = t.matmul(U_L.unsqueeze(2), S_prev_all)
    U_tk = t.matmul(U_err_all, U_L.transpose(-1, -2).unsqueeze(2)).squeeze(2)
    P_seq = (
        lp1.unsqueeze(-1) * S_tk.unsqueeze(3)
        + t.matmul(L_strict * ba_row, (U_tk.unsqueeze(2).unsqueeze(-1) * Ka_c.unsqueeze(-2)).reshape(B, Hs_s, 1, L, m_L * dk)).view(B, Hs_s, 1, L, m_L, dk)
    ).squeeze(2)
    R_fut = t.matmul(L_strict.transpose(-1, -2), (Ka.unsqueeze(-1) * W_eff.unsqueeze(-2)).reshape(B, Hs_s, 1, L, dk * dk)).view(B, Hs_s, 1, L, dk, dk)
    R_prop = (ba_col.unsqueeze(-1) * (le.unsqueeze(-1) * eye_dk.view(1, 1, 1, 1, dk, dk) - R_fut)).squeeze(2)

    def _dual_om_from_v(v_in: t.Tensor) -> t.Tensor:
        w = (v_in - (v_in * uK.unsqueeze(3)).sum(-1, keepdim=True) * uK.unsqueeze(3)).to(dt)
        wp = (w * rot.unsqueeze(3)) if (ic and rot is not None) else w
        wm = (w * rot.conj().unsqueeze(3)) if (ic and rot is not None) else w
        Cp = t.matmul(P_seq, wp.transpose(-1, -2))
        Cm = t.matmul(wm, R_prop)
        return (-Cp.unsqueeze(-1) * W_eff_s.unsqueeze(3).unsqueeze(4)) + (U_tk.unsqueeze(-1).unsqueeze(-1) * Cm.unsqueeze(3))

    def _prop(E_p: t.Tensor, dE: t.Tensor) -> t.Tensor:
        sh = E_p.shape
        return t.matmul(E_p.reshape(B, Hs_s, -1, dk), A_suf).view(sh) + dE

    x_c = x_raw.to(dt)

    # --- C) KEY ALLOSTERIC TRACE ADVANCE (`Wk`) ---
    sa = (1.0 - tK * tK) / nK
    aout_k_h = c_k["alpha_out"][:, :, sl_out].view(B, L, Hs_s, dk).permute(0, 2, 1, 3)
    gam_k_h = (c_k["u_fold"][:, :, sl_out] * c_k["sig_out"][:, :, sl_out]).view(B, L, Hs_s, dk).permute(0, 2, 1, 3)

    Om_k_mod = _dual_om_from_v(U_A_r.unsqueeze(2) * (sa * aout_k_h).unsqueeze(3))   # (B,Hs,L,m_L,m_A,dk)
    Om_k_so = _dual_om_from_v(U_A_r.unsqueeze(2) * (sa * gam_k_h).unsqueeze(3))

    Uok_h = op_k.params["U_out"][sl_out].view(Hs_s, dk, ra).permute(0, 2, 1)        # (Hs_s, r_a, dk)
    Om_k_vo = _dual_om_from_v(Uok_h.unsqueeze(0).unsqueeze(2) * (sa * gam_k_h).unsqueeze(3))

    r_st["Ek_Uout"] = _prop(r_st["Ek_Uout"], t.einsum("bhlmrj,blc->bhmrcj", Om_k_so, c_k["h_out"].to(dt)))
    r_st["Ek_Vout"] = _prop(r_st["Ek_Vout"], t.einsum("bli,bhlmcj->bhmicj", x_c, Om_k_vo))

    if op_k.mode == "lora_allosteric":
        Ak_h = op_k.params["A"][sl_out].view(Hs_s, dk, op_k.r_lora)
        UA_Ak = t.einsum("bhra,hav->bhrv", U_A_r, Ak_h)                             # (B, Hs_s, m_A, r_l)
        UW_k = t.matmul(UA_Ak, op_k.params["B"].T).to(dt)                           # (B, Hs_s, m_A, d_in)
        r_st["Ek_A"] = _prop(r_st["Ek_A"], t.einsum("bhlmrj,blv->bhmrvj", Om_k_mod, c_k["h_lora"].to(dt)))
        Om_k_B = t.einsum("bhlmrj,bhrv->bhlmvj", Om_k_mod, UA_Ak.to(dt))
        r_st["Ek_B"] = _prop(r_st["Ek_B"], t.einsum("bli,bhlmvj->bhmivj", c_k["x_mod"].to(dt), Om_k_B))
    else:
        r_st["Ek_P"] = _prop(r_st["Ek_P"], t.einsum("bhlmrj,blv->bhmrvj", Om_k_mod, c_k["x_anc"].to(dt)))
        UW_k_f = t.matmul(UG_Lk, op_k.params["P"]) @ op_k.G_R.T                     # (B, Hs_s, m_A, d_in)
        g0_kh = op_k.params["g0"][sl_out].view(Hs_s, dk)
        g1_kh = op_k.params["g1"][sl_out].view(Hs_s, dk)
        g4_kh = op_k.params["g4"][sl_out].view(Hs_s, dk)
        for hi in range(Hs_s):
            o_idx = t.arange((h_off + hi) * dk, (h_off + hi + 1) * dk, device=device)
            UW_k_f[:, hi].index_add_(-1, o_idx % d_in, U_A_r[:, hi] * g0_kh[hi].view(1, 1, dk))
            UW_k_f[:, hi].index_add_(-1, (o_idx - 1) % d_in, U_A_r[:, hi] * g1_kh[hi].view(1, 1, dk))
            UW_k_f[:, hi].index_add_(-1, (o_idx - 4) % d_in, U_A_r[:, hi] * g4_kh[hi].view(1, 1, dk))
        UW_k = UW_k_f.to(dt)

    xsig_k = (x_raw * c_k["sig_in"]).to(dt)                                         # (B, L, d_in)
    # Fast contraction over L=64 first:
    Q_uin_k = (xsig_k.unsqueeze(-1) * c_k["h_in"].to(dt).unsqueeze(2))              # (B, L, d_in, r_a)
    C_uin_k = t.einsum("blpc,bhlmrj->bhpcmrj", Q_uin_k, Om_k_mod)
    r_st["Ek_Uin"] = _prop(r_st["Ek_Uin"], t.einsum("bhpcmrj,bhrp->bhmpcj", C_uin_k, UW_k))

    M_vin_k = t.einsum("bhrp,blp,pc->bhlrc", UW_k, xsig_k, op_k.params["U_in"].to(dt))
    Om_vin_k = t.einsum("bhlmrj,bhlrc->bhlmcj", Om_k_mod, M_vin_k)
    r_st["Ek_Vin"] = _prop(r_st["Ek_Vin"], t.einsum("bli,bhlmcj->bhmicj", x_c, Om_vin_k))

    # --- D) VALUE ALLOSTERIC TRACE ADVANCE (`Wv`) ---
    dtV_f = dtV if dtV is not None else t.ones((B, Hs_s, L, dk), device=device, dtype=x_raw.dtype)
    aout_v_h = c_v["alpha_out"][:, :, sl_out].view(B, L, Hs_s, dk).permute(0, 2, 1, 3)
    gam_v_h = (c_v["u_fold"][:, :, sl_out] * c_v["sig_out"][:, :, sl_out]).view(B, L, Hs_s, dk).permute(0, 2, 1, 3)

    Om_v_diag = dtV_f.to(dt).unsqueeze(-1) * W_eff_s.unsqueeze(-2)                  # (B, Hs_s, L, dk_a, dk_j)
    Om_v_mod_diag = Om_v_diag * aout_v_h.to(dt).unsqueeze(-1)
    r_st["Ev_Uout"] = _prop(
        r_st["Ev_Uout"], t.einsum("bhlaj,blc->bhacj", Om_v_diag * gam_v_h.to(dt).unsqueeze(-1), c_v["h_out"].to(dt))
    )

    wL_v_mod = (U_L_r.unsqueeze(2) * (dtV_f * aout_v_h).unsqueeze(3)).to(dt)        # (B, Hs_s, L, m_L, dk_a)
    wL_v_so = (U_L_r.unsqueeze(2) * (dtV_f * gam_v_h).unsqueeze(3)).to(dt)
    Uov_h = op_v.params["U_out"][sl_out].view(Hs_s, dk, ra).to(dt)
    c_Vo = t.einsum("bhlma,hac->bhlmc", wL_v_so, Uov_h)
    r_st["Ev_Vout"] = _prop(r_st["Ev_Vout"], t.einsum("bli,bhlmc,bhlj->bhmicj", x_c, c_Vo, W_eff_s))

    if op_v.mode == "lora_allosteric":
        r_st["Ev_A"] = _prop(r_st["Ev_A"], t.einsum("bhlaj,blv->bhavj", Om_v_mod_diag, c_v["h_lora"].to(dt)))
        Av_h = op_v.params["A"][sl_out].view(Hs_s, dk, op_v.r_lora).to(dt)
        c_Bv = t.einsum("bhlma,hav->bhlmv", wL_v_mod, Av_h)
        r_st["Ev_B"] = _prop(r_st["Ev_B"], t.einsum("bli,bhlmv,bhlj->bhmivj", c_v["x_mod"].to(dt), c_Bv, W_eff_s))
        Xi_Lv = t.einsum("bhlmv,pv->bhlmp", c_Bv, op_v.params["B"].to(dt))          # (B, Hs_s, L, m_L, d_in)
    else:
        r_st["Ev_P"] = _prop(r_st["Ev_P"], t.einsum("bhlaj,blv->bhavj", Om_v_mod_diag, c_v["x_anc"].to(dt)))
        xm0 = c_v["x_mod"]
        xm1 = t.roll(xm0, shifts=1, dims=-1)
        xm4 = t.roll(xm0, shifts=4, dims=-1)
        x0_v = xm0[:, :, sl_out].view(B, L, Hs_s, dk).permute(0, 2, 1, 3).to(dt)
        x1_v = xm1[:, :, sl_out].view(B, L, Hs_s, dk).permute(0, 2, 1, 3).to(dt)
        x4_v = xm4[:, :, sl_out].view(B, L, Hs_s, dk).permute(0, 2, 1, 3).to(dt)
        r_st["Ev_g0"] = t.matmul(r_st["Ev_g0"], A_suf) + (x0_v.unsqueeze(-1) * Om_v_mod_diag).sum(dim=2)
        r_st["Ev_g1"] = t.matmul(r_st["Ev_g1"], A_suf) + (x1_v.unsqueeze(-1) * Om_v_mod_diag).sum(dim=2)
        r_st["Ev_g4"] = t.matmul(r_st["Ev_g4"], A_suf) + (x4_v.unsqueeze(-1) * Om_v_mod_diag).sum(dim=2)

        GLv_h = op_v.G_L[sl_out].view(Hs_s, dk, op_v.k_L).to(dt)
        c_Uv = t.einsum("bhlma,hau->bhlmu", wL_v_mod, GLv_h)
        Xi_Lv = t.einsum("bhlmu,uv,pv->bhlmp", c_Uv, op_v.params["P"].to(dt), op_v.G_R.to(dt))
        g0_vh = op_v.params["g0"][sl_out].view(Hs_s, dk).to(dt)
        g1_vh = op_v.params["g1"][sl_out].view(Hs_s, dk).to(dt)
        g4_vh = op_v.params["g4"][sl_out].view(Hs_s, dk).to(dt)
        for hi in range(Hs_s):
            o_idx = t.arange((h_off + hi) * dk, (h_off + hi + 1) * dk, device=device)
            Xi_Lv[:, hi].index_add_(-1, o_idx % d_in, wL_v_mod[:, hi] * g0_vh[hi].view(1, 1, 1, dk))
            Xi_Lv[:, hi].index_add_(-1, (o_idx - 1) % d_in, wL_v_mod[:, hi] * g1_vh[hi].view(1, 1, 1, dk))
            Xi_Lv[:, hi].index_add_(-1, (o_idx - 4) % d_in, wL_v_mod[:, hi] * g4_vh[hi].view(1, 1, 1, dk))

    xsig_v = (x_raw * c_v["sig_in"]).to(dt)
    D_sin_v = Xi_Lv * xsig_v.unsqueeze(1).unsqueeze(3)                              # (B, Hs_s, L, m_L, d_in)
    r_st["Ev_Uin"] = _prop(r_st["Ev_Uin"], t.einsum("bhlmp,blc,bhlj->bhmpcj", D_sin_v, c_v["h_in"].to(dt), W_eff_s))
    D_hin_v = t.einsum("bhlmp,pc->bhlmc", D_sin_v, op_v.params["U_in"].to(dt))
    r_st["Ev_Vin"] = _prop(r_st["Ev_Vin"], t.einsum("bli,bhlmc,bhlj->bhmicj", x_c, D_hin_v, W_eff_s))

    return gk_part, gv_part


def accumulate_allosteric_cross_grads_(
    g_Wk: dict[str, t.Tensor],
    g_Wv: dict[str, t.Tensor],
    gk_re: dict[str, t.Tensor],
    gk_cp: dict[str, t.Tensor],
    gv_re: dict[str, t.Tensor],
    gv_cp: dict[str, t.Tensor],
    mode: str,
) -> None:
    """Combines real-head and complex-head cross-window allosteric RTRL readouts into `(g_Wk, g_Wv)`."""
    for g_dst, p_re, p_cp in ((g_Wk, gk_re, gk_cp), (g_Wv, gv_re, gv_cp)):
        g_dst["U_out"].add_(t.cat([p_re["U_out_slice"], p_cp["U_out_slice"]], dim=0))
        g_dst["V_out"].add_(p_re["V_out"] + p_cp["V_out"])
        g_dst["U_in"].add_(p_re["U_in"] + p_cp["U_in"])
        g_dst["V_in"].add_(p_re["V_in"] + p_cp["V_in"])
        if mode == "lora_allosteric":
            g_dst["A"].add_(t.cat([p_re["A_slice"], p_cp["A_slice"]], dim=0))
            g_dst["B"].add_(p_re["B"] + p_cp["B"])
        else:
            g_dst["P"].add_(p_re["P"] + p_cp["P"])
            g_dst["g0"].add_(t.cat([p_re["g0_slice"], p_cp["g0_slice"]], dim=0))
            g_dst["g1"].add_(t.cat([p_re["g1_slice"], p_cp["g1_slice"]], dim=0))
            g_dst["g4"].add_(t.cat([p_re["g4_slice"], p_cp["g4_slice"]], dim=0))


# ======================================================================================
# 3. Experiment A-1: `Regime II-RankStress` (`d=64`, Real `1UBQ` 3D Fold Scaffold)
# ======================================================================================
class SongRyeonR30RankStressCell:
    """
    `0%`-Autograd Event-Clocked Complex WY Fast-Weight Cell (`d_x = 64, H = 4, dk = 16 -> d = 64`)
    comparing all 9 `R30` arms under 100% identical `GateSeparatedSubtractiveAdapter`, WY dynamics,
    and calibrated AdamW!
    """

    def __init__(self, arm: str, d_x: int, n_cls: int, seed: int, device: t.device):
        self.arm = arm
        self.d_x = d_x
        self.n_cls = n_cls
        self.device = device
        self.H, self.h_re, self.h_cp, self.dk = 4, 2, 2, 16
        self.d = self.H * self.dk
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 0.40 * math.pi
        self.base_lr = 4.8e-3
        self.content_wd = 0.03

        self.adapter = V28.GateSeparatedSubtractiveAdapter(d_x, device=device, dtype=t.float32)
        sx = 1.0 / math.sqrt(float(d_x))
        sd = math.sqrt(float(self.dk) / 8.0) / math.sqrt(float(self.d))

        self.Wq_op = ParameterizedMatrixR30(arm, self.d, d_x, seed + 101, device, t.float32, target_std=sx, pdb_code="1UBQ")
        self.Wk_op = ParameterizedMatrixR30(arm, self.d, d_x, seed + 202, device, t.float32, target_std=sx, pdb_code="1UBQ")
        self.Wv_op = ParameterizedMatrixR30(arm, self.d, d_x, seed + 303, device, t.float32, target_std=1.20 * sx, pdb_code="1UBQ")

        g = t.Generator(device="cpu").manual_seed(seed + 404)
        Wb_i = (t.randn(self.H, d_x, generator=g) * (0.25 * sx)).to(device)
        Wb_i[:, -1] = 5.8
        bb_i = t.tensor([-10.5, -11.8, -10.5, -11.8], dtype=t.float32, device=device)
        self.aux_params = {
            "Wbeta": Wb_i,
            "bbeta": bb_i,
            "Wphs": (t.randn(self.d_cp, d_x, generator=g) * (0.35 * sx)).to(device),
            "Wo": (t.randn(n_cls, self.d, generator=g) * sd).to(device),
            "bo": t.zeros(n_cls, device=device),
        }
        self.nu_re = t.tensor([-0.06, -0.005], dtype=t.float32, device=device)
        self.nu_cp = t.complex(t.tensor([-0.05, -0.005], device=device), t.tensor([0.12, -0.03], device=device))

        self.opt_entries: list[tuple[str, t.Tensor, float, bool]] = []
        for pfx, op in (("Wq", self.Wq_op), ("Wk", self.Wk_op), ("Wv", self.Wv_op)):
            for k_p, ten in op.params.items():
                self.opt_entries.append((f"{pfx}.{k_p}", ten, self.base_lr * op.lr_multiplier(k_p), op.apply_wd[k_p]))
        for k_a, ten in self.aux_params.items():
            self.opt_entries.append((k_a, ten, self.base_lr, k_a in ("Wphs", "Wo")))

        self.m_opt = {name: t.zeros_like(ten) for name, ten, _, _ in self.opt_entries}
        self.v_opt = {name: t.zeros_like(ten) for name, ten, _, _ in self.opt_entries}
        self.step_num = 0

    def param_summary(self) -> dict:
        qkv_p = self.Wq_op.num_params() + self.Wk_op.num_params() + self.Wv_op.num_params()
        aux_p = sum(v.numel() for v in self.aux_params.values())
        return {
            "per_qkv_matrix_params": self.Wk_op.num_params(),
            "compressed_qkv_total_params": qkv_p,
            "qkv_compression_ratio_x": round(12288.0 / float(qkv_p), 3),
            "shared_aux_params": aux_p,
            "total_trainable_params": qkv_p + aux_p,
        }

    def init_state(self, B: int) -> dict:
        g_re = t.Generator(device="cpu").manual_seed(9301)
        g_cp = t.Generator(device="cpu").manual_seed(9402)
        m_L, m_A, m_g = self.dk, self.dk, 8
        UL_re, UA_re = V28.sample_dual_hadamard_sketches(B, self.h_re, self.dk, m_L, m_A, self.device, t.float32, g_re)
        UL_cp, UA_cp = V28.sample_dual_hadamard_sketches(B, self.h_cp, self.dk, m_L, m_A, self.device, t.float32, g_cp)
        Ug_re = V27.sample_scaled_hadamard_sketch(B, self.h_re, self.dk, m_g, self.device, t.float32)
        Ug_cp = V27.sample_scaled_hadamard_sketch(B, self.h_cp, self.dk, m_g, self.device, t.float32)

        mode = self.Wk_op.mode
        is_static_anc = mode in ("green_ridge_1d", "pdb_fold_static")
        is_allo = mode in ("lora_allosteric", "pdb_fold_allosteric")
        feat_k = self.Wk_op.k_R if is_static_anc else self.d_x
        feat_v = self.Wv_op.k_R if is_static_anc else self.d_x

        st = {
            "mode": mode,
            "is_static_anc": is_static_anc,
            "is_allo": is_allo,
            "S_re": t.zeros(B, self.h_re, self.dk, self.dk, device=self.device),
            "S_cp": t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64),
            "rtrl_re": {
                "Z": None,
                "Ev_diag": None if is_allo else t.zeros(B, self.h_re, self.dk, feat_v, self.dk, device=self.device),
                "U_L": UL_re,
                "U_A": UA_re,
                "U_g": Ug_re,
                "Ek": t.zeros(B, self.h_re, m_L, m_A, 1 if is_allo else feat_k, self.dk, device=self.device),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_re, m_g, self.d_x, self.dk, device=self.device),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device),
            },
            "rtrl_cp": {
                "Z": None,
                "Ev_diag": None if is_allo else t.zeros(B, self.h_cp, self.dk, feat_v, self.dk, device=self.device, dtype=t.complex64),
                "U_L": UL_cp,
                "U_A": UA_cp,
                "U_g": Ug_cp,
                "Ek": t.zeros(B, self.h_cp, m_L, m_A, 1 if is_allo else feat_k, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": t.zeros(B, self.h_cp, m_L, m_A, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "EWb": t.zeros(B, self.h_cp, m_g, self.d_x, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
            },
        }
        if mode == "green_ridge_1d":
            for side, Hs_s, dt in (("rtrl_re", self.h_re, t.float32), ("rtrl_cp", self.h_cp, t.complex64)):
                st[side]["Ev_g1"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ev_g2"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g1"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g2"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
        elif mode == "pdb_fold_static":
            for side, Hs_s, dt in (("rtrl_re", self.h_re, t.float32), ("rtrl_cp", self.h_cp, t.complex64)):
                st[side]["Ev_g0"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ev_g1"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ev_g4"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g0"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g1"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                st[side]["Ek_g4"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
        elif is_allo:
            st["rtrl_re"].update(init_allosteric_side_traces(B, self.h_re, self.dk, self.d_x, m_L, m_A, self.Wk_op, self.Wv_op, t.float32, self.device))
            st["rtrl_cp"].update(init_allosteric_side_traces(B, self.h_cp, self.dk, self.d_x, m_L, m_A, self.Wk_op, self.Wv_op, t.complex64, self.device))
        return st

    def _advance_ev_static(
        self, GS_0: t.Tensor, cb: tuple, x_feat_v: t.Tensor, xc_full: t.Tensor, h_off: int, tV_s: t.Tensor, r_st: dict, mode: str
    ):
        (_, Ka, _, ba, _, _, T_inv_all, _, _, _, _), (_, _, lp1, le, lC) = cb
        ic = GS_0.is_complex()
        dt = GS_0.dtype
        B, Hs_c, _, W, dk = Ka.shape
        fd = x_feat_v.shape[-1]

        Ev_p = r_st["Ev_diag"]
        gWv_feat = t.einsum("bhaj,bhapj->hap", GS_0.conj(), Ev_p).real if ic else t.einsum("bhaj,bhapj->hap", GS_0, Ev_p)

        Ka_c = Ka.conj() if ic else Ka
        W_eff = t.matmul(T_inv_all.transpose(-1, -2), (le * ba.unsqueeze(-1).to(dt)) * Ka_c)
        A_s = (lC * t.eye(dk, device=self.device, dtype=dt).view(1, 1, 1, dk, dk) - t.matmul((lp1 * Ka).transpose(-1, -2), W_eff)).squeeze(2)
        dtV = (1.0 - tV_s * tV_s).to(dt)
        Om_v = dtV.unsqueeze(-1) * W_eff.reshape(B, Hs_c, W, dk).unsqueeze(-2)

        if ic:
            Om_r = t.view_as_real(Om_v.reshape(B, Hs_c, W, dk * dk)).permute(0, 2, 1, 3, 4).reshape(B, W, Hs_c * dk * dk * 2)
            dEv = t.view_as_complex(t.bmm(x_feat_v.transpose(1, 2), Om_r).view(B, fd, Hs_c, dk, dk, 2).permute(0, 2, 3, 1, 4, 5).contiguous())
        else:
            Om_f = Om_v.reshape(B, Hs_c, W, dk * dk).permute(0, 2, 1, 3).reshape(B, W, Hs_c * dk * dk)
            dEv = t.bmm(x_feat_v.transpose(1, 2), Om_f).view(B, fd, Hs_c, dk, dk).permute(0, 2, 3, 1, 4).contiguous()
        r_st["Ev_diag"] = t.matmul(Ev_p.reshape(B, Hs_c, dk * fd, dk), A_s).view(B, Hs_c, dk, fd, dk) + dEv

        rg_out = {}
        sl = slice(h_off * dk, (h_off + Hs_c) * dk)
        if mode == "green_ridge_1d":
            GS_c = GS_0.conj() if ic else GS_0
            rg_out["g1"] = (GS_c * r_st["Ev_g1"]).real.sum((0, -1)).reshape(Hs_c * dk) if ic else (GS_c * r_st["Ev_g1"]).sum((0, -1)).reshape(Hs_c * dk)
            rg_out["g2"] = (GS_c * r_st["Ev_g2"]).real.sum((0, -1)).reshape(Hs_c * dk) if ic else (GS_c * r_st["Ev_g2"]).sum((0, -1)).reshape(Hs_c * dk)
            xc_r1 = t.roll(xc_full, shifts=1, dims=-1)
            x1_h = xc_full[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
            x2_h = xc_r1[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
            r_st["Ev_g1"] = t.matmul(r_st["Ev_g1"], A_s) + (x1_h.unsqueeze(-1) * Om_v).sum(dim=2)
            r_st["Ev_g2"] = t.matmul(r_st["Ev_g2"], A_s) + (x2_h.unsqueeze(-1) * Om_v).sum(dim=2)
        elif mode == "pdb_fold_static":
            GS_c = GS_0.conj() if ic else GS_0
            for nm in ("g0", "g1", "g4"):
                rg_out[nm] = (GS_c * r_st[f"Ev_{nm}"]).real.sum((0, -1)).reshape(Hs_c * dk) if ic else (GS_c * r_st[f"Ev_{nm}"]).sum((0, -1)).reshape(Hs_c * dk)
            xc_r1 = t.roll(xc_full, shifts=1, dims=-1)
            xc_r4 = t.roll(xc_full, shifts=4, dims=-1)
            x0_h = xc_full[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
            x1_h = xc_r1[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
            x4_h = xc_r4[:, :, sl].view(B, W, Hs_c, dk).permute(0, 2, 1, 3).to(dt)
            r_st["Ev_g0"] = t.matmul(r_st["Ev_g0"], A_s) + (x0_h.unsqueeze(-1) * Om_v).sum(dim=2)
            r_st["Ev_g1"] = t.matmul(r_st["Ev_g1"], A_s) + (x1_h.unsqueeze(-1) * Om_v).sum(dim=2)
            r_st["Ev_g4"] = t.matmul(r_st["Ev_g4"], A_s) + (x4_h.unsqueeze(-1) * Om_v).sum(dim=2)
        return gWv_feat, rg_out

    def step_window(self, xw_in: t.Tensor, yw: t.Tensor, st: dict, train: bool = True) -> tuple[list[bool], float]:
        assert not t.is_grad_enabled()
        xc = self.adapter.adapt_window(xw_in, update_ema=True)
        B, W, _ = xc.shape
        C = 64
        ap = self.aux_params

        Qr_lin, c_q = self.Wq_op.fwd(xc)
        Kr_lin, c_k = self.Wk_op.fwd(xc)
        Vr_lin, c_v = self.Wv_op.fwd(xc)

        Qr = Qr_lin.view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = Kr_lin.view(B, W, self.H, self.dk).permute(0, 2, 1, 3)
        tV = t.tanh(Vr_lin.view(B, W, self.H, self.dk).permute(0, 2, 1, 3))
        beta = t.sigmoid(xw_in @ ap["Wbeta"].T + ap["bbeta"]).permute(0, 2, 1)

        th_phs = t.tanh((xc @ ap["Wphs"].T).view(B, W, self.h_cp, self.dk).permute(0, 2, 1, 3))
        phs = self.phi_bound * th_phs
        dphi_dz = self.phi_bound * (1.0 - th_phs * th_phs)
        rot = t.polar(t.ones_like(phs), phs)

        tQ_re = t.tanh(Qr[:, : self.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
        tK_re = t.tanh(Kr[:, : self.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
        tV_re = tV[:, : self.h_re]

        tQ_cp = t.tanh(Qr[:, self.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
        tK_cp = t.tanh(Kr[:, self.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
        Q_cp = uQ_cp.to(t.complex64) * rot
        K_cp = uK_cp.to(t.complex64) * rot
        tV_cp = tV[:, self.h_re :]

        b_re, b_cp = beta[:, : self.h_re], beta[:, self.h_re :]
        if train:
            R_re, st["S_re"], cb_re = V27.causal_wy_event_clocked_fwd(K_re, tV_re, Q_re, b_re, b_re, self.nu_re, st["S_re"], C, return_cache=True)
            Z_cp, st["S_cp"], cb_cp = V27.causal_wy_event_clocked_fwd(K_cp, tV_cp.to(t.complex64), Q_cp, b_cp, b_cp, self.nu_cp, st["S_cp"], C, return_cache=True)
        else:
            R_re, st["S_re"] = V27.causal_wy_event_clocked_fwd(K_re, tV_re, Q_re, b_re, b_re, self.nu_re, st["S_re"], C, return_cache=False)
            Z_cp, st["S_cp"] = V27.causal_wy_event_clocked_fwd(K_cp, tV_cp.to(t.complex64), Q_cp, b_cp, b_cp, self.nu_cp, st["S_cp"], C, return_cache=False)

        R_mix = t.cat([R_re, Z_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
        logits = R_mix @ ap["Wo"].T + ap["bo"]

        valid = (yw >= 0)
        hits, loss_val = [], 0.0
        if valid.any():
            lv = logits[valid]; yv = yw[valid]
            hits = (lv.argmax(dim=-1) == yv).tolist()
            loss_val = float(F.cross_entropy(lv, yv))
        if not train:
            return hits, loss_val

        dlogits = t.zeros_like(logits)
        if valid.any():
            n_v = float(valid.sum().clamp_min(1))
            probs = F.softmax(logits[valid], dim=-1)
            probs.scatter_add_(-1, yw[valid].unsqueeze(-1), t.full((int(valid.sum()), 1), -1.0, device=self.device))
            dlogits[valid] = probs / n_v

        g_Wo = dlogits.reshape(-1, self.n_cls).T @ R_mix.reshape(-1, self.d)
        g_bo = dlogits.reshape(-1, self.n_cls).sum(0)
        dR_mix = (dlogits @ ap["Wo"]).view(B, W, self.H, self.dk).permute(0, 2, 1, 3)

        mode = st["mode"]
        is_static_anc = st["is_static_anc"]
        is_allo = st["is_allo"]

        if is_allo:
            x_dummy = t.zeros((B, W, 1), device=self.device, dtype=xc.dtype)
            x_feat_k = x_dummy
        elif is_static_anc:
            x_feat_k = c_k["x_anc"]
        else:
            x_feat_k = xc

        intra_re, cross_re = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
            dR_mix[:, : self.h_re], cb_re, x_feat_k, tK_re, nK_re, K_re, None, None,
            st["rtrl_re"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, xn_phs=xc,
        )
        intra_cp, cross_cp = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
            dR_mix[:, self.h_re :].to(t.complex64), cb_cp, x_feat_k, tK_cp, nK_cp, uK_cp, rot, dphi_dz,
            st["rtrl_cp"], coupled_clock=True, chunk_size=C, xn_gate=xw_in, xn_phs=xc,
        )
        gWphs_cr = cross_cp["gWphs"]

        if is_allo:
            dtV_re = 1.0 - tV_re * tV_re
            dtV_cp = 1.0 - tV_cp * tV_cp
            gk_re, gv_re = readout_and_advance_allosteric_key_val_rtrl_side(
                intra_re["GS_0"], cb_re, xc, c_k, c_v, self.Wk_op, self.Wv_op, 0, tK_re, nK_re, K_re, None, dtV_re, st["rtrl_re"], self.device
            )
            gk_cp, gv_cp = readout_and_advance_allosteric_key_val_rtrl_side(
                intra_cp["GS_0"], cb_cp, xc, c_k, c_v, self.Wk_op, self.Wv_op, self.h_re, tK_cp, nK_cp, uK_cp, rot, dtV_cp, st["rtrl_cp"], self.device
            )
        else:
            if mode == "green_ridge_1d":
                gg1_k_re, gg2_k_re = A29.advance_ek_ridge_1d_shared(intra_re["GS_0"], cb_re, xc, 0, tK_re, nK_re, K_re, None, st["rtrl_re"], self.device)
                gg1_k_cp, gg2_k_cp = A29.advance_ek_ridge_1d_shared(intra_cp["GS_0"], cb_cp, xc, self.h_re, tK_cp, nK_cp, uK_cp, rot, st["rtrl_cp"], self.device)
            elif mode == "pdb_fold_static":
                gg0_k_re, gg1_k_re, gg4_k_re = advance_ek_ridge014_1d(intra_re["GS_0"], cb_re, xc, None, 0, tK_re, nK_re, K_re, None, st["rtrl_re"], self.device)
                gg0_k_cp, gg1_k_cp, gg4_k_cp = advance_ek_ridge014_1d(intra_cp["GS_0"], cb_cp, xc, None, self.h_re, tK_cp, nK_cp, uK_cp, rot, st["rtrl_cp"], self.device)

            x_feat_v = c_v["x_anc"] if is_static_anc else xc
            gWv_re, rg_v_re = self._advance_ev_static(intra_re["GS_0"], cb_re, x_feat_v, xc, 0, tV_re, st["rtrl_re"], mode)
            gWv_cp, rg_v_cp = self._advance_ev_static(intra_cp["GS_0"], cb_cp, x_feat_v, xc, self.h_re, tV_cp, st["rtrl_cp"], mode)

        if valid.any():
            dQ_re, dK_re, dV_re = intra_re["dQa"], intra_re["dKa"], intra_re["dVa"]
            dQ_cp, dK_cp, dV_cp = intra_cp["dQa"], intra_cp["dKa"], intra_cp["dVa"]

            dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
            duQ_cp = (dQ_cp.conj() * rot).real
            dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
            dQr_seq = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)

            dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
            duK_cp = (dK_cp.conj() * rot).real
            dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp
            dKr_seq = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, W, self.d)
            dVr_seq = (t.cat([dV_re, dV_cp.real], dim=1) * (1.0 - tV * tV)).permute(0, 2, 1, 3).reshape(B, W, self.d)

            dB_intra = t.cat([intra_re["dBeta_raw"], intra_cp["dBeta_raw"]], dim=1).permute(0, 2, 1).reshape(-1, self.H)
            dphs = (((dQ_cp.conj() * (1j * Q_cp) + dK_cp.conj() * (1j * K_cp)).real) * dphi_dz).permute(0, 2, 1, 3).reshape(-1, self.d_cp)

            _, g_Wq = self.Wq_op.bwd_x_and_intra_grads(dQr_seq, xc, c_q, need_dx=False, need_grads=True)
            _, g_Wk = self.Wk_op.bwd_x_and_intra_grads(dKr_seq, xc, c_k, need_dx=False, need_grads=True)
            _, g_Wv = self.Wv_op.bwd_x_and_intra_grads(dVr_seq, xc, c_v, need_dx=False, need_grads=True)

            if is_allo:
                accumulate_allosteric_cross_grads_(g_Wk, g_Wv, gk_re, gk_cp, gv_re, gv_cp, mode)
            elif mode == "green_ridge_1d":
                gWk_anc = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.Wk_op.k_R)
                g_Wk["P"].add_(self.Wk_op.G_L.T @ gWk_anc)
                g_Wk["g1"].add_(t.cat([gg1_k_re, gg1_k_cp], dim=0))
                g_Wk["g2"].add_(t.cat([gg2_k_re, gg2_k_cp], dim=0))
                gWv_anc = t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.Wv_op.k_R)
                g_Wv["P"].add_(self.Wv_op.G_L.T @ gWv_anc)
                g_Wv["g1"].add_(t.cat([rg_v_re["g1"], rg_v_cp["g1"]], dim=0))
                g_Wv["g2"].add_(t.cat([rg_v_re["g2"], rg_v_cp["g2"]], dim=0))
            elif mode == "pdb_fold_static":
                gWk_anc = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.Wk_op.k_R)
                g_Wk["P"].add_(self.Wk_op.G_L.T @ gWk_anc)
                g_Wk["g0"].add_(t.cat([gg0_k_re, gg0_k_cp], dim=0))
                g_Wk["g1"].add_(t.cat([gg1_k_re, gg1_k_cp], dim=0))
                g_Wk["g4"].add_(t.cat([gg4_k_re, gg4_k_cp], dim=0))
                gWv_anc = t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.Wv_op.k_R)
                g_Wv["P"].add_(self.Wv_op.G_L.T @ gWv_anc)
                g_Wv["g0"].add_(t.cat([rg_v_re["g0"], rg_v_cp["g0"]], dim=0))
                g_Wv["g1"].add_(t.cat([rg_v_re["g1"], rg_v_cp["g1"]], dim=0))
                g_Wv["g4"].add_(t.cat([rg_v_re["g4"], rg_v_cp["g4"]], dim=0))
            else:
                gWk_cr_mat = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.d_x)
                for k_p, gv in self.Wk_op.cross_grads_from_dW(gWk_cr_mat).items():
                    g_Wk[k_p].add_(gv)
                gWv_cr_mat = t.cat([gWv_re, gWv_cp], dim=0).reshape(self.d, self.d_x)
                for k_p, gv in self.Wv_op.cross_grads_from_dW(gWv_cr_mat).items():
                    g_Wv[k_p].add_(gv)

            xc2 = xc.reshape(-1, self.d_x)
            xin2 = xw_in.reshape(-1, self.d_x)
            all_grads: dict[str, t.Tensor] = {}
            for k_p, gv in g_Wq.items():
                all_grads[f"Wq.{k_p}"] = gv
            for k_p, gv in g_Wk.items():
                all_grads[f"Wk.{k_p}"] = gv
            for k_p, gv in g_Wv.items():
                all_grads[f"Wv.{k_p}"] = gv
            all_grads["Wo"] = g_Wo
            all_grads["bo"] = g_bo
            all_grads["Wbeta"] = dB_intra.T @ xin2 + t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0)
            all_grads["bbeta"] = dB_intra.sum(0) + t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0)
            all_grads["Wphs"] = dphs.T @ xc2 + gWphs_cr.reshape(self.d_cp, self.d_x)
            self._adamw_step(all_grads)

        return hits, loss_val

    def _adamw_step(self, grads: dict[str, t.Tensor]) -> None:
        self.step_num += 1
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
        for name, ten, lr_eff, use_wd in self.opt_entries:
            gr = grads[name]
            gn = gr.norm()
            gr = gr * (3.0 / gn.clamp_min(1e-14)).clamp_max(1.0)
            if use_wd and self.content_wd > 0.0:
                ten.mul_(1.0 - lr_eff * self.content_wd)
            self.m_opt[name].mul_(b1).add_(gr, alpha=1.0 - b1)
            self.v_opt[name].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
            ten.addcdiv_(self.m_opt[name], (self.v_opt[name].sqrt() / math.sqrt(bc2)).add_(1e-12), value=-lr_eff / bc1)

    def audit_learned_ranks(self) -> dict:
        Wk_mat = self.Wk_op.materialize_W(as_fp64=True)
        Wv_mat = self.Wv_op.materialize_W(as_fp64=True)
        Wq_mat = self.Wq_op.materialize_W(as_fp64=True)
        er_k, rk_k, _, _ = V29.shannon_erank(Wk_mat)
        er_v, rk_v, _, _ = V29.shannon_erank(Wv_mat)
        er_q, rk_q, _, _ = V29.shannon_erank(Wq_mat)
        return {
            "matrix_rank_Wk": rk_k,
            "matrix_rank_Wv": rk_v,
            "matrix_rank_Wq": rk_q,
            "erank_Wk": round(er_k, 3),
            "erank_Wv": round(er_v, 3),
            "erank_Wq": round(er_q, 3),
        }


# ======================================================================================
# 4. Experiment A-2: 4-Layer `enwik8` Online Stream (`d=256`, Real `4AKE` Enzyme Scaffold)
# ======================================================================================
class SongRyeonR30FourLayerEnwik8Organism:
    """
    `0%`-Autograd 4-Layer Event-Clocked Complex Householder WY Organism (`4L, d=256, H=8, dk=32`)
    trained online via **1-Hop Local Cortical Adjoint + All-4-Layer Dual-Sketched (`m_L=4, m_A=4`) Forward RTRL**
    with real `4AKE` (`214`-residue Adenylate Kinase allosteric enzyme) 3D scaffold across arms `6a, 6c, 6d`!
    """

    def __init__(self, arm: str, seed: int, device: t.device):
        self.arm = arm
        self.device = device
        self.D = 4
        self.d = 256
        self.d_ffn = 512
        self.H = 8
        self.h_re = 4
        self.h_cp = 4
        self.dk = 32
        self.d_cp = self.h_cp * self.dk
        self.phi_bound = 4.0 * math.pi / 9.0
        self.beta_skip = 0.50
        self.kappa_1hop = 1.25

        g = t.Generator(device="cpu").manual_seed(seed * 701 + 17)
        s_d = 1.0 / math.sqrt(float(self.d))
        s_ffn = 1.0 / math.sqrt(float(self.d_ffn))
        s_res = s_d / math.sqrt(2.0 * self.D)

        self.dense_params: dict[str, t.Tensor] = {
            "E_in": (t.randn(256, self.d, generator=g) * 0.12).to(device),
            "ln_out": t.ones(self.d, device=device),
            "E_out": (t.randn(256, self.d, generator=g) * (0.5 * s_d)).to(device),
        }
        self.core_ops: list[dict[str, ParameterizedMatrixR30]] = []
        self.nu_re, self.nu_cp = [], []

        hls_base = [32.0, 96.0, 288.0, 864.0]
        for l_idx in range(self.D):
            px = f"L{l_idx}."
            self.dense_params[px + "ln1"] = t.ones(self.d, device=device)
            cw = t.zeros(4, self.d, device=device)
            cw[0] = 0.70; cw[1] = 0.20; cw[2] = 0.07; cw[3] = 0.03
            self.dense_params[px + "conv4"] = cw

            ops_l = {
                "Wq": ParameterizedMatrixR30(arm, self.d, self.d, seed * 100 + l_idx * 11 + 1, device, t.float32, target_std=s_d, pdb_code="4AKE"),
                "Wk": ParameterizedMatrixR30(arm, self.d, self.d, seed * 100 + l_idx * 11 + 2, device, t.float32, target_std=s_d, pdb_code="4AKE"),
                "Wv": ParameterizedMatrixR30(arm, self.d, self.d, seed * 100 + l_idx * 11 + 3, device, t.float32, target_std=s_d, pdb_code="4AKE"),
                "Wo": ParameterizedMatrixR30(arm, self.d, self.d, seed * 100 + l_idx * 11 + 4, device, t.float32, target_std=s_res, pdb_code="4AKE"),
            }
            self.core_ops.append(ops_l)

            self.dense_params[px + "Wbeta"] = (t.randn(self.H, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.dense_params[px + "bbeta"] = t.linspace(-1.4, -2.2, self.H, device=device)
            self.dense_params[px + "Wphs"] = (t.randn(self.d_cp, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.dense_params[px + "Wphi"] = (t.randn(self.d_cp, self.d, generator=g) * (0.5 * s_d)).to(device)
            self.dense_params[px + "bphi"] = t.zeros(self.d_cp, device=device)
            self.dense_params[px + "ln2"] = t.ones(self.d, device=device)
            self.dense_params[px + "W1"] = (t.randn(self.d_ffn, self.d, generator=g) * s_d).to(device)
            self.dense_params[px + "W2"] = (t.randn(self.d, self.d_ffn, generator=g) * (s_ffn / math.sqrt(2.0 * self.D))).to(device)

            hl_scale = 1.0 + 0.5 * l_idx
            hl_r = t.tensor([hls_base[0] * hl_scale, hls_base[1] * hl_scale, hls_base[2] * hl_scale, hls_base[3] * hl_scale], device=device)
            kap_r = (math.log(2.0) / hl_r) / 0.18
            self.nu_re.append(-kap_r)
            omg_c = t.tensor([0.18, -0.11, 0.05, -0.02], device=device) / (1.0 + 0.25 * l_idx)
            self.nu_cp.append(t.complex(-kap_r, omg_c))

        base_2d = 1.35e-3
        base_1d = 1.80e-3
        self.opt_map: dict[str, tuple[t.Tensor, float, bool]] = {}
        for k, p in self.dense_params.items():
            is_1d = (p.ndim < 2) or ("conv4" in k) or (k == "E_in")
            lr_v = base_1d if is_1d else (1.10e-3 if k == "E_out" else base_2d)
            wd_flag = (p.ndim >= 2) and (k != "E_in") and ("conv4" not in k)
            self.opt_map[k] = (p, lr_v, wd_flag)

        for l_idx, ops_l in enumerate(self.core_ops):
            for m_name, op in ops_l.items():
                for k_p, ten in op.params.items():
                    self.opt_map[f"L{l_idx}.{m_name}.{k_p}"] = (ten, base_2d * op.lr_multiplier(k_p), op.apply_wd[k_p])

        self.m_opt = {k: t.zeros_like(v[0]) for k, v in self.opt_map.items()}
        self.v_opt = {k: t.zeros_like(v[0]) for k, v in self.opt_map.items()}
        self.step_num = 0

    def param_summary(self) -> dict:
        core_p = sum(op.num_params() for ops_l in self.core_ops for op in ops_l.values())
        dense_p = sum(p.numel() for p in self.dense_params.values())
        return {
            "pdb_scaffold": "4AKE",
            "per_256x256_matrix_params": self.core_ops[0]["Wk"].num_params(),
            "compressed_4layer_qkvo_params": core_p,
            "qkvo_compression_ratio_x": round((4 * 4 * 256 * 256) / float(core_p), 3),
            "shared_ffn_embed_aux_params": dense_p,
            "total_trainable_params": core_p + dense_p,
        }

    def init_stream_state(self, B: int, seed: int) -> dict:
        m_L, m_A, m_g = 4, 4, 4
        op0 = self.core_ops[0]["Wk"]
        mode = op0.mode
        is_static_anc = mode in ("green_ridge_1d", "pdb_fold_static")
        is_allo = mode in ("lora_allosteric", "pdb_fold_allosteric")
        fd = op0.k_R if is_static_anc else (1 if is_allo else self.d)

        st = {
            "mode": mode,
            "is_static_anc": is_static_anc,
            "is_allo": is_allo,
            "re": [t.zeros(B, self.h_re, self.dk, self.dk, device=self.device) for _ in range(self.D)],
            "cp": [t.zeros(B, self.h_cp, self.dk, self.dk, device=self.device, dtype=t.complex64) for _ in range(self.D)],
            "conv": [t.zeros(B, 3, self.d, device=self.device) for _ in range(self.D)],
            "rtrl_re": [],
            "rtrl_cp": [],
        }
        for l_idx in range(self.D):
            g_re = t.Generator(device="cpu").manual_seed(seed * 31 + l_idx * 7 + 1)
            g_cp = t.Generator(device="cpu").manual_seed(seed * 31 + l_idx * 7 + 2)
            UL_r, UA_r = V28.sample_dual_hadamard_sketches(B, self.h_re, self.dk, m_L, m_A, self.device, t.float32, g_re)
            UL_c, UA_c = V28.sample_dual_hadamard_sketches(B, self.h_cp, self.dk, m_L, m_A, self.device, t.float32, g_cp)
            dre = {
                "Z": None if is_allo else t.zeros(B, self.h_re, fd, self.dk, device=self.device),
                "U_L": UL_r,
                "U_A": UA_r,
                "U_g": UL_r,
                "Ek": t.zeros(B, self.h_re, m_L, m_A, fd, self.dk, device=self.device),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_re, m_g, self.d, self.dk, device=self.device),
                "Ebb": t.zeros(B, self.h_re, m_g, self.dk, device=self.device),
            }
            dcp = {
                "Z": None if is_allo else t.zeros(B, self.h_cp, fd, self.dk, device=self.device, dtype=t.complex64),
                "U_L": UL_c,
                "U_A": UA_c,
                "U_g": UL_c,
                "Ek": t.zeros(B, self.h_cp, m_L, m_A, fd, self.dk, device=self.device, dtype=t.complex64),
                "Ephs": None,
                "EWb": t.zeros(B, self.h_cp, m_g, self.d, self.dk, device=self.device, dtype=t.complex64),
                "Ebb": t.zeros(B, self.h_cp, m_g, self.dk, device=self.device, dtype=t.complex64),
            }
            if mode == "green_ridge_1d":
                for d_s, Hs_s, dt in ((dre, self.h_re, t.float32), (dcp, self.h_cp, t.complex64)):
                    d_s["Z_g1"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                    d_s["Z_g2"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                    d_s["Ek_g1"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                    d_s["Ek_g2"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
            elif mode == "pdb_fold_static":
                for d_s, Hs_s, dt in ((dre, self.h_re, t.float32), (dcp, self.h_cp, t.complex64)):
                    d_s["Z_g0"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                    d_s["Z_g1"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                    d_s["Z_g4"] = t.zeros(B, Hs_s, self.dk, self.dk, device=self.device, dtype=dt)
                    d_s["Ek_g0"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                    d_s["Ek_g1"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
                    d_s["Ek_g4"] = t.zeros(B, Hs_s, self.dk, m_L, self.dk, device=self.device, dtype=dt)
            elif is_allo:
                ops_l = self.core_ops[l_idx]
                dre.update(init_allosteric_side_traces(B, self.h_re, self.dk, self.d, m_L, m_A, ops_l["Wk"], ops_l["Wv"], t.float32, self.device))
                dcp.update(init_allosteric_side_traces(B, self.h_cp, self.dk, self.d, m_L, m_A, ops_l["Wk"], ops_l["Wv"], t.complex64, self.device))
            st["rtrl_re"].append(dre)
            st["rtrl_cp"].append(dcp)
        return st

    def _update_subset(self, grads: dict[str, t.Tensor]) -> None:
        b1, b2 = 0.9, 0.98
        bc1, bc2 = 1.0 - b1**self.step_num, 1.0 - b2**self.step_num
        for k, gr in grads.items():
            ten, lr_v, wd_flag = self.opt_map[k]
            max_n = 2.5 * math.sqrt(float(ten.numel()) / 192.0)
            gn = gr.norm().clamp_min(1e-12)
            gr = gr * (max_n / gn).clamp_max(1.0)
            if wd_flag:
                ten.mul_(1.0 - lr_v * 0.02)
            self.m_opt[k].mul_(b1).add_(gr, alpha=1.0 - b1)
            if ".Wk." in k:
                mc = self.m_opt[k] / bc1
                self.v_opt[k].mul_(b2).addcmul_(mc, mc, value=1.0 - b2)
            else:
                self.v_opt[k].mul_(b2).addcmul_(gr, gr, value=1.0 - b2)
            ten.addcdiv_(self.m_opt[k], (self.v_opt[k].sqrt() / math.sqrt(bc2)).add_(1e-10), value=-lr_v / bc1)

    def _fwd_layer(self, l_idx: int, H_in: t.Tensor, y: t.Tensor, st: dict):
        B, L, _ = H_in.shape
        N_tok = float(B * L)
        px = f"L{l_idx}."
        dp = self.dense_params
        ops = self.core_ops[l_idx]

        xn_raw, rstd1 = A29.rms_norm_fwd(H_in, dp[px + "ln1"])
        x_pad = t.cat([st["conv"][l_idx], xn_raw], dim=1)
        st["conv"][l_idx].copy_(xn_raw[:, -3:])
        cw = dp[px + "conv4"]
        xn = cw[0] * x_pad[:, 3:] + cw[1] * x_pad[:, 2:-1] + cw[2] * x_pad[:, 1:-2] + cw[3] * x_pad[:, :-3]

        Qr_lin, c_q = ops["Wq"].fwd(xn)
        Kr_lin, c_k = ops["Wk"].fwd(xn)
        Vr_lin, c_v = ops["Wv"].fwd(xn)

        Qr = Qr_lin.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Kr = Kr_lin.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        Vr = Vr_lin.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        beta = t.sigmoid(xn @ dp[px + "Wbeta"].T + dp[px + "bbeta"]).permute(0, 2, 1)

        th_phs = t.tanh(xn @ dp[px + "Wphs"].T)
        phs_h = (self.phi_bound * th_phs).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        rot_in = t.polar(t.ones_like(phs_h), phs_h)

        tQ_re = t.tanh(Qr[:, : self.h_re]); nQ_re = tQ_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); Q_re = tQ_re / nQ_re
        tK_re = t.tanh(Kr[:, : self.h_re]); nK_re = tK_re.norm(dim=-1, keepdim=True).clamp_min(1e-6); K_re = tK_re / nK_re
        V_re = Vr[:, : self.h_re]

        tQ_cp = t.tanh(Qr[:, self.h_re :]); nQ_cp = tQ_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uQ_cp = tQ_cp / nQ_cp
        tK_cp = t.tanh(Kr[:, self.h_re :]); nK_cp = tK_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6); uK_cp = tK_cp / nK_cp
        Q_cp = uQ_cp.to(t.complex64) * rot_in
        K_cp = uK_cp.to(t.complex64) * rot_in
        V_cp = Vr[:, self.h_re :].to(t.complex64)

        b_re, b_cp = beta[:, : self.h_re], beta[:, self.h_re :]
        R_re, sN_re, cb_re = V27.causal_wy_event_clocked_fwd(K_re, V_re, Q_re, b_re, b_re, self.nu_re[l_idx], st["re"][l_idx], 64, True)
        Z_cp, sN_cp, cb_cp = V27.causal_wy_event_clocked_fwd(K_cp, V_cp, Q_cp, b_cp, b_cp, self.nu_cp[l_idx], st["cp"][l_idx], 64, True)
        st["re"][l_idx].copy_(sN_re)
        st["cp"][l_idx].copy_(sN_cp)

        th_phi = t.tanh(xn @ dp[px + "Wphi"].T + dp[px + "bphi"])
        phi_h = (self.phi_bound * th_phi).view(B, L, self.h_cp, self.dk).permute(0, 2, 1, 3)
        Z_rot = t.polar(t.ones_like(phi_h), -phi_h) * Z_cp
        Y_mix = t.cat([R_re, Z_rot.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)

        Wo_out, c_o = ops["Wo"].fwd(Y_mix)
        H_mid = H_in + Wo_out
        zn, rstd2 = A29.rms_norm_fwd(H_mid, dp[px + "ln2"])
        act, d_gelu = A29.gelu_tanh_fwd_deriv(zn @ dp[px + "W1"].T)
        H_out = H_mid + act @ dp[px + "W2"].T

        hn_l, rstd_out = A29.rms_norm_fwd(H_out, dp["ln_out"])
        logits = hn_l @ dp["E_out"].T
        dl = F.softmax(logits, dim=-1)
        head_grads = {}
        nll_val = 0.0
        if l_idx == self.D - 1:
            nll_val = float(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item())
            dl.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl.div_(N_tok)
            head_grads["E_out"] = dl.reshape(-1, 256).T @ hn_l.reshape(-1, self.d)
            dH_dir, head_grads["ln_out"] = A29.rms_norm_bwd(dl @ dp["E_out"], H_out, dp["ln_out"], rstd_out)
        else:
            dl.scatter_add_(-1, y.unsqueeze(-1), t.full((B, L, 1), -1.0, device=self.device))
            dl.div_(N_tok)
            dH_dir, _ = A29.rms_norm_bwd(dl @ dp["E_out"], H_out, dp["ln_out"], rstd_out)

        cache = (
            l_idx, H_in, rstd1, x_pad, xn, c_q, c_k, c_v, c_o, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cb_re,
            th_phs, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cb_cp,
            th_phi, phi_h, Z_rot, Y_mix, H_mid, zn, rstd2, act, d_gelu,
        )
        return H_out, dH_dir, head_grads, nll_val, cache

    def _bwd_layer(self, dH_out: t.Tensor, cache: tuple, st: dict, advance_rtrl: bool, need_weight_grads: bool):
        (
            l_idx, H_in, rstd1, x_pad, xn, c_q, c_k, c_v, c_o, beta,
            tQ_re, tK_re, nQ_re, nK_re, Q_re, K_re, cb_re,
            th_phs, rot_in, tQ_cp, tK_cp, nQ_cp, nK_cp, uQ_cp, uK_cp, Q_cp, K_cp, cb_cp,
            th_phi, phi_h, Z_rot, Y_mix, H_mid, zn, rstd2, act, d_gelu,
        ) = cache
        B, L, _ = H_in.shape
        px = f"L{l_idx}."
        dp = self.dense_params
        ops = self.core_ops[l_idx]
        g_blk: dict[str, t.Tensor] = {}

        if need_weight_grads:
            g_blk[px + "W2"] = dH_out.reshape(-1, self.d).T @ act.reshape(-1, self.d_ffn)
        d_act = (dH_out @ dp[px + "W2"]) * d_gelu
        dzn = d_act @ dp[px + "W1"]
        if need_weight_grads:
            g_blk[px + "W1"] = d_act.reshape(-1, self.d_ffn).T @ zn.reshape(-1, self.d)
        dH_ff, dw_ln2 = A29.rms_norm_bwd(dzn, H_mid, dp[px + "ln2"], rstd2)
        if need_weight_grads:
            g_blk[px + "ln2"] = dw_ln2
        dH_mid = dH_out + dH_ff

        dY_mix, g_Wo_dict = ops["Wo"].bwd_x_and_intra_grads(dH_mid, Y_mix, c_o, need_dx=True, need_grads=need_weight_grads)
        if need_weight_grads:
            for kp, gv in g_Wo_dict.items():
                g_blk[f"{px}Wo.{kp}"] = gv

        dY = dY_mix.view(B, L, self.H, self.dk).permute(0, 2, 1, 3)
        dR_re, dO_cp = dY[:, : self.h_re], dY[:, self.h_re :]
        d_phi_pre = (Z_rot.imag * dO_cp).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phi * th_phi) * self.phi_bound
        if need_weight_grads:
            g_blk[px + "bphi"] = d_phi_pre.reshape(-1, self.d_cp).sum(0)
            g_blk[px + "Wphi"] = d_phi_pre.reshape(-1, self.d_cp).T @ xn.reshape(-1, self.d)
        G_zeta = t.polar(t.ones_like(phi_h), phi_h) * dO_cp

        mode = st["mode"]
        is_static_anc = st["is_static_anc"]
        is_allo = st["is_allo"]
        x_feat = t.zeros((B, L, 1), device=self.device, dtype=xn.dtype) if is_allo else (c_k["x_anc"] if is_static_anc else xn)

        if advance_rtrl:
            intra_re, cross_re = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                dR_re, cb_re, x_feat, tK_re, nK_re, K_re, None, None,
                st["rtrl_re"][l_idx], coupled_clock=True, chunk_size=64, xn_gate=xn,
            )
            intra_cp, cross_cp = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                G_zeta, cb_cp, x_feat, tK_cp, nK_cp, uK_cp, rot_in, None,
                st["rtrl_cp"][l_idx], coupled_clock=True, chunk_size=64, xn_gate=xn,
            )
            if is_allo:
                gk_re, gv_re = readout_and_advance_allosteric_key_val_rtrl_side(
                    intra_re["GS_0"], cb_re, xn, c_k, c_v, ops["Wk"], ops["Wv"], 0, tK_re, nK_re, K_re, None, None, st["rtrl_re"][l_idx], self.device
                )
                gk_cp, gv_cp = readout_and_advance_allosteric_key_val_rtrl_side(
                    intra_cp["GS_0"], cb_cp, xn, c_k, c_v, ops["Wk"], ops["Wv"], self.h_re, tK_cp, nK_cp, uK_cp, rot_in, None, st["rtrl_cp"][l_idx], self.device
                )
            elif mode == "green_ridge_1d":
                gg1_k_re, gg2_k_re = A29.advance_ek_ridge_1d_shared(intra_re["GS_0"], cb_re, xn, 0, tK_re, nK_re, K_re, None, st["rtrl_re"][l_idx], self.device)
                gg1_k_cp, gg2_k_cp = A29.advance_ek_ridge_1d_shared(intra_cp["GS_0"], cb_cp, xn, self.h_re, tK_cp, nK_cp, uK_cp, rot_in, st["rtrl_cp"][l_idx], self.device)
                gg1_v_parts, gg2_v_parts = [], []
                xn_r1 = t.roll(xn, shifts=1, dims=-1)
                for side_st, intra_s, cb_s, h_off, Hs_s, ic in (
                    (st["rtrl_re"][l_idx], intra_re, cb_re, 0, self.h_re, False),
                    (st["rtrl_cp"][l_idx], intra_cp, cb_cp, self.h_re, self.h_cp, True),
                ):
                    GS0_s = intra_s["GS_0"]; dt = GS0_s.dtype
                    (_, Ka_s, _, ba_s, _, _, Tinv_s, _, _, _, _), (_, _, lp1_s, le_s, lC_s) = cb_s
                    GS_sc = GS0_s.conj() if ic else GS0_s
                    gg1_v_parts.append(((GS_sc * side_st["Z_g1"]).real if ic else (GS_sc * side_st["Z_g1"])).sum((0, -1)).reshape(Hs_s * self.dk))
                    gg2_v_parts.append(((GS_sc * side_st["Z_g2"]).real if ic else (GS_sc * side_st["Z_g2"])).sum((0, -1)).reshape(Hs_s * self.dk))
                    Ka_sc = Ka_s.conj() if ic else Ka_s
                    Weff_s = t.matmul(Tinv_s.transpose(-1, -2), (le_s * ba_s.unsqueeze(-1).to(dt)) * Ka_sc)
                    Asuf_s = (lC_s * t.eye(self.dk, device=self.device, dtype=dt).view(1, 1, 1, self.dk, self.dk) - t.matmul((lp1_s * Ka_s).transpose(-1, -2), Weff_s)).squeeze(2)
                    sl = slice(h_off * self.dk, (h_off + Hs_s) * self.dk)
                    x1_s = xn[:, :, sl].view(B, L, Hs_s, self.dk).permute(0, 2, 1, 3).to(dt)
                    x2_s = xn_r1[:, :, sl].view(B, L, Hs_s, self.dk).permute(0, 2, 1, 3).to(dt)
                    Wf_s = Weff_s.squeeze(2)
                    side_st["Z_g1"] = t.matmul(side_st["Z_g1"], Asuf_s) + t.einsum("bhla,bhlj->bhaj", x1_s, Wf_s)
                    side_st["Z_g2"] = t.matmul(side_st["Z_g2"], Asuf_s) + t.einsum("bhla,bhlj->bhaj", x2_s, Wf_s)
            elif mode == "pdb_fold_static":
                gg0_k_re, gg1_k_re, gg4_k_re = advance_ek_ridge014_1d(intra_re["GS_0"], cb_re, xn, None, 0, tK_re, nK_re, K_re, None, st["rtrl_re"][l_idx], self.device)
                gg0_k_cp, gg1_k_cp, gg4_k_cp = advance_ek_ridge014_1d(intra_cp["GS_0"], cb_cp, xn, None, self.h_re, tK_cp, nK_cp, uK_cp, rot_in, st["rtrl_cp"][l_idx], self.device)
                gg0_v_parts, gg1_v_parts, gg4_v_parts = [], [], []
                xn_r1 = t.roll(xn, shifts=1, dims=-1)
                xn_r4 = t.roll(xn, shifts=4, dims=-1)
                for side_st, intra_s, cb_s, h_off, Hs_s, ic in (
                    (st["rtrl_re"][l_idx], intra_re, cb_re, 0, self.h_re, False),
                    (st["rtrl_cp"][l_idx], intra_cp, cb_cp, self.h_re, self.h_cp, True),
                ):
                    GS0_s = intra_s["GS_0"]; dt = GS0_s.dtype
                    (_, Ka_s, _, ba_s, _, _, Tinv_s, _, _, _, _), (_, _, lp1_s, le_s, lC_s) = cb_s
                    GS_sc = GS0_s.conj() if ic else GS0_s
                    gg0_v_parts.append(((GS_sc * side_st["Z_g0"]).real if ic else (GS_sc * side_st["Z_g0"])).sum((0, -1)).reshape(Hs_s * self.dk))
                    gg1_v_parts.append(((GS_sc * side_st["Z_g1"]).real if ic else (GS_sc * side_st["Z_g1"])).sum((0, -1)).reshape(Hs_s * self.dk))
                    gg4_v_parts.append(((GS_sc * side_st["Z_g4"]).real if ic else (GS_sc * side_st["Z_g4"])).sum((0, -1)).reshape(Hs_s * self.dk))
                    Ka_sc = Ka_s.conj() if ic else Ka_s
                    Weff_s = t.matmul(Tinv_s.transpose(-1, -2), (le_s * ba_s.unsqueeze(-1).to(dt)) * Ka_sc)
                    Asuf_s = (lC_s * t.eye(self.dk, device=self.device, dtype=dt).view(1, 1, 1, self.dk, self.dk) - t.matmul((lp1_s * Ka_s).transpose(-1, -2), Weff_s)).squeeze(2)
                    sl = slice(h_off * self.dk, (h_off + Hs_s) * self.dk)
                    x0_s = xn[:, :, sl].view(B, L, Hs_s, self.dk).permute(0, 2, 1, 3).to(dt)
                    x1_s = xn_r1[:, :, sl].view(B, L, Hs_s, self.dk).permute(0, 2, 1, 3).to(dt)
                    x4_s = xn_r4[:, :, sl].view(B, L, Hs_s, self.dk).permute(0, 2, 1, 3).to(dt)
                    Wf_s = Weff_s.squeeze(2)
                    side_st["Z_g0"] = t.matmul(side_st["Z_g0"], Asuf_s) + t.einsum("bhla,bhlj->bhaj", x0_s, Wf_s)
                    side_st["Z_g1"] = t.matmul(side_st["Z_g1"], Asuf_s) + t.einsum("bhla,bhlj->bhaj", x1_s, Wf_s)
                    side_st["Z_g4"] = t.matmul(side_st["Z_g4"], Asuf_s) + t.einsum("bhla,bhlj->bhaj", x4_s, Wf_s)
        else:
            # 1-hop sculpting pass: intra-window WY adjoint ONLY (`0` RTRL mutation, minimal dummy dict!):
            base_re = st["rtrl_re"][l_idx]
            base_cp = st["rtrl_cp"][l_idx]
            dummy_re = {
                "Z": None,
                "U_L": base_re["U_L"],
                "U_A": base_re["U_A"],
                "U_g": base_re["U_g"],
                "Ek": base_re["Ek"].clone(),
                "Ephs": None,
                "EWb": base_re["EWb"].clone(),
                "Ebb": base_re["Ebb"].clone(),
            }
            dummy_cp = {
                "Z": None,
                "U_L": base_cp["U_L"],
                "U_A": base_cp["U_A"],
                "U_g": base_cp["U_g"],
                "Ek": base_cp["Ek"].clone(),
                "Ephs": None,
                "EWb": base_cp["EWb"].clone(),
                "Ebb": base_cp["Ebb"].clone(),
            }
            intra_re, cross_re = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                dR_re, cb_re, x_feat, tK_re, nK_re, K_re, None, None, dummy_re, coupled_clock=True, chunk_size=64, xn_gate=xn
            )
            intra_cp, cross_cp = A29.causal_wy_anchor_aware_dualsketch_bwd_and_rtrl(
                G_zeta, cb_cp, x_feat, tK_cp, nK_cp, uK_cp, rot_in, None, dummy_cp, coupled_clock=True, chunk_size=64, xn_gate=xn
            )

        dQ_re, dK_re, dV_re = intra_re["dQa"], intra_re["dKa"], intra_re["dVa"]
        dQ_cp, dK_cp, dV_cp = intra_cp["dQa"], intra_cp["dKa"], intra_cp["dVa"]

        dtQ_re = (dQ_re - (dQ_re * Q_re).sum(-1, keepdim=True) * Q_re) / nQ_re
        dtK_re = (dK_re - (dK_re * K_re).sum(-1, keepdim=True) * K_re) / nK_re
        duQ_cp = (dQ_cp * rot_in.conj()).real
        duK_cp = (dK_cp * rot_in.conj()).real
        dtQ_cp = (duQ_cp - (duQ_cp * uQ_cp).sum(-1, keepdim=True) * uQ_cp) / nQ_cp
        dtK_cp = (duK_cp - (duK_cp * uK_cp).sum(-1, keepdim=True) * uK_cp) / nK_cp

        dQr_seq = t.cat([dtQ_re * (1.0 - tQ_re * tQ_re), dtQ_cp * (1.0 - tQ_cp * tQ_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
        dKr_seq = t.cat([dtK_re * (1.0 - tK_re * tK_re), dtK_cp * (1.0 - tK_cp * tK_cp)], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
        dVr_seq = t.cat([dV_re, dV_cp.real], dim=1).permute(0, 2, 1, 3).reshape(B, L, self.d)
        dBeta_seq = t.cat([intra_re["dBeta_raw"], intra_cp["dBeta_raw"]], dim=1).permute(0, 2, 1)
        d_phs_raw = (((dQ_cp.conj() * (1j * Q_cp)).real + (dK_cp.conj() * (1j * K_cp)).real)).permute(0, 2, 1, 3).reshape(B, L, self.d_cp) * (1.0 - th_phs * th_phs) * self.phi_bound

        dxn_q, g_Wq = ops["Wq"].bwd_x_and_intra_grads(dQr_seq, xn, c_q, need_dx=True, need_grads=need_weight_grads)
        dxn_k, g_Wk = ops["Wk"].bwd_x_and_intra_grads(dKr_seq, xn, c_k, need_dx=True, need_grads=need_weight_grads)
        dxn_v, g_Wv = ops["Wv"].bwd_x_and_intra_grads(dVr_seq, xn, c_v, need_dx=True, need_grads=need_weight_grads)

        if need_weight_grads:
            if advance_rtrl:
                if is_allo:
                    accumulate_allosteric_cross_grads_(g_Wk, g_Wv, gk_re, gk_cp, gv_re, gv_cp, mode)
                elif mode == "green_ridge_1d":
                    gWk_anc = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, ops["Wk"].k_R)
                    g_Wk["P"].add_(ops["Wk"].G_L.T @ gWk_anc)
                    g_Wk["g1"].add_(t.cat([gg1_k_re, gg1_k_cp], dim=0))
                    g_Wk["g2"].add_(t.cat([gg2_k_re, gg2_k_cp], dim=0))
                    gWv_anc = t.cat([cross_re["gWv"], cross_cp["gWv"]], dim=0).reshape(self.d, ops["Wv"].k_R)
                    g_Wv["P"].add_(ops["Wv"].G_L.T @ gWv_anc)
                    g_Wv["g1"].add_(t.cat(gg1_v_parts, dim=0))
                    g_Wv["g2"].add_(t.cat(gg2_v_parts, dim=0))
                elif mode == "pdb_fold_static":
                    gWk_anc = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, ops["Wk"].k_R)
                    g_Wk["P"].add_(ops["Wk"].G_L.T @ gWk_anc)
                    g_Wk["g0"].add_(t.cat([gg0_k_re, gg0_k_cp], dim=0))
                    g_Wk["g1"].add_(t.cat([gg1_k_re, gg1_k_cp], dim=0))
                    g_Wk["g4"].add_(t.cat([gg4_k_re, gg4_k_cp], dim=0))
                    gWv_anc = t.cat([cross_re["gWv"], cross_cp["gWv"]], dim=0).reshape(self.d, ops["Wv"].k_R)
                    g_Wv["P"].add_(ops["Wv"].G_L.T @ gWv_anc)
                    g_Wv["g0"].add_(t.cat(gg0_v_parts, dim=0))
                    g_Wv["g1"].add_(t.cat(gg1_v_parts, dim=0))
                    g_Wv["g4"].add_(t.cat(gg4_v_parts, dim=0))
                else:
                    gWk_cr = t.cat([cross_re["gWk"], cross_cp["gWk"]], dim=0).reshape(self.d, self.d)
                    for kp, gv in ops["Wk"].cross_grads_from_dW(gWk_cr).items():
                        g_Wk[kp].add_(gv)
                    gWv_cr = t.cat([cross_re["gWv"], cross_cp["gWv"]], dim=0).reshape(self.d, self.d)
                    for kp, gv in ops["Wv"].cross_grads_from_dW(gWv_cr).items():
                        g_Wv[kp].add_(gv)

            for kp, gv in g_Wq.items():
                g_blk[f"{px}Wq.{kp}"] = gv
            for kp, gv in g_Wk.items():
                g_blk[f"{px}Wk.{kp}"] = gv
            for kp, gv in g_Wv.items():
                g_blk[f"{px}Wv.{kp}"] = gv

            xn2 = xn.reshape(-1, self.d)
            g_blk[px + "Wphs"] = d_phs_raw.reshape(-1, self.d_cp).T @ xn2
            g_wb = dBeta_seq.reshape(-1, self.H).T @ xn2
            g_bb = dBeta_seq.reshape(-1, self.H).sum(0)
            if advance_rtrl:
                g_wb.add_(t.cat([cross_re["gWb"], cross_cp["gWb"]], dim=0))
                g_bb.add_(t.cat([cross_re["gbb"], cross_cp["gbb"]], dim=0))
            g_blk[px + "Wbeta"] = g_wb
            g_blk[px + "bbeta"] = g_bb

        dxn = dxn_q + dxn_k + dxn_v + (d_phs_raw @ dp[px + "Wphs"]) + (d_phi_pre @ dp[px + "Wphi"]) + (dBeta_seq @ dp[px + "Wbeta"])
        cw = dp[px + "conv4"]
        if need_weight_grads:
            g_blk[px + "conv4"] = t.stack([
                (dxn * x_pad[:, 3:]).sum((0, 1)),
                (dxn * x_pad[:, 2:-1]).sum((0, 1)),
                (dxn * x_pad[:, 1:-2]).sum((0, 1)),
                (dxn * x_pad[:, :-3]).sum((0, 1)),
            ], dim=0)
        dxn_raw = cw[0] * dxn
        dxn_raw[:, :-1].add_(cw[1] * dxn[:, 1:])
        dxn_raw[:, :-2].add_(cw[2] * dxn[:, 2:])
        dxn_raw[:, :-3].add_(cw[3] * dxn[:, 3:])
        dH_in, dw_ln1 = A29.rms_norm_bwd(dxn_raw, H_in, dp[px + "ln1"], rstd1)
        if need_weight_grads:
            g_blk[px + "ln1"] = dw_ln1
        return g_blk, (dH_mid + dH_in)

    def train_step_nograd(self, x: t.Tensor, y: t.Tensor, st: dict) -> float:
        assert not t.is_grad_enabled()
        self.step_num += 1
        H_cur = self.dense_params["E_in"][x]
        prev_bundle = None
        nll_top = 0.0

        for l_idx in range(self.D):
            H_out, dH_dir_cur, head_g, nll_val, cur_cache = self._fwd_layer(l_idx, H_cur, y, st)
            if prev_bundle is not None:
                prev_idx, dH_self_prev, prev_cache = prev_bundle
                _, dH_sculpt = self._bwd_layer(dH_dir_cur, cur_cache, st, advance_rtrl=False, need_weight_grads=False)
                dH_tot = (1.0 - self.beta_skip) * dH_self_prev + self.beta_skip * dH_dir_cur + self.kappa_1hop * dH_sculpt
                g_prev, dH_sc_prev = self._bwd_layer(dH_tot, prev_cache, st, advance_rtrl=True, need_weight_grads=True)
                if prev_idx == 0:
                    dE_in = t.zeros((256, self.d), device=self.device)
                    dE_in.index_add_(0, x.reshape(-1), (dH_tot + dH_sc_prev).reshape(-1, self.d))
                    g_prev["E_in"] = dE_in
                self._update_subset(g_prev)
                prev_bundle = None

            if l_idx == self.D - 1:
                nll_top = nll_val
                g_top, _ = self._bwd_layer(dH_dir_cur, cur_cache, st, advance_rtrl=True, need_weight_grads=True)
                g_top.update(head_g)
                self._update_subset(g_top)
            else:
                prev_bundle = (l_idx, dH_dir_cur, cur_cache)
            H_cur = H_out

        return nll_top / math.log(2.0)

    def audit_top_layer_ranks(self) -> dict:
        ops_top = self.core_ops[-1]
        Wk_m = ops_top["Wk"].materialize_W(as_fp64=True)
        Wv_m = ops_top["Wv"].materialize_W(as_fp64=True)
        er_k, rk_k, _, _ = V29.shannon_erank(Wk_m)
        er_v, rk_v, _, _ = V29.shannon_erank(Wv_m)
        return {
            "L3_matrix_rank_Wk": rk_k,
            "L3_matrix_rank_Wv": rk_v,
            "L3_erank_Wk": round(er_k, 2),
            "L3_erank_Wv": round(er_v, 2),
        }


# ======================================================================================
# 5. Experiment Runners & Local `--smoke-cpu` Validator
# ======================================================================================
def locate_enwik8_r30(allow_cif_fallback_for_smoke: bool = False) -> tuple[Path, bool]:
    cands = [
        HERE / "enwik8.txt",
        HERE.parent / "r29_camp8" / "enwik8.txt",
        HERE.parent / "r28_camp7" / "enwik8.txt",
        HERE.parent / "r27_camp6" / "enwik8.txt",
        HERE.parent / "r22_scaling_law" / "enwik8.txt",
        HERE.parent / "songryeon_r28_camp7" / "enwik8.txt",
        HERE.parent / "songryeon_r22_scaling_law" / "enwik8.txt",
        Path(__file__).resolve().parent.parent / "data_arxiv" / "enwik8.txt",
        Path("/home/peter/r22_scaling_law/enwik8.txt"),
    ]
    for p in cands:
        if p.exists():
            return p, False
    if allow_cif_fallback_for_smoke:
        return V30.locate_pdb_cif("4AKE"), True
    raise FileNotFoundError(f"enwik8.txt not found in {cands}")


def _sync_and_peak_mib(device: t.device, reset: bool = False) -> float:
    if device.type == "cuda":
        t.cuda.synchronize(device)
        peak = round(t.cuda.max_memory_allocated(device) / (1024.0**2), 2)
        if reset:
            t.cuda.reset_peak_memory_stats(device)
        return peak
    return 0.0


def run_experiment_a1_rankstress(
    device: t.device,
    seeds: list[int],
    deltas: list[int],
    out: dict,
    out_path: Path,
    arms: list[str] = ARMS_R30A,
    smoke_cpu: bool = False,
) -> None:
    if smoke_cpu:
        cfg = {
            d_val: {"B": 2, "warmup_win": 1, "train_win": 3, "eval_win": 2, "train_cycles_x_delta": 0.2}
            for d_val in deltas
        }
    else:
        cfg = {
            1024: {"B": 64, "warmup_win": 20, "train_win": 320, "eval_win": 48, "train_cycles_x_delta": 20.0},
            2048: {"B": 64, "warmup_win": 36, "train_win": 544, "eval_win": 64, "train_cycles_x_delta": 17.0},
        }
    W = 64
    out.setdefault(
        "experiment_a1_regime2_rankstress_1UBQ",
        {"pdb_scaffold": "1UBQ_chainA_core64", "config": cfg, "n_entities": 8, "n_classes": 8, "chance_pct": 12.5, "by_delta": {}},
    )

    for delta in deltas:
        d_key = f"Delta_{delta}"
        c = cfg[delta]
        B, ww, tw, ew = c["B"], c["warmup_win"], c["train_win"], c["eval_win"]
        out["experiment_a1_regime2_rankstress_1UBQ"]["by_delta"].setdefault(d_key, {})

        eff_delta = min(delta, 128) if smoke_cpu else delta
        streams = {s: A29.build_regime2_rankstress_stream(eff_delta, B, ww + tw + ew, W, s) for s in seeds}

        for arm in arms:
            if arm in out["experiment_a1_regime2_rankstress_1UBQ"]["by_delta"][d_key]:
                continue
            per_seed = []
            p_meta = None
            for s in seeds:
                t.set_grad_enabled(False)
                gc.collect()
                if device.type == "cuda":
                    t.cuda.empty_cache()
                    t.cuda.reset_peak_memory_stats(device)

                X_s, Y_s = streams[s]
                cell = SongRyeonR30RankStressCell(arm, d_x=64, n_cls=8, seed=s, device=device)
                if p_meta is None:
                    p_meta = cell.param_summary()
                st = cell.init_state(B)

                for w in range(ww):
                    cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=False)
                _sync_and_peak_mib(device, reset=True)

                t0 = time.perf_counter()
                last_loss = 0.0
                for w in range(ww, ww + tw):
                    _, lv = cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=True)
                    if lv > 0.0:
                        last_loss = lv
                peak_mib = _sync_and_peak_mib(device, reset=False)
                tr_sec = round(time.perf_counter() - t0, 3)
                assert math.isfinite(last_loss), f"Non-finite loss in {arm} seed {s}: {last_loss}"

                eval_hits = []
                for w in range(ww + tw, ww + tw + ew):
                    h, _ = cell.step_window(X_s[w].to(device), Y_s[w].to(device), st, train=False)
                    eval_hits.extend(h)
                acc = round(100.0 * sum(eval_hits) / max(1, len(eval_hits)), 2)
                rk_info = cell.audit_learned_ranks()
                per_seed.append({
                    "seed": s,
                    "acc_pct": acc,
                    "n_eval_queries": len(eval_hits),
                    "train_sec": tr_sec,
                    "peak_vram_mib": peak_mib,
                    **rk_info,
                })
                del cell, st

            accs = [r["acc_pct"] for r in per_seed]
            erk = [r["erank_Wk"] for r in per_seed]
            erv = [r["erank_Wv"] for r in per_seed]
            secs = [r["train_sec"] for r in per_seed]
            mibs = [r["peak_vram_mib"] for r in per_seed]
            rec = {
                "param_budget": p_meta,
                "acc_mean_pct": round(statistics.mean(accs), 2),
                "acc_std_pct": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                "post_train_erank_Wk_mean": round(statistics.mean(erk), 2),
                "post_train_erank_Wv_mean": round(statistics.mean(erv), 2),
                "post_train_matrix_rank_Wk": per_seed[0]["matrix_rank_Wk"],
                "post_train_matrix_rank_Wv": per_seed[0]["matrix_rank_Wv"],
                "train_sec_mean": round(statistics.mean(secs), 3),
                "peak_vram_mib_mean": round(statistics.mean(mibs), 2),
                "per_seed": per_seed,
            }
            out["experiment_a1_regime2_rankstress_1UBQ"]["by_delta"][d_key][arm] = rec
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
            print(
                f"[A-1 {d_key} | {arm}] acc = {rec['acc_mean_pct']:.2f}% +- {rec['acc_std_pct']:.2f}% | "
                f"rank(Wk)={rec['post_train_matrix_rank_Wk']} (erank={rec['post_train_erank_Wk_mean']:.1f}, Wv={rec['post_train_erank_Wv_mean']:.1f}) | "
                f"QKV_params={p_meta['compressed_qkv_total_params']} ({p_meta['qkv_compression_ratio_x']}x) | "
                f"time={rec['train_sec_mean']:.2f}s | VRAM={rec['peak_vram_mib_mean']:.1f} MiB",
                flush=True,
            )
        del streams
        gc.collect()


def run_experiment_a2_enwik8(
    device: t.device,
    seeds: list[int],
    n_steps: int,
    out: dict,
    out_path: Path,
    arms: list[str] = ARMS_R30A,
    smoke_cpu: bool = False,
) -> None:
    enwik_path, used_fallback = locate_enwik8_r30(allow_cif_fallback_for_smoke=smoke_cpu)
    B = 2 if smoke_cpu else 8
    W = 64
    bytes_per_lane = n_steps * W + 16
    span_per_seed = B * bytes_per_lane

    out.setdefault(
        "experiment_a2_4layer_enwik8_online_stream_4AKE",
        {
            "pdb_scaffold": "4AKE_chainA_214aa_allosteric_adenylate_kinase",
            "spec": f"4L, d=256, d_ffn=512, H=8 (4 real + 4 complex), dk=32, B={B}, W={W}, steps={n_steps} ({B*W*n_steps} bytes/seed, 0 replay, 0% Autograd)",
            "enwik8_source": str(enwik_path),
            "smoke_cif_byte_fallback": used_fallback,
            "results_by_arm": {},
        },
    )

    if used_fallback:
        raw_bytes = np.fromfile(str(enwik_path), dtype=np.uint8)
        reps = int(math.ceil(float(len(seeds) * span_per_seed + 4096) / float(max(1, raw_bytes.size))))
        raw_train = np.tile(raw_bytes, reps)
    else:
        raw_train = np.fromfile(str(enwik_path), dtype=np.uint8, count=12_000_000)

    for arm in arms:
        if arm in out["experiment_a2_4layer_enwik8_online_stream_4AKE"]["results_by_arm"]:
            continue
        per_seed = []
        p_meta = None

        for s_idx, s in enumerate(seeds):
            t.set_grad_enabled(False)
            gc.collect()
            if device.type == "cuda":
                t.cuda.empty_cache()
                t.cuda.reset_peak_memory_stats(device)

            base_off = s_idx * (span_per_seed if smoke_cpu else 2_000_000)
            chunk = raw_train[base_off : base_off + span_per_seed].reshape(B, bytes_per_lane)
            chunk_t = t.from_numpy(chunk.astype(np.int64))

            org = SongRyeonR30FourLayerEnwik8Organism(arm=arm, seed=s, device=device)
            if p_meta is None:
                p_meta = org.param_summary()
            st = org.init_stream_state(B=B, seed=s)
            _sync_and_peak_mib(device, reset=True)

            bpbs = []
            t0 = time.perf_counter()
            for step in range(n_steps):
                off = step * W
                xw = chunk_t[:, off : off + W].to(device)
                yw = chunk_t[:, off + 1 : off + W + 1].to(device)
                bpb = org.train_step_nograd(xw, yw, st)
                assert math.isfinite(bpb), f"Non-finite BPB in {arm} seed {s} step {step}: {bpb}"
                bpbs.append(bpb)
            peak_mib = _sync_and_peak_mib(device, reset=False)
            wall_s = round(time.perf_counter() - t0, 3)

            win_k = min(200, max(1, n_steps // 2))
            mid_lo = max(0, (n_steps // 2) - (win_k // 2))
            mid_hi = min(n_steps, mid_lo + win_k)
            f200 = round(float(np.mean(bpbs[:win_k])), 4)
            m200 = round(float(np.mean(bpbs[mid_lo:mid_hi])), 4)
            l200 = round(float(np.mean(bpbs[-win_k:])), 4)
            mean_all = round(float(np.mean(bpbs)), 4)
            rk_top = org.audit_top_layer_ranks()

            per_seed.append({
                "seed": s,
                "first_200_bpb": f200,
                "mid_200_bpb": m200,
                "last_200_bpb": l200,
                "overall_mean_bpb": mean_all,
                "bpb_gain_first_to_last200": round(f200 - l200, 4),
                "train_sec": wall_s,
                "peak_vram_mib": peak_mib,
                **rk_top,
            })
            del org, st, chunk_t

        f_list = [r["first_200_bpb"] for r in per_seed]
        m_list = [r["mid_200_bpb"] for r in per_seed]
        l_list = [r["last_200_bpb"] for r in per_seed]
        a_list = [r["overall_mean_bpb"] for r in per_seed]
        erk_list = [r["L3_erank_Wk"] for r in per_seed]
        erv_list = [r["L3_erank_Wv"] for r in per_seed]
        sec_list = [r["train_sec"] for r in per_seed]
        mib_list = [r["peak_vram_mib"] for r in per_seed]

        rec = {
            "param_budget": p_meta,
            "first_200_bpb_mean": round(statistics.mean(f_list), 4),
            "first_200_bpb_std": round(statistics.stdev(f_list), 4) if len(f_list) > 1 else 0.0,
            "mid_bpb_mean": round(statistics.mean(m_list), 4),
            "mid_bpb_std": round(statistics.stdev(m_list), 4) if len(m_list) > 1 else 0.0,
            "last_200_bpb_mean": round(statistics.mean(l_list), 4),
            "last_200_bpb_std": round(statistics.stdev(l_list), 4) if len(l_list) > 1 else 0.0,
            "overall_mean_bpb": round(statistics.mean(a_list), 4),
            "L3_matrix_rank_Wk": per_seed[0]["L3_matrix_rank_Wk"],
            "L3_matrix_rank_Wv": per_seed[0]["L3_matrix_rank_Wv"],
            "L3_erank_Wk_mean": round(statistics.mean(erk_list), 2),
            "L3_erank_Wv_mean": round(statistics.mean(erv_list), 2),
            "train_sec_mean": round(statistics.mean(sec_list), 3),
            "peak_vram_mib_mean": round(statistics.mean(mib_list), 2),
            "per_seed": per_seed,
        }
        out["experiment_a2_4layer_enwik8_online_stream_4AKE"]["results_by_arm"][arm] = rec
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8", newline="\n")
        print(
            f"[A-2 ENWIK8 (4AKE) | {arm}] first200={rec['first_200_bpb_mean']:.4f} -> mid={rec['mid_bpb_mean']:.4f} -> "
            f"last200={rec['last_200_bpb_mean']:.4f} +- {rec['last_200_bpb_std']:.4f} BPB | "
            f"L3 rank(Wk)={rec['L3_matrix_rank_Wk']} (erank={rec['L3_erank_Wk_mean']:.1f}) | "
            f"QKVO_params={p_meta['compressed_4layer_qkvo_params']} ({p_meta['qkvo_compression_ratio_x']}x) | "
            f"time={rec['train_sec_mean']:.2f}s | VRAM={rec['peak_vram_mib_mean']:.1f} MiB",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enwik-steps", type=int, default=1600)
    ap.add_argument("--deltas", type=str, default="1024,2048")
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--smoke-cpu", action="store_true", help="Run fast local CPU zero-autograd verification across all 9 arms")
    args = ap.parse_args()

    t.set_grad_enabled(False)
    if args.smoke_cpu:
        device = t.device("cpu")
        dev_name = f"Local_CPU_Smoke_{t.__version__}"
        seeds = [101]
        deltas = [1024]
        enwik_steps = 2
        out_path = HERE / "r30a_smoke_cpu_check.json"
        if out_path.exists():
            out_path.unlink()
    else:
        device = t.device("cuda:0")
        _ = t.zeros(1, device=device)
        t.backends.cuda.matmul.allow_tf32 = True
        t.backends.cudnn.allow_tf32 = True
        dev_name = t.cuda.get_device_name(0)
        seeds = [101, 102, 103]
        deltas = [int(x) for x in args.deltas.split(",") if x.strip()]
        enwik_steps = args.enwik_steps
        out_path = HERE / "r30a_physics_vs_chemistry_vs_biology_arena.json"

    arms = [x.strip() for x in args.arms.split(",") if x.strip()] if args.arms else list(ARMS_R30A)

    out = {
        "round": "R30A_Camp9_Physics_vs_Chemistry_vs_Biology_Allosteric_RTRL_Arena",
        "device_name": dev_name,
        "smoke_cpu_mode": bool(args.smoke_cpu),
        "locked_seeds": seeds,
        "zero_autograd_enforced": True,
        "arms": arms,
    }
    if (not args.smoke_cpu) and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            out.update(prev)
        except Exception:
            pass

    print(f"=== [R30-A ARENA START] Device={dev_name} | SmokeCPU={args.smoke_cpu} | Seeds={seeds} | Arms={len(arms)} ===", flush=True)
    run_experiment_a1_rankstress(device, seeds, deltas, out, out_path, arms=arms, smoke_cpu=args.smoke_cpu)
    run_experiment_a2_enwik8(device, seeds, enwik_steps, out, out_path, arms=arms, smoke_cpu=args.smoke_cpu)
    print(f"=== [R30-A ARENA COMPLETE] Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
